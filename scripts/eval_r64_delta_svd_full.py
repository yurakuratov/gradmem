"""Full-val SQuAD/DROP/ROPES eval of r=64 EnergyGradMem downcast to r=20 via Delta QR-SVD."""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from rouge_score.rouge_scorer import RougeScorer
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

from benchmark_eval import DATASETS, METRICS, build_passages, score_answer
from d2l_data import D2LSquadCollator
from grad_memgpt import GradMemGPT, GradMemGPTConfig
from scripts.eval_r64_qr_svd import compress_memory_state
from squad_ext import build_left_padded_prefix
from squad_utils import answer_end_token_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default="./data")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--svd_rank", type=int, default=20)
    ap.add_argument("--mode", default="delta_svd")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint)

    config = GradMemGPTConfig.from_pretrained(str(ckpt_dir), local_files_only=True)
    if isinstance(config.base_config, dict):
        base = dict(config.base_config)
        config.base_config = AutoConfig.for_model(base.pop("model_type"), **base)
    config.attn_implementation = "eager"
    config.random_memory_init = False
    config.pretrained_model = "google/gemma-2-2b-it"
    model = GradMemGPT(config).to(dtype=torch.bfloat16)
    state = load_file(str(ckpt_dir / "adapters.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected[:10]}"
    model.to("cuda").eval()
    model.grad_mode = "none"

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b-it", padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
        tid = getattr(tokenizer, name)
        if tid is not None:
            setattr(model.config, name, tid)
            setattr(model.read_model.config, name, tid)
            if model.generation_config is not None:
                setattr(model.generation_config, name, tid)

    collator = D2LSquadCollator(tokenizer)
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    stop_ids = list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None})
    device = torch.device("cuda")

    def move(batch):
        return {k: move(v) for k, v in batch.items()} if isinstance(batch, dict) else batch.to(device)

    shard_results = {}
    for ds_name in DATASETS:
        t0 = time.perf_counter()
        ds = load_from_disk(str(Path(args.data_root) / ds_name))
        passages = build_passages(ds["validation"], ds_name)
        my_passages = passages[args.rank::args.world_size]

        sums = {m: 0.0 for m in METRICS}
        n = 0
        for p_idx, passage in enumerate(my_passages):
            first = move(collator([{**passage, "qas": passage["qas"][:1]}]))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**first, return_mem=True)
            mem_full = out["memory_state"]
            ctx = first["input_ids"]["context_input_ids"]
            del out, first

            mem_c = compress_memory_state(mem_full, model, args.mode, args.svd_rank)
            for start in range(0, len(passage["qas"]), args.batch_size):
                questions = passage["qas"][start:start + args.batch_size]
                batch = move(collator([{**passage, "qas": questions}]))
                prefix, mask = build_left_padded_prefix(
                    batch["input_ids"]["query_input_ids"], batch["labels"], tokenizer.pad_token_id
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answers = model.greedy_generate_answers(
                        mem_c, ctx, prefix, mask,
                        query_passage_indices=batch["input_ids"]["query_passage_indices"],
                        max_new_tokens=args.max_new_tokens, stop_token_ids=stop_ids,
                    )
                for qa, tokens in zip(questions, answers.tolist()):
                    ans = []
                    for tok in tokens:
                        if tok == tokenizer.pad_token_id or tok in stop_ids:
                            break
                        ans.append(tok)
                    gen = tokenizer.decode(ans, skip_special_tokens=True).strip()
                    sc = score_answer(gen, qa["answers"]["text"], scorer)
                    sc["avg_generation_tokens"] = float(len(ans))
                    sc["avg_generation_words"] = float(len(gen.split()))
                    for m in METRICS:
                        sums[m] += sc[m]
                    n += 1

        elapsed = time.perf_counter() - t0
        shard_results[ds_name] = {"sums": sums, "n": n, "passages": len(my_passages), "runtime_seconds": elapsed}
        print(
            f"[rank {args.rank}] {ds_name}: n={n}, EM={sums['exact_match']/n*100:.2f}%, "
            f"R-L={sums['rouge_l_f1']/n:.4f}, BoW={sums['d2l_bow_f1']/n:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    (out_dir / f"shard_{args.rank}.json").write_text(json.dumps(shard_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
