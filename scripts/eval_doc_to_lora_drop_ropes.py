"""Full DROP and ROPES validation eval for SakanaAI/doc-to-lora (sharded across GPUs)."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("drop", "ropes", "squad"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--d2l-src", default="third_party/doc-to-lora/src")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parents[1]
    data_root = (workspace / args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    src = (workspace / args.d2l_src).resolve()
    repo_root = src.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(workspace))
    sys.path.insert(0, str(src))
    os.chdir(repo_root)

    from datasets import load_from_disk
    from benchmark_eval import build_passages, score_answer
    from rouge_score.rouge_scorer import RougeScorer
    from ctx_to_lora.model_loading import get_tokenizer
    from ctx_to_lora.modeling import idefics2 as _d2l_idefics2
    from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

    _orig_fa = _d2l_idefics2._flash_attention_forward
    def _patched_fa(*fa_args, **fa_kwargs):
        fa_kwargs["position_ids"] = None
        return _orig_fa(*fa_args, **fa_kwargs)
    _d2l_idefics2._flash_attention_forward = _patched_fa

    rows = load_from_disk(str(data_root / args.dataset))["validation"]
    passages = build_passages(rows, args.dataset)
    my_passages = passages[args.rank::args.world_size]
    expected_q = sum(len(p["qas"]) for p in my_passages)
    print(f"[{args.dataset} r={args.rank}/{args.world_size}] passages={len(my_passages)} q={expected_q}", flush=True)

    prompt_instr = (
        "Answer the following question. Output only the answer and do not output "
        "any other words.\n\nQuestion: "
    )

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ModulatedPretrainedModel.from_state_dict(
        state_dict,
        train=False,
        base_model_kwargs={"attn_implementation": "flash_attention_2"},
        use_flash_attn=False,
        use_sequence_packing=False,
    ).to("cuda")
    model.eval()
    tokenizer = get_tokenizer(model.base_model.name_or_path)
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")}
    stop_ids.discard(None)
    scorer = RougeScorer(["rougeL"], use_stemmer=True)

    t0 = time.perf_counter()
    bins = [(0, 180), (180, 256), (256, 320), (320, 420), (420, 10000)]
    bin_acc = {f"{a}-{b}": {"n": 0, "em": 0.0, "rl": 0.0, "bow": 0.0, "len_sum": 0.0} for a, b in bins}
    sums = {"exact_match": 0.0, "strict_exact_match": 0.0, "rouge_l_f1": 0.0, "d2l_bow_f1": 0.0, "generation_tokens": 0.0}
    n = 0
    for pi, passage in enumerate(my_passages):
        ctx_len = len(tokenizer.encode(passage["context"], add_special_tokens=False))
        with contextlib.redirect_stdout(io.StringIO()):
            model.reset()
            model.internalize(passage["context"])
        for qa in passage["qas"]:
            user = (prompt_instr + qa["question"].strip()).strip()
            chat = [{"role": "system", "content": ""}, {"role": "user", "content": user}]
            ids = tokenizer.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_attention_mask=False
            )
            input_ids = torch.tensor(ids, device=model.device).unsqueeze(0)
            with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
                out = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out[0][input_ids.shape[1]:].tolist()
            ans_ids = []
            for tok in gen_ids:
                if tok == tokenizer.pad_token_id or tok in stop_ids:
                    break
                ans_ids.append(tok)
            text = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
            sc = score_answer(text, qa["answers"]["text"], scorer)
            sums["exact_match"] += sc["exact_match"]
            sums["strict_exact_match"] += sc["strict_exact_match"]
            sums["rouge_l_f1"] += sc["rouge_l_f1"]
            sums["d2l_bow_f1"] += sc["d2l_bow_f1"]
            sums["generation_tokens"] += float(len(ans_ids))
            n += 1
            for lo, hi in bins:
                if lo <= ctx_len < hi:
                    bk = bin_acc[f"{lo}-{hi}"]
                    bk["n"] += 1
                    bk["em"] += sc["exact_match"]
                    bk["rl"] += sc["rouge_l_f1"]
                    bk["bow"] += sc["d2l_bow_f1"]
                    bk["len_sum"] += ctx_len
                    break
        if (pi + 1) % args.log_every == 0 or (pi + 1) == len(my_passages):
            print(
                f"[{args.dataset} r={args.rank}] {pi+1}/{len(my_passages)} ({n}/{expected_q} Qs, "
                f"R-L={sums['rouge_l_f1']/n:.4f}, BoW={sums['d2l_bow_f1']/n:.4f}, "
                f"EM={sums['exact_match']/n*100:.2f}%, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    res = {"dataset": args.dataset, "n": n, "passages": len(my_passages), "sums": sums, "bins": bin_acc, "runtime_seconds": time.perf_counter() - t0}
    (output_dir / f"shard_{args.rank}.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
