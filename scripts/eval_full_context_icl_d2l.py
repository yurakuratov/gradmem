"""Full-context gemma-2-2b-it ICL baseline using D2L's exact prompt & zero truncation."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from rouge_score.rouge_scorer import RougeScorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_eval import DATASETS, METRICS, build_passages, score_answer
from squad_utils import answer_end_token_id

EVAL_PROMPT = "Answer the following question. Output only the answer and do not output any other words.\n\nQuestion: {input}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="./data")
    ap.add_argument("--output_dir", default="reports/gemma2_full_context_icl_d2l_prompt")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    template = (Path(__file__).resolve().parent.parent / "templates/d2l_gemma_2_2b_it.jinja").read_text()
    template = template.replace("    ", "").replace("\n", "")

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b-it", padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_ids = list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None})

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b-it",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda().eval()

    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    shard_results = {}

    for name in DATASETS:
        t0 = time.perf_counter()
        ds = load_from_disk(str(Path(args.data_root) / name))
        passages = build_passages(ds["validation"], name)
        my_passages = passages[args.rank::args.world_size]

        # Flatten (context, qa) pairs for this shard — NO context truncation!
        items = []
        for p in my_passages:
            ctx = p["context"].strip()
            for qa in p["qas"]:
                items.append((ctx, qa))

        sums = {m: 0.0 for m in METRICS}
        n = 0
        for start in range(0, len(items), args.batch_size):
            batch_items = items[start:start + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": ctx},
                        {"role": "user", "content": EVAL_PROMPT.format(input=qa["question"].strip())},
                    ],
                    chat_template=template,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for ctx, qa in batch_items
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for (_, qa), seq in zip(batch_items, gen_ids[:, in_len:].tolist()):
                ans_toks = []
                for tok in seq:
                    if tok == tokenizer.pad_token_id or tok in stop_ids:
                        break
                    ans_toks.append(tok)
                gen_text = tokenizer.decode(ans_toks, skip_special_tokens=True).strip()
                sc = score_answer(gen_text, qa["answers"]["text"], scorer)
                sc["avg_generation_tokens"] = float(len(ans_toks))
                sc["avg_generation_words"] = float(len(gen_text.split()))
                for m in METRICS:
                    sums[m] += sc[m]
                n += 1

        elapsed = time.perf_counter() - t0
        shard_results[name] = {"sums": sums, "n": n, "passages": len(my_passages), "runtime_seconds": elapsed}
        print(
            f"[rank {args.rank}] {name}: n={n}, EM={sums['exact_match']/n*100:.2f}%, "
            f"R-L={sums['rouge_l_f1']/n:.4f}, BoW={sums['d2l_bow_f1']/n:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    (out_dir / f"shard_{args.rank}.json").write_text(json.dumps(shard_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
