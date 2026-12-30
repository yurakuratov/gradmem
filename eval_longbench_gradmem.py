#!/usr/bin/env python3
"""Evaluate a GradMemGPT checkpoint on LongBench QA tasks (2wikimultihopqa, multifieldqa_en, qasper)."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from rouge_score import rouge_scorer
from transformers import AutoTokenizer

from benchmark_eval import generate_passage, score_answer
from grad_memgpt import GradMemGPT

TASKS = ("2wikimultihopqa", "multifieldqa_en", "qasper")


def load_longbench_task(name: str, max_examples: int = 0):
    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [m for m in zf.namelist() if m.endswith(f"{name}.jsonl")]
        if not matches:
            raise KeyError(f"{name}.jsonl not found in data.zip (sample: {zf.namelist()[:5]})")
        member = matches[0]
        with zf.open(member, "r") as f:
            for raw in f:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if max_examples > 0 and len(rows) >= max_examples:
                    break
    return rows


def truncate_context(text: str, tokenizer, max_tokens: int) -> tuple[str, int, int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    orig_len = len(ids)
    if max_tokens > 0 and orig_len > max_tokens:
        # Standard LongBench middle truncation (keep first half + last half)
        half = max_tokens // 2
        ids = ids[:half] + ids[-(max_tokens - half):]
        text = tokenizer.decode(ids, skip_special_tokens=True)
    return text, orig_len, len(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="google/gemma-2-2b-it")
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--max_context_tokens", type=int, default=4096)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--max_examples", type=int, default=0)
    p.add_argument("--output", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"LOADING_CHECKPOINT: {args.checkpoint}", flush=True)
    model = GradMemGPT.from_pretrained(args.checkpoint)
    model.to(device=device, dtype=torch.bfloat16)
    model.eval()

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    summary = {"checkpoint": args.checkpoint, "max_context_tokens": args.max_context_tokens, "tasks": {}}

    for task in args.tasks:
        t0 = time.perf_counter()
        rows = load_longbench_task(task, args.max_examples)
        em_sum = strict_em_sum = rouge_sum = f1_sum = 0.0
        orig_lens = []
        used_lens = []
        oom_skipped = 0

        for idx, row in enumerate(rows):
            ctx_raw = row.get("context", "")
            question = row.get("input", "")
            answers = row.get("answers", [])
            if isinstance(answers, str):
                answers = [answers]
            ctx, orig_len, used_len = truncate_context(ctx_raw, tokenizer, args.max_context_tokens)
            orig_lens.append(orig_len)
            used_lens.append(used_len)

            passage = {
                "context": ctx,
                "questions": [question],
                "answers": [answers],
            }
            try:
                preds = generate_passage(
                    model=model,
                    tokenizer=tokenizer,
                    passage=passage,
                    device=device,
                    question_batch_size=1,
                    max_new_tokens=args.max_new_tokens,
                    mixed_precision="bf16",
                )
                pred = preds[0] if preds else ""
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                oom_skipped += 1
                pred = ""

            scores = score_answer(pred, answers, scorer)
            em_sum += scores["exact_match"]
            strict_em_sum += scores["strict_exact_match"]
            rouge_sum += scores["rouge_l_f1"]
            f1_sum += scores["d2l_bow_f1"]

            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                n = idx + 1
                print(
                    f"[{task}] {n}/{len(rows)} f1={f1_sum/n:.4f} rougeL={rouge_sum/n:.4f} em={em_sum/n:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        n = max(len(rows), 1)
        res = {
            "f1": f1_sum / n,
            "rouge_l_f1": rouge_sum / n,
            "exact_match": em_sum / n,
            "strict_exact_match": strict_em_sum / n,
            "examples": len(rows),
            "oom_skipped": oom_skipped,
            "avg_orig_ctx_tokens": sum(orig_lens) / n,
            "avg_used_ctx_tokens": sum(used_lens) / n,
            "runtime_seconds": time.perf_counter() - t0,
        }
        summary["tasks"][task] = res
        print(f"LONGBENCH_RESULT {task} {json.dumps(res)}", flush=True)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=2))
        print(f"SAVED_SUMMARY: {args.output}", flush=True)


if __name__ == "__main__":
    main()
