#!/usr/bin/env python3
"""Evaluate full-context (ICL) google/gemma-2-2b-it on SQuAD, DROP, ROPES using exact benchmark_eval.py scoring."""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_eval import build_passages, score_answer


def build_icl_prompt(tokenizer, context: str, question: str) -> str:
    content = (
        f"Answer the question based on the context. "
        f"Give only the short answer without explanation.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--dataset", required=True, choices=["squad", "drop", "ropes"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    ds_dir = Path(args.data_root) / args.dataset
    ds = load_from_disk(str(ds_dir))["validation"]
    passages = build_passages(ds, args.dataset)

    items = []
    for p_obj in passages:
        ctx = p_obj["context"]
        for qa in p_obj["qas"]:
            prompt = build_icl_prompt(tokenizer, ctx, qa["question"])
            items.append((len(prompt), prompt, qa["answers"]["text"]))
    # Sort by length for minimal padding overhead
    items.sort(key=lambda x: x[0])

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    t0 = time.perf_counter()
    em_sum = strict_em_sum = rouge_sum = f1_sum = 0.0
    total = len(items)

    stop_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in stop_ids:
        stop_ids.append(eot_id)

    i = 0
    bs = args.batch_size
    while i < total:
        chunk = items[i : i + bs]
        prompts = [c[1] for c in chunk]
        answers_list = [c[2] for c in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(device)
        prompt_len = enc["input_ids"].shape[1]
        try:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            continue

        for row_idx, ans in enumerate(answers_list):
            pred = tokenizer.decode(gen[row_idx, prompt_len:], skip_special_tokens=True).strip()
            sc = score_answer(pred, ans, scorer)
            em_sum += sc["exact_match"]
            strict_em_sum += sc["strict_exact_match"]
            rouge_sum += sc["rouge_l_f1"]
            f1_sum += sc["d2l_bow_f1"]

        i += len(chunk)
        if i % 1000 < len(chunk) or i == total:
            print(
                f"[ICL {args.dataset}] {i}/{total} rougeL={rouge_sum/i:.4f} em={em_sum/i:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    res = {
        "dataset": args.dataset,
        "model": args.model,
        "rouge_l_f1": rouge_sum / total,
        "exact_match": em_sum / total,
        "strict_exact_match": strict_em_sum / total,
        "d2l_bow_f1": f1_sum / total,
        "questions": total,
        "passages": len(passages),
        "runtime_seconds": time.perf_counter() - t0,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=2))
    print(f"ICL_RESULT {args.dataset} {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
