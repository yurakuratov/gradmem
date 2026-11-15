#!/usr/bin/env python3
"""Generate passage-grouped, extractive QA for GradMem from SQuAD 1.1."""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

MODEL = "unsloth/Llama-3.2-1B-Instruct"
DATASET = "rajpurkar/squad"
JSON_OBJECT = re.compile(r'\{[^{}]*\}')


def question_key(question):
    return " ".join(re.findall(r"\w+", question.casefold()))


def questions_too_similar(candidate, existing):
    if candidate == existing:
        return True
    candidate_words = candidate.split()
    existing_words = existing.split()
    question_words = {"who", "what", "when", "where", "why", "how", "which", "whose"}
    if (
        candidate_words[0] in question_words
        and existing_words[0] in question_words
        and candidate_words[0] != existing_words[0]
    ):
        return False
    # Compare ordered words and also ignore word order to catch simple rewrites.
    return max(
        SequenceMatcher(None, candidate_words, existing_words, autojunk=False).ratio(),
        SequenceMatcher(
            None, sorted(candidate_words), sorted(existing_words), autojunk=False
        ).ratio(),
    ) >= 0.85


def squad_passages(rows, tokenizer, max_tokens):
    passages = {}
    for row in rows:
        context = row["context"]
        if context not in passages:
            length = len(tokenizer.encode(context, add_special_tokens=False))
            passages[context] = (
                {
                    "id": row["id"],
                    "title": row["title"],
                    "context": context,
                    "context_tokens": length,
                    "qas": [],
                }
                if length <= max_tokens
                else None
            )
        passage = passages[context]
        if passage is not None:
            passage["qas"].append(
                {"id": row["id"], "question": row["question"],
                 "answers": row["answers"], "source": "squad"}
            )
    return (passage for passage in passages.values() if passage is not None)


def prompt_for(passage, count):
    existing = "\n".join(
        f"- {qa['question']} [answer: {qa['answers']['text'][0]}]"
        for qa in passage["qas"]
    )
    return [
        {"role": "system", "content": "Write grounded reading-comprehension questions."},
        {
            "role": "user",
            "content": (
                f"Passage:\n{passage['context']}\n\n"
                f"Already covered:\n{existing}\n\n"
                f"Write up to {count} new standalone questions about different facts "
                "in the passage. You may reuse an answer if the question asks about "
                "a different fact. Each answer must be a short, exact substring of "
                "the passage. Do not reveal the answer in the question. Use one JSON "
                'object per line with keys "question" and "answer". '
                "Return fewer questions if there are too few unused facts."
            ),
        },
    ]


def add_questions(passage, response, target):
    qas = passage["qas"]
    context = passage["context"]
    questions = {question_key(qa["question"]) for qa in qas}
    for match in JSON_OBJECT.finditer(response):
        if len(qas) >= target:
            break
        try:
            item = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        question = item.get("question")
        answer = item.get("answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            continue
        question, answer = question.strip(), answer.strip()
        q_key, a_key = question_key(question), question_key(answer)
        if (
            not question.endswith("?")
            or not q_key
            or not a_key
            or any(questions_too_similar(q_key, prior) for prior in questions if prior)
            or f" {a_key} " in f" {q_key} "
        ):
            continue
        starts = [match.start() for match in re.finditer(re.escape(answer), context)]
        if not starts:
            continue
        qas.append(
            {
                "id": f"synthetic-{passage['id']}-{len(qas)}",
                "question": question,
                "answers": {"text": [answer] * len(starts), "answer_start": starts},
                "source": "synthetic",
            }
        )
        questions.add(q_key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--target-questions", type=int, default=15)
    parser.add_argument("--limit", type=int, help="Sample this many eligible passages")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-completions", action="store_true")
    args = parser.parse_args()
    counts = [args.max_context_tokens, args.target_questions, args.attempts]
    if min(counts) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("token limit, question target, attempts, and sample limit must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    import random

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    rows = load_dataset(DATASET, split="train")
    passages = list(squad_passages(rows, tokenizer, args.max_context_tokens))
    print(f"Eligible passages: {len(passages)}", flush=True)
    if args.limit is not None:
        passages = random.Random(args.seed).sample(passages, min(args.limit, len(passages)))

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    precision = args.dtype
    if precision == "auto":
        precision = "fp32" if device == "cpu" else "fp16"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    print(f"Generating on {device} in {precision}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()

    target = args.target_questions
    reached = added = 0
    with args.output.open("x", encoding="utf-8") as output:
        for index, passage in enumerate(passages, 1):
            original_count = len(passage["qas"])
            for _ in range(args.attempts):
                remaining = target - len(passage["qas"])
                if remaining <= 0:
                    break
                count = min(remaining, 5)
                inputs = tokenizer.apply_chat_template(
                    prompt_for(passage, count), add_generation_prompt=True,
                    tokenize=True, return_dict=True, return_tensors="pt",
                ).to(device)
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, do_sample=True, temperature=0.7, top_p=0.9,
                        max_new_tokens=256, pad_token_id=tokenizer.eos_token_id,
                    )
                completion = generated[0, inputs["input_ids"].shape[-1]:]
                response = tokenizer.decode(completion, skip_special_tokens=True)
                if args.show_completions:
                    print(f"Passage {index} completion: {response!r}", flush=True)
                add_questions(passage, response, target)

            total = len(passage["qas"])
            added += total - original_count
            reached += total >= target
            output.write(json.dumps(passage, ensure_ascii=False) + "\n")
            output.flush()
            print(f"[{index}/{len(passages)}] {original_count} → {total} questions", flush=True)
    print(f"Added {added} questions. {reached}/{len(passages)} passages reached {target}.")


if __name__ == "__main__":
    main()
