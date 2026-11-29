#!/usr/bin/env python3
"""Regroup SQuAD train rows into passages exactly like augment_squad.py, but
with zero synthetic questions: only original SQuAD QAs (source="squad") are
kept, using the same exact-context grouping, Llama-3.2 tokenizer count, and
256-token cap. The output JSONL can be fed unchanged to prepare_squad_ext.py."""
import argparse
import json
from pathlib import Path

import datasets
from transformers import AutoTokenizer

from augment_squad import MODEL, squad_passages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("./data/squad"),
                        help="Passage-grouped source; only its train split is used")
    parser.add_argument("--output", type=Path, default=Path("./data/squad_grouped.jsonl"))
    parser.add_argument("--max-context-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    ds = datasets.load_from_disk(str(args.source))
    rows = ds["train"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    n_input = len(rows)
    passages = list(squad_passages(rows, tokenizer, args.max_context_tokens))
    n_questions = sum(len(p["qas"]) for p in passages)
    if not passages:
        raise ValueError("No passages survived the token cap")
    if any(qa["source"] != "squad" for p in passages for qa in p["qas"]):
        raise AssertionError("Synthetic question found in output")
    if len({p["id"] for p in passages}) != len(passages):
        raise AssertionError("Duplicate passage ids")
    if len({p["context"] for p in passages}) != len(passages):
        raise AssertionError("Contexts are not unique after grouping")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for passage in passages:
            out.write(json.dumps(passage, ensure_ascii=False) + "\n")
    print(f"{n_input} SQuAD train rows -> {len(passages)} passages, "
          f"{n_questions} questions (all source=squad), cap {args.max_context_tokens} tokens")
    print(f"dropped questions: {n_input - n_questions} "
          f"(passages over the token cap)")


if __name__ == "__main__":
    main()
