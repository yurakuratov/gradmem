#!/usr/bin/env python3
"""Re-split squad_ext train/question_holdout so train and held-out questions of
the same passage never share a normalized answer string.

Loads an existing passage-grouped DatasetDict (e.g. data/squad_ext), recombines
each train passage's QA pool with its question_holdout QAs, and re-partitions
the pool as whole normalized-answer groups (SQuAD-style normalization:
lowercase, punctuation/article-stripped) toward question_eval_fraction,
with stable per-passage RNG (sha256(seed:passage_id)) and stochastic rounding.
The validation split is copied unchanged; no question is added or dropped.
"""
import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path

import datasets

from squad_ext import answer_disjoint_question_resplit, normalize_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", type=Path, default=Path("./data/squad_ext"))
    parser.add_argument("--output", type=Path, default=Path("./data/squad_ext_noans"))
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--question_eval_fraction", type=float, default=0.1)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    parent = datasets.load_from_disk(str(args.data_path))
    for name in ("train", "validation", "question_holdout"):
        if name not in parent:
            raise KeyError(f"Missing split {name!r} in {args.data_path}")

    splits, stats = answer_disjoint_question_resplit(
        parent, seed=args.seed, question_eval_fraction=args.question_eval_fraction)
    features = parent["train"].features
    dataset = datasets.DatasetDict({
        name: datasets.Dataset.from_list(rows, features=features) for name, rows in splits.items()
    })

    # ---- Verification -----------------------------------------------------
    parent_train = {p["id"]: p for p in parent["train"]}
    parent_holdout = {p["id"]: p for p in parent["question_holdout"]}
    new_train = {p["id"]: p for p in splits["train"]}
    if set(parent_train) != set(new_train) or len(new_train) != len(parent_train):
        raise AssertionError("train passage set changed")
    new_holdout = {p["id"]: p for p in splits["question_holdout"]}
    if set(new_holdout) - set(new_train):
        raise AssertionError("question_holdout contains passages absent from train")
    parent_validation = {p["id"]: p for p in parent["validation"]}
    for passage in splits["validation"]:
        if copy.deepcopy(parent_validation[passage["id"]]) != passage:
            raise AssertionError(f"validation row changed: {passage['id']}")
    n_violations, n_train_empty = 0, 0
    for passage in splits["train"]:
        passage_id = passage["id"]
        if not passage["qas"]:
            n_train_empty += 1
            continue
        union_parent = {qa["id"] for qa in parent_train[passage_id]["qas"]} | \
            {qa["id"] for qa in parent_holdout.get(passage_id, {"qas": []})["qas"]}
        union_new = {qa["id"] for qa in passage["qas"]} | \
            {qa["id"] for qa in new_holdout.get(passage_id, {"qas": []})["qas"]}
        if union_parent != union_new:
            raise AssertionError(f"QA-id union changed for passage {passage_id}")
        if new_holdout.get(passage_id) is not None:
            train_answers = {normalize_answer(qa["answers"]["text"][0]) for qa in passage["qas"]}
            eval_answers = {normalize_answer(qa["answers"]["text"][0])
                            for qa in new_holdout[passage_id]["qas"]}
            if train_answers & eval_answers:
                n_violations += 1
    if n_violations or n_train_empty:
        raise AssertionError(f"verification failed: {n_violations} answer-overlap "
                             f"passages, {n_train_empty} empty train pools")

    parent_counts = {name: sum(len(p["qas"]) for p in parent[name])
                     for name in ("train", "validation", "question_holdout")}
    counts = {name: {"passages": len(dataset[name]),
                     "questions": sum(len(p["qas"]) for p in dataset[name])}
              for name in dataset}
    total_new = counts["train"]["questions"] + counts["question_holdout"]["questions"]
    total_parent = parent_counts["train"] + parent_counts["question_holdout"]
    if total_new != total_parent:
        raise AssertionError(f"question count changed: {total_parent} -> {total_new}")

    manifest = {
        "source_dataset": str(args.data_path.resolve()),
        "source_split_manifest_sha256": hashlib.sha256(
            (args.data_path / "split_manifest.json").read_bytes()).hexdigest()
        if (args.data_path / "split_manifest.json").exists() else "missing",
        "seed": args.seed, "question_eval_fraction": args.question_eval_fraction,
        "question_split_method": (
            "per-passage whole normalized-answer groups toward stochastic-rounded "
            "question_eval_fraction target; stable per-passage RNG "
            "sha256(seed:passage_id); exact subset search over <=12 answer groups "
            "with shuffled greedy fallback; ties prefer smaller holdout; "
            "passages with a single answer group keep all questions in train"),
        "answer_normalization": ("SQuAD-style: lowercase, strip punctuation, remove "
                                 "articles (a/an/the), collapse whitespace"),
        "invariants_verified": [
            "train/holdout answer sets disjoint per passage (normalized)",
            "train+holdout QA-id union preserved per passage",
            "no empty train pools", "validation rows unchanged",
            "total question count unchanged",
        ],
        "parent_realized_question_holdout_fraction":
            parent_counts["question_holdout"] / total_parent,
        "realized_question_holdout_fraction": counts["question_holdout"]["questions"] / total_new,
        "resplit_stats": stats,
        "splits": counts, "parent_splits": parent_counts,
        "question_holdout_warning": (
            "disjointness enforced on normalized exact answer strings only; "
            "paraphrases, substrings, and answers occurring verbatim in the "
            "context text are not excluded"),
        "validation": "copied unchanged from the parent dataset",
        "all_original_fields_and_offsets_preserved": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.preparing-",
                                    dir=args.output.parent))
    dataset.save_to_disk(str(staging))
    (staging / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(staging, args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
