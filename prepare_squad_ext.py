#!/usr/bin/env python3
"""Save the completed augmentation as a passage-grouped HF DatasetDict."""
import argparse
import json
from pathlib import Path

from squad_ext import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("./data/squad_ext"))
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--passage_eval_fraction", type=float, default=0.1)
    parser.add_argument("--question_eval_fraction", type=float, default=0.1)
    args = parser.parse_args()
    result = prepare_dataset(args.source_jsonl, args.output, args.seed,
                             args.passage_eval_fraction, args.question_eval_fraction)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
