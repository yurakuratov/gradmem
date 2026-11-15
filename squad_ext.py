"""Passage-grouped SQuAD splits, collator, and teacher-forced metrics."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch


def split_passages(passages, seed=142, passage_eval_fraction=0.1, question_eval_fraction=0.1):
    """Disjoint passage split, then stochastic rounding of held-out QAs per train passage."""
    if not 0 < passage_eval_fraction < 1 or not 0 < question_eval_fraction < 1:
        raise ValueError("Both evaluation fractions must be between zero and one")
    if len(passages) < 2:
        raise ValueError("Need at least two passages")
    if len({p["id"] for p in passages}) != len(passages):
        raise ValueError("Duplicate passage IDs")
    if len({p["context"] for p in passages}) != len(passages):
        raise ValueError("Passages must already be grouped by exact context")
    indices = list(range(len(passages)))
    random.Random(seed).shuffle(indices)
    n_eval = min(len(passages) - 1, max(1, round(len(passages) * passage_eval_fraction)))
    heldout_indices = set(indices[:n_eval])
    result = {"train": [], "validation": [], "question_holdout": []}
    for index, passage in enumerate(passages):
        if not passage["qas"]:
            raise ValueError(f"Empty QA pool: {passage['id']}")
        qa_ids = [qa["id"] for qa in passage["qas"]]
        if len(set(qa_ids)) != len(qa_ids):
            raise ValueError(f"Duplicate QA IDs: {passage['id']}")
        if index in heldout_indices:
            result["validation"].append(copy.deepcopy(passage))
            continue
        # Stable per-passage RNG: changing row order doesn't change its QA split.
        key = hashlib.sha256(f"{seed}:{passage['id']}".encode()).digest()
        rng = random.Random(int.from_bytes(key, "big"))
        expected = len(qa_ids) * question_eval_fraction
        count = math.floor(expected) + (rng.random() < expected % 1)
        # A singleton remains training-only. Never remove all training QAs.
        count = min(count, len(qa_ids) - 1)
        heldout_qas = set(rng.sample(range(len(qa_ids)), count))
        train = copy.deepcopy(passage)
        train["qas"] = [qa for i, qa in enumerate(train["qas"]) if i not in heldout_qas]
        result["train"].append(train)
        if count:
            evaluation = copy.deepcopy(passage)
            evaluation["qas"] = [qa for i, qa in enumerate(evaluation["qas"]) if i in heldout_qas]
            result["question_holdout"].append(evaluation)
    return result


def prepare_dataset(source, output, seed=142, passage_eval_fraction=0.1, question_eval_fraction=0.1):
    import datasets
    import os
    import tempfile
    from transformers import AutoTokenizer

    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    payload = source.read_bytes()
    passages = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct")
    for passage in passages:
        count = len(tokenizer.encode(passage["context"], add_special_tokens=False))
        if count != passage["context_tokens"] or count > 256:
            raise ValueError(f"Invalid token count: {passage['id']}")
        for qa in passage["qas"]:
            answers = qa["answers"]
            if not answers["text"] or len(answers["text"]) != len(answers["answer_start"]):
                raise ValueError(f"Invalid answers: {qa['id']}")
            for text, start in zip(answers["text"], answers["answer_start"]):
                if not text or passage["context"][start:start + len(text)] != text:
                    raise ValueError(f"Invalid answer offset: {qa['id']}")
    splits = split_passages(passages, seed, passage_eval_fraction, question_eval_fraction)
    text = datasets.Value("string")
    features = datasets.Features({
        "id": text, "title": text, "context": text, "context_tokens": datasets.Value("int64"),
        "qas": datasets.List({
            "id": text, "question": text, "source": text,
            "answers": {"text": datasets.List(text),
                        "answer_start": datasets.List(datasets.Value("int64"))},
        }),
    })
    dataset = datasets.DatasetDict({
        name: datasets.Dataset.from_list(rows, features=features) for name, rows in splits.items()
    })
    counts = {name: {"passages": len(rows), "questions": sum(len(p["qas"]) for p in rows)}
              for name, rows in splits.items()}
    train_qa_total = counts["train"]["questions"] + counts["question_holdout"]["questions"]
    manifest = {
        "source_jsonl": str(source.resolve()), "source_sha256": hashlib.sha256(payload).hexdigest(),
        "seed": seed, "passage_eval_fraction": passage_eval_fraction,
        "question_eval_fraction": question_eval_fraction,
        "question_split_method": "per-passage stochastic rounding; retain at least one training QA",
        "realized_question_holdout_fraction": counts["question_holdout"]["questions"] / train_qa_total,
        "splits": counts,
        "validation": "10% of augmented SQuAD train passages, NOT official SQuAD validation",
        "official_squad_validation": "untouched and not included",
        "question_holdout_warning": "held-out formulations may paraphrase training facts; not fact-disjoint",
        "token_cap_tokenizer": "unsloth/Llama-3.2-1B-Instruct",
        "max_context_tokens": 256, "all_original_fields_and_offsets_preserved": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage the complete HF DatasetDict before publishing the requested path.
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    dataset.save_to_disk(str(staging))
    (staging / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(staging, output)
    return manifest


class PassageQACollator:
    """One context row per passage; flatten only question+answer READ rows."""
    def __init__(self, tokenizer):
        if tokenizer.padding_side != "right":
            raise ValueError("Grouped training requires right padding")
        self.tokenizer = tokenizer

    def __call__(self, passages):
        tokenizer = self.tokenizer
        questions, prefixes, owners = [], [], []
        for owner, passage in enumerate(passages):
            if not passage["qas"]:
                raise ValueError("Each passage must contain a nonempty selected QA pool")
            for qa in passage["qas"]:
                prefix = f"Question: {qa['question'].strip()}\nAnswer: "
                answer = qa["answers"]["text"][0].strip()
                if not answer:
                    raise ValueError(f"Empty target: {qa['id']}")
                prefixes.append(prefix)
                questions.append(prefix + answer)
                owners.append(owner)
        context_ids = tokenizer(
            [p["context"] for p in passages], add_special_tokens=True, padding=True,
            pad_to_multiple_of=8, return_tensors="pt",
        )["input_ids"]
        encoded = tokenizer(
            questions, add_special_tokens=True, padding=True, pad_to_multiple_of=8,
            return_tensors="pt", return_offsets_mapping=True,
        )
        labels = torch.full_like(encoded["input_ids"], -100)
        for i, (prefix, full) in enumerate(zip(prefixes, questions)):
            offsets = encoded["offset_mapping"][i]
            target = (offsets[:, 1] > len(prefix)) & (offsets[:, 0] < len(full))
            target &= encoded["attention_mask"][i].bool()
            labels[i, target] = encoded["input_ids"][i, target]
            if not bool(labels[i, 1:].ne(-100).any()):
                raise ValueError("No scoreable target tokens after causal shift")
        return {
            "input_ids": {
                "context_input_ids": context_ids, "query_input_ids": encoded["input_ids"],
                "query_passage_indices": torch.tensor(owners, dtype=torch.long),
            },
            "labels": labels,
        }


def passage_metric_counts(logits, labels, owners, num_passages):
    """Small Bx4 counters so Trainer gathers passages, never ragged QA rows."""
    prediction = logits[:, :-1].argmax(dim=-1)
    target = labels[:, 1:]
    valid = target.ne(-100)
    correct = prediction.eq(target) & valid
    counts = torch.stack((
        correct.sum(dim=1), valid.sum(dim=1),
        (correct | ~valid).all(dim=1) & valid.any(dim=1), valid.any(dim=1),
    ), dim=1).to(torch.float64)
    return counts.new_zeros((num_passages, 4)).index_add(0, owners, counts)


def compute_grouped_metrics(eval_prediction):
    counts = np.asarray(eval_prediction.predictions).sum(axis=0)
    return {
        "token_accuracy": float(counts[0] / max(counts[1], 1)),
        "exact_match": float(counts[2] / max(counts[3], 1)),
        "answer_tokens": int(counts[1]), "questions": int(counts[3]),
    }
