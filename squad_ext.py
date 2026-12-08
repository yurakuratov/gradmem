"""Passage-grouped SQuAD splits, collator, and teacher-forced metrics."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string

import numpy as np
import torch


def normalize_answer(text):
    """SQuAD-style answer normalization (lowercase, punctuation/article-stripped)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def normalized_answer_groups(qas):
    """Map normalized first-answer text -> QA indices within one passage."""
    groups = {}
    for index, qa in enumerate(qas):
        answer = qa["answers"]["text"][0].strip()
        if not answer:
            raise ValueError(f"Empty target: {qa['id']}")
        groups.setdefault(normalize_answer(answer), []).append(index)
    return groups


def select_holdout_groups_disjoint(groups, target_count, rng, max_exact_groups=12):
    """Choose QA indices to hold out as whole normalized-answer groups, minimizing
    |held-out count - target_count| while keeping both sides nonempty. Exact
    subset search for small group counts; shuffled greedy fallback otherwise.
    Ties prefer the smaller holdout (keeps more training questions)."""
    keys = list(groups)
    if len(keys) <= max_exact_groups:
        best = None  # (abs_diff, holdout_size, indices)
        for mask in range(1, (1 << len(keys)) - 1):  # exclude empty and full subsets
            indices, size = [], 0
            for bit, key in enumerate(keys):
                if mask & (1 << bit):
                    group = groups[key]
                    indices.extend(group)
                    size += len(group)
            candidate = (abs(size - target_count), size, indices)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        return best[2]
    order = keys[:]
    rng.shuffle(order)
    indices, size = [], 0
    for position, key in enumerate(order):
        if size >= target_count or position == len(order) - 1:
            break  # keep at least one answer group on the training side
        indices.extend(groups[key])
        size += len(groups[key])
    return indices


def answer_disjoint_question_resplit(dataset_dict, seed=142, question_eval_fraction=0.1):
    """Re-split per-passage QA pools of train/question_holdout so that no
    normalized answer string appears on both sides of the same passage
    (whole answer-groups move together). Validation rows are copied unchanged.

    Returns (new_splits_dict, stats_dict). No questions are added or dropped:
    the union of train+holdout QA ids per passage is preserved.
    """
    holdout_by_passage = {}
    for passage in dataset_dict["question_holdout"]:
        passage_id = passage["id"]
        if passage_id in holdout_by_passage:
            raise ValueError(f"Duplicate passage in question_holdout: {passage_id}")
        holdout_by_passage[passage_id] = passage["qas"]

    splits = {"train": [], "validation": [], "question_holdout": []}
    stats = {
        "passages_train": 0, "passages_with_holdout": 0,
        "passages_train_only_single_answer_group": 0,
        "passages_train_only_zero_target": 0,
        "exact_subset_search": 0, "greedy_fallback": 0,
        "questions_train": 0, "questions_holdout": 0,
        "max_realized_holdout_fraction": 0.0,
    }
    for passage in dataset_dict["train"]:
        passage_id = passage["id"]
        qas = list(passage["qas"]) + list(holdout_by_passage.pop(passage_id, []))
        qa_ids = [qa["id"] for qa in qas]
        if len(set(qa_ids)) != len(qa_ids):
            raise ValueError(f"Duplicate QA ids after recombination: {passage_id}")
        stats["passages_train"] += 1
        groups = normalized_answer_groups(qas)

        def emit_train_only():
            train_passage = copy.deepcopy(passage)
            train_passage["qas"] = [copy.deepcopy(qa) for qa in qas]
            splits["train"].append(train_passage)

        if len(groups) == 1:
            stats["passages_train_only_single_answer_group"] += 1
            emit_train_only()
            continue
        key = hashlib.sha256(f"{seed}:{passage_id}".encode()).digest()
        rng = random.Random(int.from_bytes(key, "big"))
        expected = len(qas) * question_eval_fraction
        count = math.floor(expected) + (rng.random() < expected % 1)
        if count == 0:
            stats["passages_train_only_zero_target"] += 1
            emit_train_only()
            continue
        if len(groups) <= 12:
            stats["exact_subset_search"] += 1
        else:
            stats["greedy_fallback"] += 1
        holdout_indices = set(select_holdout_groups_disjoint(groups, count, rng))
        if not holdout_indices:
            stats["passages_train_only_zero_target"] += 1
            emit_train_only()
            continue
        train_passage = copy.deepcopy(passage)
        train_passage["qas"] = [copy.deepcopy(qa) for index, qa in enumerate(qas)
                                if index not in holdout_indices]
        evaluation = copy.deepcopy(passage)
        evaluation["qas"] = [copy.deepcopy(qa) for index, qa in enumerate(qas)
                             if index in holdout_indices]
        splits["train"].append(train_passage)
        splits["question_holdout"].append(evaluation)
        stats["passages_with_holdout"] += 1
        stats["questions_train"] += len(train_passage["qas"])
        stats["questions_holdout"] += len(evaluation["qas"])
        stats["max_realized_holdout_fraction"] = max(
            stats["max_realized_holdout_fraction"], len(evaluation["qas"]) / len(qas))
    if holdout_by_passage:
        raise ValueError(f"question_holdout passages missing from train: "
                         f"{sorted(holdout_by_passage)[:3]}")
    splits["validation"] = [copy.deepcopy(p) for p in dataset_dict["validation"]]
    return splits, stats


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
    # qas must be a plain python list so it encodes as list<struct> (rows stay a
    # list of QA dicts); Sequence(dict) would encode as struct-of-lists and break
    # `for qa in passage["qas"]`. datasets >= 4 prefers List for primitives.
    list_of = getattr(datasets, "List", None) or datasets.Sequence
    features = datasets.Features({
        "id": text, "title": text, "context": text, "context_tokens": datasets.Value("int64"),
        "qas": [{
            "id": text, "question": text, "source": text,
            "answers": {"text": list_of(text),
                        "answer_start": list_of(datasets.Value("int64"))},
        }],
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
        "validation": "10% of source SQuAD train passages, NOT official SQuAD validation",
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


def limit_training_questions(dataset, max_q_per_passage, seed):
    """Keep the same sampled QA subset on every visit to a training passage."""
    if max_q_per_passage == 0:
        return dataset

    def select_questions(passage, index):
        qas = passage["qas"]
        if len(qas) <= max_q_per_passage:
            return {"qas": qas}
        rng = random.Random(f"{seed}:{index}")
        selected = sorted(rng.sample(range(len(qas)), max_q_per_passage))
        return {"qas": [qas[i] for i in selected]}

    return dataset.map(select_questions, with_indices=True, desc="Capping training questions per passage")


class PassageQACollator:
    """One context row per passage; flatten only question+answer READ rows."""
    def __init__(self, tokenizer, add_eos=True):
        if tokenizer.padding_side != "right":
            raise ValueError("Grouped training requires right padding")
        self.tokenizer = tokenizer
        self.add_eos = add_eos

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
        from squad_utils import tokenize_answer_sequences
        encoded = tokenize_answer_sequences(
            tokenizer, questions, add_eos=self.add_eos, add_special_tokens=True, padding=True, pad_to_multiple_of=8,
            return_tensors="pt", return_offsets_mapping=True,
        )
        labels = torch.full_like(encoded["input_ids"], -100)
        for i, (prefix, full) in enumerate(zip(prefixes, questions)):
            offsets = encoded["offset_mapping"][i]
            target = (offsets[:, 1] > len(prefix)) & (offsets[:, 0] < len(full))
            target &= encoded["attention_mask"][i].bool()
            target |= encoded["eos_mask"][i]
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


def passage_metric_counts(logits, labels, owners, num_passages, label_shift=1):
    """Small Bx4 counters so Trainer gathers passages, never ragged QA rows."""
    prediction = logits[:, :-1].argmax(dim=-1)
    target = labels[:, label_shift:]
    valid = target.ne(-100)
    correct = prediction.eq(target) & valid
    counts = torch.stack((
        correct.sum(dim=1), valid.sum(dim=1),
        (correct | ~valid).all(dim=1) & valid.any(dim=1), valid.any(dim=1),
    ), dim=1).to(torch.float64)
    return counts.new_zeros((num_passages, 4)).index_add(0, owners, counts)


def compute_grouped_metrics(eval_prediction):
    counts = np.asarray(eval_prediction.predictions).sum(axis=0)
    metrics = {
        "token_accuracy": float(counts[0] / max(counts[1], 1)),
        "exact_match": float(counts[2] / max(counts[3], 1)),
        "answer_tokens": int(counts[1]), "questions": int(counts[3]),
    }
    if counts.shape[0] >= 5:
        # Column 4 sums per-question generation ROUGE-L F1 over each passage's
        # questions; column 3 is the matching question count.
        metrics["rouge_l_f1"] = float(counts[4] / max(counts[3], 1))
    return metrics


def build_left_padded_prefix(input_ids, labels, pad_id):
    """Question tokens before the first answer token, left-padded for generation.

    Greedy decoding reads the last column of the batch, so right padding would
    make the model decode from a padding position of short rows. Left padding
    keeps every row's last column on a real token and preserves within-row
    relative positions under rotary embeddings.
    """
    has_target = labels.ne(-100)
    if not bool(has_target.any(dim=1).all()):
        raise ValueError("Every row needs at least one answer token to build a generation prefix")
    prefix_lens = has_target.to(torch.long).argmax(dim=1)
    if int(prefix_lens.min()) < 1:
        raise ValueError("Answer starts at token 0; no question prefix to condition on")
    max_len = int(prefix_lens.max())
    prefix = input_ids.new_full((input_ids.size(0), max_len), pad_id)
    mask = torch.zeros(input_ids.size(0), max_len, dtype=torch.long, device=input_ids.device)
    for i, n in enumerate(prefix_lens.tolist()):
        prefix[i, max_len - n:] = input_ids[i, :n]
        mask[i, max_len - n:] = 1
    return prefix, mask


_ROUGE_SCORER = None


def _get_rouge_scorer():
    # Lazy import: environments that never evaluate ROUGE must still import
    # squad_ext (data prep and teacher-forced metrics do not need rouge_score).
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        try:
            from rouge_score import rouge_scorer
        except ImportError as exc:
            raise ImportError(
                "rouge_l_f1 evaluation requires the rouge_score package "
                "(pip install rouge_score)"
            ) from exc
        _ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _ROUGE_SCORER


def row_rouge_f1(generated_ids, label_ids, tokenizer, pad_token_id):
    """Per-row ROUGE-L F1 between generated ids and gold answer ids ([B] float64).

    Trailing pad rows (rows that finished early) are stripped by filtering the
    pad id; gold rows keep only answer tokens (-100 marks everything else).
    """
    scorer = _get_rouge_scorer()
    generated_ids = generated_ids.detach().to("cpu")
    label_ids = label_ids.detach().to("cpu")
    scores = torch.empty(generated_ids.size(0), dtype=torch.float64)
    for i in range(generated_ids.size(0)):
        gen = [int(t) for t in generated_ids[i].tolist() if int(t) != pad_token_id]
        gold = [int(t) for t in label_ids[i].tolist() if int(t) != -100]
        pred_text = tokenizer.decode(gen, skip_special_tokens=True).strip() if gen else ""
        gold_text = tokenizer.decode(gold, skip_special_tokens=True).strip() if gold else ""
        if not gold_text:
            scores[i] = 0.0
        else:
            scores[i] = scorer.score(gold_text, pred_text)["rougeL"].fmeasure
    return scores


def passage_rouge_f1_counts(generated_ids, label_ids, owners, num_passages, tokenizer, pad_token_id):
    """Per-passage sums of per-question ROUGE-L F1, shape [num_passages, 1].

    Mirrors passage_metric_counts: one row per passage so the Trainer gathers
    passages, never ragged QA rows.
    """
    scores = row_rouge_f1(generated_ids, label_ids, tokenizer, pad_token_id)
    counts = torch.zeros(num_passages, 1, dtype=torch.float64)
    counts.index_add_(0, owners.detach().to("cpu"), scores.unsqueeze(1))
    return counts
