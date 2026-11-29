"""Generation ROUGE-L plumbing: prefixes, per-row/per-passage scores, metrics."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from run_lora_baseline_on_squad_ext import (
    preprocess_logits_for_metrics_with_rouge, rouge_augmented_compute_metrics,
)
from squad_ext import (
    build_left_padded_prefix, compute_grouped_metrics,
    passage_rouge_f1_counts, row_rouge_f1,
)


class FakeTokenizer:
    """Word-level decode for controlled token ids; good enough for ROUGE tests."""

    def __init__(self, vocab):
        self.vocab = dict(vocab)
        # compute_metrics_fn writes pad_token_id over -100 positions.
        self.pad_token_id = 99

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.vocab.get(int(i), f"w{int(i)}") for i in ids)


def test_build_left_padded_prefix_aligns_and_masks():
    pad_id = 0
    input_ids = torch.tensor([
        [11, 12, 13, 14, 15, 16, 17, 18],
        [21, 22, 23, 24, 25, 26, 27, 28],
    ])
    labels = torch.tensor([
        [-100, -100, -100, -100, 15, 16, -100, -100],
        [-100, -100, -100, -100, -100, -100, 27, 28],
    ])
    prefix, mask = build_left_padded_prefix(input_ids, labels, pad_id)
    # Longest prefix is 6 tokens; the shorter row is left-padded with pad_id.
    assert prefix.shape == (2, 6)
    assert mask.dtype == torch.long
    torch.testing.assert_close(mask[0], torch.tensor([0, 0, 1, 1, 1, 1]))
    torch.testing.assert_close(mask[1], torch.tensor([1, 1, 1, 1, 1, 1]))
    torch.testing.assert_close(prefix[0], torch.tensor([0, 0, 11, 12, 13, 14]))
    torch.testing.assert_close(prefix[1], torch.tensor([21, 22, 23, 24, 25, 26]))
    # The last column is a real token for every row (greedy decode reads it).
    assert bool(mask[:, -1].all())


def test_build_left_padded_prefix_rejects_missing_targets():
    input_ids = torch.tensor([[11, 12, 13]])
    labels = torch.full_like(input_ids, -100)
    with pytest.raises(ValueError, match="at least one answer token"):
        build_left_padded_prefix(input_ids, labels, pad_id=0)


def test_row_rouge_f1_known_values():
    tokenizer = FakeTokenizer({1: "red", 2: "car", 3: "big", 4: "blue"})
    pad_id = 99
    # Row 0: exact match. Row 1: pred is a superset (P=2/3, R=1, F1=0.8).
    # Row 2: disjoint. Row 3: empty prediction (all pads).
    generated = torch.tensor([
        [1, 2, pad_id],
        [3, 1, 2],
        [4, 4, pad_id],
        [pad_id, pad_id, pad_id],
    ])
    labels = torch.tensor([
        [1, 2, -100],
        [1, 2, -100],
        [1, 2, -100],
        [1, 2, -100],
    ])
    scores = row_rouge_f1(generated, labels, tokenizer, pad_id)
    assert scores.dtype == torch.float64
    assert scores.shape == (4,)
    assert scores[0].item() == pytest.approx(1.0)
    assert scores[1].item() == pytest.approx(0.8)
    assert scores[2].item() == pytest.approx(0.0)
    assert scores[3].item() == pytest.approx(0.0)


def test_passage_rouge_f1_counts_sums_per_passage():
    tokenizer = FakeTokenizer({1: "red", 2: "car", 3: "big"})
    pad_id = 99
    generated = torch.tensor([[1, 2], [3, 1], [1, 2]])
    labels = torch.tensor([[1, 2], [1, 2], [4, 4]])
    owners = torch.tensor([0, 0, 1])
    counts = passage_rouge_f1_counts(generated, labels, owners, 2, tokenizer, pad_id)
    assert counts.shape == (2, 1)
    # Passage 0: exact match (1.0) + "big red" vs "red car" (LCS=1 -> F1=0.5).
    assert counts[0, 0].item() == pytest.approx(1.5)
    assert counts[1, 0].item() == pytest.approx(0.0)


def test_compute_grouped_metrics_without_generation_column():
    counts = np.array([[8, 10, 4, 5]], dtype=np.float64)
    metrics = compute_grouped_metrics(SimpleNamespace(predictions=counts))
    assert metrics["token_accuracy"] == pytest.approx(0.8)
    assert metrics["exact_match"] == pytest.approx(0.8)
    assert metrics["questions"] == 5
    assert "rouge_l_f1" not in metrics


def test_compute_grouped_metrics_with_generation_column():
    counts = np.array([[8, 10, 4, 5, 3.0]], dtype=np.float64)
    metrics = compute_grouped_metrics(SimpleNamespace(predictions=counts))
    assert metrics["token_accuracy"] == pytest.approx(0.8)
    assert metrics["rouge_l_f1"] == pytest.approx(3.0 / 5)


def test_preprocess_logits_for_metrics_with_rouge_passthrough():
    logits = torch.tensor([[[0.0, 1.0], [2.0, 0.0]]])
    rouge = torch.tensor([[0.5]])
    teacher_forced, scores = preprocess_logits_for_metrics_with_rouge(
        (logits, rouge), labels=None)
    torch.testing.assert_close(teacher_forced, logits.argmax(dim=-1))
    torch.testing.assert_close(scores, rouge)
    plain = preprocess_logits_for_metrics_with_rouge(logits, labels=None)
    torch.testing.assert_close(plain, logits.argmax(dim=-1))


def test_rouge_augmented_compute_metrics_adds_mean_rouge():
    tokenizer = FakeTokenizer({1: "red", 2: "car"})
    # compute_metrics_fn compares predictions[..., :-1] against labels[..., 1:]
    # (causal shift), so the argmax must equal the NEXT token: 2 for labels [1,2].
    predictions = np.array([[2, 2], [2, 2]], dtype=np.int64)
    labels = np.array([[1, 2], [1, 2]], dtype=np.int64)
    inputs = np.array([[11, 12], [21, 22]], dtype=np.int64)
    rouge = np.array([[1.0], [0.0]], dtype=np.float64)
    eval_pred = SimpleNamespace(
        predictions=(predictions, rouge), label_ids=labels, inputs=inputs)
    metrics = rouge_augmented_compute_metrics(eval_pred, ignore_token_ids=[], tokenizer=tokenizer)
    assert metrics["token_accuracy"] == pytest.approx(1.0)
    assert metrics["exact_match"] == pytest.approx(1.0)
    assert metrics["rouge_l_f1"] == pytest.approx(0.5)


def test_rouge_augmented_compute_metrics_without_rouge():
    tokenizer = FakeTokenizer({1: "red", 2: "car"})
    # Causal shift: predictions[..., :-1] must match labels[..., 1:] -> 2.
    predictions = np.array([[2, 2]], dtype=np.int64)
    labels = np.array([[1, 2]], dtype=np.int64)
    inputs = np.array([[11, 12]], dtype=np.int64)
    eval_pred = SimpleNamespace(predictions=predictions, label_ids=labels, inputs=inputs)
    metrics = rouge_augmented_compute_metrics(eval_pred, ignore_token_ids=[], tokenizer=tokenizer)
    assert metrics["token_accuracy"] == pytest.approx(1.0)
    assert "rouge_l_f1" not in metrics
