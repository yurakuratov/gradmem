"""Multi-reference generation scoring and eval plumbing for squad dev."""
import pytest
import torch
from transformers import GPT2Config

from augment_squad import squad_passages
from grad_memgpt import GradMemGPT, GradMemGPTConfig
from squad_ext import PassageQACollator, _get_rouge_scorer
from analysis_tools.squad_generation_eval import (
    aggregate, build_eval_passages, diagnostic_summary, evaluate, flatten_qas,
    score_generation,
)


class FakeCharTokenizer:
    """Char-level tokenizer with the interface PassageQACollator needs.

    One token per character (ids 1..90, pad 0), offsets per character; exact
    content is irrelevant for plumbing tests, lengths are easy to control.
    """
    pad_token_id = 0
    eos_token_id = 91
    padding_side = "right"

    @staticmethod
    def _ids(text):
        return [(ord(c) % 90) + 1 for c in text]

    def encode(self, text, add_special_tokens=True):
        return self._ids(text)

    def __call__(self, texts, add_special_tokens=True, padding=False,
                 pad_to_multiple_of=None, return_tensors=None,
                 return_offsets_mapping=False):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self._ids(t) for t in texts]
        max_len = max(len(s) for s in seqs)
        if pad_to_multiple_of:
            max_len = -(-max_len // pad_to_multiple_of) * pad_to_multiple_of
        out = {
            "input_ids": torch.tensor(
                [s + [0] * (max_len - len(s)) for s in seqs]),
            "attention_mask": torch.tensor(
                [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([
                [[i, i + 1] for i in range(len(s))]
                + [[0, 0]] * (max_len - len(s))
                for s in seqs
            ])
        return out

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def _row(qid, context, question, refs):
    return {
        "id": qid, "title": "T", "context": context, "question": question,
        "answers": {"text": list(refs), "answer_start": [0] * len(refs)},
    }


def _passages():
    return [
        {"id": "p1", "context": "Paris is the capital of France.",
         "qas": [
             {"id": "q1", "question": "Capital of France?",
              "answers": {"text": ["Paris", "the city of Paris"]}},
             {"id": "q2", "question": "Country?",
              "answers": {"text": ["France"]}},
         ]},
        {"id": "p2", "context": "Water boils at 100 degrees.",
         "qas": [
             {"id": "q3", "question": "Boiling point?",
              "answers": {"text": ["100 degrees", "100C", "100"]}},
         ]},
        {"id": "p3", "context": "The moon orbits the earth.",
         "qas": [
             {"id": "q4", "question": "Orbits what?",
              "answers": {"text": ["the earth"]}},
             {"id": "q5", "question": "What orbits?",
              "answers": {"text": ["the moon"]}},
             {"id": "q6", "question": "Which body?",
              "answers": {"text": ["moon"]}},
         ]},
    ]


def test_score_generation_takes_max_over_references():
    scorer = _get_rouge_scorer()
    # Match only on the SECOND reference: EM/F1/ROUGE must all credit it.
    scores = score_generation("broncos", ["Denver Broncos", "the Broncos"], scorer)
    assert scores["em"] == 1.0
    assert scores["token_f1"] == 1.0
    # ROUGE-L F1 vs "the Broncos": LCS=1 over 1 predicted / 2 target tokens -> 2/3.
    assert scores["rouge_l_f1"] == pytest.approx(2 / 3)
    assert scores["n_references"] == 2
    # Match on the first reference only.
    scores = score_generation("nonsense answer", ["Denver Broncos", "xqz"], scorer)
    assert scores["em"] == 0.0
    assert scores["token_f1"] == 0.0
    # Best reference, not the first: rouge vs the matching ref is perfect.
    scores = score_generation("the earth", ["moon rock", "the earth"], scorer)
    assert scores["rouge_l_f1"] == pytest.approx(1.0)
    assert scores["em"] == 1.0


def test_score_generation_dedups_and_validates_references():
    scorer = _get_rouge_scorer()
    scores = score_generation("Paris", ["Paris", " Paris ", "Paris"], scorer)
    assert scores["n_references"] == 1
    assert scores["em"] == 1.0
    with pytest.raises(ValueError, match="at least one"):
        score_generation("x", ["  ", ""], scorer)


def test_build_eval_passages_caps_contexts_and_keeps_all_references():
    rows = [
        _row("a1", "short context", "Q1?", ["Paris", "the city of Paris"]),
        _row("a2", "short context", "Q2?", ["France"]),
        _row("b1", "x" * 300, "Q3?", ["dropped answer"]),
        _row("c1", "another short", "Q4?", ["100", "100C", "100 degrees"]),
    ]
    passages, stats = build_eval_passages(rows, FakeCharTokenizer(), 256)
    assert stats == {
        "source_rows": 4, "source_contexts": 3, "passages": 2,
        "questions": 3, "dropped_questions": 1,
        "dropped_contexts_over_cap": 1, "max_context_tokens": 256,
    }
    kept_refs = {
        qa["id"]: [t.strip() for t in qa["answers"]["text"]]
        for p in passages for qa in p["qas"]
    }
    assert kept_refs["a1"] == ["Paris", "the city of Paris"]
    assert kept_refs["c1"] == ["100", "100C", "100 degrees"]
    assert "b1" not in kept_refs
    # The 256-cap boundary: exactly-256 kept, 257 dropped.
    edge, edge_stats = build_eval_passages(
        [_row("e1", "y" * 256, "Q?", ["a"]), _row("e2", "z" * 257, "Q?", ["b"])],
        FakeCharTokenizer(), 256)
    assert edge_stats["passages"] == 1 and edge_stats["dropped_questions"] == 1
    assert edge[0]["id"] == "e1"


def test_flatten_qas_matches_collator_order():
    passages = _passages()
    batch = PassageQACollator(FakeCharTokenizer())(passages)
    owners = batch["input_ids"]["query_passage_indices"]
    records = flatten_qas(passages)
    assert len(records) == owners.numel() == 6
    for i, record in enumerate(records):
        assert record["passage_owner"] == int(owners[i])
    # QA-within-passage order is preserved verbatim (no sorting/dedup).
    assert [r["qa_id"] for r in records] == ["q1", "q2", "q3", "q4", "q5", "q6"]


def test_aggregate_breaks_down_by_reference_count():
    records = [
        {"em": 1.0, "token_f1": 1.0, "rouge_l_f1": 1.0, "n_references": 1},
        {"em": 0.0, "token_f1": 0.0, "rouge_l_f1": 0.0, "n_references": 1},
        {"em": 1.0, "token_f1": 0.5, "rouge_l_f1": 0.25, "n_references": 2},
    ]
    out = aggregate(records)
    assert out["overall"]["questions"] == 3
    assert out["overall"]["em"] == pytest.approx(2 / 3)
    assert out["single_reference"] == {
        "questions": 2, "em": 0.5, "token_f1": 0.5, "rouge_l_f1": 0.5}
    assert out["multi_reference"] == {
        "questions": 1, "em": 1.0, "token_f1": 0.5, "rouge_l_f1": 0.25}


def test_diagnostic_summary_flags_prefix_answers_and_rambles():
    records = [
        # Leading span equals the reference, then the model rambles on.
        {"generated": "the earth orbits the sun and keeps going on and on",
         "references": ["the earth"]},
        # Genuinely wrong answer.
        {"generated": "wrong", "references": ["paris", "the city of paris"]},
        # Generation shorter than the reference: not a complete leading ref.
        {"generated": "castles", "references": ["castles and vineyards"]},
        # Reference that normalizes to nothing (article-only) cannot prefix-match.
        {"generated": "whatever", "references": ["the"]},
        # Matches only the SECOND reference as a leading span.
        {"generated": "the city of paris is great",
         "references": ["france", "the city of paris"]},
    ]
    out = diagnostic_summary(records, max_new_tokens=32)
    assert out["questions"] == 5
    # Hits: records 1 and 5 only (prefix must contain a whole reference).
    assert out["prefix_em"] == pytest.approx(2 / 5)
    # Truncated F1: 1.0 (exact leading ref), 0.0, 0.5 (1 of 3 ref tokens),
    # 0.0 (empty normalized ref), 1.0.
    assert out["truncated_token_f1"] == pytest.approx((1.0 + 0.0 + 0.5 + 0.0 + 1.0) / 5)
    assert out["generation_words"]["max"] == 11  # record 1 has 11 words
    # String-only mode: no token/cap keys.
    assert "at_cap_share" not in out and "generation_tokens" not in out
    with pytest.raises(ValueError, match="max_new_tokens"):
        diagnostic_summary(records, tokenizer=object())
    with pytest.raises(ValueError, match="at least one"):
        diagnostic_summary([])


def test_evaluate_end_to_end_tiny_model():
    torch.manual_seed(0)
    base_config = GPT2Config(
        vocab_size=101, n_embd=64, n_layer=2, n_head=4,
        n_positions=128, n_ctx=128)
    model_config = GradMemGPTConfig(
        base_config=base_config, memory_backend="lora", n_mem_tokens=4, K=1,
        lr=0.01, use_adam=False, grad_mode="none", use_mem_proj=False,
        mem_proj_mode="none", use_write_head=False, attn_implementation="eager",
        lora_mem_placement="between_layers", lora_mem_layers="all",
        lora_mem_r=4, lora_mem_alpha=8,
    )
    model = GradMemGPT(model_config)
    model.read_model.config.pad_token_id = 0
    tokenizer = FakeCharTokenizer()

    passages = _passages()[:2]  # 3 QAs
    records = flatten_qas(passages)
    model.grad_mode = "second"  # evaluate must restore whatever it finds
    generated = evaluate(
        model, tokenizer, passages, device=torch.device("cpu"),
        batch_size=1, max_new_tokens=3,
    )
    assert model.grad_mode == "second"
    assert len(generated) == len(records) == 3
    assert all(isinstance(text, str) for text in generated)

    # Full scoring path over the generated strings.
    scorer = _get_rouge_scorer()
    for record, text in zip(records, generated):
        scores = score_generation(text, record["references"], scorer)
        assert 0.0 <= scores["em"] <= 1.0
        assert 0.0 <= scores["token_f1"] <= 1.0
        assert 0.0 <= scores["rouge_l_f1"] <= 1.0
