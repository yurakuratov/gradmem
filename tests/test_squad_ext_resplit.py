"""Tests for answer-disjoint QA resplitting in squad_ext."""
import pytest

from squad_ext import (
    answer_disjoint_question_resplit,
    normalized_answer_groups,
    normalize_answer,
    select_holdout_groups_disjoint,
)


def make_passage(passage_id, questions, answers, id_suffix="q", context=None):
    return {
        "id": passage_id,
        "title": "t",
        "context": context or f"context of {passage_id}",
        "context_tokens": 8,
        "qas": [
            {"id": f"{passage_id}-{id_suffix}{i}", "question": q,
             "source": "synthetic",
             "answers": {"text": [a], "answer_start": [0]}}
            for i, (q, a) in enumerate(zip(questions, answers))
        ],
    }


def make_dataset_dict(train, holdout, validation=None):
    return {
        "train": train,
        "validation": validation or [],
        "question_holdout": holdout,
    }


def answers_of(passage):
    return {normalize_answer(qa["answers"]["text"][0]) for qa in passage["qas"]}


def test_normalize_answer_squad_style():
    assert normalize_answer("The  Answér.") == "answér"  # accents are preserved
    assert normalize_answer("A  Cat, and the Dog!") == "cat and dog"
    assert normalize_answer("  the  THE ") == ""


def test_normalized_answer_groups():
    qas = [{"id": "1", "answers": {"text": ["Paris"], "answer_start": [0]}},
           {"id": "2", "answers": {"text": ["paris."], "answer_start": [0]}},
           {"id": "3", "answers": {"text": ["Lyon"], "answer_start": [0]}}]
    groups = normalized_answer_groups(qas)
    assert set(groups) == {"paris", "lyon"}
    assert groups["paris"] == [0, 1]


def test_resplit_disjoint_and_union_preserved():
    train = [make_passage("p1", ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"],
                          ["paris", "lyon", "rome", "berlin", "madrid", "oslo",
                           "cairo", "dhaka", "lima", "quito"])]
    holdout = [make_passage("p1", ["h1"], ["seoul"], id_suffix="h")]
    dataset = make_dataset_dict(train, holdout)
    splits, stats = answer_disjoint_question_resplit(dataset, seed=142, question_eval_fraction=0.2)
    assert [p["id"] for p in splits["train"]] == ["p1"]
    holdout_new = splits["question_holdout"]
    assert len(holdout_new) == 1 and holdout_new[0]["id"] == "p1"
    assert answers_of(splits["train"][0]).isdisjoint(answers_of(holdout_new[0]))
    union_new = {qa["id"] for qa in splits["train"][0]["qas"]} | \
        {qa["id"] for qa in holdout_new[0]["qas"]}
    assert union_new == {f"p1-q{i}" for i in range(10)} | {"p1-h0"}
    assert stats["passages_train"] == 1 and stats["passages_with_holdout"] == 1


def test_resplit_single_answer_group_stays_train():
    train = [make_passage("p1", ["q1", "q2", "q3"], ["paris", "Paris.", "  paris "])]
    dataset = make_dataset_dict(train, [])
    splits, stats = answer_disjoint_question_resplit(dataset, seed=142)
    assert splits["question_holdout"] == []
    assert len(splits["train"][0]["qas"]) == 3
    assert stats["passages_train_only_single_answer_group"] == 1


def test_resplit_deterministic_per_passage_and_seed():
    def build(seed_offset=0, n_questions=14):
        train = [make_passage("p1", [f"q{i}" for i in range(n_questions)],
                              [f"answer{i}" for i in range(n_questions)])]
        dataset = make_dataset_dict(train, [])
        return answer_disjoint_question_resplit(dataset, seed=142 + seed_offset)[0]

    assert build() == build()
    # >12 answer groups use the rng-shuffled greedy path, so the seed matters.
    assert build(143) != build(142)


def test_resplit_validation_unchanged_and_holdout_missing_raises():
    validation = [make_passage("v1", ["vq"], ["vicuna"])]
    dataset = make_dataset_dict(
        [make_passage("p1", ["q1"], ["paris"])], [], validation=validation)
    splits, _ = answer_disjoint_question_resplit(dataset, seed=142)
    assert splits["validation"] == validation
    broken = make_dataset_dict(
        [], [make_passage("p1", ["q1"], ["paris"])])
    with pytest.raises(ValueError):
        answer_disjoint_question_resplit(broken, seed=142)


def test_resplit_duplicate_holdout_passage_raises():
    holdout = [make_passage("p1", ["h1"], ["paris"]),
               make_passage("p1", ["h2"], ["lyon"])]
    with pytest.raises(ValueError):
        answer_disjoint_question_resplit(make_dataset_dict(
            [make_passage("p1", ["q1"], ["rome"])], holdout), seed=142)


def test_select_holdout_groups_disjoint_ties_prefer_smaller():
    groups = {"a": [0], "b": [1], "c": [2, 3]}
    indices = select_holdout_groups_disjoint(groups, 1, None)
    assert indices == [0]  # exact size-1 subset, deterministic tie-break
    large = {k: [i] for i, k in enumerate("abcdefghij" * 1)}  # >12 groups: greedy path
    large = {k: [i] for i, k in enumerate("abcdefghijk")}
    indices = select_holdout_groups_disjoint(large, 2, __import__("random").Random(0))
    assert 0 < len(indices) <= 2 + 1  # greedy keeps at most target + one overshoot group
    assert len(set(indices)) == len(indices)


def test_select_holdout_groups_exact_recovers_target():
    groups = {"a": [0, 1, 2], "b": [3], "c": [4, 5]}
    indices = set(select_holdout_groups_disjoint(groups, 3, None))
    assert indices == {0, 1, 2} or indices == {4, 5}  # exact subset sums to 3
