from datasets import Dataset

from squad_ext import limit_training_questions


def test_training_question_cap_keeps_all_passages_and_a_fixed_subset():
    dataset = Dataset.from_list([
        {"passage_id": i, "qas": [{"id": f"{i}-{j}"} for j in range(count)]}
        for i, count in enumerate([8, 2, 4, 6])
    ])
    capped = limit_training_questions(dataset, 4, seed=143)
    assert capped["passage_id"] == dataset["passage_id"]
    assert [len(row["qas"]) for row in capped] == [4, 2, 4, 4]
    for original, selected in zip(dataset, capped):
        assert selected["qas"] == [qa for qa in original["qas"] if qa in selected["qas"]]
    assert capped[:] == limit_training_questions(dataset, 4, seed=143)[:]
    assert limit_training_questions(dataset, 0, seed=143) is dataset
