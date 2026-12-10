"""Answer EOS must be supervised and distinct from padding by position."""
import importlib
import os
import subprocess

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from squad_ext import PassageQACollator, build_left_padded_prefix
from squad_utils import tokenize_answer_sequences


def make_tokenizer(padding_side="right", automatic_eos=False):
    vocab = {"[UNK]": 0, "[EOS]": 1, "context": 2, "question": 3,
             "answer": 4, "long": 5, "Question": 6, "Answer": 7, ":": 8}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    if automatic_eos:
        backend.post_processor = TemplateProcessing(
            single="$A [EOS]", special_tokens=[("[EOS]", 1)])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="[EOS]", pad_token="[EOS]",
        unk_token="[UNK]", padding_side=padding_side)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("automatic_eos", [False, True])
def test_terminal_eos_with_shared_pad_id(side, automatic_eos):
    tokenizer = make_tokenizer(side, automatic_eos)
    encoded = tokenize_answer_sequences(
        tokenizer, ["question answer", "question long long answer"],
        padding=True, pad_to_multiple_of=8, return_tensors="pt",
        return_offsets_mapping=True, add_special_tokens=True)
    assert encoded["input_ids"].shape == (2, 8)
    for ids, mask, eos in zip(encoded["input_ids"], encoded["attention_mask"],
                              encoded["eos_mask"]):
        active = ids[mask.bool()]
        assert active[-1] == tokenizer.eos_token_id
        assert (active == tokenizer.eos_token_id).sum() == 1
        assert eos.sum() == 1
        assert torch.all(mask[eos] == 1)


@pytest.mark.parametrize("module_name", [
    "run_gradmemgpt_on_squad", "run_gpt2_on_squad",
    "run_gradmemgpt_on_squad_cq_a", "run_gradmemgpt_on_squad_qc_a",
    "run_rmt_on_squad", "run_support_distillation_on_squad",
])
@pytest.mark.parametrize("add_eos", [True, False])
def test_flat_collators_supervise_eos(module_name, add_eos):
    tokenizer = make_tokenizer()
    batch = [
        {"context": "context ", "query": "question ", "target": "answer"},
        {"context": "context ", "query": "question ", "target": "long long answer"},
    ]
    output = importlib.import_module(module_name).collate_fn(batch, tokenizer, add_eos=add_eos)
    for labels in output["labels"]:
        target = labels[labels != -100]
        assert target[-1] == (tokenizer.eos_token_id if add_eos else 4)
        assert (target == tokenizer.eos_token_id).sum() == int(add_eos)
        assert (labels == -100).any()
    if module_name == "run_gpt2_on_squad":
        assert torch.all(output["attention_mask"][output["labels"] == 1] == 1)


@pytest.mark.parametrize("add_eos", [True, False])
def test_grouped_collator_keeps_context_and_generation_prefix_unchanged(add_eos):
    tokenizer = make_tokenizer()
    passages = [{"id": "p", "context": "context", "qas": [
        {"id": "q", "question": "question", "answers": {"text": ["answer"]}},
    ]}]
    output = PassageQACollator(tokenizer, add_eos=add_eos)(passages)
    ids, labels = output["input_ids"], output["labels"]
    assert labels[labels != -100].tolist() == ([4, 1] if add_eos else [4])
    expected = tokenizer(["context"], padding=True, pad_to_multiple_of=8,
                         return_tensors="pt")["input_ids"]
    torch.testing.assert_close(ids["context_input_ids"], expected)
    prefix, mask = build_left_padded_prefix(ids["query_input_ids"], labels, 1)
    assert not (prefix[mask.bool()] == 1).any()


@pytest.mark.parametrize("add_eos", [True, False])
def test_selfdistill_supervises_terminal_eos(add_eos):
    from run_local_task_selfdistill_on_squad_ext import encode_rows
    ids, attention, target = encode_rows(
        make_tokenizer(), ["question answer"], [(9, 15)], "cpu", add_eos=add_eos)
    assert ids[target.bool()].tolist() == ([4, 1] if add_eos else [4])
    assert torch.all(attention[target.bool()] == 1)


def test_eos_extends_batch_at_padding_multiple_boundary():
    tokenizer = make_tokenizer()
    encoded = tokenize_answer_sequences(
        tokenizer, ["answer " * 8, "answer"], padding=True,
        pad_to_multiple_of=8, return_tensors="pt", return_offsets_mapping=True)
    assert encoded["input_ids"].shape == (2, 16)
    assert encoded["attention_mask"].sum(dim=1).tolist() == [9, 2]
    assert encoded["eos_mask"].nonzero().tolist() == [[0, 8], [1, 1]]


def test_missing_eos_is_rejected():
    tokenizer = make_tokenizer()
    tokenizer.eos_token = None
    with pytest.raises(ValueError, match="EOS token"):
        tokenize_answer_sequences(tokenizer, ["answer"])


@pytest.mark.parametrize("module_name", [
    "run_gradmemgpt_on_squad", "run_gradmemgpt_on_squad_ext",
    "run_gpt2_on_squad", "run_rmt_on_squad",
    "run_gradmemgpt_on_squad_cq_a", "run_gradmemgpt_on_squad_qc_a",
    "run_support_distillation_on_squad", "run_lora_baseline_on_squad_ext",
    "run_local_task_selfdistill_on_squad_ext",
])
def test_add_eos_cli_default_and_override(module_name):
    from transformers import HfArgumentParser
    args_type = importlib.import_module(module_name).ExperimentArgs
    parser = HfArgumentParser(args_type)
    required = ["--exp_path", "unused"]
    if "per_device_batch_size" in args_type.__dataclass_fields__:
        required += ["--per_device_batch_size", "1"]
    assert parser.parse_args_into_dataclasses(required)[0].add_eos is True
    assert parser.parse_args_into_dataclasses(required + ["--add_eos", "false"])[0].add_eos is False


@pytest.mark.parametrize("enabled,tag", [("true", "_eos_"), ("false", None)])
@pytest.mark.parametrize("script", [
    "scripts/run_gradmemgpt_on_squad_ext.sh",
    "scripts/run_lora_baseline_on_squad_ext.sh",
    "scripts/run_local_task_selfdistill_on_squad_ext.sh",
])
def test_launcher_eos_toggle(script, enabled, tag):
    result = subprocess.run(
        ["bash", script], env={**os.environ, "DRY_RUN": "true", "ADD_EOS": enabled},
        capture_output=True, text=True, check=True)
    if tag:
        expected = "_eot_" if script == "scripts/run_gradmemgpt_on_squad_ext.sh" else tag
        assert expected in result.stdout
    else:
        assert "_eos_" not in result.stdout
        assert "noeos" not in result.stdout
        assert "__bs_" not in result.stdout
        assert "__seed_" not in result.stdout
    assert f"--add_eos {enabled}" in result.stdout


@pytest.mark.parametrize("add_eos", [True, False])
def test_support_episodes_toggle(add_eos):
    from support_distillation import collate_episodes
    batch = [{"context": "context", "query": "question ", "target": "answer",
              "support_queries": ["question "], "support_targets": ["answer"]}]
    output = collate_episodes(batch, make_tokenizer(), add_eos=add_eos)
    expected = [4, 1] if add_eos else [4]
    for labels in (output["labels"], output["input_ids"]["support_labels"]):
        assert labels[labels.ne(-100)].tolist() == expected


@pytest.mark.parametrize("automatic_eos", [False, True])
def test_gemma_answers_supervise_end_of_turn_instead_of_eos(automatic_eos):
    tokenizer = make_tokenizer(automatic_eos=automatic_eos)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<end_of_turn>"]})
    eot = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    encoded = tokenize_answer_sequences(tokenizer, ["question answer"],
        padding=True, return_tensors="pt", return_offsets_mapping=True)
    active = encoded["input_ids"][encoded["attention_mask"].bool()]
    assert active[-1].item() == eot
    assert tokenizer.eos_token_id not in active.tolist()
    assert encoded["input_ids"][encoded["eos_mask"]].tolist() == [eot]
    passage = {"context":"context", "qas":[{"id":"q", "question":"question",
               "answers":{"text":["answer"]}}]}
    batch = PassageQACollator(tokenizer)([passage])
    assert batch["labels"][batch["labels"].ne(-100)].tolist() == [4, eot]
