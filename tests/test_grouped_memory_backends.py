from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig

from grad_memgpt import GradMemGPT, GradMemGPTConfig
from squad_ext import passage_metric_counts


def make_model(memory_backend, grad_mode="second", **kwargs):
    torch.manual_seed(123)
    base = LlamaConfig(
        vocab_size=31, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, pad_token_id=0, attention_dropout=0.0,
    )
    return GradMemGPT(GradMemGPTConfig(
        base_config=base, memory_backend=memory_backend, n_mem_tokens=2,
        K=1, lr=0.1, grad_mode=grad_mode, attn_implementation="eager",
        lora_mem_r=2, lora_mem_alpha=4, **kwargs,
    ))


def grouped_batch():
    # Unequal questions per passage, interleaved owners, unequal answer lengths.
    inputs = {
        "context_input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "query_input_ids": torch.tensor([[9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]),
        "query_passage_indices": torch.tensor([1, 0, 1]),
    }
    labels = inputs["query_input_ids"].clone()
    labels[:, :2] = -100
    labels[0, 2] = -100
    return inputs, labels


@pytest.mark.forward
@pytest.mark.all
@pytest.mark.parametrize("memory_backend", ["prefix", "lora", "kv_cache"])
@pytest.mark.parametrize("grad_mode", ["none", "first", "second"])
@pytest.mark.parametrize("objective", ["reconstruction", "energy", "energy_with_reconstruction"])
def test_grouped_matches_independent_predictions_loss_and_gradients(memory_backend, grad_mode, objective):
    model = make_model(memory_backend, grad_mode, write_objective=objective)
    inputs, labels = grouped_batch()
    backend = model.memory_backend_impl
    with patch.object(backend, "build_write_inputs", wraps=backend.build_write_inputs) as write:
        result = model(inputs, labels=labels, return_mem=True)
    # Extra WRITE evaluations collect diagnostics, but never duplicate passages
    # into the question batch for writing.
    assert write.call_count >= model.K
    assert all(call.args[1]["lm_labels"].size(0) == 2 for call in write.call_args_list)
    assert result["inner_loop_stats"]["write_steps"] == model.K
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    grouped_gradients = {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }
    model.zero_grad(set_to_none=True)
    owners = inputs["query_passage_indices"]
    losses = []
    for question, owner in enumerate(owners.tolist()):
        single = {
            "context_input_ids": inputs["context_input_ids"][owner:owner + 1],
            "query_input_ids": inputs["query_input_ids"][question:question + 1],
        }
        reference = model(single, labels=labels[question:question + 1])
        torch.testing.assert_close(result["predictions"][question], reference["predictions"][0])
        # Mean passages(mean questions(mean answer tokens)).
        losses.append(reference["loss"] / (2 * int((owners == owner).sum())))
    reference_loss = sum(losses)
    torch.testing.assert_close(result["loss"], reference_loss)
    reference_loss.backward()
    for name, param in model.named_parameters():
        if name in grouped_gradients:
            assert param.grad is not None, name
            torch.testing.assert_close(grouped_gradients[name], param.grad, atol=2e-5, rtol=2e-4)
        else:
            assert param.grad is None, name


@pytest.mark.forward
@pytest.mark.all
@pytest.mark.parametrize("objective", ["reconstruction", "energy", "energy_with_reconstruction"])
@pytest.mark.parametrize("projection", ["none", "proj", "per_sample"])
def test_grouped_prefix_energy_controls_and_projection(objective, projection):
    model = make_model(
        "prefix", write_objective=objective, n_ctrl_tokens=1, mem_proj_mode=projection,
        use_mem_proj=projection != "none",
    )
    inputs, labels = grouped_batch()
    result = model(inputs, labels=labels, return_mem=True)
    assert result["mem"].shape == (2, 2, 16)
    assert result["predictions"].shape == (3, 5, 31)
    result["loss"].backward()
    assert model.mem.grad is not None
    assert torch.isfinite(model.mem.grad).all()
    assert model.mem.grad.abs().sum() > 0
    if objective != "reconstruction":
        energy_gradients = [
            param.grad for name, param in model.named_parameters()
            if "energy_head" in name and param.grad is not None
        ]
        assert energy_gradients
        assert all(torch.isfinite(gradient).all() for gradient in energy_gradients)
        assert sum(gradient.abs().sum() for gradient in energy_gradients) > 0
    # Evaluation must still perform WRITE while not constructing a meta-graph.
    model.eval()
    model.grad_mode = "none"
    with torch.no_grad():
        evaluated = model(inputs, labels=labels)
    assert torch.isfinite(evaluated["loss"])


@pytest.mark.parametrize("label_shift", [0, 1])
def test_grouped_metric_alignment(label_shift):
    labels = torch.tensor([[-100, 3, 4], [-100, -100, 5]])
    target = labels[:, label_shift:]
    logits = torch.zeros(2, target.size(1) + 1, 8)
    logits[:, :-1].scatter_(2, target.clamp_min(0).unsqueeze(-1), 10)
    counts = passage_metric_counts(logits, labels, torch.tensor([0, 0]), 1, label_shift=label_shift)
    torch.testing.assert_close(counts, torch.tensor([[3., 3., 2., 2.]], dtype=torch.float64))


@pytest.mark.parametrize("memory_backend", ["prefix", "lora", "kv_cache"])
def test_grouped_runner_accepts_all_backends(memory_backend):
    from run_gradmemgpt_on_squad_ext import ExperimentArgs, validate_args

    args = ExperimentArgs(
        exp_path="unused", per_device_batch_size=1, memory_backend=memory_backend,
        n_ctrl_tokens=1 if memory_backend == "prefix" else 0,
    )
    validate_args(args)


@pytest.mark.forward
@pytest.mark.all
@pytest.mark.parametrize("memory_backend", ["prefix", "lora", "kv_cache"])
def test_grouped_write_adapters_and_query_independent_memory(memory_backend):
    model = make_model(
        memory_backend, use_write_lora=True, write_lora_r=2,
        write_lora_alpha=4, write_objective="energy",
    )
    # Exercise multiple WRITE steps and intermediate grouped READs as well.
    model.K = 2
    model.last_K_second_order = 2
    model.intermediate_read_weight = 0.1
    inputs, labels = grouped_batch()
    result = model(inputs, labels=labels, return_mem=True)
    result["loss"].backward()
    adapter_gradients = [
        param.grad for name, param in model.named_parameters()
        if "lora_" in name and param.grad is not None
    ]
    assert adapter_gradients
    assert sum(gradient.abs().sum() for gradient in adapter_gradients) > 0
    changed_inputs = dict(inputs)
    changed_inputs["query_input_ids"] = (inputs["query_input_ids"] + 1) % 30 + 1
    changed = model(changed_inputs, labels=labels, return_mem=True)
    key = {"prefix": "mem", "lora": "lora_mem", "kv_cache": "kv_mem"}[memory_backend]
    if key == "mem":
        torch.testing.assert_close(result[key], changed[key])
    else:
        for slot, factors in result[key].items():
            for original, other in zip(factors, changed[key][slot]):
                torch.testing.assert_close(original, other)


@pytest.mark.forward
@pytest.mark.all
def test_grouped_prefix_memory_search_scores_passages_not_questions():
    model = make_model(
        "prefix", write_objective="energy", energy_memory_search_weight=0.1,
        energy_memory_search_num_samples=2,
    )
    inputs, labels = grouped_batch()
    result = model(inputs, labels=labels)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert model.mem.grad is not None
    assert torch.isfinite(model.mem.grad).all()
