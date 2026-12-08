"""Backend-specific SQuAD run names, without launching training."""
import os
from pathlib import Path
import shlex
import subprocess

import pytest


SCRIPTS = [
    "scripts/run_gradmemgpt_on_squad_ext.sh",
    "scripts/run_energygradmem_on_squad.sh",
    "scripts/run_support_distillation_on_squad.sh",
]


def memory_name(script, backend, tokens, **overrides):
    text = Path(script).read_text()
    # Execute only the naming block, never the launcher's training command.
    block = text.split('case "$MEMORY_BACKEND" in', 1)[1].split("esac", 1)[0]
    env = {
        **os.environ, "RUN_NAME": "experiment", "MEMORY_BACKEND": backend,
        "N_MEM_TOKENS": str(tokens), "LORA_MEM_R": "16", "LORA_MEM_ALPHA": "32",
        "LORA_MEM_PLACEMENT": "between_layers", "LORA_MEM_DROPOUT": "0.0",
        "LORA_MEM_LAYERS": "all", "LORA_MEM_TARGET_MODULES": "None",
        "KV_MEM_LAYERS": "all", **overrides,
    }
    return subprocess.run(
        ["bash", "-eu", "-c",
         'case "$MEMORY_BACKEND" in' + block + 'esac\nprintf "%s" "$RUN_NAME"'],
        env=env, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_lora_name_ignores_token_count(script):
    name = memory_name(script, "lora", 7)
    assert name == memory_name(script, "lora", 19)
    assert "mem7" not in name
    assert "r16a32_between_layers" in name
    assert name != memory_name(script, "lora", 7, LORA_MEM_R="8")
    assert name != memory_name(script, "lora", 7, LORA_MEM_LAYERS="0,2")
    assert name != memory_name(script, "lora", 7, LORA_MEM_TARGET_MODULES="q_proj,v_proj")


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("backend", ["prefix", "kv_cache"])
def test_token_memory_names_ignore_lora_parameters(script, backend):
    name = memory_name(script, backend, 7)
    assert "mem7" in name
    assert name != memory_name(script, backend, 19)
    assert name == memory_name(script, backend, 7, LORA_MEM_R="8",
                               LORA_MEM_LAYERS="0,2", LORA_MEM_DROPOUT="0.1")
    if backend == "kv_cache":
        assert name != memory_name(script, backend, 7, KV_MEM_LAYERS="0,2")


@pytest.mark.parametrize("backend", ["prefix", "lora", "kv_cache"])
def test_grouped_launcher_full_run_name(backend):
    result = subprocess.run(
        ["bash", SCRIPTS[0]],
        env={**os.environ, "DRY_RUN": "true", "MEMORY_BACKEND": backend,
             "N_MEM_TOKENS": "19"},
        capture_output=True, text=True, check=True)
    command = shlex.split(result.stdout.splitlines()[0])
    path = command[command.index("--exp_path") + 1]
    assert f"_mq_{backend}_" in path
    assert ("mem19" in path) == (backend != "lora")


@pytest.mark.parametrize("cap", ["0", "4"])
def test_grouped_launcher_question_cap(cap):
    result = subprocess.run(
        ["bash", SCRIPTS[0]],
        env={**os.environ, "DRY_RUN": "true", "MAX_Q_PER_PASSAGE": cap, "TBS": "64"},
        capture_output=True, text=True, check=True,
    )
    command = shlex.split(result.stdout.splitlines()[0])
    assert command[command.index("--max_q_per_passage") + 1] == cap
    assert command[command.index("--total_batch_size") + 1] == "64"
    assert ("_maxq4" in command[command.index("--exp_path") + 1]) == (cap == "4")


@pytest.mark.parametrize("objective,method", [
    ("reconstruction", "gradmem"),
    ("energy", "energygradmem"),
    ("energy_with_reconstruction", "energygradmem"),
])
def test_grouped_launcher_objective_prefix(objective, method):
    result = subprocess.run(
        ["bash", SCRIPTS[0]],
        env={**os.environ, "DRY_RUN": "true", "WRITE_OBJECTIVE": objective,
             "MEMORY_BACKEND": "prefix"},
        capture_output=True, text=True, check=True)
    command = shlex.split(result.stdout.splitlines()[0])
    path = Path(command[command.index("--exp_path") + 1])
    name = path.parent.name
    assert name.startswith(f"{method}_")
    assert "_energy_" not in name
    assert ("_recon" in name) == (objective == "energy_with_reconstruction")
