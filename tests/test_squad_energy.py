import ast
from pathlib import Path

from transformers import HfArgumentParser

from run_gradmemgpt_on_squad import ExperimentArgs


def test_squad_max_context_length_argument():
    parser = HfArgumentParser(ExperimentArgs)
    required = ['--exp_path', 'unused', '--per_device_batch_size', '1']
    assert parser.parse_args_into_dataclasses(required)[0].max_context_length is None
    args = parser.parse_args_into_dataclasses(required + ['--max_context_length', '512'])[0]
    assert args.max_context_length == 512


def test_squad_energy_arguments_forwarded_to_config():
    args = HfArgumentParser(ExperimentArgs).parse_args_into_dataclasses([
        '--exp_path', 'unused', '--per_device_batch_size', '1',
        '--write_objective', 'energy', '--energy_rank_weight', '0.2',
        '--use_layerwise_energy', 'true', '--energy_memory_search_radius_scale', '0.5',
    ])[0]
    assert args.write_objective == 'energy'
    assert args.energy_rank_weight == 0.2
    assert args.use_layerwise_energy is True
    assert args.energy_memory_search_radius_scale == 0.5

    source = ast.parse(Path('run_gradmemgpt_on_squad.py').read_text())
    config = next(node for node in ast.walk(source) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == 'GradMemGPTConfig')
    forwarded = {item.arg for item in config.keywords}
    assert {'write_objective', 'energy_rank_weight', 'use_layerwise_energy',
            'energy_memory_search_radius_scale'} <= forwarded
