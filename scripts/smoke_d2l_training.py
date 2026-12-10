"""One finite optimizer update per objective on identical released D2L QAs."""
import gc
import json
from pathlib import Path
import random
import os
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoTokenizer
from d2l_data import D2LCollator
from run_gradmemgpt_on_squad_ext import ExperimentArgs, build_model, validate_args


def main():
    subprocess.run(['nvidia-smi'], check=True)
    root = Path(os.environ['JOBS_DATA_DIR']) / 'd2l'
    files = sorted(f for f in root.rglob('*.parquet') if 'fw_qa' in str(f) and '_val_' not in f.name)
    random.Random(143).shuffle(files)
    n_contexts = int(os.environ.get('SMOKE_CONTEXTS', '2'))
    max_questions = int(os.environ.get('SMOKE_MAX_QUESTIONS', '2'))
    max_context_tokens = int(os.environ.get('SMOKE_MAX_CONTEXT_TOKENS', '384'))
    if n_contexts < 1 or max_questions < 1:
        raise ValueError('Smoke batch dimensions must be positive')
    passages, seen = [], set()
    for path in files:
        added = False
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                key = tuple(row['ctx_ids'])
                if key in seen or not 16 <= len(key) <= max_context_tokens:
                    continue
                if not all(len(q) <= 256 for q in row['input_ids'][:max_questions]):
                    continue
                seen.add(key)
                passages.append(row)
                added = True
                print('SMOKE SOURCE', path, 'context_tokens', len(key), flush=True)
                break
            if added:
                break
        if len(passages) >= n_contexts:
            break
    if len(passages) != n_contexts:
        raise ValueError(f'Need {n_contexts} distinct eligible contexts')
    tokenizer = AutoTokenizer.from_pretrained('google/gemma-2-2b-it', padding_side='right')
    results = []
    precision = os.environ.get('SMOKE_PRECISION', 'bf16')
    if os.environ.get('SMOKE_ANOMALY') == 'true':
        torch.autograd.set_detect_anomaly(True)
    rank = int(os.environ.get('SMOKE_MEMORY_R', '16'))
    alpha = int(os.environ.get('SMOKE_MEMORY_ALPHA', '32'))
    for objective in os.environ.get('SMOKE_OBJECTIVES', 'ce kl').split():
        transformers.set_seed(143)
        args = ExperimentArgs(
            exp_path=f'./runs/smoke_{objective}', per_device_batch_size=1,
            pretrained_model='google/gemma-2-2b-it', base_model=None,
            dataset_format='d2l', outer_objective=objective,
            memory_backend='lora', lora_mem_placement='between_layers', lora_mem_r=rank,
            lora_mem_alpha=alpha, K=1, K_sampling=False, inner_lr=0.4,
            last_K_second_order=1, freeze_backbone=True, write_objective='energy',
            use_write_lora=True, write_lora_r=8, write_lora_alpha=16,
            grad_mode='second', attn_implementation='eager',
            use_gradient_checkpointing=False, inner_clip_norm=1.0,
        )
        validate_args(args)
        model = build_model(args, tokenizer).cuda().train()
        trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        print('TRAINABLE', sum(p.numel() for _,p in trainable), 'PARAMETER TENSORS', len(trainable), flush=True)
        # Fail if the READ backbone is accidentally trainable; permitted WRITE
        # LoRA and fast initialization/energy parameters are outside base weights.
        unexpected = [n for n,p in trainable if '.base_layer.' in n or ('embed_tokens.weight' in n)]
        if unexpected:
            raise AssertionError(f'Unexpected trainable backbone parameters: {unexpected}')
        optimizer = torch.optim.AdamW([p for _,p in trainable], lr=1e-4)
        optimizer.zero_grad()
        torch.cuda.reset_peak_memory_stats()
        losses = []
        for row in passages:
            batch = D2LCollator(tokenizer, objective, max_questions)([row])
            def move(value):
                return {k:move(v) for k,v in value.items()} if isinstance(value,dict) else value.cuda()
            batch = move(batch)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                output = model(**batch)
                loss = output['loss'] / len(passages)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{objective}: nonfinite forward loss')
            loss.backward()
            losses.append(loss.item()*len(passages))
            del loss, output, batch
        bad = [n for n,p in trainable if p.grad is not None and not torch.isfinite(p.grad).all()]
        if bad:
            raise FloatingPointError(f'{objective}: {len(bad)} nonfinite pre-clip gradients, first={bad[:3]}')
        norm = torch.nn.utils.clip_grad_norm_([p for _,p in trainable], 1.0, error_if_nonfinite=True)
        optimizer.step()
        if any(not torch.isfinite(p).all() for _,p in trainable):
            raise FloatingPointError(f'{objective}: nonfinite updated parameters')
        result = {'objective':objective, 'precision':precision, 'losses':losses, 'pre_clip_grad_norm':norm.item(),
                  'peak_cuda_gb':torch.cuda.max_memory_allocated()/1e9,
                  'debug_effective_batch_passages':n_contexts, 'questions_per_passage':max_questions,
                  'K':1, 'inner_lr':0.4, 'frozen_backbone':True, 'rank':rank, 'alpha':alpha}
        results.append(result)
        print('SMOKE_RESULT', json.dumps(result), flush=True)
        del optimizer, trainable, model
        gc.collect()
        torch.cuda.empty_cache()
    Path('smoke_results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('CE_KL_GPU_SMOKE_OK', flush=True)
    subprocess.run(['nvidia-smi'], check=True)


if __name__ == '__main__':
    main()
