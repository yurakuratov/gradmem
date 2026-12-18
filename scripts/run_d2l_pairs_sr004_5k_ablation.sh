#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi

export DATASET_FORMAT=d2l_pair
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-kl}
export NP=${NP:-4}
export TBS=${TBS:-64}
export PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
export PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-4}
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export MIXED_PRECISION=${MIXED_PRECISION:-bf16}
export MEMORY_BACKEND=lora
export LORA_MEM_PLACEMENT=between_layers
export LORA_MEM_R=8
export LORA_MEM_ALPHA=16
export FREEZE_BACKBONE=true

# Wave 1 ablation controls (defaulting to the matched KL baseline)
export WRITE_OBJECTIVE=${WRITE_OBJECTIVE:-energy}
export WRITE_ENERGY_WEIGHT=${WRITE_ENERGY_WEIGHT:-1.0}
export WRITE_RECONSTRUCTION_WEIGHT=${WRITE_RECONSTRUCTION_WEIGHT:-1.0}
export USE_LAYERWISE_ENERGY=${USE_LAYERWISE_ENERGY:-false}
export K=${K:-1}
export K_SAMPLING=${K_SAMPLING:-false}
export INNER_LR=${INNER_LR:-0.4}
export LAST_K_SECOND_ORDER=${LAST_K_SECOND_ORDER:-$K}

export MAX_Q_PER_PASSAGE=0
export EVAL_HELDOUT_QUESTIONS=false
export MAX_STEPS=${MAX_STEPS:-5000}
export LOGGING_STEPS=50
export EVAL_STEPS=250
export WARMUP_STEPS=100
export LR_SCHEDULER_TYPE=cosine
export WEIGHT_DECAY=0.01
export GEN_LORA_L1_REG_COEF=0.1
export ROUGE_MAX_NEW_TOKENS=0
export DATALOADER_NUM_WORKERS=2
export FAIL_ON_NONFINITE=true
export OOM_RETRY=${OOM_RETRY:-true}
export OOM_FALLBACK_BATCH_SIZE=${OOM_FALLBACK_BATCH_SIZE:-4}
export SEED=${SEED:-143}

export GENERATION_EVAL_STEPS=${GENERATION_EVAL_STEPS:-5000}
export GENERATION_EVAL_DATA_ROOT=./data
export GENERATION_EVAL_BATCH_SIZE=4
export GENERATION_EVAL_MAX_NEW_TOKENS=256

export DATA_NAME=d2l_gemma_plain_allpairs_c256_native_v2
export DATA_PATH="./data/$DATA_NAME"
export RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}
export TRAIN_LOG="$CLOUDRU_JOB_DIR/train.log"

# Keep optional scoring packages local to this job; leave the shared env intact.
python -m pip install --quiet --no-deps --target "$CLOUDRU_JOB_DIR/eval_deps" \
  rouge-score==0.1.2 nltk==3.9.2 absl-py joblib
export PYTHONPATH="$CLOUDRU_JOB_DIR/eval_deps:${PYTHONPATH:-}"

python - <<'CHECK'
import os, torch, json
from benchmark_eval import load_benchmark_sets
assert torch.cuda.device_count() == int(os.environ['NP']), torch.cuda.device_count()
assert os.path.isfile(os.path.join(os.environ['DATA_PATH'], 'dataset_dict.json'))
sets = load_benchmark_sets('data')
counts = {name: sum(len(p['qas']) for p in passages) for name, passages in sets.items()}
assert counts == {'squad': 10570, 'drop': 9535, 'ropes': 1688}, counts
print('FULL_GENERATION_EVAL_COVERAGE', json.dumps(counts), flush=True)
print('ABLATION_SETTINGS', json.dumps({k: os.environ[k] for k in (
    'MAX_STEPS', 'LOGGING_STEPS', 'EVAL_STEPS', 'GENERATION_EVAL_STEPS', 'NP', 'TBS',
    'PER_DEVICE_BATCH_SIZE', 'GRAD_ACC_STEPS', 'DATA_NAME', 'OUTER_OBJECTIVE',
    'WRITE_OBJECTIVE', 'USE_LAYERWISE_ENERGY', 'K', 'LAST_K_SECOND_ORDER', 'INNER_LR',
    'MIXED_PRECISION', 'OOM_RETRY', 'OOM_FALLBACK_BATCH_SIZE'
)}), flush=True)
CHECK

bash scripts/run_energygradmem_on_d2l.sh 2>&1 | tee "$TRAIN_LOG"
