#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Run through the Cloud.ru source job builder}"
export NP=${NP:-1} LORA_MEM_R=8 LORA_MEM_ALPHA=16
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-kl}
case "$OUTER_OBJECTIVE" in ce|kl) ;; *) echo "OUTER_OBJECTIVE must be ce or kl" >&2; exit 2 ;; esac
export K=1 K_SAMPLING=false INNER_LR=0.4 LAST_K_SECOND_ORDER=1
export FREEZE_BACKBONE=true MEMORY_BACKEND=lora LORA_MEM_PLACEMENT=between_layers
export MIXED_PRECISION=${MIXED_PRECISION:-no} TBS=${TBS:-64} PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-2} MAX_Q_PER_PASSAGE=${MAX_Q_PER_PASSAGE:-4}
export MAX_STEPS=${MAX_STEPS:-10000} EVAL_STEPS=${EVAL_STEPS:-250} LOGGING_STEPS=${LOGGING_STEPS:-10} WARMUP_STEPS=${WARMUP_STEPS:-10000}
export LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant_with_warmup} WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
export GEN_LORA_L1_REG_COEF=${GEN_LORA_L1_REG_COEF:-0.0}
export ROUGE_MAX_NEW_TOKENS=0 DATALOADER_NUM_WORKERS=2 FAIL_ON_NONFINITE=true SEED=143
export D2L_SOURCES=${D2L_SOURCES:-fineweb}
export DATA_NAME=${DATA_NAME:-d2l_gemma_fw250k_c256_q4_seed143_stream_v1}
export DATA_PATH=${DATA_PATH:-./data/$DATA_NAME}
export TRAIN_LOG="$CLOUDRU_JOB_DIR/train.log"
python -c 'import sys,torch,datasets,transformers; print("FULL_RUN_ENV",sys.executable,torch.__version__,datasets.__version__,transformers.__version__,flush=True)'
# Verify the actual rank, scaling, QA density, precision and full batch first.
if [[ "${STARTUP_SMOKE:-true}" == true ]]; then
SMOKE_OBJECTIVES="$OUTER_OBJECTIVE" SMOKE_PRECISION=fp32 SMOKE_CONTEXTS="$TBS" \
SMOKE_MEMORY_R=8 SMOKE_MEMORY_ALPHA=16 SMOKE_MAX_QUESTIONS="$MAX_Q_PER_PASSAGE" SMOKE_MAX_CONTEXT_TOKENS=256 \
  python scripts/smoke_d2l_training.py 2>&1 | tee "$CLOUDRU_JOB_DIR/rank8_smoke.log"
fi
if [[ ! -e "$DATA_PATH" ]]; then
  python prepare_d2l_streaming.py --source data/d2l --output "$DATA_PATH" \
    --sources "$D2L_SOURCES" --official-squad data/squad --contexts 250000 --max-context-tokens 256 \
    --max-read-tokens 256 --max-questions 4 --eval-passages 1024 --seed 143 \
    2>&1 | tee "$CLOUDRU_JOB_DIR/prepare.log"
else
  python - <<'PY'
import json, os
from pathlib import Path
m=json.loads((Path(os.environ['DATA_PATH'])/'split_manifest.json').read_text())
expected={'actual_contexts':250000,'max_context_tokens':256,'max_read_tokens':256,'max_questions':4,'eval_passages_cap':1024,'seed':143}
assert all(m.get(k)==v for k,v in expected.items()), (m,expected)
assert m.get('sources','fineweb') == os.environ.get('D2L_SOURCES','fineweb'), m
print('REUSING_MATCHED_DATASET',m['splits'],flush=True)
PY
fi
bash scripts/run_energygradmem_on_d2l.sh 2>&1 | tee "$TRAIN_LOG"
python - <<'PY'
import json,os,subprocess
from pathlib import Path
root=Path('runs')/os.environ['DATA_NAME']
# This preset refuses an existing experiment path; require one matching run.
objective=os.environ['OUTER_OBJECTIVE']
batch=os.environ['TBS'];questions=os.environ['MAX_Q_PER_PASSAGE'];precision=os.environ['MIXED_PRECISION']
states=list(root.glob(f'*r8a16_between_layers_K1_ilr0.4*_d2l_{objective}_{precision}_bs_{batch}_lr_1e-04_maxq{questions}/run_1/trainer_state.json'))
if len(states)!=1: raise RuntimeError(f'Expected one rank8 run, found {states}')
state=json.loads(states[0].read_text())
checkpoint=state['best_model_checkpoint']
subprocess.run(['python','-m','analysis_tools.squad_generation_eval','--checkpoint',checkpoint,
                '--data-path','data/squad','--split','validation','--prompt-format','d2l_gemma',
                '--batch-size','2','--max-new-tokens','32',
                '--output-dir',str(states[0].parent/'official_squad_final')],check=True)
print('RANK8_FULL_RUN_COMPLETE',checkpoint,flush=True)
PY
