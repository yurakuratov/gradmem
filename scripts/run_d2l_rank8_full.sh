#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Run through the Cloud.ru source job builder}"
export DATASET_FORMAT=${DATASET_FORMAT:-d2l}
export NP=${NP:-1} LORA_MEM_R=${LORA_MEM_R:-8} LORA_MEM_ALPHA=${LORA_MEM_ALPHA:-16}
export LORA_MEM_PROJ_R=${LORA_MEM_PROJ_R:-0}
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-kl}
case "$OUTER_OBJECTIVE" in ce|kl) ;; *) echo "OUTER_OBJECTIVE must be ce or kl" >&2; exit 2 ;; esac
export K=${K:-1} K_SAMPLING=${K_SAMPLING:-false} INNER_LR=${INNER_LR:-0.4} LAST_K_SECOND_ORDER=${LAST_K_SECOND_ORDER:-1}
export FREEZE_BACKBONE=true MEMORY_BACKEND=lora LORA_MEM_PLACEMENT=${LORA_MEM_PLACEMENT:-between_layers}
export MIXED_PRECISION=${MIXED_PRECISION:-no} TBS=${TBS:-64} PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-2}
if [[ "$DATASET_FORMAT" == d2l_pair ]]; then
 export MAX_Q_PER_PASSAGE=${MAX_Q_PER_PASSAGE:-0} EVAL_HELDOUT_QUESTIONS=false
else
 export MAX_Q_PER_PASSAGE=${MAX_Q_PER_PASSAGE:-4}
fi
export MAX_STEPS=${MAX_STEPS:-10000} EVAL_STEPS=${EVAL_STEPS:-250} LOGGING_STEPS=${LOGGING_STEPS:-10} WARMUP_STEPS=${WARMUP_STEPS:-10000}
export LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant_with_warmup} WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
export GEN_LORA_L1_REG_COEF=${GEN_LORA_L1_REG_COEF:-0.0}
export ROUGE_MAX_NEW_TOKENS=0 DATALOADER_NUM_WORKERS=2 FAIL_ON_NONFINITE=true SEED=143
export D2L_SOURCES=${D2L_SOURCES:-fineweb}
if [[ "$DATASET_FORMAT" == d2l_pair ]]; then
 export DATA_NAME=${DATA_NAME:-d2l_gemma_allpairs_c256_native_v2}
else
 export DATA_NAME=${DATA_NAME:-d2l_gemma_fw250k_c256_q4_seed143_stream_v1}
fi
export DATA_PATH=${DATA_PATH:-./data/$DATA_NAME}
export TRAIN_LOG="$CLOUDRU_JOB_DIR/train.log"
python -c 'import sys,torch,datasets,transformers; print("FULL_RUN_ENV",sys.executable,torch.__version__,datasets.__version__,transformers.__version__,flush=True)'
# Verify the actual rank, scaling, QA density, precision and full batch first.
if [[ "${STARTUP_SMOKE:-true}" == true && "$DATASET_FORMAT" != d2l_pair ]]; then
SMOKE_OBJECTIVES="$OUTER_OBJECTIVE" SMOKE_PRECISION=fp32 SMOKE_CONTEXTS="$TBS" \
SMOKE_MEMORY_R=8 SMOKE_MEMORY_ALPHA=16 SMOKE_MAX_QUESTIONS="$MAX_Q_PER_PASSAGE" SMOKE_MAX_CONTEXT_TOKENS=256 \
  python scripts/smoke_d2l_training.py 2>&1 | tee "$CLOUDRU_JOB_DIR/rank8_smoke.log"
fi
if [[ ! -e "$DATA_PATH" ]]; then
 if [[ "$DATASET_FORMAT" == d2l_pair ]]; then
  python prepare_d2l_pairs.py --source data/d2l --output "$DATA_PATH" \
   --official-squad data/squad --max-context-tokens 256 --max-read-tokens 0 --validation-source released \
   --eval-examples 1024 --seed 143 2>&1 | tee "$CLOUDRU_JOB_DIR/prepare.log"
 else
  python prepare_d2l_streaming.py --source data/d2l --output "$DATA_PATH" \
    --sources "$D2L_SOURCES" --official-squad data/squad --contexts 250000 --max-context-tokens 256 \
    --max-read-tokens 256 --max-questions 4 --eval-passages 1024 --seed 143 \
    2>&1 | tee "$CLOUDRU_JOB_DIR/prepare.log"
 fi
else
  python - <<'PY'
import json, os
from pathlib import Path
m=json.loads((Path(os.environ['DATA_PATH'])/'split_manifest.json').read_text())
if os.environ['DATASET_FORMAT']=='d2l_pair':
 expected={'training_unit':'context_query_pair','max_context_tokens':256,'max_read_tokens':0,'validation_source':'released','seed':143,
           'qa_pool':None,'qa_cap_per_context':None,'question_holdout':False}
else:
 expected={'actual_contexts':250000,'max_context_tokens':256,'max_read_tokens':256,'max_questions':4,'eval_passages_cap':1024,'seed':143}
 assert m.get('sources','fineweb') == os.environ.get('D2L_SOURCES','fineweb'), m
assert all(k in m and m[k]==v for k,v in expected.items()), (m,expected)
print('REUSING_MATCHED_DATASET',m['splits'],flush=True)
PY
fi
if [[ "${STARTUP_SMOKE:-true}" == true && "$DATASET_FORMAT" == d2l_pair ]]; then
 max_probe_batch=$PER_DEVICE_BATCH_SIZE
 for pair_bs in 8 4 2 1; do
  if (( pair_bs > max_probe_batch )); then continue; fi
  probe_log="$CLOUDRU_JOB_DIR/pair_probe_bs${pair_bs}.log"
  if PROBE_NP="$NP" PROBE_DATA_PATH="$DATA_PATH" PROBE_OBJECTIVES="$OUTER_OBJECTIVE" \
   PROBE_TAG="bs${pair_bs}" PROBE_PASSAGES_PER_DEVICE="$pair_bs" PROBE_EVAL_BATCH_SIZE="$pair_bs" \
   GENERATION_EVAL_STEPS=0 RESUME_FROM_CHECKPOINT=None \
   bash scripts/probe_d2l_2gpu.sh 2>&1 | tee "$probe_log"; then
   export PER_DEVICE_BATCH_SIZE=$pair_bs PER_DEVICE_EVAL_BATCH_SIZE=$pair_bs
   export GRAD_ACC_STEPS=$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))
   echo "PAIR_FULL_DATA_SMOKE_PASSED batch_per_device=$pair_bs accumulation=$GRAD_ACC_STEPS"
   break
  fi
  if ! grep -Eq 'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError' "$probe_log"; then exit 1; fi
  if [[ "$pair_bs" == 1 ]]; then exit 1; fi
 done
fi
bash scripts/run_energygradmem_on_d2l.sh 2>&1 | tee "$TRAIN_LOG"
python - <<'PY'
import json,os,subprocess
from pathlib import Path
root=Path('runs')/os.environ['DATA_NAME']
# This preset refuses an existing experiment path; require one matching run.
objective=os.environ['OUTER_OBJECTIVE']
batch=os.environ['TBS'];questions=os.environ['MAX_Q_PER_PASSAGE'];precision=os.environ['MIXED_PRECISION']
format=os.environ['DATASET_FORMAT'];qtag=f'_maxq{questions}' if questions!='0' else ''
exp_path=os.environ.get('EXP_PATH_OVERRIDE','')
if exp_path:
 states=[p for p in [Path(exp_path)/'trainer_state.json'] if p.exists()]
else:
 states=list(root.glob(f'*r8a16_between_layers_K1_ilr0.4*_{format}_{objective}_{precision}_bs_{batch}_lr_1e-04{qtag}/run_1/trainer_state.json'))
if len(states)!=1: raise RuntimeError(f'Expected one rank8 run, found {states}')
state=json.loads(states[0].read_text())
checkpoint=state['best_model_checkpoint']
interval=int(os.environ.get('GENERATION_EVAL_STEPS','0'))
if format=='d2l_pair' and interval:
 last_step=(state['global_step']//interval)*interval
 aggregate=states[0].parent/'generation_eval'/f'step-{last_step:06d}'/'aggregate.json'
 if not aggregate.exists():raise RuntimeError(f'Missing scheduled full generation report: {aggregate}')
 print('RANK8_FULL_RUN_COMPLETE',checkpoint,'GENERATION_REPORT',aggregate,flush=True)
 raise SystemExit(0)
subprocess.run(['python','-m','analysis_tools.squad_generation_eval','--checkpoint',checkpoint,
                '--data-path','data/squad','--split','validation','--prompt-format','d2l_gemma',
                '--batch-size','2','--max-new-tokens','32',
                '--output-dir',str(states[0].parent/'official_squad_final')],check=True)
print('RANK8_FULL_RUN_COMPLETE',checkpoint,flush=True)
PY
