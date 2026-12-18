#!/bin/bash
set -euo pipefail
# This historical debug fixture is a grouped dataset.
export DATASET_FORMAT=d2l
# Short integration test, not a research learning-curve run.
: "${CLOUDRU_JOB_DIR:?Run through the SR006 debug job builder}"
python -c 'import sys,torch,datasets,transformers; print("DEBUG_ENV",sys.executable,torch.__version__,datasets.__version__,transformers.__version__,flush=True)'
python prepare_d2l.py --source data/d2l --output "$CLOUDRU_JOB_DIR/prepared_d2l" \
  --official-squad data/squad --contexts 128 --max-context-tokens 256 \
  --max-read-tokens 256 --max-questions 2 --seed 143
for objective in ce kl; do
  export OUTER_OBJECTIVE=$objective
  export DATA_PATH="$CLOUDRU_JOB_DIR/prepared_d2l"
  export EXP_PATH_OVERRIDE="./runs/d2l_debug/${CLOUDRU_JOB_DIR##*/}/$objective"
  export NP=1 TBS=64 PER_DEVICE_BATCH_SIZE=1 GRAD_ACC_STEPS=64
  export PER_DEVICE_EVAL_BATCH_SIZE=4 MAX_Q_PER_PASSAGE=2
  export MAX_STEPS=1 EVAL_STEPS=1 LOGGING_STEPS=1 WARMUP_STEPS=0
  export DATALOADER_NUM_WORKERS=0 ROUGE_MAX_NEW_TOKENS=0
  export MIXED_PRECISION=no FAIL_ON_NONFINITE=true SEED=143
  bash scripts/run_energygradmem_on_d2l.sh
  python -m analysis_tools.squad_generation_eval \
    --checkpoint "$EXP_PATH_OVERRIDE/checkpoint-1" --data-path data/squad \
    --split validation --prompt-format d2l_gemma --limit-passages 2 \
    --batch-size 1 --max-new-tokens 32 \
    --output-dir "$EXP_PATH_OVERRIDE/official_squad_smoke"
done
nvidia-smi
echo D2L_FULL_PIPELINE_DEBUG_OK
