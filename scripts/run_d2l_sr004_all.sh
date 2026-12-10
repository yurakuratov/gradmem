#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi
export NP=4 TBS=64 PER_DEVICE_BATCH_SIZE=8 GRAD_ACC_STEPS=2
export MAX_Q_PER_PASSAGE=1 MIXED_PRECISION=bf16 OUTER_OBJECTIVE=ce
export MAX_STEPS=20000 WARMUP_STEPS=100 LR_SCHEDULER_TYPE=cosine
export WEIGHT_DECAY=0.01 GEN_LORA_L1_REG_COEF=0.1
export D2L_SOURCES=all
export DATA_NAME=d2l_gemma_all250k_c256_q4_seed143_stream_v1
export DATA_PATH="./data/$DATA_NAME"
python - <<'CHECK'
import os,torch,datasets,transformers,accelerate
print('SR004_RUN_CONFIG', {k:os.environ[k] for k in (
 'NP','TBS','PER_DEVICE_BATCH_SIZE','GRAD_ACC_STEPS','MAX_Q_PER_PASSAGE',
 'MIXED_PRECISION','OUTER_OBJECTIVE','MAX_STEPS','WARMUP_STEPS',
 'LR_SCHEDULER_TYPE','WEIGHT_DECAY','GEN_LORA_L1_REG_COEF','DATA_NAME')},flush=True)
assert torch.cuda.device_count()==4, torch.cuda.device_count()
print('VERSIONS',torch.__version__,datasets.__version__,transformers.__version__,accelerate.__version__,flush=True)
CHECK
# Resume from a completed checkpoint when changing evaluation settings.
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" && "$RESUME_FROM_CHECKPOINT" != None ]]; then
 export EVAL_HELDOUT_QUESTIONS=${EVAL_HELDOUT_QUESTIONS:-false}
 export PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-16}
 export LORA_MEM_R=8 LORA_MEM_ALPHA=16
 # Try 16 passages/GPU first; fall back only on an explicit CUDA OOM.
 for eval_batch in 16 8 4 2; do
  export PER_DEVICE_EVAL_BATCH_SIZE=$eval_batch
  probe_log="$CLOUDRU_JOB_DIR/eval_batch_probe_bs${eval_batch}.log"
  if EVAL_ONLY=true EXP_PATH_OVERRIDE="./runs/d2l_eval_probe/${CLOUDRU_JOB_DIR##*/}/bs${eval_batch}" \
   bash scripts/run_energygradmem_on_d2l.sh 2>&1 | tee "$probe_log"; then
   cp "$probe_log" "$CLOUDRU_JOB_DIR/eval_batch_probe.log"
   break
  fi
  if ! grep -Eq 'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError' "$probe_log"; then
   echo "Evaluation probe failed for a reason other than OOM" >&2
   exit 1
  fi
  if [[ "$eval_batch" == 2 ]]; then exit 1; fi
 done
 echo SR004_EVAL_BATCH_PROBE_PASSED
 export STARTUP_SMOKE=false
 bash scripts/run_d2l_rank8_full.sh
 exit
fi
# Isolate one real training shard per source for the bounded DDP startup test.
python - <<'SAMPLE'
import os
from pathlib import Path
root=Path('data/d2l/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0')
sample=Path(os.environ['CLOUDRU_JOB_DIR'])/'sample_source/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0'
for domain in ('fw_qa_v2','squad_compact','drop_compact','ropes_compact'):
 files=sorted(p for p in (root/domain).rglob('*.parquet') if 'train' in p.parts and '_val_' not in p.name)
 if not files:raise RuntimeError(f'Missing source {domain}')
 dest=sample/domain/'train/part.parquet'
 dest.parent.mkdir(parents=True,exist_ok=True)
 dest.symlink_to(files[0].resolve())
SAMPLE
python prepare_d2l_streaming.py --source "$CLOUDRU_JOB_DIR/sample_source" \
 --output "$CLOUDRU_JOB_DIR/all_source_smoke_data" --official-squad data/squad \
 --sources all --contexts 256 --max-context-tokens 256 --max-read-tokens 256 \
 --max-questions 4 --eval-passages 8 --seed 143 2>&1 | tee "$CLOUDRU_JOB_DIR/sample_prepare.log"
PROBE_DATA_PATH="$CLOUDRU_JOB_DIR/all_source_smoke_data" PROBE_NP=4 \
 PROBE_OBJECTIVES=ce PROBE_STEPS=2 bash scripts/probe_d2l_2gpu.sh \
 2>&1 | tee "$CLOUDRU_JOB_DIR/four_gpu_probe.log"
echo SR004_FOUR_GPU_SMOKE_PASSED_STARTING_FULL_PREPARATION
# The preceding DDP test covers the actual batch, precision and regularizers.
export STARTUP_SMOKE=false
bash scripts/run_d2l_rank8_full.sh
