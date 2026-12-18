#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi
export DATASET_FORMAT=d2l_pair OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-ce}
export NP=4 TBS=${TBS:-64} PER_DEVICE_BATCH_SIZE=8 PER_DEVICE_EVAL_BATCH_SIZE=8
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export MIXED_PRECISION=bf16 LORA_MEM_R=8 LORA_MEM_ALPHA=16
export MAX_Q_PER_PASSAGE=0 EVAL_HELDOUT_QUESTIONS=false
export MAX_STEPS=50000 LOGGING_STEPS=50 EVAL_STEPS=250
export WARMUP_STEPS=100 LR_SCHEDULER_TYPE=cosine WEIGHT_DECAY=0.01 GEN_LORA_L1_REG_COEF=0.1
export GENERATION_EVAL_STEPS=5000 GENERATION_EVAL_DATA_ROOT=./data
export GENERATION_EVAL_BATCH_SIZE=4 GENERATION_EVAL_MAX_NEW_TOKENS=256
export DATA_NAME=d2l_gemma_plain_allpairs_c256_native_v2
export DATA_PATH="./data/$DATA_NAME"
export RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}
# Keep optional scoring packages local to this job; leave the shared env intact.
python -m pip install --quiet --no-deps --target "$CLOUDRU_JOB_DIR/eval_deps" \
 rouge-score==0.1.2 nltk==3.9.2 absl-py joblib
export PYTHONPATH="$CLOUDRU_JOB_DIR/eval_deps:${PYTHONPATH:-}"
python - <<'CHECK'
import os,torch,json
from benchmark_eval import load_benchmark_sets
assert torch.cuda.device_count()==4
sets=load_benchmark_sets('data')
counts={name:sum(len(p['qas']) for p in passages) for name,passages in sets.items()}
assert counts=={'squad':10570,'drop':9535,'ropes':1688},counts
print('FULL_GENERATION_EVAL_COVERAGE',json.dumps(counts),flush=True)
print('PAIR_RUN_SETTINGS',json.dumps({k:os.environ[k] for k in (
 'MAX_STEPS','LOGGING_STEPS','EVAL_STEPS','GENERATION_EVAL_STEPS','NP','TBS',
 'PER_DEVICE_BATCH_SIZE','GRAD_ACC_STEPS','DATA_NAME','OUTER_OBJECTIVE','MIXED_PRECISION')}),flush=True)
CHECK
# A matched new objective can reuse the complete prepared flat dataset.
# Test its actual objective and adaptive retry on the longest pairs first.
if [[ "${USE_PREPARED_DATA:-false}" == true ]]; then
 [[ "$RESUME_FROM_CHECKPOINT" == None && "${OOM_RETRY:-false}" == true ]]
 [[ -f "$DATA_PATH/dataset_dict.json" ]]
 export PER_DEVICE_EVAL_BATCH_SIZE=4
 PROBE_NP=4 PROBE_TBS="$TBS" PROBE_DATA_PATH="$DATA_PATH" PROBE_OBJECTIVES="$OUTER_OBJECTIVE" \
  PROBE_TAG="adaptive_${OUTER_OBJECTIVE}" PROBE_PASSAGES_PER_DEVICE=8 PROBE_EVAL_BATCH_SIZE=4 \
  RUNNER_PY=scripts/smoke_oom_retry.py GENERATION_EVAL_STEPS=0 \
  bash scripts/probe_d2l_2gpu.sh 2>&1 | tee "$CLOUDRU_JOB_DIR/adaptive_objective_smoke.log"
 export STARTUP_SMOKE=false
 bash scripts/run_d2l_pairs_full.sh
 exit
fi
# An adaptive continuation has already passed the dedicated injected-OOM test.
if [[ "$RESUME_FROM_CHECKPOINT" != None ]]; then
 if [[ "${OOM_RETRY:-false}" != true ]]; then
  echo "Batch-eight continuation requires OOM_RETRY=true" >&2;exit 1
 fi
 export PER_DEVICE_EVAL_BATCH_SIZE=4 STARTUP_SMOKE=false
 echo "RESUMING_ADAPTIVE_BATCH8 fallback=${OOM_FALLBACK_BATCH_SIZE:-4} checkpoint=$RESUME_FROM_CHECKPOINT"
 bash scripts/run_d2l_pairs_full.sh
 exit
fi
# Before the full streaming preparation, test the actual flat-pair DDP path
# on a few complete source shards, with all their eligible QAs retained.
python - <<'SAMPLE'
import os
from pathlib import Path
root=Path('data/d2l/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0')
sample=Path(os.environ['CLOUDRU_JOB_DIR'])/'sample_pair_source/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0'
for domain in ('fw_qa_v2','squad_compact','drop_compact','ropes_compact'):
 files=sorted(p for p in (root/domain).rglob('*.parquet') if 'train' in p.parts and '_val_' not in p.name)
 if not files:raise RuntimeError(f'Missing source {domain}')
 dest=sample/domain/'train/part.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
 dest.symlink_to(files[0].resolve())
val=sorted(p for p in (root/'fw_qa_v2').rglob('*.parquet') if '_val_' in p.name)
if not val:raise RuntimeError('Missing released validation shards')
(sample/'fw_qa_v2/train/part_val_0000.parquet').symlink_to(val[0].resolve())
SAMPLE
python prepare_d2l_pairs.py --source "$CLOUDRU_JOB_DIR/sample_pair_source" \
 --output "$CLOUDRU_JOB_DIR/pair_smoke_dataset" --official-squad data/squad \
 --max-context-tokens 256 --max-read-tokens 0 --validation-source released \
 --eval-examples 128 --seed 143 2>&1 | tee "$CLOUDRU_JOB_DIR/early_pair_prepare.log"
for pair_bs in 8 4 2 1; do
 probe_log="$CLOUDRU_JOB_DIR/early_pair_probe_bs${pair_bs}.log"
 if PROBE_NP=4 PROBE_DATA_PATH="$CLOUDRU_JOB_DIR/pair_smoke_dataset" PROBE_OBJECTIVES=ce \
  PROBE_TAG="early_bs${pair_bs}" PROBE_PASSAGES_PER_DEVICE="$pair_bs" PROBE_EVAL_BATCH_SIZE="$pair_bs" \
  GENERATION_EVAL_STEPS=0 bash scripts/probe_d2l_2gpu.sh 2>&1 | tee "$probe_log"; then
  export PER_DEVICE_BATCH_SIZE=$pair_bs PER_DEVICE_EVAL_BATCH_SIZE=$pair_bs
  export GRAD_ACC_STEPS=$((TBS / (4 * pair_bs)))
  break
 fi
 if ! grep -Eq 'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError' "$probe_log"; then exit 1; fi
 if [[ "$pair_bs" == 1 ]]; then exit 1; fi
done
echo EARLY_FLAT_PAIR_DDP_SMOKE_OK_STARTING_FULL_DATA_PREPARATION
# Full preparation has no context subset limit or shard quota. A second smoke
# test uses the longest actual training/validation QA sequences before training.
export STARTUP_SMOKE=true
bash scripts/run_d2l_pairs_full.sh
