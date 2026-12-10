#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi
python - <<'PY'
import datasets,os
from pathlib import Path
source=Path(os.environ.get('PROBE_DATA_PATH', 'data/d2l_gemma_fw250k_c256_q4_seed143_stream_v1'))
ds=datasets.load_from_disk(str(source))
# Exercise the longest eligible contexts to probe peak WRITE memory, using
# lengths read from a single Arrow column rather than loading teacher arrays.
lengths=[len(ids) for ids in ds['train']['ctx_ids']]
indices=sorted(range(len(lengths)),key=lengths.__getitem__,reverse=True)[:128]
subset=datasets.DatasetDict({'train':ds['train'].select(indices),
                            'validation':ds['validation'].select(range(4)),
                            'question_holdout':ds['question_holdout'].select(range(4))})
subset.save_to_disk(str(Path(os.environ['CLOUDRU_JOB_DIR'])/'probe_data'))
print('PROBE_CONTEXT_LENGTHS',min(lengths[i] for i in indices),max(lengths[i] for i in indices),flush=True)
PY
export NP=${PROBE_NP:-2} TBS=64 PER_DEVICE_BATCH_SIZE=8 MAX_Q_PER_PASSAGE=1
export GRAD_ACC_STEPS=$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))
export LORA_MEM_R=8 LORA_MEM_ALPHA=16 MIXED_PRECISION=${MIXED_PRECISION:-no}
export MAX_STEPS=${PROBE_STEPS:-2} EVAL_STEPS=${PROBE_STEPS:-2} LOGGING_STEPS=1 WARMUP_STEPS=${WARMUP_STEPS:-10000}
export ROUGE_MAX_NEW_TOKENS=0 DATALOADER_NUM_WORKERS=0 FAIL_ON_NONFINITE=true SEED=143
export DATA_PATH="$CLOUDRU_JOB_DIR/probe_data" PER_DEVICE_EVAL_BATCH_SIZE=2
for objective in ${PROBE_OBJECTIVES:-ce kl}; do
  export OUTER_OBJECTIVE=$objective
  export EXP_PATH_OVERRIDE="./runs/d2l_2gpu_probe/${CLOUDRU_JOB_DIR##*/}/$objective"
  bash scripts/run_energygradmem_on_d2l.sh
done
nvidia-smi
echo "D2L_${NP}GPU_B8_Q1_PROBE_OK"
