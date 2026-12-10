#!/bin/bash
set -euo pipefail
# Keep the entire grouped SQuAD launcher's settings, forwarding and naming.
export DATASET_FORMAT=d2l
export DATA_NAME=${DATA_NAME:-d2l_gemma_pilot}
export DATA_PATH=${DATA_PATH:-./data/$DATA_NAME}
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-ce}
export NP=${NP:-1}
export K=${K:-1}
export K_SAMPLING=${K_SAMPLING:-false}
export INNER_LR=${INNER_LR:-0.4}
export LAST_K_SECOND_ORDER=${LAST_K_SECOND_ORDER:-1}
export FREEZE_BACKBONE=${FREEZE_BACKBONE:-true}
export PRETRAINED_MODEL=${PRETRAINED_MODEL:-google/gemma-2-2b-it}
export WRITE_OBJECTIVE=${WRITE_OBJECTIVE:-energy}
export MEMORY_BACKEND=${MEMORY_BACKEND:-lora}
export LORA_MEM_PLACEMENT=${LORA_MEM_PLACEMENT:-between_layers}
export LORA_MEM_R=${LORA_MEM_R:-16}
# The matched real-data smoke test had nonfinite BF16 meta-gradients;
# full FP32 passed CE and KL. Keep the existing SQuAD preset unchanged.
export MIXED_PRECISION=${MIXED_PRECISION:-no}
export TBS=${TBS:-64}
export MAX_Q_PER_PASSAGE=${MAX_Q_PER_PASSAGE:-4}
# Targets already include precisely the released generated response span.
export ADD_EOS=false
exec bash scripts/run_gradmemgpt_on_squad_ext.sh
