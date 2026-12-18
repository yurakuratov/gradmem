#!/bin/bash
set -euo pipefail
# Reuse every optimization/control/launch branch of the full-run preset.
export DATASET_FORMAT=d2l_pair MAX_Q_PER_PASSAGE=0 EVAL_HELDOUT_QUESTIONS=false
export DATA_NAME=${DATA_NAME:-d2l_gemma_allpairs_c256_native_v2}
exec bash scripts/run_d2l_rank8_full.sh
