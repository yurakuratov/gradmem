#!/bin/bash
set -euo pipefail

# Re-exec inside the project conda env (override with CONDA_ENV_NAME; use
# energygradmem from environment-mamba.yaml for the Mamba baseline).
CONDA_ENV_NAME=${CONDA_ENV_NAME:-gradmem-flashbob}
if [ -z "${GRADMEM_NO_CONDA_REEXEC:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV_NAME" ]; then
  exec conda run --no-capture-output -n "$CONDA_ENV_NAME" bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/collect_env_state.sh"

# Define arguments for the script
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume_from_checkpoint|--resume-from-checkpoint)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] $1 requires a checkpoint directory" >&2
        exit 2
      fi
      RESUME_FROM_CHECKPOINT="$2"
      shift 2
      ;;
    --resume_from_checkpoint=*|--resume-from-checkpoint=*)
      RESUME_FROM_CHECKPOINT="${1#*=}"
      shift
      ;;
    *)
      echo "[ERROR] unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

NP=${NP:-1}  # Default to 1 process if not set
SAVE_LAST_CHECKPOINT=${SAVE_LAST_CHECKPOINT:-false}
LR=${LR:-1e-04}
ADAM_BETA2=${ADAM_BETA2:-}
TBS=${TBS:-64}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-64}
STOP_ON_METRIC_VALUE=${STOP_ON_METRIC_VALUE:-0.99}
MIXED_PRECISION=${MIXED_PRECISION:-no}
RUN_NAME_SUFFIX=${RUN_NAME_SUFFIX:-}
BIDIRECTIONAL_ATTENTION=${BIDIRECTIONAL_ATTENTION:-true}

L=${L:-4}
H=${H:-4}
D=${D:-256}
MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-1024}
BASE_MODEL=${BASE_MODEL:-llama}

# Dense MQAR query-order distribution.
VOCAB_SIZE=${VOCAB_SIZE:-8192}
NUM_KV_PAIRS=${NUM_KV_PAIRS:-16}
INPUT_SEQ_LEN=${INPUT_SEQ_LEN:-$((3 * NUM_KV_PAIRS))}
MQAR_NOISE_LVL=${MQAR_NOISE_LVL:-0.0}
TRAIN_NUM_EXAMPLES=${TRAIN_NUM_EXAMPLES:-1000000}
VALID_NUM_EXAMPLES=${VALID_NUM_EXAMPLES:-5000}
MAX_STEPS=${MAX_STEPS:-200000}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-500}
INIT_CHECKPOINT=${INIT_CHECKPOINT:-}
# zoology uses power_law with 0.01
QUERY_SAMPLING=${QUERY_SAMPLING:-uniform}
POWER_A=${POWER_A:-0.01}
DATA_SEED=${DATA_SEED:-123}

case "$QUERY_SAMPLING" in
  uniform)
    DATA_NAME="mqar_N${NUM_KV_PAIRS}_V${VOCAB_SIZE}_L${INPUT_SEQ_LEN}"
    ;;
  power_law)
    DATA_NAME="mqar_nonuniform_A${POWER_A}_N${NUM_KV_PAIRS}_V${VOCAB_SIZE}_L${INPUT_SEQ_LEN}"
    ;;
  zoology)
    DATA_NAME="mqar_zoology_A${POWER_A}_N${NUM_KV_PAIRS}_V${VOCAB_SIZE}_L${INPUT_SEQ_LEN}"
    ;;
  *)
    echo "QUERY_SAMPLING must be uniform, power_law, or zoology, got: $QUERY_SAMPLING" >&2
    exit 2
    ;;
esac
if [ "$MQAR_NOISE_LVL" != "0.0" ]; then
  DATA_NAME="${DATA_NAME}_noise${MQAR_NOISE_LVL}"
fi
MQAR_DATA_PATH=${MQAR_DATA_PATH:-./data/${DATA_NAME}}

# For sparse upstream MQAR, add --dense_queries false and set INPUT_SEQ_LEN to
# at least 4*NUM_KV_PAIRS. query_sampling only controls dense query ordering.

if (( TBS % (PER_DEVICE_BATCH_SIZE*NP) != 0 )); then
  echo "TBS must be divisible by PER_DEVICE_BATCH_SIZE*NP" >&2
  exit 2
fi
GRAD_ACC_STEPS=$((TBS/(PER_DEVICE_BATCH_SIZE*NP)))

if [ "$BASE_MODEL" == "mamba" ]; then
  RUN_NAME="${BASE_MODEL}_L${L}D${D}"
else
  RUN_NAME="${BASE_MODEL}_L${L}H${H}D${D}"
  if [ -n "$MAX_POSITION_EMBEDDINGS" ]; then
    RUN_NAME="${RUN_NAME}_L${MAX_POSITION_EMBEDDINGS}"
  fi
fi

RUN_NAME=${RUN_NAME}_bs_${TBS}_lr_${LR}
if [ "$BIDIRECTIONAL_ATTENTION" = true ]; then
  RUN_NAME=${RUN_NAME}_bidirectional
fi
if [ "$MQAR_NOISE_LVL" != "0.0" ]; then
  RUN_NAME=${RUN_NAME}_mqarnoise${MQAR_NOISE_LVL}
fi

if [ -n "$ADAM_BETA2" ]; then
  RUN_NAME=${RUN_NAME}_b2_${ADAM_BETA2}
fi


if [ -n "${RUN_NAME_SUFFIX:-}" ]; then
  RUN_NAME=${RUN_NAME}_${RUN_NAME_SUFFIX}
fi

# Run ID (seed index; override with e.g. RUN_IDS="1 2 3")
read -r -a N_VALUES <<< "${RUN_IDS:-1 2 3}"
if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
  if [ ! -d "$RESUME_FROM_CHECKPOINT" ]; then
    echo "[ERROR] resume checkpoint directory does not exist: $RESUME_FROM_CHECKPOINT" >&2
    exit 1
  fi
  RESUME_FROM_CHECKPOINT="$(realpath "$RESUME_FROM_CHECKPOINT")"
  RESUME_EXP_PATH="$(dirname "$RESUME_FROM_CHECKPOINT")"
  RESUME_RUN_DIR="$(basename "$RESUME_EXP_PATH")"
  if [[ ! "$RESUME_RUN_DIR" =~ ^run_([0-9]+)(_(bf16|fp16))?$ ]]; then
    echo "[ERROR] could not infer run number from resume path: $RESUME_EXP_PATH" >&2
    exit 1
  fi
  N_VALUES=("${BASH_REMATCH[1]}")
fi
for N in "${N_VALUES[@]}"; do
  # Path to save experiment results
  EXP_PATH="./runs/${DATA_NAME}/${RUN_NAME}/run_$N"

  if [ "$MIXED_PRECISION" != "no" ]; then
    EXP_PATH="${EXP_PATH}_${MIXED_PRECISION}"
  fi

  ALLOW_EXISTING=false
  if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
    EXP_PATH="$RESUME_EXP_PATH"
    ALLOW_EXISTING=true
  fi

  if ! prepare_locked_run "$EXP_PATH" "$0" "$NP" "$ALLOW_EXISTING"; then
    continue
  fi

  PORT="$(find_free_port)"

  CMD=(
    accelerate launch
      --main_process_port "$PORT"
      --num_processes "$NP"
      --mixed_precision "$MIXED_PRECISION"
      --config_file accelerate.yaml
    "$REPO_DIR/run_gpt_on_mqar.py"
      --exp_path "$EXP_PATH"
      --per_device_batch_size "$PER_DEVICE_BATCH_SIZE"
      --gradient_accumulation_steps "$GRAD_ACC_STEPS"
      --total_batch_size "$TBS"
      --vocab_size "$VOCAB_SIZE"
      --input_seq_len "$INPUT_SEQ_LEN"
      --num_kv_pairs "$NUM_KV_PAIRS"
      --mqar_noise_lvl "$MQAR_NOISE_LVL"
      --mqar_data_path "$MQAR_DATA_PATH"
      --query_sampling "$QUERY_SAMPLING"
      --power_a "$POWER_A"
      --train_num_examples "$TRAIN_NUM_EXAMPLES"
      --valid_num_examples "$VALID_NUM_EXAMPLES"
      --data_seed "$DATA_SEED"
      --learning_rate "$LR"
      --n_layer "$L"
      --n_head "$H"
      --n_embd "$D"
      --max_position_embeddings "$MAX_POSITION_EMBEDDINGS"
      --base_model "$BASE_MODEL"
      --max_steps "$MAX_STEPS"
      --eval_steps 500
      --logging_steps 500
      --warmup_steps 10000
      --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
      --stop_on_metric_value "$STOP_ON_METRIC_VALUE"
       --seed "$((142+N))"
       --save_last_checkpoint "$SAVE_LAST_CHECKPOINT"
  )

  if [ -n "$ADAM_BETA2" ]; then
    CMD+=(--adam_beta2 "$ADAM_BETA2")
  fi
  if [ "$BIDIRECTIONAL_ATTENTION" = true ]; then
    CMD+=(--bidirectional_attention)
  fi
  if [ -n "${INIT_CHECKPOINT:-}" ] && [ -z "$RESUME_FROM_CHECKPOINT" ]; then
    CMD+=(--init_checkpoint "$INIT_CHECKPOINT")
  fi
  if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
    CMD+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
  fi

  print_run_header "$EXP_PATH" "$PORT" "$NP" "$MIXED_PRECISION" "${CMD[@]}"
  start_run_timer

  set +e
  "${CMD[@]}" 2>&1 | tee -a "$RUN_LOCK_LOG"
  RC=${PIPESTATUS[0]}
  set -e

  finalize_locked_run "$EXP_PATH" "$RUN_LOCK_DIR" "$RUN_LOCK_LOG" "$RC"
done

echo "Done"
