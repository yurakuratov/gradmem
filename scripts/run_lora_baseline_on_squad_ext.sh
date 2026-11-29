#!/bin/bash
set -euo pipefail

# Supervised LoRA baseline on squad_ext: plain Llama-3.2-1B-Instruct on flat
# passage-question pairs (batch unit is QA ROWS, not passages; rows from
# different passages mix freely). See run_lora_baseline_on_squad_ext.py.
NP=${NP:-2}
LR=${LR:-1e-04}
ADAM_BETA1=${ADAM_BETA1:-0.9}
ADAM_BETA2=${ADAM_BETA2:-0.999}
TBS=${TBS:-64}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-16}
PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-$PER_DEVICE_BATCH_SIZE}
GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (PER_DEVICE_BATCH_SIZE * NP)))}

MODEL_NAME=${MODEL_NAME:-llama32_1b_instruct}
PRETRAINED_MODEL=${PRETRAINED_MODEL:-unsloth/Llama-3.2-1B-Instruct}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-None}  # None -> "all-linear"

MAX_STEPS=${MAX_STEPS:-200000}
EVAL_STEPS=${EVAL_STEPS:-500}
LOGGING_STEPS=${LOGGING_STEPS:-500}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-500}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant_with_warmup}
METRIC_FOR_BEST_MODEL=${METRIC_FOR_BEST_MODEL:-unseen_passages_token_accuracy}
ROUGE_MAX_NEW_TOKENS=${ROUGE_MAX_NEW_TOKENS:-32}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
DATA_PATH=${DATA_PATH:-./data/squad_ext}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
ACCELERATE_CONFIG=${ACCELERATE_CONFIG:-$([ "$NP" -gt 1 ] && echo accelerate_multi_gpu.yaml || echo accelerate.yaml)}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}
EXP_PATH_OVERRIDE=${EXP_PATH_OVERRIDE:-}
DRY_RUN=${DRY_RUN:-false}
RUN_IDS=${RUN_IDS:-1}
SEED=${SEED:-}

# NP=1 is the validated default; NP=2 uses DDP with the MULTI_GPU accelerate
# config, same as the GradMem squad_ext launcher. Reject anything else.
if (( NP != 1 && NP != 2 )); then
  echo "Use NP=1 (validated) or NP=2 (DDP smoke-tested); other process counts are not wired." >&2
  exit 2
fi
if (( TBS != PER_DEVICE_BATCH_SIZE * NP * GRAD_ACC_STEPS )); then
  echo "TBS must equal PER_DEVICE_BATCH_SIZE * NP * GRAD_ACC_STEPS (QA rows)." >&2
  exit 2
fi

RUN_NAME=lora_baseline_${MODEL_NAME}_r${LORA_R}a${LORA_ALPHA}
if [[ "$LORA_TARGET_MODULES" != None ]]; then RUN_NAME=${RUN_NAME}_tm; fi
if [[ "$LORA_DROPOUT" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_d${LORA_DROPOUT}; fi
# Non-default evaluation generation length for ROUGE-L F1 (report-only metric).
# 0 disables generation and keeps the default run name so resumes stay in-place.
if (( ROUGE_MAX_NEW_TOKENS > 0 && ROUGE_MAX_NEW_TOKENS != 32 )); then RUN_NAME=${RUN_NAME}_mrn${ROUGE_MAX_NEW_TOKENS}; fi
ADD_EOS=${ADD_EOS:-true}
case "$ADD_EOS" in true) EOS_TAG=_eos ;; false) EOS_TAG= ;; *) echo "ADD_EOS must be true or false" >&2; exit 2 ;; esac
RUN_NAME=${RUN_NAME}${EOS_TAG}_bs_${TBS}_lr_${LR}

if [[ "$DRY_RUN" != true && "$RESUME_FROM_CHECKPOINT" == None && -z "$EXP_PATH_OVERRIDE" ]]; then
  if [[ ! -f "$DATA_PATH/dataset_dict.json" ]]; then
    echo "Prepare the completed dataset first with scripts/prepare_squad_ext.sh." >&2
    exit 2
  fi
fi

N_VALUES=($RUN_IDS)
for N in "${N_VALUES[@]}"; do
  RUN_SEED=${SEED:-$((142 + N))}
  CLI=(
    --add_eos "$ADD_EOS"
    --per_device_batch_size "$PER_DEVICE_BATCH_SIZE"
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE"
    --gradient_accumulation_steps "$GRAD_ACC_STEPS" --total_batch_size "$TBS"
    --data_path "$DATA_PATH" --pretrained_model "$PRETRAINED_MODEL"
    --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT"
    --learning_rate "$LR" --adam_beta1 "$ADAM_BETA1" --adam_beta2 "$ADAM_BETA2"
    --max_steps "$MAX_STEPS" --eval_steps "$EVAL_STEPS" --logging_steps "$LOGGING_STEPS"
    --warmup_steps "$WARMUP_STEPS" --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
    --weight_decay "$WEIGHT_DECAY" --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --metric_for_best_model "$METRIC_FOR_BEST_MODEL"
    --rouge_max_new_tokens "$ROUGE_MAX_NEW_TOKENS"
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS" --seed "$RUN_SEED"
  )
  if [[ "$LORA_TARGET_MODULES" != None ]]; then CLI+=(--lora_target_modules "$LORA_TARGET_MODULES"); fi
  if [[ "$RESUME_FROM_CHECKPOINT" != None ]]; then CLI+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT"); fi

  # Deterministic path: the same config always lands on the same directory and is
  # refused if it already exists, so old experiments can never be overwritten and
  # duplicate launches fail fast. Resume starts fresh run dirs by design.
  EXP_PATH=${EXP_PATH_OVERRIDE:-./runs/${DATA_PATH##*/}/${RUN_NAME}/run_${N}}
  if [[ "$DRY_RUN" != true ]]; then
    if [[ -e "$EXP_PATH" && "$RESUME_FROM_CHECKPOINT" == None ]]; then
      echo "Refusing to overwrite existing experiment path: $EXP_PATH" >&2
      exit 2
    fi
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to idle GPU(s) after inspecting nvidia-smi}"
    nvidia-smi
  fi
  CMD=(accelerate launch
    --main_process_port "$((29500 + TBS + N + 1))"
    --num_processes "$NP" --mixed_precision "$MIXED_PRECISION"
    --config_file "$ACCELERATE_CONFIG"
    run_lora_baseline_on_squad_ext.py --exp_path "$EXP_PATH" "${CLI[@]}")
  printf '%q ' "${CMD[@]}"
  printf '\n'
  if [[ "$DRY_RUN" != true ]]; then "${CMD[@]}"; fi
done
echo "Done"
