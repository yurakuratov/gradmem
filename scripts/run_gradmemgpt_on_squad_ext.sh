#!/bin/bash
set -euo pipefail

# All regular SQuAD launcher settings remain visible here. Batch units are
# PASSAGES; each passage contributes every training question in the same READ.
NP=${NP:-2}
LR=${LR:-1e-04}
ADAM_BETA1=${ADAM_BETA1:-0.9}
ADAM_BETA2=${ADAM_BETA2:-0.999}
TBS=${TBS:-64}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-8}
GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (PER_DEVICE_BATCH_SIZE * NP)))}
USE_GRAD_CKPT=${USE_GRAD_CKPT:-false}

MODEL_NAME=${MODEL_NAME:-llama32_1b}
PRETRAINED_MODEL=${PRETRAINED_MODEL:-unsloth/Llama-3.2-1B-Instruct}
BASE_MODEL=${BASE_MODEL:-None}
TOKENIZER_PATH=${TOKENIZER_PATH:-unsloth/Llama-3.2-1B-Instruct}
N_LAYER=${N_LAYER:-4}
N_HEAD=${N_HEAD:-4}
N_EMBD=${N_EMBD:-128}
INIT_BASE_CHECKPOINT=${INIT_BASE_CHECKPOINT:-None}
INIT_CHECKPOINT=${INIT_CHECKPOINT:-None}

# GradMemGPT parameters from the regular launcher.
N_MEM_TOKENS=${N_MEM_TOKENS:-8}  # Ignored by LoRA fast memory.
N_CTRL_TOKENS=${N_CTRL_TOKENS:-0}
K=${K:-1}
INNER_LR=${INNER_LR:-0.4}
K_SAMPLING=${K_SAMPLING:-false}
K_MIN=${K_MIN:-$K}
K_MAX=${K_MAX:-$K}
ILR_MIN=${ILR_MIN:-$INNER_LR}
ILR_MAX=${ILR_MAX:-$INNER_LR}
ILR_SAMPLE_UNIQUE=${ILR_SAMPLE_UNIQUE:-false}
LAST_K_SECOND_ORDER=${LAST_K_SECOND_ORDER:-$K}
INNER_CLIP_VALUE=${INNER_CLIP_VALUE:-None}
INNER_CLIP_NORM=${INNER_CLIP_NORM:-None}
USE_ADAM=${USE_ADAM:-false}
MEMORY_NOISE_SIGMA=${MEMORY_NOISE_SIGMA:-0.0}
GRAD_MODE=${GRAD_MODE:-second}
USE_MEM_PROJ=${USE_MEM_PROJ:-false}  # Prefix projection is unsupported with LoRA.
MEM_PROJ_MODE=${MEM_PROJ_MODE:-none}
USE_WRITE_HEAD=${USE_WRITE_HEAD:-false}
READ_FOCAL_GAMMA=${READ_FOCAL_GAMMA:-0.0}
ATTN_IMPL=${ATTN_IMPL:-eager}  # Supports higher-order gradients.

# LoRA fast memory and the distinct, meta-learned WRITE-only LoRA.
MEMORY_BACKEND=${MEMORY_BACKEND:-lora}
LORA_MEM_PLACEMENT=${LORA_MEM_PLACEMENT:-between_layers}
LORA_MEM_R=${LORA_MEM_R:-16}
LORA_MEM_ALPHA=${LORA_MEM_ALPHA:-32}
LORA_MEM_DROPOUT=${LORA_MEM_DROPOUT:-0.0}
LORA_MEM_LAYERS=${LORA_MEM_LAYERS:-all}
LORA_MEM_TARGET_MODULES=${LORA_MEM_TARGET_MODULES:-None}
KV_MEM_LAYERS=${KV_MEM_LAYERS:-all}
USE_WRITE_LORA=${USE_WRITE_LORA:-true}
WRITE_LORA_R=${WRITE_LORA_R:-8}
WRITE_LORA_ALPHA=${WRITE_LORA_ALPHA:-16}
WRITE_LORA_DROPOUT=${WRITE_LORA_DROPOUT:-0.0}
WRITE_LORA_TARGET_MODULES=${WRITE_LORA_TARGET_MODULES:-None}
FREEZE_BACKBONE=${FREEZE_BACKBONE:-false}

# The regular launcher's previously inline training constants are variables too.
MAX_STEPS=${MAX_STEPS:-200000}
EVAL_STEPS=${EVAL_STEPS:-500}
LOGGING_STEPS=${LOGGING_STEPS:-500}
WARMUP_STEPS=${WARMUP_STEPS:-10000}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-500}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant_with_warmup}
METRIC_FOR_BEST_MODEL=${METRIC_FOR_BEST_MODEL:-unseen_passages_token_accuracy}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
DATA_NAME=${DATA_NAME:-squad_ext}
DATA_PATH=${DATA_PATH:-./data/$DATA_NAME}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
ACCELERATE_CONFIG=${ACCELERATE_CONFIG:-accelerate.yaml}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}
EVAL_ONLY=${EVAL_ONLY:-false}
EXP_PATH_OVERRIDE=${EXP_PATH_OVERRIDE:-}
DRY_RUN=${DRY_RUN:-false}
RUN_IDS=${RUN_IDS:-1}
SEED=${SEED:-}

if (( NP != 1 )); then
  echo "Use NP=1: accelerate.yaml and this grouped runner are validated for one process." >&2
  exit 2
fi
if (( TBS != PER_DEVICE_BATCH_SIZE * NP * GRAD_ACC_STEPS )); then
  echo "TBS must equal PER_DEVICE_BATCH_SIZE * NP * GRAD_ACC_STEPS (passages)." >&2
  exit 2
fi
if [[ "$USE_GRAD_CKPT" == true ]]; then
  echo "Grouped LoRA requires USE_GRAD_CKPT=false to preserve stateful hook gradients." >&2
  exit 2
fi

# Preserve the regular script's run-name changes, then add the grouped/LoRA tags.
RUN_NAME=gradmem_${MODEL_NAME}_mq_${MEMORY_BACKEND}_mem${N_MEM_TOKENS}
if [[ "$MEMORY_BACKEND" == lora ]]; then
  RUN_NAME=${RUN_NAME}_r${LORA_MEM_R}a${LORA_MEM_ALPHA}_${LORA_MEM_PLACEMENT}
fi
if [[ "$ATTN_IMPL" != eager ]]; then RUN_NAME=${RUN_NAME}_attn_${ATTN_IMPL}; fi
if (( N_CTRL_TOKENS > 0 )); then RUN_NAME=${RUN_NAME}_c${N_CTRL_TOKENS}; fi
RUN_NAME=${RUN_NAME}_K${K}_ilr${INNER_LR}
if [[ "$K_SAMPLING" == true ]]; then
  RUN_NAME=${RUN_NAME}_Ksample${K_MIN}-${K_MAX}_ilr${ILR_MIN}-${ILR_MAX}_unique${ILR_SAMPLE_UNIQUE}
fi
if [[ "$LAST_K_SECOND_ORDER" != "$K" && "$GRAD_MODE" == second ]]; then
  RUN_NAME=${RUN_NAME}_last_K${LAST_K_SECOND_ORDER}
fi
if [[ "$INNER_CLIP_VALUE" != None ]]; then RUN_NAME=${RUN_NAME}_icv${INNER_CLIP_VALUE}; fi
if [[ "$INNER_CLIP_NORM" != None ]]; then RUN_NAME=${RUN_NAME}_icn${INNER_CLIP_NORM}; fi
if [[ "$USE_MEM_PROJ" == true ]]; then
  RUN_NAME=${RUN_NAME}_mem_proj
  if [[ "$MEM_PROJ_MODE" == per_sample ]]; then RUN_NAME=${RUN_NAME}_ps; fi
fi
if [[ "$USE_WRITE_HEAD" == true ]]; then RUN_NAME=${RUN_NAME}_whead; fi
if [[ "$READ_FOCAL_GAMMA" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_focal${READ_FOCAL_GAMMA}; fi
if [[ "$USE_WRITE_LORA" == true ]]; then
  RUN_NAME=${RUN_NAME}_wlora${WRITE_LORA_R}a${WRITE_LORA_ALPHA}
fi
if [[ "$FREEZE_BACKBONE" == true ]]; then RUN_NAME=${RUN_NAME}_frozen; fi
RUN_NAME=${RUN_NAME}_grad_${GRAD_MODE}
if [[ "$USE_ADAM" == true ]]; then RUN_NAME=${RUN_NAME}_with_adam; fi
if [[ "$USE_GRAD_CKPT" == true ]]; then RUN_NAME=${RUN_NAME}_gc; fi
RUN_NAME=${RUN_NAME}_bs_${TBS}_lr_${LR}

if [[ "$DRY_RUN" != true ]]; then
  : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one idle GPU after inspecting nvidia-smi}"
  nvidia-smi
  if [[ ! -f "$DATA_PATH/dataset_dict.json" ]]; then
    echo "Prepare the completed dataset first with scripts/prepare_squad_ext.sh." >&2
    exit 2
  fi
fi

N_VALUES=($RUN_IDS)
for N in "${N_VALUES[@]}"; do
  RND=$(date +%Y%m%d%H%M%S)
  RUN_SEED=${SEED:-$((142 + N))}
  CLI=(
    --per_device_batch_size "$PER_DEVICE_BATCH_SIZE"
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE"
    --gradient_accumulation_steps "$GRAD_ACC_STEPS" --total_batch_size "$TBS"
    --data_path "$DATA_PATH" --dataset_name "$DATA_NAME" --tokenizer_path "$TOKENIZER_PATH"
    --learning_rate "$LR" --adam_beta1 "$ADAM_BETA1" --adam_beta2 "$ADAM_BETA2"
    --n_layer "$N_LAYER" --n_head "$N_HEAD" --n_embd "$N_EMBD"
    --memory_backend "$MEMORY_BACKEND" --n_mem_tokens "$N_MEM_TOKENS"
    --n_ctrl_tokens "$N_CTRL_TOKENS" --K "$K" --K_sampling "$K_SAMPLING"
    --K_min "$K_MIN" --K_max "$K_MAX" --ilr_min "$ILR_MIN" --ilr_max "$ILR_MAX"
    --ilr_sample_unique "$ILR_SAMPLE_UNIQUE" --last_K_second_order "$LAST_K_SECOND_ORDER"
    --inner_lr "$INNER_LR" --use_adam "$USE_ADAM" --memory_noise_sigma "$MEMORY_NOISE_SIGMA"
    --grad_mode "$GRAD_MODE" --attn_implementation "$ATTN_IMPL"
    --read_focal_gamma "$READ_FOCAL_GAMMA"
    --use_mem_proj "$USE_MEM_PROJ" --mem_proj_mode "$MEM_PROJ_MODE"
    --use_write_head "$USE_WRITE_HEAD" --use_gradient_checkpointing "$USE_GRAD_CKPT"
    --lora_mem_placement "$LORA_MEM_PLACEMENT" --lora_mem_r "$LORA_MEM_R"
    --lora_mem_alpha "$LORA_MEM_ALPHA" --lora_mem_dropout "$LORA_MEM_DROPOUT"
    --lora_mem_layers "$LORA_MEM_LAYERS" --kv_mem_layers "$KV_MEM_LAYERS"
    --use_write_lora "$USE_WRITE_LORA" --write_lora_r "$WRITE_LORA_R"
    --write_lora_alpha "$WRITE_LORA_ALPHA" --write_lora_dropout "$WRITE_LORA_DROPOUT"
    --freeze_backbone "$FREEZE_BACKBONE"
    --max_steps "$MAX_STEPS" --eval_steps "$EVAL_STEPS" --logging_steps "$LOGGING_STEPS"
    --warmup_steps "$WARMUP_STEPS" --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
    --weight_decay "$WEIGHT_DECAY" --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --metric_for_best_model "$METRIC_FOR_BEST_MODEL"
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS"
    --eval_only "$EVAL_ONLY" --seed "$RUN_SEED"
  )
  if [[ "$PRETRAINED_MODEL" != None ]]; then CLI+=(--pretrained_model "$PRETRAINED_MODEL"); fi
  if [[ "$BASE_MODEL" != None ]]; then CLI+=(--base_model "$BASE_MODEL"); fi
  if [[ "$PRETRAINED_MODEL" == None ]]; then
    # Explicit empty string is normalized by the Python runner for scratch models.
    CLI+=(--pretrained_model "")
  fi
  if [[ "$INIT_BASE_CHECKPOINT" != None ]]; then CLI+=(--init_base_checkpoint "$INIT_BASE_CHECKPOINT"); fi
  if [[ "$INIT_CHECKPOINT" != None ]]; then CLI+=(--init_checkpoint "$INIT_CHECKPOINT"); fi
  if [[ "$INNER_CLIP_VALUE" != None ]]; then CLI+=(--inner_clip_value "$INNER_CLIP_VALUE"); fi
  if [[ "$INNER_CLIP_NORM" != None ]]; then CLI+=(--inner_clip_norm "$INNER_CLIP_NORM"); fi
  if [[ "$LORA_MEM_TARGET_MODULES" != None ]]; then CLI+=(--lora_mem_target_modules "$LORA_MEM_TARGET_MODULES"); fi
  if [[ "$WRITE_LORA_TARGET_MODULES" != None ]]; then CLI+=(--write_lora_target_modules "$WRITE_LORA_TARGET_MODULES"); fi
  if [[ "$RESUME_FROM_CHECKPOINT" != None ]]; then CLI+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT"); fi

  # Include every forwarded setting (including module lists, dropout, init paths,
  # seed, batch size and schedule) plus dataset provenance in the name digest.
  DATA_FINGERPRINT=missing
  if [[ -f "$DATA_PATH/split_manifest.json" ]]; then
    DATA_FINGERPRINT=$(sha256sum "$DATA_PATH/split_manifest.json")
  fi
  ACCELERATE_FINGERPRINT=missing
  if [[ -f "$ACCELERATE_CONFIG" ]]; then
    ACCELERATE_FINGERPRINT=$(sha256sum "$ACCELERATE_CONFIG")
  fi
  CONFIG_HASH=$(printf '%s\0' "${CLI[@]}" "$MIXED_PRECISION" \
    "$DATA_FINGERPRINT" "$ACCELERATE_FINGERPRINT" | sha256sum)
  CONFIG_HASH=${CONFIG_HASH:0:10}
  EXP_PATH=${EXP_PATH_OVERRIDE:-./runs/${DATA_NAME}/${RUN_NAME}_cfg${CONFIG_HASH}/run_${N}_${RND}}
  CMD=(accelerate launch
    --main_process_port "$((29500 + TBS + N + 1))"
    --num_processes "$NP" --mixed_precision "$MIXED_PRECISION"
    --config_file "$ACCELERATE_CONFIG"
    run_gradmemgpt_on_squad_ext.py --exp_path "$EXP_PATH" "${CLI[@]}")
  printf '%q ' "${CMD[@]}"
  printf '\n'
  if [[ "$DRY_RUN" != true ]]; then "${CMD[@]}"; fi
done
echo "Done"
