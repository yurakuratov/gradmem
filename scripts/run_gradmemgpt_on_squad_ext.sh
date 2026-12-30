#!/bin/bash
set -euo pipefail

# All regular SQuAD launcher settings remain visible here. Batch units are
# PASSAGES; each passage contributes up to MAX_Q_PER_PASSAGE questions per READ.
NP=${NP:-2}
LR=${LR:-1e-04}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
ADAM_BETA1=${ADAM_BETA1:-0.9}
ADAM_BETA2=${ADAM_BETA2:-0.999}
TBS=${TBS:-64}
MAX_Q_PER_PASSAGE=${MAX_Q_PER_PASSAGE:-0}  # 0 keeps all training questions.
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-16}
GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (PER_DEVICE_BATCH_SIZE * NP)))}
USE_GRAD_CKPT=${USE_GRAD_CKPT:-false}

MODEL_NAME=${MODEL_NAME:-gemma_2_2b_it}
# PRETRAINED_MODEL=${PRETRAINED_MODEL:-unsloth/Llama-3.2-1B-Instruct}
PRETRAINED_MODEL=${PRETRAINED_MODEL:-google/gemma-2-2b-it}
BASE_MODEL=${BASE_MODEL:-None}
TOKENIZER_PATH=${TOKENIZER_PATH:-$PRETRAINED_MODEL}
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
K_SAMPLING=${K_SAMPLING:-true}
K_MIN=${K_MIN:-1}
K_MAX=${K_MAX:-4}
ILR_MIN=${ILR_MIN:-0.1}
ILR_MAX=${ILR_MAX:-1.0}
ILR_SAMPLE_UNIQUE=${ILR_SAMPLE_UNIQUE:-true}
ILR_WARMUP_STEPS=${ILR_WARMUP_STEPS:-0}
LAST_K_SECOND_ORDER=${LAST_K_SECOND_ORDER:-1}
INNER_CLIP_VALUE=${INNER_CLIP_VALUE:-None}
INNER_CLIP_NORM=${INNER_CLIP_NORM:-1.0}
USE_ADAM=${USE_ADAM:-false}
MEMORY_NOISE_SIGMA=${MEMORY_NOISE_SIGMA:-0.0}
GRAD_MODE=${GRAD_MODE:-second}
USE_MEM_PROJ=${USE_MEM_PROJ:-false}  # Prefix projection is unsupported with LoRA.
MEM_PROJ_MODE=${MEM_PROJ_MODE:-none}
USE_WRITE_HEAD=${USE_WRITE_HEAD:-false}
READ_FOCAL_GAMMA=${READ_FOCAL_GAMMA:-0.0}
USE_FUSED_OPS=${USE_FUSED_OPS:-true}
USE_INNER_LOOP_CHECKPOINTING=${USE_INNER_LOOP_CHECKPOINTING:-false}
ATTN_IMPL=${ATTN_IMPL:-eager}  # Supports higher-order gradients.

# LoRA fast memory and the distinct, meta-learned WRITE-only LoRA.
MEMORY_BACKEND=${MEMORY_BACKEND:-lora}
# Inner WRITE objective: reconstruction (default) | energy | energy_with_reconstruction.
WRITE_OBJECTIVE=${WRITE_OBJECTIVE:-energy}
WRITE_ENERGY_WEIGHT=${WRITE_ENERGY_WEIGHT:-1.0}
WRITE_RECONSTRUCTION_WEIGHT=${WRITE_RECONSTRUCTION_WEIGHT:-1.0}
USE_LAYERWISE_ENERGY=${USE_LAYERWISE_ENERGY:-false}
ENERGY_HEAD_HIDDEN_DIM=${ENERGY_HEAD_HIDDEN_DIM:-None}
LORA_MEM_PLACEMENT=${LORA_MEM_PLACEMENT:-between_layers}
LORA_MEM_R=${LORA_MEM_R:-16}
LORA_MEM_PROJ_R=${LORA_MEM_PROJ_R:-0}
LORA_MEM_PROJ_MODE=${LORA_MEM_PROJ_MODE:-linear}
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
MAX_STEPS=${MAX_STEPS:-10000}
EVAL_STEPS=${EVAL_STEPS:-250}
LOGGING_STEPS=${LOGGING_STEPS:-250}
WARMUP_STEPS=${WARMUP_STEPS:-10000}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-500}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant_with_warmup}
METRIC_FOR_BEST_MODEL=${METRIC_FOR_BEST_MODEL:-unseen_passages_token_accuracy}
ROUGE_MAX_NEW_TOKENS=${ROUGE_MAX_NEW_TOKENS:-0}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
DATASET_FORMAT=${DATASET_FORMAT:-squad}
PACK_CONTEXT_TOKENS=${PACK_CONTEXT_TOKENS:-0}
PACK_MAX_QUERIES=${PACK_MAX_QUERIES:-24}
PACK_MIX_D2L=${PACK_MIX_D2L:-false}
OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-ce}
FAIL_ON_NONFINITE=${FAIL_ON_NONFINITE:-false}
OOM_RETRY=${OOM_RETRY:-false}
GEN_LORA_L1_REG_COEF=${GEN_LORA_L1_REG_COEF:-0.0}
DATA_NAME=${DATA_NAME:-squad_grouped}
DATA_PATH=${DATA_PATH:-./data/$DATA_NAME}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
ACCELERATE_CONFIG=${ACCELERATE_CONFIG:-$([ "$NP" -gt 1 ] && echo accelerate_multi_gpu.yaml || echo accelerate.yaml)}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}
EVAL_ONLY=${EVAL_ONLY:-false}
EVAL_HELDOUT_QUESTIONS=${EVAL_HELDOUT_QUESTIONS:-true}
GENERATION_EVAL_STEPS=${GENERATION_EVAL_STEPS:-0}
GENERATION_EVAL_DATA_ROOT=${GENERATION_EVAL_DATA_ROOT:-./data}
GENERATION_EVAL_BATCH_SIZE=${GENERATION_EVAL_BATCH_SIZE:-16}
GENERATION_EVAL_MAX_NEW_TOKENS=${GENERATION_EVAL_MAX_NEW_TOKENS:-256}
# Python entry point; probe_squad_ext_nan.py wraps the same runner for NaN diagnosis.
RUNNER_PY=${RUNNER_PY:-run_gradmemgpt_on_squad_ext.py}
EXP_PATH_OVERRIDE=${EXP_PATH_OVERRIDE:-}
DRY_RUN=${DRY_RUN:-false}
RUN_IDS=${RUN_IDS:-1}
SEED=${SEED:-}

# NP=1 is the validated default; NP=2 uses DDP with the MULTI_GPU accelerate config
# and was smoke-tested (identical TBS via GRAD_ACC_STEPS). Reject anything else.
if (( NP != 1 && NP != 2 && NP != 4 )); then
  echo "Use NP=1, NP=2 or NP=4; multi-GPU runs require a matched DDP smoke test." >&2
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

# Identify the WRITE objective up front, then add grouped/backend details.
case "$WRITE_OBJECTIVE" in
  reconstruction) METHOD_NAME=gradmem ;;
  energy|energy_with_reconstruction) METHOD_NAME=energygradmem ;;
  *) echo "Unsupported WRITE_OBJECTIVE: $WRITE_OBJECTIVE" >&2; exit 2 ;;
esac
RUN_NAME=${METHOD_NAME}_${MODEL_NAME}_mq_${MEMORY_BACKEND}
if [[ "$MAX_GRAD_NORM" != 1.0 ]]; then RUN_NAME=${RUN_NAME}_ogn${MAX_GRAD_NORM}; fi
case "$MEMORY_BACKEND" in
  prefix) RUN_NAME=${RUN_NAME}_mem${N_MEM_TOKENS} ;;
  lora)
    RUN_NAME=${RUN_NAME}_r${LORA_MEM_R}a${LORA_MEM_ALPHA}_${LORA_MEM_PLACEMENT}
    if [[ "$LORA_MEM_DROPOUT" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_d${LORA_MEM_DROPOUT}; fi
    if [[ "$LORA_MEM_LAYERS" != all ]]; then RUN_NAME=${RUN_NAME}_layers_${LORA_MEM_LAYERS}; fi
    if [[ "$LORA_MEM_TARGET_MODULES" != None && -n "$LORA_MEM_TARGET_MODULES" ]]; then
      RUN_NAME=${RUN_NAME}_tm_${LORA_MEM_TARGET_MODULES//,/-}
    fi
    ;;
  kv_cache)
    RUN_NAME=${RUN_NAME}_mem${N_MEM_TOKENS}
    if [[ "$KV_MEM_LAYERS" != all ]]; then RUN_NAME=${RUN_NAME}_layers_${KV_MEM_LAYERS}; fi
    ;;
  *) echo "Unsupported MEMORY_BACKEND: $MEMORY_BACKEND" >&2; exit 2 ;;
esac
if [[ "$LORA_MEM_PROJ_R" != 0 ]]; then
  RUN_NAME=${RUN_NAME}_mproj${LORA_MEM_PROJ_R}
  if [[ "$LORA_MEM_PROJ_MODE" != linear ]]; then RUN_NAME=${RUN_NAME}_${LORA_MEM_PROJ_MODE}; fi
fi
if [[ "$ATTN_IMPL" != eager ]]; then RUN_NAME=${RUN_NAME}_attn_${ATTN_IMPL}; fi
if (( N_CTRL_TOKENS > 0 )); then RUN_NAME=${RUN_NAME}_c${N_CTRL_TOKENS}; fi
RUN_NAME=${RUN_NAME}_K${K}_ilr${INNER_LR}
if [[ "$K_SAMPLING" == true ]]; then
  RUN_NAME=${RUN_NAME}_Ksample${K_MIN}-${K_MAX}_ilr${ILR_MIN}-${ILR_MAX}
  if [ "$ILR_WARMUP_STEPS" -gt 0 ]; then
    RUN_NAME=${RUN_NAME}_ilrw${ILR_WARMUP_STEPS}
  fi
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
# Mixed mode also gets its weights, distinguishing it from energy-only WRITE.
if [[ "$WRITE_OBJECTIVE" == energy_with_reconstruction ]]; then
  RUN_NAME=${RUN_NAME}_recon${WRITE_RECONSTRUCTION_WEIGHT}_eweight${WRITE_ENERGY_WEIGHT}
fi
if [[ "$USE_LAYERWISE_ENERGY" == true ]]; then RUN_NAME=${RUN_NAME}_le; fi
RUN_NAME=${RUN_NAME}_grad_${GRAD_MODE}
if [[ "$USE_ADAM" == true ]]; then RUN_NAME=${RUN_NAME}_with_adam; fi
if [[ "$USE_GRAD_CKPT" == true ]]; then RUN_NAME=${RUN_NAME}_gc; fi
if (( GENERATION_EVAL_STEPS > 0 )); then
  RUN_NAME=${RUN_NAME}_geneval${GENERATION_EVAL_STEPS}_gb${GENERATION_EVAL_BATCH_SIZE}_gn${GENERATION_EVAL_MAX_NEW_TOKENS}
fi
if [[ "$EVAL_HELDOUT_QUESTIONS" != true ]]; then RUN_NAME=${RUN_NAME}_noqholdout; fi
# Non-default evaluation generation length for ROUGE-L F1 (report-only metric).
# 0 disables generation and keeps the default run name so resumes stay in-place.
if (( ROUGE_MAX_NEW_TOKENS > 0 && ROUGE_MAX_NEW_TOKENS != 32 )); then RUN_NAME=${RUN_NAME}_mrn${ROUGE_MAX_NEW_TOKENS}; fi
ADD_EOS=${ADD_EOS:-true}
case "$ADD_EOS" in true) EOS_TAG=_eos ;; false) EOS_TAG= ;; *) echo "ADD_EOS must be true or false" >&2; exit 2 ;; esac
if [[ "$ADD_EOS" == true && "$PRETRAINED_MODEL" == *gemma* ]]; then EOS_TAG=_eot; fi
if [[ "$MAX_STEPS" != 10000 ]]; then RUN_NAME=${RUN_NAME}_steps${MAX_STEPS}; fi
if [[ "$WARMUP_STEPS" != 10000 ]]; then RUN_NAME=${RUN_NAME}_warm${WARMUP_STEPS}; fi
if [[ "$LR_SCHEDULER_TYPE" != constant_with_warmup ]]; then RUN_NAME=${RUN_NAME}_sched${LR_SCHEDULER_TYPE}; fi
if [[ "$WEIGHT_DECAY" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_wd${WEIGHT_DECAY}; fi
if [[ "$GEN_LORA_L1_REG_COEF" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_l1${GEN_LORA_L1_REG_COEF}; fi
if [[ "$OOM_RETRY" == true ]]; then RUN_NAME=${RUN_NAME}_oomretry; fi
if [[ "$FAIL_ON_NONFINITE" == true ]]; then RUN_NAME=${RUN_NAME}_finiteguard; fi
if [[ "$DATASET_FORMAT" != squad ]]; then RUN_NAME=${RUN_NAME}_${DATASET_FORMAT}_${OUTER_OBJECTIVE}_${MIXED_PRECISION}; fi
if (( PACK_CONTEXT_TOKENS > 0 )); then RUN_NAME=${RUN_NAME}_pack${PACK_CONTEXT_TOKENS}_pq${PACK_MAX_QUERIES}; fi
if [[ "$PACK_MIX_D2L" == true ]]; then RUN_NAME=${RUN_NAME}_mixd2l; fi
if [[ "$INIT_CHECKPOINT" != None ]]; then RUN_NAME=${RUN_NAME}_initckpt; fi
RUN_NAME=${RUN_NAME}${EOS_TAG}_bs_${TBS}_lr_${LR}
if [[ "$MAX_Q_PER_PASSAGE" != 0 ]]; then RUN_NAME=${RUN_NAME}_maxq${MAX_Q_PER_PASSAGE}; fi
if [[ "$MEMORY_NOISE_SIGMA" != 0.0 ]]; then RUN_NAME=${RUN_NAME}_mnoise${MEMORY_NOISE_SIGMA}; fi

# Guard against Linux/NFS 255-byte directory-name limit while staying collision-free.
if (( ${#RUN_NAME} > 160 )); then
  RUN_HASH=$(printf '%s' "$RUN_NAME" | python3 -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.read().encode()).hexdigest()[:10])")
  RUN_NAME="${RUN_NAME:0:145}_h${RUN_HASH}"
fi

if [[ "$DRY_RUN" != true && -z "$EXP_PATH_OVERRIDE" ]]; then
  if [[ ! -f "$DATA_PATH/dataset_dict.json" ]]; then
    echo "Prepare the completed dataset first with scripts/prepare_squad_ext.sh." >&2
    exit 2
  fi
fi

N_VALUES=($RUN_IDS)
for N in "${N_VALUES[@]}"; do
  RUN_SEED=${SEED:-$((142 + N))}
  CLI=(
    --oom_retry "$OOM_RETRY"
    --dataset_format "$DATASET_FORMAT" --outer_objective "$OUTER_OBJECTIVE" --pack_context_tokens "$PACK_CONTEXT_TOKENS" --pack_max_queries "$PACK_MAX_QUERIES" --pack_mix_d2l "$PACK_MIX_D2L" --fail_on_nonfinite "$FAIL_ON_NONFINITE" --gen_lora_l1_reg_coef "$GEN_LORA_L1_REG_COEF"
    --add_eos "$ADD_EOS"
    --max_q_per_passage "$MAX_Q_PER_PASSAGE"
    --per_device_batch_size "$PER_DEVICE_BATCH_SIZE"
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE"
    --gradient_accumulation_steps "$GRAD_ACC_STEPS" --total_batch_size "$TBS"
    --data_path "$DATA_PATH" --dataset_name "$DATA_NAME" --tokenizer_path "$TOKENIZER_PATH"
    --learning_rate "$LR" --max_grad_norm "$MAX_GRAD_NORM" --adam_beta1 "$ADAM_BETA1" --adam_beta2 "$ADAM_BETA2"
    --n_layer "$N_LAYER" --n_head "$N_HEAD" --n_embd "$N_EMBD"
    --memory_backend "$MEMORY_BACKEND" --n_mem_tokens "$N_MEM_TOKENS"
    --n_ctrl_tokens "$N_CTRL_TOKENS" --K "$K" --K_sampling "$K_SAMPLING"
    --K_min "$K_MIN" --K_max "$K_MAX" --ilr_min "$ILR_MIN" --ilr_max "$ILR_MAX"
    --ilr_sample_unique "$ILR_SAMPLE_UNIQUE" --ilr_warmup_steps "$ILR_WARMUP_STEPS" --last_K_second_order "$LAST_K_SECOND_ORDER"
    --inner_lr "$INNER_LR" --use_adam "$USE_ADAM" --memory_noise_sigma "$MEMORY_NOISE_SIGMA"
    --grad_mode "$GRAD_MODE" --attn_implementation "$ATTN_IMPL"
    --read_focal_gamma "$READ_FOCAL_GAMMA" --use_fused_ops "$USE_FUSED_OPS" \
    --use_inner_loop_checkpointing "$USE_INNER_LOOP_CHECKPOINTING"
    --use_mem_proj "$USE_MEM_PROJ" --mem_proj_mode "$MEM_PROJ_MODE"
    --use_write_head "$USE_WRITE_HEAD" --use_gradient_checkpointing "$USE_GRAD_CKPT"
    --lora_mem_placement "$LORA_MEM_PLACEMENT" --lora_mem_r "$LORA_MEM_R"
    --lora_mem_proj_r "$LORA_MEM_PROJ_R" --lora_mem_proj_mode "$LORA_MEM_PROJ_MODE"
    --lora_mem_alpha "$LORA_MEM_ALPHA" --lora_mem_dropout "$LORA_MEM_DROPOUT"
    --lora_mem_layers "$LORA_MEM_LAYERS" --kv_mem_layers "$KV_MEM_LAYERS"
    --use_write_lora "$USE_WRITE_LORA" --write_lora_r "$WRITE_LORA_R"
    --write_lora_alpha "$WRITE_LORA_ALPHA" --write_lora_dropout "$WRITE_LORA_DROPOUT"
    --freeze_backbone "$FREEZE_BACKBONE"
    --write_objective "$WRITE_OBJECTIVE" --write_energy_weight "$WRITE_ENERGY_WEIGHT"
    --write_reconstruction_weight "$WRITE_RECONSTRUCTION_WEIGHT" --use_layerwise_energy "$USE_LAYERWISE_ENERGY"
    --max_steps "$MAX_STEPS" --eval_steps "$EVAL_STEPS" --logging_steps "$LOGGING_STEPS"
    --warmup_steps "$WARMUP_STEPS" --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
    --weight_decay "$WEIGHT_DECAY" --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --metric_for_best_model "$METRIC_FOR_BEST_MODEL"
    --rouge_max_new_tokens "$ROUGE_MAX_NEW_TOKENS"
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS"
    --eval_only "$EVAL_ONLY" --eval_heldout_questions "$EVAL_HELDOUT_QUESTIONS" --seed "$RUN_SEED"
    --generation_eval_steps "$GENERATION_EVAL_STEPS" --generation_eval_data_root "$GENERATION_EVAL_DATA_ROOT"
    --generation_eval_batch_size "$GENERATION_EVAL_BATCH_SIZE" --generation_eval_max_new_tokens "$GENERATION_EVAL_MAX_NEW_TOKENS"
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
  if [[ "$ENERGY_HEAD_HIDDEN_DIM" != None ]]; then CLI+=(--energy_head_hidden_dim "$ENERGY_HEAD_HIDDEN_DIM"); fi
  if [[ "$WRITE_LORA_TARGET_MODULES" != None ]]; then CLI+=(--write_lora_target_modules "$WRITE_LORA_TARGET_MODULES"); fi
  if [[ "$RESUME_FROM_CHECKPOINT" != None ]]; then CLI+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT"); fi

  # Deterministic path: the same config always lands on the same directory and is
  # refused if it already exists, so old experiments can never be overwritten and
  # duplicate launches fail fast. Resume starts fresh run dirs by design.
  EXP_PATH=${EXP_PATH_OVERRIDE:-./runs/${DATA_NAME}/${RUN_NAME}/run_${N}}
  if [[ "$DRY_RUN" != true ]]; then
    if [[ -e "$EXP_PATH" && "$RESUME_FROM_CHECKPOINT" == None ]]; then
      echo "Refusing to overwrite existing experiment path: $EXP_PATH" >&2
      exit 2
    fi
    # Require explicit GPU selection locally; Cloud.ru manages GPU allocation.
    if [[ -z "${CLOUDRU_JOB_DIR:-}" ]]; then
      : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to idle GPUs after inspecting nvidia-smi}"
    fi
    # Validate visibility without overriding the scheduler's GPU settings.
    python -c '
import sys
import torch

required = int(sys.argv[1])
visible = torch.cuda.device_count()
print(f"Visible GPUs: {visible}; requested processes: {required}")
if visible < required:
    raise SystemExit(f"Need {required} GPUs, but only {visible} are visible")
' "$NP"
    nvidia-smi
  fi
  CMD=(accelerate launch
    --main_process_port "$((29500 + TBS + N + 1))"
    --num_processes "$NP" --mixed_precision "$MIXED_PRECISION"
    --config_file "$ACCELERATE_CONFIG"
    "$RUNNER_PY" --exp_path "$EXP_PATH" "${CLI[@]}")
  printf '%q ' "${CMD[@]}"
  printf '\n'
  if [[ "$DRY_RUN" != true ]]; then
    (
      # Cloud.ru's single MPI parent exports rank 0 to both Accelerate
      # children; DeepSpeed rejects that inherited rank on local rank 1.
      if [[ -n "${CLOUDRU_JOB_DIR:-}" ]]; then
        for var in "${!OMPI_@}"; do unset "$var"; done
      fi
      "${CMD[@]}"
    )
  fi
done
echo "Done"
