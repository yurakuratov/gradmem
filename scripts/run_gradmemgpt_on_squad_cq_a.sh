#!/bin/bash

# Define arguments for the script
NP=${NP:-1}  # Default to 1 process if not set
LR=1e-04
ADAM_BETA1=${ADAM_BETA1:-0.9}
ADAM_BETA2=${ADAM_BETA2:-0.999}
TBS=64
PER_DEVICE_BATCH_SIZE=32
GRAD_ACC_STEPS=$(($TBS/($PER_DEVICE_BATCH_SIZE*$NP)))
USE_GRAD_CKPT=false

MODEL_NAME=gpt2
PRETRAINED_MODEL=gpt2


# GradMemGPT specific parameters
N_MEM_TOKENS=8
N_CTRL_TOKENS=0
K=2
LAST_K_SECOND_ORDER=2
INNER_LR=0.03
K_SAMPLING=${K_SAMPLING:-false}
K_MIN=${K_MIN:-$K}
K_MAX=${K_MAX:-$K}
ILR_MIN=${ILR_MIN:-$INNER_LR}
ILR_MAX=${ILR_MAX:-$INNER_LR}
ILR_SAMPLE_UNIQUE=${ILR_SAMPLE_UNIQUE:-false}
INNER_CLIP_VALUE=None
INNER_CLIP_NORM=None
USE_ADAM=false
MEMORY_NOISE_SIGMA=${MEMORY_NOISE_SIGMA:-0.0}
GRAD_MODE="second"
USE_MEM_PROJ=true
MEM_PROJ_MODE="proj"
USE_WRITE_HEAD=true
READ_FOCAL_GAMMA=${READ_FOCAL_GAMMA:-0.0}
ATTN_IMPL=${ATTN_IMPL:-eager}

RUN_NAME=gradmem_${MODEL_NAME}_mem${N_MEM_TOKENS}
if [ "$ATTN_IMPL" != "eager" ]; then
  RUN_NAME=${RUN_NAME}_attn_${ATTN_IMPL}
fi
if [ "$N_CTRL_TOKENS" -gt 0 ]; then
  RUN_NAME=${RUN_NAME}_c${N_CTRL_TOKENS}
fi
RUN_NAME=${RUN_NAME}_K${K}_ilr${INNER_LR}
if [ "$K_SAMPLING" = true ]; then
  RUN_NAME=${RUN_NAME}_Ksample${K_MIN}-${K_MAX}_ilr${ILR_MIN}-${ILR_MAX}_unique${ILR_SAMPLE_UNIQUE}
fi
if [ "$LAST_K_SECOND_ORDER" != "$K" ] && [ "$GRAD_MODE" == "second" ]; then
  RUN_NAME=${RUN_NAME}_last_K${LAST_K_SECOND_ORDER}
fi
if [ "$INNER_CLIP_VALUE" != "None" ]; then
  RUN_NAME=${RUN_NAME}_icv${INNER_CLIP_VALUE}
fi
if [ "$INNER_CLIP_NORM" != "None" ]; then
  RUN_NAME=${RUN_NAME}_icn${INNER_CLIP_NORM}
fi
if [ "$USE_MEM_PROJ" = true ]; then
  RUN_NAME=${RUN_NAME}_mem_proj
  if [ "$MEM_PROJ_MODE" == "per_sample" ]; then
    RUN_NAME=${RUN_NAME}_ps
  fi
fi
if [ "$USE_WRITE_HEAD" = true ]; then
  RUN_NAME=${RUN_NAME}_whead
fi
if [ "$READ_FOCAL_GAMMA" != "0.0" ]; then
  RUN_NAME=${RUN_NAME}_focal${READ_FOCAL_GAMMA}
fi
RUN_NAME=${RUN_NAME}_grad_${GRAD_MODE}
if [ "$USE_ADAM" = true ]; then
  RUN_NAME=${RUN_NAME}_with_adam
fi
if [ "$USE_GRAD_CKPT" = true ]; then
  RUN_NAME=${RUN_NAME}_gc
fi
ADD_EOS=${ADD_EOS:-true}
case "$ADD_EOS" in true) EOS_TAG=_eos ;; false) EOS_TAG= ;; *) echo "ADD_EOS must be true or false" >&2; exit 2 ;; esac
RUN_NAME=${RUN_NAME}${EOS_TAG}_bs_${TBS}_lr_${LR}

DATA_NAME="squad"
DATA_PATH="./data/${DATA_NAME}"

# Run ID
N_VALUES=(1)
for N in "${N_VALUES[@]}"; do
  RND=$(date +%Y%m%d%H%M%S)
  # Path to save experiment results
  EXP_PATH="./runs/${DATA_NAME}_cq_a/${RUN_NAME}/run_$N"

  # Execute the script using accelerate for parallel processing
  accelerate launch \
    --main_process_port $((29500+$TBS+$N+1)) \
    --num_processes $NP \
    --mixed_precision bf16 \
    --config_file accelerate.yaml \
    run_gradmemgpt_on_squad_cq_a.py \
    --add_eos "$ADD_EOS" \
    --exp_path $EXP_PATH \
    --per_device_batch_size $PER_DEVICE_BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACC_STEPS \
    --total_batch_size $TBS \
    --data_path $DATA_PATH \
    --learning_rate $LR \
    --adam_beta1 $ADAM_BETA1 \
    --adam_beta2 $ADAM_BETA2 \
    --pretrained_model $PRETRAINED_MODEL \
    --n_mem_tokens $N_MEM_TOKENS \
    --K $K \
    --K_sampling "$K_SAMPLING" \
    --K_min "$K_MIN" \
    --K_max "$K_MAX" \
    --ilr_min "$ILR_MIN" \
    --ilr_max "$ILR_MAX" \
    --ilr_sample_unique "$ILR_SAMPLE_UNIQUE" \
    --last_K_second_order $LAST_K_SECOND_ORDER \
    --inner_lr $INNER_LR \
    --use_adam $USE_ADAM \
    --memory_noise_sigma $MEMORY_NOISE_SIGMA \
    --grad_mode $GRAD_MODE \
    --attn_implementation "$ATTN_IMPL" \
    --read_focal_gamma $READ_FOCAL_GAMMA \
    $( [ "$INNER_CLIP_VALUE" != "None" ] && echo "--inner_clip_value $INNER_CLIP_VALUE" ) \
    $( [ "$INNER_CLIP_NORM" != "None" ] && echo "--inner_clip_norm $INNER_CLIP_NORM" ) \
    $( [ "$USE_MEM_PROJ" = true ] && echo "--use_mem_proj" ) \
    $( [ "$USE_MEM_PROJ" = true ] && echo "--mem_proj_mode $MEM_PROJ_MODE" ) \
    $( [ "$USE_WRITE_HEAD" = true ] && echo "--use_write_head" ) \
    $( [ "$USE_GRAD_CKPT" = true ] && echo "--use_gradient_checkpointing" ) \
    --max_steps 200000 \
    --eval_steps 500 \
    --logging_steps 500 \
    --warmup_steps 10000 \
    --early_stopping_patience 500 \
    --seed $((142+$N))
done

echo "Done"
