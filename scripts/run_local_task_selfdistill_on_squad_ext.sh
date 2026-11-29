#!/bin/bash
set -euo pipefail

# Local-task self-distillation on squad_ext (run_local_task_selfdistill_on_squad_ext.py):
# per-context fast adaptation (LoRA or prefix memory) of a frozen Llama-3.2-1B-Instruct.
# Teacher = base model WITH context; student = fresh adapter WITHOUT context; loss =
# forward KL on target tokens. 80% of each context's questions train, 20% eval.
NP=${NP:-1}
METHOD=${METHOD:-lora}            # lora | prefix
NUM_CONTEXTS=${NUM_CONTEXTS:-100}
STEPS=${STEPS:-200}
LR=${LR:-}                        # empty -> method default (lora 1e-3, prefix 1e-3)
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
PREFIX_LEN=${PREFIX_LEN:-32}
SPLIT_SEED=${SPLIT_SEED:-142}
SEED=${SEED:-142}
DISJOINT_ANSWERS=${DISJOINT_ANSWERS:-false}  # hold out whole answer-groups so eval
                                             # answers never appear in train pairs
DATA_PATH=${DATA_PATH:-./data/squad_ext}
EXP_PATH_OVERRIDE=${EXP_PATH_OVERRIDE:-}
DRY_RUN=${DRY_RUN:-false}

if (( NP != 1 )); then
  echo "Only NP=1 (single GPU) is wired for this experiment." >&2
  exit 2
fi

CLI=(--method "$METHOD" --num_contexts "$NUM_CONTEXTS" --steps "$STEPS"
  --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" --prefix_len "$PREFIX_LEN"
  --split_seed "$SPLIT_SEED" --seed "$SEED" --data_path "$DATA_PATH")
if [[ -n "$LR" ]]; then CLI+=(--lr_lora "$LR" --lr_prefix "$LR"); fi

if [[ "$DISJOINT_ANSWERS" == true ]]; then CLI+=(--disjoint_answers); fi

if [[ "$METHOD" == lora ]]; then
  RUN_NAME=local_task_selfdistill_lora_r${LORA_R}a${LORA_ALPHA}_steps_${STEPS}
else
  RUN_NAME=local_task_selfdistill_prefix_${PREFIX_LEN}_steps_${STEPS}
fi
if [[ "$DISJOINT_ANSWERS" == true ]]; then RUN_NAME=${RUN_NAME}_noans; fi
if [[ -n "$LR" ]]; then RUN_NAME=${RUN_NAME}_lr_${LR}; fi
ADD_EOS=${ADD_EOS:-true}
case "$ADD_EOS" in true) EOS_TAG=_eos ;; false) EOS_TAG= ;; *) echo "ADD_EOS must be true or false" >&2; exit 2 ;; esac
CLI+=(--add_eos "$ADD_EOS")
RUN_NAME=${RUN_NAME}${EOS_TAG}_seed_${SEED}

if [[ "$DRY_RUN" != true ]]; then
  : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to an idle GPU after inspecting nvidia-smi}"
  nvidia-smi
  if [[ ! -f "$DATA_PATH/dataset_dict.json" ]]; then
    echo "Prepare the completed dataset first with scripts/prepare_squad_ext.sh." >&2
    exit 2
  fi
fi

DATA_FINGERPRINT=missing
if [[ -f "$DATA_PATH/split_manifest.json" ]]; then
  DATA_FINGERPRINT=$(sha256sum "$DATA_PATH/split_manifest.json")
fi
CONFIG_HASH=$(printf '%s\0' "${CLI[@]}" "$NP" "$DATA_FINGERPRINT" | sha256sum)
CONFIG_HASH=${CONFIG_HASH:0:10}
EXP_PATH=${EXP_PATH_OVERRIDE:-./runs/${DATA_PATH##*/}/${RUN_NAME}_cfg${CONFIG_HASH}/run_${RND:-$(date +%Y%m%d%H%M%S)}}
CMD=(python run_local_task_selfdistill_on_squad_ext.py --exp_path "$EXP_PATH" "${CLI[@]}")
printf '%q ' "${CMD[@]}"
printf '\n'
if [[ "$DRY_RUN" != true ]]; then "${CMD[@]}"; fi
echo "Done"
