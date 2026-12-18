#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi

export DATASET_FORMAT=d2l_pair
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-kl}
export PACK_CONTEXT_TOKENS=0
export ATTN_IMPL=${ATTN_IMPL:-flashbob}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

export NP=1
export TBS=${TBS:-64}
export PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-4}
export PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-8}
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export OOM_RETRY=true
export OOM_FALLBACK_BATCH_SIZE=2

export MIXED_PRECISION=bf16
export FREEZE_BACKBONE=true
export MEMORY_BACKEND=lora LORA_MEM_PLACEMENT=between_layers
export LORA_MEM_R=8 LORA_MEM_ALPHA=16
export USE_WRITE_LORA=true WRITE_LORA_R=8 WRITE_LORA_ALPHA=16
export WRITE_OBJECTIVE=energy GRAD_MODE=second
export K=1 K_SAMPLING=true K_MIN=1 K_MAX=4
export INNER_LR=0.4 ILR_MIN=0.2 ILR_MAX=0.4 ILR_SAMPLE_UNIQUE=true
export LAST_K_SECOND_ORDER=1 INNER_CLIP_NORM=1.0
export ADD_EOS=false FAIL_ON_NONFINITE=true

export MAX_Q_PER_PASSAGE=0 EVAL_HELDOUT_QUESTIONS=false
export MAX_STEPS=${MAX_STEPS:-20000}
export LOGGING_STEPS=${LOGGING_STEPS:-50}
export EVAL_STEPS=${EVAL_STEPS:-250}
export WARMUP_STEPS=${WARMUP_STEPS:-100}
export LR=${LR:-1e-04}
export LR_SCHEDULER_TYPE=cosine WEIGHT_DECAY=0.01 GEN_LORA_L1_REG_COEF=0.1
export EARLY_STOPPING_PATIENCE=500 METRIC_FOR_BEST_MODEL=unseen_passages_token_accuracy
export ROUGE_MAX_NEW_TOKENS=0 DATALOADER_NUM_WORKERS=2 SEED=143
export GENERATION_EVAL_STEPS=${GENERATION_EVAL_STEPS:-2500}
export GENERATION_EVAL_DATA_ROOT=./data
export GENERATION_EVAL_BATCH_SIZE=4 GENERATION_EVAL_MAX_NEW_TOKENS=256

export DATA_NAME=d2l_gemma_plain_allpairs_c256_native_v2
export DATA_PATH="./data/$DATA_NAME"
export EXP_PATH_OVERRIDE="./runs/$DATA_NAME/egm_gemma2_2b_lora8_flashbob_Ksample1-4_ilr0.2-0.4_d2l_pair_kl_c256_init41250_bs${TBS}_lr${LR}/run_1"
export INIT_CHECKPOINT=${INIT_CHECKPOINT:-./runs/d2l_gemma_plain_allpairs_c256_native_v2/energygradmem_gemma_2_2b_it_mq_lora_r8a16_between_layers_K1_ilr0.4_icn1.0_wlora8a16_frozen_grad_second_geneval5000_gb4_gn256_noqholdout_steps50000_warm100_schedcosine_wd0.01_l10.1_oomretry4_finiteguard_d2l_pair_kl_bf16_bs_64_lr_1e-04/run_1/checkpoint-41250}
export RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}

python -m pip install --quiet --no-deps --target "$CLOUDRU_JOB_DIR/eval_deps" \
  rouge-score==0.1.2 nltk==3.9.2 absl-py joblib
export PYTHONPATH="$PWD:$CLOUDRU_JOB_DIR/eval_deps:${PYTHONPATH:-}"

python - <<'CHECK'
import json, os, torch
from pathlib import Path
assert torch.cuda.device_count() >= 1, f"Expected GPU, got {torch.cuda.device_count()}"
assert Path(os.environ["DATA_PATH"], "dataset_dict.json").exists(), f"Missing {os.environ['DATA_PATH']}"
ckpt = Path(os.environ["INIT_CHECKPOINT"])
assert ckpt.exists(), f"Missing INIT_CHECKPOINT: {ckpt}"
print("KSAMPLE_C256_PREFLIGHT_OK", json.dumps({
    "init_checkpoint": str(ckpt),
    "K_sampling": os.environ["K_SAMPLING"],
    "K_range": [int(os.environ["K_MIN"]), int(os.environ["K_MAX"])],
    "ilr_range": [float(os.environ["ILR_MIN"]), float(os.environ["ILR_MAX"])],
    "fail_on_nonfinite": os.environ["FAIL_ON_NONFINITE"],
    "attn_impl": os.environ["ATTN_IMPL"],
    "per_device_batch_size": int(os.environ["PER_DEVICE_BATCH_SIZE"]),
    "tbs": int(os.environ["TBS"]),
    "grad_acc_steps": int(os.environ["GRAD_ACC_STEPS"]),
    "exp_path": os.environ["EXP_PATH_OVERRIDE"],
}), flush=True)
CHECK

bash scripts/run_gradmemgpt_on_squad_ext.sh 2>&1 | tee "$CLOUDRU_JOB_DIR/train.log"
