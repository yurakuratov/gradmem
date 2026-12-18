#!/bin/bash
set -euo pipefail
: "${CLOUDRU_JOB_DIR:?Missing job directory}"
nvidia-smi

export DATASET_FORMAT=d2l_pair
export OUTER_OBJECTIVE=${OUTER_OBJECTIVE:-kl}
export PACK_CONTEXT_TOKENS=${PACK_CONTEXT_TOKENS:-4096}
export PACK_MAX_QUERIES=${PACK_MAX_QUERIES:-1}
export PACK_MIX_D2L=${PACK_MIX_D2L:-true}
export ATTN_IMPL=${ATTN_IMPL:-flashbob}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

export NP=4
export TBS=${TBS:-64}
export PER_DEVICE_BATCH_SIZE=2
export PER_DEVICE_EVAL_BATCH_SIZE=4
export GRAD_ACC_STEPS=${GRAD_ACC_STEPS:-$((TBS / (NP * PER_DEVICE_BATCH_SIZE)))}
export OOM_RETRY=true
export OOM_FALLBACK_BATCH_SIZE=1

export MIXED_PRECISION=bf16
export LORA_MEM_R=8 LORA_MEM_ALPHA=16
export MAX_Q_PER_PASSAGE=0 EVAL_HELDOUT_QUESTIONS=false
export MAX_STEPS=${MAX_STEPS:-5000}
export LOGGING_STEPS=${LOGGING_STEPS:-20}
export EVAL_STEPS=${EVAL_STEPS:-100}
export WARMUP_STEPS=${WARMUP_STEPS:-300}
export LR=${LR:-2e-05}
export LR_SCHEDULER_TYPE=cosine WEIGHT_DECAY=0.01 GEN_LORA_L1_REG_COEF=0.1
export GENERATION_EVAL_STEPS=${GENERATION_EVAL_STEPS:-1000}
export GENERATION_EVAL_DATA_ROOT=./data
export GENERATION_EVAL_BATCH_SIZE=4 GENERATION_EVAL_MAX_NEW_TOKENS=256

export DATA_NAME=d2l_gemma_plain_allpairs_c256_native_v2
export DATA_PATH="./data/$DATA_NAME"
export EXP_PATH_OVERRIDE="./runs/$DATA_NAME/egm_gemma2_2b_lora8_flashbob_K1_d2l_pair_kl_mix${PACK_CONTEXT_TOKENS}_pq${PACK_MAX_QUERIES}_init41250_bs${TBS}_lr${LR}_w${WARMUP_STEPS}/run_1"
export INIT_CHECKPOINT=${INIT_CHECKPOINT:-./runs/d2l_gemma_plain_allpairs_c256_native_v2/energygradmem_gemma_2_2b_it_mq_lora_r8a16_between_layers_K1_ilr0.4_icn1.0_wlora8a16_frozen_grad_second_geneval5000_gb4_gn256_noqholdout_steps50000_warm100_schedcosine_wd0.01_l10.1_oomretry4_finiteguard_d2l_pair_kl_bf16_bs_64_lr_1e-04/run_1/checkpoint-41250}
export RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-None}

# Keep optional scoring packages local to this job; leave the shared env intact.
python -m pip install --quiet --no-deps --target "$CLOUDRU_JOB_DIR/eval_deps" \
  rouge-score==0.1.2 nltk==3.9.2 absl-py joblib
export PYTHONPATH="$PWD:$CLOUDRU_JOB_DIR/eval_deps:${PYTHONPATH:-}"

# Verify 4 GPUs, prepared data, KL init checkpoint, and full benchmark coverage
python - <<'CHECK'
import json, os, torch
from pathlib import Path
from benchmark_eval import load_benchmark_sets

assert torch.cuda.device_count() == 4, f"Expected 4 GPUs, got {torch.cuda.device_count()}"
assert Path(os.environ["DATA_PATH"], "dataset_dict.json").exists(), f"Missing {os.environ['DATA_PATH']}"
ckpt = Path(os.environ["INIT_CHECKPOINT"])
assert ckpt.exists(), f"Missing INIT_CHECKPOINT: {ckpt}"
sets = load_benchmark_sets("data")
counts = {name: sum(len(p["qas"]) for p in passages) for name, passages in sets.items()}
assert counts == {"squad": 10570, "drop": 9535, "ropes": 1688}, counts
print("PACKED4K_KL_PREFLIGHT_OK", json.dumps({
    "init_checkpoint": str(ckpt),
    "pack_context_tokens": int(os.environ["PACK_CONTEXT_TOKENS"]),
    "pack_max_queries": int(os.environ["PACK_MAX_QUERIES"]),
    "attn_impl": os.environ["ATTN_IMPL"],
    "tbs": int(os.environ["TBS"]),
    "per_device_batch_size": int(os.environ["PER_DEVICE_BATCH_SIZE"]),
    "grad_acc_steps": int(os.environ["GRAD_ACC_STEPS"]),
    "max_steps": int(os.environ["MAX_STEPS"]),
    "counts": counts,
}), flush=True)
CHECK

export STARTUP_SMOKE=false
bash scripts/run_d2l_pairs_full.sh
