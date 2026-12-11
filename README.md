# EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing

Matvey Kairov, Ivan Rodkin, Mikhail Burtsev, Yuri Kuratov

arXiv: XXXX.XXXXX (forthcoming)

<p align="center">
  <img src="./imgs/energygradmem_scheme.png" width="90%" />
</p>

This repository contains code for **EnergyGradMem**, which extends
[GradMem](https://arxiv.org/abs/2603.13875) by replacing its fixed
context-reconstruction WRITE objective with a **learned, query-independent
energy function** over a context–memory pair. The energy is meta-trained
through downstream READ loss, so the WRITE signal is shaped by the task
rather than prescribed a priori.

On dense multi-query associative recall (MQAR), learned-energy writing matches
reconstruction-based GradMem's near-perfect token accuracy for up to 32
key–value pairs, and — when WRITE steps and inner learning rates are sampled
during training — continues to improve beyond the trained step range at 64
pairs.

## Concept

Each example is split into context `C`, query `Q`, and target `Y`. Memory `M`
is a small set of writable prefix vectors, initialized from a meta-learned
`M0`.

- **WRITE (inner loop, K steps)** — update only the memory by gradient descent
  on the WRITE objective, with model weights frozen and no access to `Q`/`Y`:
  - GradMem: `M ← M − α ∇M Lrec(M; C)` (context reconstruction)
  - EnergyGradMem: `M ← M − α ∇M Eφ(M; C)`, where `Eφ` is the mean of a
    two-layer MLP head applied to final-layer hidden states at context
    positions.
- **READ (outer objective)** — predict `Y` from `[MK; Q]`. Training
  backpropagates this loss *through* the WRITE updates (second-order
  meta-learning), jointly learning the model, `M0`, and (for EnergyGradMem)
  the energy head.

## Repository layout

- `grad_memgpt.py` — GradMem/EnergyGradMem model, WRITE inner loop, energy head.
- `run_gradmemgpt_on_mqar.py` — MQAR training entry point for both objectives
  (`--write_objective reconstruction|energy|energy_with_reconstruction`).
- `run_gpt_on_mqar.py` — non-compressive MQAR baselines (Transformer
  KV-cache, Mamba).
- `zoology_mqar_data.py`, `prepare_mqar_datasets.py` — dense MQAR data.
- `resume_utils.py` — checkpoint-resume argument handling.
- `attn_double_bwd/` — double-backward attention implementations for
  second-order training (including bundled FlashBoB).
- `analysis_tools/` — post-hoc analysis (landscapes, extrapolation, step
  statistics, memory-search diagnostics). See its README.
- `scripts/` — MQAR launcher presets and data preparation.
- `tests/` — pytest smoke tests.

## Setup

```bash
conda env create -f environment-flashbob.yaml
conda activate gradmem-flashbob
```

`environment-mamba.yaml` is only needed for the Mamba baseline.
`accelerate.yaml` is a single-process default; training launchers re-exec
inside `gradmem-flashbob` automatically (override with `CONDA_ENV_NAME`, or
set `GRADMEM_NO_CONDA_REEXEC=1`).

## Data

Dense MQAR (no filler tokens, every key queried once in uniform order),
vocabulary 8192, `N ∈ {8, 16, 32, 64}` key–value pairs:

```bash
bash scripts/prepare_mqar_datasets.sh   # writes ./data/mqar_N<N>_V8192_L<3N>
# overrides: PAIR_COUNTS="8 16 32 64", VOCAB_SIZE=..., OUTPUT_DIR=...
```

## Training on MQAR

All launchers are configured by environment variables (defaults shown).
Common ones: `NUM_KV_PAIRS=16`, `K=2`, `INNER_LR=0.4`, `LR=1e-04`, `NP=1`
(accelerate processes), `RUN_IDS="1 2 3"` (seed indices), `MAX_STEPS`,
`INIT_CHECKPOINT` (warm start for curriculum stages, e.g. train at N=16 then
warm-start N=32/64), `RUN_NAME_SUFFIX`. Runs are written under
`./runs/<dataset>/<run_name>/run_<id>/`; resume with
`bash <launcher> --resume_from_checkpoint <checkpoint-dir>`.

### GradMem (reconstruction baseline)

```bash
NUM_KV_PAIRS=16 K=2 INNER_LR=0.4 bash scripts/run_gradmemgpt_on_mqar.sh
```

### EnergyGradMem (learned energy, default)

```bash
NUM_KV_PAIRS=16 K=2 INNER_LR=0.4 bash scripts/run_energygradmem_on_mqar.sh
```

### Variants (EnergyGradMem)

- **Sampled WRITE steps / learning rates** — exposes the model to varied
  inner-optimization trajectories during training (this is what enables
  useful test-time refinement beyond the trained step range):

  ```bash
  K_SAMPLING=true K_MIN=1 K_MAX=4 ILR_MIN=0.1 ILR_MAX=2.5 \
    bash scripts/run_energygradmem_on_mqar.sh
  ```

  Second-order gradients flow through the last 2 updates automatically.
- **Intermediate READ supervision (iREAD)** — adds a harmonically weighted
  READ loss at intermediate WRITE states (coefficient 0.1 in the paper):

  ```bash
  INTERMEDIATE_READ_WEIGHT=0.1 K=5 bash scripts/run_energygradmem_on_mqar.sh
  ```
- **Energy shaping** — ranking + anchor auxiliary losses on the energy
  landscape: the written memory `M+` for a context should have lower energy
  than negative memories (in-batch permutation, matched/mismatched
  interpolation, random directions at matched distance from `M0`).

  ```bash
  ENERGY_RANK_WEIGHT=0.01 ENERGY_ANCHOR_WEIGHT=0.001 \
  ENERGY_MARGIN=0.1 ENERGY_RANK_TEMPERATURE=1.0 ENERGY_MIX_ALPHA=0.75 \
    bash scripts/run_energygradmem_on_mqar.sh
  ```

### Baselines (Table 1 upper bounds)

```bash
BASE_MODEL=llama  bash scripts/run_gpt_on_mqar.sh   # Transformer, full KV cache
BASE_MODEL=mamba CONDA_ENV_NAME=energygradmem bash scripts/run_gpt_on_mqar.sh
```

## Analysis tools

Post-hoc analysis of trained checkpoints uses one JSON-driven CLI:

```bash
python -m analysis_tools analysis_tools/examples/landscape.json
```

Supported kinds:

- `landscape` — 2D slices of the WRITE objective and READ loss over the plane
  spanned by consecutive WRITE updates, with gradient cosine alignment.
- `extrapolation` — token accuracy / READ loss / exact match as test-time
  WRITE steps `K` vary beyond the trained range. Run it on two datasets
  (e.g. N8 and N16) for context-length extrapolation.
- `step_orth_proj` — WRITE-step norms and consecutive-step cosines along
  inner trajectories (set `proj_steps: null` for just norms + cosines).
- `memory_search` — oracle diagnostic: norm-preserving perturbations around
  the written memory, best-of-N READ gains.

Copy an example from `analysis_tools/examples/`, replace the
`/REPLACE_WITH_CHECKPOINT_*` paths with your checkpoint folders (each setup
takes an explicit list of runs), and point `output_dir` at a new directory
under `reports/`. Redraw-only mode (`--redraw`) re-plots saved reports without
re-running WRITE/READ. Full configuration reference:
[`analysis_tools/README.md`](analysis_tools/README.md).

## Second-order attention (optional)

`attn_double_bwd/` provides attention implementations with correct
second-order derivatives for meta-training through WRITE:
`hvp_manual`, `hvp_semi_manual`, and `flashbob` (bundled FlashBoB;
see `attn_double_bwd/flashbob/README.md`). Select via `ATTN_IMPL=flashbob`
in the launchers or `--attn_implementation flashbob`. The paper's MQAR runs
used eager attention in FP32; FlashBoB is an optional accelerator.

## Tests

```bash
python -m pytest -q -m forward          # forward-only smoke tests
python -m pytest -q -m one_batch_train  # single training step
python -m pytest -q -m all --backend prefix --model-family llama
```

FlashBoB tests are in `tests/test_flashbob_attention.py` and need a CUDA GPU.

## Citation

```bibtex
@misc{kairov2026energygradmem,
  title={EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing},
  author={Matvey Kairov and Ivan Rodkin and Mikhail Burtsev and Yuri Kuratov},
  year={2026},
  eprint={XXXX.XXXXX},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  note={forthcoming},
}
```

EnergyGradMem builds on GradMem (Kuratov et al., 2026,
arXiv:2603.13875).

## License

MIT — see `LICENSE`.
