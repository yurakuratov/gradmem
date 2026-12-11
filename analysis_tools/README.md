# Analysis Tools

All maintained analysis code lives here. All generated artifacts live in
`reports/`. Run from the repository root in the `rmt` environment. The
examples are editable JSON templates, not hard-coded launchers.

```bash
conda run -n rmt python -m analysis_tools analysis_tools/examples/landscape.json
conda run -n rmt python -m analysis_tools analysis_tools/examples/extrapolation.json
conda run -n rmt python -m analysis_tools analysis_tools/examples/step_orth_proj.json
conda run -n rmt python -m analysis_tools analysis_tools/examples/memory_search.json
```

Default device is CPU. For GPU, inspect `nvidia-smi`, set `device` to
`cuda`, and explicitly select a free GPU, e.g.
`CUDA_VISIBLE_DEVICES=2 conda run -n rmt python -m analysis_tools experiment.json`.

Analysis runs **never overwrite** an existing report directory. Use a new
`output_dir` under `reports/` for each experiment. Redraw mode (below) adds
indexed plots to an existing report without replacing its plots or data.
Config paths are repository-relative or absolute, independent of the JSON
file location. Outputs must be under `reports/`.

Checkpoint paths in examples are placeholders such as
`/REPLACE_WITH_CHECKPOINT_1`. Replace every placeholder with an actual MQAR
checkpoint folder containing `model.safetensors` before invoking an example.
There is no automatic checkpoint selection or substitution between similarly
named families.

## Configuration

Common fields for every `kind`:

- `kind`: `landscape`, `extrapolation`, `step_orth_proj`, or `memory_search`.
- `output_dir`: required report directory under `reports/`; must not exist.
- `dataset`: `{"label": "N16", "path": "data/mqar_N16_V8192_L48"}`, or
  `datasets`: a list of such objects (one report folder per dataset).
- `examples` (default 256, exact count; out-of-range requests fail),
  `example_offset` (default 0), `batch_size` (default 64).
- `precision`: shared `"fp32"` (default) or `"fp64"` at top level for every
  kind. FP64 recomputes trajectories/scores in double precision (saved in
  the manifest and per-run JSON); it uses more memory, can be much slower on
  GPUs, and may need an eager attention implementation. Kernels may still
  use lower-precision internals. Genuinely collinear/zero updates still
  cannot define a 2D landscape. `--redraw` cannot change precision.
- `seed` (default 0), `device` (`cpu` default; `cuda` requires
  `CUDA_VISIBLE_DEVICES`), `dpi` (default 220).
- `figsize`: optional `[width, height]` in inches (finite positive; omitted
  or `null` = automatic). Applies in normal and redraw modes.
- `subtitle_font_size`, `tick_font_size`, `axis_label_font_size`,
  `legend_font_size`: optional finite positive points (omit/`null` =
  defaults), for all plot types in normal and redraw modes.
- `setups`: objects with unique `label` and explicit `runs`. Per-kind
  settings go in an object named after the kind, e.g. `"landscape": {...}`.
  `show_n_runs` there shows/hides `(3 runs)` counts in titles/legends
  (default `true` for landscape/step projection, `false` for extrapolation
  and memory search); counts stay in saved results regardless.

`runs` lists checkpoint folders directly (each containing
`model.safetensors`):

```json
"runs": ["/REPLACE_WITH_CHECKPOINT_1", "/REPLACE_WITH_CHECKPOINT_2"]
```

Run folders and weights files are not accepted. `inner_lr` may be set per
setup or per run object `{"path": ..., "inner_lr": ...}`; otherwise the
checkpoint's learning rate is retained. Duplicate checkpoints within one
setup are rejected. In all kinds WRITE is inference-time and
query-independent, READ never sees the context, weights are frozen, memory
differentiation stays enabled, training auxiliaries are disabled, and only
prefix memory without per-sample projection is supported.

## Landscapes

Options: `basis_steps`, `steps`, `alpha_range`, `beta_range`, `grid_size`,
`log_scale`, `real_grads`, `separate_colorbars`, `include_cosine_sim`,
`show_n_runs`, `report_avg`.

The plane is anchored at the state before the first basis step, with
directions from the two basis displacements: `basis_steps: [1, 2]` gives
`M0=(0,0)`, `M1=(1,0)`, `M2=(1,1)`; `[2, 3]` anchors at `M1` with directions
`M2-M1`, `M3-M2`, displaying `M1=(0,0)`, `M2=(1,0)`, `M3=(1,1)`. Other
increasing pairs are allowed; intermediate points are projected into the
plane, and labels start at the origin state. Precedence is **setup
`basis_steps` > setup `landscape.basis_steps` > global
`landscape.basis_steps` > `[1,2]`**; `steps` is extended to reach the basis.
Basis overrides inside run objects are rejected. Axis ranges and grid sizes
are shared across compared setups; effective settings are saved per run and
in the manifest.

Rank checks/projection use float64 unit-normalized columns (plotted axes
stay unnormalized); zero/collinear pairs and nonfinite trajectories fail
with batch-local example indices, not fabricated coordinates. `grid_size`
is sampling density, NOT DPI: an integer or `[alpha_points, beta_points]`,
each >= 3. `alpha_range`/`beta_range` are increasing `[low, high]` bounds.

- `include_cosine_sim` (default `true`, shared): `false` omits the cosine
  row/colorbars; computation and saved grids are unchanged.
- `report_avg` (default `false`, shared): `true` adds `Avg. cosine: ...`
  under each cosine panel — the equal-run average of per-run mean cosines
  over valid cells (ignored if `include_cosine_sim` is `false`).
- `real_grads` (default `false`): autograd derivatives w.r.t. `(alpha,
  beta)` per grid point instead of finite differences; needs backward
  passes/activation memory (reduce `batch_size` if needed).
- `separate_colorbars` (default `false`, shared): per-panel colorbars/scales
  (alignment stays `[-1,1]`); default is one shared scale per row. Colorbars
  show min/mid/max (geometric midpoint for log losses), no minor ticks;
  only the rightmost carries the row label.

Rows are inner WRITE objective (the checkpoint's actual weighted objective),
outer READ loss, and gradient cosine; palettes viridis/magma/coolwarm, white
loss contours, black zero-cosine contour, integer outer ticks.

**Aggregation:** losses and cosine maps are computed per run (autograd mode:
example-mean coordinate derivatives first, then that run's cosine), then
averaged equally across runs; the scalar is the mean of per-run cosine
means. Cosine of averaged loss grids is never used. These are 2D
coordinate-space diagnostics, not full-memory alignment. Trajectory points
are mean projections over the runs that reached each state
(`trajectory_runs` records counts).

`examples/landscape.json` matches the paper figure: N64
(`data/mqar_N64_V8192_L192`), `basis_steps: [1, 2]`, ranges `[-1, 3]`,
`include_cosine_sim: true`, `report_avg: true`, setups `GradMem`,
`EnergyGradMem`, `EnergyGradMem (sampling)`.

## Extrapolation

`extrapolation.steps` is any list of non-negative K values; every run uses
identical example indices. Three panels — token accuracy (%), outer READ
loss (always log y-axis), exact match (%) — show equal-run means with sample
SD (single-run SD is zero, not a seed-variability estimate). All metrics are
in CSV/NPZ results.

```json
"extrapolation": {"steps": [0, 1, 2, 4, 8, 16], "dash_start": 2, "show_n_runs": true}
```

- `dash_start` (default `null`): an evaluated K from which curves turn
  dashed (plus a gray vertical line); requires strictly increasing `steps`.
  K ticks stay equally spaced for nonuniform K.
- `dash_start_by_setup`: per-label overrides (must match setup labels;
  unlisted inherit `dash_start`, explicit `null` = solid). Evaluated-K
  values only; no extra reference lines. Redraw retains the saved mapping
  if omitted, replaces it if supplied (`{}` clears).
- `dash_end_by_setup`: last dashed point per setup, then solid again; must
  be an evaluated step after the effective start (`null`/omitted = dashed
  to the end). Manually chosen styling, not loss-threshold classification.
- `outer_loss_reference`: finite positive loss (e.g. `1.0`) drawn as a
  horizontal dashed line in the outer-loss panel only; default `null`.
- `uncertainty_style`: `"errorbar"` (default) or `"band"` (mean +/-1 SD;
  percentages clipped to `[0,100]` for display; nonpositive log-loss lower
  ends truncated at a floor of half the smallest positive visible value,
  marked with downward triangles). Saved SDs unchanged.
- `show_runs` (default `false`): faint individual-run curves following the
  dash styling. Redraw needs the saved per-run NPZs, never re-evaluates.

**Context extrapolation (N8 -> N16).** Run this kind twice with the same
checkpoints. First with `dataset` at the training context (e.g.
`{"label": "N8", "path": "data/mqar_N8_V8192_L24"}`) for the in-context K
curve; then a new config (new `output_dir`, same `setups` and `steps`) with
`dataset` at the longer context (e.g. `{"label": "N16", "path":
"data/mqar_N16_V8192_L48"}`) for the context-extrapolated curve from exactly
the same weights. Keep `examples`/`example_offset` matched where possible.

## Step Projection

`kind: "step_orth_proj"` plots, per WRITE step `k`, the norm ratio of
`d_k = M_k - M_(k-1)` projected onto the span of the next `P = proj_steps`
displacements: `||Proj(d_k)||_2 / ||d_k||_2` in full flattened memory space
(1 = in span, 0 = perpendicular; not a squared/orthogonal-residual ratio).

`"step_orth_proj": {"steps": 16, "proj_steps": 2}` plots k=1..16, each using
its next two steps. `proj_steps` is a positive integer (default 2) or a
nonempty list of distinct positives (one panel per value, in order, shared
axes/colors/legend; dependent following steps use their numerical span). It
is collected once per batch as K+max(P) updates and reused for all spans —
a step-index curve, not separate final-memory evaluations at each K.
Settings (`steps`, `proj_steps`, etc.) are shared across setups/runs;
checkpoint paths and `inner_lr` follow the common conventions.

Per-example ratios are averaged over examples per run, then equally over
runs with sample SD (`ddof=1`; single-run SD zero; pooled examples are never
used for SDs). `uncertainty_style` (`"errorbar"` default / `"band"` clipped
to `[0,1]` for display), `show_runs` (default `false`), `figsize`, fonts,
`show_n_runs` (default `true`), and `dash_start` (integer 1..`steps` or
`null`, vertical line + dashed from there) apply, including per-setup
`dash_start_by_setup`/`dash_end_by_setup` as in extrapolation. Collinear
following steps use their line; all-zero following steps give projection
zero. Projection uses a float64 pseudoinverse of unit-normalized columns,
tolerance `max(memory_dimension, proj_steps) * float64 eps`.

**Norms.** `add_step_norm: true` (default `false`) prepends a leftmost
log-y panel of `||M_k - M_(k-1)||_2`, k=1..K, shared x-axis/colors (its own
y-axis/scale; bands truncated at a log floor, marked with downward
triangles; zeros stay zero in saved stats and gap at the floor on the
plot). Norms are per-example, averaged over **all** examples (including
zero updates — mean norms, not norm of a mean), then equal-run mean/SD. They
are independent of projection spans (one panel only) and need no extra
trajectory. New analyses always save `step_norm`/`step_norm_per_example`
and aggregate norm stats plus CSV norm columns, even with the panel off, so
later redraw can enable it; older reports without them error and need a new
analysis (redraw never recomputes).

**Consecutive cosine.** `include_cosine_sim: true` (default `false`) adds a
rightmost panel of signed cosine(`d_k`, `d_(k+1)`), k=1..K, per example in
full flattened memory space, averaged per run then equally over runs with
SD; own linear `[-1,1]` axis (bands clipped for display), independent of
`proj_steps`, reusing the trajectory's extra update. Saved per run as
`cosine_sim`/`cosine_sim_per_example` plus aggregate coverage; redraw can
show/hide it from saved data only. Panel order with norms: norms,
projection spans, cosine.

**`proj_steps: null`** skips projection computation/panels entirely (CSV
`proj_steps` blank, NPZ keeps an empty axis) and requires
`add_step_norm` or `include_cosine_sim`; K updates are collected (K+1 with
cosines). Omitting `proj_steps` (default 2) is different. Redraw may also
set it to `null` to hide projection panels over saved auxiliary data.
`examples/step_orth_proj.json` uses `proj_steps: null`, `add_step_norm:
true`, `include_cosine_sim: true` (norms + cosine only).

### Zero WRITE Steps

`zero_step_policy` defaults to `"error"`. A zero displacement has no
direction, so its ratio is `0/0`, not zero (this can be float32 rounding of
a tiny update; it is not NaN evidence or convergence proof). With
`"zero_step_policy": "nan"`, undefined ratios stay missing: per-run curves
are conditional means over nonzero-current-step examples, setup mean/SD are
over valid runs per point (one valid run => SD zero; none => a gap), and
following zeros still contribute their span. Nonfinite updates always error.

This changes the cohort as K grows — read conditional curves with their
coverage. Finite means affected by omitted examples/runs get a small hollow
red ring (from saved counts, even with `show_runs` off); all-undefined
points stay gaps. Norms are unaffected (zero norm is defined). Per-run NPZs
save the NaN mask plus `projection_valid_examples`/`projection_total_examples`;
aggregates save mean counts and `projection_valid_runs`; CSVs carry
`valid_examples`/`total_examples` per run and `valid_runs`,
`valid_examples_mean`, `total_examples_mean` in summaries. The policy is an
analysis-time choice: redraw preserves/validates saved missing values and
counts but cannot recover missing data by changing it. The same policy
governs undefined cosines (both steps must be nonzero), with its own
valid/total pair and run counts (a zero following step can make cosine
undefined while the projection ratio is defined).

## Memory Search

Options: `steps`, `num_samples`, `radius_scale`, sorted distinct
`quantiles` in `[0,1]` (top-level `seed` seeds sampling). Perturbations use
the model's norm-preserving sampler around final `MK`, radius relative to
`MK-M(K-1)`. Reports give baseline, raw candidate outcomes, and beneficial
percentiles for token accuracy, exact match, inner loss, and outer loss;
harmful candidates gain zero. These are metric-wise oracle outcomes, not one
candidate chosen for all metrics and not query-guided writing. Stacked bars
show incremental percentile gains; loss gains overlay downward from the
outlined baseline.

## Redrawing

```bash
conda run -n rmt python -m analysis_tools redraw.json --redraw
```

Redraw renders saved aggregates only — no checkpoint/dataset loading, no
WRITE/READ, no recomputation of aggregates or gradients — even if the
originals are gone. It is CPU-only (no model/training imports, no CUDA
queries), even for CUDA-generated reports. Use the existing report root as
`output_dir`; `kind` is optional but must match the saved report if given.
Input `setups`/datasets/device/numerical settings are ignored (a full
analysis JSON may be reused). Saved labels, run counts, axes, bases, and
results are authoritative. See `examples/redraw.json`.

Add `"setup_labels": ["GradMem", "EnergyGradMem"]` to draw only those saved
setups (unique, exact labels; original order kept; saved data unchanged;
the selection is recorded in the sidecar).

Only `dpi`, `figsize`, global font sizes, and these per-kind plot options
override saved settings. Options must sit under the matching kind key;
options under another kind's key raise an error:

| Kind | Plot Options |
| --- | --- |
| `landscape` | `log_scale`, `separate_colorbars`, `include_cosine_sim`, `show_n_runs`, `report_avg` |
| `extrapolation` | `dash_start`, `dash_start_by_setup`, `dash_end_by_setup`, `outer_loss_reference`, `show_n_runs`, `uncertainty_style`, `show_runs` |
| `step_orth_proj` | `dash_start`, `dash_start_by_setup`, `dash_end_by_setup`, `show_n_runs`, `uncertainty_style`, `show_runs`, `add_step_norm`, `include_cosine_sim` |
| `memory_search` | `show_n_runs` |

Omitted options keep saved/default values. For `step_orth_proj`,
`"proj_steps": null` hides projection panels if auxiliary data was saved;
non-null `proj_steps`, K, learning rates, basis/grid, or quantiles are
numerical and cannot be changed by redraw (run a new analysis instead).
All datasets are validated (shapes, coverage counts, saved mean cosines for
landscape `report_avg`, axes) before any plot is written; missing/invalid
artifacts error and nothing is written. Outputs are `<stem>_redraw_<n>.png`
(one index across all dataset folders) plus a JSON sidecar with source
report, effective plot settings, font sizes, and setups. Originals are
untouched.

## Files And Reports

- `analyze.py`: unified JSON execution, aggregation, serialization.
- `library.py`: checkpoint resolution/loading, data, memory scoring, finite differences.
- `plots.py`: arbitrary setup-count plots and beneficial percentile bars.
- `examples/`: JSON inputs for the workflows above.

Each report contains `config.json` (input), `manifest.json` (resolved
checkpoint paths/hashes, seeds, effective `inner_lr`s, precision, example
indices, aggregation semantics, `run_counts` for step projection), and per
dataset folder: `dataset.json`, `setup_<i>_mean.npz` aggregates,
`setup_<i>/run_<j>.npz` + `.json` per run (arrays, axes, effective model
config, `analysis_settings`, original training config), `per_run.csv`,
`summary.csv` (plus `alignment_summary.csv` for landscapes), and the plot
(`landscapes.png`, `extrapolation.png`, `step_orth_proj.png`, or
`memory_search.png`). Unequal run coverage across setups is warned about
and recorded in `run_counts`.
