#!/usr/bin/env python3
"""Collect all GradMem / EnergyGradMem runs from SR006 NFS and CephFS (gpu8)
and generate:
  - reports/experiment_registry.csv
  - reports/experiment_registry.md
  - reports/experiment_dashboard.html
"""
import argparse
import csv
import html
import json
import re
import subprocess
import sys
from pathlib import Path

D2L_BASELINE = {
    "squad_rouge": 0.7603,
    "squad_em": 0.5985,
    "drop_rouge": 0.3028,
    "drop_em": 0.2329,
    "ropes_rouge": 0.6779,
    "ropes_em": 0.6031,
}

PINNED_BASELINES = [
    {
        "track": "Baseline",
        "run_name": "Gemma-2 2B-IT (Full Context / ICL)",
        "exp_path": "Full-context oracle baseline (google/gemma-2-2b-it)",
        "step": "—",
        "objective": "full-ctx",
        "K": "—",
        "ilr": "—",
        "r": "—",
        "squad_rouge": 0.8550380120987192,
        "squad_em": 0.7218543046357616,
        "drop_rouge": 0.4269495796423495,
        "drop_em": 0.33141059255374933,
        "ropes_rouge": 0.7407086906642589,
        "ropes_em": 0.6812796208530806,
        "status": "Oracle (full val)",
    },
    {
        "track": "Baseline",
        "run_name": "Doc-to-LoRA (r=8, down_proj, our full val)",
        "exp_path": "SakanaAI/doc-to-lora (r=8 down_proj, ~309M hypernet)",
        "step": "20k",
        "objective": "hypernet",
        "K": "—",
        "ilr": "—",
        "r": "8",
        "squad_rouge": D2L_BASELINE["squad_rouge"],
        "squad_em": D2L_BASELINE["squad_em"],
        "drop_rouge": D2L_BASELINE["drop_rouge"],
        "drop_em": D2L_BASELINE["drop_em"],
        "ropes_rouge": D2L_BASELINE["ropes_rouge"],
        "ropes_em": D2L_BASELINE["ropes_em"],
        "status": "Reference",
    },
]

REMOTE_COLLECTOR = r'''
import glob, json, os, re, sys

roots = sys.argv[1:]
seen = set()
files = []
for pat in roots:
    for p in sorted(glob.glob(pat, recursive=True)):
        if p not in seen and os.path.isfile(p):
            seen.add(p)
            files.append(p)

FLAG_RE = re.compile(r"--([a-zA-Z0-9_]+)\s+([^\s]+)")
BENCH_RE = re.compile(r"GENERATION_BENCHMARK\s+(\d+)\s+(squad|drop|ropes)\s+(\{.*\})")
STEP_RE = re.compile(r"\|\s*(\d+)/(\d+)\s+\[")

out = []
for path in files:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception:
        continue
    if "GENERATION_BENCHMARK" not in text:
        continue
    flags = {}
    for line in text.splitlines():
        if "run_gradmemgpt_on_squad" in line and "--exp_path" in line:
            for k, v in FLAG_RE.findall(line):
                flags[k] = v
            break
    exp_path = flags.get("exp_path", os.path.basename(path))
    steps_found = STEP_RE.findall(text.replace("\r", "\n"))
    cur_step = int(steps_found[-1][0]) if steps_found else 0
    max_step = int(steps_found[-1][1]) if steps_found else int(flags.get("max_steps", 0) or 0)

    by_step = {}
    for m in BENCH_RE.finditer(text):
        st = int(m.group(1))
        ds = m.group(2)
        try:
            d = json.loads(m.group(3))
        except Exception:
            continue
        by_step.setdefault(st, {})[ds] = {
            "rouge": d.get("rouge_l_f1"),
            "em": d.get("exact_match"),
            "f1": d.get("d2l_bow_f1"),
        }
    if not by_step:
        continue
    out.append({
        "log_path": path,
        "exp_path": exp_path,
        "cur_step": cur_step,
        "max_step": max_step,
        "flags": {
            k: flags.get(k, "")
            for k in (
                "write_objective", "use_layerwise_energy", "K", "K_sampling",
                "K_min", "K_max", "inner_lr", "ilr_min", "ilr_max",
                "last_K_second_order", "lora_mem_r", "lora_mem_proj_r",
                "lora_mem_target_modules", "use_write_lora", "outer_objective",
                "learning_rate", "dataset_name", "init_checkpoint",
            )
        },
        "evals": by_step,
    })

print(json.dumps(out))
'''


def classify_track(rec: dict) -> str:
    ep = (rec.get("exp_path") or "").lower()
    obj = (rec.get("write_objective") or "").lower()
    if "longctx" in ep or "2048" in ep:
        return "Long-Context"
    if "balanced" in ep or "ropes35" in ep:
        return "Balanced / ROPES FT"
    if obj in ("energy", "energy_with_reconstruction") or "energy" in ep:
        return "Energy & Energy+Recon"
    if str(rec.get("K_sampling", "")).lower() == "true" or "ksample" in ep:
        return "K-Sampling"
    return "Recon Scaling"


def run_remote(cmd: list[str], label: str, stdin_text: str | None = None) -> list[dict]:
    try:
        p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            print(f"[warn] {label} failed ({p.returncode}): {p.stderr.strip()[:200]}", file=sys.stderr)
            return []
        for line in reversed(p.stdout.splitlines()):
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                return json.loads(line)
        return []
    except Exception as e:
        print(f"[warn] {label} error: {e}", file=sys.stderr)
        return []


def short_name(exp_path: str) -> str:
    parts = [p for p in exp_path.replace("\\", "/").split("/") if p and p != "."]
    if len(parts) >= 2 and parts[-1].startswith("run_"):
        return f"{parts[-2]}/{parts[-1]}"
    return parts[-1] if parts else exp_path


def fmt_pct(v) -> str:
    return f"{v*100:.2f}%" if isinstance(v, (int, float)) else "—"


def fmt_f(v) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) else "—"


def build_rows(raw_records: list[dict], source_tag: str) -> list[dict]:
    rows = []
    for rec in raw_records:
        f = rec.get("flags") or {}
        ep = rec.get("exp_path", "")
        name = short_name(ep)
        cur_step = rec.get("cur_step", 0)
        max_step = rec.get("max_step", 0)
        status = "Done" if (max_step > 0 and cur_step >= max_step) else f"Step {cur_step}/{max_step}"
        for step_str, ev in sorted(rec.get("evals", {}).items(), key=lambda kv: int(kv[0])):
            step = int(step_str)
            sq = ev.get("squad", {})
            dr = ev.get("drop", {})
            rp = ev.get("ropes", {})
            row = {
                "source": source_tag,
                "track": classify_track({"exp_path": ep, **f}),
                "run_name": name,
                "exp_path": ep,
                "step": step,
                "status": status,
                "objective": f.get("write_objective", ""),
                "K": f.get("K", ""),
                "K_sampling": f.get("K_sampling", ""),
                "ilr": f.get("inner_lr", ""),
                "r": f.get("lora_mem_r", ""),
                "target": f.get("lora_mem_target_modules", ""),
                "lr": f.get("learning_rate", ""),
                "dataset": f.get("dataset_name", ""),
                "squad_rouge": sq.get("rouge"),
                "squad_em": sq.get("em"),
                "drop_rouge": dr.get("rouge"),
                "drop_em": dr.get("em"),
                "ropes_rouge": rp.get("rouge"),
                "ropes_em": rp.get("em"),
                "log_path": rec.get("log_path", ""),
            }
            rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path):
    cols = [
        "track", "source", "run_name", "step", "status", "objective", "K", "ilr", "r",
        "target", "lr", "dataset",
        "squad_rouge", "squad_em", "drop_rouge", "drop_em", "ropes_rouge", "ropes_em",
        "exp_path", "log_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_markdown(rows: list[dict], path: Path):
    # Keep latest step per run for the compact master MD table
    latest = {}
    for r in rows:
        key = (r["source"], r["run_name"])
        if key not in latest or r["step"] > latest[key]["step"]:
            latest[key] = r
    ordered = sorted(
        latest.values(),
        key=lambda r: (r["track"], -(r["squad_rouge"] or 0.0)),
    )
    lines = [
        "# GradMem / EnergyGradMem Experiment Registry",
        "",
        f"Total checkpoints logged: **{len(rows)}** across **{len(latest)}** runs.",
        "",
        f"> **Doc-to-LoRA Baseline (full val, `r=8 down_proj`):** "
        f"SQuAD `{D2L_BASELINE['squad_rouge']:.4f} / {D2L_BASELINE['squad_em']*100:.2f}%` | "
        f"DROP `{D2L_BASELINE['drop_rouge']:.4f} / {D2L_BASELINE['drop_em']*100:.2f}%` | "
        f"ROPES `{D2L_BASELINE['ropes_rouge']:.4f} / {D2L_BASELINE['ropes_em']*100:.2f}%`",
        "",
        "| Track | Run | Step | Obj | K | ILR | r | SQuAD (R-L / EM) | DROP (R-L / EM) | ROPES (R-L / EM) | Status |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in PINNED_BASELINES:
        lines.append(
            f"| **{r['track']}** | **{r['run_name']}** | {r['step']} | {r['objective']} | "
            f"{r['K']} | {r['ilr']} | {r['r']} | "
            f"{fmt_f(r['squad_rouge'])} / {fmt_pct(r['squad_em'])} | "
            f"{fmt_f(r['drop_rouge'])} / {fmt_pct(r['drop_em'])} | "
            f"{fmt_f(r['ropes_rouge'])} / {fmt_pct(r['ropes_em'])} | {r['status']} |"
        )
    for r in ordered:
        lines.append(
            f"| {r['track']} | `{r['run_name']}` | {r['step']} | {r['objective']} | "
            f"{r['K']} | {r['ilr']} | {r['r']} | "
            f"{fmt_f(r['squad_rouge'])} / {fmt_pct(r['squad_em'])} | "
            f"{fmt_f(r['drop_rouge'])} / {fmt_pct(r['drop_em'])} | "
            f"{fmt_f(r['ropes_rouge'])} / {fmt_pct(r['ropes_em'])} | {r['status']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(rows: list[dict], path: Path):
    data_json = json.dumps(rows)
    d2l_json = json.dumps(D2L_BASELINE)
    pinned_json = json.dumps(PINNED_BASELINES)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>GradMem / EnergyGradMem Experiment Registry</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9; --border:#334155; --green:#22c55e; --red:#f87171; --blue:#38bdf8; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; font-size:13px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:16px; }}
  input, select, button {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font-size:13px; }}
  button.active {{ background:var(--blue); color:#0f172a; font-weight:600; border-color:var(--blue); }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
  th {{ background:#0b1220; cursor:pointer; user-select:none; color:var(--muted); font-weight:600; }}
  th:hover {{ color:var(--text); }}
  tr:hover {{ background:#263549; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .beat {{ color:var(--green); font-weight:600; }}
  .trail {{ color:var(--muted); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; background:#334155; }}
  .run {{ max-width:340px; overflow:hidden; text-overflow:ellipsis; font-family:ui-monospace,SFMono-Regular,monospace; font-size:12px; }}
  tr.pinned {{ background:#172554; font-weight:600; }}
  tr.pinned:hover {{ background:#1e3a8a; }}
  tr.pinned .pill {{ background:#3b82f6; color:#fff; }}
  tr.selected {{ background:#1e3a5f; }}
  .charts-wrap {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:16px; }}
  .charts-head {{ display:flex; align-items:center; gap:10px; margin-bottom:10px; flex-wrap:wrap; }}
  .charts-grid {{ display:grid; grid-template-columns:repeat(3, minmax(260px, 1fr)); gap:14px; }}
  .chart-card {{ background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .chart-title {{ font-size:12px; font-weight:600; color:var(--muted); margin-bottom:6px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:10px; font-size:12px; }}
  .leg-item {{ display:flex; align-items:center; gap:5px; }}
  .leg-swatch {{ width:10px; height:10px; border-radius:2px; display:inline-block; }}
</style>
</head>
<body>
<h1>GradMem / EnergyGradMem Experiment Registry</h1>
<div class="sub">
  Click checkboxes (or rows) to compare runs over training steps.
  <span class="beat">Green</span> = beats Doc-to-LoRA.
</div>
<div class="charts-wrap">
  <div class="charts-head">
    <b style="font-size:14px;">Multi-Run Comparison Curves</b>
    <button id="metricRouge" class="active" onclick="setMetric('rouge')">ROUGE-L</button>
    <button id="metricEm" onclick="setMetric('em')">Exact Match</button>
    <button onclick="selectTopVisible()">Select top 5 visible</button>
    <button onclick="clearSelection()">Clear selection</button>
    <span id="selCount" class="sub" style="margin:0 0 0 auto;"></span>
  </div>
  <div class="charts-grid">
    <div class="chart-card"><div class="chart-title">SQuAD</div><svg id="svg-squad" viewBox="0 0 360 185" width="100%"></svg></div>
    <div class="chart-card"><div class="chart-title">DROP</div><svg id="svg-drop" viewBox="0 0 360 185" width="100%"></svg></div>
    <div class="chart-card"><div class="chart-title">ROPES</div><svg id="svg-ropes" viewBox="0 0 360 185" width="100%"></svg></div>
  </div>
  <div id="legend" class="legend"></div>
</div>
<div class="controls">
  <input id="q" style="min-width:240px;" placeholder="Regex run search (e.g. K2.*ilr0\.2|ropes)" oninput="render()"/>
  <select id="track" onchange="render()"><option value="">All tracks</option></select>
  <select id="obj" onchange="render()"><option value="">All objectives</option></select>
  <select id="kval" onchange="render()"><option value="">All K</option></select>
  <select id="ilr" onchange="render()"><option value="">All ILR</option></select>
  <select id="rval" onchange="render()"><option value="">All r</option></select>
  <button id="latestBtn" class="active" onclick="toggleLatest()">Latest step per run</button>
  <button onclick="resetFilters()">Reset</button>
  <span id="count" class="sub" style="margin:0 0 0 auto;"></span>
</div>
<table>
  <thead>
    <tr>
      <th style="width:28px;">Cmp</th>
      <th onclick="sortBy('track')">Track</th>
      <th onclick="sortBy('run_name')">Run</th>
      <th class="num" onclick="sortBy('step')">Step</th>
      <th onclick="sortBy('objective')">Obj</th>
      <th class="num" onclick="sortBy('K')">K</th>
      <th class="num" onclick="sortBy('ilr')">ILR</th>
      <th class="num" onclick="sortBy('r')">r</th>
      <th class="num" onclick="sortBy('squad_rouge')">SQuAD R-L</th>
      <th class="num" onclick="sortBy('squad_em')">SQuAD EM</th>
      <th class="num" onclick="sortBy('drop_rouge')">DROP R-L</th>
      <th class="num" onclick="sortBy('drop_em')">DROP EM</th>
      <th class="num" onclick="sortBy('ropes_rouge')">ROPES R-L</th>
      <th class="num" onclick="sortBy('ropes_em')">ROPES EM</th>
      <th onclick="sortBy('status')">Status</th>
    </tr>
  </thead>
  <tbody id="body"></tbody>
</table>
<script>
const ROWS = {data_json};
const D2L = {d2l_json};
const PINNED = {pinned_json};
const COLORS = ['#38bdf8','#f472b6','#4ade80','#facc15','#c084fc','#fb923c','#2dd4bf','#f87171'];
let latestOnly = true;
let sortCol = 'squad_rouge';
let sortDir = -1;
let chartMetric = 'rouge';
let selectedRuns = new Set();

// Pre-select top 3 multi-step runs by default so curves are immediately visible
(function initDefaultSelection() {{
  const counts = new Map();
  for (const r of ROWS) {{
    const k = r.source + '|' + r.run_name;
    counts.set(k, (counts.get(k) || 0) + 1);
  }}
  const multi = [...counts.entries()].filter(([,c]) => c >= 2).sort((a,b) => b[1] - a[1]).slice(0, 3);
  multi.forEach(([k]) => selectedRuns.add(k));
}})();

function setMetric(m) {{
  chartMetric = m;
  document.getElementById('metricRouge').classList.toggle('active', m === 'rouge');
  document.getElementById('metricEm').classList.toggle('active', m === 'em');
  renderCharts();
}}
function toggleRun(key, ev) {{
  if (ev) ev.stopPropagation();
  if (selectedRuns.has(key)) selectedRuns.delete(key); else selectedRuns.add(key);
  render();
}}
function clearSelection() {{ selectedRuns.clear(); render(); }}
function selectTopVisible() {{
  selectedRuns.clear();
  window._lastVisible.slice(0, 5).forEach(r => selectedRuns.add(r.source + '|' + r.run_name));
  render();
}}
function drawSvg(svgId, ds) {{
  const svg = document.getElementById(svgId);
  const col = ds + '_' + chartMetric;
  const d2lVal = D2L[col];
  const iclVal = PINNED[0][col];
  const keys = [...selectedRuns];
  const series = keys.map((k, idx) => {{
    const pts = ROWS.filter(r => (r.source + '|' + r.run_name) === k && r[col] != null)
      .sort((a,b) => a.step - b.step)
      .map(r => ({{ x: r.step, y: r[col], name: r.run_name }}));
    return {{ key: k, color: COLORS[idx % COLORS.length], pts }};
  }}).filter(s => s.pts.length > 0);

  const W = 360, H = 185, padL = 40, padR = 12, padT = 12, padB = 26;
  const allX = series.flatMap(s => s.pts.map(p => p.x));
  const allY = series.flatMap(s => s.pts.map(p => p.y));
  if (d2lVal != null) allY.push(d2lVal);
  if (iclVal != null) allY.push(iclVal);
  if (!allX.length) {{
    svg.innerHTML = `<text x="180" y="95" text-anchor="middle" fill="#64748b" font-size="12">Select runs below to plot</text>`;
    return;
  }}
  const minX = Math.min(...allX), maxX = Math.max(minX + 1, ...allX);
  const minY = Math.max(0, Math.min(...allY) - 0.03);
  const maxY = Math.min(1, Math.max(...allY) + 0.03);
  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - padT - padB);

  let html = '';
  for (let i = 0; i <= 4; i++) {{
    const yv = minY + (maxY - minY) * (i / 4);
    const yp = sy(yv);
    html += `<line x1="${{padL}}" y1="${{yp}}" x2="${{W-padR}}" y2="${{yp}}" stroke="#1e293b" stroke-width="1"/>`;
    html += `<text x="${{padL-4}}" y="${{yp+3}}" text-anchor="end" fill="#94a3b8" font-size="9">${{chartMetric==='em' ? (yv*100).toFixed(0)+'%' : yv.toFixed(2)}}</text>`;
  }}
  html += `<text x="${{padL}}" y="${{H-6}}" fill="#94a3b8" font-size="9">${{minX}}</text>`;
  html += `<text x="${{W-padR}}" y="${{H-6}}" text-anchor="end" fill="#94a3b8" font-size="9">${{maxX}} steps</text>`;

  if (d2lVal != null) {{
    const yd = sy(d2lVal);
    html += `<line x1="${{padL}}" y1="${{yd}}" x2="${{W-padR}}" y2="${{yd}}" stroke="#22c55e" stroke-dasharray="4 3" stroke-width="1.2"/>`;
    html += `<text x="${{W-padR-2}}" y="${{yd-3}}" text-anchor="end" fill="#22c55e" font-size="9">D2L</text>`;
  }}
  if (iclVal != null) {{
    const yi = sy(iclVal);
    html += `<line x1="${{padL}}" y1="${{yi}}" x2="${{W-padR}}" y2="${{yi}}" stroke="#38bdf8" stroke-dasharray="2 2" stroke-width="1.2"/>`;
    html += `<text x="${{W-padR-2}}" y="${{yi-3}}" text-anchor="end" fill="#38bdf8" font-size="9">ICL</text>`;
  }}
  for (const s of series) {{
    const d = s.pts.map((p,i) => `${{i?'L':'M'}}${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(' ');
    html += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="2"/>`;
    for (const p of s.pts) {{
      const lbl = `${{p.name}} @ ${{p.x}}: ${{chartMetric==='em' ? (p.y*100).toFixed(2)+'%' : p.y.toFixed(4)}}`;
      html += `<circle cx="${{sx(p.x).toFixed(1)}}" cy="${{sy(p.y).toFixed(1)}}" r="3" fill="${{s.color}}"><title>${{lbl}}</title></circle>`;
    }}
  }}
  svg.innerHTML = html;
}}
function renderCharts() {{
  drawSvg('svg-squad', 'squad');
  drawSvg('svg-drop', 'drop');
  drawSvg('svg-ropes', 'ropes');
  const keys = [...selectedRuns];
  document.getElementById('selCount').textContent = `${{keys.length}} run(s) selected`;
  document.getElementById('legend').innerHTML = keys.map((k, idx) => {{
    const name = k.split('|')[1] || k;
    return `<span class="leg-item"><span class="leg-swatch" style="background:${{COLORS[idx % COLORS.length]}}"></span>${{name}}</span>`;
  }}).join('');
}}

function populateSelect(id, values) {{
  const sel = document.getElementById(id);
  values.forEach(v => {{ const o = document.createElement('option'); o.value = v; o.textContent = v; sel.appendChild(o); }});
}}
const uniq = (col, numeric=false) => {{
  const s = [...new Set(ROWS.map(r => String(r[col] ?? '')).filter(v => v !== ''))];
  return numeric ? s.sort((a,b) => parseFloat(a) - parseFloat(b)) : s.sort();
}};
populateSelect('track', uniq('track'));
populateSelect('obj', uniq('objective'));
populateSelect('kval', uniq('K', true));
populateSelect('ilr', uniq('ilr', true));
populateSelect('rval', uniq('r', true));

function resetFilters() {{
  document.getElementById('q').value = '';
  ['track','obj','kval','ilr','rval'].forEach(id => document.getElementById(id).value = '');
  render();
}}
function toggleLatest() {{
  latestOnly = !latestOnly;
  document.getElementById('latestBtn').classList.toggle('active', latestOnly);
  render();
}}
function sortBy(col) {{
  if (sortCol === col) sortDir *= -1; else {{ sortCol = col; sortDir = -1; }}
  render();
}}
function fmtF(v, base) {{
  if (v == null) return '<span class="trail">—</span>';
  const cls = v >= base ? 'beat' : '';
  return `<span class="${{cls}}">${{v.toFixed(4)}}</span>`;
}}
function fmtP(v, base) {{
  if (v == null) return '<span class="trail">—</span>';
  const cls = v >= base ? 'beat' : '';
  return `<span class="${{cls}}">${{(v*100).toFixed(2)}}%</span>`;
}}
function render() {{
  const qRaw = document.getElementById('q').value.trim();
  const qInput = document.getElementById('q');
  let re = null;
  qInput.style.borderColor = '';
  if (qRaw) {{
    try {{ re = new RegExp(qRaw, 'i'); }}
    catch (e) {{ qInput.style.borderColor = '#f87171'; re = null; }}
  }}
  const tr = document.getElementById('track').value;
  const obj = document.getElementById('obj').value;
  const kv = document.getElementById('kval').value;
  const ilr = document.getElementById('ilr').value;
  const rv = document.getElementById('rval').value;
  let list = ROWS.slice();
  if (latestOnly) {{
    const map = new Map();
    for (const r of list) {{
      const k = r.source + '|' + r.run_name;
      if (!map.has(k) || r.step > map.get(k).step) map.set(k, r);
    }}
    list = [...map.values()];
  }}
  list = list.filter(r =>
    (!tr || r.track === tr) &&
    (!obj || String(r.objective) === obj) &&
    (!kv || String(r.K) === kv) &&
    (!ilr || String(r.ilr) === ilr) &&
    (!rv || String(r.r) === rv) &&
    (!qRaw || (re ? re.test(r.run_name + ' ' + r.exp_path + ' ' + r.dataset) : (r.run_name + ' ' + r.exp_path).toLowerCase().includes(qRaw.toLowerCase())))
  );
  list.sort((a, b) => {{
    const av = a[sortCol], bv = b[sortCol];
    if (av == null && bv == null) return 0;
    if (av == null) return 1;
    if (bv == null) return -1;
    if (typeof av === 'number' && typeof bv === 'number') return (av - bv) * sortDir;
    return String(av).localeCompare(String(bv)) * sortDir;
  }});
  window._lastVisible = list;
  document.getElementById('count').textContent = `${{list.length}} rows (+2 pinned baselines)`;
  const rowHtml = (r, pinned) => {{
    const key = pinned ? '' : (r.source + '|' + r.run_name);
    const isSel = !pinned && selectedRuns.has(key);
    const safeKey = key.replace(/'/g, "\\\\'");
    return `
    <tr class="${{pinned ? 'pinned' : (isSel ? 'selected' : '')}}" ${{pinned ? '' : `onclick="toggleRun('${{safeKey}}', event)" style="cursor:pointer;"`}}>
      <td>${{pinned ? '★' : `<input type="checkbox" ${{isSel ? 'checked' : ''}} onclick="toggleRun('${{safeKey}}', event)"/>`}}</td>
      <td><span class="pill">${{r.track}}</span></td>
      <td class="run" title="${{r.exp_path}}">${{r.run_name}}</td>
      <td class="num">${{r.step}}</td>
      <td>${{r.objective || '—'}}</td>
      <td class="num">${{r.K || '—'}}</td>
      <td class="num">${{r.ilr || '—'}}</td>
      <td class="num">${{r.r || '—'}}</td>
      <td class="num">${{pinned ? (r.squad_rouge != null ? r.squad_rouge.toFixed(4) : '—') : fmtF(r.squad_rouge, D2L.squad_rouge)}}</td>
      <td class="num">${{pinned ? (r.squad_em != null ? (r.squad_em*100).toFixed(2)+'%' : '—') : fmtP(r.squad_em, D2L.squad_em)}}</td>
      <td class="num">${{pinned ? (r.drop_rouge != null ? r.drop_rouge.toFixed(4) : '—') : fmtF(r.drop_rouge, D2L.drop_rouge)}}</td>
      <td class="num">${{pinned ? (r.drop_em != null ? (r.drop_em*100).toFixed(2)+'%' : '—') : fmtP(r.drop_em, D2L.drop_em)}}</td>
      <td class="num">${{pinned ? (r.ropes_rouge != null ? r.ropes_rouge.toFixed(4) : '—') : fmtF(r.ropes_rouge, D2L.ropes_rouge)}}</td>
      <td class="num">${{pinned ? (r.ropes_em != null ? (r.ropes_em*100).toFixed(2)+'%' : '—') : fmtP(r.ropes_em, D2L.ropes_em)}}</td>
      <td>${{r.status}}</td>
    </tr>
  `;
  }};
  document.getElementById('body').innerHTML = PINNED.map(r => rowHtml(r, true)).join('') + list.map(r => rowHtml(r, false)).join('');
  renderCharts();
}}
render();
</script>
</body>
</html>
"""
    path.write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sr006-job", default="lm-mpi-job-7530c209-0621-40c4-855d-461d2ca35914")
    p.add_argument("--ssh-host", default="gpu8")
    p.add_argument("--out-dir", default="reports")
    args = p.parse_args()

    all_rows = []
    if args.sr006_job:
        sr006_recs = run_remote(
            [
                "cloudru", "jobs", "exec", args.sr006_job, "--",
                "/home/jovyan/kairov/envs/wam-ttt-v2/bin/python", "-c", REMOTE_COLLECTOR,
                "/home/jovyan/kairov/data/jobs/*/train.log",
            ],
            "SR006",
        )
        all_rows.extend(build_rows(sr006_recs, "SR006"))

    if args.ssh_host:
        ceph_recs = run_remote(
            [
                "ssh", args.ssh_host,
                "python3 - '/cephfs/home/mkairov/gradim/energy_shaping/logs/**/*.log'",
            ],
            args.ssh_host,
            stdin_text=REMOTE_COLLECTOR,
        )
        all_rows.extend(build_rows(ceph_recs, "CephFS"))

    # Deduplicate by (source, run_name, step) keeping the latest log
    dedup = {}
    for r in all_rows:
        dedup[(r["source"], r["run_name"], r["step"])] = r
    rows = sorted(dedup.values(), key=lambda r: (r["track"], r["run_name"], r["step"]))

    out_dir = Path(args.out_dir)
    write_csv(rows, out_dir / "experiment_registry.csv")
    write_markdown(rows, out_dir / "experiment_registry.md")
    write_html(rows, out_dir / "experiment_dashboard.html")
    print(f"Synced {len(rows)} eval checkpoints -> {out_dir}/experiment_registry.{{csv,md}} & experiment_dashboard.html")


if __name__ == "__main__":
    main()
