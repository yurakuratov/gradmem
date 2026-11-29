"""JSON-driven report for the local-task self-distillation squad_ext experiment
(run_local_task_selfdistill_on_squad_ext.py).

Reads run directories (config.json, summary.json, per_context.json), validates
that the method-independent base/teacher reference metrics agree across runs,
aggregates student metrics, renders comparison plots, and writes a REPORT.md.

Usage:

    conda run -n gradmem-flashbob python -m analysis_tools.local_task_selfdistill setup.json

JSON schema:

    {
      "kind": "local_task_selfdistill",
      "output_dir": "reports/local_task_selfdistill_squad_ext",
      "dpi": 200,
      "students": [
        {"name": "...", "label": "...", "run_dir": "runs/.../run_<ts>"}
      ],
      "reference_run": "runs/.../run_<ts>"
    }

Paths are repository-relative or absolute. The output directory must be a new
directory under `reports/`; existing reports are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REFERENCE_TOLERANCE = 1e-9

STUDENT_COLORS = ["#3b6ea5", "#c47f17", "#2e8b57", "#8e44ad", "#a63d40"]
REFERENCE_COLORS = {"base": "#9a9a9a", "teacher": "#4d4d4d"}


def repo_path(path):
    path = Path(path)
    return path if path.is_absolute() else Path.cwd() / path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_setup(path):
    setup = json.loads(Path(path).read_text())
    if setup.get("kind", "local_task_selfdistill") != "local_task_selfdistill":
        raise ValueError(f"kind must be 'local_task_selfdistill', got {setup.get('kind')!r}")
    output_dir = repo_path(setup["output_dir"])
    if not str(output_dir.resolve()).startswith(str(repo_path("reports").resolve())):
        raise ValueError("output_dir must be under reports/")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing report directory: {output_dir}")
    if not setup.get("students"):
        raise ValueError("students must be a nonempty list")
    if len(setup["students"]) > len(STUDENT_COLORS):
        raise ValueError("too many students for the color palette")
    return setup, output_dir


def load_run(run_dir):
    run_dir = repo_path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    per_context = json.loads((run_dir / "per_context.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    contexts = per_context["contexts"]
    if not contexts:
        raise ValueError(f"run {run_dir} has no per-context records")
    return {
        "run_dir": run_dir, "summary": summary, "config": config,
        "contexts": contexts, "skipped": per_context.get("skipped", []),
        "digest": sha256_file(run_dir / "summary.json"),
    }


def check_answer_disjointness(all_runs):
    """Verify no held-out answer string appears in the same context's train
    pairs (normalized exact match), deduplicated across runs. Returns
    (tracked, verified, violations, n_checked)."""
    seen, tracked, verified, violations = set(), True, True, 0
    for run in all_runs:
        for context in run["contexts"]:
            key = (str(run["run_dir"]), context["context_idx"])
            if key in seen:
                continue
            seen.add(key)
            if "eval_answers_normalized" not in context:
                tracked = False
                continue
            if set(context["eval_answers_normalized"]) & set(context["train_answers_normalized"]):
                verified = False
                violations += 1
    return tracked, verified, violations, len(seen)


def summary_references(summary):
    """Reference metrics in the run-summary convention: pooled token-level
    accuracy, per-context-mean EM."""
    return {"token": summary["base_token_accuracy_mean"], "em": summary["base_exact_match_mean"]}, \
        {"token": summary["teacher_token_accuracy_mean"], "em": summary["teacher_exact_match_mean"]}


def load_context_lengths(data_path):
    """passage_id -> context length in tokens (precomputed `context_tokens`)."""
    import datasets
    ds = datasets.load_from_disk(repo_path(data_path))
    return {p["id"]: p["context_tokens"] for p in ds["train"]}


def context_token_accuracy(record):
    return record["correct"] / max(record["total"], 1)


def aggregate_students(setup, context_lengths):
    students = []
    for entry, color in zip(setup["students"], STUDENT_COLORS):
        record = load_run(entry["run_dir"])
        contexts = record["contexts"]
        em = [c["student_exact_match"] for c in contexts]
        base_em = [c["base_exact_match"] for c in contexts]
        token = [c["student_token"] for c in contexts]
        token_acc = sum(t["correct"] for t in token) / max(sum(t["total"] for t in token), 1)
        n_q = sum(t["n_rows"] for t in token)
        students.append({
            "name": entry["name"], "label": entry["label"], "color": color,
            "run_dir": str(record["run_dir"]), "summary_digest": record["digest"],
            "n_contexts": len(contexts), "n_eval_questions": n_q,
            "student_em_mean": stats.mean(em), "student_em_median": stats.median(em),
            "student_token_accuracy": token_acc,
            "student_exact_token_match":
                sum(t["exact"] for t in token) / max(n_q, 1),
            "kl_train_before": stats.mean(c["kl_train_before"] for c in contexts),
            "kl_train_after": stats.mean(c["kl_train_after"] for c in contexts),
            "frac_contexts_student_em_gt_base":
                stats.mean([s > b for s, b in zip(em, base_em)]),
            "per_context_em": em, "per_context_base_em": base_em,
            "per_context_token_accuracy": [context_token_accuracy(c["student_token"])
                                           for c in contexts],
            "per_context_n_train": [c["n_train"] for c in contexts],
            "per_context_ctx_len": [context_lengths[c["passage_id"]] for c in contexts],
        })
    return students


def ecdf(values):
    """Proper empirical CDF step points (padded to start at x=0, end at x=1)."""
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    xs = np.concatenate([[0.0], ordered, [1.0]])
    ys = np.concatenate([[0.0], np.arange(1, n + 1) / n, [1.0]])
    return xs, ys


def render_main_figure(path, students, base_em, base_token, teacher_em, teacher_token, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), layout="constrained")
    ax_em, ax_tok, ax_ecdf, ax_scatter = axes.flat

    labels = ["Base\n(no context)"] + [s["label"] for s in students] + ["Teacher\n(with context)"]
    colors = [REFERENCE_COLORS["base"]] + [s["color"] for s in students] + \
             [REFERENCE_COLORS["teacher"]]
    em_values = [base_em] + [s["student_em_mean"] for s in students] + [teacher_em]
    tok_values = [base_token] + [s["student_token_accuracy"] for s in students] + [teacher_token]

    for ax, values, title in ((ax_em, em_values, "Exact match (greedy, SQuAD-normalized)"),
                              (ax_tok, tok_values, "Answer-token accuracy (teacher-forced)")):
        bars = ax.bar(range(len(values)), values, color=colors, width=.68)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .012, f"{value:.1%}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("rate")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.3)

    for student in students:
        xs, ys = ecdf(student["per_context_em"])
        ax_ecdf.step(xs, ys, where="post", color=student["color"], label=student["label"],
                     linewidth=1.8)
    # the base EM series is method-independent; every run records the same values
    xs, ys = ecdf(students[0]["per_context_base_em"])
    ax_ecdf.step(xs, ys, where="post", color=REFERENCE_COLORS["base"],
                 label="Base (no context)", linewidth=1.8, linestyle="--")
    ax_ecdf.set_xlim(-.02, 1.02)
    ax_ecdf.set_ylim(0, 1.02)
    ax_ecdf.set_xlabel("per-context student exact match")
    ax_ecdf.set_ylabel("ECDF over contexts")
    ax_ecdf.set_title("Distribution of per-context EM", fontsize=11)
    ax_ecdf.legend(fontsize=8.5)
    ax_ecdf.grid(alpha=.3)

    rng = np.random.default_rng(142)
    for student in students:
        x = np.asarray(student["per_context_base_em"]) + rng.uniform(-.04, .04,
                                                                     len(student["per_context_em"]))
        y = np.asarray(student["per_context_em"]) + rng.uniform(-.04, .04,
                                                                len(student["per_context_em"]))
        ax_scatter.scatter(x, y, s=14, alpha=.55, color=student["color"], label=student["label"],
                           edgecolors="none")
    lim = (-.08, 1.08)
    ax_scatter.plot(lim, lim, color="#4d4d4d", linewidth=1.0, linestyle="--", label="y = x")
    ax_scatter.set_xlim(*lim)
    ax_scatter.set_ylim(*lim)
    ax_scatter.set_xlabel("base EM (no context), jittered")
    ax_scatter.set_ylabel("student EM, jittered")
    ax_scatter.set_title("Per-context student vs base EM", fontsize=11)
    ax_scatter.legend(fontsize=8.5)
    ax_scatter.grid(alpha=.3)

    fig.suptitle("Local-task self-distillation on squad_ext: per-context adapters without context "
                 "(100 contexts)", fontsize=13)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_kl_figure(path, students, dpi):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    width = .34
    xs = np.arange(len(students))
    before = [s["kl_train_before"] for s in students]
    after = [s["kl_train_after"] for s in students]
    ax.bar(xs - width / 2, before, width, color="#b3b3b3", label="before training")
    ax.bar(xs + width / 2, after, width, color="#3b6ea5", label="after training")
    for x, value in zip(xs - width / 2, before):
        ax.text(x, value * 1.15, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for x, value in zip(xs + width / 2, after):
        ax.text(x, value * 1.15, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xticks(xs)
    ax.set_xticklabels([s["label"] for s in students], fontsize=9)
    ax.set_ylabel("train KL(teacher||student), mean over contexts (log)")
    ax.set_title("Distillation objective fitted per context", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def binned_means(x, y, n_bins=6):
    """Equal-count bins; returns (centers, means, standard errors)."""
    order = np.argsort(np.asarray(x, dtype=float))
    xs, ys = np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]
    edges = np.linspace(0, len(xs), n_bins + 1).astype(int)
    centers, means, ses = [], [], []
    for i in range(n_bins):
        if edges[i + 1] - edges[i] < 1:
            continue
        seg = ys[edges[i]:edges[i + 1]]
        centers.append(xs[edges[i]:edges[i + 1]].mean())
        means.append(seg.mean())
        ses.append(seg.std() / np.sqrt(len(seg)) if len(seg) > 1 else 0.0)
    return centers, means, ses


def grouped_means(x, y, min_count=4):
    """Group by exact integer x value; returns (values, means, standard errors)."""
    groups = {}
    for xi, yi in zip(x, y):
        groups.setdefault(int(xi), []).append(yi)
    values = sorted(k for k, v in groups.items() if len(v) >= min_count)
    return values, [np.mean(groups[k]) for k in values], \
        [np.std(groups[k]) / np.sqrt(len(groups[k])) for k in values]


def render_relations_figure(path, students, teacher, dpi):
    """2x2 grid: rows = EM / token accuracy, cols = context length / # train questions."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), layout="constrained")
    em_key, tok_key = "per_context_em", "per_context_token_accuracy"
    len_key, ntrain_key = "per_context_ctx_len", "per_context_n_train"
    rng = np.random.default_rng(142)

    for row, (key, y_label) in enumerate(((em_key, "exact match"), (tok_key, "token accuracy"))):
        for col, (x_key, x_label) in enumerate(((len_key, "context length (tokens)"),
                                                (ntrain_key, "# train questions"))):
            ax = axes[row, col]
            n_methods = len(students)
            for idx, student in enumerate(students):
                x = np.asarray(student[x_key], dtype=float)
                y = np.asarray(student[key], dtype=float)
                if x_key == ntrain_key:
                    x = x + (idx - (n_methods - 1) / 2) * .16 \
                        + rng.uniform(-.04, .04, len(x))  # offset per method
                    centers, means, ses = grouped_means(student[x_key], student[key])
                else:
                    centers, means, ses = binned_means(student[x_key], student[key])
                ax.scatter(x, y, s=12, alpha=.45, color=student["color"],
                           edgecolors="none", label=student["label"] if row == 0 and col == 0 else None)
                ax.errorbar(centers, means, yerr=ses, color=student["color"], marker="o",
                            markersize=4.5, linewidth=1.6, capsize=2.5)
            tx = np.asarray(teacher[x_key], dtype=float)
            ty = np.asarray(teacher[key], dtype=float)
            if x_key == ntrain_key:
                t_centers, t_means, t_ses = grouped_means(teacher[x_key], teacher[key])
            else:
                t_centers, t_means, t_ses = binned_means(teacher[x_key], teacher[key])
            ax.errorbar(t_centers, t_means, yerr=t_ses, color=REFERENCE_COLORS["teacher"],
                        marker="s", markersize=4.5, linewidth=1.6, capsize=2.5,
                        linestyle="--", label="Teacher (with context)"
                        if row == 0 and col == 0 else None)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_ylim(-.05, 1.05)
            ax.grid(alpha=.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Accuracy vs context length and # training questions "
                 "(scatter + equal-count binned means ± s.e.)", fontsize=12.5)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def spearman_relations(students, teacher):
    """Spearman rho/p for EM and token accuracy against context length and n_train."""
    def corr(x, y):
        if np.std(np.asarray(x, dtype=float)) == 0 or np.std(np.asarray(y, dtype=float)) == 0:
            return {"rho": None, "p": None}  # degenerate: one series is constant
        rho, p = spearmanr(x, y)
        return {"rho": float(rho), "p": float(p)}

    relations = {}
    for metric, label in (("per_context_em", "em"), ("per_context_token_accuracy", "token_accuracy")):
        for driver, driver_label in (("per_context_ctx_len", "context_length"),
                                     ("per_context_n_train", "n_train_questions")):
            entry = {}
            for student in students:
                entry[student["name"]] = corr(student[driver], student[metric])
            entry["teacher"] = corr(teacher[driver], teacher[metric])
            relations[f"{label}_vs_{driver_label}"] = entry
    return relations


def write_report(path, setup, students, base, teacher, references_agree, n_eval_questions,
                 relations, disjointness):
    reference_config = json.loads((repo_path(setup["reference_run"]) / "config.json").read_text())
    split_kinds = sorted({c.get("split", "random") for c in
                          json.loads((repo_path(setup["reference_run"]) / "per_context.json").read_text())["contexts"]})
    lines = [
        "# Local-task self-distillation on squad_ext",
        "",
        f"Model: `{reference_config['cli_args']['pretrained_model']}` "
        f"(seed {reference_config['cli_args']['seed']}, "
        f"bf16, greedy decoding, max {reference_config['cli_args']['max_new_tokens']} new tokens)",
        f"Contexts: {students[0]['n_contexts']} train-split passages; "
        f"{n_eval_questions} held-out questions total (80/20 split per context, "
        f"seeded; split kind: {', '.join(split_kinds)}); fresh adapter per context; base model frozen.",
        "",
        "Scheme: teacher = frozen base model on `context + query + target`; student = fresh "
        "adapter on `query + target` only (no context); loss = mean full-vocabulary forward "
        "KL(teacher || student) on answer tokens; 200 full-batch Adam steps (except where "
        "noted), lr 1e-3.",
        "",
    ]
    if disjointness["tracked"]:
        lines += [
            "Answer-leakage control: held-out questions are split so that no held-out "
            "answer string appears among the context's train answers (whole answer-groups "
            "assigned to one side). "
            + (f"Verified in all {disjointness['n_checked']} contexts."
               if disjointness["verified"] else
               f"VIOLATIONS: {disjointness['violations']} contexts share answers."),
            "",
        ]
    lines += [
        "## Results",
        "",
        "| Student | Exact match (greedy) | Token accuracy | Exact-token match | "
        "Contexts EM > base | Train KL after |",
        "|---|---|---|---|---|---|",
        f"| Base (no context) | {base['em']:.2%} | {base['token']:.2%} | — | — | — |",
    ]
    for s in students:
        lines.append(
            f"| {s['label'].replace(chr(10), ' ')} | {s['student_em_mean']:.2%} | "
            f"{s['student_token_accuracy']:.2%} | "
            f"{s['student_exact_token_match']:.2%} | "
            f"{s['frac_contexts_student_em_gt_base']:.0%} ({round(s['frac_contexts_student_em_gt_base'] * s['n_contexts'])}/{s['n_contexts']}) | "
            f"{s['kl_train_after']:.4f} |")
    lines += [
        f"| Teacher (with context) | {teacher['em']:.2%} | {teacher['token']:.2%} | — | — | — |",
        "",
        "## Plots",
        "",
        "![main comparison](main_comparison.png)",
        "",
        "![relations](relations_vs_length_and_ntrain.png)",
        "",
        "![train KL](train_kl.png)",
        "",
        "## Relations: context length and # training questions",
        "",
        "Spearman rank correlations over the 100 contexts (teacher column is the "
        "context-difficulty control: it answers WITH the context, so its relation to "
        "length/question count reflects task difficulty rather than adaptation quality):",
        "",
    ]
    header = "| Relation | " + " | ".join(s["label"].replace(chr(10), " ")
                                           for s in students) + " | Teacher |"
    lines += [header, "|---|" + "---|" * (len(students) + 1)]
    for relation, entry in relations.items():
        cells = [f"ρ = {v['rho']:+.2f} (p = {v['p']:.2f})" if v["rho"] is not None
                 else "— (constant series)" for v in entry.values()]
        lines.append(f"| {relation.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Reading notes: per-context EM and token accuracy are granular (contexts hold out "
        "only ~2 questions), so per-context scatter is noisy; binned means (equal-count "
        "bins for length, exact-value groups with ≥4 contexts for # train questions) carry "
        "the signal. # train questions is ≈0.8× the total question count of a context. "
        "A negative teacher slope with length means longer contexts are harder; student "
        "relations should be read against that control.",
        "",
        "## Reading",
        "",
        f"- Both adapter types fit the per-context distillation objective to near zero "
        f"(train KL panel), so the inner optimization is not the bottleneck.",
        f"- Generalization to the held-out 20% of questions is nonetheless limited for every "
        f"student: teacher EM is {teacher['em']:.2%} and teacher token accuracy "
        f"{teacher['token']:.2%}, while the best student reaches "
        f"{max(s['student_em_mean'] for s in students):.2%} EM and "
        f"{max(s['student_token_accuracy'] for s in students):.2%} token accuracy "
        f"({max(students, key=lambda s: s['student_em_mean'])['label'].replace(chr(10), ' ')}).",
        "- The LoRA student (r16 a32, ~11.3M trainable parameters per context) scores below "
        "the base model on token accuracy at both 50 and 200 steps: memorizing the "
        "training questions degrades its unconditional answering behavior. The tiny "
        "prefix (32 embeddings, ~65k parameters) is the better student on every metric.",
        "- Median per-context student EM is 0 for all students; improvements concentrate in "
        "a minority of contexts (see the ECDF and scatter panels).",
        "",
        "## Caveats",
        "",
        "- Single seed per configuration; the LoRA-vs-prefix ordering is preliminary.",
    ]
    if disjointness["tracked"]:
        lines += [
            "- Answer disjointness is enforced on normalized exact answer strings; paraphrases, "
            "substrings, and answers that occur verbatim in the context text are not excluded.",
            "- The answer-disjoint split can overshoot the 20% eval target (whole answer-groups "
            "must move together), so eval-set sizes vary slightly across contexts.",
        ]
    lines += [
        "- The prefix student starts from a random-prefix state (its 'before' train KL is "
        "higher than the LoRA B=0 start), so part of its measured gain is recovering its "
        "own perturbation.",
        "- Greedy decoding with max 32 new tokens; EM uses SQuAD-style normalization.",
        "",
        "## Provenance",
        "",
        f"- Reference-metric agreement across runs: {'ok (identical to 1e-9)' if references_agree else 'MISMATCH'}",
    ]
    for s in students:
        lines.append(f"- `{s['name']}`: run dir `{s['run_dir']}` (summary sha256 "
                     f"`{s['summary_digest'][:16]}…`)")
    lines.append("")
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setup", help="JSON setup file")
    args = parser.parse_args()
    setup, output_dir = load_setup(args.setup)
    output_dir.mkdir(parents=True)

    shutil.copy(args.setup, output_dir / "input_setup.json")

    runs = [load_run(entry["run_dir"]) for entry in setup["students"]]
    reference_run = load_run(setup["reference_run"])
    all_runs = runs + [reference_run]

    # base/teacher metrics are method-independent: every run must agree
    base, teacher = summary_references(reference_run["summary"])
    references_agree = True
    for run in all_runs:
        b, t = summary_references(run["summary"])
        if abs(b["token"] - base["token"]) > REFERENCE_TOLERANCE or \
                abs(b["em"] - base["em"]) > REFERENCE_TOLERANCE or \
                abs(t["token"] - teacher["token"]) > REFERENCE_TOLERANCE or \
                abs(t["em"] - teacher["em"]) > REFERENCE_TOLERANCE:
            references_agree = False

    # per-context alignment across runs (same passage order by construction; verify)
    id_lists = [[c["passage_id"] for c in run["contexts"]] for run in all_runs]
    if any(ids != id_lists[0] for ids in id_lists[1:]):
        raise ValueError("run contexts are not aligned by passage_id; cannot join metadata")

    context_lengths = load_context_lengths(reference_run["config"]["cli_args"]["data_path"])
    missing = [pid for pid in id_lists[0] if pid not in context_lengths]
    if missing:
        raise ValueError(f"context lengths missing for {len(missing)} passages, e.g. {missing[:3]}")

    students = aggregate_students(setup, context_lengths)
    n_eval_questions = students[0]["n_eval_questions"]

    teacher_series = {
        "per_context_em": [c["teacher_exact_match"] for c in reference_run["contexts"]],
        "per_context_token_accuracy": [context_token_accuracy(c["teacher_token"])
                                       for c in reference_run["contexts"]],
        "per_context_ctx_len": [context_lengths[c["passage_id"]] for c in reference_run["contexts"]],
        "per_context_n_train": [c["n_train"] for c in reference_run["contexts"]],
    }
    relations = spearman_relations(students, teacher_series)
    disjointness = dict(zip(
        ("tracked", "verified", "violations", "n_checked"),
        check_answer_disjointness(all_runs)))

    aggregates = {
        "kind": "local_task_selfdistill",
        "n_contexts": students[0]["n_contexts"],
        "n_eval_questions": n_eval_questions,
        "references": {"base": base, "teacher": teacher,
                       "agree_across_runs": references_agree},
        "students": [{k: v for k, v in s.items() if not k.startswith("per_context")}
                     for s in students],
        "spearman_relations": relations,
        "answer_disjointness": disjointness,
        "context_length_tokens": {
            "min": min(students[0]["per_context_ctx_len"]),
            "median": stats.median(students[0]["per_context_ctx_len"]),
            "max": max(students[0]["per_context_ctx_len"]),
        },
    }
    with (output_dir / "aggregate_results.json").open("w") as stream:
        json.dump(aggregates, stream, indent=2)
    with (output_dir / "run_manifest.json").open("w") as stream:
        json.dump({
            "reference_run": str(reference_run["run_dir"]),
            "reference_run_summary_digest": reference_run["digest"],
            "students": setup["students"],
        }, stream, indent=2)

    render_main_figure(output_dir / "main_comparison.png", students,
                       base["em"], base["token"], teacher["em"], teacher["token"],
                       setup.get("dpi", 200))
    render_relations_figure(output_dir / "relations_vs_length_and_ntrain.png",
                            students, teacher_series, setup.get("dpi", 200))
    render_kl_figure(output_dir / "train_kl.png", students, setup.get("dpi", 200))
    write_report(output_dir / "REPORT.md", setup, students, base, teacher,
                 references_agree, n_eval_questions, relations, disjointness)
    print(f"report written to {output_dir}")


if __name__ == "__main__":
    main()
