"""Generation eval on the passage-held-out split of a grouped SQuAD dataset.

Scores three methods on exactly the same unseen passages and questions from
``data/squad_grouped`` ``validation`` (10% of source SQuAD train passages that
were never seen during meta-training):

* ``gradmem``: the trained EnergyGradMem checkpoint. WRITE builds the per-passage
  fast memory (LoRA between layers) from the context; READ answers each question
  from memory only. The prompt is the training/eval prompt
  ``Question: <q>\\nAnswer: `` and the context is never shown to READ.
* ``base``: ``google/gemma-2-2b-it`` zero-shot with the full context in the
  prompt. ``--prompt chat`` uses the instruct chat template, ``--prompt raw``
  uses the plain completion format of the GradMem READ path with the context
  prepended. ``--context none`` drops the context (sanity baseline).
* ``d2l``: a SakanaAI Doc-to-LoRA checkpoint. The hypernetwork internalizes the
  context into generated LoRA weights, then answers from the question alone
  using the repo's chat template.

All methods decode greedily with ``max_new_tokens`` (default 32, matching the
checkpoint's training-time ROUGE protocol) and are scored with the same
ROUGE-L F1 (stemmer, first reference) function the training eval uses.

Usage:

    conda run -n gradmem-flashbob python -m analysis_tools.squad_unseen_passages_eval \\
        --method gradmem --checkpoint runs/.../checkpoint-1250 \\
        --output-dir reports/squad_unseen_passages/gradmem_ckpt1250

    conda run -n gradmem-flashbob python -m analysis_tools.squad_unseen_passages_eval \\
        --method base --model google/gemma-2-2b-it --prompt chat \\
        --output-dir reports/squad_unseen_passages/base_gemma_chat

    conda run -n rmt python -m analysis_tools.squad_unseen_passages_eval \\
        --method d2l --checkpoint /path/pytorch_model.bin \\
        --output-dir reports/squad_unseen_passages/d2l_gemma_demo

Paired comparison of two finished reports (same questions, bootstrap CI on the
per-question ROUGE-L difference):

    python -m analysis_tools.squad_unseen_passages_eval --compare A B

Outputs (never overwritten): eval_config.json, checkpoint_manifest.json,
results.jsonl (one record per question), aggregate.json (overall, per-passage
mean, diagnostics, per-reference-count breakdown).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import random
import statistics as stats
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Shared scoring (identical convention to squad_ext.row_rouge_f1)
# --------------------------------------------------------------------------- #
def _token_f1(pred_tokens, ref_tokens):
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_answer(generated, references):
    """EM / token-F1 / ROUGE-L F1, each max over distinct references."""
    from squad_ext import _get_rouge_scorer
    from squad_utils import normalize_answer

    scorer = _get_rouge_scorer()
    refs, seen = [], set()
    for ref in references:
        ref = ref.strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    if not refs:
        raise ValueError("A question needs at least one nonempty reference")
    gen_norm = normalize_answer(generated)
    gen_tokens = gen_norm.split()
    em = float(any(gen_norm == normalize_answer(ref) for ref in refs))
    f1 = max(_token_f1(gen_tokens, normalize_answer(ref).split()) for ref in refs)
    rouge = max(scorer.score(ref, generated)["rougeL"].fmeasure for ref in refs)
    return {"em": em, "token_f1": f1, "rouge_l_f1": rouge, "n_references": len(refs)}


def aggregate(records, max_new_tokens):
    def block(items):
        if not items:
            return {"questions": 0}
        return {
            "questions": len(items),
            "rouge_l_f1": stats.fmean(r["rouge_l_f1"] for r in items),
            "em": stats.fmean(r["em"] for r in items),
            "token_f1": stats.fmean(r["token_f1"] for r in items),
        }

    by_passage = {}
    for r in records:
        by_passage.setdefault(r["passage_id"], []).append(r)
    passage_means = [
        stats.fmean(x["rouge_l_f1"] for x in items) for items in by_passage.values()
    ]
    gen_tokens = [r["generation_tokens"] for r in records]
    return {
        "overall": block(records),
        "passage_mean_rouge_l_f1": stats.fmean(passage_means),
        "passages": len(by_passage),
        "single_reference": block([r for r in records if r["n_references"] <= 1]),
        "multi_reference": block([r for r in records if r["n_references"] > 1]),
        "diagnostics": {
            "generation_tokens": {
                "min": min(gen_tokens),
                "median": stats.median(gen_tokens),
                "mean": round(stats.fmean(gen_tokens), 3),
                "max": max(gen_tokens),
            },
            "at_cap_share": sum(n >= max_new_tokens for n in gen_tokens) / len(gen_tokens),
            "empty_generation_share": sum(
                not r["generated"].strip() for r in records
            ) / len(records),
        },
    }


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_passages(data_path, split, limit=None):
    import datasets

    ds = datasets.load_from_disk(data_path)[split]
    passages = list(ds)
    if limit:
        passages = passages[:limit]
    return passages


def flatten_qas(passages):
    records = []
    for owner, passage in enumerate(passages):
        for qa in passage["qas"]:
            records.append({
                "passage_owner": owner,
                "passage_id": passage["id"],
                "qa_id": qa["id"],
                "question": qa["question"],
                "references": [t.strip() for t in qa["answers"]["text"]],
            })
    return records


# --------------------------------------------------------------------------- #
# Method runners: each returns one generated string per QA, passage order
# --------------------------------------------------------------------------- #
def run_gradmem(passages, checkpoint, device, batch_size, max_new_tokens, add_eos):
    import torch
    from grad_memgpt import GradMemGPT
    from squad_ext import PassageQACollator, build_left_padded_prefix

    tokenizer = _gradmem_tokenizer(checkpoint)
    model = GradMemGPT.from_pretrained(checkpoint).to(device)
    model.eval()
    model.grad_mode = "none"
    collator = PassageQACollator(tokenizer, add_eos=add_eos)
    n_flat = sum(len(p["qas"]) for p in passages)
    generated_text = []
    for start in range(0, len(passages), batch_size):
        chunk = passages[start:start + batch_size]
        batch = _move_to_device(collator(chunk), device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**batch, return_mem=True)
            prefix, prefix_mask = build_left_padded_prefix(
                batch["input_ids"]["query_input_ids"], batch["labels"],
                tokenizer.pad_token_id,
            )
            generated = model.greedy_generate_answers(
                output["memory_state"],
                batch["input_ids"]["context_input_ids"],
                prefix, prefix_mask,
                query_passage_indices=batch["input_ids"]["query_passage_indices"],
                max_new_tokens=max_new_tokens,
            )
        pad_id = tokenizer.pad_token_id
        for row in generated.tolist():
            generated_text.append(tokenizer.decode(
                [t for t in row if t != pad_id], skip_special_tokens=True,
            ).strip())
        logger.info("gradmem generated %d/%d answers", len(generated_text), n_flat)
    _check_count(generated_text, n_flat)
    return generated_text, tokenizer


def _gradmem_tokenizer(checkpoint):
    import json
    from transformers import AutoTokenizer

    config = json.loads((Path(checkpoint) / "config.json").read_text())
    name = config.get("pretrained_model") or "google/gemma-2-2b-it"
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _move_to_device(obj, device):
    import torch

    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    return obj


def build_base_prompt(context, question, prompt_style, use_context=True):
    if prompt_style == "chat":
        content = f"Context:\n{context}\n\nQuestion: {question}" if use_context else question
        return [{"role": "user", "content": content}]
    body = f"{context}\n\nQuestion: {question}\nAnswer: " if use_context else f"Question: {question}\nAnswer: "
    return body


def run_base(passages, model_name, device, batch_size, max_new_tokens, prompt_style,
             use_context):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    rows = []
    for passage in passages:
        for qa in passage["qas"]:
            rows.append(build_base_prompt(passage["context"], qa["question"],
                                          prompt_style, use_context))
    if prompt_style == "chat":
        prompts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in rows
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    else:
        enc = tokenizer(rows, return_tensors="pt", padding=True, add_special_tokens=True)
    generated_text = []
    for start in range(0, enc["input_ids"].size(0), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=False,
                num_beams=1, pad_token_id=tokenizer.pad_token_id,
            )
        new = out[:, batch["input_ids"].size(1):]
        for row in new.tolist():
            generated_text.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        logger.info("base generated %d/%d answers", len(generated_text), len(rows))
    _check_count(generated_text, len(rows))
    return generated_text, tokenizer


def run_d2l(passages, checkpoint, device, batch_size, max_new_tokens, d2l_src):
    import sys
    import torch

    src = Path(d2l_src).expanduser().resolve()
    sys.path.insert(0, str(src))
    # get_tokenizer looks up chat_templates/ relative to CWD; run from repo root.
    repo_root = src.parent
    import os
    os.chdir(repo_root)
    from ctx_to_lora.model_loading import get_tokenizer
    from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ModulatedPretrainedModel.from_state_dict(
        state_dict, train=False, use_sequence_packing=False,
        use_flash_attn=False, base_model_kwargs={"attn_implementation": "eager"},
    ).to(device)
    model.eval()
    tokenizer = get_tokenizer(model.base_model.name_or_path)
    generated_text = []
    for passage in passages:
        model.reset()
        model.internalize(passage["context"])
        for qa in passage["qas"]:
            chat = [{"role": "user", "content": qa["question"]}]
            ids = tokenizer.apply_chat_template(
                chat, add_special_tokens=False, return_attention_mask=False,
                add_generation_prompt=True, return_tensors="pt",
            ).to(model.device)
            with contextlib.redirect_stdout(io.StringIO()):
                out = model.generate(
                    input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
                    num_beams=1, pad_token_id=tokenizer.pad_token_id,
                )
            generated_text.append(
                tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            )
        logger.info("d2l generated %d answers", len(generated_text))
    n_flat = sum(len(p["qas"]) for p in passages)
    _check_count(generated_text, n_flat)
    return generated_text, tokenizer


def _check_count(generated, expected):
    if len(generated) != expected:
        raise AssertionError(f"Generated {len(generated)} answers for {expected} questions")


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #
def paired_bootstrap(a, b, n_boot=5000, seed=0):
    """Bootstrap CI for mean(a - b) over paired per-question scores."""
    diffs = [x - y for x, y in zip(a, b)]
    mean = stats.fmean(diffs)
    rng = random.Random(seed)
    boots = []
    n = len(diffs)
    for _ in range(n_boot):
        boots.append(stats.fmean(diffs[rng.randrange(n)] for _ in range(n)))
    boots.sort()
    return {
        "n": n,
        "mean_diff": mean,
        "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
        "wins": sum(d > 1e-12 for d in diffs),
        "losses": sum(d < -1e-12 for d in diffs),
        "ties": sum(abs(d) <= 1e-12 for d in diffs),
    }


def compare(report_a, report_b):
    def read(report):
        with (Path(report) / "results.jsonl").open() as fh:
            rows = [json.loads(line) for line in fh]
        return {r["qa_id"]: r for r in rows}

    a, b = read(report_a), read(report_b)
    if set(a) != set(b):
        raise ValueError("Reports cover different question sets")
    ids = sorted(a)
    out = {}
    for metric in ("rouge_l_f1", "em", "token_f1"):
        out[metric] = paired_bootstrap(
            [a[i][metric] for i in ids], [b[i][metric] for i in ids]
        )
    out["A"] = str(report_a)
    out["B"] = str(report_b)
    out["mean_A"] = stats.fmean(a[i]["rouge_l_f1"] for i in ids)
    out["mean_B"] = stats.fmean(b[i]["rouge_l_f1"] for i in ids)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["gradmem", "base", "d2l"])
    parser.add_argument("--checkpoint", help="GradMem checkpoint dir or D2L .bin")
    parser.add_argument("--model", default="google/gemma-2-2b-it")
    parser.add_argument("--prompt", choices=["chat", "raw"], default="chat")
    parser.add_argument("--context", choices=["full", "none"], default="full")
    parser.add_argument("--data-path", default="data/squad_grouped")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N passages (smoke tests)")
    parser.add_argument("--add-eos", action=argparse.BooleanOptionalAction, default=True,
                        help="GradMem collator add_eos (matches the training config)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--d2l-src", default="~/repos/doc-to-lora/src",
                        help="Path to the cloned doc-to-lora repo's src/ (d2l only)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.compare:
        print(json.dumps(compare(*args.compare), indent=2))
        return
    if not args.output_dir:
        raise SystemExit("--output-dir is required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir = args.output_dir.resolve()
    args.data_path = str(Path(args.data_path).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    device = torch.device(args.device)
    passages = load_passages(args.data_path, args.split, args.limit)
    records = flatten_qas(passages)

    if args.method == "gradmem":
        generated, tokenizer = run_gradmem(
            passages, args.checkpoint, device, args.batch_size,
            args.max_new_tokens, args.add_eos,
        )
    elif args.method == "base":
        generated, tokenizer = run_base(
            passages, args.model, device, args.batch_size, args.max_new_tokens,
            args.prompt, args.context == "full",
        )
    else:
        generated, tokenizer = run_d2l(
            passages, args.checkpoint, device, args.batch_size, args.max_new_tokens,
            args.d2l_src,
        )

    results = []
    for record, text in zip(records, generated):
        scores = score_answer(text, record["references"])
        token_count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        results.append({
            "passage_id": record["passage_id"],
            "qa_id": record["qa_id"],
            "question": record["question"],
            "references": record["references"],
            "generated": text,
            "generation_tokens": token_count,
            **scores,
        })

    config = {
        "method": args.method,
        "checkpoint": args.checkpoint,
        "model": args.model,
        "prompt_style": args.prompt if args.method == "base" else None,
        "use_context": (args.context == "full") if args.method == "base" else None,
        "data_path": args.data_path,
        "split": args.split,
        "passages": len(passages),
        "questions": len(records),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "add_eos": args.add_eos if args.method == "gradmem" else None,
        "decoding": "greedy (do_sample=False, num_beams=1)",
        "scoring": "ROUGE-L F1 with stemmer vs first reference (squad_ext.row_rouge_f1 convention); EM/token-F1 max over references",
        "versions": _versions(),
    }
    (args.output_dir / "eval_config.json").write_text(json.dumps(config, indent=2))
    (args.output_dir / "checkpoint_manifest.json").write_text(json.dumps(
        _manifest(args.checkpoint, args.model), indent=2))
    with (args.output_dir / "results.jsonl").open("w") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    agg = aggregate(results, args.max_new_tokens)
    (args.output_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print(json.dumps(agg["overall"], indent=2))


def _versions():
    import importlib
    out = {}
    for name in ("torch", "transformers", "peft", "datasets"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            out[name] = None
    return out


def _manifest(checkpoint, model):
    import hashlib
    from pathlib import Path

    manifest = {"model": model}
    if not checkpoint:
        return manifest
    path = Path(checkpoint)
    manifest["path"] = str(path.resolve())
    if path.is_dir():
        files = sorted(p.name for p in path.iterdir() if p.is_file())
        manifest["files"] = files
        weights = [p for p in path.iterdir() if p.suffix == ".safetensors"]
        manifest["weights_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weights
        }
    else:
        manifest["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["size_bytes"] = path.stat().st_size
    return manifest


if __name__ == "__main__":
    main()
