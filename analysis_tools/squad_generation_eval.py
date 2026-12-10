"""Generation eval of a squad_ext GradMem checkpoint on official SQuAD dev.

Scores generated answers against ALL reference answers of each question:
- em: official SQuAD normalized exact match, max over references
- token_f1: official SQuAD token F1, max over references
- rouge_l_f1: ROUGE-L F1 (stemmer), max over references ("best reference")

aggregate.json also carries a clearly separated "diagnostics" block (prefix_em,
truncated_token_f1, generation length summaries, at_cap_share) that explains a
low generated EM when the model never learned to emit EOS: the answer often
appears as the leading span of an over-long generation. Diagnostics never
change the official metric keys.

The inference protocol matches training eval exactly: passages are grouped
with augment_squad.squad_passages (256-token cap, all references preserved),
each passage is written once through PassageQACollator, and answers are
decoded greedily from the written memory with the same autocast policy the
Trainer used (bf16 on cuda).

Usage:

    conda run -n gradmem-flashbob python -m analysis_tools.squad_generation_eval \\
        --checkpoint runs/.../checkpoint-2250 \\
        --output-dir reports/squad_generation_eval/gemma_gradmem_ckpt2250_squad_dev

Recompute diagnostics for an EXISTING report from its results.jsonl (no GPU,
no model load; checkpoint and max_new_tokens come from the report's own
eval_config.json):

    conda run -n gradmem-flashbob python -m analysis_tools.squad_generation_eval \\
        --amend-diagnostics \\
        --output-dir reports/squad_generation_eval/gemma_gradmem_ckpt2250_squad_dev

Outputs (a new directory under reports/, never overwritten): eval_config.json,
checkpoint_manifest.json, results.jsonl (one record per evaluated question),
and aggregate.json (overall plus single-/multi-reference breakdowns plus
diagnostics).
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics as stats
from collections import Counter
from pathlib import Path

import torch

from augment_squad import MODEL as CAP_TOKENIZER_MODEL, squad_passages
from grad_memgpt import GradMemGPT
from squad_ext import PassageQACollator, _get_rouge_scorer, build_left_padded_prefix
from squad_utils import normalize_answer

logger = logging.getLogger(__name__)


def _token_f1(pred_tokens, ref_tokens):
    """Official SQuAD token F1 between two token lists (0 on empties)."""
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_generation(generated, references, rouge_scorer):
    """Multi-reference scores for one generated answer.

    All metrics take the max over distinct references, matching the official
    SQuAD convention for EM/F1 and the best-reference convention for ROUGE-L.
    """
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

    f1s = [
        _token_f1(gen_tokens, normalize_answer(ref).split()) for ref in refs
    ]

    rouge = max(
        rouge_scorer.score(ref, generated)["rougeL"].fmeasure for ref in refs
    )
    return {
        "em": em,
        "token_f1": max(f1s),
        "rouge_l_f1": rouge,
        "n_references": len(refs),
    }


def build_eval_passages(rows, tokenizer, max_context_tokens):
    """Group raw SQuAD rows into passages, dropping contexts over the cap.

    Uses the same grouping as the training-data construction, keeping every
    reference answer of every surviving QA.
    """
    passages = list(squad_passages(rows, tokenizer, max_context_tokens))
    kept_questions = sum(len(p["qas"]) for p in passages)
    all_contexts = {row["context"] for row in rows}
    kept_contexts = {p["context"] for p in passages}
    stats_out = {
        "source_rows": len(rows),
        "source_contexts": len(all_contexts),
        "passages": len(passages),
        "questions": kept_questions,
        "dropped_questions": len(rows) - kept_questions,
        "dropped_contexts_over_cap": len(all_contexts - kept_contexts),
        "max_context_tokens": max_context_tokens,
    }
    return passages, stats_out


def flatten_qas(passages):
    """One record per QA in the exact order PassageQACollator enumerates."""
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


def move_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    return obj


def evaluate(model, tokenizer, passages, *, device, batch_size, max_new_tokens, prompt_format="raw"):
    """WRITE each passage once and greedily decode one answer per QA.

    Returns one decoded string per QA, flattened in passage order (identical
    to flatten_qas), so index i belongs to record i.
    """
    if prompt_format == "d2l_gemma":
        from d2l_data import D2LSquadCollator
        collator = D2LSquadCollator(tokenizer)
    elif prompt_format == "raw":
        collator = PassageQACollator(tokenizer)
    else:
        raise ValueError(f"Unknown prompt format: {prompt_format}")
    n_flat = sum(len(p["qas"]) for p in passages)
    generated_text = []
    model.eval()
    grad_mode = model.grad_mode
    model.grad_mode = "none"  # eval never needs a meta-graph
    try:
        for start in range(0, len(passages), batch_size):
            chunk = passages[start:start + batch_size]
            batch = move_to_device(collator(chunk), device)
            # Match the Trainer's eval policy: no grads, bf16 autocast on cuda.
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else _null_context()
            )
            with torch.no_grad(), autocast:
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
                    **({"stop_token_ids": [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]}
                       if prompt_format == "d2l_gemma" else {}),
                )
            pad_id = tokenizer.pad_token_id
            for row in generated.tolist():
                generated_text.append(tokenizer.decode(
                    [t for t in row if t != pad_id], skip_special_tokens=True,
                ).strip())
            done = len(generated_text)
            logger.info("generated %d/%d answers", done, n_flat)
    finally:
        model.grad_mode = grad_mode
    if len(generated_text) != n_flat:
        raise AssertionError(
            f"Generated {len(generated_text)} answers for {n_flat} QAs")
    return generated_text


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def aggregate(records):
    def block(items):
        return {
            "questions": len(items),
            "em": stats.fmean(r["em"] for r in items) if items else None,
            "token_f1": stats.fmean(r["token_f1"] for r in items) if items else None,
            "rouge_l_f1": stats.fmean(r["rouge_l_f1"] for r in items) if items else None,
        }

    single = [r for r in records if r["n_references"] <= 1]
    multi = [r for r in records if r["n_references"] > 1]
    return {
        "overall": block(records),
        "single_reference": block(single),
        "multi_reference": block(multi),
    }


def diagnostic_summary(records, tokenizer=None, max_new_tokens=None):
    """Stopping-failure diagnostics, kept separate from the official metrics.

    READ supervision never includes an EOS token (the tokenizer appends none
    after the answer and the collator labels answer offsets only), so greedy
    generations often carry the correct answer as their leading span and then
    run to the token cap. These keys quantify that failure mode without
    changing any official metric:
    - prefix_em: generation starts with any reference (token level)
    - truncated_token_f1: official token F1 of the generation cut to the best
      reference's length ("did it answer correctly before rambling")
    - generation_words / generation_tokens: length summaries
    - at_cap_share: retokenized generations reaching max_new_tokens
      (token keys only when a tokenizer is given)
    """
    if not records:
        raise ValueError("diagnostic_summary needs at least one record")
    prefix_hits = 0
    truncated_f1s = []
    for record in records:
        gen_tokens = normalize_answer(record["generated"]).split()
        ref_token_lists = []
        for ref in record["references"]:
            ref_tokens = normalize_answer(ref).split()
            if ref_tokens and ref_tokens not in ref_token_lists:
                ref_token_lists.append(ref_tokens)
        if any(gen_tokens[:len(ref)] == ref for ref in ref_token_lists):
            prefix_hits += 1
        if ref_token_lists:
            best = max(ref_token_lists, key=len)
            truncated_f1s.append(_token_f1(gen_tokens[:len(best)], best))
        else:
            truncated_f1s.append(0.0)

    word_counts = [len(r["generated"].split()) for r in records]
    summary = {
        "questions": len(records),
        "prefix_em": prefix_hits / len(records),
        "truncated_token_f1": stats.fmean(truncated_f1s),
        "generation_words": {
            "min": min(word_counts),
            "median": stats.median(word_counts),
            "mean": round(stats.fmean(word_counts), 3),
            "max": max(word_counts),
        },
    }
    if tokenizer is not None:
        if max_new_tokens is None:
            raise ValueError("max_new_tokens is required with a tokenizer")
        token_counts = [
            len(tokenizer(r["generated"], add_special_tokens=False)["input_ids"])
            for r in records
        ]
        summary["generation_tokens"] = {
            "min": min(token_counts),
            "median": stats.median(token_counts),
            "mean": round(stats.fmean(token_counts), 3),
            "max": max(token_counts),
        }
        summary["at_cap_share"] = (
            sum(n >= max_new_tokens for n in token_counts) / len(token_counts)
        )
    return summary


def _amend_diagnostics(output):
    """Recompute the diagnostics block of an existing report (offline, no GPU).

    Reads checkpoint and max_new_tokens from the report's own eval_config.json
    and only rewrites aggregate.json; official metric keys are preserved.
    """
    config_path = output / "eval_config.json"
    results_path = output / "results.jsonl"
    aggregate_path = output / "aggregate.json"
    for path in (config_path, results_path, aggregate_path):
        if not path.exists():
            raise FileNotFoundError(f"--amend-diagnostics requires {path}")
    from transformers import AutoTokenizer
    eval_config = json.loads(config_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(eval_config["checkpoint"])
    with results_path.open() as fh:
        records = [json.loads(line) for line in fh]
    payload = json.loads(aggregate_path.read_text())
    payload["diagnostics"] = diagnostic_summary(
        records, tokenizer=tokenizer,
        max_new_tokens=eval_config["max_new_tokens"],
    )
    aggregate_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["diagnostics"], indent=2))
    logger.info("amended diagnostics in %s", aggregate_path)


def _checkpoint_manifest(checkpoint):
    checkpoint = Path(checkpoint)
    manifest = {
        "path": str(checkpoint),
        "files": [
            {"name": p.name, "bytes": p.stat().st_size}
            for p in sorted(checkpoint.iterdir()) if p.is_file()
        ],
    }
    state_path = checkpoint / "trainer_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        manifest["trainer_state"] = {
            "global_step": state.get("global_step"),
            "best_metric": state.get("best_metric"),
            "best_model_checkpoint": state.get("best_model_checkpoint"),
        }
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None,
                        help="Trainer checkpoint directory (config.json + weights); "
                             "required unless --amend-diagnostics is given")
    parser.add_argument("--prompt-format", choices=("raw", "d2l_gemma"), default="raw",
                        help="Use d2l_gemma for D2L-trained memories; raw preserves prior evaluations")
    parser.add_argument("--data-path", default="./data/squad")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-dir", required=True,
                        help="New directory under reports/ (never overwritten)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Passages per WRITE/generation batch")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-context-tokens", type=int, default=256,
                        help="Passage cap, matching training-data construction")
    parser.add_argument("--limit-passages", type=int, default=None,
                        help="Evaluate only the first N passages (smoke runs)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--note", default=None,
                        help="Free-form provenance note recorded in eval_config.json")
    parser.add_argument("--amend-diagnostics", action="store_true",
                        help="Recompute the diagnostics block of an existing "
                             "report's aggregate.json from its results.jsonl "
                             "(offline; needs no --checkpoint)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = Path(args.output_dir)
    if args.amend_diagnostics:
        _amend_diagnostics(output)
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --amend-diagnostics is given")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing report dir: {output}")
    if args.limit_passages is not None and args.limit_passages < 1:
        raise ValueError("--limit-passages must be positive")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("--batch-size and --max-new-tokens must be positive")

    import datasets
    import transformers
    from transformers import AutoTokenizer

    transformers.set_seed(args.seed)
    device = torch.device(args.device)

    checkpoint = Path(args.checkpoint)
    if not (checkpoint / "config.json").exists():
        raise FileNotFoundError(f"No config.json in checkpoint: {checkpoint}")

    # Group dev rows exactly like the training data was built (all refs kept).
    cap_tokenizer = AutoTokenizer.from_pretrained(CAP_TOKENIZER_MODEL)
    rows = list(datasets.load_from_disk(args.data_path)[args.split])
    passages, data_stats = build_eval_passages(
        rows, cap_tokenizer, args.max_context_tokens)
    if args.limit_passages is not None:
        passages = passages[:args.limit_passages]
    records = flatten_qas(passages)
    logger.info("data: %s", data_stats)
    logger.info("evaluating %d passages / %d questions",
                len(passages), len(records))

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token_id is None:
        raise ValueError("Evaluation tokenizer has no pad token")
    model = GradMemGPT.from_pretrained(checkpoint)
    model.read_model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    generated = evaluate(
        model, tokenizer, passages, device=device,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
        prompt_format=args.prompt_format,
    )
    del model

    rouge_scorer = _get_rouge_scorer()
    for record, text in zip(records, generated):
        record["generated"] = text
        record.update(score_generation(text, record["references"], rouge_scorer))

    aggregates = aggregate(records)
    aggregates["diagnostics"] = diagnostic_summary(
        records, tokenizer=tokenizer, max_new_tokens=args.max_new_tokens)
    output.mkdir(parents=True, exist_ok=True)
    (output / "eval_config.json").write_text(json.dumps({
        **vars(args),
        "data": data_stats,
        "evaluated_passages": len(passages),
        "evaluated_questions": len(records),
        "autocast": "bfloat16" if device.type == "cuda" else None,
        "cap_tokenizer": CAP_TOKENIZER_MODEL,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }, indent=2, default=str))
    (output / "checkpoint_manifest.json").write_text(
        json.dumps(_checkpoint_manifest(checkpoint), indent=2))
    with (output / "results.jsonl").open("w") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    (output / "aggregate.json").write_text(
        json.dumps({**aggregates, "data": data_stats}, indent=2))
    print(json.dumps(aggregates, indent=2))
    logger.info("wrote report to %s", output)


if __name__ == "__main__":
    main()
