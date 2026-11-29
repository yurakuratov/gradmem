"""Local-task self-distillation on squad_ext: per-context fast adaptation of a
frozen Llama-3.2-1B-Instruct, without giving the adapted model the context.

For each passage (context):
  1. Split its questions 80% train / 20% eval (seeded, per context).
  2. Teacher = the frozen base model on `context + query + target`; keep its
     logits on the target tokens (detached).
  3. Student = a fresh, context-specific adapter applied to the frozen base
     model, fed only `query + target` (no context). Two student types:
       --method lora   : LoRA r/alpha on all linear blocks (default r16 a32)
       --method prefix : `prefix_len` trainable soft embeddings prepended to
                         the query/target embeddings (init randn * 0.02, as in
                         GradMemGPT's InputPrefixMemoryBackend)
  4. Loss: mean per-token forward KL(teacher || student) over the target
     tokens, full vocabulary. The student therefore learns to reproduce the
     context-conditioned target distribution without seeing the context.
  5. Eval on the 20% holdout questions of that context: greedy generation
     exact match (SQuAD-style normalization) and teacher-forced answer-token
     accuracy. Reference metrics: base model without context (lower bound)
     and base model with context (teacher, upper bound).

One fresh adapter / prefix per context; the base model is never updated.
"""
import contextlib
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import datasets
import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

logger = logging.getLogger(__name__)


@dataclass
class ExperimentArgs:
    add_eos: bool = field(default=True, kw_only=True, metadata={"help": "Append and supervise answer EOS tokens."})
    exp_path: str = field()
    method: str = field(default="lora")  # "lora" | "prefix"
    data_path: str = field(default="./data/squad_ext")
    pretrained_model: str = field(default="unsloth/Llama-3.2-1B-Instruct")
    num_contexts: int = field(default=100)
    train_frac: float = field(default=0.8)
    split_seed: int = field(default=142)  # per-context rng seed = split_seed + context_idx
    # Group questions by normalized answer and assign whole answer-groups to the
    # eval split, so no held-out answer string appears in this context's train pairs.
    disjoint_answers: bool = field(default=False)
    seed: int = field(default=142)  # model/adapter init seed
    # LoRA
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.0)
    lora_target_modules: Optional[str] = field(default=None)  # None -> "all-linear"
    # Prefix
    prefix_len: int = field(default=32)
    # Optimization (full-batch over the context's train questions)
    steps: int = field(default=200)
    lr_lora: float = field(default=1e-3)
    lr_prefix: float = field(default=1e-3)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)
    # Distillation / eval
    max_new_tokens: int = field(default=32)


def validate_args(args):
    if args.method not in ("lora", "prefix"):
        raise ValueError("method must be 'lora' or 'prefix'")
    if args.num_contexts <= 0 or args.steps <= 0:
        raise ValueError("num_contexts and steps must be positive")
    if not 0.0 < args.train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    if args.method == "lora" and args.lora_r <= 0:
        raise ValueError("lora_r must be positive")
    if args.method == "prefix" and args.prefix_len <= 0:
        raise ValueError("prefix_len must be positive")
    if args.method == "lora" and args.lr_lora <= 0.0:
        raise ValueError("lr_lora must be positive")
    if args.method == "prefix" and args.lr_prefix <= 0.0:
        raise ValueError("lr_prefix must be positive")


from squad_ext import normalize_answer


def qa_rows(passage):
    rows = []
    for qa in passage["qas"]:
        answer = qa["answers"]["text"][0].strip()
        if not answer:
            raise ValueError(f"Empty target: {qa['id']}")
        rows.append({
            "query": f"Question: {qa['question'].strip()}\nAnswer: ",
            "target": answer,
            "qa_id": qa["id"],
        })
    return rows


def encode_rows(tokenizer, texts, target_spans, device, add_eos=True):
    """Tokenize right-padded batch on `device`; return ids, attention mask, and
    a 0/1 mask over target tokens found by offset mapping (same logic as
    collate_fn)."""
    from squad_utils import tokenize_answer_sequences
    enc = tokenize_answer_sequences(tokenizer, texts, add_eos=add_eos, return_tensors="pt", padding=True, add_special_tokens=True,
                    return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    attn_mask = enc["attention_mask"].to(dtype=torch.long)
    target_mask = torch.zeros_like(ids)
    for i, (span_st, span_end) in enumerate(target_spans):
        in_target = False
        for j in range(offsets.shape[1] - 1, -1, -1):
            st, end = offsets[i][j].tolist()
            if st < span_end and end > span_st:
                target_mask[i, j] = 1
                in_target = True
            elif in_target:
                break
    target_mask |= enc["eos_mask"].long()
    return ids.to(device, dtype=torch.long), attn_mask.to(device), target_mask.to(device)


def target_positions(target_mask):
    """Per row: 1-based-free positions p (token index) whose logits come from
    p-1 (the token before them predicts them)."""
    return [target_mask[i].nonzero(as_tuple=False).flatten().tolist()
            for i in range(target_mask.shape[0])]


def forward_target_logits(model, ids, attn_mask, t_pos_lists, shift=0):
    """Frozen forward on a full batch; gather logits at (p-1+shift) for target
    positions p of each row (p indexes the token ids, not the prefixed
    embedding sequence), truncated to the shortest row. Returns
    (logits (B, T, V) float32, target_token_ids (B, T), n)."""
    logits = model(input_ids=ids, attention_mask=attn_mask).logits
    n = min(len(p) for p in t_pos_lists)
    gathered, token_ids = [], []
    for i, p in enumerate(t_pos_lists):
        idx = torch.tensor([q - 1 + shift for q in p[:n]], device=logits.device)
        gathered.append(logits[i].index_select(0, idx))
        token_ids.append(ids[i, torch.tensor([q for q in p[:n]], device=ids.device)])
    return torch.stack(gathered).float(), torch.stack(token_ids), n


def kl_loss(student_logits, teacher_probs):
    """student_logits (B,T,V) raw float32; teacher_probs (B,T,V) float32 detached.
    Per-token forward KL(teacher||student), mean over tokens and rows."""
    student_logp = torch.log_softmax(student_logits, dim=-1)
    kl = (teacher_probs * (teacher_probs.clamp_min(1e-12).log() - student_logp)).sum(-1)
    return kl.mean()


def answer_token_metrics(logits, ids, t_pos_lists, shift=0):
    """Teacher-forced argmax accuracy + exact token match on target tokens.
    logits index (p-1+shift) predicts token ids at position p (shift applies
    only to the logits, e.g. prefix memory length)."""
    n_correct, n_total, n_exact = 0, 0, 0
    for i, p in enumerate(t_pos_lists):
        if not p:
            continue
        idx = torch.tensor([q - 1 + shift for q in p], device=logits.device)
        pred = logits[i].index_select(0, idx).argmax(dim=-1)
        gold = ids[i, torch.tensor([q for q in p], device=ids.device)]
        n_correct += (pred == gold).sum().item()
        n_total += gold.numel()
        n_exact += int((pred == gold).all().item())
    return n_correct, n_total, n_exact


@torch.no_grad()
def greedy_generate(model, tokenizer, prompt_text, prefix_param=None, max_new_tokens=32):
    """Greedy decode from `prompt_text`; returns only the generated text."""
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True).to(model.device)
    if prefix_param is None:
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        new_ids = out[0, enc["input_ids"].shape[1]:]
    else:
        embeds = model.get_input_embeddings()(enc["input_ids"])
        prefix = prefix_param.to(embeds.dtype).unsqueeze(0).expand(embeds.shape[0], -1, -1)
        x = torch.cat([prefix, embeds], dim=1)
        attn = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        out = model.generate(inputs_embeds=x, attention_mask=attn, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
        # transformers returns only newly generated ids when no input_ids given
        new_ids = out[0]
        if new_ids.shape[0] > enc["input_ids"].shape[1]:
            new_ids = new_ids[enc["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def reset_lora_parameters(model):
    """Fresh peft-default LoRA init: kaiming-uniform A, zero B.
    Seed torch (all devices) before calling for reproducibility."""
    import torch.nn.init as init
    for name, module in model.named_modules():
        if isinstance(module, peft.tuners.lora.layer.LoraLayer):
            for adapter_name in module.lora_A:
                init.kaiming_uniform_(module.lora_A[adapter_name].weight, a=math.sqrt(5))
                init.zeros_(module.lora_B[adapter_name].weight)


def main():
    from transformers import HfArgumentParser
    (args,) = HfArgumentParser(ExperimentArgs).parse_args_into_dataclasses()
    validate_args(args)

    device = "cuda"
    transformers.set_seed(args.seed)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("args: %s", vars(args))

    output = Path(args.exp_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty experiment directory: {output}")
    output.mkdir(parents=True)

    manifest_path = Path(args.data_path) / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else \
        {"missing": "split_manifest.json"}

    with (output / "config.json").open("w") as stream:
        json.dump({
            "cli_args": vars(args), "dataset_manifest": manifest,
            "loss_reduction": "mean forward KL(teacher||student) per target token",
            "batch_unit": "all train questions of one context (full-batch)",
            "metrics": "greedy-generation SQuAD-normalized exact match; teacher-forced answer-token accuracy",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "versions": {
                "torch": torch.__version__, "transformers": transformers.__version__,
                "datasets": datasets.__version__, "peft": peft.__version__,
            },
        }, stream, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset = datasets.load_from_disk(args.data_path)
    train_passages = dataset["train"]

    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    peft_model = None
    lora_config = None
    if args.method == "lora":
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", task_type="CAUSAL_LM",
            target_modules=args.lora_target_modules or "all-linear",
        )
        peft_model = get_peft_model(model, lora_config)
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        logger.info("LoRA trainable parameters: %d", trainable)

    @contextlib.contextmanager
    def frozen_base():
        """Forward through the plain frozen base model. Required for the lora
        method: get_peft_model wraps the base in place, so a bare `model(...)`
        would silently apply the active (trained) adapter."""
        if args.method == "lora":
            with peft_model.disable_adapter():
                yield
        else:
            yield

    lr = args.lr_lora if args.method == "lora" else args.lr_prefix
    per_context, skipped = [], []
    t_start = time.time()

    n_processed = 0
    for ctx_idx in range(len(train_passages)):
        if n_processed >= args.num_contexts:
            break
        passage = train_passages[ctx_idx]
        rows = qa_rows(passage)
        if len(rows) < 2:
            skipped.append({"context_idx": ctx_idx, "reason": "fewer than 2 questions"})
            continue
        rng = random.Random(args.split_seed + ctx_idx)
        if args.disjoint_answers:
            # Assign whole answer-groups to eval so held-out answers never appear
            # in this context's train pairs (normalized exact string match).
            groups = {}
            for i, row in enumerate(rows):
                groups.setdefault(normalize_answer(row["target"]), []).append(i)
            group_keys = list(groups)
            rng.shuffle(group_keys)
            target_eval = max(1, round((1.0 - args.train_frac) * len(rows)))
            eval_idx = []
            for key in group_keys:
                if len(eval_idx) >= target_eval:
                    break
                eval_idx.extend(groups[key])
            train_idx = [i for i in range(len(rows)) if i not in set(eval_idx)]
            if not eval_idx or not train_idx:
                skipped.append({"context_idx": ctx_idx, "reason":
                                "answer-disjoint split impossible (answer groups leave one side empty)"})
                continue
            eval_rows = [rows[i] for i in eval_idx]
            train_rows = [rows[i] for i in train_idx]
            split_kind = "answer_disjoint"
            n_answer_groups = len(groups)
        else:
            order = list(range(len(rows)))
            rng.shuffle(order)
            n_eval = min(len(rows) - 1, max(1, round((1.0 - args.train_frac) * len(rows))))
            eval_rows = [rows[i] for i in order[:n_eval]]
            train_rows = [rows[i] for i in order[n_eval:]]
            split_kind = "random"
            n_answer_groups = None
        ctx_seed = args.seed + n_processed  # fresh but reproducible adapter init
        logger.info("context %d (%d/%s): %d train / %d eval questions",
                    ctx_idx, n_processed + 1, args.num_contexts, len(train_rows), len(eval_rows))

        torch.manual_seed(ctx_seed)
        prefix_param = None
        optimizer = None
        if args.method == "lora":
            torch.manual_seed(ctx_seed)  # seeds CUDA too; fresh LoRA init per context
            reset_lora_parameters(peft_model)
            trainable = [p for p in peft_model.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(trainable, lr=lr, betas=(args.adam_beta1, args.adam_beta2),
                                         eps=args.adam_epsilon)
        else:
            d_model = model.config.hidden_size
            prefix_param = torch.nn.Parameter(
                torch.randn(args.prefix_len, d_model, device=device) * 0.02)
            optimizer = torch.optim.Adam([prefix_param], lr=lr,
                                         betas=(args.adam_beta1, args.adam_beta2),
                                         eps=args.adam_epsilon)

        # ---- teacher targets on train rows --------------------------------
        train_texts = [r["query"] + r["target"] for r in train_rows]
        train_ctx_texts = [passage["context"] + r["query"] + r["target"] for r in train_rows]
        t_ids, t_attn, t_mask = encode_rows(tokenizer, train_ctx_texts,
                                            [(len(passage["context"]) + len(r["query"]),
                                              len(passage["context"]) + len(r["query"]) + len(r["target"]))
                                             for r in train_rows], device, add_eos=args.add_eos)
        t_pos = target_positions(t_mask)
        with torch.no_grad(), frozen_base():
            teacher_logits, teacher_tokens, n_tok = forward_target_logits(
                model, t_ids, t_attn, t_pos)
        teacher_probs = torch.softmax(teacher_logits, dim=-1)  # (B, T, V) fp32, detached

        # student encoding of the same rows (no context)
        s_ids, s_attn, s_mask = encode_rows(tokenizer, train_texts,
                                            [(len(r["query"]), len(r["query"]) + len(r["target"]))
                                             for r in train_rows], device, add_eos=args.add_eos)
        s_pos = target_positions(s_mask)
        shift = args.prefix_len if args.method == "prefix" else 0
        # align teacher/student target token counts; log rare tokenizer boundary mismatches
        n_tok = min(n_tok, min((len(p) for p in s_pos), default=0))
        n_mismatch = 0
        for i in range(len(train_rows)):
            gold = s_ids[i, torch.tensor(s_pos[i][:n_tok], device=s_ids.device)]
            n_mismatch += int((gold != teacher_tokens[i]).any().item())
        if n_mismatch:
            logger.warning("context %d: %d/%d train rows have teacher/student target "
                           "tokenization mismatch (compared over %d tokens)",
                           ctx_idx, n_mismatch, len(train_rows), n_tok)

        def student_target_logits():
            if args.method == "lora":
                logits = peft_model(input_ids=s_ids, attention_mask=s_attn).logits
            else:
                embeds = model.get_input_embeddings()(s_ids)
                prefix = prefix_param.to(embeds.dtype).unsqueeze(0).expand(embeds.shape[0], -1, -1)
                x = torch.cat([prefix, embeds], dim=1)
                attn = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
                logits = model(inputs_embeds=x, attention_mask=attn).logits
            gathered, _ = [], None
            for i, p in enumerate(s_pos):
                idx = torch.tensor([q - 1 + shift for q in p[:n_tok]], device=logits.device)
                gathered.append(logits[i].index_select(0, idx))
            return torch.stack(gathered).float()

        kl_before = kl_loss(student_target_logits(), teacher_probs).item()

        # ---- full-batch distillation on this context ----------------------
        loss_value = float("nan")
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = kl_loss(student_target_logits(), teacher_probs)
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
        kl_after = kl_loss(student_target_logits(), teacher_probs).item()
        logger.info("context %d: KL %.6f -> %.6f (loss last step %.6f)",
                    ctx_idx, kl_before, kl_after, loss_value)

        # ---- free the training graph before eval --------------------------
        del teacher_logits, teacher_probs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- eval on the 20% holdout --------------------------------------
        eval_texts = [r["query"] + r["target"] for r in eval_rows]
        e_ids, e_attn, e_mask = encode_rows(tokenizer, eval_texts,
                                            [(len(r["query"]), len(r["query"]) + len(r["target"]))
                                             for r in eval_rows], device, add_eos=args.add_eos)
        e_pos = target_positions(e_mask)

        def student_token_metrics():
            if args.method == "lora":
                logits = peft_model(input_ids=e_ids, attention_mask=e_attn).logits
                correct, total, exact = answer_token_metrics(logits, e_ids, e_pos)
            else:
                embeds = model.get_input_embeddings()(e_ids)
                prefix = prefix_param.to(embeds.dtype).unsqueeze(0).expand(embeds.shape[0], -1, -1)
                x = torch.cat([prefix, embeds], dim=1)
                am = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
                logits = model(inputs_embeds=x, attention_mask=am).logits
                correct, total, exact = answer_token_metrics(logits, e_ids, e_pos,
                                                             shift=args.prefix_len)
            return {"correct": correct, "total": total, "exact": exact, "n_rows": len(eval_rows)}

        ctx_len = len(passage["context"])
        withctx_ids, withctx_attn, withctx_mask = encode_rows(
            tokenizer,
            [passage["context"] + r["query"] + r["target"] for r in eval_rows],
            [(ctx_len + len(r["query"]), ctx_len + len(r["query"]) + len(r["target"]))
             for r in eval_rows], device, add_eos=args.add_eos)
        withctx_pos = target_positions(withctx_mask)

        def base_or_teacher_token_metrics(with_context):
            ids, attn, pos = (withctx_ids, withctx_attn, withctx_pos) if with_context \
                else (e_ids, e_attn, e_pos)
            with frozen_base():
                logits = model(input_ids=ids, attention_mask=attn).logits
            correct, total, exact = answer_token_metrics(logits, ids, pos)
            return {"correct": correct, "total": total, "exact": exact, "n_rows": len(eval_rows)}

        def generate_rows(student, with_context):
            em = 0
            for row in eval_rows:
                prompt = (passage["context"] + row["query"]) if with_context else row["query"]
                if student and args.method == "lora":
                    text = greedy_generate(peft_model, tokenizer, prompt,
                                           max_new_tokens=args.max_new_tokens)
                elif student and args.method == "prefix":
                    text = greedy_generate(model, tokenizer, prompt, prefix_param=prefix_param,
                                           max_new_tokens=args.max_new_tokens)
                else:
                    with frozen_base():
                        text = greedy_generate(model, tokenizer, prompt,
                                               max_new_tokens=args.max_new_tokens)
                em += int(normalize_answer(text) == normalize_answer(row["target"]))
            return em

        stud_tok = student_token_metrics()
        stud_em = generate_rows(True, False)
        base_tok = base_or_teacher_token_metrics(False)
        base_em = generate_rows(False, False)
        teach_tok = base_or_teacher_token_metrics(True)
        teach_em = generate_rows(False, True)

        record = {
            "context_idx": ctx_idx, "passage_id": passage["id"],
            "n_questions": len(rows), "n_train": len(train_rows), "n_eval": len(eval_rows),
            "split": split_kind, "n_answer_groups": n_answer_groups,
            "eval_answers_normalized": sorted({normalize_answer(r["target"]) for r in eval_rows}),
            "train_answers_normalized": sorted({normalize_answer(r["target"]) for r in train_rows}),
            "eval_qa_ids": [r["qa_id"] for r in eval_rows],
            "train_qa_ids": [r["qa_id"] for r in train_rows],
            "kl_train_before": kl_before, "kl_train_after": kl_after,
            "loss_last_step": loss_value,
            "n_target_tokens_aligned": n_tok, "n_tokenization_mismatch_rows": n_mismatch,
            "student_token": stud_tok, "student_exact_match": stud_em / len(eval_rows),
            "base_token": base_tok, "base_exact_match": base_em / len(eval_rows),
            "teacher_token": teach_tok, "teacher_exact_match": teach_em / len(eval_rows),
        }
        per_context.append(record)
        n_processed += 1

        if n_processed % 10 == 0 or n_processed == args.num_contexts:
            done = [r for r in per_context]
            summary_partial = aggregate(done)
            logger.info("progress %d/%d: student_em=%.3f base_em=%.3f teacher_em=%.3f "
                        "(wall %.1f min)",
                        n_processed, args.num_contexts, summary_partial["student_exact_match_mean"],
                        summary_partial["base_exact_match_mean"],
                        summary_partial["teacher_exact_match_mean"], (time.time() - t_start) / 60)
            with (output / "per_context.json").open("w") as stream:
                json.dump({"skipped": skipped, "contexts": done}, stream, indent=2)

    summary = aggregate(per_context)
    summary.update({
        "method": args.method, "num_contexts_requested": args.num_contexts,
        "num_contexts_trained": len(per_context), "num_contexts_skipped": len(skipped),
        "skipped": skipped, "wall_minutes": (time.time() - t_start) / 60,
    })
    with (output / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    with (output / "per_context.json").open("w") as stream:
        json.dump({"skipped": skipped, "contexts": per_context}, stream, indent=2)
    logger.info("done. summary: %s", json.dumps(summary, indent=2))


def aggregate(records):
    def rate(key, field):
        correct = sum(r[key][field] for r in records)
        total = sum(r[key]["total"] for r in records)
        return correct / total if total else float("nan")

    def em(key):
        return sum(r[key] for r in records) / len(records)

    def tok(key):
        return rate(key, "correct"), rate(key, "exact")

    out = {
        "student_exact_match_mean": em("student_exact_match"),
        "base_exact_match_mean": em("base_exact_match"),
        "teacher_exact_match_mean": em("teacher_exact_match"),
    }
    for name, key in (("student_token", "student_token"), ("base_token", "base_token"),
                      ("teacher_token", "teacher_token")):
        acc, exact = tok(key)
        out[f"{name}_accuracy_mean"] = acc
        out[f"{name}_exact_token_match_mean"] = exact
    out["n_contexts"] = len(records)
    return out


if __name__ == "__main__":
    main()
