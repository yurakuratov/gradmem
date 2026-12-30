"""Zero-shot QR-SVD compression probe on rank-64 EnergyGradMem (100 SQuAD val Qs)."""
import argparse
import glob
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from datasets import load_from_disk
from rouge_score.rouge_scorer import RougeScorer
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

from benchmark_eval import build_passages, score_answer
from d2l_data import D2LSquadCollator
from grad_memgpt import GradMemGPT, GradMemGPTConfig
from squad_ext import build_left_padded_prefix
from squad_utils import answer_end_token_id


def qr_svd_factors(A: torch.Tensor, B: torch.Tensor):
    """Exact thin QR-SVD of A @ B where A: (d, r), B: (r, d) in float32.
    Returns Q_A (d, r), U (r, r), S (r,), Vh (r, r), Q_B (d, r)."""
    A32 = A.float()
    B32 = B.float()
    Q_A, R_A = torch.linalg.qr(A32, mode="reduced")
    Q_B, R_B = torch.linalg.qr(B32.transpose(-2, -1), mode="reduced")
    M = R_A @ R_B.transpose(-2, -1)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return Q_A, U, S, Vh, Q_B


def truncate_from_qr_svd(Q_A, U, S, Vh, Q_B, k: int, dtype):
    s_sqrt = S[:k].clamp_min(0).sqrt()
    A_k = (Q_A @ U[:, :k]) * s_sqrt.unsqueeze(0)
    B_k = s_sqrt.unsqueeze(1) * (Vh[:k, :] @ Q_B.transpose(-2, -1))
    return A_k.to(dtype), B_k.to(dtype)


def compress_memory_state(memory_state, model, mode: str, k: int):
    """Return a compressed memory_state dict without mutating the original."""
    if mode == "full_r64":
        return memory_state
    new_lora = {}
    for slot_id, (A_b, B_b) in memory_state["lora_mem"].items():
        # A_b: (1, d, r), B_b: (1, r, d)
        A = A_b[0]
        B = B_b[0]
        param_key = model._lora_mem_param_key(slot_id)
        A0 = model.lora_mem_A0[param_key].to(device=A.device, dtype=A.dtype)
        B0 = model.lora_mem_B0[param_key].to(device=B.device, dtype=B.dtype)
        if mode == "zero_delta":
            new_lora[slot_id] = (A0.unsqueeze(0), B0.unsqueeze(0))
        elif mode == "full_svd":
            Q_A, U, S, Vh, Q_B = qr_svd_factors(A, B)
            A_k, B_k = truncate_from_qr_svd(Q_A, U, S, Vh, Q_B, k, A.dtype)
            new_lora[slot_id] = (A_k.unsqueeze(0), B_k.unsqueeze(0))
        elif mode == "delta_svd":
            # Delta W = A @ B - A0 @ B0 = [A, -A0] @ [B; B0]
            A_cat = torch.cat([A, -A0], dim=-1)
            B_cat = torch.cat([B, B0], dim=-2)
            Q_A, U, S, Vh, Q_B = qr_svd_factors(A_cat, B_cat)
            Ad_k, Bd_k = truncate_from_qr_svd(Q_A, U, S, Vh, Q_B, k, A.dtype)
            # Recombine static shared M0 + rank-k document delta
            A_out = torch.cat([A0, Ad_k], dim=-1)
            B_out = torch.cat([B0, Bd_k], dim=-2)
            new_lora[slot_id] = (A_out.unsqueeze(0), B_out.unsqueeze(0))
        else:
            raise ValueError(mode)
    return {"lora_mem": new_lora}


def collect_spectrum(memory_state, model, ranks):
    full_e = {k: [] for k in ranks}
    delta_e = {k: [] for k in ranks}
    for slot_id, (A_b, B_b) in memory_state["lora_mem"].items():
        A, B = A_b[0], B_b[0]
        param_key = model._lora_mem_param_key(slot_id)
        A0 = model.lora_mem_A0[param_key].to(device=A.device, dtype=A.dtype)
        B0 = model.lora_mem_B0[param_key].to(device=B.device, dtype=B.dtype)

        _, _, S_full, _, _ = qr_svd_factors(A, B)
        e_full = S_full.pow(2)
        tot_full = e_full.sum().clamp_min(1e-12)
        for k in ranks:
            full_e[k].append(float(e_full[:k].sum() / tot_full))

        A_cat = torch.cat([A, -A0], dim=-1)
        B_cat = torch.cat([B, B0], dim=-2)
        _, _, S_d, _, _ = qr_svd_factors(A_cat, B_cat)
        e_d = S_d.pow(2)
        tot_d = e_d.sum().clamp_min(1e-12)
        for k in ranks:
            delta_e[k].append(float(e_d[:k].sum() / tot_d))
    return full_e, delta_e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--data_root", default="./data")
    ap.add_argument("--max_questions", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
    else:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "checkpoint-*")),
                       key=lambda p: int(p.rsplit("-", 1)[-1]))
        assert ckpts, f"No checkpoints found in {args.run_dir}"
        ckpt_dir = Path(ckpts[-1])
    print(f"Loading checkpoint: {ckpt_dir}", flush=True)

    config = GradMemGPTConfig.from_pretrained(str(ckpt_dir), local_files_only=True)
    if isinstance(config.base_config, dict):
        base = dict(config.base_config)
        config.base_config = AutoConfig.for_model(base.pop("model_type"), **base)
    config.attn_implementation = "eager"  # fast & safe for inference-only K=2
    config.random_memory_init = False  # SR004 r64 trained with learnable fixed M0 (lora_mem_A0/B0)
    adapters_path = ckpt_dir / "adapters.safetensors"
    if adapters_path.exists():
        config.pretrained_model = "google/gemma-2-2b-it"
        model = GradMemGPT(config).to(dtype=torch.bfloat16)
        state = load_file(str(adapters_path), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded compact adapters ({len(state)} keys): missing={len(missing)} (frozen base), unexpected={len(unexpected)}", flush=True)
        assert len(unexpected) == 0, f"Unexpected adapter keys: {unexpected[:10]}"
    else:
        model = GradMemGPT(config).to(dtype=torch.bfloat16)
        weights_path = ckpt_dir / "model.safetensors"
        state = load_file(str(weights_path), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded full state_dict: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.to("cuda").eval()
    model.grad_mode = "none"

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b-it", padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
        tid = getattr(tokenizer, name)
        if tid is not None:
            setattr(model.config, name, tid)
            setattr(model.read_model.config, name, tid)
            if model.generation_config is not None:
                setattr(model.generation_config, name, tid)

    ds = load_from_disk(str(Path(args.data_root) / "squad"))
    all_passages = build_passages(ds["validation"], "squad")
    selected_passages = []
    q_count = 0
    for p in all_passages:
        if q_count >= args.max_questions:
            break
        take = min(len(p["qas"]), args.max_questions - q_count)
        selected_passages.append({**p, "qas": p["qas"][:take]})
        q_count += take
    print(f"Selected {q_count} SQuAD questions across {len(selected_passages)} passages.", flush=True)

    collator = D2LSquadCollator(tokenizer)
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    stop_ids = list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None})
    device = torch.device("cuda")

    def move(batch):
        return {k: move(v) for k, v in batch.items()} if isinstance(batch, dict) else batch.to(device)

    ranks = [1, 2, 4, 8, 16, 32, 64]
    configs = [("full_r64", 64), ("zero_delta", 0)]
    for k in [32, 16, 8, 4, 2, 1]:
        configs.append(("full_svd", k))
    for k in [32, 16, 8, 4, 2, 1]:
        configs.append(("delta_svd", k))

    results = {c: {"em": 0.0, "rouge": 0.0, "bow": 0.0, "tok": 0.0, "n": 0} for c in configs}
    spec_full = {k: [] for k in ranks}
    spec_delta = {k: [] for k in ranks}

    t0 = time.perf_counter()
    for p_idx, passage in enumerate(selected_passages):
        first = move(collator([{**passage, "qas": passage["qas"][:1]}]))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**first, return_mem=True)
        mem_full = out["memory_state"]
        ctx = first["input_ids"]["context_input_ids"]
        del out, first

        fe, de = collect_spectrum(mem_full, model, ranks)
        for k in ranks:
            spec_full[k].extend(fe[k])
            spec_delta[k].extend(de[k])

        for mode, k in configs:
            mem_c = compress_memory_state(mem_full, model, mode, k)
            for start in range(0, len(passage["qas"]), args.batch_size):
                questions = passage["qas"][start:start + args.batch_size]
                batch = move(collator([{**passage, "qas": questions}]))
                prefix, mask = build_left_padded_prefix(
                    batch["input_ids"]["query_input_ids"], batch["labels"], tokenizer.pad_token_id
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answers = model.greedy_generate_answers(
                        mem_c, ctx, prefix, mask,
                        query_passage_indices=batch["input_ids"]["query_passage_indices"],
                        max_new_tokens=args.max_new_tokens, stop_token_ids=stop_ids,
                    )
                for qa, tokens in zip(questions, answers.tolist()):
                    ans = []
                    for tok in tokens:
                        if tok == tokenizer.pad_token_id or tok in stop_ids:
                            break
                        ans.append(tok)
                    gen = tokenizer.decode(ans, skip_special_tokens=True).strip()
                    sc = score_answer(gen, qa["answers"]["text"], scorer)
                    r = results[(mode, k)]
                    r["em"] += sc["exact_match"]
                    r["rouge"] += sc["rouge_l_f1"]
                    r["bow"] += sc["d2l_bow_f1"]
                    r["tok"] += len(ans)
                    r["n"] += 1
        if (p_idx + 1) % 5 == 0 or (p_idx + 1) == len(selected_passages):
            print(f"Processed {p_idx+1}/{len(selected_passages)} passages ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n=== FROBENIUS ENERGY RETAINED (mean across layers & passages) ===")
    print("| Rank k | Full W_K energy % | Delta (W_K - W_0) energy % |")
    print("|---:|---:|---:|")
    for k in ranks:
        mf = 100.0 * sum(spec_full[k]) / len(spec_full[k])
        md = 100.0 * sum(spec_delta[k]) / len(spec_delta[k])
        print(f"| {k} | {mf:.2f}% | {md:.2f}% |")

    print(f"\n=== SQUAD {q_count}-QUESTION QR-SVD COMPRESSION RESULTS ({ckpt_dir.name}) ===")
    print("| Mode | Rank k | EM | ROUGE-L | D2L BoW F1 | Avg Tokens |")
    print("|---|---:|---:|---:|---:|---:|")
    summary = {}
    for mode, k in configs:
        r = results[(mode, k)]
        n = max(r["n"], 1)
        em, rg, bw, tk = r["em"] / n, r["rouge"] / n, r["bow"] / n, r["tok"] / n
        print(f"| {mode} | {k} | {em*100:.2f}% | {rg:.4f} | {bw:.4f} | {tk:.2f} |")
        summary[f"{mode}_k{k}"] = {"em": em, "rouge_l": rg, "bow_f1": bw, "avg_tok": tk}
    print("QR_SVD_SUMMARY_JSON", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
