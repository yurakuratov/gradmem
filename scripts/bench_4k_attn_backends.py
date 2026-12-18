"""Benchmark attention backends for Gemma-2-2B-IT GradMemGPT at 4096-token context (bs=1, bf16, grad_mode=second)."""
import gc
import time
import traceback
import torch


def bench_flashbob_kernel_d256():
    print("\n=== Standalone FlashBoB Kernel Test (B=1, Hq=8, Hkv=4, L=4096, D=256, bf16, causal) ===", flush=True)
    try:
        from attn_double_bwd.flashbob import sdpa_bob
    except Exception as e:
        print(f"SKIP: could not import sdpa_bob: {e}", flush=True)
        return

    device = "cuda"
    for L in (512, 4096):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            q = torch.randn(1, 8, L, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 4, L, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 4, L, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
            # Warmup (triggers one-time Triton JIT/autotune)
            out = sdpa_bob(q, k, v, is_causal=True)
            g1 = torch.autograd.grad(out.sum(), (q, k, v), create_graph=True)
            sum(g.float().pow(2).sum() for g in g1).backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # Timed steady-state iterations
            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                q.grad = k.grad = v.grad = None
                out = sdpa_bob(q, k, v, is_causal=True)
                g1 = torch.autograd.grad(out.sum(), (q, k, v), create_graph=True)
                sum(g.float().pow(2).sum() for g in g1).backward()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000 / iters
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"  L={L:4d}: OK | steady={dt:7.2f} ms | peak_vram={peak:5.2f} GB", flush=True)
        except Exception as e:
            print(f"  L={L:4d}: FAIL | {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()


def bench_model(attn_impl: str, grad_ckpt: bool, ctx_len: int = 4096, query_len: int = 128, steps: int = 2):
    from grad_memgpt import GradMemGPT, GradMemGPTConfig

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = GradMemGPTConfig(
        pretrained_model="google/gemma-2-2b-it",
        memory_backend="lora",
        lora_mem_r=8,
        lora_mem_alpha=16.0,
        lora_mem_placement="between_layers",
        K=1,
        lr=0.4,
        inner_clip_norm=1.0,
        freeze_backbone=True,
        grad_mode="second",
        write_objective="energy",
        use_gradient_checkpointing=grad_ckpt,
        attn_implementation=attn_impl,
    )
    model = GradMemGPT(cfg).to(device="cuda", dtype=torch.bfloat16)
    model.train()

    vocab = model.write_model.config.vocab_size
    ctx_ids = torch.randint(10, vocab - 10, (1, ctx_len), device="cuda")
    q_ids = torch.randint(10, vocab - 10, (1, query_len), device="cuda")
    labels = q_ids.clone()
    labels[:, : query_len - 32] = -100

    batch = {
        "input_ids": {
            "context_input_ids": ctx_ids,
            "query_input_ids": q_ids,
            "query_passage_indices": torch.tensor([0], device="cuda"),
        },
        "labels": labels,
    }

    times = []
    for i in range(steps + 1):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(**batch)
        out["loss"].backward()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        if i > 0:
            times.append(dt)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    mean_ms = sum(times) / len(times)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return mean_ms, peak_gb


def main():
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}", flush=True)
    bench_flashbob_kernel_d256()

    print("\n=== Full GradMemGPT Gemma-2-2B-IT Benchmark (L=4096, bs=1, bf16, K=1, grad_mode=second) ===", flush=True)
    results = []
    for attn_impl in ("flashbob", "hvp_semi_manual"):
        for grad_ckpt in (False,):
            tag = f"{attn_impl:15s} | ckpt={str(grad_ckpt):5s}"
            try:
                mean_ms, peak_gb = bench_model(attn_impl, grad_ckpt)
                print(f"  {tag} -> OK   | {mean_ms:8.1f} ms/step | peak={peak_gb:5.2f} GB", flush=True)
                results.append((attn_impl, grad_ckpt, "OK", mean_ms, peak_gb))
            except Exception as e:
                print(f"  {tag} -> FAIL | {type(e).__name__}: {str(e).splitlines()[0]}", flush=True)
                results.append((attn_impl, grad_ckpt, f"FAIL: {type(e).__name__}", None, None))
                gc.collect()
                torch.cuda.empty_cache()

    print("\n=== Summary ===", flush=True)
    for r in results:
        print(" ", r, flush=True)


if __name__ == "__main__":
    main()
