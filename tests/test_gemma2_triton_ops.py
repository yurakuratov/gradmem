"""Numerical parity tests (forward, 1st-order bwd, 2nd-order bwd) for Gemma-2 Triton ops."""
import pytest
import torch
import torch.nn.functional as F

from triton_kernels.gemma2_ops import (
    fused_gemma2_geglu,
    fused_gemma2_rmsnorm,
    chunked_lm_head_ce,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_geglu(gate, up):
    return F.gelu(gate.float(), approximate="tanh").to(gate.dtype) * up


def _ref_rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * (1.0 + w.float())).to(x.dtype)


def _ref_lm_head_ce(h, w, y, softcap=None):
    logits = F.linear(h.reshape(-1, h.shape[-1]), w).float()
    if softcap is not None and softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return F.cross_entropy(logits, y.reshape(-1), ignore_index=-100).to(h.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_geglu_fwd_1st_2nd_order(dtype):
    torch.manual_seed(0)
    B, L, D = 2, 32, 256
    gate = torch.randn(B, L, D, device="cuda", dtype=dtype)
    up = torch.randn(B, L, D, device="cuda", dtype=dtype)
    w_outer = torch.randn(B, L, D, device="cuda", dtype=dtype)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2

    # Reference
    g_ref = gate.clone().requires_grad_(True)
    u_ref = up.clone().requires_grad_(True)
    y_ref = _ref_geglu(g_ref, u_ref)
    dg_ref, du_ref = torch.autograd.grad((y_ref * w_outer).sum(), (g_ref, u_ref), create_graph=True)
    outer_ref = (dg_ref.pow(2).sum() + du_ref.pow(2).sum())
    ddg_ref, ddu_ref = torch.autograd.grad(outer_ref, (g_ref, u_ref))

    # Fused Triton
    g_tr = gate.clone().requires_grad_(True)
    u_tr = up.clone().requires_grad_(True)
    y_tr = fused_gemma2_geglu(g_tr, u_tr)
    dg_tr, du_tr = torch.autograd.grad((y_tr * w_outer).sum(), (g_tr, u_tr), create_graph=True)
    outer_tr = (dg_tr.pow(2).sum() + du_tr.pow(2).sum())
    ddg_tr, ddu_tr = torch.autograd.grad(outer_tr, (g_tr, u_tr))

    torch.testing.assert_close(y_tr, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dg_tr, dg_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(du_tr, du_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ddg_tr, ddg_ref, atol=atol * 5, rtol=rtol * 5)
    torch.testing.assert_close(ddu_tr, ddu_ref, atol=atol * 5, rtol=rtol * 5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_requires_grad", [False, True])
def test_fused_rmsnorm_fwd_1st_2nd_order(dtype, w_requires_grad):
    torch.manual_seed(1)
    B, L, D = 2, 16, 2304
    x = torch.randn(B, L, D, device="cuda", dtype=dtype)
    w = torch.randn(D, device="cuda", dtype=dtype) * 0.1
    w_outer = torch.randn(B, L, D, device="cuda", dtype=dtype)

    atol = 1e-4 if dtype == torch.float32 else 3e-2
    rtol = 1e-4 if dtype == torch.float32 else 3e-2

    # Reference
    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(w_requires_grad)
    y_ref = _ref_rmsnorm(x_ref, w_ref)
    if w_requires_grad:
        dx_ref, dw_ref = torch.autograd.grad((y_ref * w_outer).sum(), (x_ref, w_ref), create_graph=True)
        outer_ref = dx_ref.pow(2).sum() + dw_ref.pow(2).sum()
        ddx_ref, ddw_ref = torch.autograd.grad(outer_ref, (x_ref, w_ref))
    else:
        (dx_ref,) = torch.autograd.grad((y_ref * w_outer).sum(), (x_ref,), create_graph=True)
        outer_ref = dx_ref.pow(2).sum()
        (ddx_ref,) = torch.autograd.grad(outer_ref, (x_ref,))

    # Fused Triton
    x_tr = x.clone().requires_grad_(True)
    w_tr = w.clone().requires_grad_(w_requires_grad)
    y_tr = fused_gemma2_rmsnorm(x_tr, w_tr)
    if w_requires_grad:
        dx_tr, dw_tr = torch.autograd.grad((y_tr * w_outer).sum(), (x_tr, w_tr), create_graph=True)
        outer_tr = dx_tr.pow(2).sum() + dw_tr.pow(2).sum()
        ddx_tr, ddw_tr = torch.autograd.grad(outer_tr, (x_tr, w_tr))
    else:
        (dx_tr,) = torch.autograd.grad((y_tr * w_outer).sum(), (x_tr,), create_graph=True)
        outer_tr = dx_tr.pow(2).sum()
        (ddx_tr,) = torch.autograd.grad(outer_tr, (x_tr,))

    torch.testing.assert_close(y_tr, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_tr, dx_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ddx_tr, ddx_ref, atol=atol * 5, rtol=rtol * 5)
    if w_requires_grad:
        torch.testing.assert_close(dw_tr, dw_ref, atol=atol * 5, rtol=rtol * 5)
        torch.testing.assert_close(ddw_tr, ddw_ref, atol=atol * 10, rtol=rtol * 10)


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("create_graph", [False, True])
def test_chunked_lm_head_ce(softcap, create_graph):
    torch.manual_seed(2)
    B, L, H, V = 2, 64, 128, 1024
    h = torch.randn(B, L, H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.05
    y = torch.randint(0, V, (B, L), device="cuda")
    y[0, :5] = -100

    h_ref = h.clone().requires_grad_(True)
    loss_ref = _ref_lm_head_ce(h_ref, w, y, softcap=softcap)
    (dh_ref,) = torch.autograd.grad(loss_ref, (h_ref,), create_graph=create_graph)

    h_tr = h.clone().requires_grad_(True)
    loss_tr = chunked_lm_head_ce(h_tr, w, y, softcap=softcap, chunk_size=32, create_graph=create_graph)
    (dh_tr,) = torch.autograd.grad(loss_tr, (h_tr,), create_graph=create_graph)

    torch.testing.assert_close(loss_tr, loss_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dh_tr, dh_ref, atol=2e-2, rtol=2e-2)

    if create_graph:
        (ddh_ref,) = torch.autograd.grad(dh_ref.pow(2).sum(), (h_ref,))
        (ddh_tr,) = torch.autograd.grad(dh_tr.pow(2).sum(), (h_tr,))
        torch.testing.assert_close(ddh_tr, ddh_ref, atol=5e-2, rtol=5e-2)
