"""Fused Triton kernels for Gemma-2 RMSNorm, GeGLU, and chunked lm_head CE.

All ops support:
  - Forward pass
  - 1st-order backward pass (for inference WRITE and outer backward)
  - 2nd-order backward pass (`create_graph=True` for MAML/GradMem meta-training)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# =============================================================================
# 1. Fused Gemma-2 GeGLU: y = gelu_tanh(gate) * up
#    Supports 1st-order and 2nd-order backward in 1 fused Triton kernel each!
# =============================================================================

@triton.jit
def _geglu_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    z = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # gelu_tanh(z) = 0.5 * z * (1 + tanh(sqrt(2/pi) * (z + 0.044715 * z^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    k = 0.044715
    inner = c * (z + k * z * z * z)
    t = tl.extra.cuda.libdevice.tanh(inner)
    a = 0.5 * z * (1.0 + t)
    y = a * u

    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _geglu_bwd_kernel(
    gate_ptr, up_ptr, grad_out_ptr, dgate_ptr, dup_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    z = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    c = 0.7978845608028654
    k = 0.044715
    z2 = z * z
    inner = c * (z + k * z * z2)
    t = tl.extra.cuda.libdevice.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * k * z2)

    a = 0.5 * z * (1.0 + t)
    da = 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner

    dz = g * u * da
    du = g * a

    tl.store(dgate_ptr + offs, dz, mask=mask)
    tl.store(dup_ptr + offs, du, mask=mask)


@triton.jit
def _geglu_double_bwd_kernel(
    gate_ptr, up_ptr, grad_out_ptr,
    gg_gate_ptr, gg_up_ptr,
    d_gate_ptr, d_up_ptr, d_grad_out_ptr,
    n_elements,
    HAS_GG_GATE: tl.constexpr,
    HAS_GG_UP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    z = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ggz = tl.load(gg_gate_ptr + offs, mask=mask, other=0.0).to(tl.float32) if HAS_GG_GATE else 0.0
    ggu = tl.load(gg_up_ptr + offs, mask=mask, other=0.0).to(tl.float32) if HAS_GG_UP else 0.0

    c = 0.7978845608028654
    k = 0.044715
    z2 = z * z
    inner = c * (z + k * z * z2)
    t = tl.extra.cuda.libdevice.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * k * z2)
    dd_inner = c * (6.0 * k * z)

    a = 0.5 * z * (1.0 + t)
    da = 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner
    # d^2 a / dz^2 = sech2 * d_inner + 0.5 * z * (-2*t*sech2*d_inner^2 + sech2*dd_inner)
    dda = sech2 * (d_inner + 0.5 * z * (dd_inner - 2.0 * t * d_inner * d_inner))

    d_g = ggz * (u * da) + ggu * a
    d_z = g * (ggz * u * dda + ggu * da)
    d_u = g * ggz * da

    tl.store(d_gate_ptr + offs, d_z, mask=mask)
    tl.store(d_up_ptr + offs, d_u, mask=mask)
    tl.store(d_grad_out_ptr + offs, d_g, mask=mask)


class _FusedGeGLUBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor):
        gate_c = gate.contiguous()
        up_c = up.contiguous()
        g_c = grad_out.contiguous()
        dgate = torch.empty_like(gate_c)
        dup = torch.empty_like(up_c)
        n = gate_c.numel()
        grid = (triton.cdiv(n, 1024),)
        _geglu_bwd_kernel[grid](gate_c, up_c, g_c, dgate, dup, n, BLOCK_SIZE=1024)
        ctx.save_for_backward(gate_c, up_c, g_c)
        return dgate, dup

    @staticmethod
    def backward(ctx, gg_gate: torch.Tensor | None, gg_up: torch.Tensor | None):
        gate_c, up_c, g_c = ctx.saved_tensors
        d_gate = torch.empty_like(gate_c)
        d_up = torch.empty_like(up_c)
        d_g = torch.empty_like(g_c)
        n = gate_c.numel()
        grid = (triton.cdiv(n, 1024),)
        has_ggz = gg_gate is not None
        has_ggu = gg_up is not None
        ggz_c = gg_gate.contiguous() if has_ggz else gate_c
        ggu_c = gg_up.contiguous() if has_ggu else up_c
        _geglu_double_bwd_kernel[grid](
            gate_c, up_c, g_c, ggz_c, ggu_c, d_gate, d_up, d_g, n,
            HAS_GG_GATE=has_ggz, HAS_GG_UP=has_ggu, BLOCK_SIZE=1024,
        )
        return d_gate, d_up, d_g


class _FusedGeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gate_c = gate.contiguous()
        up_c = up.contiguous()
        out = torch.empty_like(gate_c)
        n = gate_c.numel()
        grid = (triton.cdiv(n, 1024),)
        _geglu_fwd_kernel[grid](gate_c, up_c, out, n, BLOCK_SIZE=1024)
        ctx.save_for_backward(gate_c, up_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_c, up_c = ctx.saved_tensors
        return _FusedGeGLUBwdFn.apply(gate_c, up_c, grad_out)


def fused_gemma2_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _FusedGeGLUFn.apply(gate, up)


# =============================================================================
# 2. Fused Gemma-2 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1 + weight)
#    Supports 1st-order and 2nd-order backward in Triton!
# =============================================================================

@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr,
    stride_x, stride_y, N_COLS: tl.constexpr, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N_COLS
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * (1.0 + w)

    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    x_ptr, w_ptr, rstd_ptr, g_ptr, dx_ptr,
    stride_x, stride_g, stride_dx, N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(rstd_ptr + row).to(tl.float32)

    x_hat = x * r
    u = g * (1.0 + w)
    dot = tl.sum(u * x_hat, axis=0) / N_COLS
    dx = r * (u - x_hat * dot)

    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@triton.jit
def _rmsnorm_double_bwd_kernel(
    x_ptr, w_ptr, rstd_ptr, g_ptr, ggx_ptr,
    dx_out_ptr, dg_out_ptr,
    stride_x, N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Exact 2nd-order VJP of dx(x, w, g) w.r.t. (x, g) given ggx (upstream grad on dx)."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    ggx = tl.load(ggx_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(rstd_ptr + row).to(tl.float32)

    w_eff = 1.0 + w
    x_hat = x * r
    u = g * w_eff

    # Let c1 = mean(u * x_hat), c2 = mean(ggx * x_hat), c3 = mean(ggx * u)
    # dx = r * (u - c1 * x_hat)
    # Scalar L2 = <ggx, dx> = r * <ggx, u> - r * c1 * <ggx, x_hat>
    #           = N * r * (c3 - c1 * c2)
    c1 = tl.sum(u * x_hat, axis=0) / N_COLS
    c2 = tl.sum(ggx * x_hat, axis=0) / N_COLS
    c3 = tl.sum(ggx * u, axis=0) / N_COLS

    # dL2 / dg = w_eff * r * (ggx - c2 * x_hat)
    dg_out = w_eff * r * (ggx - c2 * x_hat)

    # dL2 / dx:
    # dr/dx = -(r^2 / N) * x_hat
    # dx_hat/dx = r * (I - (1/N) x_hat x_hat^T)
    # dL2/dr = N * (c3 - c1 * c2)  -->  contrib to dx = -(r^2) * (c3 - c1 * c2) * x_hat
    # dL2/dx_hat = -r * (c2 * u + c1 * ggx)
    # proj_x = r * (dL2/dx_hat - mean(dL2/dx_hat * x_hat) * x_hat)
    # Note: mean(dL2/dx_hat * x_hat) = -r * (c2 * c1 + c1 * c2) = -2 * r * c1 * c2
    # Total dL2/dx = -r^2 * (c2 * u + c1 * ggx) + r^2 * (3 * c1 * c2 - c3) * x_hat
    r2 = r * r
    dx_out = r2 * ((3.0 * c1 * c2 - c3) * x_hat - c2 * u - c1 * ggx)

    tl.store(dx_out_ptr + row * stride_x + cols, dx_out, mask=mask)
    tl.store(dg_out_ptr + row * stride_x + cols, dg_out, mask=mask)


class _FusedGemma2RMSNormBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, g_2d: torch.Tensor, need_dw: bool):
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        dx_2d = torch.empty_like(x_2d)
        _rmsnorm_bwd_dx_kernel[(n_rows,)](
            x_2d, w, rstd, g_2d, dx_2d,
            x_2d.stride(0), g_2d.stride(0), dx_2d.stride(0),
            N_COLS=n_cols, BLOCK_SIZE=block,
        )
        dw = None
        if need_dw:
            dw = (g_2d.float() * (x_2d.float() * rstd.unsqueeze(1))).sum(dim=0).to(w.dtype)
        ctx.save_for_backward(x_2d, w, rstd, g_2d)
        ctx.need_dw = need_dw
        return dx_2d, dw

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor | None, gg_w: torch.Tensor | None):
        x_2d, w, rstd, g_2d = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)

        dx_out = torch.zeros_like(x_2d)
        dg_out = torch.zeros_like(g_2d)
        dw_out = None

        if gg_x is not None:
            ggx_c = gg_x.contiguous()
            _rmsnorm_double_bwd_kernel[(n_rows,)](
                x_2d, w, rstd, g_2d, ggx_c,
                dx_out, dg_out,
                x_2d.stride(0), N_COLS=n_cols, BLOCK_SIZE=block,
            )
            if ctx.need_dw:
                x_hat = x_2d.float() * rstd.unsqueeze(1)
                c2 = (ggx_c.float() * x_hat).mean(dim=-1, keepdim=True)
                dw_out = (g_2d.float() * rstd.unsqueeze(1) * (ggx_c.float() - c2 * x_hat)).sum(dim=0).to(w.dtype)

        if gg_w is not None and ctx.need_dw:
            # L2_w = sum_{rows, j} gg_w[j] * g_2d[r, j] * x_hat[r, j]
            x_hat = x_2d.float() * rstd.unsqueeze(1)
            ggw_f = gg_w.float().unsqueeze(0)
            dg_out = dg_out + (ggw_f * x_hat).to(g_2d.dtype)
            u_w = g_2d.float() * ggw_f
            c_w = (u_w * x_hat).mean(dim=-1, keepdim=True)
            dx_out = dx_out + (rstd.unsqueeze(1) * (u_w - c_w * x_hat)).to(x_2d.dtype)

        return dx_out, dw_out, None, dg_out, None


class _FusedGemma2RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x_2d, w, y_2d, rstd,
            x_2d.stride(0), y_2d.stride(0),
            N_COLS=n_cols, eps=eps, BLOCK_SIZE=block,
        )
        ctx.save_for_backward(x, w, rstd)
        ctx.orig_shape = orig_shape
        ctx.need_dw = w.requires_grad
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, rstd = ctx.saved_tensors
        x_2d = x.contiguous().view(-1, ctx.orig_shape[-1])
        g_2d = grad_out.contiguous().view(-1, ctx.orig_shape[-1])
        dx_2d, dw = _FusedGemma2RMSNormBwdFn.apply(x_2d, w, rstd, g_2d, ctx.need_dw)
        return dx_2d.view(ctx.orig_shape), dw, None


def fused_gemma2_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _FusedGemma2RMSNormFn.apply(x, weight, eps)


# =============================================================================
# 3. Chunked lm_head + Softcap + Cross-Entropy
#    Eliminates [B, L, 256k] logits materialization!
# =============================================================================

class _ChunkedLMHeadCE1stOrder(torch.autograd.Function):
    """Memory-efficient 1st-order chunked lm_head + optional softcap + CE."""
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,   # [N, H]
        weight: torch.Tensor,   # [V, H]
        labels: torch.Tensor,   # [N]
        softcap: float,
        chunk_size: int,
    ):
        N, H = hidden.shape
        valid_mask = labels != -100
        n_valid = valid_mask.sum().clamp_min(1)
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        grad_hidden = torch.zeros_like(hidden) if hidden.requires_grad else None
        grad_weight = torch.zeros_like(weight) if weight.requires_grad else None

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            h_c = hidden[start:end]
            y_c = labels[start:end]
            if not (y_c != -100).any():
                continue

            logits = F.linear(h_c, weight).float()
            if softcap > 0.0:
                scaled = logits / softcap
                t = torch.tanh(scaled)
                logits_eff = softcap * t
            else:
                logits_eff = logits

            loss_c = F.cross_entropy(logits_eff, y_c, ignore_index=-100, reduction="sum")
            total_loss = total_loss + loss_c

            if grad_hidden is not None or grad_weight is not None:
                # d(loss_c)/d(logits_eff) = (softmax(logits_eff) - one_hot(y_c)) / n_valid
                probs = torch.softmax(logits_eff, dim=-1)
                valid_c = y_c != -100
                rows = torch.arange(end - start, device=hidden.device)[valid_c]
                probs[rows, y_c[valid_c]] -= 1.0
                probs[~valid_c] = 0.0
                d_logits = probs / n_valid.float()
                if softcap > 0.0:
                    d_logits = d_logits * (1.0 - t * t)
                d_logits_bf16 = d_logits.to(hidden.dtype)
                if grad_hidden is not None:
                    grad_hidden[start:end] = d_logits_bf16 @ weight
                if grad_weight is not None:
                    grad_weight.add_(d_logits_bf16.t() @ h_c)

        ctx.save_for_backward(grad_hidden, grad_weight)
        return (total_loss / n_valid.float()).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_hidden, grad_weight = ctx.saved_tensors
        gh = grad_hidden * grad_out if grad_hidden is not None else None
        gw = grad_weight * grad_out if grad_weight is not None else None
        return gh, gw, None, None, None


def chunked_lm_head_ce(
    hidden_states: torch.Tensor,  # [B, L, H] or [N, H]
    lm_head_weight: torch.Tensor, # [V, H]
    labels: torch.Tensor,         # [B, L] or [N]
    softcap: float | None = None,
    chunk_size: int = 512,
    create_graph: bool = False,
) -> torch.Tensor:
    """Compute causal LM cross-entropy without materializing full [B, L, V] logits.

    For `create_graph=False` (inference WRITE / outer READ), uses a custom
    autograd.Function that computes loss and grad_hidden chunk-by-chunk in O(chunk_size * V) VRAM.
    For `create_graph=True` (2nd-order inner WRITE), uses chunked differentiable CE.
    """
    h = hidden_states.reshape(-1, hidden_states.shape[-1])
    y = labels.reshape(-1)
    sc = float(softcap) if softcap is not None else 0.0

    if not create_graph:
        return _ChunkedLMHeadCE1stOrder.apply(h, lm_head_weight, y, sc, chunk_size)

    # 2nd-order differentiable chunked path
    n_valid = (y != -100).sum().clamp_min(1).float()
    total_loss = None
    for start in range(0, h.shape[0], chunk_size):
        end = min(start + chunk_size, h.shape[0])
        y_c = y[start:end]
        if not (y_c != -100).any():
            continue
        logits = F.linear(h[start:end], lm_head_weight).float()
        if sc > 0.0:
            logits = sc * torch.tanh(logits / sc)
        loss_c = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="sum")
        total_loss = loss_c if total_loss is None else (total_loss + loss_c)
    if total_loss is None:
        return (h.sum() * 0.0)
    return (total_loss / n_valid).to(hidden_states.dtype)


class _ChunkedLMHeadTop16KL1stOrder(torch.autograd.Function):
    """Memory-efficient 1st-order chunked lm_head + optional softcap + Top-16 KL distillation."""
    @staticmethod
    def forward(
        ctx,
        h_valid: torch.Tensor,    # [N_valid, H]
        weight: torch.Tensor,     # [V, H]
        teacher_logp: torch.Tensor,  # [N_valid, 16]
        teacher_idx: torch.Tensor,   # [N_valid, 16]
        softcap: float,
        chunk_size: int,
    ):
        N, H = h_valid.shape
        if N == 0:
            ctx.save_for_backward(None, None)
            return h_valid.new_zeros(())
        total_loss = torch.zeros((), device=h_valid.device, dtype=torch.float32)
        grad_h = torch.zeros_like(h_valid) if h_valid.requires_grad else None
        grad_w = torch.zeros_like(weight) if weight.requires_grad else None
        inv_n = 1.0 / float(N)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            h_c = h_valid[start:end]
            lp_c = teacher_logp[start:end].float()
            idx_c = teacher_idx[start:end]
            pt_c = lp_c.exp()  # [c, 16]

            logits = F.linear(h_c, weight).float()
            if softcap > 0.0:
                t = torch.tanh(logits / softcap)
                logits_eff = softcap * t
            else:
                logits_eff = logits

            lse = torch.logsumexp(logits_eff, dim=-1, keepdim=True)
            selected_logq = logits_eff.gather(-1, idx_c) - lse
            total_loss = total_loss - (pt_c * selected_logq).sum()

            if grad_h is not None or grad_w is not None:
                probs = torch.softmax(logits_eff, dim=-1)
                pt_sum = pt_c.sum(dim=-1, keepdim=True)
                d_logits = probs * pt_sum
                d_logits.scatter_add_(-1, idx_c, -pt_c)
                d_logits.mul_(inv_n)
                if softcap > 0.0:
                    d_logits.mul_(1.0 - t * t)
                d_logits_dt = d_logits.to(h_valid.dtype)
                if grad_h is not None:
                    grad_h[start:end] = d_logits_dt @ weight
                if grad_w is not None:
                    grad_w.add_(d_logits_dt.t() @ h_c)

        ctx.save_for_backward(grad_h, grad_w)
        return (total_loss * inv_n).to(h_valid.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_h, grad_w = ctx.saved_tensors
        gh = grad_h * grad_out if grad_h is not None else None
        gw = grad_w * grad_out if grad_w is not None else None
        return gh, gw, None, None, None, None


def chunked_lm_head_top16_kl(
    hidden_loss: torch.Tensor,    # [B, L, H]
    lm_head_weight: torch.Tensor, # [V, H]
    valid: torch.Tensor,          # [B, L] bool
    teacher: dict,                # {'logprobs': [N_valid, 16], 'indices': [N_valid, 16]}
    softcap: float | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute Top-16 KL distillation loss only on valid response tokens without materializing [B, L, V] logits."""
    h_valid = hidden_loss[valid]
    logp, indices = teacher["logprobs"], teacher["indices"]
    if logp.shape != indices.shape or logp.shape != (h_valid.shape[0], 16):
        raise ValueError("Teacher targets do not align with masked causal response tokens")
    sc = float(softcap) if softcap is not None else 0.0
    return _ChunkedLMHeadTop16KL1stOrder.apply(
        h_valid, lm_head_weight, logp, indices, sc, chunk_size
    )


class _ChunkedLMHeadCE2ndOrderBwd(torch.autograd.Function):
    """Exact 1st-order grad_h and 2nd-order Softmax-JVP w.r.t. (h, tw_scaled) with zero saved [N, V] logits."""
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,          # [N, H]
        weight: torch.Tensor,     # [V, H] (frozen)
        labels: torch.Tensor,     # [N]
        tw_scaled: torch.Tensor,  # [N] (grad_loss[b] * mask[b, t] / seq_len[b])
        chunk_size: int,
    ):
        N, H = h.shape
        grad_h = torch.zeros_like(h)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            y_c = labels[start:end]
            tw_c = tw_scaled[start:end]
            valid_c = (y_c != -100) & (tw_c != 0)
            if not valid_c.any():
                continue
            h_c = h[start:end]
            logits = F.linear(h_c, weight).float()
            probs = torch.softmax(logits, dim=-1)
            rows = torch.arange(end - start, device=h.device)[valid_c]
            probs[rows, y_c[valid_c]] -= 1.0
            probs.mul_(tw_c.float().unsqueeze(-1))
            probs[~valid_c] = 0.0
            grad_h[start:end] = probs.to(h.dtype) @ weight
        ctx.save_for_backward(h, weight, labels, tw_scaled)
        ctx.chunk_size = chunk_size
        return grad_h

    @staticmethod
    def backward(ctx, gg_h: torch.Tensor):
        h, weight, labels, tw_scaled = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        N, H = h.shape
        need_d_tw = tw_scaled.requires_grad
        d_h = torch.zeros_like(h) if h.requires_grad else None
        d_tw = torch.zeros_like(tw_scaled) if need_d_tw else None

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            y_c = labels[start:end]
            tw_c = tw_scaled[start:end]
            valid_c = (y_c != -100) & (tw_c != 0)
            if not valid_c.any():
                continue
            h_c = h[start:end]
            ggh_c = gg_h[start:end]

            logits = F.linear(h_c, weight).float()
            probs = torch.softmax(logits, dim=-1)
            u = F.linear(ggh_c, weight).float()
            pu_dot = (probs * u).sum(dim=-1, keepdim=True)  # [chunk, 1]

            if need_d_tw:
                rows = torch.arange(end - start, device=h.device)[valid_c]
                d_tw_c = torch.zeros(end - start, device=h.device, dtype=torch.float32)
                d_tw_c[valid_c] = pu_dot.squeeze(-1)[valid_c] - u[rows, y_c[valid_c]]
                d_tw[start:end] = d_tw_c.to(tw_scaled.dtype)

            if d_h is not None:
                # Exact softmax JVP: d(probs @ u)/dz = probs * (u - <probs, u>)
                u.sub_(pu_dot)
                u.mul_(probs)
                u.mul_(tw_c.float().unsqueeze(-1))
                u[~valid_c] = 0.0
                d_h[start:end] = u.to(h.dtype) @ weight

        return d_h, None, None, d_tw, None


class _ChunkedLMHeadCE2ndOrderFwd(torch.autograd.Function):
    """Exact 2nd-order chunked per-sample lm_head + CE saving ZERO [N, V] logits."""
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,          # [N, H]
        weight: torch.Tensor,     # [V, H] (frozen)
        labels: torch.Tensor,     # [N]
        tw: torch.Tensor,         # [N] (mask[b, t] / seq_len[b])
        B: int,
        L: int,
        chunk_size: int,
    ):
        N = h.shape[0]
        token_losses = torch.zeros((N,), device=h.device, dtype=torch.float32)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            y_c = labels[start:end]
            tw_c = tw[start:end]
            valid_c = (y_c != -100) & (tw_c != 0)
            if not valid_c.any():
                continue
            logits = F.linear(h[start:end], weight).float()
            ce = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="none")
            token_losses[start:end] = ce * tw_c.float()
        per_sample = token_losses.view(B, L).sum(dim=1).to(h.dtype)
        ctx.save_for_backward(h, weight, labels, tw)
        ctx.B = B
        ctx.L = L
        ctx.chunk_size = chunk_size
        return per_sample

    @staticmethod
    def backward(ctx, grad_per_sample: torch.Tensor):
        h, weight, labels, tw = ctx.saved_tensors
        tw_scaled = (grad_per_sample.unsqueeze(1).expand(ctx.B, ctx.L).reshape(-1) * tw)
        grad_h = _ChunkedLMHeadCE2ndOrderBwd.apply(h, weight, labels, tw_scaled, ctx.chunk_size)
        return grad_h, None, None, None, None, None, None


def chunked_lm_head_ce_per_sample(
    hidden_loss: torch.Tensor,    # [B, L, H]
    lm_head_weight: torch.Tensor, # [V, H]
    labels_loss: torch.Tensor,    # [B, L]
    mask_loss: torch.Tensor,      # [B, L]
    chunk_size: int = 256,
    create_graph: bool = False,
) -> torch.Tensor:
    """Per-sample chunked lm_head + CE matching GradMemGPT._compute_write_reconstruction_loss.

    Returns a [B] tensor where sample b has loss sum(ce_b * mask_b) / seq_len_b.
    When `lm_head_weight` is frozen, both 1st-order AND 2nd-order (`create_graph=True`)
    save ZERO [B*L, V] logits tensors via exact Softmax-JVP chunked recomputation.
    """
    B, L, H = hidden_loss.shape
    seq_len = mask_loss.sum(dim=1).clamp_min(1).float()  # [B]
    if not create_graph:
        losses = []
        for b in range(B):
            lbl_b = labels_loss[b].masked_fill(mask_loss[b] == 0, -100)
            loss_b = _ChunkedLMHeadCE1stOrder.apply(
                hidden_loss[b], lm_head_weight, lbl_b, 0.0, chunk_size
            )
            losses.append(loss_b)
        return torch.stack(losses, dim=0)

    if not lm_head_weight.requires_grad and (B * L > 4096):
        h_flat = hidden_loss.reshape(-1, H)
        y_flat = labels_loss.reshape(-1)
        tw_flat = (mask_loss.float() / seq_len.unsqueeze(1)).reshape(-1)
        return _ChunkedLMHeadCE2ndOrderFwd.apply(
            h_flat, lm_head_weight, y_flat, tw_flat, B, L, chunk_size
        )

    # Fallback when lm_head_weight is unfrozen
    per_sample_sum = torch.zeros((B,), device=hidden_loss.device, dtype=torch.float32)
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        h_c = hidden_loss[:, start:end, :]
        y_c = labels_loss[:, start:end]
        m_c = mask_loss[:, start:end]
        logits_c = F.linear(h_c, lm_head_weight)
        ce_c = F.cross_entropy(
            logits_c.reshape(-1, logits_c.size(-1)),
            y_c.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, end - start)
        per_sample_sum = per_sample_sum + (ce_c * m_c).sum(dim=1).float()
    return (per_sample_sum / seq_len).to(hidden_loss.dtype)


# =============================================================================
# 4. Fused RoPE (rotate_half + cos/sin) with exact 1st & 2nd-order backward
#    Because RoPE is a linear orthogonal rotation R(theta):
#      fwd(x)       = R(+theta) x
#      bwd(g)       = R(-theta) g
#      double_bwd(gg) = R(+theta) gg
#    All 3 passes share ONE Triton kernel!
# =============================================================================

@triton.jit
def _rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    stride_xb, stride_xh, stride_xs, stride_xd,
    stride_cb, stride_cs, stride_cd,
    B, H, S, HALF_D: tl.constexpr,
    SIGN: tl.constexpr,  # +1.0 for fwd & 2nd-bwd, -1.0 for 1st-bwd
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    d = tl.arange(0, BLOCK_D)
    mask = d < HALF_D

    x_base = b * stride_xb + h * stride_xh + pid_s * stride_xs
    c_base = (b if stride_cb > 0 else 0) * stride_cb + pid_s * stride_cs

    x1 = tl.load(x_ptr + x_base + d * stride_xd, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + x_base + (d + HALF_D) * stride_xd, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + c_base + d * stride_cd, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr + c_base + d * stride_cd, mask=mask, other=0.0).to(tl.float32) * SIGN

    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s

    tl.store(out_ptr + x_base + d * stride_xd, y1, mask=mask)
    tl.store(out_ptr + x_base + (d + HALF_D) * stride_xd, y2, mask=mask)


def _run_rope_triton(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: float) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [B or 1, S, D]
    x_c = x.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    B, H, S, D = x_c.shape
    half_d = D // 2
    block_d = triton.next_power_of_2(half_d)
    out = torch.empty_like(x_c)
    cb = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
    grid = (S, B * H)
    _rope_kernel[grid](
        x_c, cos_c, sin_c, out,
        x_c.stride(0), x_c.stride(1), x_c.stride(2), x_c.stride(3),
        cb, cos_c.stride(1), cos_c.stride(2),
        B, H, S, HALF_D=half_d, SIGN=sign, BLOCK_D=block_d,
    )
    return out


class _FusedRoPEBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        ctx.save_for_backward(cos, sin)
        return _run_rope_triton(grad_out, cos, sin, sign=-1.0)

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _run_rope_triton(gg_x, cos, sin, sign=1.0), None, None


class _FusedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        ctx.save_for_backward(cos, sin)
        return _run_rope_triton(x, cos, sin, sign=1.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _FusedRoPEBwdFn.apply(grad_out, cos, sin), None, None


def fused_apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    # HF Gemma2 passes cos, sin with shape [B, S, D] and unsqueeze_dim=1
    return _FusedRoPEFn.apply(q, cos, sin), _FusedRoPEFn.apply(k, cos, sin)


# =============================================================================
# 4b. Fused Gemma-2 Post-RMSNorm + Residual Add (+ Optional Pre-RMSNorm)
#     Eliminates ~234 full-tensor HBM round-trips per K=2 step (frozen weights).
# =============================================================================

@triton.jit
def _rmsnorm_res_add_fwd_kernel(
    x_ptr, res_ptr, w_ptr, y_ptr, rstd_ptr,
    stride_x, N_COLS: tl.constexpr, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    r = tl.rsqrt(tl.sum(x * x, axis=0) / N_COLS + eps)
    y = res + x * r * (1.0 + w)

    tl.store(y_ptr + row * stride_x + cols, y, mask=mask)
    tl.store(rstd_ptr + row, r)


class _FusedRMSNormResAddBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, g_2d: torch.Tensor):
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        dx_2d = torch.empty_like(x_2d)
        _rmsnorm_bwd_dx_kernel[(n_rows,)](
            x_2d, w, rstd, g_2d, dx_2d,
            x_2d.stride(0), g_2d.stride(0), dx_2d.stride(0),
            N_COLS=n_cols, BLOCK_SIZE=block,
        )
        ctx.save_for_backward(x_2d, w, rstd, g_2d)
        return dx_2d, g_2d

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor | None, gg_res: torch.Tensor | None):
        x_2d, w, rstd, g_2d = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        dx_out = torch.zeros_like(x_2d)
        dg_out = torch.zeros_like(g_2d)
        if gg_x is not None:
            _rmsnorm_double_bwd_kernel[(n_rows,)](
                x_2d, w, rstd, g_2d, gg_x.contiguous(),
                dx_out, dg_out,
                x_2d.stride(0), N_COLS=n_cols, BLOCK_SIZE=block,
            )
        if gg_res is not None:
            dg_out = dg_out + gg_res
        return dx_out, None, None, dg_out


class _FusedRMSNormResAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        res_2d = res.contiguous().view(-1, orig_shape[-1])
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        _rmsnorm_res_add_fwd_kernel[(n_rows,)](
            x_2d, res_2d, w, y_2d, rstd,
            x_2d.stride(0), N_COLS=n_cols, eps=eps, BLOCK_SIZE=block,
        )
        ctx.save_for_backward(x, w, rstd)
        ctx.orig_shape = orig_shape
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, rstd = ctx.saved_tensors
        x_2d = x.contiguous().view(-1, ctx.orig_shape[-1])
        g_2d = grad_out.contiguous().view(-1, ctx.orig_shape[-1])
        dx_2d, dres_2d = _FusedRMSNormResAddBwdFn.apply(x_2d, w, rstd, g_2d)
        return dx_2d.view(ctx.orig_shape), dres_2d.view(ctx.orig_shape), None, None


def fused_gemma2_rmsnorm_res_add(x: torch.Tensor, res: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if weight.requires_grad:
        return res + fused_gemma2_rmsnorm(x, weight, eps)
    return _FusedRMSNormResAddFn.apply(x, res, weight, eps)


@triton.jit
def _postnorm_res_prenorm_fwd_kernel(
    x_ptr, res_ptr, w_post_ptr, w_pre_ptr,
    h_ptr, y_ptr, r1_ptr, r2_ptr,
    stride_x, N_COLS: tl.constexpr, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    r1 = tl.rsqrt(tl.sum(x * x, axis=0) / N_COLS + eps)
    h = res + x * r1 * (1.0 + w1)
    r2 = tl.rsqrt(tl.sum(h * h, axis=0) / N_COLS + eps)
    y = h * r2 * (1.0 + w2)

    tl.store(h_ptr + row * stride_x + cols, h, mask=mask)
    tl.store(y_ptr + row * stride_x + cols, y, mask=mask)
    tl.store(r1_ptr + row, r1)
    tl.store(r2_ptr + row, r2)


@triton.jit
def _postnorm_res_prenorm_bwd_kernel(
    x_ptr, h_ptr, w_post_ptr, w_pre_ptr, r1_ptr, r2_ptr,
    gh_ptr, gy_ptr, dx_ptr, dres_ptr,
    stride_x, N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gh = tl.load(gh_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(gy_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(r1_ptr + row).to(tl.float32)
    r2 = tl.load(r2_ptr + row).to(tl.float32)

    h_hat = h * r2
    u2 = gy * (1.0 + w2)
    dot2 = tl.sum(u2 * h_hat, axis=0) / N_COLS
    gh_total = gh + r2 * (u2 - h_hat * dot2)

    x_hat = x * r1
    u1 = gh_total * (1.0 + w1)
    dot1 = tl.sum(u1 * x_hat, axis=0) / N_COLS
    dx = r1 * (u1 - x_hat * dot1)

    tl.store(dx_ptr + row * stride_x + cols, dx, mask=mask)
    tl.store(dres_ptr + row * stride_x + cols, gh_total, mask=mask)


@triton.jit
def _postnorm_res_prenorm_double_bwd_kernel(
    x_ptr, h_ptr, w_post_ptr, w_pre_ptr, r1_ptr, r2_ptr,
    gh_ptr, gy_ptr, ggx_ptr, ggres_ptr,
    dx_out_ptr, dres_out_ptr, dgh_out_ptr, dgy_out_ptr,
    stride_x, N_COLS: tl.constexpr,
    HAS_GGX: tl.constexpr, HAS_GGRES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gh = tl.load(gh_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(gy_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    ggx = tl.load(ggx_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) if HAS_GGX else 0.0
    ggres = tl.load(ggres_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) if HAS_GGRES else 0.0
    r1 = tl.load(r1_ptr + row).to(tl.float32)
    r2 = tl.load(r2_ptr + row).to(tl.float32)

    w1_eff = 1.0 + w1
    w2_eff = 1.0 + w2
    x_hat = x * r1
    h_hat = h * r2

    u2 = gy * w2_eff
    dot2 = tl.sum(u2 * h_hat, axis=0) / N_COLS
    gh_total = gh + r2 * (u2 - h_hat * dot2)

    u1 = gh_total * w1_eff
    c1_1 = tl.sum(u1 * x_hat, axis=0) / N_COLS
    c2_1 = tl.sum(ggx * x_hat, axis=0) / N_COLS
    c3_1 = tl.sum(ggx * u1, axis=0) / N_COLS
    r1_2 = r1 * r1
    dx_part1 = r1_2 * ((3.0 * c1_1 * c2_1 - c3_1) * x_hat - c2_1 * u1 - c1_1 * ggx)
    d_gh_from_x = w1_eff * r1 * (ggx - c2_1 * x_hat)

    v_gh = ggres + d_gh_from_x
    dgh_out = v_gh

    c1_2 = dot2
    c2_2 = tl.sum(v_gh * h_hat, axis=0) / N_COLS
    c3_2 = tl.sum(v_gh * u2, axis=0) / N_COLS
    r2_2 = r2 * r2
    dh_out = r2_2 * ((3.0 * c1_2 * c2_2 - c3_2) * h_hat - c2_2 * u2 - c1_2 * v_gh)
    dgy_out = w2_eff * r2 * (v_gh - c2_2 * h_hat)

    dres_out = dh_out
    u_dh = dh_out * w1_eff
    dot_dh = tl.sum(u_dh * x_hat, axis=0) / N_COLS
    dx_part2 = r1 * (u_dh - x_hat * dot_dh)

    dx_out = dx_part1 + dx_part2

    tl.store(dx_out_ptr + row * stride_x + cols, dx_out, mask=mask)
    tl.store(dres_out_ptr + row * stride_x + cols, dres_out, mask=mask)
    tl.store(dgh_out_ptr + row * stride_x + cols, dgh_out, mask=mask)
    tl.store(dgy_out_ptr + row * stride_x + cols, dgy_out, mask=mask)


class _FusedPostNormResPreNormBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d, res_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d):
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        dx_2d = torch.empty_like(x_2d)
        dres_2d = torch.empty_like(res_2d)
        _postnorm_res_prenorm_bwd_kernel[(n_rows,)](
            x_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d, dx_2d, dres_2d,
            x_2d.stride(0), N_COLS=n_cols, BLOCK_SIZE=block,
        )
        ctx.save_for_backward(x_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d)
        return dx_2d, dres_2d

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor | None, gg_res: torch.Tensor | None):
        x_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        dx_out = torch.empty_like(x_2d)
        dres_out = torch.empty_like(x_2d)
        dgh_out = torch.empty_like(gh_2d)
        dgy_out = torch.empty_like(gy_2d)
        has_ggx = gg_x is not None
        has_ggres = gg_res is not None
        ggx_c = gg_x.contiguous() if has_ggx else x_2d
        ggres_c = gg_res.contiguous() if has_ggres else x_2d
        _postnorm_res_prenorm_double_bwd_kernel[(n_rows,)](
            x_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d, ggx_c, ggres_c,
            dx_out, dres_out, dgh_out, dgy_out,
            x_2d.stride(0), N_COLS=n_cols,
            HAS_GGX=has_ggx, HAS_GGRES=has_ggres, BLOCK_SIZE=block,
        )
        return dx_out, dres_out, None, None, None, None, None, dgh_out, dgy_out


class _FusedPostNormResPreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        res_2d = res.contiguous().view(-1, orig_shape[-1])
        n_rows, n_cols = x_2d.shape
        block = triton.next_power_of_2(n_cols)
        h_2d = torch.empty_like(x_2d)
        y_2d = torch.empty_like(x_2d)
        r1 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        r2 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        _postnorm_res_prenorm_fwd_kernel[(n_rows,)](
            x_2d, res_2d, w1, w2, h_2d, y_2d, r1, r2,
            x_2d.stride(0), N_COLS=n_cols, eps=eps, BLOCK_SIZE=block,
        )
        ctx.save_for_backward(x, res, h_2d, w1, w2, r1, r2)
        ctx.orig_shape = orig_shape
        return h_2d.view(orig_shape), y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor | None, grad_y: torch.Tensor | None):
        x, res, h_2d, w1, w2, r1, r2 = ctx.saved_tensors
        x_2d = x.contiguous().view(-1, ctx.orig_shape[-1])
        res_2d = res.contiguous().view(-1, ctx.orig_shape[-1])
        gh_2d = torch.zeros_like(x_2d) if grad_h is None else grad_h.contiguous().view(-1, ctx.orig_shape[-1])
        gy_2d = torch.zeros_like(x_2d) if grad_y is None else grad_y.contiguous().view(-1, ctx.orig_shape[-1])
        dx_2d, dres_2d = _FusedPostNormResPreNormBwdFn.apply(
            x_2d, res_2d, h_2d, w1, w2, r1, r2, gh_2d, gy_2d
        )
        return dx_2d.view(ctx.orig_shape), dres_2d.view(ctx.orig_shape), None, None, None


def fused_gemma2_postnorm_res_prenorm(
    x: torch.Tensor, res: torch.Tensor, w_post: torch.Tensor, w_pre: torch.Tensor, eps: float = 1e-6
):
    if w_post.requires_grad or w_pre.requires_grad:
        h = res + fused_gemma2_rmsnorm(x, w_post, eps)
        return h, fused_gemma2_rmsnorm(h, w_pre, eps)
    return _FusedPostNormResPreNormFn.apply(x, res, w_post, w_pre, eps)


# =============================================================================
# 5. Opt-in Gemma-2 module patcher
# =============================================================================

def patch_gemma2_fast_ops(model: nn.Module) -> int:
    """Replace Gemma2RMSNorm, Gemma2MLP GeGLU, and Gemma2DecoderLayer postnorm+res+prenorm with fused Triton ops."""
    patched = 0
    for module in model.modules():
        cls_name = type(module).__name__
        if cls_name == "Gemma2RMSNorm":
            def _rmsnorm_forward(self, x):
                return fused_gemma2_rmsnorm(x, self.weight, self.eps)
            module.forward = _rmsnorm_forward.__get__(module, type(module))
            patched += 1
        elif cls_name == "Gemma2MLP":
            def _mlp_forward(self, x):
                return self.down_proj(fused_gemma2_geglu(self.gate_proj(x), self.up_proj(x)))
            module.forward = _mlp_forward.__get__(module, type(module))
            patched += 1
        elif cls_name == "Gemma2DecoderLayer":
            def _layer_forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                position_ids=None,
                past_key_values=None,
                output_attentions=False,
                use_cache=False,
                cache_position=None,
                **kwargs,
            ):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states, self_attn_weights = self.self_attn(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )
                residual, hidden_states = fused_gemma2_postnorm_res_prenorm(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.pre_feedforward_layernorm.weight,
                    self.post_attention_layernorm.eps,
                )
                hidden_states = self.mlp(hidden_states)
                hidden_states = fused_gemma2_rmsnorm_res_add(
                    hidden_states,
                    residual,
                    self.post_feedforward_layernorm.weight,
                    self.post_feedforward_layernorm.eps,
                )
                outputs = (hidden_states,)
                if output_attentions:
                    outputs += (self_attn_weights,)
                return outputs
            module.forward = _layer_forward.__get__(module, type(module))
            patched += 1

    return patched
