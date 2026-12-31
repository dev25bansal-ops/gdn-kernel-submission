"""Hand-optimized Triton kernels:
  1. gdn_prefill (Part 1): 3-kernel chunkwise Gated Delta Rule (CHUNK=64): fused
     prepare+split+cumsum, the WY/UT solve (16x16 Euler-product + 2-level block-triangular
     inversion in SRAM, bf16 tensor cores), and one fused inter-chunk recurrence + output
     pass whose state stays in registers (the h_states buffer is never materialized).
  2. Full-Attention Decode & Prefill helpers (Part 2 Backbone):
     CUDA-graph-safe fused QK-RMSNorm + partial RoPE + KV-cache update, and
     fused GQA FlashDecoding attention + output sigmoid gating.
"""
import torch
import triton
import triton.language as tl

CHUNK = 64


# ============================================================================
# Part 1: gdn_prefill (3 active Triton kernels, CHUNK = 64, D = 128)
# ============================================================================
@triton.jit
def _gdn_prepare_cumsum_kernel(
    qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    q_out_ptr, k_out_ptr, gc_out_ptr, beta_out_ptr,
    T, H: tl.constexpr, D: tl.constexpr, C: tl.constexpr, NT,
    A_STRIDE: tl.constexpr,
):
    """Fuse split(qkv) + L2-norm(q,k) + scale(q) + g/beta + intra-chunk cumsum(g) + zero-padding.
       v is not copied: the WY kernel reads it straight from qkv.
       a/b rows are read with A_STRIDE elements per token (H for [B,T,H] inputs, C + Z + 2H for
       slices of the backbone's fused qkvzba GEMM output)."""
    bh = tl.program_id(0)
    c = tl.program_id(1)
    b = bh // H
    h = bh - b * H

    offs_t = c * 64 + tl.arange(0, 64)
    mask_t = offs_t < T
    offs_d = tl.arange(0, D)

    base_qkv = b * T * C + offs_t[:, None] * C + h * D + offs_d[None, :]
    q = tl.load(qkv_ptr + base_qkv, mask=mask_t[:, None], other=0.0).to(tl.float32)
    k = tl.load(qkv_ptr + base_qkv + H * D, mask=mask_t[:, None], other=0.0).to(tl.float32)

    q_inv = tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6) * 0.08838834764831845  # 1 / sqrt(128)
    k_inv = tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)
    q_n = tl.where(mask_t[:, None], q * q_inv[:, None], 0.0).to(tl.bfloat16)
    k_n = tl.where(mask_t[:, None], k * k_inv[:, None], 0.0).to(tl.bfloat16)

    out_base = (bh * NT * 64 + offs_t[:, None]) * D + offs_d[None, :]
    tl.store(q_out_ptr + out_base, q_n)
    tl.store(k_out_ptr + out_base, k_n)

    ab_off = b * T * A_STRIDE + offs_t * A_STRIDE + h
    a_val = tl.load(a_ptr + ab_off, mask=mask_t, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_off, mask=mask_t, other=0.0).to(tl.float32)
    A_log_h = tl.load(A_log_ptr + h).to(tl.float32)
    dt_bias_h = tl.load(dt_bias_ptr + h).to(tl.float32)

    x_sp = a_val + dt_bias_h
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(tl.minimum(x_sp, 20.0))))
    g = tl.where(mask_t, -tl.exp(A_log_h) * sp, 0.0)
    gc = tl.cumsum(g, axis=0)
    beta = tl.where(mask_t, tl.sigmoid(b_val), 0.0)

    gb_off = (bh * NT + c) * 64 + tl.arange(0, 64)
    tl.store(gc_out_ptr + gb_off, gc)
    tl.store(beta_out_ptr + gb_off, beta)


@triton.jit
def _inv16_unit_tril(B):
    """Exact inverse of (I + B) for strictly lower-triangular 16x16 B via Euler product:
       (I + B)^{-1} = (I - B)(I + B^2)(I + B^4)(I + B^8), since B^16 = 0."""
    r = tl.arange(0, 16)
    I16 = (r[:, None] == r[None, :]).to(tl.float32)
    inv = I16 - B
    P = tl.dot(B, B, input_precision="ieee")
    inv = inv + tl.dot(inv, P, input_precision="ieee")
    P = tl.dot(P, P, input_precision="ieee")
    inv = inv + tl.dot(inv, P, input_precision="ieee")
    P = tl.dot(P, P, input_precision="ieee")
    inv = inv + tl.dot(inv, P, input_precision="ieee")
    return inv


@triton.jit
def _gdn_chunk_wy_kernel(
    qkv_ptr, k_ptr, gc_ptr, beta_ptr,
    u_ptr, w_ptr,
    T, H: tl.constexpr, D: tl.constexpr, C: tl.constexpr, NT,
):
    """Per-chunk WY/UT representation in SRAM:
       Solves (I + tril(A, -1)) u = v * beta  and  (I + tril(A, -1)) w = k * beta * exp(gc)
       using 4x4 blocks of 16x16 with exact Euler-product diagonal inverses and 2-level merge.
       v is read straight from the strided qkv input (no v copy in the prepare pass)."""
    bh = tl.program_id(0)
    c = tl.program_id(1)
    b = bh // H
    h = bh - b * H

    r16 = tl.arange(0, 16)
    strict16 = r16[:, None] > r16[None, :]
    offs_d = tl.arange(0, D)

    kv_chunk = (bh * NT + c) * 64 * D
    gb_chunk = (bh * NT + c) * 64

    # Load 4 sub-blocks of 16 rows each
    k0 = tl.load(k_ptr + kv_chunk + (0 + r16[:, None]) * D + offs_d[None, :])
    k1 = tl.load(k_ptr + kv_chunk + (16 + r16[:, None]) * D + offs_d[None, :])
    k2 = tl.load(k_ptr + kv_chunk + (32 + r16[:, None]) * D + offs_d[None, :])
    k3 = tl.load(k_ptr + kv_chunk + (48 + r16[:, None]) * D + offs_d[None, :])

    g0 = tl.load(gc_ptr + gb_chunk + 0 + r16)
    g1 = tl.load(gc_ptr + gb_chunk + 16 + r16)
    g2 = tl.load(gc_ptr + gb_chunk + 32 + r16)
    g3 = tl.load(gc_ptr + gb_chunk + 48 + r16)

    b0 = tl.load(beta_ptr + gb_chunk + 0 + r16)
    b1 = tl.load(beta_ptr + gb_chunk + 16 + r16)
    b2 = tl.load(beta_ptr + gb_chunk + 32 + r16)
    b3 = tl.load(beta_ptr + gb_chunk + 48 + r16)

    # Diagonal 16x16 strictly lower-triangular blocks
    A00 = tl.dot(k0, tl.trans(k0)) * b0[:, None] * tl.where(strict16, tl.exp(tl.where(strict16, g0[:, None] - g0[None, :], -float("inf"))), 0.0)
    A11 = tl.dot(k1, tl.trans(k1)) * b1[:, None] * tl.where(strict16, tl.exp(tl.where(strict16, g1[:, None] - g1[None, :], -float("inf"))), 0.0)
    A22 = tl.dot(k2, tl.trans(k2)) * b2[:, None] * tl.where(strict16, tl.exp(tl.where(strict16, g2[:, None] - g2[None, :], -float("inf"))), 0.0)
    A33 = tl.dot(k3, tl.trans(k3)) * b3[:, None] * tl.where(strict16, tl.exp(tl.where(strict16, g3[:, None] - g3[None, :], -float("inf"))), 0.0)

    L00 = _inv16_unit_tril(A00)
    L11 = _inv16_unit_tril(A11)
    L22 = _inv16_unit_tril(A22)
    L33 = _inv16_unit_tril(A33)

    # Level-1 merge (16 -> 32)
    A10 = tl.dot(k1, tl.trans(k0)) * b1[:, None] * tl.exp(g1[:, None] - g0[None, :])
    L10 = -tl.dot(tl.dot(L11, A10, input_precision="ieee"), L00, input_precision="ieee")

    A32 = tl.dot(k3, tl.trans(k2)) * b3[:, None] * tl.exp(g3[:, None] - g2[None, :])
    L32 = -tl.dot(tl.dot(L33, A32, input_precision="ieee"), L22, input_precision="ieee")

    # Level-2 merge (32 -> 64) via 2x2 block products of 16x16 tiles
    A20 = tl.dot(k2, tl.trans(k0)) * b2[:, None] * tl.exp(g2[:, None] - g0[None, :])
    A21 = tl.dot(k2, tl.trans(k1)) * b2[:, None] * tl.exp(g2[:, None] - g1[None, :])
    A30 = tl.dot(k3, tl.trans(k0)) * b3[:, None] * tl.exp(g3[:, None] - g0[None, :])
    A31 = tl.dot(k3, tl.trans(k1)) * b3[:, None] * tl.exp(g3[:, None] - g1[None, :])

    M20 = -tl.dot(L22, A20, input_precision="ieee")
    M21 = -tl.dot(L22, A21, input_precision="ieee")
    M30 = -(tl.dot(L32, A20, input_precision="ieee") + tl.dot(L33, A30, input_precision="ieee"))
    M31 = -(tl.dot(L32, A21, input_precision="ieee") + tl.dot(L33, A31, input_precision="ieee"))

    L20 = tl.dot(M20, L00, input_precision="ieee") + tl.dot(M21, L10, input_precision="ieee")
    L21 = tl.dot(M21, L11, input_precision="ieee")
    L30 = tl.dot(M30, L00, input_precision="ieee") + tl.dot(M31, L10, input_precision="ieee")
    L31 = tl.dot(M31, L11, input_precision="ieee")

    # Cast L blocks to bf16 for fast Tensor Core matmuls with vb and kb_exp
    L00_b = L00.to(tl.bfloat16)
    L10_b, L11_b = L10.to(tl.bfloat16), L11.to(tl.bfloat16)
    L20_b, L21_b, L22_b = L20.to(tl.bfloat16), L21.to(tl.bfloat16), L22.to(tl.bfloat16)
    L30_b, L31_b, L32_b, L33_b = L30.to(tl.bfloat16), L31.to(tl.bfloat16), L32.to(tl.bfloat16), L33.to(tl.bfloat16)

    # Compute w = L @ (k * beta * exp(gc))
    kb0 = (k0.to(tl.float32) * (b0 * tl.exp(g0))[:, None]).to(tl.bfloat16)
    kb1 = (k1.to(tl.float32) * (b1 * tl.exp(g1))[:, None]).to(tl.bfloat16)
    kb2 = (k2.to(tl.float32) * (b2 * tl.exp(g2))[:, None]).to(tl.bfloat16)
    kb3 = (k3.to(tl.float32) * (b3 * tl.exp(g3))[:, None]).to(tl.bfloat16)

    w0 = tl.dot(L00_b, kb0).to(tl.bfloat16)
    w1 = (tl.dot(L10_b, kb0) + tl.dot(L11_b, kb1)).to(tl.bfloat16)
    w2 = (tl.dot(L20_b, kb0) + tl.dot(L21_b, kb1) + tl.dot(L22_b, kb2)).to(tl.bfloat16)
    w3 = (tl.dot(L30_b, kb0) + tl.dot(L31_b, kb1) + tl.dot(L32_b, kb2) + tl.dot(L33_b, kb3)).to(tl.bfloat16)

    tl.store(w_ptr + kv_chunk + (0 + r16[:, None]) * D + offs_d[None, :], w0)
    tl.store(w_ptr + kv_chunk + (16 + r16[:, None]) * D + offs_d[None, :], w1)
    tl.store(w_ptr + kv_chunk + (32 + r16[:, None]) * D + offs_d[None, :], w2)
    tl.store(w_ptr + kv_chunk + (48 + r16[:, None]) * D + offs_d[None, :], w3)

    # Compute u = L @ (v * beta), v read straight from the strided qkv input
    vbase = qkv_ptr + b * T * C + 2 * H * D + h * D
    t0 = c * 64 + 0 + r16
    t1 = c * 64 + 16 + r16
    t2 = c * 64 + 32 + r16
    t3 = c * 64 + 48 + r16
    v0 = tl.load(vbase + t0[:, None] * C + offs_d[None, :], mask=(t0 < T)[:, None], other=0.0)
    v1 = tl.load(vbase + t1[:, None] * C + offs_d[None, :], mask=(t1 < T)[:, None], other=0.0)
    v2 = tl.load(vbase + t2[:, None] * C + offs_d[None, :], mask=(t2 < T)[:, None], other=0.0)
    v3 = tl.load(vbase + t3[:, None] * C + offs_d[None, :], mask=(t3 < T)[:, None], other=0.0)

    vb0 = (v0.to(tl.float32) * b0[:, None]).to(tl.bfloat16)
    vb1 = (v1.to(tl.float32) * b1[:, None]).to(tl.bfloat16)
    vb2 = (v2.to(tl.float32) * b2[:, None]).to(tl.bfloat16)
    vb3 = (v3.to(tl.float32) * b3[:, None]).to(tl.bfloat16)

    u0 = tl.dot(L00_b, vb0).to(tl.bfloat16)
    u1 = (tl.dot(L10_b, vb0) + tl.dot(L11_b, vb1)).to(tl.bfloat16)
    u2 = (tl.dot(L20_b, vb0) + tl.dot(L21_b, vb1) + tl.dot(L22_b, vb2)).to(tl.bfloat16)
    u3 = (tl.dot(L30_b, vb0) + tl.dot(L31_b, vb1) + tl.dot(L32_b, vb2) + tl.dot(L33_b, vb3)).to(tl.bfloat16)

    tl.store(u_ptr + kv_chunk + (0 + r16[:, None]) * D + offs_d[None, :], u0)
    tl.store(u_ptr + kv_chunk + (16 + r16[:, None]) * D + offs_d[None, :], u1)
    tl.store(u_ptr + kv_chunk + (32 + r16[:, None]) * D + offs_d[None, :], u2)
    tl.store(u_ptr + kv_chunk + (48 + r16[:, None]) * D + offs_d[None, :], u3)


@triton.jit
def _gdn_chunk_state_recurrence_kernel(
    k_ptr, w_ptr, u_ptr, gc_ptr,
    h_states_ptr, v_new_ptr, final_state_ptr,
    D: tl.constexpr, BV: tl.constexpr, NT,
):
    """Inter-chunk state recurrence with S [128, BV] held in fp32 registers across all NT chunks."""
    bh = tl.program_id(0)
    iv = tl.program_id(1)

    offs_k = tl.arange(0, D)
    offs_v = iv * BV + tl.arange(0, BV)
    offs_t = tl.arange(0, 64)

    S = tl.zeros([D, BV], dtype=tl.float32)

    for c in range(0, NT):
        S_bf16 = S.to(tl.bfloat16)
        # Save chunk-start state for parallel output kernel
        h_off = (bh * NT + c) * D * D + offs_k[:, None] * D + offs_v[None, :]
        tl.store(h_states_ptr + h_off, S_bf16)

        chunk_base = (bh * NT + c) * 64 * D
        w_c = tl.load(w_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
        u_c = tl.load(u_ptr + chunk_base + offs_t[:, None] * D + offs_v[None, :])
        vn = (u_c.to(tl.float32) - tl.dot(w_c, S_bf16)).to(tl.bfloat16)
        tl.store(v_new_ptr + chunk_base + offs_t[:, None] * D + offs_v[None, :], vn)

        gc_base = (bh * NT + c) * 64
        gc_c = tl.load(gc_ptr + gc_base + offs_t)
        gc_last = tl.load(gc_ptr + gc_base + 63)

        k_c = tl.load(k_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
        k_dec = (k_c.to(tl.float32) * tl.exp(gc_last - gc_c)[:, None]).to(tl.bfloat16)
        S = S * tl.exp(gc_last) + tl.dot(tl.trans(k_dec), vn)

    f_off = bh * D * D + offs_k[:, None] * D + offs_v[None, :]
    tl.store(final_state_ptr + f_off, S)


@triton.jit
def _gdn_chunk_rec_out_kernel(
    q_ptr, k_ptr, w_ptr, u_ptr, gc_ptr,
    o_out_ptr, final_state_ptr,
    T, H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr, NT,
):
    """Fused inter-chunk recurrence + output: the chunk-start state the recurrence already
       holds in registers is exactly what the output's inter-chunk term needs, so the
       h_states buffer is never materialized. S [128, BV] stays in fp32 registers across NT."""
    bh = tl.program_id(0)
    iv = tl.program_id(1)
    b = bh // H
    h = bh - b * H

    offs_k = tl.arange(0, D)
    offs_v = iv * BV + tl.arange(0, BV)
    offs_t = tl.arange(0, 64)
    causal = offs_t[:, None] >= offs_t[None, :]

    S = tl.zeros([D, BV], dtype=tl.float32)

    for c in range(0, NT):
        S_bf16 = S.to(tl.bfloat16)
        chunk_base = (bh * NT + c) * 64 * D
        gc_base = (bh * NT + c) * 64

        w_c = tl.load(w_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
        u_c = tl.load(u_ptr + chunk_base + offs_t[:, None] * D + offs_v[None, :])
        vn = (u_c.to(tl.float32) - tl.dot(w_c, S_bf16)).to(tl.bfloat16)

        gc_c = tl.load(gc_ptr + gc_base + offs_t)

        q_c = tl.load(q_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
        k_c = tl.load(k_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
        qd = (q_c.to(tl.float32) * tl.exp(gc_c)[:, None]).to(tl.bfloat16)
        o_inter = tl.dot(qd, S_bf16)
        qk = tl.dot(q_c, tl.trans(k_c))
        diff = tl.where(causal, gc_c[:, None] - gc_c[None, :], -float("inf"))
        attn = tl.where(causal, qk * tl.exp(diff), 0.0).to(tl.bfloat16)
        o_c = (o_inter + tl.dot(attn, vn)).to(tl.bfloat16)

        t_abs = c * 64 + offs_t
        mask_t = t_abs < T
        out_off = ((b * T + t_abs[:, None]) * H + h) * D + offs_v[None, :]
        tl.store(o_out_ptr + out_off, o_c, mask=mask_t[:, None])

        gc_last = tl.load(gc_ptr + gc_base + 63)
        k_dec = (k_c.to(tl.float32) * tl.exp(gc_last - gc_c)[:, None]).to(tl.bfloat16)
        S = S * tl.exp(gc_last) + tl.dot(tl.trans(k_dec), vn)

    f_off = bh * D * D + offs_k[:, None] * D + offs_v[None, :]
    tl.store(final_state_ptr + f_off, S)


@triton.jit
def _gdn_chunk_output_kernel(
    q_ptr, k_ptr, gc_ptr, h_states_ptr, v_new_ptr, o_out_ptr,
    T, H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr, NT,
):
    """Parallel per-chunk output: o = (q * exp(gc)) @ S_chunk + ((q @ k^T) * decay) @ v_new.
       Stores directly into [B, T, H, D] bf16 layout."""
    bh = tl.program_id(0)
    c = tl.program_id(1)
    iv = tl.program_id(2)
    b = bh // H
    h = bh - b * H

    offs_t = tl.arange(0, 64)
    offs_k = tl.arange(0, D)
    offs_v = iv * BV + tl.arange(0, BV)

    chunk_base = (bh * NT + c) * 64 * D
    q_c = tl.load(q_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
    k_c = tl.load(k_ptr + chunk_base + offs_t[:, None] * D + offs_k[None, :])
    gc_c = tl.load(gc_ptr + (bh * NT + c) * 64 + offs_t)

    S_c = tl.load(h_states_ptr + (bh * NT + c) * D * D + offs_k[:, None] * D + offs_v[None, :])
    vn_c = tl.load(v_new_ptr + chunk_base + offs_t[:, None] * D + offs_v[None, :])

    qd = (q_c.to(tl.float32) * tl.exp(gc_c)[:, None]).to(tl.bfloat16)
    o_inter = tl.dot(qd, S_c)

    qk = tl.dot(q_c, tl.trans(k_c))
    causal = offs_t[:, None] >= offs_t[None, :]
    diff = tl.where(causal, gc_c[:, None] - gc_c[None, :], -float("inf"))
    attn = tl.where(causal, qk * tl.exp(diff), 0.0).to(tl.bfloat16)
    o_intra = tl.dot(attn, vn_c)

    o_c = (o_inter + o_intra).to(tl.bfloat16)
    t_abs = c * 64 + offs_t
    mask_t = t_abs < T
    out_off = ((b * T + t_abs[:, None]) * H + h) * D + offs_v[None, :]
    tl.store(o_out_ptr + out_off, o_c, mask=mask_t[:, None])


def gdn_prefill_triton(qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                       A_log: torch.Tensor, dt_bias: torch.Tensor):
    """Optimized chunkwise Gated DeltaNet prefill."""
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = triton.cdiv(T, CHUNK)
    T_pad = NT * CHUNK
    BH = B * H
    dev = qkv.device
    # a/b may be strides of the backbone's fused qkvzba output: rows are a.stride(-2) elements apart.
    a_stride = a.stride(-2)
    A_STRIDE = a_stride if (a_stride == b.stride(-2) and a_stride > 0) else H

    q_pad = torch.empty((BH, T_pad, D), dtype=torch.bfloat16, device=dev)
    k_pad = torch.empty((BH, T_pad, D), dtype=torch.bfloat16, device=dev)
    gc_pad = torch.empty((BH, NT, CHUNK), dtype=torch.float32, device=dev)
    beta_pad = torch.empty((BH, NT, CHUNK), dtype=torch.float32, device=dev)

    _gdn_prepare_cumsum_kernel[(BH, NT)](
        qkv, a, b, A_log, dt_bias,
        q_pad, k_pad, gc_pad, beta_pad,
        T, H=H, D=D, C=C, NT=NT, A_STRIDE=A_STRIDE,
        num_warps=4, num_stages=4 if NT > 32 else 2,
    )

    u_buf = torch.empty((BH, NT, CHUNK, D), dtype=torch.bfloat16, device=dev)
    w_buf = torch.empty((BH, NT, CHUNK, D), dtype=torch.bfloat16, device=dev)
    _gdn_chunk_wy_kernel[(BH, NT)](
        qkv, k_pad, gc_pad, beta_pad,
        u_buf, w_buf,
        T, H=H, D=D, C=C, NT=NT,
        num_warps=4, num_stages=3 if NT > 32 else 4,
    )

    BV = 64
    final_state = torch.empty((B, H, D, D), dtype=torch.float32, device=dev)
    o_out = torch.empty((B, T, H, D), dtype=torch.bfloat16, device=dev)
    # One grid program per head pair, so the per-program loop is NT long. In isolation stage 1
    # wins at every shape, but behind the WY kernel's draining stores the multi-stage
    # prefetch pays off at NT=32 (1.99 ms eval vs 2.38 ms with stage 1); above that stage 1
    # wins. Stage 3 does not fit in shared memory.
    _gdn_chunk_rec_out_kernel[(BH, D // BV)](
        q_pad, k_pad, w_buf, u_buf, gc_pad,
        o_out, final_state,
        T, H=H, D=D, BV=BV, NT=NT,
        num_warps=4, num_stages=1 if NT > 32 else 2,
    )
    return o_out, final_state


# ============================================================================
# Part 2 Backbone: CUDA-Graph-Safe Full-Attention Decode Kernels
# ============================================================================
@triton.jit
def _attn_decode_prep_kernel(
    qkv_ptr, q_norm_w_ptr, k_norm_w_ptr, cos_table_ptr, sin_table_ptr, pos_ptr,
    q_out_ptr, gate_out_ptr, k_cache_ptr, v_cache_ptr,
    B, MAX_LEN, eps,
    N_HEADS: tl.constexpr, N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, HALF_RD: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
):
    """Fused decode Q/K RMSNorm + partial RoPE + gate split + KV cache write at GPU-resident *pos_ptr.
       Grid: (B, N_HEADS + N_KV_HEADS)."""
    b = tl.program_id(0)
    h_idx = tl.program_id(1)
    pos = tl.load(pos_ptr)

    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, HALF_RD)
    cos = tl.load(cos_table_ptr + pos * HALF_RD + offs_r)
    sin = tl.load(sin_table_ptr + pos * HALF_RD + offs_r)

    row_base = qkv_ptr + b * QKV_STRIDE
    if h_idx < N_HEADS:
        # Q + gate interleaved per head: [N_HEADS, 2 * HEAD_DIM]
        q_base = row_base + h_idx * (2 * HEAD_DIM)
        q_raw = tl.load(q_base + offs_d).to(tl.float32)
        g_raw = tl.load(q_base + HEAD_DIM + offs_d)
        qw = tl.load(q_norm_w_ptr + offs_d)
        q_n = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / HEAD_DIM + eps) * qw

        # Store full normalized q first, then overwrite rotary prefix with RoPE
        q_dst = q_out_ptr + (b * N_HEADS + h_idx) * HEAD_DIM
        tl.store(q_dst + offs_d, q_n.to(tl.bfloat16))
        tl.store(gate_out_ptr + (b * N_HEADS + h_idx) * HEAD_DIM + offs_d, g_raw)

        # Partial RoPE on [0 : 2*HALF_RD]
        # Reload q1, q2 from q_n via masking or direct offset
        # Compute directly from q_raw normalized
        q1_raw = tl.load(q_base + offs_r).to(tl.float32)
        q2_raw = tl.load(q_base + HALF_RD + offs_r).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / HEAD_DIM + eps)
        q1 = q1_raw * inv_rms * tl.load(q_norm_w_ptr + offs_r)
        q2 = q2_raw * inv_rms * tl.load(q_norm_w_ptr + HALF_RD + offs_r)
        tl.store(q_dst + offs_r, (q1 * cos - q2 * sin).to(tl.bfloat16))
        tl.store(q_dst + HALF_RD + offs_r, (q2 * cos + q1 * sin).to(tl.bfloat16))
    else:
        kv_h = h_idx - N_HEADS
        k_base = row_base + N_HEADS * 2 * HEAD_DIM + kv_h * HEAD_DIM
        v_base = row_base + N_HEADS * 2 * HEAD_DIM + N_KV_HEADS * HEAD_DIM + kv_h * HEAD_DIM

        k_raw = tl.load(k_base + offs_d).to(tl.float32)
        v_raw = tl.load(v_base + offs_d)
        kw = tl.load(k_norm_w_ptr + offs_d)
        inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / HEAD_DIM + eps)
        k_n = k_raw * inv_rms * kw

        kv_dst_off = ((b * N_KV_HEADS + kv_h) * MAX_LEN + pos) * HEAD_DIM
        tl.store(k_cache_ptr + kv_dst_off + offs_d, k_n.to(tl.bfloat16))
        tl.store(v_cache_ptr + kv_dst_off + offs_d, v_raw)

        k1 = tl.load(k_base + offs_r).to(tl.float32) * inv_rms * tl.load(k_norm_w_ptr + offs_r)
        k2 = tl.load(k_base + HALF_RD + offs_r).to(tl.float32) * inv_rms * tl.load(k_norm_w_ptr + HALF_RD + offs_r)
        tl.store(k_cache_ptr + kv_dst_off + offs_r, (k1 * cos - k2 * sin).to(tl.bfloat16))
        tl.store(k_cache_ptr + kv_dst_off + HALF_RD + offs_r, (k2 * cos + k1 * sin).to(tl.bfloat16))


@triton.jit
def _gqa_decode_attn_gated_kernel(
    q_ptr, gate_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, out_ptr,
    MAX_LEN, scale,
    N_HEADS: tl.constexpr, N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """CUDA-graph-safe GQA decode attention over [0 .. *pos_ptr] fused with * sigmoid(gate).
       Grid: (B, N_HEADS)."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // (N_HEADS // N_KV_HEADS)
    seq_len = tl.load(pos_ptr) + 1

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (b * N_HEADS + h) * HEAD_DIM + offs_d).to(tl.float32) * scale
    gate = tl.load(gate_ptr + (b * N_HEADS + h) * HEAD_DIM + offs_d).to(tl.float32)

    kv_base = (b * N_KV_HEADS + kv_h) * MAX_LEN * HEAD_DIM

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(0, seq_len, BLOCK_N):
        n_idx = start_n + offs_n
        mask_n = n_idx < seq_len
        k_blk = tl.load(
            k_cache_ptr + kv_base + n_idx[:, None] * HEAD_DIM + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k_blk * q[None, :], axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_blk = tl.load(
            v_cache_ptr + kv_base + n_idx[:, None] * HEAD_DIM + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        m_i = m_ij

    out = (acc / l_i) * tl.sigmoid(gate)
    tl.store(out_ptr + (b * N_HEADS + h) * HEAD_DIM + offs_d, out.to(tl.bfloat16))


def attn_decode_fused(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_buf: torch.Tensor,
    q_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_buf: torch.Tensor,
    eps: float,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
):
    """Run fused decode QK-norm + RoPE + KV-cache update + GQA attention + output sigmoid gating."""
    B = qkv.shape[0]
    max_len = k_cache.shape[2]
    _attn_decode_prep_kernel[(B, n_heads + n_kv_heads)](
        qkv, q_norm_w, k_norm_w, cos_table, sin_table, pos_buf,
        q_buf, gate_buf, k_cache, v_cache,
        B, max_len, eps,
        N_HEADS=n_heads, N_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim, HALF_RD=rotary_dim // 2,
        QKV_STRIDE=qkv.shape[-1],
        num_warps=4,
    )
    _gqa_decode_attn_gated_kernel[(B, n_heads)](
        q_buf, gate_buf, k_cache, v_cache, pos_buf, out_buf,
        max_len, head_dim ** -0.5,
        N_HEADS=n_heads, N_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim, BLOCK_N=64,
        num_warps=4,
    )
    return out_buf


# ============================================================================
# Part 2 Backbone: Full-Attention Prefill (Triton flash attention)
# ============================================================================
@triton.jit
def _gqa_prefill_attn_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    T, scale,
    k_batch_stride, k_head_stride, k_tok_stride,
    v_batch_stride, v_head_stride, v_tok_stride,
    N_HEADS: tl.constexpr, N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Causal flash attention for prefill, GQA, heads-first [B, H, T, HEAD_DIM] in and out.
       Grid: (N_HEADS * B, ceil(T / BLOCK_M)). K/V are read through the kv head h // (N_HEADS/N_KV_HEADS),
       so no GQA expansion copy is made; the token/head strides are runtime arguments so v can be a
       transposed slice of the fused qkv GEMM output. Online softmax in fp32, one pass over K/V."""
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    b = pid // N_HEADS
    h = pid - b * N_HEADS
    kv_h = h // (N_HEADS // N_KV_HEADS)

    offs_m = bh * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_base = (b * N_HEADS + h) * T * HEAD_DIM
    k_base = b * k_batch_stride + kv_h * k_head_stride
    v_base = b * v_batch_stride + kv_h * v_head_stride

    mask_m = offs_m < T
    q = tl.load(q_ptr + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
                mask=mask_m[:, None], other=0.0)  # bf16 [BLOCK_M, HEAD_DIM]

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal: key blocks up to and including this M block's row range.
    hi = tl.minimum((bh + 1) * BLOCK_M, T)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_ptr + k_base + offs_n[:, None] * k_tok_stride + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)  # bf16 [BLOCK_N, HEAD_DIM]
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale  # [BLOCK_M, BLOCK_N]
        causal = offs_m[:, None] >= offs_n[None, :]
        qk = tl.where(mask_n[None, :] & causal, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptr + v_base + offs_n[:, None] * v_tok_stride + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)  # bf16 [BLOCK_N, HEAD_DIM]
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij

    out = acc / l_i[:, None]
    # Token-major [B, T, N_HEADS, HEAD_DIM] store: the caller consumes this layout directly
    # (gated multiply + out-projection), so no [B,H,T,D]->[B,T,H,D] transpose copy is needed.
    out_base = ((b * T + offs_m[:, None]) * N_HEADS + h) * HEAD_DIM + offs_d[None, :]
    tl.store(out_ptr + out_base, out.to(tl.bfloat16), mask=mask_m[:, None])


def gqa_prefill_attn(q, k, v, out, scale, n_heads, n_kv_heads, head_dim,
                     block_m=None, block_n=None, num_warps=None, num_stages=None):
    """Launch the causal GQA prefill attention. q [B, n_heads, T, D]; k/v [B, n_kv_heads, T, D]
    (any strides; e.g. transposed slices of a fused GEMM output). `out` receives the
    token-major [B, T, n_heads, D] result."""
    B, _, T, _ = q.shape
    BLOCK_M = block_m or 32
    BLOCK_N = block_n or 32
    _gqa_prefill_attn_kernel[(B * n_heads, triton.cdiv(T, BLOCK_M))](
        q, k, v, out,
        T, scale,
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        N_HEADS=n_heads, N_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=num_warps or 4, num_stages=num_stages or 1,
    )
    return out
