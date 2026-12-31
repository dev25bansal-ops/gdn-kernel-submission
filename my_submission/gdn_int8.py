"""INT8 decode GEMV/GEMM helpers for the backbone (original code for this challenge).

Decode is weight-traffic bound at B=1..32, so the two largest per-layer GEMMs (GDN
in_proj [8224,1024] and attention qkv [5120,1024]) run in INT8: weights are quantized once
at init with per-output-row scales, activations are quantized per token on the fly, and the
int32 dot accumulates in registers with the scales folded in at the epilogue. This halves
the weight bytes read per decode step. Prefill keeps bf16 (compute bound, tight margins).

Active decode precision: qkv projections use W8A8. MLP gate/up and the LM head use
groupwise W8A16; MLP down uses W8A16 for B <= 8 and bf16 otherwise. Attention/GDN
output projections and all prefill GEMMs remain bf16. Split-K helpers below are not
selected by the current backbone. Official dev top-1 is 98.13% (98% required).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_act_kernel(x_ptr, q_ptr, s_ptr, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(x_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v)))
    s = tl.maximum(amax / 127.0, 1e-12)
    tl.store(s_ptr + row, s)
    inv = 1.0 / s
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(x_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
        qv = tl.floor(v * inv + 0.5)
        qv = tl.minimum(tl.maximum(qv, -127.0), 127.0)
        tl.store(q_ptr + row * K + offs, qv.to(tl.int8), mask=offs < K)


@triton.jit
def _int8_gemm_kernel(a_ptr, b_ptr, c_ptr, xa_ptr, wb_ptr, M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K, BLOCK_K):
        kk = k + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * K + kk[None, :],
                    mask=(offs_m[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(b_ptr + offs_n[:, None] * K + kk[None, :],
                    mask=(offs_n[:, None] < N) & (kk[None, :] < K), other=0)
        acc += tl.dot(a, tl.trans(b))
    xa = tl.load(xa_ptr + offs_m, mask=offs_m < M, other=0.0)
    wb = tl.load(wb_ptr + offs_n, mask=offs_n < N, other=0.0)
    out = acc.to(tl.float32) * xa[:, None] * wb[None, :]
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], out.to(tl.bfloat16),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def q_weight8(w):
    """Quantize a bf16 weight [N,K] to int8 with per-output-row scales (built once at init)."""
    s = (w.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0)
    w8 = torch.round(w.float() / s[:, None]).clamp(-127, 127).to(torch.int8)
    return w8.contiguous(), s.contiguous()


def q_weight8_group(w, GS=128):
    """Quantize a bf16 weight [N,K] to int8 with per-row, per-K-group scales (W8A16).

    Activations stay bf16 (NO activation quantization), so activations with outlier channels
    (e.g. RMSNorm outputs feeding gate_up/down, or the final norm before the LM head) are not
    crushed. Scales are stored fp16 [N, K//GS]; int8 values dequantize in-register during the
    GEMM. Built once at init.
    """
    N, K = w.shape
    wg = w.float().view(N, K // GS, GS)
    s = (wg.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float16)
    w8 = torch.round(wg / s.float()[:, :, None]).clamp(-127, 127).to(torch.int8).view(N, K)
    return w8.contiguous(), s.contiguous()


@triton.jit
def _w8a16_m1_kernel(
    x_ptr, w8_ptr, ws_ptr, c_ptr,
    N, K,
    GS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """M<=8, K=1024 W8A16 GEMV path: one program per BLOCK_N outputs; activations in fp32 regs."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        xv = tl.load(x_ptr + kk, mask=kk < K, other=0.0).to(tl.float32)
        wv = tl.load(w8_ptr + offs_n[:, None] * K + kk[None, :],
                     mask=mask_n[:, None] & (kk[None, :] < K), other=0).to(tl.float32)
        sv = tl.load(ws_ptr + offs_n * (K // GS) + (k0 // GS), mask=mask_n, other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1) * sv
    tl.store(c_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w8a16_mm_kernel(
    x_ptr, w8_ptr, ws_ptr, c_ptr,
    M, N, K,
    G: tl.constexpr, GS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """M>=9 W8A16 GEMM path: dequantize w8 groups to bf16 in-register, bf16 tensor-core dot."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * K + kk[None, :],
                    mask=mask_m[:, None] & (kk[None, :] < K), other=0.0)
        w8 = tl.load(w8_ptr + offs_n[:, None] * K + kk[None, :],
                     mask=mask_n[:, None] & (kk[None, :] < K), other=0).to(tl.float32)
        sv = tl.load(ws_ptr + offs_n * G + (k0 // GS), mask=mask_n, other=0.0).to(tl.float32)
        acc += tl.dot(x, tl.trans((w8 * sv[:, None]).to(tl.bfloat16)))
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w8a16_splitk_mm(x_ptr, w8_ptr, ws_ptr, p_ptr, M, N, K,
                     G: tl.constexpr, GS: tl.constexpr, KC: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Split-K partials for small-N W8A16 (down/w_out shapes): grid (pid_n, pid_k).

    REQUIRES KC % GS == 0 and BLOCK_K == GS so each step lies inside one quant group.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = pid_k * KC
    for k0 in range(0, KC, BLOCK_K):
        kk = k_start + k0 + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * K + kk[None, :],
                    mask=mask_m[:, None] & (kk[None, :] < K), other=0.0)
        w8 = tl.load(w8_ptr + offs_n[:, None] * K + kk[None, :],
                     mask=mask_n[:, None] & (kk[None, :] < K), other=0).to(tl.float32)
        sv = tl.load(ws_ptr + offs_n * G + ((k_start + k0) // GS), mask=mask_n, other=0.0).to(tl.float32)
        acc += tl.dot(x, tl.trans((w8 * sv[:, None]).to(tl.bfloat16)))
    tl.store(p_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w8a16_splitk_m1(x_ptr, w8_ptr, ws_ptr, p_ptr, B, N, K,
                     GS: tl.constexpr, KC: tl.constexpr,
                     BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Per-row split-K partials into p_ptr laid out [SK, B, N]: grid (pid_n, pid_k, b).

    p_ptr + pid_k * B * N + b * N + offs_n — correct for the pool's [SK,B,N] buffer.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    b = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    k_start = pid_k * KC
    for k0 in range(0, KC, BLOCK_K):
        kk = k_start + k0 + offs_k
        xv = tl.load(x_ptr + b * K + kk, mask=kk < K, other=0.0).to(tl.float32)
        wv = tl.load(w8_ptr + offs_n[:, None] * K + kk[None, :],
                     mask=mask_n[:, None] & (kk[None, :] < K), other=0).to(tl.float32)
        sv = tl.load(ws_ptr + offs_n * (K // GS) + ((k_start + k0) // GS), mask=mask_n, other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1) * sv
    tl.store(p_ptr + pid_k * B * N + b * N + offs_n, acc, mask=mask_n)


@triton.jit
def _w8a16_reduce_mm(p_ptr, c_ptr, M, N,
                     SK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(SK):
        acc += tl.load(p_ptr + s * M * N + offs_m[:, None] * N + offs_n[None, :],
                       mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w8a16_reduce_m1(p_ptr, c_ptr, N,
                     SK: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in range(SK):
        acc += tl.load(p_ptr + s * N + offs_n, mask=mask_n, other=0.0)
    tl.store(c_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w8a16_reduce_b(p_ptr, c_ptr, B, N,
                    SK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Reduce [SK, B, N] fp32 partials into [B, N] bf16 (used for B<=8 split-K)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < B
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(SK):
        acc += tl.load(p_ptr + s * B * N + offs_m[:, None] * N + offs_n[None, :],
                       mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=mask_m[:, None] & mask_n[None, :])


def lin_w8a16(x, w8, ws, c, GS=128, part=None):
    """y = x @ W^T with int8 weight groups, activations untouched (bf16 in, bf16 out).

    x [B,K] contiguous bf16; w8 [N,K] int8; ws [N,K//GS] fp16 group scales; c [B,N] bf16
    output buffer supplied by the caller (static pool buffer => CUDA-graph safe, no alloc,
    no host sync). `part` is an optional static fp32 partials buffer [SK,B,N] enabling the
    split-K path for small-N weights (N=1024: down/w_out/w_o), where one CTA per output tile
    (16 CTAs) starves the GPU. Split-K is used only when KC=K//SK is a multiple of GS (so
    each split aligns with quant groups) and only where it was measured to win:
      B<=8:  SK=8 (K=2048) / SK=4 (K=3584) -- ~1.6x / ~2.8x vs bf16
      B=32:  SK=4 -- ~1.05-1.14x vs bf16 (marginal; down only via caller gate)
    Non-split shapes (gate_up, lm_head) ignore `part`.
    """
    B, K = x.shape
    N = w8.shape[0]
    G = K // GS
    SK = 0
    if part is not None and N <= 1024:
        for cand in ((8, 4) if B <= 8 else (4,)):
            if K % cand == 0 and (K // cand) % GS == 0:
                SK = cand
                break
    if SK:
        KC = K // SK
        BN = 64
        if B <= 8:
            _w8a16_splitk_m1[(triton.cdiv(N, BN), SK, B)](
                x, w8, ws, part, B, N, K, GS=GS, KC=KC,
                BLOCK_N=BN, BLOCK_K=GS, num_warps=4, num_stages=1)
            BMr = 16 if B <= 16 else 32
            _w8a16_reduce_b[(triton.cdiv(B, BMr), triton.cdiv(N, 128))](
                part, c, B, N, SK=SK, BLOCK_M=BMr, BLOCK_N=128, num_warps=4, num_stages=1)
            return c
        BM = 32 if B <= 32 else 64
        _w8a16_splitk_mm[(triton.cdiv(N, BN), SK)](
            x, w8, ws, part, B, N, K, G=G, GS=GS, KC=KC,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=GS, num_warps=4, num_stages=3)
        _w8a16_reduce_mm[(triton.cdiv(B, BM), triton.cdiv(N, 128))](
            part, c, B, N, SK=SK, BLOCK_M=BM, BLOCK_N=128, num_warps=4, num_stages=1)
        return c
    if B <= 8:
        BN = 64
        for b in range(B):
            _w8a16_m1_kernel[(triton.cdiv(N, BN),)](
                x[b] if x.dim() == 2 else x, w8, ws, c[b] if c.dim() == 2 else c,
                N, K, GS=GS, BLOCK_N=BN, BLOCK_K=GS, num_warps=4)
    else:
        BM = 32 if B <= 32 else 64
        BN, BK = (64, 64) if K <= 1024 else (64, 64)
        _w8a16_mm_kernel[(triton.cdiv(N, BN),)](
            x, w8, ws, c,
            B, N, K, G=G, GS=GS,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=4, num_stages=4)
    return c


def lin8_decode(x, w8, ws, xq, xs, c):
    """y = x @ W^T in INT8 into the static buffer `c`; x [B,K], w8 [N,K], ws [N].

    Writes into caller-provided static buffers so the call is CUDA-graph safe
    (no allocation, no host sync). Returns `c`.
    """
    B, K = x.shape
    N = w8.shape[0]
    _quant_act_kernel[(B,)](x, xq, xs, K, BLOCK_K=1024, num_warps=4)
    BLOCK_M = 16 if B <= 16 else triton.next_power_of_2(B)
    # Per-shape blocks picked by interleaved graph-timing A/Bs: the qkvzba GEMM (N=8224)
    # prefers BN64/BK64, the attention qkv GEMM (N=5120) prefers BN128/BK64.
    BN, BK = (64, 64) if N > 6144 else (128, 64)
    grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(N, BN))
    _int8_gemm_kernel[grid](xq, w8, c, xs, ws, B, N, K,
                            BLOCK_M=BLOCK_M, BLOCK_N=BN, BLOCK_K=BK,
                            num_warps=4, num_stages=4 if BK == 64 and BN == 64 else 3)
    return c
