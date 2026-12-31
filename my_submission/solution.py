"""IICPC AI Hackathon - Gated DeltaNet (GDN) Kernel Challenge Submission.

Part 1 (five kernels):
  - conv1d_prefill : Hand-written register-tiled sliding-window CUDA C++ kernel + fused exact conv_state
  - conv1d_decode  : Hand-written 2-channel 128-bit vectorized CUDA C++ kernel (exact state shift)
  - gdn_prefill    : Hand-written 3-kernel chunkwise Triton implementation (16x16 Euler block-tril + Tensor Cores, fused recurrence+output)
  - gdn_decode     : Hand-written Split-V register-resident 128-bit float4 CUDA C++ kernel (fp32 state)
  - gated_rmsnorm  : Hand-written half-warp (16-thread) 128-bit vectorized CUDA C++ kernel

Part 2 (Backbone):
  - OptimizedBackbone: fused projections, precomputed norms & RoPE tables, fused residual+RMSNorm / SwiGLU /
    decode attention, static cache reuse, and full-model CUDA Graphs for decode.
"""
import ctypes
import os

import torch

from gdnbench.cuda import load_cuda, ptr, stream
from gdn_prefill_triton import gdn_prefill_triton
from backbone import OptimizedBackbone

_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB = load_cuda(
    [os.path.join(_DIR, "gdn_cuda_kernels.cu")],
    name="gdn_opt_kernels",
)

for _fn_name in (
    "gated_rmsnorm_launch",
    "gated_rmsnorm_zhead_launch",
    "conv1d_decode_launch",
    "conv1d_decode_strided_launch",
    "conv1d_prefill_launch",
    "conv1d_prefill_strided_launch",
    "gdn_decode_launch",
    "gdn_decode_strided_launch",
    "rmsnorm_zc_launch",
    "fused_add_rmsnorm_zc_launch",
    "fused_silu_mul_launch",
    "fused_mul_sigmoid_launch",
    "fused_mul_sigmoid_gate_strided_launch",
    "qk_norm_rope_launch",
):
    getattr(_LIB, _fn_name).restype = ctypes.c_int


def conv1d_prefill(x: torch.Tensor, weight: torch.Tensor):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, K), dtype=x.dtype, device=x.device)
    err = _LIB.conv1d_prefill_launch(
        ptr(x), ptr(weight), ptr(y), ptr(conv_state),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), stream(),
    )
    if err:
        raise RuntimeError(f"CUDA error {err} in conv1d_prefill")
    return y, conv_state


def conv1d_decode(x: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B, C = x.shape
    y = torch.empty_like(x)
    err = _LIB.conv1d_decode_launch(
        ptr(x), ptr(conv_state), ptr(weight), ptr(y),
        ctypes.c_int(B), ctypes.c_int(C), stream(),
    )
    if err:
        raise RuntimeError(f"CUDA error {err} in conv1d_decode")
    return y


def gdn_prefill(qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                A_log: torch.Tensor, dt_bias: torch.Tensor):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return gdn_prefill_triton(qkv, a, b, A_log, dt_bias)


def gdn_decode(qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
               A_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[-1] // (3 * H)
    o = torch.empty((B, H, D), dtype=qkv.dtype, device=qkv.device)
    err = _LIB.gdn_decode_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o),
        ctypes.c_int(B), ctypes.c_int(H), stream(),
    )
    if err:
        raise RuntimeError(f"CUDA error {err} in gdn_decode")
    return o


def gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    y = torch.empty_like(x)
    err = _LIB.gated_rmsnorm_launch(
        ptr(x), ptr(z), ptr(weight), ptr(y),
        ctypes.c_int(x.shape[0]), ctypes.c_float(eps), stream(),
    )
    if err:
        raise RuntimeError(f"CUDA error {err} in gated_rmsnorm")
    return y


class Backbone(OptimizedBackbone):
    """Part 2 Backbone entry point."""

    def __init__(self, weights: dict, dims):
        super().__init__(weights, dims, _LIB)
