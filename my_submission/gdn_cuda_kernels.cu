// Hand-optimized CUDA C++ kernels for the Gated DeltaNet (GDN) Kernel Challenge (Qwen3.5-0.8B).
// Exports (all extern "C", launched on caller-provided cudaStream_t):
//   Part 1 slots:
//     - gated_rmsnorm_launch       : Half-warp (16-thread) 128-bit vectorized gated RMSNorm (D=128)
//     - conv1d_decode_launch       : 2-channel 128-bit vectorized causal conv1d decode (K=4, exact state shift)
//     - conv1d_prefill_launch      : Register-tiled sliding-window causal conv1d prefill + fused exact conv_state
//     - gdn_decode_launch          : Split-V register-resident 128-bit float4 GDN decode (fp32 state, exact)
//   Part 2 Backbone helpers:
//     - conv1d_decode_strided_launch
//     - gdn_decode_strided_launch
//     - rmsnorm_zc_launch          : Zero-centered RMSNorm (w_plus_1 precomputed)
//     - fused_add_rmsnorm_zc_launch: In-place residual add + zero-centered RMSNorm
//     - fused_silu_mul_launch      : Fused silu(gate) * up on concatenated [N, 2*I]
//     - fused_mul_sigmoid_launch   : Fused x * sigmoid(gate)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

struct alignas(16) bf16x8 {
    __nv_bfloat162 v[4];
};

struct alignas(8) bf16x4 {
    __nv_bfloat162 v[2];
};

// ============================================================================
// 1. gated_rmsnorm: y = weight * x / sqrt(mean(x^2) + eps) * silu(z), D = 128
//    Half-warp (16 threads) per row, 8 elements per thread via 128-bit uint4.
// ============================================================================
template <int ROWS_PER_BLOCK>
__global__ void gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    float eps,
    int z_div,
    long long z_tok_stride,
    int z_head_stride
) {
    const int hw_in_block = threadIdx.x >> 4;   // 0 .. ROWS_PER_BLOCK-1
    const int lane = threadIdx.x & 15;          // 0 .. 15
    const int row = blockIdx.x * ROWS_PER_BLOCK + hw_in_block;
    if (row >= n_rows) return;

    const size_t base = static_cast<size_t>(row) * 128 + lane * 8;
    const bf16x8 xv_raw = *reinterpret_cast<const bf16x8*>(x + base);
    // Row r of z is (token r / z_div, head r % z_div): plain [N,D] inputs use z_div = 1,
    // a [B,T,H*D] view that skips other columns uses z_div = H.
    const size_t z_off = static_cast<size_t>(row / z_div) * z_tok_stride
                       + static_cast<size_t>(row % z_div) * z_head_stride + lane * 8;
    const bf16x8 zv_raw = *reinterpret_cast<const bf16x8*>(z + z_off);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + lane * 8));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + lane * 8 + 4));

    float xf[8], zf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(xv_raw.v[i]);
        float2 fz = __bfloat1622float2(zv_raw.v[i]);
        xf[2 * i]     = fx.x;
        xf[2 * i + 1] = fx.y;
        zf[2 * i]     = fz.x;
        zf[2 * i + 1] = fz.y;
    }

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss = fmaf(xf[i], xf[i], ss);
    }

    // Half-warp butterfly reduction (16 lanes -> only 4 shuffles; exact half-warp mask for odd n_rows)
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(hw_mask, ss, off, 16);
    }
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    bf16x8 yv_raw;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int i0 = 2 * i;
        const int i1 = i0 + 1;
        float o0 = wf[i0] * xf[i0] * r * silu_f(zf[i0]);
        float o1 = wf[i1] * xf[i1] * r * silu_f(zf[i1]);
        yv_raw.v[i] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<bf16x8*>(y + base) = yv_raw;
}

// ============================================================================
// 2. conv1d_decode: shift conv_state[B, C, 4] left by 1, append x[B, C],
//    y[b, c] = silu(sum_j weight[c, j] * conv_state[b, c, j]).
//    2 channels per thread -> 128-bit uint4 load/store on conv_state & weight.
// ============================================================================
__global__ void conv1d_decode_vec2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int B,
    int C,
    int x_stride_b
) {
    const int c_pairs = C >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * c_pairs;
    if (idx >= total) return;

    const int b = idx / c_pairs;
    const int cp = idx - b * c_pairs;
    const int c0 = cp << 1;

    const size_t st_off = (static_cast<size_t>(b) * C + c0) * 4;
    const size_t w_off  = static_cast<size_t>(c0) * 4;

    // 128-bit load of 2 channels x 4 taps = 8 bf16s
    bf16x8 st = *reinterpret_cast<const bf16x8*>(state + st_off);
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(weight + w_off);
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(b) * x_stride_b + c0);

    // Channel 0: st.v[0] = (s0, s1), st.v[1] = (s2, s3) -> new = (s1, s2, s3, x2.x)
    const __nv_bfloat16 c0_s1 = __high2bfloat16(st.v[0]);
    const __nv_bfloat16 c0_s2 = __low2bfloat16(st.v[1]);
    const __nv_bfloat16 c0_s3 = __high2bfloat16(st.v[1]);
    const __nv_bfloat16 c0_x  = __low2bfloat16(x2);

    // Channel 1: st.v[2] = (s0, s1), st.v[3] = (s2, s3) -> new = (s1, s2, s3, x2.y)
    const __nv_bfloat16 c1_s1 = __high2bfloat16(st.v[2]);
    const __nv_bfloat16 c1_s2 = __low2bfloat16(st.v[3]);
    const __nv_bfloat16 c1_s3 = __high2bfloat16(st.v[3]);
    const __nv_bfloat16 c1_x  = __high2bfloat16(x2);

    // Pack exact shifted bf16 state back (zero rounding, bitwise exact)
    bf16x8 st_new;
    st_new.v[0] = __halves2bfloat162(c0_s1, c0_s2);
    st_new.v[1] = __halves2bfloat162(c0_s3, c0_x);
    st_new.v[2] = __halves2bfloat162(c1_s1, c1_s2);
    st_new.v[3] = __halves2bfloat162(c1_s3, c1_x);
    *reinterpret_cast<bf16x8*>(state + st_off) = st_new;

    // FP32 dot product + SiLU for both channels
    float2 s0a = __bfloat1622float2(st_new.v[0]);
    float2 s0b = __bfloat1622float2(st_new.v[1]);
    float2 w0a = __bfloat1622float2(wt.v[0]);
    float2 w0b = __bfloat1622float2(wt.v[1]);
    float acc0 = fmaf(s0a.x, w0a.x, fmaf(s0a.y, w0a.y, fmaf(s0b.x, w0b.x, s0b.y * w0b.y)));

    float2 s1a = __bfloat1622float2(st_new.v[2]);
    float2 s1b = __bfloat1622float2(st_new.v[3]);
    float2 w1a = __bfloat1622float2(wt.v[2]);
    float2 w1b = __bfloat1622float2(wt.v[3]);
    float acc1 = fmaf(s1a.x, w1a.x, fmaf(s1a.y, w1a.y, fmaf(s1b.x, w1b.x, s1b.y * w1b.y)));

    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(b) * C + c0) =
        __floats2bfloat162_rn(silu_f(acc0), silu_f(acc1));
}

// ============================================================================
// 3. conv1d_prefill: register-tiled sliding window over T (BLOCK_T=32),
//    4 contiguous channels per thread via 64-bit uint2 loads/stores,
//    plus fused exact conv_state[B, C, 4] extraction in the final T-tile.
// ============================================================================
constexpr int CONV_BLOCK_T = 32;

__device__ __forceinline__ float4 load_bf16x4_to_f4(const __nv_bfloat16* ptr) {
    bf16x4 v = *reinterpret_cast<const bf16x4*>(ptr);
    float2 a = __bfloat1622float2(v.v[0]);
    float2 b = __bfloat1622float2(v.v[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void store_f4_to_bf16x4(__nv_bfloat16* ptr, float4 v) {
    bf16x4 out;
    out.v[0] = __floats2bfloat162_rn(v.x, v.y);
    out.v[1] = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<bf16x4*>(ptr) = out;
}

// 8-channel (128-bit) variant: one thread owns 8 contiguous channels, fully
// coalesced 16-byte transactions on x and y. Used when C % 8 == 0.
struct alignas(16) f4x2 { float4 a, b; };

__device__ __forceinline__ f4x2 load_bf16x8(const __nv_bfloat16* ptr) {
    bf16x8 v = *reinterpret_cast<const bf16x8*>(ptr);
    f4x2 r;
    float2 p0 = __bfloat1622float2(v.v[0]), p1 = __bfloat1622float2(v.v[1]);
    float2 p2 = __bfloat1622float2(v.v[2]), p3 = __bfloat1622float2(v.v[3]);
    r.a = make_float4(p0.x, p0.y, p1.x, p1.y);
    r.b = make_float4(p2.x, p2.y, p3.x, p3.y);
    return r;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, f4x2 v) {
    bf16x8 out;
    out.v[0] = __floats2bfloat162_rn(v.a.x, v.a.y);
    out.v[1] = __floats2bfloat162_rn(v.a.z, v.a.w);
    out.v[2] = __floats2bfloat162_rn(v.b.x, v.b.y);
    out.v[3] = __floats2bfloat162_rn(v.b.z, v.b.w);
    *reinterpret_cast<bf16x8*>(ptr) = out;
}

__global__ void conv1d_prefill_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ conv_state,
    int B,
    int T,
    int C,
    long long x_stride_t
) {
    // Grid: (cdiv(C/8, blockDim.x), cdiv(T, CONV_BLOCK_T), B)
    const int c8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c8 >= C) return;
    const int t0 = blockIdx.y * CONV_BLOCK_T;
    const int b  = blockIdx.z;

    // 8 channels x 4 taps of weights. weight is [C,4]: each channel's 4 taps are
    // contiguous, but channels are 4 elements apart, so read per-channel bf16x4.
    float w[8][4];
    #pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
        bf16x4 wr = *reinterpret_cast<const bf16x4*>(weight + static_cast<size_t>(c8 + ch) * 4);
        float2 f0 = __bfloat1622float2(wr.v[0]);
        float2 f1 = __bfloat1622float2(wr.v[1]);
        w[ch][0] = f0.x; w[ch][1] = f0.y; w[ch][2] = f1.x; w[ch][3] = f1.y;
    }

    const size_t b_base = static_cast<size_t>(b) * T * x_stride_t + c8;
    auto load_x = [&](int t) -> f4x2 {
        if (t < 0 || t >= T) { f4x2 z; z.a = make_float4(0,0,0,0); z.b = z.a; return z; }
        return load_bf16x8(x + b_base + static_cast<size_t>(t) * x_stride_t);
    };

    f4x2 x0 = load_x(t0 - 3), x1 = load_x(t0 - 2), x2 = load_x(t0 - 1);
    const int t_end = min(t0 + CONV_BLOCK_T, T);
    const size_t y_base = static_cast<size_t>(b) * T * C + c8;
    for (int t = t0; t < t_end; ++t) {
        f4x2 x3 = load_bf16x8(x + b_base + static_cast<size_t>(t) * x_stride_t);
        f4x2 acc;
        float* A = reinterpret_cast<float*>(&acc);
        const float* X0 = reinterpret_cast<const float*>(&x0);
        const float* X1 = reinterpret_cast<const float*>(&x1);
        const float* X2 = reinterpret_cast<const float*>(&x2);
        const float* X3 = reinterpret_cast<const float*>(&x3);
        #pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
            float s = fmaf(w[ch][0], X0[ch], fmaf(w[ch][1], X1[ch], fmaf(w[ch][2], X2[ch], w[ch][3] * X3[ch])));
            A[ch] = silu_f(s);
        }
        store_bf16x8(y + y_base + static_cast<size_t>(t) * C, acc);
        x0 = x1; x1 = x2; x2 = x3;
    }

    if (t_end == T) {
        __nv_bfloat16 raw[8][4];
        const __nv_bfloat16 zbf = __float2bfloat16(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ts = T - 4 + j;
            if (ts >= 0) {
                bf16x8 v = *reinterpret_cast<const bf16x8*>(x + b_base + static_cast<size_t>(ts) * x_stride_t);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    raw[2*h][j] = __low2bfloat16(v.v[h]);
                    raw[2*h+1][j] = __high2bfloat16(v.v[h]);
                }
            } else {
                #pragma unroll
                for (int ch = 0; ch < 8; ++ch) raw[ch][j] = zbf;
            }
        }
        const size_t st_base = (static_cast<size_t>(b) * C + c8) * 4;
        #pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
            bf16x4 st;
            st.v[0] = __halves2bfloat162(raw[ch][0], raw[ch][1]);
            st.v[1] = __halves2bfloat162(raw[ch][2], raw[ch][3]);
            *reinterpret_cast<bf16x4*>(conv_state + st_base + ch * 4) = st;
        }
    }
}

__global__ void conv1d_prefill_vec4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ conv_state,
    int B,
    int T,
    int C,
    long long x_stride_t
) {
    // Grid: (cdiv(C/4, blockDim.x), cdiv(T, CONV_BLOCK_T), B)
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= C) return;
    const int t0 = blockIdx.y * CONV_BLOCK_T;
    const int b  = blockIdx.z;

    // Load 4x4 weights for channels [c4 .. c4+3] ONCE into registers
    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        bf16x4 wraw = *reinterpret_cast<const bf16x4*>(weight + static_cast<size_t>(c4 + ch) * 4);
        float2 wa = __bfloat1622float2(wraw.v[0]);
        float2 wb = __bfloat1622float2(wraw.v[1]);
        w0[ch] = wa.x;
        w1[ch] = wa.y;
        w2[ch] = wb.x;
        w3[ch] = wb.y;
    }

    const size_t b_base = static_cast<size_t>(b) * T * x_stride_t + c4;
    auto load_x = [&](int t) -> float4 {
        if (t < 0 || t >= T) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return load_bf16x4_to_f4(x + b_base + static_cast<size_t>(t) * x_stride_t);
    };

    // Prime 3-step sliding-window halo
    float4 x0 = load_x(t0 - 3);
    float4 x1 = load_x(t0 - 2);
    float4 x2 = load_x(t0 - 1);

    const size_t y_base = static_cast<size_t>(b) * T * C + c4;
    const int t_end = min(t0 + CONV_BLOCK_T, T);
    for (int t = t0; t < t_end; ++t) {
        float4 x3 = load_bf16x4_to_f4(x + b_base + static_cast<size_t>(t) * x_stride_t);
        float4 acc;
        acc.x = silu_f(fmaf(w0[0], x0.x, fmaf(w1[0], x1.x, fmaf(w2[0], x2.x, w3[0] * x3.x))));
        acc.y = silu_f(fmaf(w0[1], x0.y, fmaf(w1[1], x1.y, fmaf(w2[1], x2.y, w3[1] * x3.y))));
        acc.z = silu_f(fmaf(w0[2], x0.z, fmaf(w1[2], x1.z, fmaf(w2[2], x2.z, w3[2] * x3.z))));
        acc.w = silu_f(fmaf(w0[3], x0.w, fmaf(w1[3], x1.w, fmaf(w2[3], x2.w, w3[3] * x3.w))));
        store_f4_to_bf16x4(y + y_base + static_cast<size_t>(t) * C, acc);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    // Last T-tile writes exact raw bf16 conv_state[b, c, 0..3]
    if (t_end == T) {
        __nv_bfloat16 raw[4][4];
        const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ts = T - 4 + j;
            if (ts >= 0) {
                bf16x4 v = *reinterpret_cast<const bf16x4*>(x + b_base + static_cast<size_t>(ts) * x_stride_t);
                raw[0][j] = __low2bfloat16(v.v[0]);
                raw[1][j] = __high2bfloat16(v.v[0]);
                raw[2][j] = __low2bfloat16(v.v[1]);
                raw[3][j] = __high2bfloat16(v.v[1]);
            } else {
                raw[0][j] = zero_bf;
                raw[1][j] = zero_bf;
                raw[2][j] = zero_bf;
                raw[3][j] = zero_bf;
            }
        }
        const size_t st_base = (static_cast<size_t>(b) * C + c4) * 4;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            bf16x4 st;
            st.v[0] = __halves2bfloat162(raw[ch][0], raw[ch][1]);
            st.v[1] = __halves2bfloat162(raw[ch][2], raw[ch][3]);
            *reinterpret_cast<bf16x4*>(conv_state + st_base + ch * 4) = st;
        }
    }
}

// ============================================================================
// 4. gdn_decode: Split-V register-resident 128-bit float4 GDN decode (D=128).
//    Template parameter BV in {16, 32}:
//      BV=16 -> 4 v_lanes x 32 k_lanes = 128 threads, 4 rows/thread (16 regs), 8 blocks/head
//      BV=32 -> 8 v_lanes x 16 k_lanes = 128 threads, 8 rows/thread (32 regs), 4 blocks/head
//    Reads S ONCE from HBM into registers, updates in-place in fp32, writes S ONCE.
// ============================================================================
template <int BV>
__global__ void gdn_decode_splitv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ o_out,
    int B,
    int H,
    int qkv_stride_b,
    int ab_stride_b
) {
    constexpr int D = 128;
    constexpr int V_LANES = BV / 4;          // 4 for BV=16, 8 for BV=32
    constexpr int K_LANES = 128 / V_LANES;   // 32 for BV=16, 16 for BV=32
    constexpr int K_ROWS  = D / K_LANES;     // 4 for BV=16, 8 for BV=32

    const int v_tile = blockIdx.x;           // 0 .. (D/BV - 1)
    const int bh     = blockIdx.y;           // 0 .. (B*H - 1)
    const int b      = bh / H;
    const int h      = bh - b * H;
    const int tid    = threadIdx.x;          // 0 .. 127

    __shared__ float q_s[D];
    __shared__ float k_s[D];
    __shared__ float v_s[BV];
    __shared__ float delta_s[BV];
    __shared__ float warp_q[4];
    __shared__ float warp_k[4];
    __shared__ float decay_s;
    __shared__ float beta_s;
    __shared__ float red_s[K_LANES][BV];

    const int hd = H * D;
    const __nv_bfloat16* q_ptr = qkv + static_cast<size_t>(b) * qkv_stride_b + h * D;
    const __nv_bfloat16* k_ptr = q_ptr + hd;
    const __nv_bfloat16* v_ptr = k_ptr + hd;

    // Phase 1: Cooperatively load q, k (1 element per thread) and L2-normalize in fp32
    float qv = __bfloat162float(q_ptr[tid]);
    float kv = __bfloat162float(k_ptr[tid]);
    float q2 = qv * qv;
    float k2 = kv * kv;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        warp_q[warp_id] = q2;
        warp_k[warp_id] = k2;
    }
    if (tid < BV) {
        v_s[tid] = __bfloat162float(v_ptr[v_tile * BV + tid]);
    }
    if (tid == 0) {
        float av = __bfloat162float(a_in[static_cast<size_t>(b) * ab_stride_b + h]);
        float bv = __bfloat162float(b_in[static_cast<size_t>(b) * ab_stride_b + h]);
        float g  = -expf(A_log[h]) * softplus_f(av + dt_bias[h]);
        decay_s  = expf(g);
        beta_s   = sigmoid_f(bv);
    }
    __syncthreads();

    const float sum_q2 = warp_q[0] + warp_q[1] + warp_q[2] + warp_q[3];
    const float sum_k2 = warp_k[0] + warp_k[1] + warp_k[2] + warp_k[3];
    q_s[tid] = qv * rsqrtf(sum_q2 + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
    k_s[tid] = kv * rsqrtf(sum_k2 + 1e-6f);
    __syncthreads();

    // Phase 2: Load S tile into registers (128-bit float4 coalesced), decay, compute kv
    const float decay = decay_s;
    const int v_lane = tid % V_LANES;
    const int k_lane = tid / V_LANES;
    const int v_col  = v_tile * BV + v_lane * 4;

    float* S_base = state + static_cast<size_t>(bh) * (D * D) + v_col;
    float4 s_reg[K_ROWS];
    float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int r = 0; r < K_ROWS; ++r) {
        const int kr = k_lane + r * K_LANES;
        float4 sv = *reinterpret_cast<const float4*>(S_base + kr * D);
        sv.x *= decay;
        sv.y *= decay;
        sv.z *= decay;
        sv.w *= decay;
        s_reg[r] = sv;
        const float kr_val = k_s[kr];
        kv_part.x = fmaf(sv.x, kr_val, kv_part.x);
        kv_part.y = fmaf(sv.y, kr_val, kv_part.y);
        kv_part.z = fmaf(sv.z, kr_val, kv_part.z);
        kv_part.w = fmaf(sv.w, kr_val, kv_part.w);
    }

    red_s[k_lane][v_lane * 4 + 0] = kv_part.x;
    red_s[k_lane][v_lane * 4 + 1] = kv_part.y;
    red_s[k_lane][v_lane * 4 + 2] = kv_part.z;
    red_s[k_lane][v_lane * 4 + 3] = kv_part.w;
    __syncthreads();

    // Reduce kv_part over K_LANES and compute delta = beta * (v - kv)
    if (tid < BV) {
        float acc = 0.0f;
        #pragma unroll
        for (int kl = 0; kl < K_LANES; ++kl) {
            acc += red_s[kl][tid];
        }
        delta_s[tid] = beta_s * (v_s[tid] - acc);
    }
    __syncthreads();

    // Phase 3: Rank-1 update S in registers, write S back ONCE, accumulate o = S^T q
    const float4 dv = make_float4(
        delta_s[v_lane * 4 + 0],
        delta_s[v_lane * 4 + 1],
        delta_s[v_lane * 4 + 2],
        delta_s[v_lane * 4 + 3]
    );
    float4 o_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int r = 0; r < K_ROWS; ++r) {
        const int kr = k_lane + r * K_LANES;
        const float kr_val = k_s[kr];
        const float qr_val = q_s[kr];
        float4 sv = s_reg[r];
        sv.x = fmaf(kr_val, dv.x, sv.x);
        sv.y = fmaf(kr_val, dv.y, sv.y);
        sv.z = fmaf(kr_val, dv.z, sv.z);
        sv.w = fmaf(kr_val, dv.w, sv.w);
        *reinterpret_cast<float4*>(S_base + kr * D) = sv;
        o_part.x = fmaf(sv.x, qr_val, o_part.x);
        o_part.y = fmaf(sv.y, qr_val, o_part.y);
        o_part.z = fmaf(sv.z, qr_val, o_part.z);
        o_part.w = fmaf(sv.w, qr_val, o_part.w);
    }

    red_s[k_lane][v_lane * 4 + 0] = o_part.x;
    red_s[k_lane][v_lane * 4 + 1] = o_part.y;
    red_s[k_lane][v_lane * 4 + 2] = o_part.z;
    red_s[k_lane][v_lane * 4 + 3] = o_part.w;
    __syncthreads();

    if (tid < BV) {
        float acc = 0.0f;
        #pragma unroll
        for (int kl = 0; kl < K_LANES; ++kl) {
            acc += red_s[kl][tid];
        }
        o_out[static_cast<size_t>(bh) * D + v_tile * BV + tid] = __float2bfloat16_rn(acc);
    }
}

// ============================================================================
// 5. Backbone Helper Kernels (for Qwen3.5-0.8B hidden=1024, inter=3584)
// ============================================================================

// Fused zero-centered QK-RMSNorm + partial RoPE + transpose to [B, H, T, HD].
// One warp per (b, t, h) row of HD = 256 bf16 values (8 per lane). The normalization
// rounds to bf16 exactly once (as (x*r*w_plus_1).to(bf16)), then the rotary half-pairs
// exchange values through __shfl_xor and apply the same per-op bf16 rounding order as
// the reference chain cat((q*cos + rotate_half(q)*sin), q[rope:]).
__device__ __forceinline__ float rn_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

template <int RD>
__global__ void qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ x,        // [B*T, H, HD] rows at x_row_stride
    const float* __restrict__ w_plus_1,         // [HD]
    const __nv_bfloat16* __restrict__ cos_tab,  // [maxT, RD]
    const __nv_bfloat16* __restrict__ sin_tab,  // [maxT, RD]
    __nv_bfloat16* __restrict__ out,            // [B, H, T, HD]
    int B, int T, int H,
    long long x_row_stride, int x_head_stride,
    float eps
) {
    constexpr int HD = 256;
    constexpr int LANES_ROPE = RD / 8;     // lanes covering the rotary dims
    constexpr int HALF_LANES = RD / 16;    // first-half lanes; partner = lane ^ HALF_LANES
    static_assert(HALF_LANES > 0 && (HALF_LANES & (HALF_LANES - 1)) == 0,
                  "rope half must map to a power-of-two lane xor");

    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const long long row = (long long)blockIdx.x * warps_per_block + warp_in_block;
    const long long total = (long long)B * T * H;
    if (row >= total) return;

    const int lane = threadIdx.x & 31;
    const int h = (int)(row % H);
    const long long bt = row / H;
    const int t = (int)(bt % T);
    const int b = (int)(bt / T);

    const __nv_bfloat16* xp = x + bt * x_row_stride + (long long)h * x_head_stride + lane * 8;
    const bf16x8 xv = *reinterpret_cast<const bf16x8*>(xp);
    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xv.v[i]);
        xf[2 * i] = f.x;
        xf[2 * i + 1] = f.y;
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float r = rsqrtf(ss * (1.0f / HD) + eps);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + lane * 8));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + lane * 8 + 4));
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    // Normalized value, rounded to bf16 once (single rounding like the reference).
    float nf[8];
    bf16x8 yv;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 p =
            __floats2bfloat162_rn(xf[2 * i] * r * wf[2 * i], xf[2 * i + 1] * r * wf[2 * i + 1]);
        yv.v[i] = p;
        const float2 f = __bfloat1622float2(p);
        nf[2 * i] = f.x;
        nf[2 * i + 1] = f.y;
    }

    if (RD > 0 && lane < LANES_ROPE) {
        // Rotary dims: dim i pairs with dim i + RD/2 (partner lane xor HALF_LANES).
        float pf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pf[i] = __shfl_xor_sync(0xffffffffu, nf[i], HALF_LANES);
        }
        const bf16x8 cv = *reinterpret_cast<const bf16x8*>(cos_tab + (long long)t * RD + lane * 8);
        const bf16x8 sv = *reinterpret_cast<const bf16x8*>(sin_tab + (long long)t * RD + lane * 8);
        const float sgn = (lane < HALF_LANES) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 c2 = __bfloat1622float2(cv.v[i]);
            const float2 s2 = __bfloat1622float2(sv.v[i]);
            const float o0 = rn_bf16(rn_bf16(nf[2 * i] * c2.x) + rn_bf16(sgn * pf[2 * i] * s2.x));
            const float o1 = rn_bf16(rn_bf16(nf[2 * i + 1] * c2.y) + rn_bf16(sgn * pf[2 * i + 1] * s2.y));
            yv.v[i] = __floats2bfloat162_rn(o0, o1);
        }
    }

    *reinterpret_cast<bf16x8*>(out + ((long long)(b * H + h) * T + t) * HD + lane * 8) = yv;
}

// Zero-centered RMSNorm for D=1024 (w_plus_1 already precomputed as 1.0 + w in fp32).
// 1 block of 128 threads per row -> 8 elements per thread via 128-bit uint4/float4.
__global__ void rmsnorm_zc_1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_plus_1,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x; // 0..127
    const size_t base = static_cast<size_t>(row) * 1024 + tid * 8;

    const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + base);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + tid * 8));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + tid * 8 + 4));

    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xv.v[i]);
        xf[2 * i]     = f.x;
        xf[2 * i + 1] = f.y;
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float warp_s[4];
    if ((tid & 31) == 0) warp_s[tid >> 5] = ss;
    __syncthreads();

    const float total_ss = warp_s[0] + warp_s[1] + warp_s[2] + warp_s[3];
    const float r = rsqrtf(total_ss * (1.0f / 1024.0f) + eps);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    bf16x8 yv;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yv.v[i] = __floats2bfloat162_rn(xf[2 * i] * r * wf[2 * i], xf[2 * i + 1] * r * wf[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(y + base) = yv;
}

// Fused in-place residual add (h += res_in) + zero-centered RMSNorm (y = rmsnorm_zc(h, w_plus_1))
__global__ void fused_add_rmsnorm_zc_1024_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ w_plus_1,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x; // 0..127
    const size_t base = static_cast<size_t>(row) * 1024 + tid * 8;

    const bf16x8 hv = *reinterpret_cast<const bf16x8*>(h + base);
    const bf16x8 rv = *reinterpret_cast<const bf16x8*>(res_in + base);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + tid * 8));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_plus_1 + tid * 8 + 4));

    float hf[8];
    bf16x8 h_new;
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fh = __bfloat1622float2(hv.v[i]);
        float2 fr = __bfloat1622float2(rv.v[i]);
        // Match PyTorch bf16 residual add rounding before norm
        __nv_bfloat162 sum2 = __floats2bfloat162_rn(fh.x + fr.x, fh.y + fr.y);
        h_new.v[i] = sum2;
        float2 fs = __bfloat1622float2(sum2);
        hf[2 * i]     = fs.x;
        hf[2 * i + 1] = fs.y;
        ss = fmaf(fs.x, fs.x, ss);
        ss = fmaf(fs.y, fs.y, ss);
    }
    *reinterpret_cast<bf16x8*>(h + base) = h_new;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float warp_s[4];
    if ((tid & 31) == 0) warp_s[tid >> 5] = ss;
    __syncthreads();

    const float total_ss = warp_s[0] + warp_s[1] + warp_s[2] + warp_s[3];
    const float r = rsqrtf(total_ss * (1.0f / 1024.0f) + eps);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    bf16x8 yv;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yv.v[i] = __floats2bfloat162_rn(hf[2 * i] * r * wf[2 * i], hf[2 * i + 1] * r * wf[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(y + base) = yv;
}

// Fused SwiGLU: gate_up [N, 2*I] -> out [N, I] = silu(gate) * up (I divisible by 8, e.g. 3584)
__global__ void fused_silu_mul_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int N,
    int I
) {
    const int i8_per_row = I >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * i8_per_row;
    if (idx >= total) return;

    const int n = idx / i8_per_row;
    const int col = (idx - n * i8_per_row) << 3;
    const size_t row_in = static_cast<size_t>(n) * (2 * I);
    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(gate_up + row_in + col);
    const bf16x8 uv = *reinterpret_cast<const bf16x8*>(gate_up + row_in + I + col);

    bf16x8 ov;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(gv.v[i]);
        float2 fu = __bfloat1622float2(uv.v[i]);
        ov.v[i] = __floats2bfloat162_rn(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y);
    }
    *reinterpret_cast<bf16x8*>(out + static_cast<size_t>(n) * I + col) = ov;
}

// Fused out = x * sigmoid(gate) for arbitrary contiguous [M] divisible by 8
__global__ void fused_mul_sigmoid_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int n_vec8
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const bf16x8 xv = reinterpret_cast<const bf16x8*>(x)[idx];
    const bf16x8 gv = reinterpret_cast<const bf16x8*>(gate)[idx];
    bf16x8 ov;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(xv.v[i]);
        float2 fg = __bfloat1622float2(gv.v[i]);
        ov.v[i] = __floats2bfloat162_rn(fx.x * sigmoid_f(fg.x), fx.y * sigmoid_f(fg.y));
    }
    reinterpret_cast<bf16x8*>(out)[idx] = ov;
}

// Fused out = x * sigmoid(gate), gate read with an arbitrary element stride:
// out is row-major [B*T, H*D]; gate holds only the second head_dim of each (token, head) pair,
// i.e. gate element (bt, h*D + d) lives at bt*gate_stride + (2*h+1)*D + d (the fused qg GEMM
// output). Avoids a de-interleave .contiguous() copy of the gate.
__global__ void fused_mul_sigmoid_gate_strided_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int H, int D, long long n_vec8, long long gate_stride
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const long long dpv8 = (long long)D >> 3;          // vec8 groups per head_dim row
    const long long bt = idx / dpv8;                   // row index over [B*T, H, D] flattened
    const int d8 = (int)(idx - bt * dpv8);
    const int h = (int)(bt % H);
    const long long tok = bt / H;
    const bf16x8 xv = reinterpret_cast<const bf16x8*>(x)[idx];
    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(
        gate + tok * gate_stride + (long long)(2 * h + 1) * D + ((long long)d8 << 3));
    bf16x8 ov;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(xv.v[i]);
        float2 fg = __bfloat1622float2(gv.v[i]);
        ov.v[i] = __floats2bfloat162_rn(fx.x * sigmoid_f(fg.x), fx.y * sigmoid_f(fg.y));
    }
    reinterpret_cast<bf16x8*>(out)[idx] = ov;
}

} // anonymous namespace

// ============================================================================
// C-ABI Launch Wrappers
// ============================================================================
// GDN_EXPORT: on Windows a shared library exports nothing unless symbols are
// explicitly marked dllexport (nvcc rejects __attribute__((visibility)) there).
#ifdef _WIN32
#define GDN_API extern "C" __declspec(dllexport)
#else
#define GDN_API extern "C" __attribute__((visibility("default")))
#endif

extern "C" {

GDN_API int gated_rmsnorm_zhead_launch(
    const void* x, const void* z, const void* w, void* y,
    int n_rows, float eps, int z_div, long long z_tok_stride, int z_head_stride, void* stream
) {
    if (n_rows <= 0) return 0;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (n_rows <= 64) {
        constexpr int R = 2; // 32 threads/block for better SM spread at N=16
        dim3 block(16 * R);
        dim3 grid((n_rows + R - 1) / R);
        gated_rmsnorm_kernel<R><<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(z),
            static_cast<const float*>(w),
            static_cast<__nv_bfloat16*>(y),
            n_rows, eps, z_div, z_tok_stride, z_head_stride);
    } else {
        constexpr int R = 16; // 256 threads/block for peak bandwidth at large N
        dim3 block(16 * R);
        dim3 grid((n_rows + R - 1) / R);
        gated_rmsnorm_kernel<R><<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(z),
            static_cast<const float*>(w),
            static_cast<__nv_bfloat16*>(y),
            n_rows, eps, z_div, z_tok_stride, z_head_stride);
    }
    return static_cast<int>(cudaGetLastError());
}

GDN_API int gated_rmsnorm_launch(
    const void* x, const void* z, const void* w, void* y,
    int n_rows, float eps, void* stream
) {
    return gated_rmsnorm_zhead_launch(x, z, w, y, n_rows, eps, 1, 128, 128, stream);
}

GDN_API int conv1d_decode_strided_launch(
    const void* x, void* state, const void* weight, void* y,
    int B, int C, int x_stride_b, void* stream
) {
    const int total = B * (C >> 1);
    const int threads = (B <= 4) ? 128 : 256;
    const int blocks = (total + threads - 1) / threads;
    conv1d_decode_vec2_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(state),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(y),
        B, C, x_stride_b);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int conv1d_decode_launch(
    const void* x, void* state, const void* weight, void* y,
    int B, int C, void* stream
) {
    return conv1d_decode_strided_launch(x, state, weight, y, B, C, C, stream);
}

GDN_API int conv1d_prefill_strided_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, long long x_stride_t, void* stream
) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if ((C & 7) == 0) {
        // 8 channels/thread -> pure 128-bit transactions on x and y
        const int threads = 128;               // 128 * 8 = 1024 channels/block, 6 blocks at C=6144
        dim3 block(threads);
        dim3 grid(((C >> 3) + threads - 1) / threads, (T + CONV_BLOCK_T - 1) / CONV_BLOCK_T, B);
        conv1d_prefill_vec8_kernel<<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(y),
            static_cast<__nv_bfloat16*>(conv_state),
            B, T, C, x_stride_t);
    } else {
        const int threads = 128; // 128 * 4 = 512 channels/block -> 12 blocks along C=6144
        dim3 block(threads);
        dim3 grid(((C >> 2) + threads - 1) / threads, (T + CONV_BLOCK_T - 1) / CONV_BLOCK_T, B);
        conv1d_prefill_vec4_kernel<<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(y),
            static_cast<__nv_bfloat16*>(conv_state),
            B, T, C, x_stride_t);
    }
    return static_cast<int>(cudaGetLastError());
}

GDN_API int conv1d_prefill_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, void* stream
) {
    return conv1d_prefill_strided_launch(x, weight, y, conv_state, B, T, C, C, stream);
}

GDN_API int gdn_decode_strided_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias, void* state, void* o,
    int B, int H, int qkv_stride_b, int ab_stride_b, void* stream
) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (B <= 4) {
        // BV=16 -> 8 blocks per head -> 128 blocks at B=1 (fills all SMs)
        dim3 grid(128 / 16, B * H);
        dim3 block(128);
        gdn_decode_splitv_kernel<16><<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a),
            static_cast<const __nv_bfloat16*>(b),
            static_cast<const float*>(A_log),
            static_cast<const float*>(dt_bias),
            static_cast<float*>(state),
            static_cast<__nv_bfloat16*>(o),
            B, H, qkv_stride_b, ab_stride_b);
    } else {
        // BV=32 -> 4 blocks per head -> 128-byte full cache-line coalescing
        dim3 grid(128 / 32, B * H);
        dim3 block(128);
        gdn_decode_splitv_kernel<32><<<grid, block, 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a),
            static_cast<const __nv_bfloat16*>(b),
            static_cast<const float*>(A_log),
            static_cast<const float*>(dt_bias),
            static_cast<float*>(state),
            static_cast<__nv_bfloat16*>(o),
            B, H, qkv_stride_b, ab_stride_b);
    }
    return static_cast<int>(cudaGetLastError());
}

GDN_API int gdn_decode_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias, void* state, void* o,
    int B, int H, void* stream
) {
    return gdn_decode_strided_launch(qkv, a, b, A_log, dt_bias, state, o, B, H, 3 * H * 128, H, stream);
}

GDN_API int rmsnorm_zc_launch(
    const void* x, const void* w_plus_1, void* y,
    int n_rows, float eps, void* stream
) {
    if (n_rows <= 0) return 0;
    rmsnorm_zc_1024_kernel<<<n_rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const float*>(w_plus_1),
        static_cast<__nv_bfloat16*>(y),
        n_rows, eps);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int fused_add_rmsnorm_zc_launch(
    void* h, const void* res_in, const void* w_plus_1, void* y,
    int n_rows, float eps, void* stream
) {
    if (n_rows <= 0) return 0;
    fused_add_rmsnorm_zc_1024_kernel<<<n_rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(h),
        static_cast<const __nv_bfloat16*>(res_in),
        static_cast<const float*>(w_plus_1),
        static_cast<__nv_bfloat16*>(y),
        n_rows, eps);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int fused_silu_mul_launch(
    const void* gate_up, void* out, int N, int I, void* stream
) {
    const int total = N * (I >> 3);
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    fused_silu_mul_vec8_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_up),
        static_cast<__nv_bfloat16*>(out),
        N, I);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int fused_mul_sigmoid_launch(
    const void* x, const void* gate, void* out, int n_elems, void* stream
) {
    const int n_vec8 = n_elems >> 3;
    const int threads = 256;
    const int blocks = (n_vec8 + threads - 1) / threads;
    fused_mul_sigmoid_vec8_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        n_vec8);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int fused_mul_sigmoid_gate_strided_launch(
    const void* x, const void* gate, void* out,
    int n_tokens, int H, int D, long long gate_stride, void* stream
) {
    const long long n_vec8 = (long long)n_tokens * H * (D >> 3);
    const int threads = 256;
    const long long blocks = (n_vec8 + threads - 1) / threads;
    fused_mul_sigmoid_gate_strided_kernel<<<(int)blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        H, D, n_vec8, gate_stride);
    return static_cast<int>(cudaGetLastError());
}

GDN_API int qk_norm_rope_launch(
    const void* x, const void* w_plus_1, const void* cos_tab, const void* sin_tab, void* out,
    int B, int T, int H, int rotary_dim, long long x_row_stride, int x_head_stride,
    float eps, void* stream
) {
    if (B <= 0 || T <= 0 || H <= 0) return 0;
    const long long total = (long long)B * T * H;
    const int warps = 256 / 32;
    const int blocks = (int)((total + warps - 1) / warps);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* xp = static_cast<const __nv_bfloat16*>(x);
    const float* wp = static_cast<const float*>(w_plus_1);
    const __nv_bfloat16* cp = static_cast<const __nv_bfloat16*>(cos_tab);
    const __nv_bfloat16* sp = static_cast<const __nv_bfloat16*>(sin_tab);
    __nv_bfloat16* op = static_cast<__nv_bfloat16*>(out);
    switch (rotary_dim) {
        case 64:
            qk_norm_rope_kernel<64><<<blocks, 256, 0, st>>>(xp, wp, cp, sp, op, B, T, H, x_row_stride, x_head_stride, eps);
            break;
        case 128:
            qk_norm_rope_kernel<128><<<blocks, 256, 0, st>>>(xp, wp, cp, sp, op, B, T, H, x_row_stride, x_head_stride, eps);
            break;
        default:
            return -2;  // unsupported rotary_dim (only 64/128 are instantiated)
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
