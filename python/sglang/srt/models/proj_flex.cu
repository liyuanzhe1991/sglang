// SM120 flexible-M wq_b / wo_b NVFP4 packer (supports M in {5, 6, 10, 12, 15, 18} and weight packing).
// Extends b3proj18 proj.cu so both BS=1/2/3 (M=6/12/18) and draft (M=5/10/15) work in CUDA Graphs.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace {
constexpr unsigned all = 0xffffffffu;

template<int k>
__device__ __forceinline__ int swizzle(int row, int block) {
    return (row / 128) * (128 * (k / 16)) + (block / 4) * 512 +
           (row % 32) * 16 + ((row / 32) % 4) * 4 + block % 4;
}

__device__ __forceinline__ float decode(int code) {
    __nv_fp8_e4m3 s;
    s.__x = static_cast<uint8_t>(code);
    return static_cast<float>(s);
}

__device__ __forceinline__ uint8_t encode(float x, float y, float s) {
    float2 v = make_float2(__fdiv_rn(x, s), __fdiv_rn(y, s));
    return __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ float error(const float *x, float s) {
    float e = 0;
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const uint8_t q = encode(x[i], x[i+1], s);
        const __half2 h{__nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1)};
        const float2 u = __half22float2(h);
        const float a = x[i] - u.x*s, b = x[i+1] - u.y*s;
        e = fmaf(a, a, fmaf(b, b, e));
    }
    return e;
}

template<int k, bool weight>
__global__ void search(const __nv_bfloat16* input, const float* multiplier,
                       uint8_t* output, uint8_t* scales, int rows) {
    int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= rows * k) return;
    int lane = offset % 16, row = offset / k, col = (offset % k) / 16;
    float v = __bfloat162float(input[offset]) * *multiplier;
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        x[i] = __shfl_sync(all, v, i, 16);

    int first = 1;
    if constexpr (!weight) {
        float a = fabsf(v);
        #pragma unroll
        for (int i = 8; i; i >>= 1)
            a = fmaxf(a, __shfl_xor_sync(all, a, i, 16));
        first = min(111, max(1, int(__nv_fp8_e4m3(__fdiv_rn(a, 6.f)).__x) - 3));
    }
    float best = CUDART_INF_F;
    int selected = 127;
    #pragma unroll 1
    for (int i = first + lane; i <= (weight ? 126 : first + 15); i += 16) {
        float e = error(x, decode(i));
        if (e < best) {
            best = e;
            selected = i;
        }
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1) {
        float e = __shfl_down_sync(all, best, d, 16);
        int i = __shfl_down_sync(all, selected, d, 16);
        if (e < best || (e == best && i < selected)) {
            best = e;
            selected = i;
        }
    }
    int c = __shfl_sync(all, selected, 0, 16);
    float other = __shfl_xor_sync(all, v, 1, 16);
    if ((lane & 1) == 0) output[offset / 2] = encode(v, other, decode(c));
    if (lane == 0) scales[swizzle<k>(row, col)] = static_cast<uint8_t>(c);
    if constexpr (!weight) {
        const int pad_m = ((rows + 127) / 128) * 128;
        for (int pad = row + rows * (lane + 1); pad < pad_m; pad += rows * 16) {
            scales[swizzle<k>(pad, col)] = 0;
        }
    }
}

// Residual MXFP8-rounded NVFP4 split rows: emits main [0..rows-1] and residual [rows..2*rows-1].
template<int k>
__global__ void split_rows(const __nv_bfloat16* in, const float* mul,
                           uint8_t* p, uint8_t* s, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * k) return;
    const int row = i / k, col = (i % k) / 16, lane = i % 16;
    float v = __bfloat162float(in[i]);
    {
        float m = fabsf(v);
        #pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(all, m, d));
        const unsigned bits = __float_as_uint(m);
        const int exp = max(-127, int(bits >> 23) - 135 + int((bits & 0x7fffffu) > 0x600000u));
        const float inv = exp == -127 ? 0.f : __uint_as_float(unsigned(127 - exp) << 23);
        const float scale = __uint_as_float(unsigned(exp + 127) << 23);
        v = static_cast<float>(__nv_fp8_e4m3(__fmul_rn(v, inv))) * scale;
    }
    v *= *mul;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = fabsf(v);
        #pragma unroll
        for (int d = 8; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(all, a, d, 16));
        const int code = max(1, min(126, int(__nv_fp8_e4m3(__fdiv_rn(a, 6.f)).__x)));
        const float sc = decode(code);
        const float v2 = __shfl_xor_sync(all, v, 1, 16);
        const auto q = encode(v, v2, sc);
        const int dst = row + r * rows;
        if (!(lane & 1)) p[(i + r * rows * k) / 2] = q;
        if (!lane) s[swizzle<k>(dst, col)] = code;
        const __half2 h{__nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1)};
        v -= __half22float2(h).x * sc;
    }
    // Zero-pad remaining scale rows up to 128-row boundary
    const int pad_m = ((2 * rows + 127) / 128) * 128;
    for (int pad = row + rows * (lane + 2); pad < pad_m; pad += rows * 16) {
        s[swizzle<k>(pad, col)] = 0;
    }
}

// Fast split_rows variant without redundant zero-pad loop (caller provides pre-zeroed static scale scratch).
template<int k>
__global__ void split_rows_nopad(const __nv_bfloat16* __restrict__ in,
                                 const float* __restrict__ mul,
                                 uint8_t* __restrict__ p,
                                 uint8_t* __restrict__ s,
                                 int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * k) return;
    const int row = i / k, col = (i % k) / 16, lane = i % 16;
    float v = __bfloat162float(in[i]);
    {
        float m = fabsf(v);
        #pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(all, m, d));
        const unsigned bits = __float_as_uint(m);
        const int exp = max(-127, int(bits >> 23) - 135 + int((bits & 0x7fffffu) > 0x600000u));
        const float inv = exp == -127 ? 0.f : __uint_as_float(unsigned(127 - exp) << 23);
        const float scale = __uint_as_float(unsigned(exp + 127) << 23);
        v = static_cast<float>(__nv_fp8_e4m3(__fmul_rn(v, inv))) * scale;
    }
    v *= *mul;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = fabsf(v);
        #pragma unroll
        for (int d = 8; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(all, a, d, 16));
        const int code = max(1, min(126, int(__nv_fp8_e4m3(__fdiv_rn(a, 6.f)).__x)));
        const float sc = decode(code);
        const float v2 = __shfl_xor_sync(all, v, 1, 16);
        const auto q = encode(v, v2, sc);
        const int dst = row + r * rows;
        if (!(lane & 1)) p[(i + r * rows * k) / 2] = q;
        if (!lane) s[swizzle<k>(dst, col)] = code;
        const __half2 h{__nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1)};
        v -= __half22float2(h).x * sc;
    }
}

// Vectorized in-place BF16 resmx add: y[i] = bf16(float(y[i]) + float(y[i + mn])) (exact 0-bit-diff vs y[:m]+y[m:]).
__global__ void resmx_add_bf16_inplace_vec8(__nv_bfloat16* __restrict__ y, int mn) {
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = idx8 * 8;
    if (base >= mn) return;
    const uint4 a4 = *reinterpret_cast<const uint4*>(y + base);
    const uint4 b4 = *reinterpret_cast<const uint4*>(y + base + mn);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a4);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b4);
    uint4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __bfloat1622float2(a2[j]);
        float2 fb = __bfloat1622float2(b2[j]);
        o2[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    }
    *reinterpret_cast<uint4*>(y + base) = o4;
}

// =========================================================================
// Wave 4 (T37) Lossless / Bitwise-Exact Fused Decode Kernels (0 bit diffs):
//   F1: resmx_add([2M, H*512]) + optional per-head RMSNorm + RoPE(64) -> [M, H, 512]
//   F2: q_norm(K=1280) + resmx_pack(mode=3, K=1280) (vec8, 160 threads/CTA)
//   F3: shared_up resmx_add([2M, 4608]) + silu_and_mul(2304) + resmx_pack(mode=3, K=2304)
// =========================================================================

template<int K>
__device__ __forceinline__ void resmx_pack_elem_w4(
    float v, float mul_val, int row, int col_elem, int rows,
    uint8_t* __restrict__ p, uint8_t* __restrict__ s
) {
    const int col = col_elem >> 4;
    const int lane16 = col_elem & 15;
    {
        float m = fabsf(v);
        #pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(all, m, d));
        const unsigned bits = __float_as_uint(m);
        const int exp = max(-127, int(bits >> 23) - 135 + int((bits & 0x7fffffu) > 0x600000u));
        const float inv = exp == -127 ? 0.f : __uint_as_float(unsigned(127 - exp) << 23);
        const float scale = __uint_as_float(unsigned(exp + 127) << 23);
        v = static_cast<float>(__nv_fp8_e4m3(__fmul_rn(v, inv))) * scale;
    }
    v *= mul_val;
    const int i = row * K + col_elem;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = fabsf(v);
        #pragma unroll
        for (int d = 8; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(all, a, d, 16));
        const int code = max(1, min(126, int(__nv_fp8_e4m3(__fdiv_rn(a, 6.f)).__x)));
        const float sc = decode(code);
        const float v2 = __shfl_xor_sync(all, v, 1, 16);
        const uint8_t q = encode(v, v2, sc);
        const int dst = row + r * rows;
        if (!(lane16 & 1)) p[(i + r * rows * K) >> 1] = q;
        if (!lane16) s[swizzle<K>(dst, col)] = static_cast<uint8_t>(code);
        const __half2 h{__nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1)};
        v -= __half22float2(h).x * sc;
    }
}

template<bool APPLY_NORM, typename PosT>
__global__ __launch_bounds__(256, 4)
void fused_resmx_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ q_2m,   // [2*M, H*512]
    __nv_bfloat16* __restrict__ q_out,        // [M, H*512]
    const float* __restrict__ freqs_cis,      // [max_pos, 64]
    const PosT* __restrict__ positions,       // [M]
    int M, int H, int out_stride_batch, float eps
) {
    constexpr int HEAD_DIM = 512;
    constexpr int ROPE_DIM = 64;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int work_id = blockIdx.x * 8 + warp_id;
    if (work_id >= M * H) return;

    const int batch_id = work_id / H;
    const int head_id = work_id % H;
    const int64_t mn = static_cast<int64_t>(M) * H * HEAD_DIM;
    const int64_t in_off = (static_cast<int64_t>(batch_id) * H + head_id) * HEAD_DIM;
    const __nv_bfloat16* p_a = q_2m + in_off;
    const __nv_bfloat16* p_b = p_a + mn;
    __nv_bfloat16* p_out = q_out + static_cast<int64_t>(batch_id) * out_stride_batch + head_id * HEAD_DIM;

    const int32_t pos = static_cast<int32_t>(positions[batch_id]);
    const float2 freq = *reinterpret_cast<const float2*>(freqs_cis + static_cast<int64_t>(pos) * ROPE_DIM + lane_id * 2);

    uint4 v[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int elem_base = (i * 32 + lane_id) * 8;
        const uint4 a4 = *reinterpret_cast<const uint4*>(p_a + elem_base);
        const uint4 b4 = *reinterpret_cast<const uint4*>(p_b + elem_base);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b4);
        uint4 s4;
        __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&s4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(a2[j]);
            float2 fb = __bfloat1622float2(b2[j]);
            s2[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        v[i] = s4;
    }

    if constexpr (APPLY_NORM) {
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = __bfloat162float(bp[j]);
                ss += x * x;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(all, ss, d);
        const float nf = rsqrtf(ss / 512.0f + eps);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(&v[i]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                bp[j] = __float2bfloat16_rn(__bfloat162float(bp[j]) * nf);
            }
        }
    }

    __shared__ uint4 s_rope[8][8];
    const bool is_rope_lane = lane_id >= 24;
    *reinterpret_cast<uint4*>(p_out + lane_id * 8) = v[0];
    if (is_rope_lane) {
        s_rope[warp_id][lane_id - 24] = v[1];
    } else {
        *reinterpret_cast<uint4*>(p_out + (32 + lane_id) * 8) = v[1];
    }
    __syncwarp();

    const __nv_bfloat162 elem = reinterpret_cast<const __nv_bfloat162*>(s_rope[warp_id])[lane_id];
    const float2 xy = __bfloat1622float2(elem);
    const float out_r = xy.x * freq.x - xy.y * freq.y;
    const float out_i = xy.x * freq.y + xy.y * freq.x;
    reinterpret_cast<__nv_bfloat162*>(p_out + 448)[lane_id] = __floats2bfloat162_rn(out_r, out_i);
}

template<bool WRITE_BF16>
__global__ __launch_bounds__(160, 4)
void fused_qnorm_resmx_pack_1280_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ mul,
    __nv_bfloat16* __restrict__ y_bf16,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scales,
    int rows, int x_stride, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int col_base = tid * 8;

    const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * x_stride + col_base);
    const uint4 wv = *reinterpret_cast<const uint4*>(w + col_base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float fx[8], fw[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(x2[j]);
        float2 b = __bfloat1622float2(w2[j]);
        fx[2*j] = a.x; fx[2*j+1] = a.y;
        fw[2*j] = b.x; fw[2*j+1] = b.y;
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, ss));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(all, ss, d);
    __shared__ float s_w[5];
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4];
        s_w[0] = rsqrtf(tot / 1280.0f + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    const float mul_val = *mul;

    float v[8];
    uint4 yo;
    __nv_bfloat162* yo2 = reinterpret_cast<__nv_bfloat162*>(&yo);
    float local_m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fx[2*j] * inv_rms * fw[2*j], fx[2*j+1] * inv_rms * fw[2*j+1]);
        yo2[j] = b2;
        float2 f2 = __bfloat1622float2(b2);
        v[2*j] = f2.x; v[2*j+1] = f2.y;
        local_m = fmaxf(local_m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    if constexpr (WRITE_BF16) {
        *reinterpret_cast<uint4*>(y_bf16 + static_cast<int64_t>(row) * 1280 + col_base) = yo;
    }

    local_m = fmaxf(local_m, __shfl_xor_sync(all, local_m, 2));
    local_m = fmaxf(local_m, __shfl_xor_sync(all, local_m, 1));
    const unsigned bits = __float_as_uint(local_m);
    const int exp = max(-127, int(bits >> 23) - 135 + int((bits & 0x7fffffu) > 0x600000u));
    const float inv = exp == -127 ? 0.f : __uint_as_float(unsigned(127 - exp) << 23);
    const float scale = __uint_as_float(unsigned(exp + 127) << 23);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = static_cast<float>(__nv_fp8_e4m3(__fmul_rn(v[j], inv))) * scale * mul_val;
    }

    const int blk16 = col_base >> 4;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(v[j]));
        a = fmaxf(a, __shfl_xor_sync(all, a, 1));
        const int code = max(1, min(126, int(__nv_fp8_e4m3(__fdiv_rn(a, 6.f)).__x)));
        const float sc = decode(code);
        uint32_t packed4 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t q = encode(v[2*j], v[2*j+1], sc);
            packed4 |= (static_cast<uint32_t>(q) << (j * 8));
            const __half2 h{__nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1)};
            const float2 u = __half22float2(h);
            v[2*j] -= u.x * sc;
            v[2*j+1] -= u.y * sc;
        }
        const int dst = row + r * rows;
        *reinterpret_cast<uint32_t*>(payload + (static_cast<int64_t>(dst) * 1280 + col_base) / 2) = packed4;
        if ((tid & 1) == 0) {
            scales[swizzle<1280>(dst, blk16)] = static_cast<uint8_t>(code);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void fused_shared_resmx_swiglu_pack_2304_kernel(
    const __nv_bfloat16* __restrict__ y_2m,
    const float* __restrict__ mul,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scales,
    int rows
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * 2304) return;
    const int row = i / 2304;
    const int col_elem = i % 2304;
    const int64_t mn4608 = static_cast<int64_t>(rows) * 4608;
    const int64_t g_off = static_cast<int64_t>(row) * 4608 + col_elem;
    const int64_t u_off = g_off + 2304;

    float g = __bfloat162float(__float2bfloat16_rn(__bfloat162float(y_2m[g_off]) + __bfloat162float(y_2m[g_off + mn4608])));
    float u = __bfloat162float(__float2bfloat16_rn(__bfloat162float(y_2m[u_off]) + __bfloat162float(y_2m[u_off + mn4608])));
    float sig = 1.0f / (1.0f + __expf(-g));
    __nv_bfloat16 act_b = __float2bfloat16_rn((g * sig) * u);

    resmx_pack_elem_w4<2304>(__bfloat162float(act_b), *mul, row, col_elem, rows, payload, scales);
}
__global__ __launch_bounds__(256, 4)
void fused_shared_resmx_swiglu_clamp_pack_2304_kernel(
    const __nv_bfloat16* __restrict__ y_2m,
    const float* __restrict__ mul,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scales,
    int rows,
    float limit
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * 2304) return;
    const int row = i / 2304;
    const int col_elem = i % 2304;
    const int64_t mn4608 = static_cast<int64_t>(rows) * 4608;
    const int64_t g_off = static_cast<int64_t>(row) * 4608 + col_elem;
    const int64_t u_off = g_off + 2304;

    __nv_bfloat16 gb = __float2bfloat16_rn(__bfloat162float(y_2m[g_off]) + __bfloat162float(y_2m[g_off + mn4608]));
    __nv_bfloat16 ub = __float2bfloat16_rn(__bfloat162float(y_2m[u_off]) + __bfloat162float(y_2m[u_off + mn4608]));
    const __nv_bfloat16 lim_hi = __float2bfloat16_rn(limit);
    const __nv_bfloat16 lim_lo = __float2bfloat16_rn(-limit);
    gb = __hmin(gb, lim_hi);
    ub = __hmin(__hmax(ub, lim_lo), lim_hi);
    float g = __bfloat162float(gb);
    float u = __bfloat162float(ub);
    float sig = 1.0f / (1.0f + __expf(-g));
    __nv_bfloat16 act_b = __float2bfloat16_rn((g * sig) * u);

    resmx_pack_elem_w4<2304>(__bfloat162float(act_b), *mul, row, col_elem, rows, payload, scales);
}
}  // namespace

template<int k>
int launch_k(const __nv_bfloat16* x, const float* mul, uint8_t* q, uint8_t* s,
             int m, int mode, cudaStream_t stream) {
    if (m <= 0 || (m * k) % 128 != 0) return cudaErrorInvalidValue;
    int blocks = (m * k) / 128;
    if (mode == 0) {
        search<k, true><<<blocks, 128, 0, stream>>>(x, mul, q, s, m);
    } else if (mode == 1 && m <= 128) {
        search<k, false><<<blocks, 128, 0, stream>>>(x, mul, q, s, m);
    } else if (mode == 2 && m <= 128) {
        split_rows<k><<<blocks, 128, 0, stream>>>(x, mul, q, s, m);
    } else if (mode == 3 && m <= 128 && (m * k) % 256 == 0) {
        split_rows_nopad<k><<<(m * k) / 256, 256, 0, stream>>>(x, mul, q, s, m);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" int proj_pack_flex(const __nv_bfloat16* x, const float* mul,
                              uint8_t* q, uint8_t* s, int m, int k, int mode,
                              cudaStream_t stream) {
    if (k == 1280) return launch_k<1280>(x, mul, q, s, m, mode, stream);
    if (k == 8192) return launch_k<8192>(x, mul, q, s, m, mode, stream);
    if (k == 5120) return launch_k<5120>(x, mul, q, s, m, mode, stream);
    if (k == 2304) return launch_k<2304>(x, mul, q, s, m, mode, stream);
    return cudaErrorInvalidValue;
}

extern "C" int proj_resmx_add_inplace(__nv_bfloat16* y, int mn, cudaStream_t stream) {
    if (mn <= 0 || (mn & 7) != 0) return cudaErrorInvalidValue;
    const int n8 = mn >> 3;
    constexpr int threads = 256;
    const int blocks = (n8 + threads - 1) / threads;
    resmx_add_bf16_inplace_vec8<<<blocks, threads, 0, stream>>>(y, mn);
    return cudaGetLastError();
}

extern "C" int proj_fused_resmx_q_norm_rope(
    const __nv_bfloat16* q_2m, __nv_bfloat16* q_out, const float* freqs_cis,
    const void* positions, int pos_is_i64, int M, int H, int out_stride_batch,
    int apply_norm, float eps, cudaStream_t stream
) {
    if (M <= 0 || H <= 0) return cudaErrorInvalidValue;
    const int blocks = (M * H + 7) / 8;
    if (apply_norm) {
        if (pos_is_i64)
            fused_resmx_q_norm_rope_kernel<true, int64_t><<<blocks, 256, 0, stream>>>(q_2m, q_out, freqs_cis, (const int64_t*)positions, M, H, out_stride_batch, eps);
        else
            fused_resmx_q_norm_rope_kernel<true, int32_t><<<blocks, 256, 0, stream>>>(q_2m, q_out, freqs_cis, (const int32_t*)positions, M, H, out_stride_batch, eps);
    } else {
        if (pos_is_i64)
            fused_resmx_q_norm_rope_kernel<false, int64_t><<<blocks, 256, 0, stream>>>(q_2m, q_out, freqs_cis, (const int64_t*)positions, M, H, out_stride_batch, eps);
        else
            fused_resmx_q_norm_rope_kernel<false, int32_t><<<blocks, 256, 0, stream>>>(q_2m, q_out, freqs_cis, (const int32_t*)positions, M, H, out_stride_batch, eps);
    }
    return cudaGetLastError();
}

extern "C" int proj_fused_qnorm_resmx_pack_1280(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const float* mul,
    __nv_bfloat16* y_bf16, uint8_t* payload, uint8_t* scales,
    int rows, int x_stride, float eps, int write_bf16, cudaStream_t stream
) {
    if (rows <= 0 || rows > 128) return cudaErrorInvalidValue;
    if (write_bf16)
        fused_qnorm_resmx_pack_1280_vec8_kernel<true><<<rows, 160, 0, stream>>>(x, w, mul, y_bf16, payload, scales, rows, x_stride, eps);
    else
        fused_qnorm_resmx_pack_1280_vec8_kernel<false><<<rows, 160, 0, stream>>>(x, w, mul, y_bf16, payload, scales, rows, x_stride, eps);
    return cudaGetLastError();
}

extern "C" int proj_fused_shared_resmx_swiglu_pack_2304(
    const __nv_bfloat16* y_2m, const float* mul, uint8_t* payload, uint8_t* scales,
    int rows, cudaStream_t stream
) {
    if (rows <= 0 || rows > 128) return cudaErrorInvalidValue;
    const int blocks = (rows * 2304) / 256;
    fused_shared_resmx_swiglu_pack_2304_kernel<<<blocks, 256, 0, stream>>>(y_2m, mul, payload, scales, rows);
    return cudaGetLastError();
}

extern "C" int proj_fused_shared_resmx_swiglu_clamp_pack_2304(
    const __nv_bfloat16* y_2m, const float* mul, uint8_t* payload, uint8_t* scales,
    int rows, float limit, cudaStream_t stream
) {
    if (rows <= 0 || rows > 128) return cudaErrorInvalidValue;
    const int blocks = (rows * 2304) / 256;
    fused_shared_resmx_swiglu_clamp_pack_2304_kernel<<<blocks, 256, 0, stream>>>(
        y_2m, mul, payload, scales, rows, limit
    );
    return cudaGetLastError();
}
