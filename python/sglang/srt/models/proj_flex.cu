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
