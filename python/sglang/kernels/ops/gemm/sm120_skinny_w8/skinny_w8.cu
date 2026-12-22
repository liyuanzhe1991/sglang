// Skinny-M BF16 GEMM for SM120 (RTX 6000D): out[M, N] (bf16) = x[M, K] (bf16) x w[N, K]^T (bf16), M <= 64.
//   Replaces cuBLAS's SM80 cutlass wmma kernels for the small decode projections of the TP8 GLM-5.3 decode path.
// Derived from skinny_fp8.cu (same stream-K, fixed-order last-CTA reduction, register-streamed pre-shuffled weights, PDL):
// * swap-AB mma.sync m16n8k16 bf16: weight rows are the MMA M dimension (16 per warp, 128 per CTA tile), tokens N (NT x 8).
// * Weights pre-shuffled into fragment order: per (128-row tile, 128-K block) unit a warp owns 8 x 512 B, lane-contiguous.
// * K inside each 16-K MMA step is permuted identically in A and B (logical k 2c,2c+1 -> natural 4c,4c+1; 2c+8,2c+9 ->
//   4c+2,4c+3) so a lane's B fragment is one 8-byte shared load.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace skinny_bf16 {

constexpr int kWarps = 8;
constexpr int kTS = 8;  // 16-K MMA steps per unit
constexpr int kThreads = kWarps * 32;
constexpr int kRows = kWarps * 16;  // weight rows per tile
constexpr int kBK = 128;            // K per unit (one scale block)
constexpr int kMaxGrid = 1024;

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// two e4m3 (low byte first) -> bf16x2, exact (e4m3 is representable in f16 and bf16)
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t v) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<uint16_t>(v)));
    const __half2 hh = *reinterpret_cast<const __half2 *>(&h);
    const float2 f = __half22float2(hh);
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t *>(&b);
}

__device__ __forceinline__ uint4 ld_stream(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async4(void *dst, const void *src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(d), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }


// first unit of CTA i, and the CTA owning unit u (largest i with start(i) <= u)
__device__ __forceinline__ int unit_start(int i, int U, int G) { return static_cast<int>((int64_t)i * U / G); }
__device__ __forceinline__ int cta_of(int u, int U, int G) {
    return static_cast<int>(((int64_t)(u + 1) * G - 1) / U);
}

template <int NT, int D>
struct Smem {
    static constexpr int MP = NT * 8;
    static constexpr int kX = MP * kBK * 2;        // bf16 token rows of one unit (256 B per row)
    static constexpr int kStage = kX;
    static constexpr int kStages = D + 1;
    static constexpr int kBytes = kStages * kStage + 16 + 4 * kMaxGrid;
};

// D: units of weights (registers) and token rows (shared memory) in flight ahead of the one being computed.
// (Tried and dropped: a thread-block-cluster variant reducing each tile's K split through distributed shared memory
// was slower than stream-K at every shape but N = 1024.)
// W8: weights are e4m3 with one fp32 scale per unit (wsc[u]); a lane's 4 x 16 B per unit hold the A fragments of two
// 16-K steps each, converted exactly to bf16 in registers (e4m3 -> f16x2 -> f32 -> bf16x2); the unit's MMAs go into a
// partial accumulator that is scaled into acc once per unit.
template <int NT, int D, bool W8>
__global__ void __launch_bounds__(kThreads, 1)
    skinny_bf16_kernel(const uint4 *__restrict__ wq, const float *__restrict__ wsc, const __nv_bfloat16 *__restrict__ xq, int ldx,
                       __nv_bfloat16 *__restrict__ out, float *__restrict__ ws,
                      int *__restrict__ cnt, int M, int N, int K) {
    constexpr int MP = NT * 8;
    extern __shared__ __align__(128) uint8_t smem[];
    using SM = Smem<NT, D>;
    constexpr int S = SM::kStages;
    int *s_flag = reinterpret_cast<int *>(smem + S * SM::kStage);
    int *s_slot = s_flag + 4;  // kMaxGrid ints

    const int KB = K / kBK, R = (N + kRows - 1) / kRows, U = R * KB, G = gridDim.x;
    const int cta = blockIdx.x;
    const int u0 = unit_start(cta, U, G), u1 = unit_start(cta + 1, U, G);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;

    // weights of unit u for this warp: (u * kWarps + warp) * 256 uint4, step t at +32 t, lane at +lane
    constexpr int kWL = W8 ? kTS / 2 : kTS;  // uint4 per lane per unit
    auto load_w = [&](uint4 (&w)[kWL], int u) {
        const uint4 *p = wq + ((int64_t)u * kWarps + warp) * (32 * kWL) + lane;
#pragma unroll
        for (int t = 0; t < kWL; ++t) w[t] = ld_stream(p + 32 * t);
    };
    auto fill_x = [&](int stage, int u) {
        const int kb = u % KB;
        uint8_t *sx = smem + stage * SM::kStage;
        for (int q = tid; q < MP * 16; q += kThreads) {
            const int tok = q / 16, ch = q % 16;
            const bool ok = tok < M;
            cp_async16(sx + tok * (2 * kBK) + ((ch ^ ((tok & 3) << 1)) * 16),
                       xq + (int64_t)(ok ? tok : 0) * ldx + kb * kBK + ch * 8, ok);
        }
    };

    uint4 wr[S][kWL];
    float acc[NT][4];
#pragma unroll
    for (int s = 0; s < NT; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.f;

#pragma unroll
    for (int d = 0; d < D; ++d)
        if (u0 + d < u1) load_w(wr[d], u0 + d);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (u0 >= u1) return;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        if (u0 + d < u1) fill_x(d, u0 + d);
        cp_async_commit();
    }

    int seg_start = u0;
    auto compute = [&](const uint4 (&w)[kWL], int stage, int u) {
        const uint8_t *sx = smem + stage * SM::kStage;
        if constexpr (!W8) {
#pragma unroll
            for (int t = 0; t < kTS; ++t) {
                // natural k t*16 + 4c .. 4c+3 = bytes t*32 + 8c: 16-B chunk 2t + (c >> 1), half c & 1
                const int off = (((2 * t + (c >> 1)) ^ ((g & 3) << 1)) * 16) + (c & 1) * 8;
#pragma unroll
                for (int s = 0; s < NT; ++s) {
                    const uint2 b = *reinterpret_cast<const uint2 *>(sx + (s * 8 + g) * (2 * kBK) + off);
                    mma_bf16(acc[s], w[t], b.x, b.y);
                }
            }
        } else {
            float part[NT][4];
#pragma unroll
            for (int s = 0; s < NT; ++s) part[s][0] = part[s][1] = part[s][2] = part[s][3] = 0.f;
#pragma unroll
            for (int t = 0; t < kTS; ++t) {
                const uint4 &q = w[t / 2];
                const uint32_t lo = (t & 1) ? q.z : q.x, hi = (t & 1) ? q.w : q.y;
                uint4 a;
                a.x = e4m3x2_to_bf16x2(lo & 0xFFFFu);
                a.y = e4m3x2_to_bf16x2(lo >> 16);
                a.z = e4m3x2_to_bf16x2(hi & 0xFFFFu);
                a.w = e4m3x2_to_bf16x2(hi >> 16);
                const int off = (((2 * t + (c >> 1)) ^ ((g & 3) << 1)) * 16) + (c & 1) * 8;
#pragma unroll
                for (int s = 0; s < NT; ++s) {
                    const uint2 b = *reinterpret_cast<const uint2 *>(sx + (s * 8 + g) * (2 * kBK) + off);
                    mma_bf16(part[s], a, b.x, b.y);
                }
            }
            const float sc = __ldg(wsc + u);
#pragma unroll
            for (int s = 0; s < NT; ++s)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[s][e] = fmaf(part[s][e], sc, acc[s][e]);
        }
    };
    // tile r covered by this CTA's units [s, e]: write it, or hand it to the reduction
    auto finish_tile = [&](int s_unit, int e_unit) {
        const int r = s_unit / KB;
        const int row0 = r * kRows;
        const bool whole = (s_unit % KB == 0) && ((e_unit + 1) % KB == 0);
        if (whole) {
#pragma unroll
            for (int s = 0; s < NT; ++s)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int n = row0 + warp * 16 + g + h * 8;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int tok = s * 8 + 2 * c + q;
                        if (tok < M && n < N) out[(int64_t)tok * N + n] = __float2bfloat16_rn(acc[s][h * 2 + q]);
                    }
                }
            return;
        }
        // partial: slot 2*cta (this tile is the CTA's first) or 2*cta+1 (its last); layout [slot][token][128 rows]
        const int slot = 2 * cta + (s_unit == u0 ? 0 : 1);
        float *p = ws + (int64_t)slot * MP * kRows;
#pragma unroll
        for (int s = 0; s < NT; ++s)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    __stcg(p + (s * 8 + 2 * c + q) * kRows + warp * 16 + g + h * 8, acc[s][h * 2 + q]);
        const int first = cta_of(r * KB, U, G), last = cta_of(r * KB + KB - 1, U, G);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(cnt + r, 1);
            *s_flag = (prev == last - first);
            if (prev == last - first) cnt[r] = 0;
        }
        __syncthreads();
        if (!*s_flag) return;
        __threadfence();
        // slot offsets of the tile's contributors, in CTA order (the fixed summation order)
        const int nsl = last - first + 1;
        for (int j = tid; j < nsl; j += kThreads) {
            const int cj = first + j;
            s_slot[j] = (2 * cj + (unit_start(cj, U, G) >= r * KB ? 0 : 1)) * MP * kRows;
        }
        __syncthreads();
        // float4 along rows; kE elements per thread per round, 2 slots per inner step: 2 * kE loads in flight
        constexpr int kE = 4;
        const int total4 = MP * kRows / 4;
        for (int base = tid; base < total4; base += kE * kThreads) {
            float4 v[kE];
#pragma unroll
            for (int q = 0; q < kE; ++q) v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            int j = 0;
            for (; j + 1 < nsl; j += 2) {
                float4 a[kE], b[kE];
#pragma unroll
                for (int q = 0; q < kE; ++q) {
                    const int e = base + q * kThreads;
                    if (e < total4) {
                        a[q] = __ldcg(reinterpret_cast<const float4 *>(ws + s_slot[j]) + e);
                        b[q] = __ldcg(reinterpret_cast<const float4 *>(ws + s_slot[j + 1]) + e);
                    }
                }
#pragma unroll
                for (int q = 0; q < kE; ++q) {
                    v[q].x += a[q].x; v[q].y += a[q].y; v[q].z += a[q].z; v[q].w += a[q].w;
                    v[q].x += b[q].x; v[q].y += b[q].y; v[q].z += b[q].z; v[q].w += b[q].w;
                }
            }
            if (j < nsl) {
#pragma unroll
                for (int q = 0; q < kE; ++q) {
                    const int e = base + q * kThreads;
                    if (e < total4) {
                        const float4 a = __ldcg(reinterpret_cast<const float4 *>(ws + s_slot[j]) + e);
                        v[q].x += a.x; v[q].y += a.y; v[q].z += a.z; v[q].w += a.w;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < kE; ++q) {
                const int e = base + q * kThreads;
                const int tok = e * 4 / kRows, n = row0 + e * 4 % kRows;
                if (e < total4 && tok < M && n < N) {
                    __nv_bfloat162 lo = __floats2bfloat162_rn(v[q].x, v[q].y), hi = __floats2bfloat162_rn(v[q].z, v[q].w);
                    uint2 pk;
                    pk.x = *reinterpret_cast<uint32_t *>(&lo);
                    pk.y = *reinterpret_cast<uint32_t *>(&hi);
                    *reinterpret_cast<uint2 *>(out + (int64_t)tok * N + n) = pk;
                }
            }
        }
    };

    auto step = [&](auto slot_c, int u) {
        constexpr int slot = decltype(slot_c)::value;
        const int stage = slot;  // units are taken S at a time, so the stage of unit u0 + i is i % S as well
        if (u + D < u1) {
            load_w(wr[(slot + D) % S], u + D);
            fill_x((stage + D) % S, u + D);
        }
        cp_async_commit();
        cp_async_wait<D>();
        __syncthreads();
        compute(wr[slot], stage, u);
        __syncthreads();
        if ((u + 1) % KB == 0 || u + 1 == u1) {
            if (u + 1 == u1) asm volatile("griddepcontrol.launch_dependents;");
            finish_tile(seg_start, u);
            seg_start = u + 1;
#pragma unroll
            for (int s = 0; s < NT; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.f;
        }
    };
    for (int u = u0; u < u1; u += S) {
        step(std::integral_constant<int, 0>{}, u);
        if (u + 1 < u1) step(std::integral_constant<int, 1 % S>{}, u + 1);
        if constexpr (S > 2) if (u + 2 < u1) step(std::integral_constant<int, 2 % S>{}, u + 2);
        if constexpr (S > 3) if (u + 3 < u1) step(std::integral_constant<int, 3 % S>{}, u + 3);
    }
}

}  // namespace skinny_bf16

// ---------------------------------------------------------------- host
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

template <int NT, int D, bool W8>
static void launch(const torch::Tensor &wq, const float *wsc, const torch::Tensor &xq, torch::Tensor &out, torch::Tensor &ws,
                   torch::Tensor &cnt, int M, int N, int K, int grid, bool pdl) {
    auto kern = skinny_bf16::skinny_bf16_kernel<NT, D, W8>;
    constexpr int smem = skinny_bf16::Smem<NT, D>::kBytes;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(skinny_bf16::kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4 *>(wq.data_ptr()), wsc,
                                   reinterpret_cast<const __nv_bfloat16 *>(xq.data_ptr()), (int)xq.stride(0),
                                   reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), ws.data_ptr<float>(),
                                   cnt.data_ptr<int>(), M, N, K) == cudaSuccess,
                "skinny_bf16 launch failed");
}

// x [M, K] bf16, row stride ldx (16-B aligned rows, unit stride in K); wq pre-shuffled; out [M, N] bf16 contiguous;
// ws fp32 >= 2 * grid * 8 * NT * 128; cnt int32 >= ceil(N/128), zero on first use.
// wsc: empty for bf16 weights; fp32 [ceil(N/128) * K/128] for e4m3 weights (W8A16)
void gemm(torch::Tensor x, torch::Tensor wq, torch::Tensor wsc, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
          int64_t N, int64_t K, int64_t grid, bool pdl, int64_t depth) {
    const bool w8 = wsc.numel() > 0;
    const float *sp = w8 ? wsc.data_ptr<float>() : nullptr;
    const int M = x.size(0);
    TORCH_CHECK(M >= 1 && M <= 64, "skinny_bf16: M must be in [1, 64]");
    TORCH_CHECK(K % 128 == 0 && N % 4 == 0 && x.size(1) == K, "skinny_bf16: K % 128, N % 4");
    TORCH_CHECK(x.stride(1) == 1 && x.stride(0) % 8 == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
                "skinny_bf16: x rows must be 16-B aligned");
    TORCH_CHECK(out.is_contiguous() && x.scalar_type() == at::kBFloat16, "skinny_bf16: operands");
    const int NT = (M + 7) / 8;
    TORCH_CHECK(grid >= 1 && grid <= skinny_bf16::kMaxGrid, "skinny_bf16: grid");
    TORCH_CHECK(ws.numel() >= (int64_t)2 * grid * 8 * NT * 128, "skinny_bf16: workspace too small");
#define SKB_CASE(T)                                                                          \
    if (NT <= T) {                                                                           \
        if (w8) {                                                                            \
            if (depth == 2) return launch<T, 2, true>(wq, sp, x, out, ws, cnt, M, N, K, grid, pdl); \
            return launch<T, 1, true>(wq, sp, x, out, ws, cnt, M, N, K, grid, pdl);          \
        }                                                                                    \
        if (depth == 2) return launch<T, 2, false>(wq, sp, x, out, ws, cnt, M, N, K, grid, pdl); \
        return launch<T, 1, false>(wq, sp, x, out, ws, cnt, M, N, K, grid, pdl);             \
    }
    SKB_CASE(1) SKB_CASE(2) SKB_CASE(4) SKB_CASE(6) SKB_CASE(8)
#undef SKB_CASE
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
