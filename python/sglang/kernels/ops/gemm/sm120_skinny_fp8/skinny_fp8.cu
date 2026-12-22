// Skinny-M block-FP8 GEMM for SM120 (RTX 6000D): out[M, N] (bf16) = xq[M, K] (e4m3, UE8M0 scale per token per 128 K)
//   x wq[N, K]^T (e4m3, UE8M0 scale per 128 x 128 block), M <= 192. Same operands as the DeepGEMM call the engine makes
//   (deepgemm_w8a8_block_fp8_linear_with_fallback with act_scale_ue8m0), for the verify rows of speculative decode.
//
// Weight-bandwidth bound at M <= ~128, so the design streams each weight byte once at full bandwidth:
// * swap-AB mma.sync: weight rows are the MMA M dimension (16 per warp, 128 per CTA = one weight-scale block row),
//   tokens the N dimension (NT sub-tiles of 8). Each weight fragment feeds NT MMAs.
// * Weights are pre-shuffled at load (prepare_weight) into fragment order, so a warp's 2 KB per 128-K block is
//   contiguous and each lane loads 4 x 16 B straight into A registers; register double buffer, one unit ahead.
//   Weights do not depend on the previous kernel, so the first unit is loaded before griddepcontrol.wait (PDL).
// * Scales are applied inside the MMA (kind::mxf8f6f4.block_scale, scale_vec::1X, ue8m0): exact, no promotion pass.
// * Stream-K over units (128-row tile, 128-K block): a persistent grid of one CTA per SM takes a contiguous unit range,
//   so every SM streams the same number of weight bytes. A tile split over CTAs is reduced by the CTA that arrives
//   last, summing all partials in a fixed order (deterministic, no atomics on data); counters reset themselves.
// * K inside each 32-K MMA step is permuted identically in A and B (natural k 8c..8c+7 -> lane c's b0, b1) so a lane's
//   B fragment is one 8-byte shared load; the token rows in shared memory are XOR-swizzled (conflict-free).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace skinny_fp8 {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRows = kWarps * 16;  // weight rows per tile
constexpr int kBK = 128;            // K per unit (one scale block)
constexpr int kMaxGrid = 1024;

__device__ __forceinline__ void mma_fp8(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"(uint16_t{0}), "h"(uint16_t{0}),
          "r"(sfb), "h"(uint16_t{0}), "h"(uint16_t{0}));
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

__device__ __forceinline__ uint32_t ue8m0_x4(float s) { return ((__float_as_uint(s) >> 23) & 0xFFu) * 0x01010101u; }

// first unit of CTA i, and the CTA owning unit u (largest i with start(i) <= u)
__device__ __forceinline__ int unit_start(int i, int U, int G) { return static_cast<int>((int64_t)i * U / G); }
__device__ __forceinline__ int cta_of(int u, int U, int G) {
    return static_cast<int>(((int64_t)(u + 1) * G - 1) / U);
}

template <int NT, int D, bool FQ = false>
struct Smem {
    static constexpr int MP = NT * 8;
    static constexpr int kX = MP * kBK;            // e4m3 token rows of one unit
    static constexpr int kRaw = FQ ? MP * kBK * 2 : 0;  // FQ: raw bf16 token rows of the unit (cp.async staging)
    static constexpr int kStage = kX + MP * 4 + kRaw;   // + fp32 scales (+ raw)
    static constexpr int kStages = D + 1;
    static constexpr int kBytes = kStages * kStage + 16 + 4 * kMaxGrid;
};

// D: units of weights (registers) and token rows (shared memory) in flight ahead of the one being computed.
// (Tried and dropped: a thread-block-cluster variant reducing each tile's K split through distributed shared memory
// was slower than stream-K at every shape but N = 1024.)
template <int NT, int D, bool FQ>
__global__ void __launch_bounds__(kThreads, 1)
    skinny_fp8_kernel(const uint4 *__restrict__ wq, const uint8_t *__restrict__ wsc, const uint8_t *__restrict__ xq,
                      const float *__restrict__ xs, __nv_bfloat16 *__restrict__ out, float *__restrict__ ws,
                      int *__restrict__ cnt, int M, int N, int K) {
    constexpr int MP = NT * 8;
    extern __shared__ __align__(128) uint8_t smem[];
    using SM = Smem<NT, D, FQ>;
    constexpr int S = SM::kStages;
    int *s_flag = reinterpret_cast<int *>(smem + S * SM::kStage);
    int *s_slot = s_flag + 4;  // kMaxGrid ints

    const int KB = K / kBK, R = (N + kRows - 1) / kRows, U = R * KB, G = gridDim.x;
    const int cta = blockIdx.x;
    const int u0 = unit_start(cta, U, G), u1 = unit_start(cta + 1, U, G);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;

    // weights of unit u for this warp: (u * kWarps + warp) * 128 uint4, step t at +32 t, lane at +lane
    auto load_w = [&](uint4 (&w)[4], int u) {
        const uint4 *p = wq + ((int64_t)u * kWarps + warp) * 128 + lane;
#pragma unroll
        for (int t = 0; t < 4; ++t) w[t] = ld_stream(p + 32 * t);
    };
    auto fill_x = [&](int stage, int u) {
        const int kb = u % KB;
        uint8_t *sx = smem + stage * SM::kStage;
        float *ss = reinterpret_cast<float *>(sx + SM::kX);
        if constexpr (FQ) {
            // Fused activation quant (SGLANG_X_SKINNY_FP8_FUSEDQ): xq holds BF16 x [M, K]; stage the unit's raw rows
            // (16 x 16 B per token) asynchronously like the e4m3 path; quant_stage() quantises them before compute.
            const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(xq);
            uint8_t *raw = sx + SM::kX + MP * 4;
            for (int q = tid; q < MP * 16; q += kThreads) {
                const int tok = q / 16, ch = q % 16;
                const bool ok = tok < M;
                cp_async16(raw + tok * (kBK * 2) + ch * 16, xb + (int64_t)(ok ? tok : 0) * K + kb * kBK + ch * 8, ok);
            }
            return;
        }
        for (int q = tid; q < MP * 8; q += kThreads) {
            const int tok = q / 8, ch = q % 8;
            const bool ok = tok < M;
            cp_async16(sx + tok * kBK + ((ch ^ ((tok & 3) << 1)) * 16),
                       xq + (int64_t)(ok ? tok : 0) * K + kb * kBK + ch * 16, ok);
        }
        if (tid < MP) cp_async4(ss + tid, xs + (int64_t)(tid < M ? tid : 0) * KB + kb, tid < M);
    };

    uint4 wr[S][4];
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

    // FQ: same arithmetic as per_token_group_quant_8bit_v2 (group 128, UE8M0): amax = max(1e-10, max|x|),
    // e = log2ceil(amax * (1/448)), q = satfinite e4m3(clamp(x * 2^-e, +-448)), scale stored as 2^e; 16 threads per token.
    auto quant_stage = [&](int stage) {
        uint8_t *sx = smem + stage * SM::kStage;
        float *ss = reinterpret_cast<float *>(sx + SM::kX);
        const uint8_t *raw = sx + SM::kX + MP * 4;
        constexpr float kInv448 = 1.0f / 448.0f;
        for (int base = 0; base < MP; base += kThreads / 16) {
            const int tok = base + tid / 16, j = tid % 16;
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok < MP) rv = *reinterpret_cast<const uint4 *>(raw + tok * (kBK * 2) + j * 16);
            const __nv_bfloat16 *v = reinterpret_cast<const __nv_bfloat16 *>(&rv);
            float f[8];
            float amax = 1e-10f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i] = __bfloat162float(v[i]);
                amax = fmaxf(amax, fabsf(f[i]));
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint32_t bits = __float_as_uint(amax * kInv448);
            const int e = static_cast<int>((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u);
            const float sc = __uint_as_float(static_cast<uint32_t>(-e + 127) << 23);
            uint2 pk;
            __nv_fp8x2_storage_t *pq = reinterpret_cast<__nv_fp8x2_storage_t *>(&pk);
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                float2 t2 = make_float2(__fmul_rn(f[i], sc), __fmul_rn(f[i + 1], sc));
                t2.x = fminf(fmaxf(t2.x, -448.f), 448.f);
                t2.y = fminf(fmaxf(t2.y, -448.f), 448.f);
                pq[i / 2] = __nv_cvt_float2_to_fp8x2(t2, __NV_SATFINITE, __NV_E4M3);
            }
            if (tok < MP) {
                const bool ok = tok < M;
                if (!ok) pk = make_uint2(0u, 0u);
                const int ch = j / 2, half = j % 2;
                *reinterpret_cast<uint2 *>(sx + tok * kBK + ((ch ^ ((tok & 3) << 1)) * 16) + half * 8) = pk;
                if (j == 0) ss[tok] = ok ? __uint_as_float(static_cast<uint32_t>(e + 127) << 23) : 0.f;
            }
        }
    };
    int seg_start = u0;
    auto compute = [&](const uint4 (&w)[4], int stage, int u) {
        const uint8_t *sx = smem + stage * SM::kStage;
        const float *ss = reinterpret_cast<const float *>(sx + SM::kX);
        const uint32_t sfa = static_cast<uint32_t>(wsc[u]) * 0x01010101u;
        uint32_t sfb[NT];
#pragma unroll
        for (int s = 0; s < NT; ++s) sfb[s] = ue8m0_x4(ss[s * 8 + g]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int off = (((2 * t + (c >> 1)) ^ ((g & 3) << 1)) * 16) + (c & 1) * 8;
#pragma unroll
            for (int s = 0; s < NT; ++s) {
                const uint2 b = *reinterpret_cast<const uint2 *>(sx + (s * 8 + g) * kBK + off);
                mma_fp8(acc[s], w[t], b.x, b.y, sfa, sfb[s]);
            }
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
        if constexpr (FQ) {
            quant_stage(stage);
            __syncthreads();
        }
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

}  // namespace skinny_fp8

// ---------------------------------------------------------------- host
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

template <int NT, int D, bool FQ>
static void launch(const torch::Tensor &wq, const torch::Tensor &wsc, const torch::Tensor &xq, const torch::Tensor &xs,
                   torch::Tensor &out, torch::Tensor &ws, torch::Tensor &cnt, int M, int N, int K, int grid, bool pdl) {
    auto kern = skinny_fp8::skinny_fp8_kernel<NT, D, FQ>;
    constexpr int smem = skinny_fp8::Smem<NT, D, FQ>::kBytes;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(skinny_fp8::kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4 *>(wq.data_ptr()),
                                   wsc.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t *>(xq.data_ptr()),
                                   FQ ? nullptr : xs.data_ptr<float>(), reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
                                   ws.data_ptr<float>(), cnt.data_ptr<int>(), M, N, K) == cudaSuccess,
                "skinny_fp8 launch failed");
}

// xq [M, K] e4m3 contiguous; xs [M, K/128] fp32 (UE8M0 values); wq pre-shuffled; wsc [ceil(N/128) * K/128] uint8;
// out [M, N] bf16 contiguous; ws fp32 >= 2 * grid * 8 * NT * 128; cnt int32 >= ceil(N/128), zero on first use.
// fq: xq is BF16 x [M, K] (contiguous) and the kernel quantises it itself (xs unused).
void gemm(torch::Tensor xq, torch::Tensor xs, torch::Tensor wq, torch::Tensor wsc, torch::Tensor out, torch::Tensor ws,
          torch::Tensor cnt, int64_t N, int64_t K, int64_t grid, bool pdl, int64_t depth, bool fq) {
    const int M = xq.size(0);
    TORCH_CHECK(M >= 1 && M <= 192, "skinny_fp8: M must be in [1, 192]");
    TORCH_CHECK(K % 128 == 0 && N % 4 == 0, "skinny_fp8: K % 128, N % 4");
    TORCH_CHECK(xq.is_contiguous() && (fq || xs.is_contiguous()) && out.is_contiguous(), "skinny_fp8: contiguous operands");
    TORCH_CHECK(!fq || xq.scalar_type() == at::kBFloat16, "skinny_fp8: fused quant needs bf16 x");
    TORCH_CHECK(!fq || M <= 64, "skinny_fp8: fused quant supports M <= 64");
    const int NT = (M + 7) / 8;
    TORCH_CHECK(grid >= 1 && grid <= skinny_fp8::kMaxGrid, "skinny_fp8: grid");
    TORCH_CHECK(ws.numel() >= (int64_t)2 * grid * 8 * ((NT + 3) / 4 * 4) * 128, "skinny_fp8: workspace too small");
#define SKF_CASE(T)                                                                                   \
    if (NT <= T) {                                                                                    \
        if (fq && T <= 8) {                                                                           \
            if (depth == 2) return launch<T, 2, true>(wq, wsc, xq, xs, out, ws, cnt, M, N, K, grid, pdl); \
            return launch<T, 1, true>(wq, wsc, xq, xs, out, ws, cnt, M, N, K, grid, pdl);             \
        }                                                                                             \
        if (depth == 2) return launch<T, 2, false>(wq, wsc, xq, xs, out, ws, cnt, M, N, K, grid, pdl);  \
        return launch<T, 1, false>(wq, wsc, xq, xs, out, ws, cnt, M, N, K, grid, pdl);                \
    }
    SKF_CASE(4) SKF_CASE(8) SKF_CASE(12) SKF_CASE(16) SKF_CASE(20) SKF_CASE(24)
#undef SKF_CASE
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
