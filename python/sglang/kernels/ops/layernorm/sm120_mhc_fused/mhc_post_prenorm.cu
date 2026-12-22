// Fused mHC boundary for prefill (GLM-5.3-Flash: hc_mult 4, hidden 4096, mix 24):
//   out = mhc_post(x, residual, post, comb)            (engine: mhc_post_tilelang, bit-identical arithmetic)
//   gm[s], gs[s] = tf32 prenorm GEMM partials of out  (engine: deep_gemm sm120_tf32_hc_prenorm_gemm with
//                                                      kNumSplits = 4, i.e. one split per stream; bit-identical)
// The engine's mhc_pre_big_fuse_with_norm kernel then consumes (gm, gs) with n_splits = 4 unchanged.
// One pass over x / residual instead of post (read x, res; write out) + prenorm GEMM (read out again).
//
// CTA = TM = 16 * MT tokens, 4 * MT warps. Per step of KP hidden columns, every thread computes post for
// TM * KP / 8 / threads (token, 8-column) units over all 4 streams and writes them to global and to shared memory.
// Then, per 64-column k-block, warp w runs the prenorm MMA chain of (m-tile w / 4, stream w % 4) in DeepGEMM's order
// (k8 steps ascending, same fragment layout, same sqr-sum expression and 4-lane reduction). KP > 64 gives longer DRAM
// runs per token row (post-only microbench on RTX 6000D: 128 B runs ~1.16 TB/s, 256 B ~1.25, 512 B+ ~1.27-1.28).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int HC = 4, H = 4096, N = 24;

__device__ __forceinline__ void tf32_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// fn is rounded to TF32 with round-to-nearest-even before the MMA; this makes the partials bit-identical to the
// engine's deep_gemm tf32_hc_prenorm_gemm (checked bitwise; plain truncation by the MMA is not).
__device__ __forceinline__ float tf32_rne(float v) {
    uint32_t i = __float_as_uint(v);
    i = (i + 0xFFFu + ((i >> 13) & 1u)) & ~0x1FFFu;
    return __uint_as_float(i);
}

template <int MT, int KP, int MINB, bool BREG, int KB>
__global__ void __launch_bounds__(128 * MT, MINB)
mhc_post_prenorm_kernel(const __nv_bfloat16* __restrict__ x,      // [T, H]
                        const __nv_bfloat16* __restrict__ res,    // [T, HC, H]
                        const float* __restrict__ post,           // [T, HC]
                        const float* __restrict__ comb,           // [T, HC, HC]
                        const float* __restrict__ fn,             // [N, HC*H]
                        __nv_bfloat16* __restrict__ out,          // [T, HC, H]
                        float* __restrict__ gm,                   // [HC, T, N]
                        float* __restrict__ gs,                   // [HC, T]
                        int T) {
    constexpr int TM = 16 * MT, THREADS = 128 * MT, A_LD = KP + 8, B_LD = KB + 4;  // B_LD: conflict-free fragment reads
    constexpr int G = KP / 8, UNITS = TM * G, PER = UNITS / THREADS;   // post units per thread per step
    constexpr int NSTEP = H / KP, NSUB = KP / KB, FV = HC * N * KB / 4 / THREADS;  // fn float4 per thread per k-block
    static_assert(UNITS % THREADS == 0 && (HC * N * KB / 4) % THREADS == 0, "tiling");
    extern __shared__ __align__(16) uint8_t smem[];
    auto sA = reinterpret_cast<__nv_bfloat16 (*)[TM][A_LD]>(smem);                         // [HC][TM][A_LD]
    auto sB = reinterpret_cast<float (*)[N][B_LD]>(smem + HC * TM * A_LD * 2);             // [HC][N][B_LD], !BREG only
    // BREG: each warp reads its own fn fragments straight from global (L2-resident, 1.5 MB) instead of via sB.
    const float* fn_w = fn + (int64_t)(((threadIdx.x >> 5) & 3) * H);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tok0 = blockIdx.x * TM;

    // ---- post units: unit u = tid + p * THREADS -> token u / G, columns (u % G) * 8 .. +8 of the step ----
    int u_tok[PER], u_col[PER];
    bool u_ok[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int u = tid + p * THREADS;
        u_tok[p] = u / G; u_col[p] = (u % G) * 8; u_ok[p] = tok0 + u_tok[p] < T;
    }
    uint4 xr[PER], rr[PER][HC];
    auto load_step = [&](int st) {
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int64_t tk = tok0 + u_tok[p];
            const int h = st * KP + u_col[p];
            if (u_ok[p]) {
                xr[p] = __ldg(reinterpret_cast<const uint4*>(x + tk * H + h));
#pragma unroll
                for (int s = 0; s < HC; ++s) rr[p][s] = __ldg(reinterpret_cast<const uint4*>(res + (tk * HC + s) * H + h));
            } else {
                xr[p] = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int s = 0; s < HC; ++s) rr[p][s] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // ---- MMA role of this warp ----
    const int mt = warp >> 2, ms = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    float acc[3][4];
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    float sq0 = 0.f, sq1 = 0.f;

    load_step(0);
    for (int st = 0; st < NSTEP; ++st) {
        __syncthreads();  // previous step's MMA reads of sA / sB are done
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            // post: x_out[hco] = c[hco] * d; x_out[hco] += a[hci, hco] * b[hci]  (mhc_post_tilelang's expression order)
            const int64_t tk = tok0 + u_tok[p];
            float a_l[16], c_l[4];
            if (u_ok[p]) {
                const float4* ap = reinterpret_cast<const float4*>(comb + tk * 16);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = __ldg(ap + i);
                    a_l[4 * i] = v.x; a_l[4 * i + 1] = v.y; a_l[4 * i + 2] = v.z; a_l[4 * i + 3] = v.w;
                }
                const float4 v = __ldg(reinterpret_cast<const float4*>(post + tk * 4));
                c_l[0] = v.x; c_l[1] = v.y; c_l[2] = v.z; c_l[3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) a_l[i] = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) c_l[i] = 0.f;
            }
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr[p]);
            float d[8], b[HC][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j] = __bfloat162float(xb[j]);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr[p][s]);
#pragma unroll
                for (int j = 0; j < 8; ++j) b[s][j] = __bfloat162float(rb[j]);
            }
#pragma unroll
            for (int hco = 0; hco < HC; ++hco) {
                __align__(16) __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = c_l[hco] * d[j];
#pragma unroll
                    for (int hci = 0; hci < HC; ++hci) v = v + a_l[hci * 4 + hco] * b[hci][j];
                    o[j] = __float2bfloat16_rn(v);
                }
                const uint4 ov = *reinterpret_cast<const uint4*>(o);
                *reinterpret_cast<uint4*>(&sA[hco][u_tok[p]][u_col[p]]) = ov;
                if (u_ok[p]) *reinterpret_cast<uint4*>(out + (tk * HC + hco) * H + st * KP + u_col[p]) = ov;
            }
        }
        if (st + 1 < NSTEP) load_step(st + 1);

#pragma unroll 1
        for (int sb = 0; sb < NSUB; ++sb) {
            const int h0 = st * KP + sb * KB;
            if constexpr (!BREG) {
            if (sb) __syncthreads();  // previous k-block's sB reads are done
#pragma unroll
            for (int i = 0; i < FV; ++i) {
                const int v = tid + i * THREADS;           // (s, n, k / 4)
                const int s = v / (N * (KB / 4)), n = (v / (KB / 4)) % N, k4 = v % (KB / 4);
                float4 f = __ldg(reinterpret_cast<const float4*>(fn + (int64_t)n * (HC * H) + s * H + h0 + k4 * 4));
                f.x = tf32_rne(f.x); f.y = tf32_rne(f.y); f.z = tf32_rne(f.z); f.w = tf32_rne(f.w);
                *reinterpret_cast<float4*>(&sB[s][n][k4 * 4]) = f;
            }
            }
            __syncthreads();  // sA (and sB) of this step visible
            // prenorm MMA chain (DeepGEMM sm120_tf32_hc_prenorm_gemm consumer loop, one k-block)
#pragma unroll
            for (int ks = 0; ks < KB / 8; ++ks) {
                const int r0 = mt * 16 + g, r1 = r0 + 8, k0 = ks * 8 + t, k1 = k0 + 4, ka = sb * KB;
                const float fa0 = __bfloat162float(sA[ms][r0][ka + k0]);
                const float fa1 = __bfloat162float(sA[ms][r1][ka + k0]);
                const float fa2 = __bfloat162float(sA[ms][r0][ka + k1]);
                const float fa3 = __bfloat162float(sA[ms][r1][ka + k1]);
                sq0 += fa0 * fa0 + fa2 * fa2;
                sq1 += fa1 * fa1 + fa3 * fa3;
                const uint32_t af[4] = {__float_as_uint(fa0), __float_as_uint(fa1), __float_as_uint(fa2), __float_as_uint(fa3)};
#pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    uint32_t bf[2];
                    if constexpr (BREG) {
                        const float* q = fn_w + (int64_t)(nt * 8 + g) * (HC * H) + h0;
                        bf[0] = __float_as_uint(tf32_rne(__ldg(q + k0)));
                        bf[1] = __float_as_uint(tf32_rne(__ldg(q + k1)));
                    } else {
                        bf[0] = __float_as_uint(sB[ms][nt * 8 + g][k0]);
                        bf[1] = __float_as_uint(sB[ms][nt * 8 + g][k1]);
                    }
                    tf32_mma(acc[nt], af, bf);
                }
            }
        }
    }

    // epilogue: sqr-sum 4-lane reduction (xor 2, then xor 1) and partial GEMM rows of split ms
    sq0 = sq0 + __shfl_xor_sync(0xffffffff, sq0, 2);
    sq0 = sq0 + __shfl_xor_sync(0xffffffff, sq0, 1);
    sq1 = sq1 + __shfl_xor_sync(0xffffffff, sq1, 2);
    sq1 = sq1 + __shfl_xor_sync(0xffffffff, sq1, 1);
    const int row0 = tok0 + mt * 16 + g, row1 = row0 + 8;
    if (t == 0) {
        if (row0 < T) gs[(int64_t)ms * T + row0] = sq0;
        if (row1 < T) gs[(int64_t)ms * T + row1] = sq1;
    }
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int col = nt * 8 + t * 2;
        if (row0 < T) *reinterpret_cast<float2*>(&gm[((int64_t)ms * T + row0) * N + col]) = make_float2(acc[nt][0], acc[nt][1]);
        if (row1 < T) *reinterpret_cast<float2*>(&gm[((int64_t)ms * T + row1) * N + col]) = make_float2(acc[nt][2], acc[nt][3]);
    }
}

template <int MT, int KP, int MINB, bool BREG = false, int KB = 64>
void launch(const torch::Tensor& x, const torch::Tensor& res, const torch::Tensor& post, const torch::Tensor& comb,
            const torch::Tensor& fn, torch::Tensor& out, torch::Tensor& gm, torch::Tensor& gs, int T, cudaStream_t st) {
    constexpr int SMEM = HC * 16 * MT * (KP + 8) * 2 + (BREG ? 0 : HC * N * (KB + 4) * 4);
    auto kern = mhc_post_prenorm_kernel<MT, KP, MINB, BREG, KB>;
    static bool attr = [&] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        return true;
    }();
    (void)attr;
    kern<<<(T + 16 * MT - 1) / (16 * MT), 128 * MT, SMEM, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), gm.data_ptr<float>(), gs.data_ptr<float>(), T);
}

}  // namespace

// cfg selects (tokens per CTA, columns per step); 0 is the default (chosen on RTX 6000D).
void mhc_post_prenorm(torch::Tensor x, torch::Tensor res, torch::Tensor post, torch::Tensor comb, torch::Tensor fn,
                      torch::Tensor out, torch::Tensor gm, torch::Tensor gs, int64_t cfg) {
    const int T = x.size(0);
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && res.dtype() == torch::kBFloat16 &&
                post.dtype() == torch::kFloat32 && comb.dtype() == torch::kFloat32 && fn.dtype() == torch::kFloat32 &&
                out.dtype() == torch::kBFloat16 && gm.dtype() == torch::kFloat32 && gs.dtype() == torch::kFloat32);
    TORCH_CHECK(x.is_contiguous() && res.is_contiguous() && post.is_contiguous() && comb.is_contiguous() &&
                fn.is_contiguous() && out.is_contiguous() && gm.is_contiguous() && gs.is_contiguous());
    TORCH_CHECK(x.dim() == 2 && x.size(1) == H && res.size(0) == T && res.size(1) == HC && res.size(2) == H &&
                post.numel() == (int64_t)T * HC && comb.numel() == (int64_t)T * HC * HC &&
                fn.size(0) == N && fn.size(1) == HC * H && out.sizes() == res.sizes());
    TORCH_CHECK(gm.size(0) == HC && gm.size(1) == T && gm.size(2) == N && gs.size(0) == HC && gs.size(1) == T);
    if (T == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    switch (cfg) {
        case 0: launch<1, 128, 2>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 1: launch<2, 64, 2>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 2: launch<2, 128, 1>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 3: launch<1, 256, 2>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 4: launch<1, 64, 3>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 9: launch<1, 128, 3, false, 32>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 10: launch<1, 64, 4, false, 32>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 11: launch<2, 64, 2, false, 32>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 5: launch<1, 128, 4, true>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 6: launch<1, 256, 3, true>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 7: launch<2, 128, 2, true>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        case 8: launch<1, 64, 6, true>(x, res, post, comb, fn, out, gm, gs, T, st); break;
        default: TORCH_CHECK(false, "cfg");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mhc_post_prenorm", &mhc_post_prenorm, "fused mHC post + tf32 prenorm GEMM partials (4 splits)",
          py::arg("x"), py::arg("res"), py::arg("post"), py::arg("comb"), py::arg("fn"), py::arg("out"), py::arg("gm"),
          py::arg("gs"), py::arg("cfg") = 0);
}
