// DSA sparse-MLA decode attention, FP8 KV, SM120: drop-in for the partial kernel of tilelang_sparse_fwd's FP8 path
// (sparse_mla_fwd_decode_partial_fp8 with block_I 32, 128 threads, h_per_block 16, no rope tail, d_v 512), meant to be
// bit-identical to it. The combine kernel is tilelang's, unchanged.
//
// Every (row, 16-head block, key group) chain does exactly tilelang's arithmetic in tilelang's order: 32-key tiles,
// QK as four 128-dim chunks (chunk 0 accumulated into the masked init, chunks 1-3 from zero then added), the running
// max and the exp2 / sum update, the cross-warp sums as the same XOR butterfly (offsets 64, 32 through shared memory,
// then 2, 1 by shuffle), P scaled by 448 and saturated to e4m3, PV per 128-dim chunk from zero then acc += sv / 448,
// the same final normalisation and log2-sum-exp. MMA fragments hold the same values in the same k slots.
// What changes is everything around the chain:
// * one CTA serves HB head blocks of the same (row, group), so each selected KV row is gathered once, not 4 / HB times;
// * the next tile's KV rows are gathered with cp.async while the current tile computes (tilelang loads synchronously);
// * V for PV is transposed once per tile in shared memory (prmt), so a B fragment is one 4-byte load, not 4 byte loads;
// * shared layouts are XOR-swizzled for conflict-free fragment loads.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace dsa_fp8 {

constexpr int kBI = 32;     // keys per tile
constexpr int kDV = 512;    // d_v (= row length of the FP8 KV entry, no tail)
constexpr int kH = 64;      // heads
constexpr int kHB = 16;     // heads per block

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

template <int HB>
struct Smem {
    static constexpr int kQ = HB * kHB * kDV;          // e4m3 [HB][16][512], 16 B chunks ^ (head & 7)
    static constexpr int kKV = kBI * kDV;              // e4m3 [32][512] per stage, 16 B chunks ^ (key & 7)
    static constexpr int kVt = 8 * kDV * 4;            // words [key group 8][dim 512], dim ^ 8 (kg & 3)
    static constexpr int kP = HB * kHB * kBI;          // e4m3 [HB][16][32]
    static constexpr int oQ = 0, oKV = oQ + kQ, oVt = oKV + 2 * kKV, oP = oVt + kVt;
    static constexpr int oIdx = oP + kP;               // int [3][32]
    static constexpr int oRed = oIdx + 3 * kBI * 4;    // float [HB][max/sum 2][row 2][128]
    static constexpr int kBytes = oRed + HB * 2 * 2 * 128 * 4;
};

// grid (rows * 4 / HB, n_groups), 128 * HB threads. partial_o [rows][ng][64][512] bf16, partial_lse [rows][ng][64].
template <int HB>
__global__ void __launch_bounds__(128 * HB, 1)
    dsa_fp8_partial_kernel(const uint8_t *__restrict__ q8, const uint8_t *__restrict__ kv,
                           const int *__restrict__ indices, __nv_bfloat16 *__restrict__ partial_o,
                           float *__restrict__ partial_lse, int topk, int ng, int iters, int num_pages, float sc,
                           int trim) {
    using SM = Smem<HB>;
    constexpr int kThreads = 128 * HB;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t *sQ = smem + SM::oQ, *sKV = smem + SM::oKV, *sP = smem + SM::oP;
    uint32_t *sVt = reinterpret_cast<uint32_t *>(smem + SM::oVt);
    int *sIdx = reinterpret_cast<int *>(smem + SM::oIdx);
    float *sRed = reinterpret_cast<float *>(smem + SM::oRed);

    const int tid = threadIdx.x, hbl = tid / 128, t128 = tid % 128, w = t128 / 32, lane = tid % 32;
    const int g = lane / 4, c = lane % 4;
    const int row = blockIdx.x / (4 / HB), hb = (blockIdx.x % (4 / HB)) * HB + hbl, grp = blockIdx.y;
    const int *idx_row = indices + (int64_t)row * topk + (int64_t)grp * iters * kBI;
    const int bar_a = 1 + 2 * hbl, bar_b = 2 + 2 * hbl;

    // Q of this CTA's heads, and the first two tiles' indices
    for (int q = tid; q < HB * kHB * (kDV / 16); q += kThreads) {
        const int h = q / (kDV / 16), ch = q % (kDV / 16);  // h over HB * 16
        const int head = (blockIdx.x % (4 / HB)) * HB * kHB + h;
        cp_async16(sQ + h * kDV + ((ch ^ (h & 7)) * 16), q8 + ((int64_t)row * kH + head) * kDV + ch * 16, true);
    }
    if (tid < kBI) sIdx[tid] = idx_row[tid];
    if (tid >= kBI && tid < 2 * kBI && iters > 1) sIdx[tid] = idx_row[tid];
    // trim: stop after the group's last tile holding a valid key. The skipped tiles are fully masked and come after a
    // valid key, so every head's running max is already a real score: their P is exactly 0 and they would leave the max,
    // the sum and the accumulator unchanged (bit-identical). A group with no valid key runs all its tiles as before.
    __shared__ int s_last;
    int nt = iters;
    if (trim) {
        if (tid == 0) s_last = -1;
        __syncthreads();
        int last = -1;
        for (int k = tid; k < iters * kBI; k += kThreads)
            if (idx_row[k] >= 0) last = k;
        if (last >= 0) atomicMax(&s_last, last);
    }
    __syncthreads();
    if (trim && s_last >= 0) nt = s_last / kBI + 1;

    auto gather = [&](int stage, int t) {
        const int *ix = sIdx + (t % 3) * kBI;
        uint8_t *dst = sKV + stage * SM::kKV;
        for (int q = tid; q < kBI * (kDV / 16); q += kThreads) {
            const int key = q / (kDV / 16), ch = q % (kDV / 16);
            const int id = ix[key];
            const int page = id >= 0 ? id : 0;
            const bool ok = page < num_pages;
            cp_async16(dst + key * kDV + ((ch ^ (key & 7)) * 16), kv + (int64_t)(ok ? page : 0) * kDV + ch * 16, ok);
        }
    };
    gather(0, 0);
    cp_async_commit();

    float acc_o[4][4][4];  // [chunk][n8 tile][frag]
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc_o[a][b][0] = acc_o[a][b][1] = acc_o[a][b][2] = acc_o[a][b][3] = 0.f;
    float sumexp[2] = {0.f, 0.f}, m_i[2] = {-1073741824.f, -1073741824.f};

    const uint8_t *qh = sQ + hbl * kHB * kDV;
    uint8_t *ph = sP + hbl * kHB * kBI;
    float *redmax = sRed + hbl * 512, *redsum = redmax + 256;

    for (int t = 0; t < nt; ++t) {
        cp_async_wait_all();
        __syncthreads();  // KV(t) and Q visible; everyone is past tile t - 1 (its stage, Vt and P are free)
        if (t + 1 < nt) gather((t + 1) & 1, t + 1);
        cp_async_commit();
        if (t + 2 < nt && tid < kBI) sIdx[((t + 2) % 3) * kBI + tid] = idx_row[(t + 2) * kBI + tid];
        // V^T of tile t: word (kg, d) = keys 4 kg .. 4 kg + 3 at dim d
        const uint8_t *kvt = sKV + (t & 1) * SM::kKV;
        for (int b = tid; b < 8 * (kDV / 4); b += kThreads) {
            const int dg = b % (kDV / 4), kg = b / (kDV / 4);
            uint32_t r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = 4 * kg + i;
                r[i] = *reinterpret_cast<const uint32_t *>(kvt + key * kDV + (((dg / 4) ^ (key & 7)) * 16) + (dg % 4) * 4);
            }
            const uint32_t t0 = prmt(r[0], r[1], 0x5140), t1 = prmt(r[0], r[1], 0x7362);
            const uint32_t t2 = prmt(r[2], r[3], 0x5140), t3 = prmt(r[2], r[3], 0x7362);
            uint4 o;
            o.x = prmt(t0, t2, 0x5410);
            o.y = prmt(t0, t2, 0x7632);
            o.z = prmt(t1, t3, 0x5410);
            o.w = prmt(t1, t3, 0x7632);
            *reinterpret_cast<uint4 *>(sVt + kg * kDV + ((4 * dg) ^ (8 * (kg & 3)))) = o;
        }
        // ---- QK (tilelang order): S = mask-init + chunk0; S += chunk1; S += chunk2; S += chunk3
        const int *ix = sIdx + (t % 3) * kBI;
        const bool v0 = ix[w * 8 + 2 * c] >= 0, v1 = ix[w * 8 + 2 * c + 1] >= 0;
        float acc_s[4] = {v0 ? 0.f : -CUDART_INF_F, v1 ? 0.f : -CUDART_INF_F, v0 ? 0.f : -CUDART_INF_F,
                          v1 ? 0.f : -CUDART_INF_F};
        const int key_b = w * 8 + g;
        const uint8_t *kb = kvt + key_b * kDV;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            float tile[4] = {0.f, 0.f, 0.f, 0.f};
            float(&dst)[4] = ch == 0 ? acc_s : tile;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int q16 = ch * 8 + ki * 2;  // 16 B chunk of dims ch*128 + ki*32
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(qh + g * kDV + ((q16 ^ (g & 7)) * 16) + c * 4);
                const uint32_t a1 =
                    *reinterpret_cast<const uint32_t *>(qh + (g + 8) * kDV + ((q16 ^ ((g + 8) & 7)) * 16) + c * 4);
                const uint32_t a2 =
                    *reinterpret_cast<const uint32_t *>(qh + g * kDV + (((q16 + 1) ^ (g & 7)) * 16) + c * 4);
                const uint32_t a3 =
                    *reinterpret_cast<const uint32_t *>(qh + (g + 8) * kDV + (((q16 + 1) ^ ((g + 8) & 7)) * 16) + c * 4);
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(kb + ((q16 ^ (key_b & 7)) * 16) + c * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(kb + (((q16 + 1) ^ (key_b & 7)) * 16) + c * 4);
                mma_e4m3(dst, a0, a1, a2, a3, b0, b1);
            }
            if (ch > 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc_s[i] = acc_s[i] + tile[i];
        }
        // ---- row max: per thread, cross-warp butterfly (64, 32), quad (2, 1)
        float m_prev[2] = {m_i[0], m_i[1]}, mc[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mc[i] = -CUDART_INF_F;
            mc[i] = max(mc[i], acc_s[2 * i]);
            mc[i] = max(mc[i], acc_s[2 * i + 1]);
        }
#pragma unroll
        for (int off = 64; off >= 32; off >>= 1) {
            bar_sync(bar_a, 128);
            redmax[t128] = mc[0];
            redmax[128 + t128] = mc[1];
            bar_sync(bar_b, 128);
            mc[0] = max(mc[0], redmax[t128 ^ off]);
            mc[1] = max(mc[1], redmax[128 + (t128 ^ off)]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mc[i] = max(mc[i], __shfl_xor_sync(0xffffffffu, mc[i], 2));
            mc[i] = max(mc[i], __shfl_xor_sync(0xffffffffu, mc[i], 1));
            m_i[i] = max(m_i[i], mc[i]);
        }
        float alpha[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) alpha[i] = exp2f((m_prev[i] - m_i[i]) * sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc_s[i] = exp2f((acc_s[i] * sc) - (m_i[i >> 1] * sc));
        // ---- row sum, same butterfly
        float si[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            si[i] = 0.f;
            si[i] = si[i] + acc_s[2 * i];
            si[i] = si[i] + acc_s[2 * i + 1];
        }
#pragma unroll
        for (int off = 64; off >= 32; off >>= 1) {
            bar_sync(bar_a, 128);
            redsum[t128] = si[0];
            redsum[128 + t128] = si[1];
            bar_sync(bar_b, 128);
            si[0] = si[0] + redsum[t128 ^ off];
            si[1] = si[1] + redsum[128 + (t128 ^ off)];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            si[i] = si[i] + __shfl_xor_sync(0xffffffffu, si[i], 2);
            si[i] = si[i] + __shfl_xor_sync(0xffffffffu, si[i], 1);
            sumexp[i] = (sumexp[i] * alpha[i]) + si[i];
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc_o[a][b][e] = acc_o[a][b][e] * alpha[e >> 1];
        // ---- P = sat_e4m3(clamp(S * 448)) into shared, rows g / g + 8, keys w*8 + 2c, +1
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 v = make_float2(acc_s[2 * i] * 448.f, acc_s[2 * i + 1] * 448.f);
            v.x = min(max(v.x, -448.f), 448.f);
            v.y = min(max(v.y, -448.f), 448.f);
            const __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<__nv_fp8x2_storage_t *>(ph + (g + 8 * i) * kBI + w * 8 + 2 * c) = p;
        }
        __syncthreads();  // P of every block and V^T of tile t complete
        // ---- PV per 128-dim chunk: sv = P V (from zero); acc_o += sv / 448
        const uint32_t pa0 = *reinterpret_cast<const uint32_t *>(ph + g * kBI + c * 4);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t *>(ph + (g + 8) * kBI + c * 4);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t *>(ph + g * kBI + 16 + c * 4);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t *>(ph + (g + 8) * kBI + 16 + c * 4);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ch * 128 + w * 32 + j * 8 + g;
                const uint32_t b0 = sVt[c * kDV + (d ^ (8 * c))];
                const uint32_t b1 = sVt[(4 + c) * kDV + (d ^ (8 * c))];
                float sv[4] = {0.f, 0.f, 0.f, 0.f};
                mma_e4m3(sv, pa0, pa1, pa2, pa3, b0, b1);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc_o[ch][j][e] = acc_o[ch][j][e] + (sv[e] * 0.002232142857142857f);
            }
        }
    }
    // ---- normalise, log2-sum-exp, write the partials (tilelang layout)
    float inv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float denom = sumexp[i] == 0.f ? 1.f : sumexp[i];
        inv[i] = 1.f / denom;
    }
    __nv_bfloat16 *po = partial_o + (((int64_t)row * ng + grp) * kH + hb * kHB) * kDV;
#pragma unroll
    for (int ch = 0; ch < 4; ++ch)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 v = make_float2(acc_o[ch][j][2 * i] * inv[i], acc_o[ch][j][2 * i + 1] * inv[i]);
                *reinterpret_cast<__nv_bfloat162 *>(po + (g + 8 * i) * kDV + ch * 128 + w * 32 + j * 8 + 2 * c) =
                    __float22bfloat162_rn(v);
            }
    if (c == 0 && w == 0) {
        float *pl = partial_lse + ((int64_t)row * ng + grp) * kH + hb * kHB;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            pl[g + 8 * i] = sumexp[i] == 0.f ? -1073741824.f : __fadd_rn(log2f(sumexp[i]), __fmul_rn(m_i[i], sc));
    }
}

}  // namespace dsa_fp8

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

template <int HB>
static void launch(const torch::Tensor &q8, const torch::Tensor &kv, const torch::Tensor &idx, torch::Tensor &po,
                   torch::Tensor &pl, int rows, int topk, int ng, int iters, int num_pages, float sc, int trim) {
    auto kern = dsa_fp8::dsa_fp8_partial_kernel<HB>;
    constexpr int smem = dsa_fp8::Smem<HB>::kBytes;
    static bool attr = false;
    if (!attr) {
        TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "dsa_fp8: smem attribute");
        attr = true;
    }
    dim3 grid(rows * (4 / HB), ng);
    kern<<<grid, 128 * HB, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t *>(q8.data_ptr()), reinterpret_cast<const uint8_t *>(kv.data_ptr()),
        idx.data_ptr<int>(), reinterpret_cast<__nv_bfloat16 *>(po.data_ptr()), pl.data_ptr<float>(), topk, ng, iters,
        num_pages, sc, trim);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "dsa_fp8: launch");
}

// q8 [rows, 64, 512] e4m3, kv [num_pages, 1, 512] e4m3, idx [rows, topk] int32 (topk = ng * iters * 32);
// po [1, rows, ng, 64, 512] bf16, pl [1, rows, ng, 64] fp32 (tilelang's partial layout); sc = float(sm_scale * log2 e)
void partial(torch::Tensor q8, torch::Tensor kv, torch::Tensor idx, torch::Tensor po, torch::Tensor pl, int64_t ng,
             int64_t iters, double sc, int64_t hb, int64_t trim) {
    const int rows = q8.size(0), topk = idx.size(-1), num_pages = kv.size(0);
    TORCH_CHECK(q8.size(1) == 64 && q8.size(2) == 512 && kv.size(-1) == 512, "dsa_fp8: shapes");
    TORCH_CHECK(topk == ng * iters * 32, "dsa_fp8: topk = ng * iters * 32");
    TORCH_CHECK(q8.is_contiguous() && kv.is_contiguous() && idx.is_contiguous(), "dsa_fp8: contiguous");
    const float scf = static_cast<float>(sc);
    if (hb == 4) return launch<4>(q8, kv, idx, po, pl, rows, topk, ng, iters, num_pages, scf, (int)trim);
    if (hb == 2) return launch<2>(q8, kv, idx, po, pl, rows, topk, ng, iters, num_pages, scf, (int)trim);
    return launch<1>(q8, kv, idx, po, pl, rows, topk, ng, iters, num_pages, scf, (int)trim);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("partial", &partial, py::arg("q8"), py::arg("kv"), py::arg("idx"), py::arg("po"), py::arg("pl"), py::arg("ng"),
          py::arg("iters"), py::arg("sc"), py::arg("hb"), py::arg("trim") = 0); }
