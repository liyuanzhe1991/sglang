from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import tempfile
import threading

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale


_SM120_WOA_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void st_cg_f32(float* addr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ void st_cg_f32x2(float* addr, float v0, float v1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" :: "l"(addr), "f"(v0), "f"(v1));
}

__device__ __forceinline__ void cp_async16_cg(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
    int out;
    asm volatile(
        "atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
        : "=r"(out)
        : "l"(addr), "r"(val)
        : "memory"
    );
    return out;
}

__device__ __forceinline__ void ue8m0_scale_cuda(float amax, uint8_t& sf_out, float& inv_out) {
    float normalized = amax * (1.0f / 448.0f);
    int bits = __float_as_int(normalized);
    int exponent = (bits >> 23) & 255;
    int mantissa = bits & 0x7FFFFF;
    int bump = (mantissa != 0) && !((exponent == 0) && (mantissa <= 0x400000));
    int sf = (normalized <= 0.0f) ? 0 : min(exponent + bump, 254);
    int inv_bits = (sf == 0) ? 0 : ((254 - sf) << 23);
    sf_out = static_cast<uint8_t>(sf);
    inv_out = __int_as_float(inv_bits);
}

__device__ __forceinline__ int mxfp8_sf_offset(int row, int kb, int num_k_blocks) {
    int tile = (row >> 7) * (((num_k_blocks + 3) >> 2) * 512);
    return tile + (kb >> 2) * 512 + (((row & 31) << 2) + ((row >> 5) & 3)) * 4 + (kb & 3);
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t packed) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3
    );
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    __nv_bfloat162 bf = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* addr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr)
    );
    return v;
}

template <int M_TILES, int SPLIT_K, int R_PER_CTA, bool FUSE_MXFP8, bool W8A16>
__global__ void __launch_bounds__(
    128 * R_PER_CTA,
    (R_PER_CTA == 1) ? ((M_TILES == 1) ? 8 : 4) : ((R_PER_CTA == 2) ? ((M_TILES <= 2) ? 4 : 3) : 2)
) sm120_wo_a_grouped_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_scale_ptr,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ sf_ptr,
    float* __restrict__ part_buf,
    int* __restrict__ counters,
    int M,
    int G,
    int64_t x_stride_m
) {
    constexpr int CTA_THREADS = 128 * R_PER_CTA;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int K_TILE = 64;
    constexpr int SX_STRIDE = 72;  // 72 bf16 = 144B (16B aligned, 0 bank conflicts, 2x higher SM residency)

    const int s = blockIdx.x;
    const int g = blockIdx.z;

    const int warp_id = threadIdx.x >> 5;
    const int sub_r = warp_id >> 2;
    const int lw = warp_id & 3;
    const int lane = threadIdx.x & 31;
    const int local_tid = (lw << 5) | lane;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int grp_base = group_id << 2;

    const int r_blk = static_cast<int>(blockIdx.y) * R_PER_CTA + sub_r;
    const int blk_id = g * 32 + r_blk;
    const int cta_blk_id = g * (32 / R_PER_CTA) + static_cast<int>(blockIdx.y);

    // Partition 64 K-tiles of 64 evenly across SPLIT_K (supports 1, 2, 3, 4, 8)
    const int kh_start = (s * 64) / SPLIT_K;
    const int kh_end = ((s + 1) * 64) / SPLIT_K;
    const int n_steps = kh_end - kh_start;

    __shared__ union {
        __nv_bfloat16 s_x[2][M_PAD][SX_STRIDE];
        float s_out[(SPLIT_K == 1) ? R_PER_CTA : 1][(SPLIT_K == 1) ? M_PAD : 1][32];
    } smem;
    __shared__ int s_is_last;

    if (M < M_PAD) {
        const int pad_rows = M_PAD - M;
        const int total_pad_u4 = pad_rows * 8;
        uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = threadIdx.x; idx < total_pad_u4; idx += CTA_THREADS) {
            int r = M + (idx >> 3);
            int j = idx & 7;
            *reinterpret_cast<uint4*>(&smem.s_x[0][r][j * 8]) = zero_u4;
            *reinterpret_cast<uint4*>(&smem.s_x[1][r][j * 8]) = zero_u4;
        }
    }

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    const int k_slice_start = kh_start * K_TILE;
    const int total_x_u4 = M * 8;

    // Async preload step 0 s_x into stage 0 (0 preload registers, overlapped with w_cur)
    for (int idx = threadIdx.x; idx < total_x_u4; idx += CTA_THREADS) {
        int m = idx >> 3;
        int j = idx & 7;
        const __nv_bfloat16* src =
            x_ptr + static_cast<int64_t>(m) * x_stride_m
            + static_cast<int64_t>(g) * 4096 + k_slice_start + j * 8;
        cp_async16_cg(&smem.s_x[0][m][j * 8], src);
    }
    cp_async_commit();

    if constexpr (W8A16) {
        // w_ptr is packed [G, 32 (r_blk), 64 (k_half), 4 (warp), 32 (lane)] of uint4
        const uint4* w_packed = reinterpret_cast<const uint4*>(w_ptr);
        const int64_t w_blk_base = (static_cast<int64_t>(g) * 32 + r_blk) * (64 * 4 * 32);
        const int64_t w_warp_lane = static_cast<int64_t>(lw) * 32 + lane;
        const uint8_t* sc_blk = w_scale_ptr + static_cast<int64_t>(blk_id) * 128;

        // Streaming load (ld.global.cs) avoids L2 thrashing across 43x33.6MB weights
        uint4 w_cur = ld_cs_u4(w_packed + w_blk_base + static_cast<int64_t>(kh_start) * 128 + w_warp_lane);
        cp_async_wait_all();
        __syncthreads();

        for (int step = 0; step < n_steps; ++step) {
            const int stage = step & 1;
            const int next_stage = stage ^ 1;
            const int kh = kh_start + step;

            uint4 w_next;
            if (step + 1 < n_steps) {
                const int k_next = (kh + 1) * K_TILE;
                for (int idx = threadIdx.x; idx < total_x_u4; idx += CTA_THREADS) {
                    int m = idx >> 3;
                    int j = idx & 7;
                    const __nv_bfloat16* src =
                        x_ptr + static_cast<int64_t>(m) * x_stride_m
                        + static_cast<int64_t>(g) * 4096 + k_next + j * 8;
                    cp_async16_cg(&smem.s_x[next_stage][m][j * 8], src);
                }
                cp_async_commit();
                w_next = ld_cs_u4(w_packed + w_blk_base + static_cast<int64_t>(kh + 1) * 128 + w_warp_lane);
            }

            // Compute 2 UE8M0 32-element blocks (4 m16n8k16 MMAs) from w_cur with 4-reg temp acc (0 spills)
            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const uint8_t s_u8 = sc_blk[kh * 2 + blk];
                const float s_f32 =
                    (s_u8 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s_u8) << 23);
                const uint32_t ww0 = (blk == 0) ? w_cur.x : w_cur.z;
                const uint32_t ww1 = (blk == 0) ? w_cur.y : w_cur.w;
                const uint32_t b0_0 = fp8x2_to_bf16x2(static_cast<uint16_t>(ww0 & 0xFFFFu));
                const uint32_t b1_0 = fp8x2_to_bf16x2(static_cast<uint16_t>(ww0 >> 16));
                const uint32_t b0_1 = fp8x2_to_bf16x2(static_cast<uint16_t>(ww1 & 0xFFFFu));
                const uint32_t b1_1 = fp8x2_to_bf16x2(static_cast<uint16_t>(ww1 >> 16));
                const int k_c0 = blk * 32;
                const int k_c1 = k_c0 + 16;

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = mt * 16 + group_id;
                    const int r1 = r0 + 8;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    {
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_c0 + tid_in_grp * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_c0 + tid_in_grp * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_c0 + 8 + tid_in_grp * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_c0 + 8 + tid_in_grp * 2]);
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0_0, b1_0, t0, t1, t2, t3);
                    }
                    {
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_c1 + tid_in_grp * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_c1 + tid_in_grp * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_c1 + 8 + tid_in_grp * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_c1 + 8 + tid_in_grp * 2]);
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0_1, b1_1, t0, t1, t2, t3);
                    }
                    acc[mt][0] = __fmaf_rn(t0, s_f32, acc[mt][0]);
                    acc[mt][1] = __fmaf_rn(t1, s_f32, acc[mt][1]);
                    acc[mt][2] = __fmaf_rn(t2, s_f32, acc[mt][2]);
                    acc[mt][3] = __fmaf_rn(t3, s_f32, acc[mt][3]);
                }
            }

            if (step + 1 < n_steps) {
                w_cur = w_next;
                cp_async_wait_all();
                __syncthreads();
            }
        }
    } else {
        cp_async_wait_all();
        __syncthreads();
        const int w_row_idx = r_blk * 32 + lw * 8 + group_id;
        const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(w_ptr);

        for (int step = 0; step < n_steps; ++step) {
            const int stage = step & 1;
            const int next_stage = stage ^ 1;
            const int k_base = (kh_start + step) * K_TILE;
            const __nv_bfloat16* w_row =
                w_bf16 + (static_cast<int64_t>(g) * 1024 + w_row_idx) * 4096 + k_base;

            if (step + 1 < n_steps) {
                const int k_next = (kh_start + step + 1) * K_TILE;
                for (int idx = threadIdx.x; idx < total_x_u4; idx += CTA_THREADS) {
                    int m = idx >> 3;
                    int j = idx & 7;
                    const __nv_bfloat16* src =
                        x_ptr + static_cast<int64_t>(m) * x_stride_m
                        + static_cast<int64_t>(g) * 4096 + k_next + j * 8;
                    cp_async16_cg(&smem.s_x[next_stage][m][j * 8], src);
                }
                cp_async_commit();
            }

            uint4 wq[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                wq[q] = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + q * 32 + tid_in_grp * 8));
            }

            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k_q = q * 32;
                const uint4 w = wq[q];

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_chunk = k_q + sub * 16;
                    const int src0 = grp_base + sub * 2;
                    const int src1 = src0 + 1;
                    uint32_t b0_x = __shfl_sync(0xffffffffu, w.x, src0);
                    uint32_t b0_y = __shfl_sync(0xffffffffu, w.y, src0);
                    uint32_t b0_z = __shfl_sync(0xffffffffu, w.z, src0);
                    uint32_t b0_w = __shfl_sync(0xffffffffu, w.w, src0);
                    uint32_t b0 = (tid_in_grp == 0) ? b0_x : ((tid_in_grp == 1) ? b0_y : ((tid_in_grp == 2) ? b0_z : b0_w));

                    uint32_t b1_x = __shfl_sync(0xffffffffu, w.x, src1);
                    uint32_t b1_y = __shfl_sync(0xffffffffu, w.y, src1);
                    uint32_t b1_z = __shfl_sync(0xffffffffu, w.z, src1);
                    uint32_t b1_w = __shfl_sync(0xffffffffu, w.w, src1);
                    uint32_t b1 = (tid_in_grp == 0) ? b1_x : ((tid_in_grp == 1) ? b1_y : ((tid_in_grp == 2) ? b1_z : b1_w));

                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = mt * 16 + group_id;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_chunk + tid_in_grp * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_chunk + tid_in_grp * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r0][k_chunk + 8 + tid_in_grp * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.s_x[stage][r1][k_chunk + 8 + tid_in_grp * 2]);
                        mma_m16n8k16_bf16(
                            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                            a0, a1, a2, a3, b0, b1,
                            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]
                        );
                    }
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait_all();
                __syncthreads();
            }
        }
    }

    if constexpr (SPLIT_K == 1) {
        __syncthreads();
    }

    // Store MMA accumulators to smem.s_out (SPLIT_K == 1) or part_buf (SPLIT_K > 1)
    const int n0 = lw * 8 + tid_in_grp * 2;
    const int n1 = n0 + 1;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + group_id;
        const int r1 = r0 + 8;
        if constexpr (SPLIT_K == 1) {
            if (r0 < M) {
                smem.s_out[sub_r][r0][n0] = acc[mt][0];
                smem.s_out[sub_r][r0][n1] = acc[mt][1];
            }
            if (r1 < M) {
                smem.s_out[sub_r][r1][n0] = acc[mt][2];
                smem.s_out[sub_r][r1][n1] = acc[mt][3];
            }
        } else {
            if (r0 < M) {
                int64_t off0 = ((static_cast<int64_t>(blk_id) * SPLIT_K + s) * M + r0) * 32;
                st_cg_f32x2(part_buf + off0 + n0, acc[mt][0], acc[mt][1]);
            }
            if (r1 < M) {
                int64_t off1 = ((static_cast<int64_t>(blk_id) * SPLIT_K + s) * M + r1) * 32;
                st_cg_f32x2(part_buf + off1 + n0, acc[mt][2], acc[mt][3]);
            }
        }
    }

    __syncthreads();

    if constexpr (SPLIT_K > 1) {
        if (threadIdx.x == 0) {
            __threadfence();
            int arrived = atomic_add_acq_rel_gpu(&counters[cta_blk_id], 1);
            s_is_last = (arrived == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!s_is_last) {
            return;
        }
        if (threadIdx.x == 0) {
            atomicExch(&counters[cta_blk_id], 0);
        }
    }

    const int num_k_blocks = G * 32;
    const int64_t out_row_stride = static_cast<int64_t>(G) * 1024;
    const int64_t out_col_base = static_cast<int64_t>(g) * 1024 + r_blk * 32;

    for (int m = lw; m < M; m += 4) {
        float val;
        if constexpr (SPLIT_K == 1) {
            val = smem.s_out[sub_r][m][lane];
        } else {
            val = 0.0f;
            #pragma unroll
            for (int sk = 0; sk < SPLIT_K; ++sk) {
                val += __ldcg(
                    part_buf + ((static_cast<int64_t>(blk_id) * SPLIT_K + sk) * M + m) * 32 + lane
                );
            }
        }

        __nv_bfloat16 bf = __float2bfloat16(val);
        if constexpr (FUSE_MXFP8) {
            float vf = __bfloat162float(bf);
            float amax = fabsf(vf);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

            uint8_t sf_byte;
            float inv_scale;
            ue8m0_scale_cuda(amax, sf_byte, inv_scale);

            float scaled = fminf(fmaxf(vf * inv_scale, -448.0f), 448.0f);
            uint8_t q_byte = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
            uint8_t* q_out = reinterpret_cast<uint8_t*>(out_ptr);
            q_out[static_cast<int64_t>(m) * out_row_stride + out_col_base + lane] = q_byte;
            if (lane == 0) {
                sf_ptr[mxfp8_sf_offset(m, blk_id, num_k_blocks)] = sf_byte;
            }
        } else {
            __nv_bfloat16* y_out = reinterpret_cast<__nv_bfloat16*>(out_ptr);
            y_out[static_cast<int64_t>(m) * out_row_stride + out_col_base + lane] = bf;
        }
    }

    if constexpr (FUSE_MXFP8) {
        const int padded_m = ((M + 127) / 128) * 128;
        for (int p = M + local_tid; p < padded_m; p += 128) {
            sf_ptr[mxfp8_sf_offset(p, blk_id, num_k_blocks)] = 0;
        }
    }
}

template <auto Fn>
inline void ensure_max_shared_carveout() {
    static int done = static_cast<int>(
        cudaFuncSetAttribute(Fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)
    );
    (void)done;
}

template <int M_TILES, int R_PER_CTA, bool FUSE_MXFP8, bool W8A16>
void dispatch_splitk(
    int split_k,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const uint8_t* w_scale_ptr,
    void* out_ptr,
    uint8_t* sf_ptr,
    float* part_buf,
    int* counters,
    int M,
    int G,
    int64_t x_stride_m,
    cudaStream_t stream
) {
    dim3 grid(split_k, 32 / R_PER_CTA, G);
    dim3 block(128 * R_PER_CTA);
    auto launch = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        if constexpr (M_TILES >= 3) {
            ensure_max_shared_carveout<sm120_wo_a_grouped_splitk_kernel<M_TILES, SK, R_PER_CTA, FUSE_MXFP8, W8A16>>();
        }
        sm120_wo_a_grouped_splitk_kernel<M_TILES, SK, R_PER_CTA, FUSE_MXFP8, W8A16>
            <<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m
            );
    };
    if constexpr (R_PER_CTA < 4) {
        if (split_k == 1) {
            launch(std::integral_constant<int, 1>{});
            return;
        }
    }
    if (split_k == 2) {
        launch(std::integral_constant<int, 2>{});
    } else if (split_k == 3) {
        launch(std::integral_constant<int, 3>{});
    } else if (split_k == 4) {
        launch(std::integral_constant<int, 4>{});
    } else {
        launch(std::integral_constant<int, 8>{});
    }
}

template <int M_TILES, bool FUSE_MXFP8, bool W8A16>
void dispatch_r(
    int split_k,
    int r_per_cta,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const uint8_t* w_scale_ptr,
    void* out_ptr,
    uint8_t* sf_ptr,
    float* part_buf,
    int* counters,
    int M,
    int G,
    int64_t x_stride_m,
    cudaStream_t stream
) {
    if (r_per_cta == 1) {
        dispatch_splitk<M_TILES, 1, FUSE_MXFP8, W8A16>(
            split_k, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    } else if (r_per_cta == 2) {
        dispatch_splitk<M_TILES, 2, FUSE_MXFP8, W8A16>(
            split_k, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    } else {
        if constexpr (W8A16) {
            dispatch_splitk<M_TILES, 4, FUSE_MXFP8, true>(
                split_k < 2 ? 2 : split_k,
                x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
            );
        } else {
            dispatch_splitk<M_TILES, 2, FUSE_MXFP8, false>(
                split_k, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
            );
        }
    }
}

template <bool FUSE_MXFP8, bool W8A16>
void dispatch_m(
    int split_k,
    int r_per_cta,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const uint8_t* w_scale_ptr,
    void* out_ptr,
    uint8_t* sf_ptr,
    float* part_buf,
    int* counters,
    int M,
    int G,
    int64_t x_stride_m,
    cudaStream_t stream
) {
    if (M <= 16) {
        dispatch_r<1, FUSE_MXFP8, W8A16>(
            split_k, r_per_cta, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    } else if (M <= 32) {
        dispatch_r<2, FUSE_MXFP8, W8A16>(
            split_k, r_per_cta, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    } else if (M <= 48) {
        dispatch_r<3, FUSE_MXFP8, W8A16>(
            split_k, r_per_cta, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    } else {
        dispatch_r<4, FUSE_MXFP8, W8A16>(
            split_k, r_per_cta, x_ptr, w_ptr, w_scale_ptr, out_ptr, sf_ptr, part_buf, counters, M, G, x_stride_m, stream
        );
    }
}

}  // namespace

void wo_a_w8a16_forward(
    torch::Tensor x,
    torch::Tensor w_fp8,
    torch::Tensor w_scale,
    torch::Tensor out,
    torch::Tensor sf,
    torch::Tensor part_buf,
    torch::Tensor counters,
    int split_k,
    int r_per_cta,
    bool fuse_mxfp8
) {
    const int M = static_cast<int>(x.size(0));
    const int G = static_cast<int>(x.size(1));
    const int64_t x_stride_m = x.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = w_fp8.data_ptr();
    const auto* s_ptr = reinterpret_cast<const uint8_t*>(w_scale.data_ptr());
    void* out_ptr = out.data_ptr();
    auto* sf_ptr = fuse_mxfp8 ? reinterpret_cast<uint8_t*>(sf.data_ptr()) : nullptr;
    auto* p_ptr = part_buf.data_ptr<float>();
    auto* c_ptr = counters.data_ptr<int>();
    if (fuse_mxfp8) {
        dispatch_m<true, true>(split_k, r_per_cta, x_ptr, w_ptr, s_ptr, out_ptr, sf_ptr, p_ptr, c_ptr, M, G, x_stride_m, stream);
    } else {
        dispatch_m<false, true>(split_k, r_per_cta, x_ptr, w_ptr, s_ptr, out_ptr, sf_ptr, p_ptr, c_ptr, M, G, x_stride_m, stream);
    }
}

void wo_a_bf16_forward(
    torch::Tensor x,
    torch::Tensor w_bf16,
    torch::Tensor out,
    torch::Tensor sf,
    torch::Tensor part_buf,
    torch::Tensor counters,
    int split_k,
    int r_per_cta,
    bool fuse_mxfp8
) {
    const int M = static_cast<int>(x.size(0));
    const int G = static_cast<int>(x.size(1));
    const int64_t x_stride_m = x.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = w_bf16.data_ptr();
    void* out_ptr = out.data_ptr();
    auto* sf_ptr = fuse_mxfp8 ? reinterpret_cast<uint8_t*>(sf.data_ptr()) : nullptr;
    auto* p_ptr = part_buf.data_ptr<float>();
    auto* c_ptr = counters.data_ptr<int>();
    if (fuse_mxfp8) {
        dispatch_m<true, false>(split_k, r_per_cta, x_ptr, w_ptr, nullptr, out_ptr, sf_ptr, p_ptr, c_ptr, M, G, x_stride_m, stream);
    } else {
        dispatch_m<false, false>(split_k, r_per_cta, x_ptr, w_ptr, nullptr, out_ptr, sf_ptr, p_ptr, c_ptr, M, G, x_stride_m, stream);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("wo_a_w8a16_forward", &wo_a_w8a16_forward);
    m.def("wo_a_bf16_forward", &wo_a_bf16_forward);
}
"""

_SM120_WOA_EXT_LOCK = threading.Lock()
_SM120_WOA_EXT = None
_SM120_WOA_WORKSPACE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sm120_woa_ext(device: torch.device):
    global _SM120_WOA_EXT
    if _SM120_WOA_EXT is not None:
        return _SM120_WOA_EXT
    with _SM120_WOA_EXT_LOCK:
        if _SM120_WOA_EXT is not None:
            return _SM120_WOA_EXT
        major, minor = torch.cuda.get_device_capability(device)
        sm = f"{major}{minor}"
        src_hash = hashlib.sha256(
            f"{_SM120_WOA_CUDA_SRC}|sm_{sm}|{torch.__version__}".encode()
        ).hexdigest()[:16]
        mod_name = f"sglang_sm120_woa_{sm}_{src_hash}"
        cache_root = os.environ.get("SGLANG_JIT_CACHE_DIR") or os.path.join(
            tempfile.gettempdir(), "sglang_sm120_opt_jit"
        )
        build_dir = os.path.join(cache_root, mod_name)
        os.makedirs(build_dir, exist_ok=True)
        so_path = os.path.join(build_dir, f"{mod_name}.so")
        lock_path = os.path.join(build_dir, "build.lock")
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                if os.path.exists(so_path):
                    spec = importlib.util.spec_from_file_location(mod_name, so_path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    _SM120_WOA_EXT = mod
                else:
                    from torch.utils.cpp_extension import load_inline

                    _SM120_WOA_EXT = load_inline(
                        name=mod_name,
                        cpp_sources="",
                        cuda_sources=_SM120_WOA_CUDA_SRC,
                        build_directory=build_dir,
                        extra_cuda_cflags=[
                            "-O3",
                            f"-gencode=arch=compute_{sm},code=sm_{sm}",
                            "-std=c++20",
                        ],
                        with_cuda=True,
                        verbose=False,
                    )
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
        return _SM120_WOA_EXT


def _get_sm120_woa_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _SM120_WOA_WORKSPACE.get(dev_idx)
    if ws is None:
        # 256 (max G=8 * 32) x 8 (max split_k) x 64 (max M) x 32 floats = 16 MiB
        part_buf = torch.empty((256 * 8 * 64 * 32,), dtype=torch.float32, device=device)
        counters = torch.zeros((256,), dtype=torch.int32, device=device)
        ws = (part_buf, counters)
        _SM120_WOA_WORKSPACE[dev_idx] = ws
    return ws


def ensure_sm120_woa_workspace(device: torch.device) -> None:
    if device.type != "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    _get_sm120_woa_ext(device)
    _get_sm120_woa_workspace(device)


def _default_r_per_cta(groups: int, m: int) -> int:
    override = os.environ.get("SGLANG_SM120_WOA_R_PER_CTA")
    if override is not None and override.strip():
        val = int(override)
        if val in (1, 2, 4):
            return val
    if os.environ.get("AX41_WOA_V5", "0") != "1":
        return 1
    if groups >= 8:
        return 4
    if groups == 4:
        return 2
    return 1


def _default_split_k(groups: int, m: int) -> int:
    override = os.environ.get("SGLANG_SM120_WOA_SPLIT_K")
    if override is not None:
        val = int(override)
        if val in (1, 2, 3, 4, 8):
            return val
    if groups == 8:
        return 4
    if groups == 4:
        return 4
    if groups == 2:
        return 8
    return 8


def pack_lossless_fp8_wo_a(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Losslessly repack an FP8-e4m3 + UE8M0-32x32 originated BF16 wo_a weight
    directly into warp-contiguous SM120 m16n8k16 MMA layout.

    Returns ``(w_fp8_packed [G, 32, 64, 4, 32, 16] uint8, s_e8m0_u8 [G, 32, 128] uint8)``
    only when ``dequant(w_fp8, s_e8m0)`` is bitwise identical to ``weight_bf16``.
    """
    if (
        weight_bf16.ndim != 3
        or weight_bf16.dtype != torch.bfloat16
        or not weight_bf16.is_cuda
        or weight_bf16.shape[0] not in (1, 2, 4, 8)
        or weight_bf16.shape[1:] != (1024, 4096)
    ):
        return None
    w = weight_bf16.contiguous()
    g, r, d = w.shape
    blocks = w.view(g, r // 32, 32, d // 32, 32).float()
    amax = blocks.abs().amax(dim=(2, 4))  # [g, 32, 128]
    normalized = amax * (1.0 / 448.0)
    bits = normalized.view(torch.int32)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    sf_i32 = torch.where(
        normalized <= 0,
        torch.zeros_like(exponent),
        torch.clamp(exponent + bump.to(torch.int32), max=254),
    )
    inv_scale = torch.where(
        sf_i32 == 0,
        torch.zeros_like(sf_i32),
        (254 - sf_i32) << 23,
    ).view(torch.float32)
    fwd_scale = torch.where(
        sf_i32 == 0,
        torch.zeros_like(sf_i32),
        sf_i32 << 23,
    ).view(torch.float32)
    q = (blocks * inv_scale[:, :, None, :, None]).clamp(-448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    reconstructed = (q.float() * fwd_scale[:, :, None, :, None]).to(
        torch.bfloat16
    ).reshape(g, r, d)
    if not torch.equal(reconstructed, w):
        return None
    # Pack [G, 1024, 4096] -> [G, 32 (r_blk), 64 (k_half), 4 (warp), 32 (lane), 16 (bytes = uint4)]
    q_packed = (
        q.reshape(g, r, d)
        .view(torch.uint8)
        .view(g, 32, 4, 8, 64, 4, 2, 4, 2)
        .permute(0, 1, 4, 2, 3, 7, 5, 6, 8)
        .reshape(g, 32, 64, 4, 32, 16)
        .contiguous()
    )
    return q_packed, sf_i32.to(torch.uint8).contiguous()


def wo_a_w8a16_small_batch(
    x: torch.Tensor,
    w_fp8_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    fuse_mxfp8: bool = False,
    split_k: int | None = None,
    r_per_cta: int | None = None,
):
    """Exact lossless W8A16 grouped split-K WO-A for G in {1,2,4,8}, 1 <= M <= 64."""
    m = x.shape[0]
    g = w_fp8_packed.shape[0]
    assert 1 <= m <= 64 and g in (1, 2, 4, 8)
    assert x.shape == (m, g, 4096) and w_fp8_packed.shape == (g, 32, 64, 4, 32, 16)
    assert w_scale.shape == (g, 32, 128)
    assert x.dtype == torch.bfloat16 and w_fp8_packed.dtype == torch.uint8
    assert x.is_cuda and w_fp8_packed.is_cuda and w_scale.is_cuda
    assert w_fp8_packed.is_contiguous() and w_scale.is_contiguous()
    if not (x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) % 8 == 0):
        x = x.contiguous()
    ext = _get_sm120_woa_ext(x.device)
    part_buf, counters = _get_sm120_woa_workspace(x.device)
    sk = _default_split_k(g, m) if split_k is None else split_k
    rc = _default_r_per_cta(g, m) if r_per_cta is None else r_per_cta
    if fuse_mxfp8:
        q = torch.empty((m, g * 1024), dtype=torch.float8_e4m3fn, device=x.device)
        padded_m = ((m + 127) // 128) * 128
        sf = torch.empty((padded_m * g * 32,), dtype=torch.uint8, device=x.device)
        ext.wo_a_w8a16_forward(x, w_fp8_packed, w_scale, q, sf, part_buf, counters, sk, rc, True)
        return q, sf
    y = torch.empty((m, g, 1024), dtype=torch.bfloat16, device=x.device)
    empty_sf = torch.empty((0,), dtype=torch.uint8, device=x.device)
    ext.wo_a_w8a16_forward(x, w_fp8_packed, w_scale, y, empty_sf, part_buf, counters, sk, rc, False)
    return y


def wo_a_bf16_grouped_small_batch(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    fuse_mxfp8: bool = False,
    split_k: int | None = None,
    r_per_cta: int | None = None,
):
    """Generalized BF16 grouped split-K WO-A for G in {1,2,4,8}, 1 <= M <= 64."""
    m = x.shape[0]
    g = weight.shape[0]
    assert 1 <= m <= 64 and g in (1, 2, 4, 8)
    assert x.shape == (m, g, 4096) and weight.shape == (g, 1024, 4096)
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and weight.is_cuda and weight.is_contiguous()
    if not (x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) % 8 == 0):
        x = x.contiguous()
    ext = _get_sm120_woa_ext(x.device)
    part_buf, counters = _get_sm120_woa_workspace(x.device)
    sk = _default_split_k(g, m) if split_k is None else split_k
    rc = _default_r_per_cta(g, m) if r_per_cta is None else r_per_cta
    if fuse_mxfp8:
        q = torch.empty((m, g * 1024), dtype=torch.float8_e4m3fn, device=x.device)
        padded_m = ((m + 127) // 128) * 128
        sf = torch.empty((padded_m * g * 32,), dtype=torch.uint8, device=x.device)
        ext.wo_a_bf16_forward(x, weight, q, sf, part_buf, counters, sk, rc, True)
        return q, sf
    y = torch.empty((m, g, 1024), dtype=torch.bfloat16, device=x.device)
    empty_sf = torch.empty((0,), dtype=torch.uint8, device=x.device)
    ext.wo_a_bf16_forward(x, weight, y, empty_sf, part_buf, counters, sk, rc, False)
    return y


@triton.jit
def _wo_a_bf16_gemv_kernel(X, W, Y, R: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    columns = tl.arange(0, D)
    x = tl.load(X + group * D + columns).to(tl.float32)
    w = tl.load(
        W + (group * R + rows[:, None]) * D + columns[None, :],
        rows[:, None] < R,
        0,
    ).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(Y + group * R + rows, result, rows < R)


def wo_a_bf16_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``einsum('tgd,grd->tgr', x, weight)`` for one token."""
    assert x.shape[0] == 1 and x.ndim == weight.ndim == 3
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and x.device == weight.device
    assert x.is_contiguous() and weight.is_contiguous()
    groups, rows, dim = weight.shape
    assert x.shape[1:] == (groups, dim) and dim == triton.next_power_of_2(dim)
    result = torch.empty((1, groups, rows), dtype=x.dtype, device=x.device)
    # One output row per CTA keeps register use low and exposes enough
    # independent weight loads for single-token decode.
    _wo_a_bf16_gemv_kernel[(rows, groups)](
        x,
        weight,
        result,
        rows,
        dim,
        1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _wo_a_partial(X, W, P, M: tl.constexpr, SX: tl.constexpr):
    tile, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = tl.arange(0, 16)
    n = tile * 64 + tl.arange(0, 64)
    k = split * 512 + tl.arange(0, 128)
    acc = tl.zeros((16, 64), tl.float32)
    for i in range(4):
        offsets = k + i * 128
        x = tl.load(
            X + m[:, None] * SX + group * 4096 + offsets[None, :], m[:, None] < M, 0
        )
        w = tl.load(W + (group * 1024 + n[None, :]) * 4096 + offsets[:, None])
        acc += tl.dot(x, w)
    tl.store(
        P + ((split * M + m[:, None]) * 2 + group) * 1024 + n[None, :],
        acc,
        m[:, None] < M,
    )


@triton.jit
def _wo_a_reduce(P, Y, E: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    split = tl.arange(0, 8)
    values = tl.load(P + split[:, None] * E + i[None, :], i[None, :] < E, 0)
    tl.store(Y + i, tl.sum(values, 0), i < E)


def wo_a_bf16_small_batch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``einsum('tgd,grd->tgr', x, weight)`` for the TP4 WO-A shape.
    Partial sums stay in FP32 until the final BF16, token-major store."""
    m = x.shape[0]
    assert 2 <= m <= 8 and x.shape[1:] == (2, 4096)
    assert weight.shape == (2, 1024, 4096) and weight.is_contiguous()
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) >= 8192
    result = torch.empty((m, 2, 1024), dtype=x.dtype, device=x.device)
    partial = torch.empty((8, m, 2, 1024), dtype=torch.float32, device=x.device)
    _wo_a_partial[(16, 2, 8)](
        x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3
    )
    _wo_a_reduce[(triton.cdiv(m * 2048, 256),)](partial, result, m * 2048, num_warps=4)
    return result


@triton.jit
def _wo_a_reduce_quant(P, Q, S, M: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * 256 + tl.arange(0, 256)
    split = tl.arange(0, 8)
    v = tl.load(P + split[:, None] * (M * 2048) + row * 2048 + i[None, :])
    y = tl.sum(v, 0).to(tl.bfloat16).to(tl.float32).reshape((8, 32))
    amax = tl.max(tl.abs(y), 1)
    sf, inv = ue8m0_scale(amax)
    quant = tl.minimum(tl.maximum(y * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + row * 2048 + i, quant.reshape((256,)))
    col = tile * 8 + tl.arange(0, 8)
    off = (col // 4) * 512 + row * 16 + col % 4
    tl.store(S + off, sf.to(tl.uint8))
    # Zero only padding rows; valid scale bytes have disjoint writers above.
    for z in tl.static_range(triton.cdiv(8192, M * 8 * 256)):
        s = (row * 8 + tile) * 256 + tl.arange(0, 256) + z * (M * 8 * 256)
        sr = (s % 512) // 16 + ((s % 16) // 4) * 32
        tl.store(S + s, 0, (s < 8192) & (sr >= M))


def _quantize_partial(p):
    m = p.shape[1]
    q = torch.empty((m, 2048), device=p.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(8192, device=p.device, dtype=torch.uint8)
    _wo_a_reduce_quant[(m, 8)](p, q, s, m, num_warps=4)
    return q, s


def wo_a_bf16_small_batch_mxfp8(x: torch.Tensor, weight: torch.Tensor):
    """WO-A with BF16 rounding followed by FlashInfer-compatible MXFP8 quantization."""
    m = x.shape[0]
    assert 2 <= m <= 8 and x.shape[1:] == (2, 4096)
    assert x.dtype == weight.dtype == torch.bfloat16
    assert weight.shape == (2, 1024, 4096) and weight.is_contiguous()
    assert x.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) >= 8192
    partial = torch.empty((8, m, 2, 1024), dtype=torch.float32, device=x.device)
    _wo_a_partial[(16, 2, 8)](
        x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3
    )
    return _quantize_partial(partial)
