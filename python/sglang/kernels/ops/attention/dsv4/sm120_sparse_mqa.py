"""SM120 native hardware MXFP4 sparse candidate MQA logits kernel.

Scores each query row against ONLY the published candidate blocks (each block =
8 contiguous compressed K tokens inside one index-K pool page) using Blackwell
SM120a block-scaled tensor-core MMA
(`mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`).
Output is 128B-row-aligned bf16 `[rows, topk_blocks * 8]` ready for
`topk_transform_sparse`, with `-inf` past `valid_lens[r]` or padded blocks
(`phys_blocks == INT32_MAX` or `< 0`).
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import tempfile
import threading
from typing import Optional

import torch


_SM120_SPARSE_MQA_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr uint16_t kBf16NegInfBits = 0xFF80u;
constexpr uint32_t kBf16NegInfPairBits = 0xFF80FF80u;
constexpr int32_t kPadBlock = 0x7fffffff;

__device__ __forceinline__ float load_weight(const float* ptr, int idx) {
    return __ldg(ptr + idx);
}

__device__ __forceinline__ float load_weight(const __nv_bfloat16* ptr, int idx) {
    return __bfloat162float(__ldg(ptr + idx));
}

__device__ __forceinline__ void mma_mxf4_m16n8k64_k0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, "
        "%11, {0, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ void mma_mxf4_m16n8k64_k1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {2, 0}, "
        "%11, {2, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb)
    );
}

template <int HEADS, int BLOCKS_PER_CTA, typename WeightT>
__global__ void __launch_bounds__(128, 6) sm120_fp4_sparse_mqa_kernel(
    const uint8_t* __restrict__ q_fp4_ptr,      // [rows, HEADS, 64]
    const uint32_t* __restrict__ q_sf_ptr,      // [rows, HEADS]
    const uint8_t* __restrict__ k_cache_ptr,    // [num_pages, page_stride] footer layout
    const WeightT* __restrict__ weights_ptr,    // [rows, HEADS]
    const int32_t* __restrict__ phys_blocks_ptr,// [rows, topk_blocks]
    const int32_t* __restrict__ valid_lens_ptr, // [rows]
    __nv_bfloat16* __restrict__ out_ptr,        // [rows, out_stride]
    int topk_blocks,
    int page_size,
    int bpp_bits,
    int bpp_mask,
    int64_t k_page_stride,
    int64_t out_stride
) {
    constexpr int M_TILES = HEADS / 16;
    constexpr int NUM_WARPS = 4;

    const int row = static_cast<int>(blockIdx.x);
    const int chunk_start = static_cast<int>(blockIdx.y) * BLOCKS_PER_CTA;
    const int chunk_end = min(chunk_start + BLOCKS_PER_CTA, topk_blocks);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int vlen = __ldg(valid_lens_ptr + row);
    __nv_bfloat16* out_row = out_ptr + static_cast<int64_t>(row) * out_stride;

    // Fast path: entire chunk is past valid_lens[row] -> store -inf without loading Q or K.
    if (chunk_start * 8 >= vlen) {
        for (int blk = chunk_start + warp_id; blk < chunk_end; blk += NUM_WARPS) {
            if (g == 0) {
                *reinterpret_cast<uint32_t*>(out_row + blk * 8 + t * 2) = kBf16NegInfPairBits;
            }
        }
        return;
    }

    // Load Q payload, Q scales, and head weights once into registers for the entire chunk.
    const uint8_t* q_row = q_fp4_ptr + static_cast<int64_t>(row) * HEADS * 64;
    const uint32_t* q_sf_row = q_sf_ptr + static_cast<int64_t>(row) * HEADS;
    const WeightT* w_row = weights_ptr + static_cast<int64_t>(row) * HEADS;

    uint32_t a0_0[M_TILES], a1_0[M_TILES], a2_0[M_TILES], a3_0[M_TILES];
    uint32_t a0_1[M_TILES], a1_1[M_TILES], a2_1[M_TILES], a3_1[M_TILES];
    uint32_t sfa[M_TILES];
    float w0[M_TILES], w1[M_TILES];

#pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        const int h0 = m * 16 + g;
        const int h1 = h0 + 8;
        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(q_row + h0 * 64);
        const uint32_t* qa1 = reinterpret_cast<const uint32_t*>(q_row + h1 * 64);
        a0_0[m] = __ldg(qa0 + t);
        a1_0[m] = __ldg(qa1 + t);
        a2_0[m] = __ldg(qa0 + 4 + t);
        a3_0[m] = __ldg(qa1 + 4 + t);
        a0_1[m] = __ldg(qa0 + 8 + t);
        a1_1[m] = __ldg(qa1 + 8 + t);
        a2_1[m] = __ldg(qa0 + 12 + t);
        a3_1[m] = __ldg(qa1 + 12 + t);
        // Scale layout for m16n8k64.scale_vec::2X {byte_id, 0}:
        // tid_in_group == 0 supplies row g (h0), tid_in_group == 1 supplies row g+8 (h1).
        sfa[m] = __ldg(q_sf_row + m * 16 + g + ((t & 1) << 3));
        w0[m] = load_weight(w_row, h0);
        w1[m] = load_weight(w_row, h1);
    }

    const int32_t* row_phys_blocks =
        phys_blocks_ptr + static_cast<int64_t>(row) * topk_blocks;
    const int scale_off_bytes = page_size * 64;

    for (int blk = chunk_start + warp_id; blk < chunk_end; blk += NUM_WARPS) {
        const int col_base = blk * 8;
        const int32_t pb = __ldg(row_phys_blocks + blk);
        if (col_base >= vlen || pb == kPadBlock || pb < 0) {
            if (g == 0) {
                *reinterpret_cast<uint32_t*>(out_row + col_base + t * 2) = kBf16NegInfPairBits;
            }
            continue;
        }

        const int64_t page = static_cast<int64_t>(pb >> bpp_bits);
        const int slot = ((pb & bpp_mask) << 3) + g;
        const uint8_t* page_ptr = k_cache_ptr + page * k_page_stride;
        const uint32_t* kb = reinterpret_cast<const uint32_t*>(page_ptr + slot * 64);

        const uint32_t b0_0 = __ldg(kb + t);
        const uint32_t b1_0 = __ldg(kb + 4 + t);
        const uint32_t b0_1 = __ldg(kb + 8 + t);
        const uint32_t b1_1 = __ldg(kb + 12 + t);
        const uint32_t sfb =
            __ldg(reinterpret_cast<const uint32_t*>(page_ptr + scale_off_bytes) + slot);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_mxf4_m16n8k64_k0(
                d0, d1, d2, d3,
                a0_0[m], a1_0[m], a2_0[m], a3_0[m],
                b0_0, b1_0,
                sfa[m], sfb
            );
            mma_mxf4_m16n8k64_k1(
                d0, d1, d2, d3,
                a0_1[m], a1_1[m], a2_1[m], a3_1[m],
                b0_1, b1_1,
                sfa[m], sfb
            );
            acc0 = fmaf(fmaxf(d0, 0.0f), w0[m], acc0);
            acc1 = fmaf(fmaxf(d1, 0.0f), w0[m], acc1);
            acc0 = fmaf(fmaxf(d2, 0.0f), w1[m], acc0);
            acc1 = fmaf(fmaxf(d3, 0.0f), w1[m], acc1);
        }

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 8);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 8);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);

        if (g == 0) {
            const int c0 = col_base + t * 2;
            const int c1 = c0 + 1;
            const __nv_bfloat16 v0 =
                (c0 < vlen) ? __float2bfloat16_rn(acc0) : __ushort_as_bfloat16(kBf16NegInfBits);
            const __nv_bfloat16 v1 =
                (c1 < vlen) ? __float2bfloat16_rn(acc1) : __ushort_as_bfloat16(kBf16NegInfBits);
            const __nv_bfloat162 packed = __halves2bfloat162(v0, v1);
            *reinterpret_cast<uint32_t*>(out_row + c0) =
                *reinterpret_cast<const uint32_t*>(&packed);
        }
    }
}

template <int HEADS, typename WeightT>
void dispatch_blocks_per_cta(
    const uint8_t* q_fp4_ptr,
    const uint32_t* q_sf_ptr,
    const uint8_t* k_cache_ptr,
    const WeightT* weights_ptr,
    const int32_t* phys_blocks_ptr,
    const int32_t* valid_lens_ptr,
    __nv_bfloat16* out_ptr,
    int rows,
    int topk_blocks,
    int page_size,
    int bpp_bits,
    int bpp_mask,
    int64_t k_page_stride,
    int64_t out_stride,
    cudaStream_t stream
) {
    if (rows <= 8) {
        constexpr int BPC = 16;
        dim3 grid(rows, (topk_blocks + BPC - 1) / BPC);
        sm120_fp4_sparse_mqa_kernel<HEADS, BPC, WeightT><<<grid, 128, 0, stream>>>(
            q_fp4_ptr, q_sf_ptr, k_cache_ptr, weights_ptr,
            phys_blocks_ptr, valid_lens_ptr, out_ptr,
            topk_blocks, page_size, bpp_bits, bpp_mask, k_page_stride, out_stride
        );
    } else {
        constexpr int BPC = 32;
        dim3 grid(rows, (topk_blocks + BPC - 1) / BPC);
        sm120_fp4_sparse_mqa_kernel<HEADS, BPC, WeightT><<<grid, 128, 0, stream>>>(
            q_fp4_ptr, q_sf_ptr, k_cache_ptr, weights_ptr,
            phys_blocks_ptr, valid_lens_ptr, out_ptr,
            topk_blocks, page_size, bpp_bits, bpp_mask, k_page_stride, out_stride
        );
    }
}

void sm120_fp4_sparse_mqa_forward(
    torch::Tensor q_fp4,
    torch::Tensor q_sf,
    torch::Tensor k_cache,
    torch::Tensor weights,
    torch::Tensor phys_blocks,
    torch::Tensor valid_lens,
    torch::Tensor out,
    int64_t page_size
) {
    const int rows = static_cast<int>(q_fp4.size(0));
    const int heads = static_cast<int>(q_fp4.size(1));
    const int topk_blocks = static_cast<int>(phys_blocks.size(1));
    if (rows == 0 || topk_blocks == 0) {
        return;
    }
    TORCH_CHECK(heads == 32 || heads == 64, "sm120_fp4_sparse_mqa supports heads=32 or 64, got ", heads);
    TORCH_CHECK(page_size >= 8 && (page_size & (page_size - 1)) == 0,
                "page_size must be a power of 2 >= 8, got ", page_size);

    const int bpp = static_cast<int>(page_size >> 3);
    const int bpp_bits = __builtin_ctz(bpp);
    const int bpp_mask = bpp - 1;
    const int64_t k_page_stride = k_cache.stride(0);
    const int64_t out_stride = out.stride(0);

    const auto* q_fp4_ptr = reinterpret_cast<const uint8_t*>(q_fp4.data_ptr());
    const auto* q_sf_ptr = reinterpret_cast<const uint32_t*>(q_sf.data_ptr<int32_t>());
    const auto* k_cache_ptr = k_cache.data_ptr<uint8_t>();
    const auto* phys_blocks_ptr = phys_blocks.data_ptr<int32_t>();
    const auto* valid_lens_ptr = valid_lens.data_ptr<int32_t>();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (weights.scalar_type() == torch::kFloat32) {
        const float* w_ptr = weights.data_ptr<float>();
        if (heads == 32) {
            dispatch_blocks_per_cta<32, float>(
                q_fp4_ptr, q_sf_ptr, k_cache_ptr, w_ptr,
                phys_blocks_ptr, valid_lens_ptr, out_ptr,
                rows, topk_blocks, static_cast<int>(page_size),
                bpp_bits, bpp_mask, k_page_stride, out_stride, stream
            );
        } else {
            dispatch_blocks_per_cta<64, float>(
                q_fp4_ptr, q_sf_ptr, k_cache_ptr, w_ptr,
                phys_blocks_ptr, valid_lens_ptr, out_ptr,
                rows, topk_blocks, static_cast<int>(page_size),
                bpp_bits, bpp_mask, k_page_stride, out_stride, stream
            );
        }
    } else if (weights.scalar_type() == torch::kBFloat16) {
        const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>());
        if (heads == 32) {
            dispatch_blocks_per_cta<32, __nv_bfloat16>(
                q_fp4_ptr, q_sf_ptr, k_cache_ptr, w_ptr,
                phys_blocks_ptr, valid_lens_ptr, out_ptr,
                rows, topk_blocks, static_cast<int>(page_size),
                bpp_bits, bpp_mask, k_page_stride, out_stride, stream
            );
        } else {
            dispatch_blocks_per_cta<64, __nv_bfloat16>(
                q_fp4_ptr, q_sf_ptr, k_cache_ptr, w_ptr,
                phys_blocks_ptr, valid_lens_ptr, out_ptr,
                rows, topk_blocks, static_cast<int>(page_size),
                bpp_bits, bpp_mask, k_page_stride, out_stride, stream
            );
        }
    } else {
        TORCH_CHECK(false, "weights must be float32 or bfloat16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm120_fp4_sparse_mqa_forward", &sm120_fp4_sparse_mqa_forward);
}
"""

_SM120_SPARSE_MQA_EXT_LOCK = threading.Lock()
_SM120_SPARSE_MQA_EXT = None


def _get_sm120_sparse_mqa_ext(device: torch.device):
    global _SM120_SPARSE_MQA_EXT
    if _SM120_SPARSE_MQA_EXT is not None:
        return _SM120_SPARSE_MQA_EXT
    with _SM120_SPARSE_MQA_EXT_LOCK:
        if _SM120_SPARSE_MQA_EXT is not None:
            return _SM120_SPARSE_MQA_EXT
        major, minor = torch.cuda.get_device_capability(device)
        sm = f"{major}{minor}a"
        src_hash = hashlib.sha256(
            f"{_SM120_SPARSE_MQA_CUDA_SRC}|sm_{sm}|{torch.__version__}".encode()
        ).hexdigest()[:16]
        mod_name = f"sglang_sm120_sparse_mqa_{sm}_{src_hash}"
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
                    _SM120_SPARSE_MQA_EXT = mod
                else:
                    from torch.utils.cpp_extension import load_inline

                    _SM120_SPARSE_MQA_EXT = load_inline(
                        name=mod_name,
                        cpp_sources="",
                        cuda_sources=_SM120_SPARSE_MQA_CUDA_SRC,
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
        return _SM120_SPARSE_MQA_EXT


def warmup_sm120_sparse_mqa(device: torch.device) -> None:
    """Eagerly compile/load the SM120 sparse MQA extension before graph capture."""
    _get_sm120_sparse_mqa_ext(device)


def sm120_fp4_sparse_mqa(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    phys_blocks: torch.Tensor,
    valid_lens: torch.Tensor,
    *,
    page_size: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute bf16 sparse candidate MQA logits ``[rows, topk_blocks * 8]``.

    Each row is 128B-aligned (`stride(0) % 64 == 0` in bf16) for direct use with
    `topk_transform_sparse`. Positions `>= valid_lens[r]` or belonging to padded
    blocks (`phys_blocks == INT32_MAX` or `< 0`) are set to `-inf`.
    """
    rows = q_fp4.shape[0]
    if q_fp4.ndim == 4:
        assert q_fp4.shape[1] == 1 and q_fp4.shape[3] == 64, q_fp4.shape
        heads = q_fp4.shape[2]
        q_fp4_3d = q_fp4.view(rows, heads, 64)
        q_sf_2d = q_sf.view(rows, heads)
    else:
        assert q_fp4.ndim == 3 and q_fp4.shape[2] == 64, q_fp4.shape
        heads = q_fp4.shape[1]
        q_fp4_3d = q_fp4
        q_sf_2d = q_sf.view(rows, heads)

    if not q_fp4_3d.is_contiguous():
        q_fp4_3d = q_fp4_3d.contiguous()
    if not q_sf_2d.is_contiguous():
        q_sf_2d = q_sf_2d.contiguous()
    weights_2d = weights.view(rows, heads)
    if not weights_2d.is_contiguous():
        weights_2d = weights_2d.contiguous()
    if not phys_blocks.is_contiguous():
        phys_blocks = phys_blocks.contiguous()
    if not valid_lens.is_contiguous():
        valid_lens = valid_lens.contiguous()

    assert k_cache.dtype == torch.uint8 and k_cache.stride(-1) == 1
    if page_size is None:
        page_size = k_cache.shape[1] if k_cache.ndim == 4 else k_cache.shape[1] // 68
    if k_cache.ndim == 4:
        assert k_cache.shape[1] == page_size and k_cache.shape[3] == 68
        assert k_cache.stride(1) == 68

    topk_blocks = phys_blocks.shape[1]
    width = topk_blocks * 8
    if out is None:
        stride = ((width + 63) // 64) * 64
        buf = torch.empty((rows, stride), dtype=torch.bfloat16, device=q_fp4.device)
        out = buf[:, :width]
    else:
        assert out.shape == (rows, width) and out.dtype == torch.bfloat16
        assert out.stride(1) == 1 and out.stride(0) % 8 == 0

    if rows == 0 or topk_blocks == 0:
        return out

    ext = _get_sm120_sparse_mqa_ext(q_fp4.device)
    ext.sm120_fp4_sparse_mqa_forward(
        q_fp4_3d,
        q_sf_2d,
        k_cache,
        weights_2d,
        phys_blocks,
        valid_lens,
        out,
        int(page_size),
    )
    return out
