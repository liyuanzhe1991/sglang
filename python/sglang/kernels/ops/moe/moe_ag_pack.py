"""Bit-exact SM120 single-pass fused NVFP4 MoE All-Gather pack and unpack+swizzle.

Env-gated via ``SGLANG_CP_FUSED_FP4_AG=1`` (default OFF).
Generalized for all single-node CP topologies (``CP=2``, ``CP=4``, ``CP=8``).
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import os
import threading
from typing import Optional, Tuple

import torch

from sglang.srt.utils.log_utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_EXT_LOCK = threading.Lock()
_EXT_MODULE = None
_LOGGED_ENABLED = False

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

__device__ __forceinline__ void copy_bytes_vec(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    int nbytes,
    int tid,
    int stride
) {
    bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        int n16 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < n16; i += stride) {
            d4[i] = __ldg(s4 + i);
        }
        int tail = n16 << 4;
        for (int i = tail + tid; i < nbytes; i += stride) {
            dst[i] = __ldg(src + i);
        }
    } else if ((((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u)) {
        int n4 = nbytes >> 2;
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src);
        for (int i = tid; i < n4; i += stride) {
            d1[i] = __ldg(s1 + i);
        }
        int tail = n4 << 2;
        for (int i = tail + tid; i < nbytes; i += stride) {
            dst[i] = __ldg(src + i);
        }
    } else {
        for (int i = tid; i < nbytes; i += stride) {
            dst[i] = __ldg(src + i);
        }
    }
}

__global__ void pack_moe_ag_payload_kernel(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ tw,
    const uint8_t* __restrict__ ti,
    uint8_t* __restrict__ packed,
    int M,
    int b_x,
    int b_sf,
    int b_tw,
    int b_ti,
    int64_t tw_row_stride_bytes,
    int64_t ti_row_stride_bytes
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int64_t row_bytes = static_cast<int64_t>(b_x) + b_sf + b_tw + b_ti;
    uint8_t* dst = packed + static_cast<int64_t>(row) * row_bytes;

    copy_bytes_vec(dst, x + static_cast<int64_t>(row) * b_x, b_x, tid, nthreads);
    copy_bytes_vec(dst + b_x, x_sf + static_cast<int64_t>(row) * b_sf, b_sf, tid, nthreads);
    copy_bytes_vec(dst + b_x + b_sf, tw + static_cast<int64_t>(row) * tw_row_stride_bytes, b_tw, tid, nthreads);
    copy_bytes_vec(dst + b_x + b_sf + b_tw, ti + static_cast<int64_t>(row) * ti_row_stride_bytes, b_ti, tid, nthreads);
}

// SM120 NVFP4 block-16 quantization matching FlashInfer fp4_quantize bit-for-bit
__device__ __forceinline__ float fast_rcp_approx_ftz(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7)
    );
    return out;
}

__global__ void quant_and_pack_moe_ag_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ global_scale_ptr,
    const uint8_t* __restrict__ tw,
    const uint8_t* __restrict__ ti,
    uint8_t* __restrict__ packed,
    int M,
    int H,
    int b_tw,
    int b_ti,
    int64_t hidden_row_stride,
    int64_t tw_row_stride_bytes,
    int64_t ti_row_stride_bytes
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int b_x = H >> 1;
    int b_sf = H >> 4;
    int64_t row_bytes = static_cast<int64_t>(b_x) + b_sf + b_tw + b_ti;
    uint8_t* dst = packed + static_cast<int64_t>(row) * row_bytes;
    const __nv_bfloat16* hrow = hidden + static_cast<int64_t>(row) * hidden_row_stride;
    const float sf_scale_val = __ldg(global_scale_ptr);

    for (int blk = tid; blk < b_sf; blk += nthreads) {
        const uint4* h4 = reinterpret_cast<const uint4*>(hrow + (blk << 4));
        uint4 v0 = __ldg(h4);
        uint4 v1 = __ldg(h4 + 1);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

        __nv_bfloat162 amax2 = __habs2(b2_0[0]);
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            amax2 = __hmax2(amax2, __habs2(b2_0[i]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            amax2 = __hmax2(amax2, __habs2(b2_1[i]));
        }
        float vec_max = __bfloat162float(__hmax(amax2.x, amax2.y));
        float sf_val = sf_scale_val * (vec_max * fast_rcp_approx_ftz(6.0f));
        __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(sf_val);
        uint8_t sf_u8 = sf_fp8.__x;
        dst[b_x + blk] = sf_u8;

        float sf_deq = static_cast<float>(sf_fp8);
        float out_scale = (sf_deq != 0.0f)
            ? fast_rcp_approx_ftz(sf_deq * fast_rcp_approx_ftz(sf_scale_val))
            : 0.0f;

        float2 p0 = __bfloat1622float2(b2_0[0]);
        float2 p1 = __bfloat1622float2(b2_0[1]);
        float2 p2 = __bfloat1622float2(b2_0[2]);
        float2 p3 = __bfloat1622float2(b2_0[3]);
        float2 p4 = __bfloat1622float2(b2_1[0]);
        float2 p5 = __bfloat1622float2(b2_1[1]);
        float2 p6 = __bfloat1622float2(b2_1[2]);
        float2 p7 = __bfloat1622float2(b2_1[3]);

        uint2 q_out;
        q_out.x = cvt_f32x8_to_e2m1x8(
            p0.x * out_scale, p0.y * out_scale, p1.x * out_scale, p1.y * out_scale,
            p2.x * out_scale, p2.y * out_scale, p3.x * out_scale, p3.y * out_scale
        );
        q_out.y = cvt_f32x8_to_e2m1x8(
            p4.x * out_scale, p4.y * out_scale, p5.x * out_scale, p5.y * out_scale,
            p6.x * out_scale, p6.y * out_scale, p7.x * out_scale, p7.y * out_scale
        );
        reinterpret_cast<uint2*>(dst)[blk] = q_out;
    }

    copy_bytes_vec(dst + b_x + b_sf, tw + static_cast<int64_t>(row) * tw_row_stride_bytes, b_tw, tid, nthreads);
    copy_bytes_vec(dst + b_x + b_sf + b_tw, ti + static_cast<int64_t>(row) * ti_row_stride_bytes, b_ti, tid, nthreads);
}

__global__ void unpack_moe_ag_and_swizzle_sf_kernel(
    const uint8_t* __restrict__ gathered,
    uint8_t* __restrict__ x_out,
    uint8_t* __restrict__ x_sf_swz,
    uint8_t* __restrict__ tw_out,
    uint8_t* __restrict__ ti_out,
    int M,
    int b_x,
    int b_sf,
    int b_tw,
    int b_ti,
    int num_k_tiles
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    int tile_m = row >> 7;
    int m_in = row & 127;
    int r32 = m_in & 31;
    int g4 = m_in >> 5;
    uint32_t* sf_dst_u32 = reinterpret_cast<uint32_t*>(x_sf_swz);
    int64_t tile_m_base = static_cast<int64_t>(tile_m) * num_k_tiles;
    int row_tile_off = (r32 << 2) + g4;

    if (row < M) {
        int64_t row_bytes = static_cast<int64_t>(b_x) + b_sf + b_tw + b_ti;
        const uint8_t* src = gathered + static_cast<int64_t>(row) * row_bytes;

        copy_bytes_vec(x_out + static_cast<int64_t>(row) * b_x, src, b_x, tid, nthreads);
        copy_bytes_vec(tw_out + static_cast<int64_t>(row) * b_tw, src + b_x + b_sf, b_tw, tid, nthreads);
        copy_bytes_vec(ti_out + static_cast<int64_t>(row) * b_ti, src + b_x + b_sf + b_tw, b_ti, tid, nthreads);

        const uint8_t* sf_src = src + b_x;
        bool sf_aligned4 = ((reinterpret_cast<uintptr_t>(sf_src) & 3u) == 0u) && ((b_sf & 3) == 0);
        if (sf_aligned4) {
            const uint32_t* sf_src_u32 = reinterpret_cast<const uint32_t*>(sf_src);
            for (int tk = tid; tk < num_k_tiles; tk += nthreads) {
                sf_dst_u32[((tile_m_base + tk) << 7) + row_tile_off] = __ldg(sf_src_u32 + tk);
            }
        } else {
            for (int tk = tid; tk < num_k_tiles; tk += nthreads) {
                int c0 = tk << 2;
                uint32_t v = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c0 + j < b_sf) {
                        v |= static_cast<uint32_t>(__ldg(sf_src + c0 + j)) << (j << 3);
                    }
                }
                sf_dst_u32[((tile_m_base + tk) << 7) + row_tile_off] = v;
            }
        }
    } else {
        for (int tk = tid; tk < num_k_tiles; tk += nthreads) {
            sf_dst_u32[((tile_m_base + tk) << 7) + row_tile_off] = 0u;
        }
    }
}

void launch_pack(
    torch::Tensor x,
    torch::Tensor x_sf,
    torch::Tensor tw,
    torch::Tensor ti,
    torch::Tensor packed,
    int b_x, int b_sf, int b_tw, int b_ti,
    int64_t tw_row_stride_bytes,
    int64_t ti_row_stride_bytes
) {
    int M = x.size(0);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pack_moe_ag_payload_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(x_sf.data_ptr()),
        reinterpret_cast<const uint8_t*>(tw.data_ptr()),
        reinterpret_cast<const uint8_t*>(ti.data_ptr()),
        reinterpret_cast<uint8_t*>(packed.data_ptr()),
        M, b_x, b_sf, b_tw, b_ti, tw_row_stride_bytes, ti_row_stride_bytes
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_quant_and_pack_bf16(
    torch::Tensor hidden,
    torch::Tensor global_scale,
    torch::Tensor tw,
    torch::Tensor ti,
    torch::Tensor packed,
    int b_tw, int b_ti,
    int64_t hidden_row_stride,
    int64_t tw_row_stride_bytes,
    int64_t ti_row_stride_bytes
) {
    int M = hidden.size(0);
    int H = hidden.size(1);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int threads = ((H >> 4) <= 256) ? 256 : 320;
    quant_and_pack_moe_ag_bf16_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr<at::BFloat16>()),
        global_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(tw.data_ptr()),
        reinterpret_cast<const uint8_t*>(ti.data_ptr()),
        reinterpret_cast<uint8_t*>(packed.data_ptr()),
        M, H, b_tw, b_ti, hidden_row_stride, tw_row_stride_bytes, ti_row_stride_bytes
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_unpack_and_swizzle(
    torch::Tensor gathered,
    torch::Tensor x_out,
    torch::Tensor x_sf_swz,
    torch::Tensor tw_out,
    torch::Tensor ti_out,
    int b_x, int b_sf, int b_tw, int b_ti
) {
    int M = gathered.size(0);
    if (M == 0) return;
    int padded_M = ((M + 127) / 128) * 128;
    int num_k_tiles = (b_sf + 3) / 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    unpack_moe_ag_and_swizzle_sf_kernel<<<padded_M, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(gathered.data_ptr()),
        reinterpret_cast<uint8_t*>(x_out.data_ptr()),
        reinterpret_cast<uint8_t*>(x_sf_swz.data_ptr()),
        reinterpret_cast<uint8_t*>(tw_out.data_ptr()),
        reinterpret_cast<uint8_t*>(ti_out.data_ptr()),
        M, b_x, b_sf, b_tw, b_ti, num_k_tiles
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_pack", &launch_pack);
    m.def("launch_quant_and_pack_bf16", &launch_quant_and_pack_bf16);
    m.def("launch_unpack_and_swizzle", &launch_unpack_and_swizzle);
}
"""


def _get_ext():
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        cache_root = (
            os.environ.get("SGLANG_JIT_CACHE_DIR")
            or os.environ.get("TORCH_EXTENSIONS_DIR")
            or "/tmp/sglang_sm120_jit"
        )
        major, minor = torch.cuda.get_device_capability()
        arch_tag = "12.0a" if (major, minor) == (12, 0) else f"{major}.{minor}"
        src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
        ext_name = f"sm120_moe_ag_pack_sm{major}{minor}_{src_hash}"
        build_dir = os.path.join(cache_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        so_path = os.path.join(build_dir, f"{ext_name}.so")
        lock_path = os.path.join(build_dir, ".build.lock")
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                if os.path.exists(so_path):
                    spec = importlib.util.spec_from_file_location(ext_name, so_path)
                    mod = importlib.util.module_from_spec(spec)
                    assert spec is not None and spec.loader is not None
                    spec.loader.exec_module(mod)
                    _EXT_MODULE = mod
                else:
                    from torch.utils.cpp_extension import load_inline

                    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_tag
                    _EXT_MODULE = load_inline(
                        name=ext_name,
                        cpp_sources="",
                        cuda_sources=_CUDA_SRC,
                        build_directory=build_dir,
                        extra_cuda_cflags=["-O3"],
                        with_cuda=True,
                        verbose=False,
                    )
            finally:
                if prev_arch is None:
                    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                else:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
                fcntl.flock(lf, fcntl.LOCK_UN)
        return _EXT_MODULE


def _log_enabled_once() -> None:
    global _LOGGED_ENABLED
    if _LOGGED_ENABLED:
        return
    _LOGGED_ENABLED = True
    log_info_on_rank0(
        logger, "Enabled bit-exact fused CP FP4 MoE all-gather pack/unpack"
    )


def is_cp_fused_fp4_ag_enabled() -> bool:
    for env_name in ("SGLANG_CP_FUSED_FP4_AG", "SGLANG_OPT_FUSED_MOE_AG_PACK"):
        if os.environ.get(env_name, "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return True
    return False


def pack_moe_ag_payload(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact single-pass pack of [x, x_sf, topk_weights, topk_ids] into [M, row_bytes] uint8."""
    _log_enabled_once()
    seq_len = x.shape[0]
    b_x = x.shape[1] * x.element_size()
    b_sf = x_sf.shape[1] * x_sf.element_size()
    b_tw = topk_weights.shape[1] * topk_weights.element_size()
    b_ti = topk_ids.shape[1] * topk_ids.element_size()
    row_bytes = b_x + b_sf + b_tw + b_ti

    if out is None:
        out = torch.empty((seq_len, row_bytes), dtype=torch.uint8, device=x.device)
    if seq_len == 0:
        return out

    if not x.is_contiguous():
        x = x.contiguous()
    if not x_sf.is_contiguous():
        x_sf = x_sf.contiguous()
    if topk_weights.stride(1) != 1:
        topk_weights = topk_weights.contiguous()
    if topk_ids.stride(1) != 1:
        topk_ids = topk_ids.contiguous()

    tw_row_stride_bytes = topk_weights.stride(0) * topk_weights.element_size()
    ti_row_stride_bytes = topk_ids.stride(0) * topk_ids.element_size()

    _get_ext().launch_pack(
        x,
        x_sf,
        topk_weights,
        topk_ids,
        out,
        b_x,
        b_sf,
        b_tw,
        b_ti,
        tw_row_stride_bytes,
        ti_row_stride_bytes,
    )
    return out


def quant_and_pack_moe_ag_payload(
    hidden_states: torch.Tensor,
    global_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact fused BF16->NVFP4 block-16 quantize + single-pass pack into [M, row_bytes] uint8."""
    _log_enabled_once()
    seq_len, hidden_dim = hidden_states.shape
    b_x = hidden_dim // 2
    b_sf = hidden_dim // 16
    b_tw = topk_weights.shape[1] * topk_weights.element_size()
    b_ti = topk_ids.shape[1] * topk_ids.element_size()
    row_bytes = b_x + b_sf + b_tw + b_ti

    if out is None:
        out = torch.empty(
            (seq_len, row_bytes), dtype=torch.uint8, device=hidden_states.device
        )
    if seq_len == 0:
        return out

    if (
        hidden_states.stride(1) != 1
        or (hidden_states.stride(0) % 8) != 0
        or (hidden_states.data_ptr() % 16) != 0
    ):
        hidden_states = hidden_states.contiguous()
    if topk_weights.stride(1) != 1:
        topk_weights = topk_weights.contiguous()
    if topk_ids.stride(1) != 1:
        topk_ids = topk_ids.contiguous()

    tw_row_stride_bytes = topk_weights.stride(0) * topk_weights.element_size()
    ti_row_stride_bytes = topk_ids.stride(0) * topk_ids.element_size()

    _get_ext().launch_quant_and_pack_bf16(
        hidden_states,
        global_scale,
        topk_weights,
        topk_ids,
        out,
        b_tw,
        b_ti,
        hidden_states.stride(0),
        tw_row_stride_bytes,
        ti_row_stride_bytes,
    )
    return out


def unpack_moe_ag_and_swizzle_sf(
    gathered: torch.Tensor,
    b_x: int,
    b_sf: int,
    b_tw: int,
    b_ti: int,
    tw_dtype: torch.dtype,
    ti_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact single-pass unpack of gathered payload + 128x4 FlashInfer scale interleave."""
    _log_enabled_once()
    seq_len = gathered.shape[0]
    device = gathered.device
    if not gathered.is_contiguous():
        gathered = gathered.contiguous()

    tw_elem = torch.empty((), dtype=tw_dtype).element_size()
    ti_elem = torch.empty((), dtype=ti_dtype).element_size()
    topk_w = b_tw // tw_elem
    topk_i = b_ti // ti_elem

    x_out = torch.empty((seq_len, b_x), dtype=torch.uint8, device=device)
    tw_out = torch.empty((seq_len, topk_w), dtype=tw_dtype, device=device)
    ti_out = torch.empty((seq_len, topk_i), dtype=ti_dtype, device=device)

    if seq_len == 0:
        x_sf_swz = torch.empty((0, b_sf), dtype=torch.uint8, device=device)
        return x_out, x_sf_swz, tw_out, ti_out

    padded_m = ((seq_len + 127) // 128) * 128
    padded_k = ((b_sf + 3) // 4) * 4
    x_sf_swz = torch.empty((padded_m * padded_k,), dtype=torch.uint8, device=device)

    _get_ext().launch_unpack_and_swizzle(
        gathered,
        x_out,
        x_sf_swz,
        tw_out,
        ti_out,
        b_x,
        b_sf,
        b_tw,
        b_ti,
    )
    return x_out, x_sf_swz, tw_out, ti_out
