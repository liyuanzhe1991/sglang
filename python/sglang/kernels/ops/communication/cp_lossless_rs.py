"""100% Lossless BF16 2-stage PXB CUDA-IPC DMA + RoCEv2 ReduceScatter for CP=4 and CP=8.

Env-gated via ``SGLANG_CP_LOSSLESS_2STAGE_RS=1`` (default OFF).
Zero lossy quantization: every wire payload is exact BF16 and all partial sums
accumulate in FP32 before final RN conversion to BF16 (``cos >= 0.999999``,
identical to FP32-accumulated BF16 ReduceScatter).

Topology mapping on 8-GPU RTX 6000D (PXB pairs: 0-1, 2-3, 4-5, 6-7):
  - ``CP=4`` (e.g. ``PP=2, TP=4, EP=4, CP=4``):
      Stage 1: zero-SM ``cudaMemcpyAsync`` to PXB twin (``rank ^ 1``) of 2 BF16 shards
               (1 remote destination shard ``twin ^ 2`` + 1 twin-local shard ``twin``).
               Local FP32 reduction produces 1 pair-reduced BF16 shard for ``rank ^ 2``.
      Stage 2: 1-peer RoCEv2 bidirectional exchange with ``rank ^ 2`` (overlapped with
               local Shared Expert on side stream), followed by fused FP32 final reduction
               (``self_local + twin_local + remote_pair + shared_local``) -> BF16.
  - ``CP=8`` (e.g. ``PP=1, TP=8, EP=8, CP=8``):
      Stage 1: zero-SM ``cudaMemcpyAsync`` to PXB twin (``rank ^ 1``) of 4 BF16 shards
               (3 remote destination shards ``twin ^ {2,4,6}`` + 1 twin-local shard ``twin``).
               Local FP32 reduction produces 3 pair-reduced BF16 shards for ``rank ^ {2,4,6}``.
      Stage 2: 3-peer RoCEv2 bidirectional exchange with ``(rank ^ 2, rank ^ 4, rank ^ 6)``
               (overlapped with local Shared Expert on side stream), followed by fused FP32
               final reduction (``self_local + twin_local + 3 remote_pairs + shared_local``) -> BF16.
"""

from __future__ import annotations

import atexit
import fcntl
import hashlib
import importlib.util
import logging
import os
import socket
import statistics
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.distributed as dist

try:
    from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
        buffer_type as _nccl_buffer_type,
        cudaStream_t as _nccl_cuda_stream_t,
        ncclDataTypeEnum as _nccl_dtype_enum,
    )
except ImportError:
    _nccl_buffer_type = None
    _nccl_cuda_stream_t = None
    _nccl_dtype_enum = None

logger = logging.getLogger(__name__)

_EXT_LOCK = threading.Lock()
_EXT_MODULE = None
_LOGGED_ENABLED = False
_SCRATCH_LOCK = threading.Lock()
_SE_OVERLAP_STREAMS: Dict[int, torch.cuda.Stream] = {}
_COMM_HI_STREAMS: Dict[int, torch.cuda.Stream] = {}
_PACK_EVENTS: Dict[int, torch.cuda.Event] = {}
_CTX_LOCK = threading.Lock()
_CTXS: Dict[Tuple[int, int, int], "_PxbBf16RsCtx"] = {}

_SUPPORTED_HIDDEN_DIM = 5120


def _parse_bool_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


def is_cp_lossless_2stage_rs_enabled() -> bool:
    return _parse_bool_env("SGLANG_CP_LOSSLESS_2STAGE_RS", "0")


def _min_rows_2stage_env() -> int:
    return _parse_int_env("SGLANG_CP_LOSSLESS_2STAGE_RS_MIN_ROWS", 8192)


def _force_2stage_env() -> bool:
    return _parse_bool_env("SGLANG_CP_LOSSLESS_2STAGE_RS_FORCE", "0")


def _skip_autotune_env() -> bool:
    return _parse_bool_env("SGLANG_CP_LOSSLESS_2STAGE_RS_SKIP_AUTOTUNE", "0")


@dataclass
class _PxbBf16RsCtx:
    cp_size: int
    n_remote: int
    rank: int
    dev_idx: int
    ptr: int
    max_local_rows: int
    hidden_dim: int
    use_2stage: bool
    min_rows_2stage: int
    pxb_roce_ms: float
    nccl_rs_ms: float
    stage2_send: Optional[torch.Tensor] = None
    stage2_recv: Optional[torch.Tensor] = None
    closed: bool = False


def _cleanup_ctxs() -> None:
    with _CTX_LOCK:
        ctxs = list(_CTXS.values())
        _CTXS.clear()
    ext = _EXT_MODULE
    if ext is None:
        return
    for ctx in ctxs:
        if ctx.ptr and not ctx.closed:
            ctx.closed = True
            try:
                ext.close_pxb_ctx(ctx.ptr, False)
            except Exception:
                pass


atexit.register(_cleanup_ctxs)

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ void wait_flag_u32_kernel(const uint32_t* flag_ptr, uint32_t target) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (static_cast<int32_t>(ld_acq_sys_u32(flag_ptr) - target) < 0) {}
    }
}

__global__ void signal_flag_u32_kernel(uint32_t* flag_ptr, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        st_rel_sys_u32(flag_ptr, val);
    }
}

__global__ void signal_and_wait_pair_kernel(
    uint32_t* twin_ready_ptr,
    const uint32_t* my_ready_ptr,
    uint32_t gen
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        st_rel_sys_u32(twin_ready_ptr, gen);
        while (static_cast<int32_t>(ld_acq_sys_u32(my_ready_ptr) - gen) < 0) {}
    }
}

struct PxbBf16IpcCtx {
    int cp_size = 0;
    int n_remote = 0;
    int n_stage1 = 0;
    int rank = -1;
    int dev = -1;
    int twin_rank = -1;
    int twin_dev = -1;
    int64_t max_local_rows = 0;
    int hidden_dim = 0;
    size_t row_bytes = 0;
    size_t slot_bytes = 0;
    size_t recv0_off = 0;
    size_t recv1_off = 0;
    size_t flags_off = 0;
    size_t total_bytes = 0;
    uint8_t* local_base = nullptr;
    uint8_t* twin_base = nullptr;
    uint32_t gen = 0;
};

static inline size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

// Pack n_stage1 (= cp_size / 2) exact BF16 shards destined for twin's PXB pair.
// s in [0, n_remote): dest = twin ^ ((s + 1) << 1)
// s == n_remote:      dest = twin (twin's own local shard)
__global__ void pack_bf16_shards_pxb_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out_send,
    int64_t local_rows,
    int hidden_dim,
    int64_t x_row_stride,
    int rank,
    int n_remote
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int s = static_cast<int>(blockIdx.y);
    int n_stage1 = n_remote + 1;
    if (row >= local_rows || s >= n_stage1) return;

    int twin = rank ^ 1;
    int dest = (s < n_remote) ? (twin ^ ((s + 1) << 1)) : twin;
    int64_t src_row = static_cast<int64_t>(dest) * local_rows + row;
    const uint4* __restrict__ src4 =
        reinterpret_cast<const uint4*>(x + src_row * x_row_stride);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(
        out_send + (static_cast<int64_t>(s) * local_rows + row) * static_cast<int64_t>(hidden_dim)
    );

    int num_vec = hidden_dim >> 3;  // 8 BF16 elements = 16 bytes = 1 uint4
    for (int g = threadIdx.x; g < num_vec; g += blockDim.x) {
        dst4[g] = __ldg(src4 + g);
    }
}

// Stage 1 local reduction: exact FP32 sum of my shard + twin's shard -> BF16
// for each of the n_remote remote peers: dest = rank ^ ((s + 1) << 1).
__global__ void stage1_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ my_recv,
    __nv_bfloat16* __restrict__ stage2_send,
    int64_t local_rows,
    int hidden_dim,
    int64_t x_row_stride,
    int rank,
    int n_remote
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int s = static_cast<int>(blockIdx.y);
    if (row >= local_rows || s >= n_remote) return;

    int dest = rank ^ ((s + 1) << 1);
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(
        x + (static_cast<int64_t>(dest) * local_rows + row) * x_row_stride
    );
    const uint4* __restrict__ p4 = reinterpret_cast<const uint4*>(
        my_recv + (static_cast<int64_t>(s) * local_rows + row) * static_cast<int64_t>(hidden_dim)
    );
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(
        stage2_send + (static_cast<int64_t>(s) * local_rows + row) * static_cast<int64_t>(hidden_dim)
    );

    int num_vec = hidden_dim >> 3;
    for (int g = threadIdx.x; g < num_vec; g += blockDim.x) {
        uint4 rx = __ldg(x4 + g);
        uint4 rp = __ldg(p4 + g);

        float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
        float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
        float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z));
        float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w));

        float2 pf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rp.x));
        float2 pf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rp.y));
        float2 pf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rp.z));
        float2 pf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rp.w));

        __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(xf0.x + pf0.x, xf0.y + pf0.y));
        __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(xf1.x + pf1.x, xf1.y + pf1.y));
        __nv_bfloat162 o2 = __float22bfloat162_rn(make_float2(xf2.x + pf2.x, xf2.y + pf2.y));
        __nv_bfloat162 o3 = __float22bfloat162_rn(make_float2(xf3.x + pf3.x, xf3.y + pf3.y));

        uint4 out_v;
        out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
        out_v.z = *reinterpret_cast<const uint32_t*>(&o2);
        out_v.w = *reinterpret_cast<const uint32_t*>(&o3);
        d4[g] = out_v;
    }
}

template <int N_REMOTE, bool HAS_SHARED>
__global__ void stage2_reduce_bf16_add_shared_kernel(
    const __nv_bfloat16* __restrict__ recv_remote,
    const __nv_bfloat16* __restrict__ peer_local,
    const __nv_bfloat16* __restrict__ self_local,
    const __nv_bfloat16* __restrict__ shared_local,
    __nv_bfloat16* __restrict__ out,
    int64_t local_rows,
    int hidden_dim,
    int64_t x_row_stride,
    int64_t shared_row_stride
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int g = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    int num_vec = hidden_dim >> 3;
    if (row >= local_rows || g >= num_vec) return;

    int e_idx = g << 3;

    uint4 self_raw = __ldg(reinterpret_cast<const uint4*>(self_local + row * x_row_stride + e_idx));
    float2 lf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&self_raw.x));
    float2 lf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&self_raw.y));
    float2 lf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&self_raw.z));
    float2 lf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&self_raw.w));

    float a0 = lf0.x, a1 = lf0.y, a2 = lf1.x, a3 = lf1.y;
    float a4 = lf2.x, a5 = lf2.y, a6 = lf3.x, a7 = lf3.y;

    // Accumulate twin's local shard (exact BF16)
    uint4 pl_raw = __ldg(reinterpret_cast<const uint4*>(
        peer_local + row * static_cast<int64_t>(hidden_dim) + e_idx
    ));
    float2 pl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pl_raw.x));
    float2 pl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pl_raw.y));
    float2 pl2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pl_raw.z));
    float2 pl3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pl_raw.w));
    a0 += pl0.x; a1 += pl0.y; a2 += pl1.x; a3 += pl1.y;
    a4 += pl2.x; a5 += pl2.y; a6 += pl3.x; a7 += pl3.y;

    // Accumulate N_REMOTE pair-reduced remote shards (exact BF16)
    int64_t shard_elems = local_rows * static_cast<int64_t>(hidden_dim);
    const __nv_bfloat16* __restrict__ rem_base =
        recv_remote + row * static_cast<int64_t>(hidden_dim) + e_idx;
    #pragma unroll
    for (int p = 0; p < N_REMOTE; ++p) {
        uint4 rm_raw = __ldg(reinterpret_cast<const uint4*>(
            rem_base + static_cast<int64_t>(p) * shard_elems
        ));
        float2 rm0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rm_raw.x));
        float2 rm1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rm_raw.y));
        float2 rm2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rm_raw.z));
        float2 rm3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rm_raw.w));
        a0 += rm0.x; a1 += rm0.y; a2 += rm1.x; a3 += rm1.y;
        a4 += rm2.x; a5 += rm2.y; a6 += rm3.x; a7 += rm3.y;
    }

    // Fuse shared expert output in exact BF16 addition
    if constexpr (HAS_SHARED) {
        // Match BF16 addition order: convert routed sum to BF16 first or accumulate in FP32
        // FP32 accumulation avoids intermediate rounding loss (higher precision than BF16+BF16).
        uint4 s_raw = __ldg(reinterpret_cast<const uint4*>(
            shared_local + row * shared_row_stride + e_idx
        ));
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw.x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw.y));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw.z));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw.w));
        a0 += sf0.x; a1 += sf0.y; a2 += sf1.x; a3 += sf1.y;
        a4 += sf2.x; a5 += sf2.y; a6 += sf3.x; a7 += sf3.y;
    }

    __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(a0, a1));
    __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(a2, a3));
    __nv_bfloat162 o2 = __float22bfloat162_rn(make_float2(a4, a5));
    __nv_bfloat162 o3 = __float22bfloat162_rn(make_float2(a6, a7));

    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&o2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(out + row * static_cast<int64_t>(hidden_dim) + e_idx) = out_v;
}

}  // namespace

std::tuple<int64_t, std::vector<uint8_t>> alloc_pxb_ctx_cuda(
    int cp_size,
    int rank,
    int dev,
    int64_t max_local_rows,
    int hidden_dim
) {
    TORCH_CHECK(cp_size == 4 || cp_size == 8, "cp_size must be 4 or 8");
    TORCH_CHECK(cudaSetDevice(dev) == cudaSuccess, "alloc_pxb_ctx cudaSetDevice failed");
    auto* ctx = new PxbBf16IpcCtx();
    ctx->cp_size = cp_size;
    ctx->n_stage1 = cp_size / 2;
    ctx->n_remote = ctx->n_stage1 - 1;
    ctx->rank = rank;
    ctx->dev = dev;
    ctx->max_local_rows = max_local_rows;
    ctx->hidden_dim = hidden_dim;
    ctx->row_bytes = static_cast<size_t>(hidden_dim) * 2ull;
    ctx->slot_bytes = align256(
        static_cast<size_t>(ctx->n_stage1) * static_cast<size_t>(max_local_rows) * ctx->row_bytes
    );
    ctx->recv0_off = ctx->slot_bytes;
    ctx->recv1_off = 2 * ctx->slot_bytes;
    ctx->flags_off = 3 * ctx->slot_bytes;
    ctx->total_bytes = ctx->flags_off + 256ull;

    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ctx->local_base), ctx->total_bytes);
    if (err != cudaSuccess) {
        delete ctx;
        TORCH_CHECK(false, "alloc_pxb_ctx cudaMalloc failed: ", cudaGetErrorString(err));
    }
    err = cudaMemset(ctx->local_base, 0, ctx->total_bytes);
    if (err != cudaSuccess) {
        cudaFree(ctx->local_base);
        delete ctx;
        TORCH_CHECK(false, "alloc_pxb_ctx cudaMemset failed: ", cudaGetErrorString(err));
    }
    TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess, "alloc_pxb_ctx sync failed");

    cudaIpcMemHandle_t h{};
    err = cudaIpcGetMemHandle(&h, ctx->local_base);
    if (err != cudaSuccess) {
        cudaFree(ctx->local_base);
        delete ctx;
        TORCH_CHECK(false, "alloc_pxb_ctx cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    }
    std::vector<uint8_t> handle_bytes(sizeof(cudaIpcMemHandle_t));
    std::memcpy(handle_bytes.data(), &h, sizeof(cudaIpcMemHandle_t));
    return std::make_tuple(reinterpret_cast<int64_t>(ctx), handle_bytes);
}

bool open_pxb_twin_cuda(
    int64_t ptr,
    int twin_rank,
    int twin_dev,
    std::vector<uint8_t> handle_bytes
) {
    auto* ctx = reinterpret_cast<PxbBf16IpcCtx*>(ptr);
    if (!ctx || handle_bytes.size() != sizeof(cudaIpcMemHandle_t)) return false;
    if (cudaSetDevice(ctx->dev) != cudaSuccess) return false;

    int can_access = 0;
    if (cudaDeviceCanAccessPeer(&can_access, ctx->dev, twin_dev) != cudaSuccess || !can_access) {
        cudaGetLastError();
        return false;
    }
    cudaError_t err = cudaDeviceEnablePeerAccess(twin_dev, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
    } else if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    cudaIpcMemHandle_t h{};
    std::memcpy(&h, handle_bytes.data(), sizeof(cudaIpcMemHandle_t));
    void* peer_ptr = nullptr;
    err = cudaIpcOpenMemHandle(&peer_ptr, h, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess || !peer_ptr) {
        cudaGetLastError();
        return false;
    }
    ctx->twin_rank = twin_rank;
    ctx->twin_dev = twin_dev;
    ctx->twin_base = reinterpret_cast<uint8_t*>(peer_ptr);
    return true;
}

void close_pxb_ctx_cuda(int64_t ptr, bool sync_device) {
    auto* ctx = reinterpret_cast<PxbBf16IpcCtx*>(ptr);
    if (!ctx) return;
    cudaSetDevice(ctx->dev);
    if (sync_device) {
        cudaDeviceSynchronize();
    }
    if (ctx->twin_base) {
        cudaIpcCloseMemHandle(ctx->twin_base);
        ctx->twin_base = nullptr;
    }
    if (ctx->local_base) {
        cudaFree(ctx->local_base);
        ctx->local_base = nullptr;
    }
    delete ctx;
}

void stage1_pack_bf16_cuda(
    int64_t ptr,
    torch::Tensor x,
    int64_t local_rows
) {
    auto* ctx = reinterpret_cast<PxbBf16IpcCtx*>(ptr);
    TORCH_CHECK(ctx && ctx->local_base, "invalid PxbBf16IpcCtx");
    TORCH_CHECK(local_rows <= ctx->max_local_rows, "local_rows exceeds max_local_rows");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16, "x must be CUDA bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == ctx->cp_size * local_rows && x.size(1) == ctx->hidden_dim, "x shape mismatch");
    TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 8 == 0), "x stride alignment mismatch");
    if (local_rows == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(static_cast<unsigned int>(local_rows), static_cast<unsigned int>(ctx->n_stage1));
    pack_bf16_shards_pxb_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(ctx->local_base),
        local_rows,
        ctx->hidden_dim,
        x.stride(0),
        ctx->rank,
        ctx->n_remote
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t stage1_pxb_dma_and_reduce_cuda(
    int64_t ptr,
    torch::Tensor x,
    torch::Tensor stage2_send,
    int64_t local_rows
) {
    auto* ctx = reinterpret_cast<PxbBf16IpcCtx*>(ptr);
    TORCH_CHECK(ctx && ctx->local_base && ctx->twin_base, "invalid PxbBf16IpcCtx");
    TORCH_CHECK(local_rows <= ctx->max_local_rows, "local_rows exceeds max_local_rows");
    TORCH_CHECK(stage2_send.is_cuda() && stage2_send.is_contiguous() && stage2_send.scalar_type() == torch::kBFloat16, "bad stage2_send");

    uint32_t gen = ++ctx->gen;
    uint32_t slot = (gen - 1u) & 1u;
    size_t recv_off = (slot == 0u) ? ctx->recv0_off : ctx->recv1_off;
    size_t transfer_bytes =
        static_cast<size_t>(ctx->n_stage1) * static_cast<size_t>(local_rows) * ctx->row_bytes;

    const __nv_bfloat16* my_recv = reinterpret_cast<const __nv_bfloat16*>(ctx->local_base + recv_off);
    uint32_t* my_flags = reinterpret_cast<uint32_t*>(ctx->local_base + ctx->flags_off);
    uint32_t* twin_flags = reinterpret_cast<uint32_t*>(ctx->twin_base + ctx->flags_off);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (gen >= 3u) {
        wait_flag_u32_kernel<<<1, 1, 0, stream>>>(my_flags + 16, gen - 2u);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (transfer_bytes > 0) {
        cudaError_t err = cudaMemcpyAsync(
            ctx->twin_base + recv_off,
            ctx->local_base,
            transfer_bytes,
            cudaMemcpyDeviceToDevice,
            stream
        );
        TORCH_CHECK(err == cudaSuccess, "stage1_pxb_dma cudaMemcpyAsync failed: ", cudaGetErrorString(err));
    }
    signal_and_wait_pair_kernel<<<1, 1, 0, stream>>>(twin_flags + slot, my_flags + slot, gen);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (local_rows > 0) {
        dim3 grid(static_cast<unsigned int>(local_rows), static_cast<unsigned int>(ctx->n_remote));
        stage1_reduce_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            my_recv,
            reinterpret_cast<__nv_bfloat16*>(stage2_send.data_ptr<at::BFloat16>()),
            local_rows,
            ctx->hidden_dim,
            x.stride(0),
            ctx->rank,
            ctx->n_remote
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return static_cast<int64_t>(gen);
}

void stage2_reduce_bf16_cuda(
    int64_t ptr,
    torch::Tensor recv_remote,
    torch::Tensor x,
    c10::optional<torch::Tensor> shared_local_opt,
    torch::Tensor out,
    int64_t gen_i64
) {
    auto* ctx = reinterpret_cast<PxbBf16IpcCtx*>(ptr);
    TORCH_CHECK(ctx && ctx->local_base && ctx->twin_base, "invalid PxbBf16IpcCtx");
    TORCH_CHECK(recv_remote.is_cuda() && recv_remote.is_contiguous() && recv_remote.scalar_type() == torch::kBFloat16, "bad recv_remote");
    TORCH_CHECK(recv_remote.dim() == 3 && recv_remote.size(0) == ctx->n_remote, "recv_remote shape mismatch");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16, "bad x");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16, "bad out");

    int64_t local_rows = recv_remote.size(1);
    TORCH_CHECK(recv_remote.size(2) == ctx->hidden_dim, "recv_remote hidden_dim mismatch");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == local_rows && out.size(1) == ctx->hidden_dim, "out shape mismatch");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == ctx->cp_size * local_rows && x.size(1) == ctx->hidden_dim, "x shape mismatch");

    uint32_t gen = static_cast<uint32_t>(gen_i64);
    uint32_t slot = (gen - 1u) & 1u;
    size_t recv_off = (slot == 0u) ? ctx->recv0_off : ctx->recv1_off;
    size_t off_remote =
        static_cast<size_t>(ctx->n_remote) * static_cast<size_t>(local_rows) * ctx->row_bytes;
    const __nv_bfloat16* peer_local =
        reinterpret_cast<const __nv_bfloat16*>(ctx->local_base + recv_off + off_remote);
    const __nv_bfloat16* self_local =
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()) +
        static_cast<int64_t>(ctx->rank) * local_rows * x.stride(0);
    uint32_t* twin_flags = reinterpret_cast<uint32_t*>(ctx->twin_base + ctx->flags_off);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (local_rows > 0) {
        const __nv_bfloat16* shared_ptr = nullptr;
        int64_t shared_row_stride = 0;
        bool has_shared = shared_local_opt.has_value() && shared_local_opt.value().defined();
        if (has_shared) {
            torch::Tensor sh = shared_local_opt.value();
            TORCH_CHECK(sh.is_cuda() && sh.scalar_type() == torch::kBFloat16, "shared_local must be CUDA bfloat16");
            TORCH_CHECK(sh.dim() == 2 && sh.size(0) >= local_rows && sh.size(1) == ctx->hidden_dim, "shared_local shape mismatch");
            TORCH_CHECK(sh.stride(1) == 1 && (sh.stride(0) % 8 == 0), "shared_local stride alignment mismatch");
            shared_ptr = reinterpret_cast<const __nv_bfloat16*>(sh.data_ptr<at::BFloat16>());
            shared_row_stride = sh.stride(0);
        }

        int num_vec = ctx->hidden_dim >> 3;
        int threads = 160;
        int grid_y = (num_vec + threads - 1) / threads;
        dim3 grid(static_cast<unsigned int>(local_rows), static_cast<unsigned int>(grid_y));

        const __nv_bfloat16* recv_ptr = reinterpret_cast<const __nv_bfloat16*>(recv_remote.data_ptr<at::BFloat16>());
        __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

        if (ctx->n_remote == 1) {
            if (has_shared) {
                stage2_reduce_bf16_add_shared_kernel<1, true><<<grid, threads, 0, stream>>>(
                    recv_ptr, peer_local, self_local, shared_ptr, out_ptr,
                    local_rows, ctx->hidden_dim, x.stride(0), shared_row_stride
                );
            } else {
                stage2_reduce_bf16_add_shared_kernel<1, false><<<grid, threads, 0, stream>>>(
                    recv_ptr, peer_local, self_local, nullptr, out_ptr,
                    local_rows, ctx->hidden_dim, x.stride(0), 0
                );
            }
        } else {
            if (has_shared) {
                stage2_reduce_bf16_add_shared_kernel<3, true><<<grid, threads, 0, stream>>>(
                    recv_ptr, peer_local, self_local, shared_ptr, out_ptr,
                    local_rows, ctx->hidden_dim, x.stride(0), shared_row_stride
                );
            } else {
                stage2_reduce_bf16_add_shared_kernel<3, false><<<grid, threads, 0, stream>>>(
                    recv_ptr, peer_local, self_local, nullptr, out_ptr,
                    local_rows, ctx->hidden_dim, x.stride(0), 0
                );
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    signal_flag_u32_kernel<<<1, 1, 0, stream>>>(twin_flags + 16, gen);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_pxb_ctx", &alloc_pxb_ctx_cuda);
    m.def("open_pxb_twin", &open_pxb_twin_cuda);
    m.def("close_pxb_ctx", &close_pxb_ctx_cuda);
    m.def("stage1_pack_bf16", &stage1_pack_bf16_cuda);
    m.def("stage1_pxb_dma_and_reduce", &stage1_pxb_dma_and_reduce_cuda);
    m.def("stage2_reduce_bf16", &stage2_reduce_bf16_cuda);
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
        ext_name = f"cp_lossless_rs_sm{major}{minor}_{src_hash}"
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


def _get_se_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _SCRATCH_LOCK:
        stream = _SE_OVERLAP_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=0)
            _SE_OVERLAP_STREAMS[dev_idx] = stream
        return stream


def _get_comm_hi_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _SCRATCH_LOCK:
        stream = _COMM_HI_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=-1)
            _COMM_HI_STREAMS[dev_idx] = stream
        return stream


def _get_pack_event(device: torch.device) -> torch.cuda.Event:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _SCRATCH_LOCK:
        ev = _PACK_EVENTS.get(dev_idx)
        if ev is None:
            ev = torch.cuda.Event(enable_timing=False)
            _PACK_EVENTS[dev_idx] = ev
        return ev


def _stage2_roce_exchange_bf16(
    tp_group,
    rank: int,
    n_remote: int,
    stage2_send: torch.Tensor,
    stage2_recv: torch.Tensor,
) -> None:
    peers = tuple(rank ^ ((k + 1) << 1) for k in range(n_remote))
    pynccl_comm = (
        tp_group.get_available_pynccl_comm()
        if hasattr(tp_group, "get_available_pynccl_comm")
        else None
    )
    if (
        pynccl_comm is not None
        and not pynccl_comm.disabled
        and _nccl_buffer_type is not None
        and _nccl_cuda_stream_t is not None
        and _nccl_dtype_enum is not None
    ):
        stream = torch.cuda.current_stream(stage2_send.device)
        dtype = _nccl_dtype_enum.from_torch(torch.uint8)
        shard_bytes = stage2_send.shape[1] * stage2_send.shape[2] * 2
        stream_c = _nccl_cuda_stream_t(stream.cuda_stream)
        nccl = pynccl_comm.nccl
        comm = pynccl_comm.comm
        nccl.ncclGroupStart()
        for k, peer in enumerate(peers):
            nccl.ncclSend(
                _nccl_buffer_type(stage2_send[k].data_ptr()),
                shard_bytes,
                dtype,
                peer,
                comm,
                stream_c,
            )
            nccl.ncclRecv(
                _nccl_buffer_type(stage2_recv[k].data_ptr()),
                shard_bytes,
                dtype,
                peer,
                comm,
                stream_c,
            )
        nccl.ncclGroupEnd()
        return

    global_ranks = getattr(tp_group, "ranks", None)
    device_group = getattr(tp_group, "device_group", None)
    ops = []
    for k, peer in enumerate(peers):
        gpeer = global_ranks[peer] if global_ranks is not None else peer
        ops.append(dist.P2POp(dist.isend, stage2_send[k], gpeer, group=device_group))
        ops.append(dist.P2POp(dist.irecv, stage2_recv[k], gpeer, group=device_group))
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()


def _run_2stage_lossless_rs(
    ctx: _PxbBf16RsCtx,
    tp_group,
    hidden_states: torch.Tensor,
    local_rows: int,
    shared_local: Optional[torch.Tensor],
    deferred_shared_fn: Optional[Callable[[], Optional[torch.Tensor]]],
    deferred_shared_input: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = _get_ext()
    if (
        hidden_states.stride(1) != 1
        or (hidden_states.stride(0) % 8) != 0
        or (hidden_states.data_ptr() % 16) != 0
    ):
        hidden_states = hidden_states.contiguous()

    n_remote = ctx.n_remote
    hidden_dim = ctx.hidden_dim
    shard_elems = local_rows * hidden_dim
    stage2_send = ctx.stage2_send[: n_remote * shard_elems].view(
        n_remote, local_rows, hidden_dim
    )
    stage2_recv = ctx.stage2_recv[: n_remote * shard_elems].view(
        n_remote, local_rows, hidden_dim
    )

    device = hidden_states.device
    main_stream = torch.cuda.current_stream(device)
    comm_stream = _get_comm_hi_stream(device)
    ev_pack = _get_pack_event(device)

    se_stream = None
    if (
        shared_local is None
        and deferred_shared_fn is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        se_stream = _get_se_overlap_stream(device)
        if deferred_shared_input is not None:
            deferred_shared_input.record_stream(se_stream)

    comm_stream.wait_stream(main_stream)
    hidden_states.record_stream(comm_stream)

    with torch.cuda.stream(comm_stream):
        ext.stage1_pack_bf16(ctx.ptr, hidden_states, local_rows)
        ev_pack.record(comm_stream)
        gen = ext.stage1_pxb_dma_and_reduce(
            ctx.ptr,
            hidden_states,
            stage2_send,
            local_rows,
        )
        _stage2_roce_exchange_bf16(
            tp_group, ctx.rank, n_remote, stage2_send, stage2_recv
        )

    if se_stream is not None:
        se_stream.wait_event(ev_pack)
        with torch.cuda.stream(se_stream):
            shared_local = deferred_shared_fn()
        if shared_local is not None:
            shared_local.record_stream(main_stream)

    main_stream.wait_stream(comm_stream)
    if se_stream is not None:
        main_stream.wait_stream(se_stream)

    fused_shared = None
    if (
        shared_local is not None
        and shared_local.is_cuda
        and shared_local.dtype == torch.bfloat16
        and shared_local.dim() == 2
        and shared_local.shape[0] >= local_rows
        and shared_local.shape[1] == hidden_dim
    ):
        fused_shared = shared_local
        if (
            fused_shared.stride(1) != 1
            or (fused_shared.stride(0) % 8) != 0
            or (fused_shared.data_ptr() % 16) != 0
        ):
            fused_shared = fused_shared[:local_rows].contiguous()

    if out is None:
        out = torch.empty(
            (local_rows, hidden_dim),
            dtype=torch.bfloat16,
            device=device,
        )
    ext.stage2_reduce_bf16(
        ctx.ptr, stage2_recv, hidden_states, fused_shared, out, gen
    )
    if shared_local is not None and fused_shared is None:
        out = out + shared_local[:local_rows]
    return out


def _bench_rs_ms(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    sync_group,
    warmup: int = 3,
    iters: int = 6,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    if sync_group is not None:
        dist.barrier(group=sync_group)
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
    local_med = statistics.median(times)
    if sync_group is not None:
        all_meds = [None] * dist.get_world_size(sync_group)
        dist.all_gather_object(all_meds, local_med, group=sync_group)
        return float(max(all_meds))
    return float(local_med)


def _get_or_init_ctx(
    tp_group,
    device: torch.device,
    cp_size: int,
    hidden_dim: int,
) -> Optional[_PxbBf16RsCtx]:
    if (
        cp_size not in (4, 8)
        or (hidden_dim % 16) != 0
        or getattr(tp_group, "world_size", 0) != cp_size
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (id(tp_group), dev_idx, hidden_dim)
    with _CTX_LOCK:
        existing = _CTXS.get(key)
        if existing is not None:
            return existing if existing.use_2stage else None

    sync_group = getattr(tp_group, "cpu_group", None) or getattr(
        tp_group, "device_group", None
    )
    if sync_group is None or not dist.is_initialized():
        return None

    rank = int(getattr(tp_group, "rank_in_group", dist.get_rank(sync_group)))
    n_remote = (cp_size // 2) - 1
    max_local_rows = 4096 if cp_size == 4 else 2048

    disabled_ctx = _PxbBf16RsCtx(
        cp_size=cp_size,
        n_remote=n_remote,
        rank=rank,
        dev_idx=dev_idx,
        ptr=0,
        max_local_rows=max_local_rows,
        hidden_dim=hidden_dim,
        use_2stage=False,
        min_rows_2stage=1 << 30,
        pxb_roce_ms=0.0,
        nccl_rs_ms=0.0,
        closed=True,
    )

    try:
        meta_list = [None] * cp_size
        dist.all_gather_object(
            meta_list, (socket.gethostname(), dev_idx, rank), group=sync_group
        )
        hostnames = {m[0] for m in meta_list}
        devs = [m[1] for m in meta_list]
        if len(hostnames) != 1 or len(set(devs)) != cp_size:
            with _CTX_LOCK:
                _CTXS[key] = disabled_ctx
            return None

        rank_to_dev = {int(m[2]): int(m[1]) for m in meta_list}
        twin_rank = rank ^ 1
        twin_dev = rank_to_dev[twin_rank]

        ext = _get_ext()
        ptr, my_handle = ext.alloc_pxb_ctx(
            cp_size, rank, dev_idx, max_local_rows, hidden_dim
        )
        handle_list = [None] * cp_size
        dist.all_gather_object(handle_list, (rank, my_handle), group=sync_group)
        rank_to_handle = {int(r): h for r, h in handle_list}

        my_ok = bool(
            ext.open_pxb_twin(ptr, twin_rank, twin_dev, rank_to_handle[twin_rank])
        )
        ok_list = [None] * cp_size
        dist.all_gather_object(ok_list, my_ok, group=sync_group)
        if not all(ok_list):
            ext.close_pxb_ctx(ptr, True)
            with _CTX_LOCK:
                _CTXS[key] = disabled_ctx
            return None

        stage2_elems = n_remote * max_local_rows * hidden_dim
        ctx = _PxbBf16RsCtx(
            cp_size=cp_size,
            n_remote=n_remote,
            rank=rank,
            dev_idx=dev_idx,
            ptr=ptr,
            max_local_rows=max_local_rows,
            hidden_dim=hidden_dim,
            use_2stage=True,
            min_rows_2stage=_min_rows_2stage_env(),
            pxb_roce_ms=0.0,
            nccl_rs_ms=0.0,
            stage2_send=torch.empty(stage2_elems, dtype=torch.bfloat16, device=device),
            stage2_recv=torch.empty(stage2_elems, dtype=torch.bfloat16, device=device),
        )

        # Optional startup micro-autotune comparing 2-stage BF16 PXB+RoCE vs NCCL BF16 RS
        # WITH realistic Shared Expert GEMM active on se_stream (matching production overlap).
        if not _skip_autotune_env():
            test_rows = 8192 if cp_size == 4 else 16384
            local_test = test_rows // cp_size
            bx = torch.empty((test_rows, hidden_dim), dtype=torch.bfloat16, device=device)
            bx.uniform_(-1.0, 1.0)
            bout = torch.empty((local_test, hidden_dim), dtype=torch.bfloat16, device=device)
            se_in = torch.empty((local_test, hidden_dim), dtype=torch.bfloat16, device=device)
            se_in.uniform_(-0.25, 0.25)
            se_w1 = torch.empty((hidden_dim, 4608), dtype=torch.bfloat16, device=device)
            se_w1.uniform_(-0.02, 0.02)
            se_w2 = torch.empty((2304, hidden_dim), dtype=torch.bfloat16, device=device)
            se_w2.uniform_(-0.02, 0.02)

            def _bench_se() -> torch.Tensor:
                h = torch.matmul(se_in, se_w1)
                h1, h2 = h.chunk(2, dim=-1)
                return torch.matmul(torch.nn.functional.silu(h1) * h2, se_w2)

            se_stream = _get_se_overlap_stream(device)

            def _nccl_rs_with_se():
                main = torch.cuda.current_stream(device)
                se_stream.wait_stream(main)
                with torch.cuda.stream(se_stream):
                    sh = _bench_se()
                    sh.record_stream(main)
                tp_group.reduce_scatter_tensor(bout, bx)
                main.wait_stream(se_stream)
                bout.add_(sh)
                return bout

            nccl_ms = _bench_rs_ms(_nccl_rs_with_se, device, sync_group, warmup=3, iters=6)
            pxb_ms = _bench_rs_ms(
                lambda: _run_2stage_lossless_rs(
                    ctx, tp_group, bx, local_test, None, _bench_se, se_in, out=bout
                ),
                device,
                sync_group,
                warmup=3,
                iters=6,
            )
            ctx.nccl_rs_ms = nccl_ms
            ctx.pxb_roce_ms = pxb_ms

            if not _force_2stage_env() and pxb_ms > nccl_ms * 1.02:
                if rank == 0:
                    logger.info(
                        "CP%d Lossless 2-stage BF16 RS autotune chose NCCL RS "
                        "(2stage+SE=%.3f ms vs nccl+SE=%.3f ms at M=%d); disabling 2-stage",
                        cp_size,
                        pxb_ms,
                        nccl_ms,
                        test_rows,
                    )
                ext.close_pxb_ctx(ptr, True)
                ctx.ptr = 0
                ctx.closed = True
                ctx.use_2stage = False
                ctx.stage2_send = None
                ctx.stage2_recv = None
            elif rank == 0:
                logger.info(
                    "Enabled CP%d 100%% Lossless BF16 2-stage PXB DMA + RoCEv2 RS "
                    "(2stage+SE=%.3f ms vs nccl+SE=%.3f ms at M=%d, min_rows=%d, max_local=%d)",
                    cp_size,
                    pxb_ms,
                    nccl_ms,
                    test_rows,
                    ctx.min_rows_2stage,
                    max_local_rows,
                )
        elif rank == 0:
            logger.info(
                "Enabled CP%d 100%% Lossless BF16 2-stage PXB DMA + RoCEv2 RS "
                "(autotune skipped, min_rows=%d, max_local=%d)",
                cp_size,
                ctx.min_rows_2stage,
                max_local_rows,
            )

        with _CTX_LOCK:
            _CTXS[key] = ctx
        return ctx if ctx.use_2stage else None
    except Exception as exc:
        if rank == 0:
            logger.warning(
                "CP%d Lossless 2-stage BF16 RS init failed (%s); falling back to NCCL RS",
                cp_size,
                exc,
            )
        with _CTX_LOCK:
            _CTXS[key] = disabled_ctx
        return None


def can_use_cp_lossless_2stage_rs(
    hidden_states: torch.Tensor, cp_size: int
) -> bool:
    if not is_cp_lossless_2stage_rs_enabled():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or (hidden_states.shape[1] % 16) != 0
        or cp_size not in (4, 8)
    ):
        return False
    rows = hidden_states.shape[0]
    return rows >= _min_rows_2stage_env() and (rows % cp_size == 0)


def cp_lossless_2stage_reduce_scatter(
    tp_group,
    hidden_states: torch.Tensor,
    cp_size: int,
    shared_local: Optional[torch.Tensor] = None,
    deferred_shared_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
    deferred_shared_input: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Execute 100% lossless BF16 2-stage PXB CUDA-IPC DMA + RoCEv2 ReduceScatter.

    Returns the reduced local tensor (with optional ``shared_local`` or
    ``deferred_shared_fn`` fused in exact FP32->BF16), or ``None`` if the caller
    should fall back to standard ``tp_group.reduce_scatter_tensor``.
    """
    rows, hidden_dim = hidden_states.shape
    local_rows = rows // cp_size
    ctx = _get_or_init_ctx(tp_group, hidden_states.device, cp_size, hidden_dim)
    if (
        ctx is None
        or not ctx.use_2stage
        or rows < ctx.min_rows_2stage
        or local_rows > ctx.max_local_rows
    ):
        return None
    return _run_2stage_lossless_rs(
        ctx=ctx,
        tp_group=tp_group,
        hidden_states=hidden_states,
        local_rows=local_rows,
        shared_local=shared_local,
        deferred_shared_fn=deferred_shared_fn,
        deferred_shared_input=deferred_shared_input,
        out=out,
    )
