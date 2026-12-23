"""SM120 intra-node topology-aware PCIe IPC P2P sharded MXFP8 lm_head.

When ``SGLANG_DP_LM_HEAD_LOCAL_TP=1`` and a DP-attention Decode/Target-Verify/Draft
CUDA Graph is being captured (``torch.cuda.is_current_stream_capturing() == True``)
with ``1 <= M <= 64`` on a host with 8 local PCIe GPUs in ``tp_group`` (1 local group
on 1-node DEP8; 2 independent 8-GPU local groups on 2-node DEP16 with zero cross-node
RoCE traffic):

1. Slice the already-cached ``w_q [N, K]`` and 128x4 swizzled ``w_sf`` along exact
   128-row block boundaries (zero extra weight copies; bit-exact with single-rank
   ``mm_mxfp8``).
2. Topology-aware hybrid Copy-Engine (CE) ring-order execution:
   - ``1 <= M <= 16``: 8-GPU local group (``2`` chunks for ``M <= 6``, ``4`` chunks
     for ``7 <= M <= 16``) overlapping ``mm_mxfp8`` chunks on the compute stream with
     ring-order ``cudaMemcpy2DAsync`` scatter on ``comm_stream``.
   - ``17 <= M <= 64``: 4-GPU intra-socket groups (``{0..3}`` & ``{4..7}``, zero
     cross-socket ``SYS`` hops, ``4`` chunks) overlapping ``mm_mxfp8`` chunks with
     intra-socket ring-order ``cudaMemcpy2DAsync``.
   - Dedicated non-interfering 8G and 4G IPC regions prevent any cross-mode race on
     mixed Target/Draft steps (e.g. ``M_target=20 -> 4G``, ``M_draft=15 -> 8G``).
   - Non-graph eager / extend calls never enter collectives and continue using full
     replicated ``w_q`` directly.
"""

from __future__ import annotations

import atexit
import fcntl
import hashlib
import logging
import math
import os
import socket
import threading
from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_LOCAL_WORLD_SIZE = 8
_MAX_M_8G = 16
_MAX_M = 64

_EXT_LOCK = threading.Lock()
_EXT_MODULE = None

_COMM_LOCK = threading.Lock()
_COMM_STATE: Optional[Any] = None
_COMM_INIT_FAILED = False
_LOGGED_ENABLED = False


def is_sm120_intra_node_lm_head_enabled() -> bool:
    return os.environ.get("SGLANG_DP_LM_HEAD_LOCAL_TP", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int kLocalWorld = 8;
constexpr int kLogitsSlots = 4;

inline size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

struct PeerPtrs {
    uint8_t* base[kLocalWorld];
};

struct ModeLayout {
    size_t ag_q_off = 0;
    size_t ag_sf_off = 0;
    size_t logits_off[kLogitsSlots] = {0, 0, 0, 0};
    size_t ag_flags_off = 0;
    size_t scatter_flags_off = 0;
    size_t d_ag_gen_off = 0;
    size_t d_scatter_gen_off = 0;
};

struct IpcWorkspace {
    int local_rank = -1;
    int dev_id = -1;
    int max_m_8g = 0;
    int max_m_4g = 0;
    int max_k = 0;
    int max_n = 0;
    size_t total_bytes = 0;
    ModeLayout m8{};
    ModeLayout m4{};
    uint8_t* local_base = nullptr;
    PeerPtrs peers{};
    bool closed = false;
};

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(p), "r"(v));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                 : "=h"(out)
                 : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t ue8m0_from_amax(float local_max) {
    float norm = local_max * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(norm);
    uint32_t exp_u = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (local_max == 0.0f) {
        return 0u;
    }
    if (exp_u == 0xFFu) {
        return 0xFEu;
    }
    if (exp_u == 0u) {
        return 1u;
    }
    if (mant != 0u && exp_u < 0xFEu) {
        exp_u += 1u;
    }
    return exp_u;
}

// Bit-exact local BF16 -> MXFP8 quantize directly into local_base.ag_q[r_in_g] & ag_sf[r_in_g].
// Grid: (M,), Block: (num_blocks_k, 32) = (K/32, 32)? No: K=5120 -> 160 blocks of 32 elems.
// Grid: (M, K/128), Block: (128) = 4 warps/CTA, 1 warp per 32-elem UE8M0 block.
__global__ void local_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    uint8_t* __restrict__ ag_q_self,
    uint8_t* __restrict__ ag_sf_self,
    int M,
    int K
) {
    const int row = static_cast<int>(blockIdx.x);
    const int kb_base = static_cast<int>(blockIdx.y) * 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kb = kb_base + warp;
    const int num_kb = K >> 5;
    if (row >= M || kb >= num_kb) {
        return;
    }

    const int col = (kb << 5) + lane;
    const float val = __bfloat162float(hidden[static_cast<int64_t>(row) * K + col]);
    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }

    const uint32_t ue = ue8m0_from_amax(amax);
    float inv_scale = 0.0f;
    if (ue > 0u) {
        uint32_t inv_bits = (254u - ue) << 23;
        inv_scale = __uint_as_float(inv_bits);
    }
    const float qf = val * inv_scale;
    const float qf_hi = __shfl_down_sync(0xffffffffu, qf, 1);

    if ((lane & 1) == 0) {
        const uint16_t packed = cvt_f32x2_to_e4m3x2(qf, qf_hi);
        reinterpret_cast<uint16_t*>(ag_q_self + static_cast<int64_t>(row) * K)[(col >> 1)] = packed;
    }
    if (lane == 0) {
        ag_sf_self[static_cast<int64_t>(row) * num_kb + kb] = static_cast<uint8_t>(ue);
    }
}

// Single-CTA kernel: copies local ag_sf (M * K/32 <= 10 KB) to remote peers via uint4 P2P stores,
// fence-releases after preceding CE cudaMemcpyAsync(ag_q) calls on the same stream, and signals ag_flag.
__global__ void ag_push_sf_and_signal_kernel(
    PeerPtrs peers,
    int local_rank,
    int group_size,
    int group_base,
    size_t ag_sf_off,
    size_t ag_flags_off,
    size_t d_ag_gen_off,
    int sf_bytes_per_rank
) {
    const int r_in_g = local_rank - group_base;
    const uint4* src = reinterpret_cast<const uint4*>(
        peers.base[local_rank] + ag_sf_off + static_cast<size_t>(r_in_g) * sf_bytes_per_rank
    );
    const int n_vec = sf_bytes_per_rank >> 4;  // K % 512 == 0 -> sf_bytes % 16 == 0

    for (int step = 1; step < group_size; ++step) {
        const int dst = group_base + ((r_in_g + step) % group_size);
        uint4* dst_p = reinterpret_cast<uint4*>(
            peers.base[dst] + ag_sf_off + static_cast<size_t>(r_in_g) * sf_bytes_per_rank
        );
        for (int i = static_cast<int>(threadIdx.x); i < n_vec; i += static_cast<int>(blockDim.x)) {
            dst_p[i] = src[i];
        }
    }
    __syncthreads();

    uint32_t* d_gen = reinterpret_cast<uint32_t*>(peers.base[local_rank] + d_ag_gen_off);
    const uint32_t g = *d_gen + 1u;
    if (static_cast<int>(threadIdx.x) < group_size) {
        __threadfence_system();
        const int dst = group_base + static_cast<int>(threadIdx.x);
        uint32_t* fl = reinterpret_cast<uint32_t*>(peers.base[dst] + ag_flags_off);
        st_rel_sys_u32(fl + r_in_g, g);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *d_gen = g;
    }
}

__global__ void ce_signal_peers_kernel(
    PeerPtrs peers,
    int local_rank,
    int group_size,
    int group_base,
    size_t flags_off,
    size_t d_gen_off
) {
    const int r_in_g = local_rank - group_base;
    uint32_t* d_gen = reinterpret_cast<uint32_t*>(peers.base[local_rank] + d_gen_off);
    const uint32_t g = *d_gen + 1u;
    if (static_cast<int>(threadIdx.x) < group_size) {
        __threadfence_system();
        const int dst = group_base + static_cast<int>(threadIdx.x);
        uint32_t* fl = reinterpret_cast<uint32_t*>(peers.base[dst] + flags_off);
        st_rel_sys_u32(fl + r_in_g, g);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *d_gen = g;
    }
}

__global__ void ce_wait_peers_kernel(
    const uint8_t* local_base,
    int group_size,
    size_t flags_off,
    size_t d_gen_off
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < group_size) {
        const uint32_t expected = *reinterpret_cast<const uint32_t*>(local_base + d_gen_off);
        const uint32_t* fl = reinterpret_cast<const uint32_t*>(local_base + flags_off);
        while (ld_acq_sys_u32(fl + i) < expected) {
        }
    }
}

// Swizzle linear [total_rows, K/32] UE8M0 scales into FlashInfer 128x4 1D layout [padded_rows * (K/32)].
__global__ void swizzle_sf_128x4_kernel(
    const uint8_t* __restrict__ sf_lin,
    uint8_t* __restrict__ sf_swz,
    int total_rows,
    int padded_rows,
    int num_kb
) {
    const int row = static_cast<int>(blockIdx.x);
    const int kb = static_cast<int>(threadIdx.x);
    if (row >= padded_rows || kb >= num_kb) {
        return;
    }
    const int rb = row >> 7;
    const int r_in = row & 127;
    const int r_mod32 = r_in & 31;
    const int r_div32 = r_in >> 5;
    const int cb = kb >> 2;
    const int c_mod4 = kb & 3;
    const int num_cb = num_kb >> 2;
    const int64_t swz_idx =
        (((static_cast<int64_t>(rb) * num_cb + cb) * 32 + r_mod32) * 4 + r_div32) * 4 + c_mod4;
    sf_swz[swz_idx] = (row < total_rows) ? sf_lin[static_cast<int64_t>(row) * num_kb + kb] : 0u;
}

// Fast local GDDR7 self-shard copy from y_chunk[r_in_g * M : (r_in_g + 1) * M, nc] -> out_logits[:, col_off:col_off+nc].
__global__ void copy_self_2d_kernel(
    const uint4* __restrict__ src_self,
    uint4* __restrict__ dst_logits,
    int M,
    int nc_v,
    int N_v,
    int col_v
) {
    const int row = static_cast<int>(blockIdx.x);
    const uint4* s = src_self + static_cast<int64_t>(row) * nc_v;
    uint4* d = dst_logits + static_cast<int64_t>(row) * N_v + col_v;
    for (int i = static_cast<int>(threadIdx.x); i < nc_v; i += static_cast<int>(blockDim.x)) {
        d[i] = s[i];
    }
}

ModeLayout build_mode_layout(size_t& cur, int group_size, int max_m, int max_k, int max_n) {
    ModeLayout ml{};
    ml.ag_q_off = align256(cur);
    cur = ml.ag_q_off + static_cast<size_t>(group_size) * max_m * max_k;
    ml.ag_sf_off = align256(cur);
    cur = ml.ag_sf_off + static_cast<size_t>(group_size) * max_m * (max_k / 32);
    const size_t logits_slot_bytes = static_cast<size_t>(max_m) * max_n * sizeof(uint16_t);
    for (int s = 0; s < kLogitsSlots; ++s) {
        ml.logits_off[s] = align256(cur);
        cur = ml.logits_off[s] + logits_slot_bytes;
    }
    ml.ag_flags_off = align256(cur);
    cur = ml.ag_flags_off + 64;
    ml.scatter_flags_off = align256(cur);
    cur = ml.scatter_flags_off + 64;
    ml.d_ag_gen_off = align256(cur);
    cur = ml.d_ag_gen_off + 64;
    ml.d_scatter_gen_off = align256(cur);
    cur = ml.d_scatter_gen_off + 64;
    return ml;
}

py::tuple alloc_local_workspace(int max_m_8g, int max_m_4g, int max_k, int max_n) {
    auto* ws = new IpcWorkspace();
    ws->max_m_8g = max_m_8g;
    ws->max_m_4g = max_m_4g;
    ws->max_k = max_k;
    ws->max_n = max_n;
    check_cuda(cudaGetDevice(&ws->dev_id), "cudaGetDevice");

    size_t cur = 0;
    ws->m8 = build_mode_layout(cur, 8, max_m_8g, max_k, max_n);
    ws->m4 = build_mode_layout(cur, 4, max_m_4g, max_k, max_n);
    ws->total_bytes = align256(cur);

    void* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, ws->total_bytes), "cudaMalloc IPC workspace");
    check_cuda(cudaMemset(ptr, 0, ws->total_bytes), "cudaMemset IPC workspace");
    ws->local_base = static_cast<uint8_t*>(ptr);

    cudaIpcMemHandle_t handle{};
    check_cuda(cudaIpcGetMemHandle(&handle, ptr), "cudaIpcGetMemHandle");
    py::bytes handle_bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));

    auto opts_fp8 = torch::TensorOptions()
                        .dtype(torch::kFloat8_e4m3fn)
                        .device(torch::kCUDA, ws->dev_id);
    auto opts_bf16 = torch::TensorOptions()
                         .dtype(torch::kBFloat16)
                         .device(torch::kCUDA, ws->dev_id);
    torch::Tensor ag_q_8g = torch::from_blob(
        ws->local_base + ws->m8.ag_q_off,
        {8 * max_m_8g, max_k},
        opts_fp8
    );
    torch::Tensor ag_q_4g = torch::from_blob(
        ws->local_base + ws->m4.ag_q_off,
        {4 * max_m_4g, max_k},
        opts_fp8
    );
    std::vector<torch::Tensor> logits_8g_slots;
    std::vector<torch::Tensor> logits_4g_slots;
    logits_8g_slots.reserve(kLogitsSlots);
    logits_4g_slots.reserve(kLogitsSlots);
    for (int s = 0; s < kLogitsSlots; ++s) {
        logits_8g_slots.push_back(torch::from_blob(
            ws->local_base + ws->m8.logits_off[s],
            {max_m_8g, max_n},
            opts_bf16
        ));
        logits_4g_slots.push_back(torch::from_blob(
            ws->local_base + ws->m4.logits_off[s],
            {max_m_4g, max_n},
            opts_bf16
        ));
    }
    return py::make_tuple(
        reinterpret_cast<int64_t>(ws),
        handle_bytes,
        ag_q_8g,
        ag_q_4g,
        logits_8g_slots,
        logits_4g_slots
    );
}

void open_peer_handles(
    int64_t ctx_ptr,
    int local_rank,
    std::vector<int> peer_devs,
    std::vector<py::bytes> peer_handles
) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    if (peer_devs.size() != kLocalWorld || peer_handles.size() != kLocalWorld) {
        throw std::runtime_error("Expected 8 local peers");
    }
    ws->local_rank = local_rank;
    for (int p = 0; p < kLocalWorld; ++p) {
        if (p == local_rank) {
            ws->peers.base[p] = ws->local_base;
            continue;
        }
        int can_access = 0;
        check_cuda(
            cudaDeviceCanAccessPeer(&can_access, ws->dev_id, peer_devs[p]),
            "cudaDeviceCanAccessPeer"
        );
        if (!can_access) {
            throw std::runtime_error("Peer access unsupported between local GPUs");
        }
        cudaError_t perr = cudaDeviceEnablePeerAccess(peer_devs[p], 0);
        if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
            check_cuda(perr, "cudaDeviceEnablePeerAccess");
        }
        if (perr == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
        }
        std::string hstr = peer_handles[p];
        if (hstr.size() != sizeof(cudaIpcMemHandle_t)) {
            throw std::runtime_error("Invalid CUDA IPC handle size");
        }
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, hstr.data(), sizeof(handle));
        void* remote_ptr = nullptr;
        check_cuda(
            cudaIpcOpenMemHandle(&remote_ptr, handle, cudaIpcMemLazyEnablePeerAccess),
            "cudaIpcOpenMemHandle"
        );
        ws->peers.base[p] = static_cast<uint8_t*>(remote_ptr);
    }
}

void close_workspace(int64_t ctx_ptr) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    if (!ws || ws->closed) {
        return;
    }
    ws->closed = true;
    for (int p = 0; p < kLocalWorld; ++p) {
        if (p != ws->local_rank && ws->peers.base[p] != nullptr) {
            cudaIpcCloseMemHandle(ws->peers.base[p]);
            ws->peers.base[p] = nullptr;
        }
    }
    if (ws->local_base != nullptr) {
        cudaFree(ws->local_base);
        ws->local_base = nullptr;
    }
    delete ws;
}

void ce_quant_allgather(
    int64_t ctx_ptr,
    int mode,  // 0 = 8G, 1 = 4G
    torch::Tensor hidden,
    torch::Tensor ag_sf_swz,
    int M,
    int K
) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    const bool is_4g = (mode == 1);
    const int G = is_4g ? 4 : 8;
    const int group_base = is_4g ? (ws->local_rank < 4 ? 0 : 4) : 0;
    const int r_in_g = ws->local_rank - group_base;
    const ModeLayout& ml = is_4g ? ws->m4 : ws->m8;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(ws->dev_id).stream();

    const size_t q_bytes = static_cast<size_t>(M) * K;
    const int num_kb = K >> 5;
    const int sf_bytes = M * num_kb;
    uint8_t* local_q_self = ws->local_base + ml.ag_q_off + static_cast<size_t>(r_in_g) * q_bytes;
    uint8_t* local_sf_self = ws->local_base + ml.ag_sf_off + static_cast<size_t>(r_in_g) * sf_bytes;

    // 1. Local bit-exact BF16 -> MXFP8 quantize directly into local_q_self & local_sf_self
    dim3 qgrid(M, K >> 7);
    local_quant_mxfp8_kernel<<<qgrid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
        local_q_self,
        local_sf_self,
        M,
        K
    );

    // 2. Ring-order CE DMA broadcast of ag_q to G-1 remote peers
    for (int step = 1; step < G; ++step) {
        const int dst = group_base + ((r_in_g + step) % G);
        uint8_t* dst_q = ws->peers.base[dst] + ml.ag_q_off + static_cast<size_t>(r_in_g) * q_bytes;
        check_cuda(
            cudaMemcpyAsync(dst_q, local_q_self, q_bytes, cudaMemcpyDefault, stream),
            "cudaMemcpyAsync ag_q"
        );
    }

    // 3. Single-CTA P2P push of tiny ag_sf + release fence + ag_flag signal
    ag_push_sf_and_signal_kernel<<<1, 256, 0, stream>>>(
        ws->peers,
        ws->local_rank,
        G,
        group_base,
        ml.ag_sf_off,
        ml.ag_flags_off,
        ml.d_ag_gen_off,
        sf_bytes
    );

    // 4. Wait for all G peers + swizzle linear ag_sf into 128x4 FlashInfer layout
    ce_wait_peers_kernel<<<1, 32, 0, stream>>>(
        ws->local_base, G, ml.ag_flags_off, ml.d_ag_gen_off
    );
    const int total_rows = G * M;
    const int padded_rows = ((total_rows + 127) / 128) * 128;
    swizzle_sf_128x4_kernel<<<padded_rows, num_kb, 0, stream>>>(
        ws->local_base + ml.ag_sf_off,
        ag_sf_swz.data_ptr<uint8_t>(),
        total_rows,
        padded_rows,
        num_kb
    );
}

void ce_scatter_chunk_2d(
    int64_t ctx_ptr,
    int mode,
    int slot,
    torch::Tensor y_chunk,
    int M,
    int N_full,
    int col_off,
    int nc,
    int64_t comm_stream_raw
) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    const bool is_4g = (mode == 1);
    const int G = is_4g ? 4 : 8;
    const int group_base = is_4g ? (ws->local_rank < 4 ? 0 : 4) : 0;
    const int r_in_g = ws->local_rank - group_base;
    const ModeLayout& ml = is_4g ? ws->m4 : ws->m8;
    const size_t slot_off = ml.logits_off[slot & (kLogitsSlots - 1)];
    cudaStream_t comm_stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(comm_stream_raw));

    const uint8_t* y_base = reinterpret_cast<const uint8_t*>(y_chunk.data_ptr());
    const size_t row_bytes = static_cast<size_t>(nc) * 2;
    const size_t peer_chunk_bytes = static_cast<size_t>(M) * row_bytes;
    const size_t dst_pitch = static_cast<size_t>(N_full) * 2;

    // Ring-order remote-only CE 2D scatter directly into peers' logits_ipc[slot]
    for (int step = 1; step < G; ++step) {
        const int pi = (r_in_g + step) % G;
        const int dst = group_base + pi;
        const uint8_t* src_p = y_base + static_cast<size_t>(pi) * peer_chunk_bytes;
        uint8_t* dst_p = ws->peers.base[dst] + slot_off + static_cast<size_t>(col_off) * 2;
        check_cuda(
            cudaMemcpy2DAsync(
                dst_p, dst_pitch, src_p, row_bytes, row_bytes, static_cast<size_t>(M),
                cudaMemcpyDefault, comm_stream
            ),
            "cudaMemcpy2DAsync scatter_chunk"
        );
    }
}

void ce_scatter_barrier(int64_t ctx_ptr, int mode, int64_t comm_stream_raw) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    const bool is_4g = (mode == 1);
    const int G = is_4g ? 4 : 8;
    const int group_base = is_4g ? (ws->local_rank < 4 ? 0 : 4) : 0;
    const ModeLayout& ml = is_4g ? ws->m4 : ws->m8;
    cudaStream_t comm_stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(comm_stream_raw));

    ce_signal_peers_kernel<<<1, 32, 0, comm_stream>>>(
        ws->peers, ws->local_rank, G, group_base, ml.scatter_flags_off, ml.d_scatter_gen_off
    );
    ce_wait_peers_kernel<<<1, 32, 0, comm_stream>>>(
        ws->local_base, G, ml.scatter_flags_off, ml.d_scatter_gen_off
    );
}

void copy_self_chunk_2d(
    int64_t ctx_ptr,
    int mode,
    int slot,
    torch::Tensor y_chunk,
    int M,
    int N_full,
    int col_off,
    int nc
) {
    auto* ws = reinterpret_cast<IpcWorkspace*>(ctx_ptr);
    const bool is_4g = (mode == 1);
    const int group_base = is_4g ? (ws->local_rank < 4 ? 0 : 4) : 0;
    const int r_in_g = ws->local_rank - group_base;
    const ModeLayout& ml = is_4g ? ws->m4 : ws->m8;
    const size_t slot_off = ml.logits_off[slot & (kLogitsSlots - 1)];
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(ws->dev_id).stream();

    const uint8_t* src_self =
        reinterpret_cast<const uint8_t*>(y_chunk.data_ptr()) +
        static_cast<size_t>(r_in_g) * M * nc * 2;
    copy_self_2d_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_self),
        reinterpret_cast<uint4*>(ws->local_base + slot_off),
        M,
        nc >> 3,
        N_full >> 3,
        col_off >> 3
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_local_workspace", &alloc_local_workspace);
    m.def("open_peer_handles", &open_peer_handles);
    m.def("close_workspace", &close_workspace);
    m.def("ce_quant_allgather", &ce_quant_allgather);
    m.def("ce_scatter_chunk_2d", &ce_scatter_chunk_2d);
    m.def("ce_scatter_barrier", &ce_scatter_barrier);
    m.def("copy_self_chunk_2d", &copy_self_chunk_2d);
}
"""


def _get_ext():
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        from torch.utils.cpp_extension import load_inline

        h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
        ext_name = f"sglang_sm120_p2p_lm_head_{h}"
        cache_root = os.environ.get("SGLANG_JIT_CACHE_DIR") or "/tmp/sglang_jit_cache"
        build_dir = os.path.join(cache_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        lock_path = os.path.join(build_dir, ".build.lock")
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
                _EXT_MODULE = load_inline(
                    name=ext_name,
                    cpp_sources="",
                    cuda_sources=_CUDA_SRC,
                    build_directory=build_dir,
                    extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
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


def _partition_rows_128(n: int, rank_in_group: int, group_size: int) -> Tuple[int, int, int, int]:
    """Partition ``n`` (multiple of 128) across ``group_size`` ranks on exact 128-row blocks."""
    num_blocks = n // 128
    base = num_blocks // group_size
    rem = num_blocks % group_size
    block_start = rank_in_group * base + min(rank_in_group, rem)
    blocks = base + (1 if rank_in_group < rem else 0)
    return block_start, blocks, block_start * 128, blocks * 128


def _split_blocks(blocks: int, num_chunks: int) -> List[int]:
    """Split ``blocks`` (128-row tiles) evenly into ``num_chunks`` non-empty chunks."""
    num_chunks = max(1, min(num_chunks, blocks))
    base = blocks // num_chunks
    rem = blocks % num_chunks
    return [base + (1 if i < rem else 0) for i in range(num_chunks)]


def _build_chunk_list(
    w_q: torch.Tensor,
    w_sf_blocks: torch.Tensor,
    w_sf_ndim: int,
    k: int,
    block_start: int,
    blocks: int,
    num_chunks: int,
) -> List[Tuple[int, int, torch.Tensor, torch.Tensor]]:
    chunks: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
    cur_b = block_start
    for bc in _split_blocks(blocks, num_chunks):
        off = cur_b * 128
        nc = bc * 128
        wq_c = w_q[off : off + nc]
        if not wq_c.is_contiguous():
            wq_c = wq_c.contiguous()
        wsf_c_flat = w_sf_blocks[cur_b : cur_b + bc]
        if not wsf_c_flat.is_contiguous():
            wsf_c_flat = wsf_c_flat.contiguous()
        wsf_c = wsf_c_flat.reshape(nc, k // 32) if w_sf_ndim == 2 else wsf_c_flat.reshape(-1)
        chunks.append((off, nc, wq_c, wsf_c))
        cur_b += bc
    return chunks


def _resolve_tp_cpu_group() -> Optional[Tuple[Any, bool]]:
    """Return ``(cpu_group, in_sglang_runtime)`` if eligible for 8-GPU local TP."""
    try:
        from sglang.srt.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            try:
                from sglang.srt.runtime_context import get_exec, get_parallel

                par = get_parallel()
                if not getattr(par, "enable_dp_lm_head", False):
                    return None
                if getattr(par, "attn_tp_size", 1) != 1:
                    return None
                exec_state = get_exec()
                graph_cfg = getattr(
                    getattr(exec_state, "graph", None), "cuda_graph_config", None
                )
                decode_cfg = getattr(graph_cfg, "decode", None)
                backend = getattr(decode_cfg, "backend", None)
                if backend is not None and str(backend).lower().endswith("disabled"):
                    return None
            except Exception:
                pass
            tp_group = get_tp_group()
            if tp_group.world_size < _LOCAL_WORLD_SIZE:
                return None
            return tp_group.cpu_group, True
    except Exception:
        pass

    if dist.is_available() and dist.is_initialized():
        if dist.get_world_size() >= _LOCAL_WORLD_SIZE:
            return dist.group.WORLD, False
    return None


class _IntraNodeLmHeadComm:
    """Per-process singleton holding hybrid 8G/4G intra-node CUDA IPC workspace."""

    def __init__(self, max_k: int, max_n: int, device: torch.device):
        resolved = _resolve_tp_cpu_group()
        if resolved is None:
            raise RuntimeError("No eligible TP process group for intra-node lm_head")
        cpu_group, _ = resolved

        ext = _get_ext()
        my_host = socket.gethostname()
        my_dev = device.index if device.index is not None else torch.cuda.current_device()
        world_size = dist.get_world_size(group=cpu_group)
        my_rank = dist.get_rank(group=cpu_group)

        ctx_ptr, my_handle, ag_q_8g, ag_q_4g, logits_8g, logits_4g = ext.alloc_local_workspace(
            _MAX_M_8G, _MAX_M, max_k, max_n
        )
        try:
            gathered = [None] * world_size
            dist.all_gather_object(
                gathered,
                (my_host, my_dev, my_rank, bytes(my_handle)),
                group=cpu_group,
            )
            local_peers = [entry for entry in gathered if entry[0] == my_host]
            local_peers.sort(key=lambda e: e[1])
            if len(local_peers) != _LOCAL_WORLD_SIZE:
                raise RuntimeError(
                    f"Expected {_LOCAL_WORLD_SIZE} local GPUs on {my_host}, "
                    f"found {len(local_peers)}"
                )
            peer_devs = [e[1] for e in local_peers]
            if len(set(peer_devs)) != _LOCAL_WORLD_SIZE:
                raise RuntimeError(f"Duplicate local GPU indices on {my_host}: {peer_devs}")

            local_rank = next(
                idx for idx, e in enumerate(local_peers) if e[2] == my_rank
            )
            peer_handles = [e[3] for e in local_peers]
            ext.open_peer_handles(ctx_ptr, local_rank, peer_devs, peer_handles)
            dist.barrier(group=cpu_group)
        except Exception:
            ext.close_workspace(ctx_ptr)
            raise

        self.ext = ext
        self.ctx_ptr = ctx_ptr
        self.local_rank = local_rank
        self.global_rank = my_rank
        self.max_m = _MAX_M
        self.max_k = max_k
        self.max_n = max_n
        self.device = device
        self.ag_q_8g = ag_q_8g
        self.ag_q_4g = ag_q_4g
        self.logits_8g = list(logits_8g)
        self.logits_4g = list(logits_4g)
        self.comm_stream = torch.cuda.Stream(device=device)
        self.chunk_events = [torch.cuda.Event() for _ in range(4)]
        self.end_event = torch.cuda.Event()

        padded_max_rows = ((max(8 * _MAX_M_8G, 4 * _MAX_M) + 127) // 128) * 128
        self.ag_sf_swz_buf = torch.zeros(
            (padded_max_rows * (max_k // 32),), dtype=torch.uint8, device=device
        )
        # Persistent 1D GEMM output pools for up to 4 overlapped chunks (largest chunk is 4g2c = N/8).
        max_chunk_cols = ((max_n // 128 + 7) // 8 + 1) * 128
        self.y_pools = [
            torch.empty(
                (max(8 * _MAX_M_8G, 4 * _MAX_M) * max_chunk_cols,),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(4)
        ]
        self._warmed_keys: set[Tuple[int, int, int, int]] = set()
        atexit.register(self._cleanup)

        # Dry-run M=1 on both 8G and 4G workspaces outside capture so CUDA loads all
        # kernels and opens IPC mappings before any CUDA graph capture starts.
        dummy_h = torch.zeros((1, max_k), dtype=torch.bfloat16, device=device)
        for mode, g_size in ((0, 8), (1, 4)):
            r_in_g = local_rank if mode == 0 else (local_rank % 4)
            _, _, row_start, row_len = _partition_rows_128(max_n, r_in_g, g_size)
            nc = min(row_len, max_chunk_cols)
            dummy_y = self.y_pools[0][: g_size * nc].view(g_size, nc)
            self.ext.ce_quant_allgather(
                self.ctx_ptr, mode, dummy_h, self.ag_sf_swz_buf, 1, max_k
            )
            self.ext.ce_scatter_chunk_2d(
                self.ctx_ptr, mode, 0, dummy_y, 1, max_n, row_start, nc,
                self.comm_stream.cuda_stream,
            )
            self.ext.ce_scatter_barrier(self.ctx_ptr, mode, self.comm_stream.cuda_stream)
            self.ext.copy_self_chunk_2d(
                self.ctx_ptr, mode, 0, dummy_y, 1, max_n, row_start, nc
            )
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def _cleanup(self) -> None:
        if self.ctx_ptr:
            ptr = self.ctx_ptr
            self.ctx_ptr = 0
            try:
                self.ext.close_workspace(ptr)
            except Exception:
                pass


def _get_or_init_comm(
    k: int, n: int, device: torch.device, allow_init: bool
) -> Optional[_IntraNodeLmHeadComm]:
    global _COMM_STATE, _COMM_INIT_FAILED
    if _COMM_STATE is not None:
        return _COMM_STATE
    if _COMM_INIT_FAILED or not allow_init:
        return None
    with _COMM_LOCK:
        if _COMM_STATE is not None:
            return _COMM_STATE
        if _COMM_INIT_FAILED:
            return None
        major, _ = torch.cuda.get_device_capability(device)
        if major < 12:
            _COMM_INIT_FAILED = True
            return None
        try:
            _COMM_STATE = _IntraNodeLmHeadComm(k, n, device)
            return _COMM_STATE
        except Exception as exc:
            _COMM_INIT_FAILED = True
            log_info_on_rank0(
                logger,
                "SM120 intra-node P2P sharded lm_head disabled (fallback to replicated): %s",
                exc,
            )
            return None


def _get_or_build_shard_cache(
    lm_head: torch.nn.Module,
    cache: Tuple[torch.Tensor, torch.Tensor, str],
    local_rank: int,
) -> dict[str, Any]:
    w_q, w_sf, backend = cache
    n, k = w_q.shape
    shard_cache = getattr(lm_head, "_mxfp8_local_tp_shard_cache_v2", None)
    if (
        shard_cache is not None
        and shard_cache[0] == (n, k, local_rank, w_q.data_ptr())
    ):
        return shard_cache[1]

    num_blocks = n // 128
    w_sf_blocks = w_sf.reshape(num_blocks, 128 * (k // 32))
    w_sf_ndim = w_sf.ndim

    b8_start, b8_len, r8_start, r8_len = _partition_rows_128(n, local_rank, 8)
    r4 = local_rank % 4
    b4_start, b4_len, r4_start, r4_len = _partition_rows_128(n, r4, 4)

    payload = {
        "backend": backend,
        "8g2c": (r8_start, r8_len, _build_chunk_list(w_q, w_sf_blocks, w_sf_ndim, k, b8_start, b8_len, 2)),
        "8g4c": (r8_start, r8_len, _build_chunk_list(w_q, w_sf_blocks, w_sf_ndim, k, b8_start, b8_len, 4)),
        "4g2c": (r4_start, r4_len, _build_chunk_list(w_q, w_sf_blocks, w_sf_ndim, k, b4_start, b4_len, 2)),
        "4g4c": (r4_start, r4_len, _build_chunk_list(w_q, w_sf_blocks, w_sf_ndim, k, b4_start, b4_len, 4)),
    }
    lm_head._mxfp8_local_tp_shard_cache_v2 = ((n, k, local_rank, w_q.data_ptr()), payload)
    return payload


def _select_plan(m: int, force_4g: bool = False) -> Tuple[int, int, str]:
    """Return ``(mode, group_size, chunk_key)`` tuned for RTX 6000D PCIe topology.

    When ``force_4g=True`` (used by ``dplocal`` mixed-load CUDA Graphs where each
    4-GPU NUMA socket can have its own independent ``head_rows``), always choose
    an intra-socket 4G plan (``mode=1``, ``group_size=4``) so the two NUMA sockets
    on an 8-GPU host never synchronize across differing ``m``.
    """
    if force_4g:
        if m <= 24:
            return 1, 4, "4g2c"
        return 1, 4, "4g4c"
    if m <= 6:
        return 0, 8, "8g2c"
    if m <= _MAX_M_8G:
        return 0, 8, "8g4c"
    if m <= 24:
        return 1, 4, "4g2c"
    return 1, 4, "4g4c"


def _select_slot(m: int) -> int:
    """Stateless 4-slot IPC buffer selector guaranteed distinct for every (4*bs, 3*bs) pair."""
    return int(math.floor(3.0 * math.log2(max(m, 1)))) & 3


def _log_enabled_once() -> None:
    global _LOGGED_ENABLED
    if _LOGGED_ENABLED:
        return
    _LOGGED_ENABLED = True
    log_info_on_rank0(logger, "Enabled SM120 intra-node P2P sharded MXFP8 lm_head")


def warmup_intra_node_mxfp8_lm_head(
    hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    cache: Tuple[torch.Tensor, torch.Tensor, str],
    *,
    force_4g: bool = False,
) -> bool:
    """Explicitly initialize IPC workspace and local mm_mxfp8 tactics outside capture."""
    if not is_sm120_intra_node_lm_head_enabled():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if not hidden.is_cuda or hidden.ndim != 2:
        return False
    m, k = hidden.shape
    w_q = cache[0]
    n = w_q.shape[0]
    if m < 1 or m > _MAX_M or (k % 512) != 0 or (n % 128) != 0 or n < _LOCAL_WORLD_SIZE * 128:
        return False

    comm = _get_or_init_comm(k, n, hidden.device, allow_init=True)
    if comm is None or k > comm.max_k or n > comm.max_n:
        return False

    plan_cache = _get_or_build_shard_cache(lm_head, cache, comm.local_rank)
    backend = plan_cache["backend"]
    mode, g_size, chunk_key = _select_plan(m, force_4g=force_4g)
    _, _, chunks = plan_cache[chunk_key]

    from flashinfer import mm_mxfp8

    total_rows = g_size * m
    padded_rows = ((total_rows + 127) // 128) * 128
    ag_q_buf = comm.ag_q_4g if mode == 1 else comm.ag_q_8g
    h_q_node = ag_q_buf[:total_rows, :k]
    h_sf_node = comm.ag_sf_swz_buf[: padded_rows * (k // 32)]
    for ci, (_, nc, wq_c, wsf_c) in enumerate(chunks):
        warm_key = (total_rows, nc, k, wq_c.data_ptr())
        if warm_key not in comm._warmed_keys:
            y_ci = comm.y_pools[ci][: total_rows * nc].view(total_rows, nc)
            mm_mxfp8(h_q_node, wq_c.t(), h_sf_node, wsf_c, out=y_ci, backend=backend)
            comm._warmed_keys.add(warm_key)
    return True


def maybe_intra_node_mxfp8_lm_head(
    hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    cache: Tuple[torch.Tensor, torch.Tensor, str],
    *,
    force_4g: bool = False,
) -> Optional[torch.Tensor]:
    """Run hybrid 8G/4G intra-node CE P2P sharded MXFP8 lm_head during CUDA Graph capture.

    Returns ``None`` on non-capturing calls (after lazy workspace/tactic warmup)
    or whenever preconditions are not met, letting the caller execute standard
    single-rank ``mm_mxfp8`` with zero collectives.
    """
    if not is_sm120_intra_node_lm_head_enabled():
        return None
    if not hidden.is_cuda or hidden.ndim != 2:
        return None

    m, k = hidden.shape
    w_q = cache[0]
    n = w_q.shape[0]
    if m < 1 or m > _MAX_M or (k % 512) != 0 or (n % 128) != 0 or n < _LOCAL_WORLD_SIZE * 128:
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        warmup_intra_node_mxfp8_lm_head(hidden, lm_head, cache, force_4g=force_4g)
        return None

    comm = _get_or_init_comm(k, n, hidden.device, allow_init=False)
    if comm is None or k > comm.max_k or n > comm.max_n:
        return None

    plan_cache = _get_or_build_shard_cache(lm_head, cache, comm.local_rank)
    backend = plan_cache["backend"]
    mode, g_size, chunk_key = _select_plan(m, force_4g=force_4g)
    self_start, self_len, chunks = plan_cache[chunk_key]

    from flashinfer import mm_mxfp8

    hidden_bf16 = hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
    if not hidden_bf16.is_contiguous():
        hidden_bf16 = hidden_bf16.contiguous()

    total_rows = g_size * m
    padded_rows = ((total_rows + 127) // 128) * 128
    ag_q_buf = comm.ag_q_4g if mode == 1 else comm.ag_q_8g
    h_q_node = ag_q_buf[:total_rows, :k]
    h_sf_node = comm.ag_sf_swz_buf[: padded_rows * (k // 32)]

    # Phase A: local quantize + ring-order CE ag_q broadcast + P2P ag_sf + 128x4 swizzle
    comm.ext.ce_quant_allgather(comm.ctx_ptr, mode, hidden_bf16, h_sf_node, m, k)

    # Phase B: overlapped chunked mm_mxfp8 on cur_stream + ring-order CE 2D scatter directly into logits_ipc[slot]
    cur_stream = torch.cuda.current_stream(hidden.device)
    comm_stream = comm.comm_stream
    slot = _select_slot(m)
    logits_slots = comm.logits_4g if mode == 1 else comm.logits_8g
    logits_out = logits_slots[slot].view(-1)[: m * n].view(m, n)

    chunk_outputs: List[Tuple[int, int, torch.Tensor]] = []
    for ci, (col_off, nc, wq_c, wsf_c) in enumerate(chunks):
        y_ci = comm.y_pools[ci][: total_rows * nc].view(total_rows, nc)
        mm_mxfp8(h_q_node, wq_c.t(), h_sf_node, wsf_c, out=y_ci, backend=backend)
        comm.chunk_events[ci].record(cur_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(comm.chunk_events[ci])
            comm.ext.ce_scatter_chunk_2d(
                comm.ctx_ptr, mode, slot, y_ci, m, n, col_off, nc, comm_stream.cuda_stream
            )
        chunk_outputs.append((col_off, nc, y_ci))

    # Signal & wait on comm_stream while cur_stream writes self shard directly into logits_ipc[slot] in parallel!
    with torch.cuda.stream(comm_stream):
        comm.ext.ce_scatter_barrier(comm.ctx_ptr, mode, comm_stream.cuda_stream)
        comm.end_event.record(comm_stream)

    for col_off, nc, y_ci in chunk_outputs:
        comm.ext.copy_self_chunk_2d(
            comm.ctx_ptr, mode, slot, y_ci, m, n, col_off, nc
        )

    cur_stream.wait_event(comm.end_event)

    _log_enabled_once()
    if logits_out.dtype != hidden.dtype:
        logits_out = logits_out.to(hidden.dtype)
    return logits_out
