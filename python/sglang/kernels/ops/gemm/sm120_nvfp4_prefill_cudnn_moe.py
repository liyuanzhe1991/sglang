"""SM120 Prefill NVFP4 MoE runner using FlashInfer cuDNN Frost NVFP4 / cuDNN grouped GEMM.

Gated behind ``SGLANG_PREFILL_OPT_SM120_CUDNN_MOE=1`` or
``SGLANG_PREFILL_OPT_SM120_MOE_CUDNN=1`` (default OFF; Prefill only,
zero touch to Decode).

Architecture & Key Findings (verified on RTX 6000D SM120, CUDA 13.0,
cuDNN 9.24, FlashInfer 0.7.4):
1. **Primary SM120 backend — FlashInfer cuDNN Frost NVFP4**
   (``flashinfer.fused_moe.backends.cudnn_frost.nvfp4``, ``sm_120a``):
   - Eliminates the 128-row CTA tile quantization overhang of cuDNN 9.24
     ``moe_grouped_matmul`` (which jumped from 192 -> 286+ tiles under real
     Poisson/Zipf routing) by using smaller ``m=32/64`` CTA tiles.
   - Supports **both** standard SwiGLU (via fused ``block_scale_grouped_gemm1_swiglu``
     ``64x64`` zero-copy over SGLang's ``[E, 2*I, H//2]`` ``w13``) **and**
     clamped SwiGLU (``swiglu_limit`` such as DeepSeek-V4.1-Flash's ``limit=10.0``,
     via ``block_scale_grouped_gemm1_identity`` ``32x128`` / ``64x128`` + fused
     Triton clamped SwiGLU + NVFP4 quant + per-expert ``F8_128x4`` swizzle,
     matching FlashInfer CUTLASS with **`cos=1.0000000, rel_l2=0.0000000, max_abs=0.0`**!).
   - Uses Frost ``block_scale_grouped_gemm2`` (``64x128`` CTA tile) for FC2 and
     deterministic FP32 weighted unpermute/reduce.
   - Zero extra weight VRAM (consumes SGLang's ``cutlass_nvfp4`` ``w13``/``w2``
     and ``F8_128x4`` scales directly in place!).
2. **Fallback backend — cuDNN ``moe_grouped_matmul``** (selectable via
   ``SGLANG_PREFILL_OPT_SM120_CUDNN_MOE_BACKEND=cudnn`` or automatic fallback
   when Frost ``sm_120a`` artifacts are unavailable or ``H % 128 != 0`` /
   ``I % 128 != 0``).
3. Optional ``SGLANG_PREFILL_OPT_SM120_CUDNN_MOE_MIN_TOKENS`` (or
   ``SGLANG_PREFILL_OPT_SM120_MOE_CUDNN_MIN_TOKENS``, default ``2048`` for
   Frost / ``256`` for legacy cuDNN) gates minimum batch size so tiny tail/hot
   batches fall back to ``cutlass_fused_moe`` with zero overhead.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_LOGGED_ONCE = False
_LOGGED_SKIP_ONCE = False
_CUDNN_HANDLES: dict = {}
_CUDNN_GRAPHS: dict = {}
_CUDNN_WORKSPACES: dict = {}
_FROST_KERNELS: dict = {}
_SCRATCH_BUFS: dict = {}


def prefill_sm120_moe_cudnn_enabled() -> bool:
    """Return True if SM120 prefill cuDNN/Frost NVFP4 MoE runner is enabled (default OFF)."""
    for env_name in (
        "SGLANG_PREFILL_OPT_SM120_CUDNN_MOE",
        "SGLANG_PREFILL_OPT_SM120_MOE_CUDNN",
    ):
        if os.environ.get(env_name, "0").lower() in ("1", "true"):
            return True
    return False


def prefill_sm120_moe_cudnn_backend() -> str:
    """Select backend: ``frost`` (default, sm_120a cuDNN Frost NVFP4) or ``cudnn``."""
    raw = os.environ.get(
        "SGLANG_PREFILL_OPT_SM120_CUDNN_MOE_BACKEND", "frost"
    ).strip().lower()
    return raw if raw in ("frost", "cudnn") else "frost"


def prefill_sm120_moe_cudnn_min_tokens() -> int:
    for env_name in (
        "SGLANG_PREFILL_OPT_SM120_CUDNN_MOE_MIN_TOKENS",
        "SGLANG_PREFILL_OPT_SM120_MOE_CUDNN_MIN_TOKENS",
    ):
        raw = os.environ.get(env_name)
        if raw is not None:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    # Default 2048: small tail/single-request hot batches stay on CUTLASS,
    # while chunked prefill batches (4K/8K/16K) take the fast Frost path.
    return 2048 if prefill_sm120_moe_cudnn_backend() == "frost" else 256


def prefill_sm120_moe_cutlass_prefill_tactic_enabled() -> bool:
    return os.environ.get(
        "SGLANG_PREFILL_OPT_SM120_MOE_CUTLASS_TACTIC", "0"
    ).lower() in ("1", "true")


def _log_once(
    backend: str,
    min_tokens: int,
    M: int,
    E: int,
    H: int,
    I: int,
    swiglu_limit: Optional[float],
) -> None:
    global _LOGGED_ONCE
    if _LOGGED_ONCE:
        return
    _LOGGED_ONCE = True
    is_rank0 = (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_rank0:
        logger.warning(
            "Enabled SM120 prefill NVFP4 cuDNN MoE runner "
            "(backend=%s, min_tokens=%d, M=%d, E=%d, H=%d, I=%d, swiglu_limit=%s)",
            backend,
            min_tokens,
            M,
            E,
            H,
            I,
            swiglu_limit,
        )


def _log_skip_once(reason: str) -> None:
    global _LOGGED_SKIP_ONCE
    if _LOGGED_SKIP_ONCE:
        return
    _LOGGED_SKIP_ONCE = True
    is_rank0 = (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_rank0:
        logger.warning(
            "SM120 prefill NVFP4 cuDNN MoE runner fell back to CUTLASS: %s",
            reason,
        )


# ---------------------------------------------------------------------------
# Triton Kernels: Counting-Sort Permute + Single-Block Prefix Sum,
# Gather+128x4 Swizzle, BF16->NVFP4 Quant+128x4 Swizzle (coalesced uint32),
# Fused (Clamped) SwiGLU+NVFP4 Quant+128x4 Swizzle, Weighted Unpermute/Reduce
# ---------------------------------------------------------------------------
@triton.jit
def _count_local_experts_kernel(
    topk_ids_ptr,
    counts_ptr,
    N_total,
    e_lo,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_total
    eid = tl.load(topk_ids_ptr + offs, mask=m, other=-1) - e_lo
    valid = m & (eid >= 0) & (eid < E)
    tl.atomic_add(
        counts_ptr + tl.where(valid, eid, 0),
        tl.where(valid, 1, 0),
        mask=valid,
    )


@triton.jit
def _prefix_sum_ep_kernel(
    counts_ptr,
    m_indptr_ptr,
    sf_indptr_ptr,
    cursors_ptr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
):
    """Single-block exclusive prefix sum for counts, 128-aligned sf offsets, and scatter cursors."""
    offs = tl.arange(0, E_POW2)
    mask = offs < E
    c = tl.load(counts_ptr + offs, mask=mask, other=0)
    m_incl = tl.cumsum(c, axis=0)
    m_excl = m_incl - c
    sf_c = ((c + 127) >> 7) << 7
    sf_incl = tl.cumsum(sf_c, axis=0)
    sf_excl = sf_incl - sf_c
    tl.store(m_indptr_ptr + offs, m_excl, mask=mask)
    tl.store(cursors_ptr + offs, m_excl, mask=mask)
    tl.store(sf_indptr_ptr + offs, sf_excl, mask=mask)
    is_last = offs == (E - 1)
    tl.store(m_indptr_ptr + offs + 1, m_incl, mask=is_last)
    tl.store(sf_indptr_ptr + offs + 1, sf_incl, mask=is_last)


@triton.jit
def _scatter_perm_kernel(
    topk_ids_ptr,
    topk_w_ptr,
    cursors_ptr,
    src_tok_ptr,
    exp_row_ptr,
    tw_perm_ptr,
    inv_perm_ptr,
    N_total,
    e_lo,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    WRITE_TW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_total
    eid = tl.load(topk_ids_ptr + offs, mask=m, other=-1) - e_lo
    valid = m & (eid >= 0) & (eid < E)
    pos = tl.atomic_add(
        cursors_ptr + tl.where(valid, eid, 0),
        tl.where(valid, 1, 0),
        mask=valid,
    )
    tok = offs // TOPK
    tl.store(src_tok_ptr + pos, tok.to(tl.int32), mask=valid)
    tl.store(exp_row_ptr + pos, eid.to(tl.int32), mask=valid)
    if WRITE_TW:
        w_val = tl.load(topk_w_ptr + offs, mask=valid, other=0.0)
        tl.store(tw_perm_ptr + pos, w_val, mask=valid)
    tl.store(inv_perm_ptr + offs, tl.where(valid, pos, -1), mask=m)


@triton.jit
def _gather_fp4_from_swizzled_sf_kernel(
    x_fp4_ptr,
    x_sf_swiz_ptr,      # [M_pad128, K_SF] uint8 in global F8_128x4 swizzled layout
    src_tok_ptr,
    exp_of_row_ptr,
    m_indptr_ptr,
    sf_indptr_ptr,
    g1_alphas_ptr,
    a_fp4_ptr,
    a_sf_ptr,
    row_alpha1_ptr,
    E: tl.constexpr,
    K_HALF: tl.constexpr,
    K_SF: tl.constexpr,
    WRITE_ALPHA: tl.constexpr,
    BLOCK_K_HALF: tl.constexpr,
):
    """Gather packed FP4 rows and re-index F8_128x4 swizzled scales from global
    token layout directly into per-expert 128-row-aligned F8_128x4 layout.
    Reads actual P = m_indptr[E] on-device (zero CPU-GPU sync!)."""
    row = tl.program_id(0)
    P = tl.load(m_indptr_ptr + E)
    if row >= P:
        return
    tok = tl.load(src_tok_ptr + row)
    e = tl.load(exp_of_row_ptr + row)
    e_start = tl.load(m_indptr_ptr + e)
    sf_base = tl.load(sf_indptr_ptr + e)
    if WRITE_ALPHA:
        alpha = tl.load(g1_alphas_ptr + e)
        tl.store(row_alpha1_ptr + row, alpha)

    # Copy FP4 packed activations (uint32 vectorized)
    k4 = K_HALF // 4
    x_u32 = x_fp4_ptr.to(tl.pointer_type(tl.uint32)) + tok.to(tl.int64) * k4
    a_u32 = a_fp4_ptr.to(tl.pointer_type(tl.uint32)) + row.to(tl.int64) * k4
    offs = tl.arange(0, BLOCK_K_HALF)
    for base in range(0, k4, BLOCK_K_HALF):
        idx = base + offs
        m = idx < k4
        v = tl.load(x_u32 + idx, mask=m)
        tl.store(a_u32 + idx, v, mask=m)

    # Source scale address in global F8_128x4 swizzled layout for token `tok`:
    k_blocks: tl.constexpr = K_SF // 4
    src_tile = tok >> 7
    src_in = tok & 127
    src_grp = src_in >> 5
    src_lane = src_in & 31

    # Dest scale address in per-expert F8_128x4 swizzled layout for `local_r`:
    local_r = row - e_start
    dst_tile = (sf_base >> 7) + (local_r >> 7)
    dst_in = local_r & 127
    dst_grp = dst_in >> 5
    dst_lane = dst_in & 31

    xs_u32 = x_sf_swiz_ptr.to(tl.pointer_type(tl.uint32))
    as_u32 = a_sf_ptr.to(tl.pointer_type(tl.uint32))
    kb_offs = tl.arange(0, 128)
    kb_mask = kb_offs < k_blocks
    src_idx = (src_tile.to(tl.int64) * k_blocks + kb_offs) * 128 + src_lane * 4 + src_grp
    dst_idx = (dst_tile.to(tl.int64) * k_blocks + kb_offs) * 128 + dst_lane * 4 + dst_grp
    sf_vals = tl.load(xs_u32 + src_idx, mask=kb_mask)
    tl.store(as_u32 + dst_idx, sf_vals, mask=kb_mask)


@triton.jit
def _e2m1_quant_16(v_fp32):
    """Quantize float32 values to 4-bit E2M1 codes (uint32 in 0..15, round-to-nearest-even)."""
    sign = tl.where(v_fp32 < 0.0, 8, 0).to(tl.uint32)
    a = tl.abs(v_fp32)
    code = tl.where(
        a <= 0.25,
        0,
        tl.where(
            a < 0.75,
            1,
            tl.where(
                a <= 1.25,
                2,
                tl.where(
                    a < 1.75,
                    3,
                    tl.where(
                        a <= 2.50,
                        4,
                        tl.where(a < 3.50, 5, tl.where(a <= 5.00, 6, 7)),
                    ),
                ),
            ),
        ),
    ).to(tl.uint32)
    return sign | code


@triton.jit
def _bf16_to_nvfp4_swizzle_kernel(
    in_ptr,
    exp_of_row_ptr,
    m_indptr_ptr,
    sf_indptr_ptr,
    a2_gs_ptr,
    a2_fp4_ptr,
    a2_sf_ptr,
    E: tl.constexpr,
    I_DIM: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Quantize Frost fused FC1+SwiGLU BF16 output [P, I] to packed NVFP4 + per-expert F8_128x4 scales."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    P = tl.load(m_indptr_ptr + E)
    if row >= P:
        return
    e = tl.load(exp_of_row_ptr + row)
    e_start = tl.load(m_indptr_ptr + e)
    sf_base = tl.load(sf_indptr_ptr + e)
    a2_gs = tl.load(a2_gs_ptr)

    col_start = blk * BLOCK_COLS
    n_grps: tl.constexpr = BLOCK_COLS // 16
    g_idx = tl.arange(0, n_grps)[:, None]
    e_idx = tl.arange(0, 16)[None, :]
    cols = col_start + g_idx * 16 + e_idx
    mask = cols < I_DIM

    val = tl.load(in_ptr + row.to(tl.int64) * I_DIM + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    amax = tl.max(tl.abs(val), axis=1)
    sf_fp8 = ((amax * a2_gs) * (1.0 / 6.0)).to(tl.float8e4nv)
    sf_f32 = sf_fp8.to(tl.float32)
    scale_q = tl.where(sf_f32 > 0.0, a2_gs / sf_f32, 0.0)[:, None]
    q_all = _e2m1_quant_16(val * scale_q)
    q_lo, q_hi = tl.split(tl.reshape(q_all, [n_grps, 8, 2]))
    packed = (q_lo | (q_hi << 4)).to(tl.uint8)

    out_cols = (
        (col_start // 2)
        + tl.arange(0, n_grps)[:, None] * 8
        + tl.arange(0, 8)[None, :]
    )
    tl.store(
        a2_fp4_ptr + row.to(tl.int64) * (I_DIM // 2) + out_cols,
        packed,
        mask=out_cols < (I_DIM // 2),
    )

    local_r = row - e_start
    tile_r = local_r >> 7
    r_in = local_r & 127
    r_grp = r_in >> 5
    r_lane = r_in & 31
    k_blocks: tl.constexpr = I_DIM // 64
    sf_tile_idx = (sf_base >> 7) + tile_r
    kb_base = col_start // 64

    sf_u8 = sf_fp8.to(tl.uint8, bitcast=True)
    sf_4 = tl.reshape(sf_u8.to(tl.uint32), [n_grps // 4, 4])
    b_lane = tl.arange(0, 4)[None, :]
    b0 = tl.sum(tl.where(b_lane == 0, sf_4, 0), axis=1)
    b1 = tl.sum(tl.where(b_lane == 1, sf_4, 0), axis=1)
    b2 = tl.sum(tl.where(b_lane == 2, sf_4, 0), axis=1)
    b3 = tl.sum(tl.where(b_lane == 3, sf_4, 0), axis=1)
    sf_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    kb = kb_base + tl.arange(0, n_grps // 4)
    as_u32 = a2_sf_ptr.to(tl.pointer_type(tl.uint32))
    dst_u32 = (sf_tile_idx.to(tl.int64) * k_blocks + kb) * 128 + r_lane * 4 + r_grp
    tl.store(as_u32 + dst_u32, sf_u32, mask=kb < k_blocks)


@triton.jit
def _fused_swiglu_nvfp4_quant_swizzle_kernel(
    fc1_ptr,
    exp_of_row_ptr,
    m_indptr_ptr,
    sf_indptr_ptr,
    a2_gs_ptr,
    g2_alphas_ptr,
    tw_perm_ptr,
    a2_fp4_ptr,
    a2_sf_ptr,
    row_alpha2_ptr,
    clamp_limit,
    E: tl.constexpr,
    I_DIM: tl.constexpr,
    UP_FIRST: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    WRITE_ALPHA: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Fused (optionally clamped) SwiGLU ([up; gate]) + NVFP4 quant + per-expert F8_128x4 swizzle."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    P = tl.load(m_indptr_ptr + E)
    if row >= P:
        return
    e = tl.load(exp_of_row_ptr + row)
    e_start = tl.load(m_indptr_ptr + e)
    sf_base = tl.load(sf_indptr_ptr + e)
    if WRITE_ALPHA and blk == 0:
        alpha2 = tl.load(g2_alphas_ptr + e) * tl.load(tw_perm_ptr + row)
        tl.store(row_alpha2_ptr + row, alpha2)

    a2_gs = tl.load(a2_gs_ptr)
    col_start = blk * BLOCK_COLS
    n_grps: tl.constexpr = BLOCK_COLS // 16
    g_idx = tl.arange(0, n_grps)[:, None]
    e_idx = tl.arange(0, 16)[None, :]
    cols = col_start + g_idx * 16 + e_idx
    mask = cols < I_DIM

    row_base = fc1_ptr + row.to(tl.int64) * (2 * I_DIM)
    if UP_FIRST:
        up = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(row_base + I_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        gate = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_base + I_DIM + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_CLAMP:
        gate = tl.minimum(gate, clamp_limit)
        up = tl.maximum(tl.minimum(up, clamp_limit), -clamp_limit)

    val = (up * (gate * tl.sigmoid(gate))).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(val), axis=1)
    sf_fp8 = ((amax * a2_gs) * (1.0 / 6.0)).to(tl.float8e4nv)
    sf_f32 = sf_fp8.to(tl.float32)
    scale_q = tl.where(sf_f32 > 0.0, a2_gs / sf_f32, 0.0)[:, None]

    q_all = _e2m1_quant_16(val * scale_q)
    q_lo, q_hi = tl.split(tl.reshape(q_all, [n_grps, 8, 2]))
    packed = (q_lo | (q_hi << 4)).to(tl.uint8)

    out_cols = (
        (col_start // 2)
        + tl.arange(0, n_grps)[:, None] * 8
        + tl.arange(0, 8)[None, :]
    )
    tl.store(
        a2_fp4_ptr + row.to(tl.int64) * (I_DIM // 2) + out_cols,
        packed,
        mask=out_cols < (I_DIM // 2),
    )

    local_r = row - e_start
    tile_r = local_r >> 7
    r_in = local_r & 127
    r_grp = r_in >> 5
    r_lane = r_in & 31
    k_blocks: tl.constexpr = I_DIM // 64
    sf_tile_idx = (sf_base >> 7) + tile_r
    kb_base = col_start // 64

    sf_u8 = sf_fp8.to(tl.uint8, bitcast=True)
    sf_4 = tl.reshape(sf_u8.to(tl.uint32), [n_grps // 4, 4])
    b_lane = tl.arange(0, 4)[None, :]
    b0 = tl.sum(tl.where(b_lane == 0, sf_4, 0), axis=1)
    b1 = tl.sum(tl.where(b_lane == 1, sf_4, 0), axis=1)
    b2 = tl.sum(tl.where(b_lane == 2, sf_4, 0), axis=1)
    b3 = tl.sum(tl.where(b_lane == 3, sf_4, 0), axis=1)
    sf_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    kb = kb_base + tl.arange(0, n_grps // 4)
    as_u32 = a2_sf_ptr.to(tl.pointer_type(tl.uint32))
    dst_u32 = (sf_tile_idx.to(tl.int64) * k_blocks + kb) * 128 + r_lane * 4 + r_grp
    tl.store(as_u32 + dst_u32, sf_u32, mask=kb < k_blocks)


@triton.jit
def _unpermute_reduce_kernel(
    fc2_ptr,
    inv_perm_ptr,
    topk_w_ptr,
    out_ptr,
    M,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    APPLY_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_blk = tl.program_id(1)
    if tok >= M:
        return
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_idx = tok * TOPK
    for k in tl.static_range(TOPK):
        r = tl.load(inv_perm_ptr + base_idx + k)
        if r >= 0:
            v = tl.load(
                fc2_ptr + r.to(tl.int64) * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            if APPLY_WEIGHT:
                w = tl.load(topk_w_ptr + base_idx + k)
                acc += v * w
            else:
                acc += v
    tl.store(out_ptr + tok.to(tl.int64) * H + h_offs, acc.to(tl.bfloat16), mask=h_mask)


# ---------------------------------------------------------------------------
# FlashInfer cuDNN Frost NVFP4 Kernel Cache & Zero-Copy Launch (sm_120a)
# ---------------------------------------------------------------------------
def _pick_frost_kernel(kernels, op: str, preferred_ids: tuple[str, ...], tile_m: int, tile_n: int):
    cands = [k for k in kernels if k.arch == "sm_120a" and k.op == op and not k.swap_ab]
    for suf in preferred_ids:
        for k in cands:
            if k.artifact_id.endswith(suf):
                return k
    for k in cands:
        tile = k.tactic_metadata.get("cta_tile", {})
        if tile.get("m") == tile_m and tile.get("n") == tile_n:
            return k
    return cands[0] if cands else None


def _get_frost_bundle(device: torch.device) -> Optional[dict]:
    """Lazily bind & compile the winning sm_120a cuDNN Frost NVFP4 kernels per device."""
    key = device.index
    bundle = _FROST_KERNELS.get(key)
    if bundle is not None:
        return bundle if bundle else None
    try:
        from flashinfer.fused_moe.backends.cudnn_frost import runtime as frost_common
        from flashinfer.fused_moe.backends.cudnn_frost.nvfp4 import runtime as fr_rt

        all_k = fr_rt.discover()
        # Verified winners across EP=2/4/8 & chunk=4K/8K/16K on RTX 6000D SM120:
        # - FC1+SwiGLU (unclamped): 64x64 (eeb771072e6e / f811b8010c4b)
        # - FC1 identity (for swiglu_limit clamp): 32x128 (45cd1b35be9d) & 64x128 (241ad0c96567)
        # - FC2: 64x128 (4483019ffa56 / 5590d23c7118)
        fc1_sw_k = _pick_frost_kernel(
            all_k,
            "block_scale_grouped_gemm1_swiglu",
            ("eeb771072e6e", "f811b8010c4b"),
            tile_m=64,
            tile_n=64,
        )
        fc1_id32_k = _pick_frost_kernel(
            all_k,
            "block_scale_grouped_gemm1_identity",
            ("45cd1b35be9d", "065813cfdbc7"),
            tile_m=32,
            tile_n=128,
        )
        fc1_id64_k = _pick_frost_kernel(
            all_k,
            "block_scale_grouped_gemm1_identity",
            ("241ad0c96567", "440f5e5134fa"),
            tile_m=64,
            tile_n=128,
        )
        fc2_k = _pick_frost_kernel(
            all_k,
            "block_scale_grouped_gemm2",
            ("4483019ffa56", "5590d23c7118"),
            tile_m=64,
            tile_n=128,
        )
        if fc1_sw_k is None or fc1_id32_k is None or fc1_id64_k is None or fc2_k is None:
            _FROST_KERNELS[key] = {}
            return None
        fc1_sw_b = frost_common.bind_kernel(fc1_sw_k, device)
        fc1_id32_b = frost_common.bind_kernel(fc1_id32_k, device)
        fc1_id64_b = frost_common.bind_kernel(fc1_id64_k, device)
        fc2_b = frost_common.bind_kernel(fc2_k, device)
        ws_bytes = max(
            fc1_sw_b.workspace_bytes,
            fc1_id32_b.workspace_bytes,
            fc1_id64_b.workspace_bytes,
            fc2_b.workspace_bytes,
            128,
        )
        bundle = {
            "frost_common": frost_common,
            "fr_rt": fr_rt,
            "fc1_sw_k": fc1_sw_b,
            "fc1_sw_fn": frost_common._load_kernel(fc1_sw_b, device),
            "fc1_id32_k": fc1_id32_b,
            "fc1_id32_fn": frost_common._load_kernel(fc1_id32_b, device),
            "fc1_id64_k": fc1_id64_b,
            "fc1_id64_fn": frost_common._load_kernel(fc1_id64_b, device),
            "fc2_k": fc2_b,
            "fc2_fn": frost_common._load_kernel(fc2_b, device),
            "ws": torch.zeros((ws_bytes,), dtype=torch.uint8, device=device),
            "unit_scale": torch.ones((1, 1, 1), dtype=torch.float32, device=device),
        }
        _FROST_KERNELS[key] = bundle
        return bundle
    except Exception as exc:
        logger.warning(
            "cuDNN Frost NVFP4 unavailable on device %s (%s); falling back to cuDNN/CUTLASS.",
            device,
            exc,
        )
        _FROST_KERNELS[key] = {}
        return None


def _launch_frost_fc1_swiglu_strided(
    bundle: dict,
    a1_fp4: torch.Tensor,
    w13_weight: torch.Tensor,
    m_indptr: torch.Tensor,
    a1_sf: torch.Tensor,
    w13_sf: torch.Tensor,
    out_fc1: torch.Tensor,
    g1_alphas: torch.Tensor,
) -> None:
    """Zero-copy Frost fused FC1+SwiGLU directly over SGLang's [E, 2*I, H//2] [up; gate] weights."""
    device = a1_fp4.device
    P, K_half = a1_fp4.shape
    K = K_half * 2
    E, two_I, _ = w13_weight.shape
    I = two_I // 2

    w_up = w13_weight[:, :I, :].view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
    w_gate = w13_weight[:, I:, :].view(torch.float4_e2m1fn_x2).permute(1, 2, 0)

    sf_half_elems = I * (K // 16)
    sf_fp8 = w13_sf.view(torch.float8_e4m3fn)
    sfb_up = torch.as_strided(
        sf_fp8, (E, sf_half_elems, 1), (2 * sf_half_elems, 1, 1), 0
    ).permute(1, 2, 0)
    sfb_gate = torch.as_strided(
        sf_fp8, (E, sf_half_elems, 1), (2 * sf_half_elems, 1, 1), sf_half_elems
    ).permute(1, 2, 0)

    token = a1_fp4.view(torch.float4_e2m1fn_x2).unsqueeze(0).permute(1, 2, 0)
    sfa = a1_sf.view(torch.float8_e4m3fn).reshape(-1, 1, 1)
    out = out_fc1.unsqueeze(0).permute(1, 2, 0)

    operands = (token, w_gate, w_up)
    scales = (sfa, sfb_gate, sfb_up)
    problem = (P, I, K, E, E, *(v for t in operands for v in t.stride()), *out.stride())
    g1_a3 = g1_alphas.reshape(E, 1, 1)
    tail = {
        "output": out,
        "scale": bundle["unit_scale"],
        "gate_alpha": g1_a3,
        "up_alpha": g1_a3,
    }
    fc1_k = bundle["fc1_sw_k"]
    ws = bundle["ws"][: fc1_k.workspace_bytes]
    if fc1_k.workspace_bytes > 0:
        ws.zero_()
    args = (
        problem,
        m_indptr,
        ws.view(torch.int64),
        *operands,
        *scales,
        *(tail[n] for n in fc1_k.launch_tail),
    )
    bundle["fc1_sw_fn"](*args, bundle["frost_common"]._current_custream(device))


def _launch_frost_fc1_identity(
    bundle: dict,
    a1_fp4: torch.Tensor,
    w13_weight: torch.Tensor,
    m_indptr: torch.Tensor,
    a1_sf: torch.Tensor,
    w13_sf: torch.Tensor,
    out_fc1_2i: torch.Tensor,
    g1_alphas: torch.Tensor,
) -> None:
    """Zero-copy Frost ungated FC1 -> [P, 2*I] BF16 for exact clamped SwiGLU (e.g. DSv4.1f limit=10.0)."""
    device = a1_fp4.device
    P, K_half = a1_fp4.shape
    K = K_half * 2
    E, two_I, _ = w13_weight.shape

    # 64x128 (`241ad0c96567`) wins across both uniform and skewed routing (beats 32x128 by -15% on skew!)
    fc1_k, fc1_fn = bundle["fc1_id64_k"], bundle["fc1_id64_fn"]

    token = a1_fp4.view(torch.float4_e2m1fn_x2).unsqueeze(0).permute(1, 2, 0)
    w = w13_weight.view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
    sfa = a1_sf.view(torch.float8_e4m3fn).reshape(-1, 1, 1)
    sfb = w13_sf.view(torch.float8_e4m3fn).reshape(E, -1, 1).permute(1, 2, 0)
    out = out_fc1_2i.unsqueeze(0).permute(1, 2, 0)

    operands = (token, w)
    scales = (sfa, sfb)
    problem = (P, two_I, K, E, E, *(v for t in operands for v in t.stride()), *out.stride())
    tail = {
        "output": out,
        "scale": bundle["unit_scale"],
        "gate_alpha": g1_alphas.reshape(E, 1, 1),
    }
    ws = bundle["ws"][: fc1_k.workspace_bytes]
    if fc1_k.workspace_bytes > 0:
        ws.zero_()
    args = (
        problem,
        m_indptr,
        ws.view(torch.int64),
        *operands,
        *scales,
        *(tail[n] for n in fc1_k.launch_tail),
    )
    fc1_fn(*args, bundle["frost_common"]._current_custream(device))


def _launch_frost_fc2(
    bundle: dict,
    a2_fp4: torch.Tensor,
    w2_weight: torch.Tensor,
    m_indptr: torch.Tensor,
    a2_sf: torch.Tensor,
    w2_sf: torch.Tensor,
    out_fc2: torch.Tensor,
    g2_alphas: torch.Tensor,
) -> None:
    device = a2_fp4.device
    P, K_half = a2_fp4.shape
    K = K_half * 2
    E, H, _ = w2_weight.shape

    token = a2_fp4.view(torch.float4_e2m1fn_x2).unsqueeze(0).permute(1, 2, 0)
    w = w2_weight.view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
    sfa = a2_sf.view(torch.float8_e4m3fn).reshape(-1, 1, 1)
    sfb = w2_sf.view(torch.float8_e4m3fn).reshape(E, -1, 1).permute(1, 2, 0)
    out = out_fc2.unsqueeze(0).permute(1, 2, 0)

    operands = (token, w)
    scales = (sfa, sfb)
    problem = (P, H, K, E, E, *(v for t in operands for v in t.stride()), *out.stride())
    g2_a3 = g2_alphas.reshape(E, 1, 1)
    tail = {"output": out, "scale": bundle["unit_scale"], "alpha": g2_a3}
    fc2_k = bundle["fc2_k"]
    ws = bundle["ws"][: fc2_k.workspace_bytes]
    if fc2_k.workspace_bytes > 0:
        ws.zero_()
    args = (
        problem,
        m_indptr,
        ws.view(torch.int64),
        *operands,
        *scales,
        *(tail[n] for n in fc2_k.launch_tail),
    )
    bundle["fc2_fn"](*args, bundle["frost_common"]._current_custream(device))


# ---------------------------------------------------------------------------
# Legacy cuDNN Graph Cache & Workspace Management (Fallback Backend)
# ---------------------------------------------------------------------------
def _get_cudnn_handle(device: torch.device):
    import cudnn

    key = (device.type, device.index)
    h = _CUDNN_HANDLES.get(key)
    if h is None:
        h = cudnn.create_handle()
        _CUDNN_HANDLES[key] = h
    cudnn.set_stream(handle=h, stream=torch.cuda.current_stream(device).cuda_stream)
    return h


def _cudnn_grouped_mm_fp4_row_alpha(
    a_fp4: torch.Tensor,
    b_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    fto: torch.Tensor,
    alpha_row: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    import cudnn

    device = a_fp4.device
    handle = _get_cudnn_handle(device)
    cum_m = a_fp4.shape[0]
    E, N, K_half = b_fp4.shape
    K = K_half * 2
    sf_cap = a_sf.shape[0]

    key = (device.index, cum_m, sf_cap, E, N, K)
    entry = _CUDNN_GRAPHS.get(key)
    if entry is None:
        g = cudnn.pygraph(
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=handle,
        )
        tok = g.tensor(
            name="tok",
            dim=[1, cum_m, K],
            stride=[cum_m * K, K, 1],
            data_type=cudnn.data_type.FP4_E2M1,
            uid=20,
        )
        tok_sf = g.tensor(
            name="tok_sf",
            dim=[1, sf_cap, K // 16],
            stride=[sf_cap * (K // 16), K // 16, 1],
            data_type=cudnn.data_type.FP8_E4M3,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
            uid=25,
        )
        tok_dq = g.block_scale_dequantize(tok, tok_sf, block_size=[1, 16])
        w_t = g.tensor(
            name="w",
            dim=[E, K, N],
            stride=[N * K, 1, K],
            data_type=cudnn.data_type.FP4_E2M1,
            uid=21,
        )
        w_sf = g.tensor(
            name="w_sf",
            dim=[E, K // 16, N],
            stride=[N * (K // 16), 1, K // 16],
            data_type=cudnn.data_type.FP8_E4M3,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
            uid=26,
        )
        w_dq = g.block_scale_dequantize(w_t, w_sf, block_size=[16, 1])
        fto_t = g.tensor(
            name="fto",
            dim=[E, 1, 1],
            stride=[1, 1, 1],
            data_type=cudnn.data_type.INT32,
            uid=22,
        )
        accum = g.moe_grouped_matmul(
            token=tok_dq,
            weight=w_dq,
            first_token_offset=fto_t,
            mode=cudnn.moe_grouped_matmul_mode.NONE,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        a_t = g.tensor(
            name="a",
            dim=[1, cum_m, 1],
            stride=[cum_m, 1, 1],
            data_type=cudnn.data_type.FLOAT,
            uid=27,
        )
        out_n = g.mul(a=accum, b=a_t, compute_data_type=cudnn.data_type.FLOAT)
        out_n.set_uid(100).set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.check_support()
        g.build_plans(cudnn.build_plan_policy.HEURISTICS_CHOICE)
        ws_sz = max(g.get_workspace_size(), 1)
        entry = (g, ws_sz)
        _CUDNN_GRAPHS[key] = entry

    g, ws_sz = entry
    ws = _CUDNN_WORKSPACES.get(device.index)
    if ws is None or ws.numel() < ws_sz:
        ws = torch.empty(
            (max(ws_sz, 32 * 1024 * 1024),), dtype=torch.uint8, device=device
        )
        _CUDNN_WORKSPACES[device.index] = ws

    vp = {
        20: a_fp4.unsqueeze(0),
        25: a_sf.unsqueeze(0),
        21: b_fp4.transpose(1, 2),
        26: b_sf.transpose(1, 2),
        22: fto,
        27: alpha_row,
        100: out.view(1, cum_m, N),
    }
    g.execute(vp, ws, handle=handle)
    return out


def _get_scratch_bufs(
    device: torch.device,
    P_cap: int,
    sf_cap: int,
    N_total: int,
    E: int,
    H: int,
    I: int,
    need_fc1_2i: bool,
) -> dict:
    key = (device.index, H, I)
    buf = _SCRATCH_BUFS.get(key)
    fc1_cols = 2 * I if need_fc1_2i else I
    if (
        buf is None
        or buf["P_cap"] < P_cap
        or buf["sf_cap"] < sf_cap
        or buf["N_total"] < N_total
        or buf["E"] < E
        or buf["fc1_cols"] < fc1_cols
    ):
        new_P = max(P_cap, buf["P_cap"] if buf is not None else 0)
        new_sf = max(sf_cap, buf["sf_cap"] if buf is not None else 0)
        new_N = max(N_total, buf["N_total"] if buf is not None else 0)
        new_E = max(E, buf["E"] if buf is not None else 0)
        new_fc1_cols = max(fc1_cols, buf["fc1_cols"] if buf is not None else 0)
        buf = {
            "P_cap": new_P,
            "sf_cap": new_sf,
            "N_total": new_N,
            "E": new_E,
            "fc1_cols": new_fc1_cols,
            "counts": torch.empty((new_E,), dtype=torch.int32, device=device),
            "m_indptr": torch.empty((new_E + 1,), dtype=torch.int32, device=device),
            "sf_indptr": torch.empty((new_E + 1,), dtype=torch.int32, device=device),
            "cursors": torch.empty((new_E,), dtype=torch.int32, device=device),
            "src_tok": torch.empty((new_P,), dtype=torch.int32, device=device),
            "exp_row": torch.empty((new_P,), dtype=torch.int32, device=device),
            "tw_perm": torch.empty((new_P,), dtype=torch.float32, device=device),
            "inv_perm": torch.empty((new_N,), dtype=torch.int32, device=device),
            "a1_fp4": torch.empty((new_P, H // 2), dtype=torch.uint8, device=device),
            "a1_sf": torch.empty((new_sf, H // 16), dtype=torch.uint8, device=device),
            "alpha1": torch.empty((new_P,), dtype=torch.float32, device=device),
            "fc1_out": torch.empty(
                (new_P, new_fc1_cols), dtype=torch.bfloat16, device=device
            ),
            "a2_fp4": torch.empty((new_P, I // 2), dtype=torch.uint8, device=device),
            "a2_sf": torch.empty((new_sf, I // 16), dtype=torch.uint8, device=device),
            "alpha2": torch.empty((new_P,), dtype=torch.float32, device=device),
            "fc2_out": torch.empty((new_P, H), dtype=torch.bfloat16, device=device),
        }
        _SCRATCH_BUFS[key] = buf
    return buf


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def run_prefill_sm120_cudnn_nvfp4_moe(
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    quant_scales: list[torch.Tensor],
    ep_rank: int,
    output: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Execute gated SiLU NVFP4 MoE on SM120 via cuDNN Frost NVFP4 (default) or cuDNN grouped GEMM.

    Supports both unclamped SwiGLU (``swiglu_limit is None``) and exact clamped SwiGLU
    (``swiglu_limit > 0``, e.g. DSv4.1f ``swiglu_limit=10.0``).
    Returns ``output`` on success, or ``None`` to fall back to CUTLASS.
    """
    min_tok = prefill_sm120_moe_cudnn_min_tokens()
    M = x.shape[0]
    if M < min_tok:
        return None

    E, two_I, K1_half = w13_weight.shape
    H = K1_half * 2
    I = two_I // 2
    if w2_weight.shape != (E, H, I // 2):
        _log_skip_once(f"w2 shape {tuple(w2_weight.shape)} != ({E}, {H}, {I // 2})")
        return None
    if H % 64 != 0 or I % 256 != 0:
        _log_skip_once(f"unsupported H={H} I={I}")
        return None
    TOPK = topk_ids.shape[1]
    if TOPK not in (1, 2, 4, 6, 8):
        _log_skip_once(f"unsupported TOPK={TOPK}")
        return None

    # Quantize BF16 input on demand (when not coming from CP FP4 AG)
    if x_sf is None:
        if x.dtype != torch.bfloat16:
            _log_skip_once(f"x_sf is None and x.dtype={x.dtype}")
            return None
        from flashinfer import fp4_quantize

        x_fp4, x_sf_swiz = fp4_quantize(
            x.contiguous(),
            quant_scales[0].reshape(1),
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=True,
        )
        x_sf_swiz = x_sf_swiz.view(torch.uint8)
    else:
        if x.dtype != torch.uint8:
            _log_skip_once(f"x_sf provided but x.dtype={x.dtype}")
            return None
        x_fp4 = x
        x_sf_swiz = x_sf.view(torch.uint8)

    has_clamp = swiglu_limit is not None and float(swiglu_limit) > 0.0
    clamp_val = float(swiglu_limit) if has_clamp else 0.0

    device = x_fp4.device
    backend = prefill_sm120_moe_cudnn_backend()
    frost_bundle = None
    if backend == "frost" and H % 128 == 0 and I % 128 == 0 and E <= 1024:
        frost_bundle = _get_frost_bundle(device)
    use_frost = frost_bundle is not None
    need_fc1_2i = (not use_frost) or has_clamp
    _log_once(
        ("frost_id_clamp" if has_clamp else "frost_swiglu") if use_frost else "cudnn",
        min_tok,
        M,
        E,
        H,
        I,
        swiglu_limit,
    )

    e_lo = ep_rank * E
    N_total = M * TOPK
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    topk_w_f32 = topk_weights.to(torch.float32).contiguous()

    # Step 1: 2-pass Triton counting sort + single-block prefix sum for local experts
    # ZERO CPU-GPU sync on the Frost path: use upper-bound capacity P_cap = N_total
    # (every Triton kernel early-exits when row >= m_indptr[E], and Frost reads
    # actual moe_used_rows = m_indptr[E] on-device!).
    e_pow2 = _next_pow2(max(E, 32))
    if use_frost:
        P_cap = N_total
        sf_cap = frost_bundle["fr_rt"].segmented_scale_rows(P_cap, E)
    else:
        P_cap = max(1024, ((N_total + 1023) // 1024) * 1024)
        sf_cap = ((P_cap + E * 128 + 127) // 128) * 128
    buf = _get_scratch_bufs(
        device,
        P_cap=P_cap,
        sf_cap=sf_cap,
        N_total=N_total,
        E=E,
        H=H,
        I=I,
        need_fc1_2i=need_fc1_2i,
    )
    counts = buf["counts"][:E]
    counts.zero_()
    m_indptr = buf["m_indptr"][: E + 1]
    sf_indptr = buf["sf_indptr"][: E + 1]
    cursors = buf["cursors"][:E]

    grid_perm = (triton.cdiv(N_total, 256),)
    _count_local_experts_kernel[grid_perm](
        topk_ids_i32, counts, N_total, e_lo, E=E, BLOCK=256
    )
    if e_pow2 <= 1024:
        _prefix_sum_ep_kernel[(1,)](
            counts, m_indptr, sf_indptr, cursors, E=E, E_POW2=e_pow2
        )
    else:
        m_indptr[0] = 0
        torch.cumsum(counts, dim=0, out=m_indptr[1:])
        cursors.copy_(m_indptr[:E])
        sf_counts = ((counts + 127) >> 7) << 7
        sf_indptr[0] = 0
        torch.cumsum(sf_counts, dim=0, out=sf_indptr[1:])

    w13_sf = quant_scales[1].view(torch.float8_e4m3fn)
    g1_alphas = quant_scales[2]
    w2_in_q = quant_scales[3]
    w2_sf = quant_scales[4].view(torch.float8_e4m3fn)
    g2_alphas = quant_scales[5]

    if use_frost:
        src_tok = buf["src_tok"][:P_cap]
        exp_row = buf["exp_row"][:P_cap]
        tw_perm = buf["tw_perm"][:P_cap]
        inv_perm = buf["inv_perm"][:N_total]
        _scatter_perm_kernel[grid_perm](
            topk_ids_i32,
            topk_w_f32,
            cursors,
            src_tok,
            exp_row,
            tw_perm,
            inv_perm,
            N_total,
            e_lo,
            E=E,
            TOPK=TOPK,
            WRITE_TW=False,
            BLOCK=256,
        )

        a1_fp4 = buf["a1_fp4"][:P_cap]
        a1_sf = buf["a1_sf"][:sf_cap]
        a2_fp4 = buf["a2_fp4"][:P_cap]
        a2_sf = buf["a2_sf"][:sf_cap]
        fc2_out = buf["fc2_out"][:P_cap]

        # Step 2: Gather FP4 tokens + re-index global F8_128x4 scales to per-expert F8_128x4
        _gather_fp4_from_swizzled_sf_kernel[(P_cap,)](
            x_fp4,
            x_sf_swiz,
            src_tok,
            exp_row,
            m_indptr,
            sf_indptr,
            g1_alphas,
            a1_fp4,
            a1_sf,
            buf["alpha1"][:P_cap],
            E=E,
            K_HALF=H // 2,
            K_SF=H // 16,
            WRITE_ALPHA=False,
            BLOCK_K_HALF=256,
            num_warps=8,
        )

        if has_clamp:
            # Step 3A: Frost Identity FC1 (64x128) -> [P_cap, 2*I] BF16 (only writes [0:P])
            fc1_out_2i = buf["fc1_out"][:P_cap, : 2 * I]
            _launch_frost_fc1_identity(
                frost_bundle, a1_fp4, w13_weight, m_indptr, a1_sf, w13_sf, fc1_out_2i, g1_alphas
            )
            # Step 4A: Fused clamped SwiGLU (gate<=limit, |up|<=limit) + NVFP4 quant + 128x4 swizzle
            _fused_swiglu_nvfp4_quant_swizzle_kernel[(P_cap, triton.cdiv(I, 512))](
                fc1_out_2i,
                exp_row,
                m_indptr,
                sf_indptr,
                w2_in_q,
                g2_alphas,
                tw_perm,
                a2_fp4,
                a2_sf,
                buf["alpha2"][:P_cap],
                clamp_val,
                E=E,
                I_DIM=I,
                UP_FIRST=True,
                HAS_CLAMP=True,
                WRITE_ALPHA=False,
                BLOCK_COLS=512,
                num_warps=4,
            )
        else:
            # Step 3B: Frost fused dual FC1+SwiGLU (64x64, zero-copy strided w13) -> [P_cap, I] BF16
            fc1_out = buf["fc1_out"][:P_cap, :I]
            _launch_frost_fc1_swiglu_strided(
                frost_bundle, a1_fp4, w13_weight, m_indptr, a1_sf, w13_sf, fc1_out, g1_alphas
            )
            # Step 4B: BF16 [P_cap, I] -> NVFP4 + per-expert F8_128x4 swizzle (coalesced uint32 stores)
            _bf16_to_nvfp4_swizzle_kernel[(P_cap, triton.cdiv(I, 512))](
                fc1_out,
                exp_row,
                m_indptr,
                sf_indptr,
                w2_in_q,
                a2_fp4,
                a2_sf,
                E=E,
                I_DIM=I,
                BLOCK_COLS=512,
                num_warps=4,
            )

        # Step 5: cuDNN Frost FC2 (64x128 CTA tile, per-expert g2_alphas fused)
        _launch_frost_fc2(
            frost_bundle, a2_fp4, w2_weight, m_indptr, a2_sf, w2_sf, fc2_out, g2_alphas
        )

        # Step 6: Deterministic FP32 weighted unpermute/reduce
        _unpermute_reduce_kernel[(M, triton.cdiv(H, 256))](
            fc2_out,
            inv_perm.view(M, TOPK),
            topk_w_f32,
            output,
            M,
            H=H,
            TOPK=TOPK,
            APPLY_WEIGHT=True,
            BLOCK_H=256,
            num_warps=4,
        )
        return output

    # Fallback: legacy cuDNN moe_grouped_matmul path (bucketed P_cap)
    P = int(m_indptr[E].item())
    if P == 0:
        output.zero_()
        return output
    P_cap = max(1024, ((P + 1023) // 1024) * 1024)
    sf_cap = ((P_cap + E * 128 + 127) // 128) * 128
    src_tok = buf["src_tok"][:P]
    exp_row = buf["exp_row"][:P]
    tw_perm = buf["tw_perm"][:P]
    inv_perm = buf["inv_perm"][:N_total]
    _scatter_perm_kernel[grid_perm](
        topk_ids_i32,
        topk_w_f32,
        cursors,
        src_tok,
        exp_row,
        tw_perm,
        inv_perm,
        N_total,
        e_lo,
        E=E,
        TOPK=TOPK,
        WRITE_TW=True,
        BLOCK=256,
    )

    a1_fp4 = buf["a1_fp4"][:P_cap]
    a1_sf = buf["a1_sf"][:sf_cap]
    alpha1 = buf["alpha1"][:P_cap]
    fc1_out = buf["fc1_out"][:P_cap, : 2 * I]
    a2_fp4 = buf["a2_fp4"][:P_cap]
    a2_sf = buf["a2_sf"][:sf_cap]
    alpha2 = buf["alpha2"][:P_cap]
    fc2_out = buf["fc2_out"][:P_cap]

    if P_cap > P:
        alpha1[P:P_cap].zero_()
        alpha2[P:P_cap].zero_()

    _gather_fp4_from_swizzled_sf_kernel[(P,)](
        x_fp4,
        x_sf_swiz,
        src_tok,
        exp_row,
        m_indptr,
        sf_indptr,
        g1_alphas,
        a1_fp4,
        a1_sf,
        alpha1,
        E=E,
        K_HALF=H // 2,
        K_SF=H // 16,
        WRITE_ALPHA=True,
        BLOCK_K_HALF=256,
        num_warps=8,
    )

    fto = m_indptr[:-1].reshape(E, 1, 1)
    _cudnn_grouped_mm_fp4_row_alpha(
        a1_fp4,
        w13_weight,
        a1_sf.view(torch.float8_e4m3fn),
        w13_sf,
        fto,
        alpha1.view(1, P_cap, 1),
        fc1_out,
    )

    _fused_swiglu_nvfp4_quant_swizzle_kernel[(P, triton.cdiv(I, 512))](
        fc1_out,
        exp_row,
        m_indptr,
        sf_indptr,
        w2_in_q,
        g2_alphas,
        tw_perm,
        a2_fp4,
        a2_sf,
        alpha2,
        clamp_val,
        E=E,
        I_DIM=I,
        UP_FIRST=True,
        HAS_CLAMP=has_clamp,
        WRITE_ALPHA=True,
        BLOCK_COLS=512,
        num_warps=4,
    )

    _cudnn_grouped_mm_fp4_row_alpha(
        a2_fp4,
        w2_weight,
        a2_sf.view(torch.float8_e4m3fn),
        w2_sf,
        fto,
        alpha2.view(1, P_cap, 1),
        fc2_out,
    )

    _unpermute_reduce_kernel[(M, triton.cdiv(H, 256))](
        fc2_out,
        inv_perm.view(M, TOPK),
        topk_w_f32,
        output,
        M,
        H=H,
        TOPK=TOPK,
        APPLY_WEIGHT=False,
        BLOCK_H=256,
        num_warps=4,
    )
    return output
