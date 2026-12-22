"""SM120 Prefill NVFP4 MoE runner using cuDNN ``moe_grouped_matmul`` (FP4).

Gated behind ``SGLANG_PREFILL_OPT_SM120_MOE_CUDNN=1`` (default OFF; Prefill only,
zero touch to Decode).

Architecture & Key Findings (verified on RTX 6000D SM120, cuDNN 9.24, FlashInfer 0.7.4):
1. ``moe_grouped_matmul`` with ``FP4_E2M1`` + ``F8_128x4`` block scales supports
   **unpadded** packed token activations ``a_fp4 [P_cap, K//2]`` with arbitrary
   per-expert counts in ``first_token_offset [E, 1, 1]``, PROVIDED each non-empty
   expert's activation block scales are swizzled independently into per-expert
   128-row-aligned ``F8_128x4`` tiles (``sf_indptr[e]`` advances by
   ``ceil(count[e] / 128) * 128``; empty experts occupy 0 scale rows).
2. Per-expert ``g1_alphas[e]`` and ``g2_alphas[e] * topk_weights`` are fused
   directly into the cuDNN GEMM epilogue via a per-row FP32 broadcast tensor
   ``[1, P_cap, 1]`` (zero extra memory pass!).
3. ``P_cap`` is bucketed to multiples of 1024 with ``alpha[P:P_cap] = 0`` so the
   cuDNN pygraph LRU cache hits 100% across varying local-pair counts without
   runtime graph rebuilds (~21 ms each).
4. Optional ``SGLANG_PREFILL_OPT_SM120_MOE_CUDNN_MIN_TOKENS`` (default 256)
   gates minimum batch size; small batches fall back to ``cutlass_fused_moe``.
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
_CUDNN_HANDLES: dict = {}
_CUDNN_GRAPHS: dict = {}
_CUDNN_WORKSPACES: dict = {}
_SCRATCH_BUFS: dict = {}


def prefill_sm120_moe_cudnn_enabled() -> bool:
    return os.environ.get("SGLANG_PREFILL_OPT_SM120_MOE_CUDNN", "0").lower() in (
        "1",
        "true",
    )


def prefill_sm120_moe_cudnn_min_tokens() -> int:
    raw = os.environ.get("SGLANG_PREFILL_OPT_SM120_MOE_CUDNN_MIN_TOKENS", "256")
    try:
        return max(1, int(raw))
    except ValueError:
        return 256


def prefill_sm120_moe_cutlass_prefill_tactic_enabled() -> bool:
    return os.environ.get(
        "SGLANG_PREFILL_OPT_SM120_MOE_CUTLASS_TACTIC", "0"
    ).lower() in ("1", "true")


def _log_once(min_tokens: int) -> None:
    global _LOGGED_ONCE
    if _LOGGED_ONCE:
        return
    _LOGGED_ONCE = True
    is_rank0 = (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_rank0:
        logger.info(
            "Enabled SM120 prefill NVFP4 cuDNN grouped_mm_fp4 MoE runner "
            "(SGLANG_PREFILL_OPT_SM120_MOE_CUDNN=1, min_tokens=%d)",
            min_tokens,
        )


# ---------------------------------------------------------------------------
# Triton Kernels: Counting-Sort Permute, Gather+128x4 Swizzle, Fused SwiGLU+NVFP4
# Quant+128x4 Swizzle, Deterministic Unpermute/Reduce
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
    w_val = tl.load(topk_w_ptr + offs, mask=valid, other=0.0)
    tl.store(src_tok_ptr + pos, tok.to(tl.int32), mask=valid)
    tl.store(exp_row_ptr + pos, eid.to(tl.int32), mask=valid)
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
    P,
    K_HALF: tl.constexpr,
    K_SF: tl.constexpr,
    BLOCK_K_HALF: tl.constexpr,
):
    """Gather packed FP4 rows and re-index F8_128x4 swizzled scales from global
    token layout directly into per-expert 128-row-aligned F8_128x4 layout."""
    row = tl.program_id(0)
    if row >= P:
        return
    tok = tl.load(src_tok_ptr + row)
    e = tl.load(exp_of_row_ptr + row)
    e_start = tl.load(m_indptr_ptr + e)
    sf_base = tl.load(sf_indptr_ptr + e)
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
    P,
    I_DIM: tl.constexpr,
    UP_FIRST: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    if row >= P:
        return
    e = tl.load(exp_of_row_ptr + row)
    e_start = tl.load(m_indptr_ptr + e)
    sf_base = tl.load(sf_indptr_ptr + e)
    if blk == 0:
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

    # Match CUTLASS BF16 SwiGLU intermediate before NVFP4 quantization
    val = (up * (gate * tl.sigmoid(gate))).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(val), axis=1)
    sf_raw = (amax * a2_gs) * (1.0 / 6.0)
    sf_fp8 = sf_raw.to(tl.float8e4nv)
    sf_f32 = sf_fp8.to(tl.float32)
    scale_q = tl.where(sf_f32 > 0.0, a2_gs / sf_f32, 0.0)[:, None]
    scaled = val * scale_q

    q_all = _e2m1_quant_16(scaled)
    q_reshaped = tl.reshape(q_all, [n_grps, 8, 2])
    q_lo, q_hi = tl.split(q_reshaped)
    packed = (q_lo | (q_hi << 4)).to(tl.uint8)

    out_cols = (
        (col_start // 2)
        + tl.arange(0, n_grps)[:, None] * 8
        + tl.arange(0, 8)[None, :]
    )
    out_mask = out_cols < (I_DIM // 2)
    tl.store(
        a2_fp4_ptr + row.to(tl.int64) * (I_DIM // 2) + out_cols,
        packed,
        mask=out_mask,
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
    sf_4x4 = tl.reshape(sf_u8, [n_grps // 4, 4])
    kb_local = tl.arange(0, n_grps // 4)[:, None]
    kb = kb_base + kb_local
    b_idx = tl.arange(0, 4)[None, :]
    dst_byte = (
        (sf_tile_idx.to(tl.int64) * k_blocks + kb) * 128 + r_lane * 4 + r_grp
    ) * 4 + b_idx
    kb_mask = kb < k_blocks
    tl.store(a2_sf_ptr + dst_byte, sf_4x4, mask=kb_mask)


@triton.jit
def _unpermute_reduce_kernel(
    fc2_ptr,
    inv_perm_ptr,
    out_ptr,
    M,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_blk = tl.program_id(1)
    if tok >= M:
        return
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        r = tl.load(inv_perm_ptr + tok * TOPK + k)
        if r >= 0:
            v = tl.load(
                fc2_ptr + r.to(tl.int64) * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            acc += v
    tl.store(out_ptr + tok.to(tl.int64) * H + h_offs, acc.to(tl.bfloat16), mask=h_mask)


# ---------------------------------------------------------------------------
# cuDNN Graph Cache & Workspace Management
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
    device: torch.device, P_cap: int, sf_cap: int, H: int, I: int
) -> dict:
    key = (device.index, H, I)
    buf = _SCRATCH_BUFS.get(key)
    if buf is None or buf["P_cap"] < P_cap or buf["sf_cap"] < sf_cap:
        new_P = max(P_cap, buf["P_cap"] if buf is not None else 0)
        new_sf = max(sf_cap, buf["sf_cap"] if buf is not None else 0)
        buf = {
            "P_cap": new_P,
            "sf_cap": new_sf,
            "a1_fp4": torch.empty((new_P, H // 2), dtype=torch.uint8, device=device),
            "a1_sf": torch.empty((new_sf, H // 16), dtype=torch.uint8, device=device),
            "alpha1": torch.empty((new_P,), dtype=torch.float32, device=device),
            "fc1_out": torch.empty((new_P, 2 * I), dtype=torch.bfloat16, device=device),
            "a2_fp4": torch.empty((new_P, I // 2), dtype=torch.uint8, device=device),
            "a2_sf": torch.empty((new_sf, I // 16), dtype=torch.uint8, device=device),
            "alpha2": torch.empty((new_P,), dtype=torch.float32, device=device),
            "fc2_out": torch.empty((new_P, H), dtype=torch.bfloat16, device=device),
        }
        _SCRATCH_BUFS[key] = buf
    return buf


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
) -> Optional[torch.Tensor]:
    """Execute gated SiLU NVFP4 MoE on SM120 via cuDNN ``moe_grouped_matmul``.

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
        return None
    if H % 64 != 0 or I % 256 != 0:
        return None
    TOPK = topk_ids.shape[1]
    if TOPK not in (1, 2, 4, 6, 8):
        return None

    # Quantize BF16 input on demand (when not coming from CP2 FP4 AG)
    if x_sf is None:
        if x.dtype != torch.bfloat16:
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
            return None
        x_fp4 = x
        x_sf_swiz = x_sf.view(torch.uint8)

    _log_once(min_tok)
    device = x_fp4.device
    e_lo = ep_rank * E

    # Step 1: 2-pass Triton counting sort for local experts [e_lo, e_lo + E)
    N_total = M * TOPK
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    topk_w_f32 = topk_weights.to(torch.float32).contiguous()

    counts = torch.zeros((E,), dtype=torch.int32, device=device)
    grid_perm = (triton.cdiv(N_total, 256),)
    _count_local_experts_kernel[grid_perm](
        topk_ids_i32, counts, N_total, e_lo, E=E, BLOCK=256
    )

    m_indptr = torch.empty((E + 1,), dtype=torch.int32, device=device)
    m_indptr[0] = 0
    torch.cumsum(counts, dim=0, out=m_indptr[1:])
    sf_counts = ((counts + 127) >> 7) << 7
    sf_indptr = torch.empty((E + 1,), dtype=torch.int32, device=device)
    sf_indptr[0] = 0
    torch.cumsum(sf_counts, dim=0, out=sf_indptr[1:])

    P = int(m_indptr[E].item())
    if P == 0:
        output.zero_()
        return output

    # Bucket P_cap to multiples of 1024 for 100% cuDNN graph cache hits
    P_cap = max(1024, ((P + 1023) // 1024) * 1024)
    sf_cap = ((P_cap + E * 128 + 127) // 128) * 128

    cursors = m_indptr[:E].clone()
    src_tok = torch.empty((P,), dtype=torch.int32, device=device)
    exp_row = torch.empty((P,), dtype=torch.int32, device=device)
    tw_perm = torch.empty((P,), dtype=torch.float32, device=device)
    inv_perm = torch.empty((N_total,), dtype=torch.int32, device=device)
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
        BLOCK=256,
    )

    buf = _get_scratch_bufs(device, P_cap, sf_cap, H, I)
    a1_fp4 = buf["a1_fp4"][:P_cap]
    a1_sf = buf["a1_sf"][:sf_cap]
    alpha1 = buf["alpha1"][:P_cap]
    fc1_out = buf["fc1_out"][:P_cap]
    a2_fp4 = buf["a2_fp4"][:P_cap]
    a2_sf = buf["a2_sf"][:sf_cap]
    alpha2 = buf["alpha2"][:P_cap]
    fc2_out = buf["fc2_out"][:P_cap]

    if P_cap > P:
        alpha1[P:P_cap].zero_()
        alpha2[P:P_cap].zero_()

    w13_sf = quant_scales[1].view(torch.float8_e4m3fn)
    g1_alphas = quant_scales[2]
    w2_in_q = quant_scales[3]
    w2_sf = quant_scales[4].view(torch.float8_e4m3fn)
    g2_alphas = quant_scales[5]

    # Step 2: Gather FP4 tokens + re-index global F8_128x4 scales to per-expert F8_128x4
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
        P,
        K_HALF=H // 2,
        K_SF=H // 16,
        BLOCK_K_HALF=256,
        num_warps=8,
    )

    # Step 3: cuDNN grouped_mm_fp4 FC1 (per-row g1_alphas fused in epilogue)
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

    # Step 4: Fused SwiGLU ([up; gate] CUTLASS layout) + NVFP4 quant + per-expert 128x4 swizzle
    _fused_swiglu_nvfp4_quant_swizzle_kernel[(P, triton.cdiv(I, 256))](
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
        P,
        I_DIM=I,
        UP_FIRST=True,
        BLOCK_COLS=256,
        num_warps=4,
    )

    # Step 5: cuDNN grouped_mm_fp4 FC2 (per-row g2_alphas * topk_weights fused in epilogue)
    _cudnn_grouped_mm_fp4_row_alpha(
        a2_fp4,
        w2_weight,
        a2_sf.view(torch.float8_e4m3fn),
        w2_sf,
        fto,
        alpha2.view(1, P_cap, 1),
        fc2_out,
    )

    # Step 6: Deterministic weighted unpermute/reduce
    _unpermute_reduce_kernel[(M, triton.cdiv(H, 256))](
        fc2_out,
        inv_perm.view(M, TOPK),
        output,
        M,
        H=H,
        TOPK=TOPK,
        BLOCK_H=256,
        num_warps=4,
    )
    return output
