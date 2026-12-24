"""Prefill SM120 native MXFP8 wo_a projection using fused Triton transpose+quant
and FlashInfer cuDNN batched MXFP8 GEMM (bmm_mxfp8).

Gated behind SGLANG_PREFILL_OPT_SM120_WOA_MXFP8=1 (default OFF).
Weight packing preserves checkpoint FP8 E4M3 + 32x32 UE8M0 bit-exactly via
1x32 UE8M0 swizzled MXFP8 scale factors; only activations are dynamically
MXFP8-quantized (matching wq_b / wo_b / shared_experts).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_PREFILL_SM120_WOA_MXFP8_LOGGED = False
_PREFILL_SM120_WOA_FUSED_INVROPE_LOGGED = False


def prefill_sm120_wo_a_mxfp8_enabled() -> bool:
    return os.environ.get("SGLANG_PREFILL_OPT_SM120_WOA_MXFP8", "0").lower() in (
        "1",
        "true",
    )


def prefill_sm120_wo_a_fused_invrope_enabled() -> bool:
    return (
        prefill_sm120_wo_a_mxfp8_enabled()
        and os.environ.get(
            "SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE", "0"
        ).lower()
        in ("1", "true")
    )


def _prefill_sm120_wo_a_mxfp8_min_tokens() -> int:
    raw = os.environ.get("SGLANG_PREFILL_OPT_SM120_WOA_MXFP8_MIN_TOKENS", "384")
    try:
        return max(128, int(raw))
    except ValueError:
        return 384


def _log_prefill_sm120_wo_a_mxfp8_once(fused_invrope: bool = False) -> None:
    global _PREFILL_SM120_WOA_MXFP8_LOGGED, _PREFILL_SM120_WOA_FUSED_INVROPE_LOGGED
    if fused_invrope:
        if _PREFILL_SM120_WOA_FUSED_INVROPE_LOGGED:
            return
        _PREFILL_SM120_WOA_FUSED_INVROPE_LOGGED = True
    else:
        if _PREFILL_SM120_WOA_MXFP8_LOGGED:
            return
        _PREFILL_SM120_WOA_MXFP8_LOGGED = True
    is_rank0 = (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_rank0:
        if fused_invrope:
            logger.info(
                "Enabled SM120 prefill native MXFP8 wo_a with FUSED inverse RoPE (0-byte-diff Triton inv_rope+transpose+quant + FlashInfer bmm_mxfp8 cudnn, min_tokens=%d)",
                _prefill_sm120_wo_a_mxfp8_min_tokens(),
            )
        else:
            logger.info(
                "Enabled SM120 prefill native MXFP8 wo_a (fused Triton transpose+quant + FlashInfer bmm_mxfp8 cudnn, min_tokens=%d)",
                _prefill_sm120_wo_a_mxfp8_min_tokens(),
            )


@triton.jit
def _transpose_mxfp8_quant_kernel(
    x_ptr,          # [T, G, D] bf16
    q_ptr,          # [G, T_pad, D] fp8e4m3fn
    sf_ptr,         # [G * (T_pad//128) * (D//128) * 512] uint8
    T,
    T_pad,
    stride_xt,
    stride_xg,
    G: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_chunk = tl.program_id(1)
    pid_g = tl.program_id(2)

    num_k_tiles = D // 128
    sf_group_stride = (T_pad // 128) * num_k_tiles * 512
    row_sf_base = (
        pid_g * sf_group_stride
        + (pid_t >> 7) * (num_k_tiles * 512)
        + (((pid_t & 31) << 2) + ((pid_t >> 5) & 3)) * 4
    )
    q_row_origin = (pid_g * T_pad + pid_t) * D
    x_row_origin = pid_t * stride_xt + pid_g * stride_xg

    offs = tl.arange(0, 128)
    sf_offs = tl.arange(0, 4)

    for kt in tl.static_range(K_TILES):
        pid_k = pid_chunk * K_TILES + kt
        k_base = pid_k * 128
        sf_addr = sf_ptr + row_sf_base + pid_k * 512 + sf_offs
        q_addr = q_ptr + q_row_origin + k_base + offs
        if pid_t < T:
            x = tl.load(x_ptr + x_row_origin + k_base + offs).to(tl.float32)
            x4 = tl.reshape(x, (4, 32))
            amax = tl.max(tl.abs(x4), axis=1)
            norm = amax * (1.0 / 448.0)
            bits = norm.to(tl.int32, bitcast=True)
            exp = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            bump = ((mant != 0) & ~((exp == 0) & (mant <= 0x400000))).to(tl.int32)
            sf = tl.where(norm <= 0.0, 0, tl.minimum(exp + bump, 254))
            inv_bits = tl.where(sf == 0, 0, (254 - sf) << 23)
            inv_scale = inv_bits.to(tl.float32, bitcast=True)
            q4 = (x4 * inv_scale[:, None]).to(tl.float8e4nv)
            tl.store(q_addr, tl.reshape(q4, (128,)))
            tl.store(sf_addr, sf.to(tl.uint8))
        else:
            tl.store(q_addr, tl.zeros((128,), dtype=tl.float8e4nv))
            tl.store(sf_addr, tl.zeros((4,), dtype=tl.uint8))


@triton.jit
def _fused_invrope_transpose_mxfp8_quant_kernel(
    x_ptr,          # [T, G, D] bf16 (view of [T, H_local, 512], D = heads_per_group * 512)
    freqs_ptr,      # [max_pos, 64] fp32 (view_as_real(freqs_cis).flatten(-2))
    pos_ptr,        # [T] int32 or int64
    q_ptr,          # [G, T_pad, D] fp8e4m3fn
    sf_ptr,         # [G * (T_pad//128) * (D//128) * 512] uint8
    T,
    T_pad,
    stride_xt,
    stride_xg,
    stride_freq_p,
    G: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Bit-exact fused inverse-RoPE (last 64 dims of each 512-dim head) +
    group-major transpose + MXFP8 E4M3 quantization with 128x4 swizzled UE8M0 scales.
    Eliminates the full-tensor BF16 HBM read+write of fused_rope_inplace."""
    pid_t = tl.program_id(0)
    pid_chunk = tl.program_id(1)
    pid_g = tl.program_id(2)

    num_k_tiles = D // 128
    sf_group_stride = (T_pad // 128) * num_k_tiles * 512
    row_sf_base = (
        pid_g * sf_group_stride
        + (pid_t >> 7) * (num_k_tiles * 512)
        + (((pid_t & 31) << 2) + ((pid_t >> 5) & 3)) * 4
    )
    q_row_origin = (pid_g * T_pad + pid_t) * D
    x_row_origin = pid_t * stride_xt + pid_g * stride_xg

    offs = tl.arange(0, 128)
    sf_offs = tl.arange(0, 4)

    if pid_t < T:
        pos = tl.load(pos_ptr + pid_t).to(tl.int64)
        freq_base = freqs_ptr + pos * stride_freq_p
        pair_offs = tl.arange(0, 32)
        f_real = tl.load(freq_base + pair_offs * 2)
        f_imag = tl.load(freq_base + pair_offs * 2 + 1)

        for kt in tl.static_range(K_TILES):
            pid_k = pid_chunk * K_TILES + kt
            k_base = pid_k * 128
            sf_addr = sf_ptr + row_sf_base + pid_k * 512 + sf_offs
            q_addr = q_ptr + q_row_origin + k_base + offs

            if (kt & 3) == 3:
                offs_lo = tl.arange(0, 64)
                x_lo = tl.load(x_ptr + x_row_origin + k_base + offs_lo).to(tl.float32)
                x_re = tl.load(
                    x_ptr + x_row_origin + k_base + 64 + pair_offs * 2
                ).to(tl.float32)
                x_im = tl.load(
                    x_ptr + x_row_origin + k_base + 64 + pair_offs * 2 + 1
                ).to(tl.float32)
                # Round inverse-RoPE output to BF16 before MXFP8 quant to stay
                # 100% bit-exact with fused_rope_inplace -> _transpose_mxfp8_quant_kernel.
                y_re = (x_re * f_real + x_im * f_imag).to(tl.bfloat16).to(tl.float32)
                y_im = (x_im * f_real - x_re * f_imag).to(tl.bfloat16).to(tl.float32)
                x_hi = tl.reshape(tl.interleave(y_re, y_im), (64,))

                x2_lo = tl.reshape(x_lo, (2, 32))
                amax_lo = tl.max(tl.abs(x2_lo), axis=1)
                norm_lo = amax_lo * (1.0 / 448.0)
                bits_lo = norm_lo.to(tl.int32, bitcast=True)
                exp_lo = (bits_lo >> 23) & 0xFF
                mant_lo = bits_lo & 0x7FFFFF
                bump_lo = (
                    (mant_lo != 0) & ~((exp_lo == 0) & (mant_lo <= 0x400000))
                ).to(tl.int32)
                sf_lo = tl.where(norm_lo <= 0.0, 0, tl.minimum(exp_lo + bump_lo, 254))
                inv_lo = tl.where(sf_lo == 0, 0, (254 - sf_lo) << 23).to(
                    tl.float32, bitcast=True
                )
                q_lo = (x2_lo * inv_lo[:, None]).to(tl.float8e4nv)

                x2_hi = tl.reshape(x_hi, (2, 32))
                amax_hi = tl.max(tl.abs(x2_hi), axis=1)
                norm_hi = amax_hi * (1.0 / 448.0)
                bits_hi = norm_hi.to(tl.int32, bitcast=True)
                exp_hi = (bits_hi >> 23) & 0xFF
                mant_hi = bits_hi & 0x7FFFFF
                bump_hi = (
                    (mant_hi != 0) & ~((exp_hi == 0) & (mant_hi <= 0x400000))
                ).to(tl.int32)
                sf_hi = tl.where(norm_hi <= 0.0, 0, tl.minimum(exp_hi + bump_hi, 254))
                inv_hi = tl.where(sf_hi == 0, 0, (254 - sf_hi) << 23).to(
                    tl.float32, bitcast=True
                )
                q_hi = (x2_hi * inv_hi[:, None]).to(tl.float8e4nv)

                tl.store(
                    q_ptr + q_row_origin + k_base + offs_lo, tl.reshape(q_lo, (64,))
                )
                tl.store(
                    q_ptr + q_row_origin + k_base + 64 + offs_lo,
                    tl.reshape(q_hi, (64,)),
                )
                tl.store(
                    sf_ptr + row_sf_base + pid_k * 512 + tl.arange(0, 2),
                    sf_lo.to(tl.uint8),
                )
                tl.store(
                    sf_ptr + row_sf_base + pid_k * 512 + 2 + tl.arange(0, 2),
                    sf_hi.to(tl.uint8),
                )
            else:
                x = tl.load(x_ptr + x_row_origin + k_base + offs).to(tl.float32)
                x4 = tl.reshape(x, (4, 32))
                amax = tl.max(tl.abs(x4), axis=1)
                norm = amax * (1.0 / 448.0)
                bits = norm.to(tl.int32, bitcast=True)
                exp = (bits >> 23) & 0xFF
                mant = bits & 0x7FFFFF
                bump = ((mant != 0) & ~((exp == 0) & (mant <= 0x400000))).to(tl.int32)
                sf = tl.where(norm <= 0.0, 0, tl.minimum(exp + bump, 254))
                inv_scale = tl.where(sf == 0, 0, (254 - sf) << 23).to(
                    tl.float32, bitcast=True
                )
                q4 = (x4 * inv_scale[:, None]).to(tl.float8e4nv)
                tl.store(q_addr, tl.reshape(q4, (128,)))
                tl.store(sf_addr, sf.to(tl.uint8))
    else:
        for kt in tl.static_range(K_TILES):
            pid_k = pid_chunk * K_TILES + kt
            k_base = pid_k * 128
            tl.store(
                q_ptr + q_row_origin + k_base + offs,
                tl.zeros((128,), dtype=tl.float8e4nv),
            )
            tl.store(
                sf_ptr + row_sf_base + pid_k * 512 + sf_offs,
                tl.zeros((4,), dtype=tl.uint8),
            )


def can_run_prefill_mxfp8_wo_a_fused_invrope(
    o: torch.Tensor,
    n_local_groups: int,
    mxfp8_pack: Optional[Tuple[torch.Tensor, torch.Tensor]],
    qk_rope_head_dim: int,
    freqs_cis: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
) -> bool:
    """Return True iff run_prefill_mxfp8_wo_a will definitely execute the fused
    inv_rope + transpose + MXFP8 quant kernel, allowing the caller to safely
    skip the separate fused_rope_inplace pass."""
    if (
        mxfp8_pack is None
        or freqs_cis is None
        or positions is None
        or qk_rope_head_dim != 64
        or not prefill_sm120_wo_a_fused_invrope_enabled()
        or o.ndim != 3
        or o.shape[-1] != 512
        or o.dtype != torch.bfloat16
        or not o.is_cuda
        or not o.is_contiguous()
    ):
        return False
    T = o.shape[0]
    if T < _prefill_sm120_wo_a_mxfp8_min_tokens():
        return False
    total_d = o.shape[1] * o.shape[2]
    if n_local_groups <= 0 or total_d % n_local_groups != 0:
        return False
    D = total_d // n_local_groups
    return D % 1024 == 0


def pack_prefill_mxfp8_wo_a(
    wo_a_bf16: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Pack [G, R, D] BF16 wo_a weights into FlashInfer bmm_mxfp8 (bq, bsf_1d).

    Returns (bq_b [G, D, R] col-major view of [G, R, D] FP8 E4M3, bsf_1d uint8)
    or None if shapes/flashinfer are unsupported.
    """
    if wo_a_bf16.ndim != 3 or wo_a_bf16.dtype != torch.bfloat16 or not wo_a_bf16.is_cuda:
        return None
    G, R, D = wo_a_bf16.shape
    if R % 128 != 0 or D % 128 != 0:
        return None
    try:
        import flashinfer
    except ImportError:
        return None
    if not hasattr(flashinfer, "mxfp8_quantize") or not hasattr(flashinfer, "bmm_mxfp8"):
        return None

    w_qs = []
    w_sfs = []
    for g in range(G):
        wq, wsf = flashinfer.mxfp8_quantize(
            wo_a_bf16[g].contiguous(), is_sf_swizzled_layout=True
        )
        w_qs.append(wq)
        w_sfs.append(wsf.reshape(-1))
    # [G, R, D] contiguous -> transpose(1, 2) gives [G, D, R] col-major per group for bmm_mxfp8
    bq_b = torch.stack(w_qs, dim=0).transpose(1, 2)
    bsf_1d = torch.cat(w_sfs, dim=0).contiguous()
    return bq_b, bsf_1d


def run_prefill_mxfp8_wo_a(
    o: torch.Tensor,
    mxfp8_pack: Tuple[torch.Tensor, torch.Tensor],
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Compute o [T, G, D] @ wo_a [G, R, D]^T -> [T, G, R] BF16 via native MXFP8.

    When freqs_cis and positions are provided (and SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE=1),
    fuses inverse RoPE on the last 64 dims of each 512-dim head directly into the
    transpose+quant kernel with 0 byte diffs vs separate fused_rope_inplace.
    """
    T, G, D = o.shape
    if (
        T < _prefill_sm120_wo_a_mxfp8_min_tokens()
        or D % 1024 != 0
        or o.dtype != torch.bfloat16
        or not o.is_cuda
        or o.stride(2) != 1
    ):
        return None

    import flashinfer

    bq_b, bsf_1d = mxfp8_pack
    R = bq_b.shape[2]
    T_pad = ((T + 127) // 128) * 128
    q = torch.empty((G, T_pad, D), dtype=torch.float8_e4m3fn, device=o.device)
    sf = torch.empty(
        (G * (T_pad // 128) * (D // 128) * 512,), dtype=torch.uint8, device=o.device
    )
    K_TILES = 8  # 1024 elems per CTA (2 heads of 512 dims per CTA for D=4096)
    grid = (T_pad, D // (128 * K_TILES), G)
    use_fused_rope = (
        freqs_cis is not None
        and positions is not None
        and prefill_sm120_wo_a_fused_invrope_enabled()
    )
    if use_fused_rope:
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
        _fused_invrope_transpose_mxfp8_quant_kernel[grid](
            o,
            freqs_real,
            positions,
            q,
            sf,
            T,
            T_pad,
            o.stride(0),
            o.stride(1),
            freqs_real.stride(0),
            G=G,
            D=D,
            K_TILES=K_TILES,
            num_warps=2,
        )
    else:
        _transpose_mxfp8_quant_kernel[grid](
            o,
            q,
            sf,
            T,
            T_pad,
            o.stride(0),
            o.stride(1),
            G=G,
            D=D,
            K_TILES=K_TILES,
            num_warps=2,
        )
    _log_prefill_sm120_wo_a_mxfp8_once(fused_invrope=use_fused_rope)
    with torch.no_grad():
        if T_pad == T:
            res = torch.empty((T, G, R), dtype=torch.bfloat16, device=o.device)
            flashinfer.bmm_mxfp8(
                q,
                bq_b,
                sf,
                bsf_1d,
                torch.bfloat16,
                out=res.transpose(0, 1),
                backend="cudnn",
            )
            return res
        y = flashinfer.bmm_mxfp8(
            q,
            bq_b,
            sf,
            bsf_1d,
            torch.bfloat16,
            backend="cudnn",
        )
        return y[:, :T, :].transpose(0, 1).contiguous()
