# SM120 replacement for the partial kernel of tilelang_sparse_fwd's FP8 path (dsa_fp8_partial.cu), bit-identical to it:
# same q cast, same key groups (tilelang's _pick_inner_iter), the new partial kernel, then tilelang's own combine
# kernel. Used by tilelang_kernel.tilelang_sparse_fwd under SGLANG_X_DSA_FP8_ATTN=1 (64 heads, d_v 512, no rope tail).
import os
import threading

import numpy as np
import torch

_mod = None
_lock = threading.Lock()
_SMS = None


def _ext():
    global _mod
    if _mod is None:
        with _lock:
            if _mod is None:
                from torch.utils.cpp_extension import load

                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsa_fp8_partial.cu")
                build = os.environ.get("SGLANG_X_DSA_FP8_ATTN_BUILD_DIR")
                if build:
                    os.makedirs(build, exist_ok=True)
                _mod = load(name="sm120_dsa_fp8_partial_ext", sources=[src], build_directory=build or None,
                            verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"])
    return _mod


def _sms():
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _SMS


# Below this many rows tilelang is as fast or faster (1 and 6 rows: +2-4 us; 48 rows: -16 to -26 us).
MIN_ROWS = int(os.environ.get("SGLANG_X_DSA_FP8_ATTN_MIN_ROWS", "48"))
# Verified range is 1..192 rows (verify batches); prefill-sized calls stay on tilelang unless raised.
MAX_ROWS = int(os.environ.get("SGLANG_X_DSA_FP8_ATTN_MAX_ROWS", "192"))


def supported(q, kv, indices, d_v) -> bool:
    return (q.dim() == 3 and MIN_ROWS <= q.shape[0] <= MAX_ROWS and q.shape[1] == 64 and q.shape[2] == 512 and d_v == 512 and kv.dim() == 3
            and kv.shape[-1] == 512 and kv.dtype == torch.float8_e4m3fn and indices.shape[-1] % 64 == 0)


def supported_single_group(q, kv, indices, d_v, block_i) -> bool:
    """Prefill (wide-block branch): any row count, one key group over all top-k columns."""
    return (q.dim() == 3 and q.shape[1] == 64 and q.shape[2] == 512 and d_v == 512 and block_i == 32 and kv.dim() == 3
            and kv.shape[-1] == 512 and kv.dtype == torch.float8_e4m3fn and indices.shape[-1] % 64 == 0)


def sparse_fwd_single_group(q, kv, indices, sm_scale):
    """Drop-in for tilelang_sparse_fwd's FP8 wide-block branch (inner_iter = topk / 32, one key group):
    q [rows, 64, 512], kv [pages, 1, 512] e4m3, indices [rows, 1, topk] -> [1, rows, 64, 512] bf16, the normalised
    partial output (no combine), byte-identical to wide_o[:, :, 0]."""
    rows, topk = q.shape[0], indices.shape[-1]
    q8 = (q if q.dtype == kv.dtype else q.to(kv.dtype)).contiguous()
    po = torch.empty(1, rows, 1, 64, 512, device=q.device, dtype=torch.bfloat16)
    pl = torch.empty(1, rows, 1, 64, device=q.device, dtype=torch.float32)
    sc = float(np.float32(sm_scale * 1.44269504))
    # trim=1: stop after the last tile with a valid key (exact; see the kernel). Cold first chunks have long masked tails.
    _ext().partial(q8, kv, indices.reshape(rows, topk).contiguous(), po, pl, 1, topk // 32, sc, 4, 1)
    return po[:, :, 0]


def sparse_fwd(q, kv, indices, sm_scale, d_v, num_sms, pick_inner_iter, combine_factory):
    """q [rows, 64, 512] (bf16 or e4m3), kv [pages, 1, 512] e4m3, indices [rows, 1, topk] int32
    -> [1, rows, 64, 512] bf16, as tilelang_sparse_fwd's FP8 path returns it."""
    rows, topk = q.shape[0], indices.shape[-1]
    q8 = (q if q.dtype == kv.dtype else q.to(kv.dtype)).contiguous()
    ni = topk // 32
    it = pick_inner_iter(rows, ni, num_sms, 1)  # tilelang's key groups (its SM count)
    ng = ni // it
    po = torch.empty(1, rows, ng, 64, 512, device=q.device, dtype=torch.bfloat16)
    pl = torch.empty(1, rows, ng, 64, device=q.device, dtype=torch.float32)
    sc = float(np.float32(sm_scale * 1.44269504))
    ix = indices.reshape(rows, topk).contiguous()
    # One CTA per (row, key group) holds all 4 head blocks (one per SM). When up to 48 of those overflow a full wave,
    # the overflow rows run as 1-head-block CTAs in a second launch instead of a second full wave (measured, RTX 6000D).
    full = _sms() // ng
    if rows * ng > _sms() and rows * ng - _sms() <= 48 and full > 0:
        _ext().partial(q8[:full], kv, ix[:full], po[:, :full], pl[:, :full], ng, it, sc, 4)
        _ext().partial(q8[full:], kv, ix[full:], po[:, full:], pl[:, full:], ng, it, sc, 1)
    else:
        _ext().partial(q8, kv, ix, po, pl, ng, it, sc, 4)
    return combine_factory(64, d_v, ng * 32, head_per_block=4, block_I=32, threads=128)(po, pl)
