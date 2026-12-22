# SM120 fused mHC boundary for prefill: the attention output's hc_post plus the FFN input's hc_pre (pre-norm GEMM,
# big_fuse, RMSNorm), for GLM-5.3-Flash shapes (hc_mult 4, hidden 4096, mix 24) at >= MIN_TOKENS tokens.
#
#   SGLANG_X_MHC_FUSE=1    mhc_post_prenorm.cu (post + tf32 pre-norm GEMM partials in one pass) + the engine's
#                          mhc_pre_big_fuse_with_norm_tilelang with n_splits 4.
#   (both the in-layer boundary, attention output -> FFN input, and the cross-layer one, FFN output at layer exit ->
#    next layer's attention input, whose GEMM partials are computed at the exit and consumed by the next layer)
#   SGLANG_X_MHC_FUSE=ref  the engine's own kernels (mhc_post_tilelang, deep_gemm tf32_hc_prenorm_gemm,
#                          mhc_pre_big_fuse_with_norm_tilelang) with the pre-norm GEMM forced to n_splits 4.
# The two are byte-identical (post output, GEMM partials, post_mix, comb_mix, layer_input; test_fuse.py). Against the
# engine's default they differ only in the pre-norm GEMM split, which the engine itself picks by token count
# (n_splits 4 at ~2K tokens, 1 at >= 4992), i.e. fp32 summation order of the 24 mixes.
import logging
import os
import threading

import torch

_mod = None
_lock = threading.Lock()
logger = logging.getLogger(__name__)
STATS = {"in_layer": 0, "cross_hit": 0, "cross_miss": 0}


def count(key):
    STATS[key] += 1
    if STATS[key] in (1, 100, 1000, 10000):
        logger.info(f"X_MHC_FUSE {MODE}: {STATS}")

MODE = os.environ.get("SGLANG_X_MHC_FUSE", "0")           # "0" off, "1" fused, "ref" split-4 reference chain
MIN_TOKENS = int(os.environ.get("SGLANG_X_MHC_FUSE_MIN_TOKENS", "4096"))  # below this the engine chain is faster
HC, HIDDEN, MIX, NSPLIT = 4, 4096, 24, 4


def enabled() -> bool:
    return MODE in ("1", "ref")


def _ext():
    global _mod
    if _mod is None:
        with _lock:
            if _mod is None:
                from torch.utils.cpp_extension import load

                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc_post_prenorm.cu")
                build = os.environ.get("SGLANG_X_MHC_FUSE_BUILD_DIR")
                if build:
                    os.makedirs(build, exist_ok=True)
                _mod = load(name="sm120_mhc_post_prenorm_ext", sources=[src], build_directory=build or None,
                            verbose=False,
                            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"])
    return _mod


def supported(hidden_states, residual, fn, norm_weight) -> bool:
    from sglang.kernels.ops.layernorm import mhc as M

    return (enabled() and hidden_states.shape[0] >= MIN_TOKENS and norm_weight is not None
            and hidden_states.dim() == 2 and hidden_states.shape[1] == HIDDEN
            and hidden_states.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
            and residual.numel() == hidden_states.shape[0] * HC * HIDDEN
            and fn.dtype == torch.float32 and tuple(fn.shape) == (MIX, HC * HIDDEN)
            # the chain this replaces: TileLang mhc_post / mhc_pre with the DeepGEMM pre-norm GEMM
            and M._use_tilelang_mhc_post() and M._use_tilelang_mhc_pre() and M._use_deep_gemm_hc_prenorm()
            and not M._use_aiter_mhc() and not M.is_dsa_prefill_cp_interleave())


def post_partials(hidden_states, residual, h_post, h_res, fn):
    """hc_post(hidden_states, residual, h_post, h_res) -> next residual [T, HC, H], plus the pre-norm GEMM partials of
    that residual against fn (gm [4, T, 24], gs [4, T]) for the next hc_pre."""
    from sglang.kernels.ops.layernorm import mhc as M

    T = hidden_states.shape[0]
    dev = hidden_states.device
    x = hidden_states.contiguous()
    res = residual.reshape(T, HC, HIDDEN).contiguous()
    post = h_post.reshape(T, HC).contiguous()
    comb = h_res.reshape(T, HC, HC).contiguous()
    gm = torch.empty(NSPLIT, T, MIX, dtype=torch.float32, device=dev)
    gs = torch.empty(NSPLIT, T, dtype=torch.float32, device=dev)
    if MODE == "1":
        out = torch.empty_like(res)
        _ext().mhc_post_prenorm(x, res, post, comb, fn.contiguous(), out, gm, gs)
    else:
        out = M.mhc_post(x, res, post.view(T, HC, 1), comb)
        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

        tf32_hc_prenorm_gemm(out.view(T, HC * HIDDEN), fn, gm, gs, NSPLIT)
    return out, gm, gs


def pre_from_partials(out, gm, gs, hc_scale, hc_base, rms_eps, hc_eps, post_mult, sinkhorn_iters, norm_weight,
                      norm_eps):
    """The rest of hc_pre (with the out norm) given the partials: -> layer_input [T, H], comb_mix [T, 16],
    post_mix [T, 4]; the engine's mhc_pre_big_fuse_with_norm_tilelang with n_splits 4."""
    from sglang.kernels.ops.layernorm import mhc as M

    T = out.shape[0]
    dev = out.device
    post_mix = torch.empty(T, HC, dtype=torch.float32, device=dev)
    comb_mix = torch.empty(T, HC * HC, dtype=torch.float32, device=dev)
    with M.use_symmetric_memory(M.get_parallel().tp_group, disabled=not M.is_allocation_symmetric()):
        layer_input = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device=dev)
    nw = norm_weight.bfloat16() if norm_weight.dtype != torch.bfloat16 else norm_weight
    if not nw.is_contiguous():
        nw = nw.contiguous()
    M.mhc_pre_big_fuse_with_norm_tilelang(
        gm, gs, hc_scale, hc_base, out.view(T, HC, HIDDEN), post_mix, comb_mix, layer_input, nw, HIDDEN, rms_eps,
        hc_eps, hc_eps, post_mult, sinkhorn_iters, norm_eps, NSPLIT, HC, MIX, False)
    return layer_input, comb_mix, post_mix


def post_pre(hidden_states, residual, h_post, h_res, fn, hc_scale, hc_base, rms_eps, hc_eps, post_mult,
             sinkhorn_iters, norm_weight, norm_eps):
    """In-layer boundary: hc_post followed by hc_pre (with the out norm) of the same layer's FFN input.
    Returns (layer_input [T, H], next_residual [T, HC*H], comb_mix [T, HC*HC], post_mix [T, HC])."""
    out, gm, gs = post_partials(hidden_states, residual, h_post, h_res, fn)
    layer_input, comb_mix, post_mix = pre_from_partials(out, gm, gs, hc_scale, hc_base, rms_eps, hc_eps, post_mult,
                                                        sinkhorn_iters, norm_weight, norm_eps)
    T = hidden_states.shape[0]
    return layer_input, out.view(T, HC * HIDDEN), comb_mix, post_mix


class PreStash:
    """Cross-layer boundary: partials computed at layer L's exit post for layer L+1's hc_pre. Used only if the
    residual layer L+1 reads is the very tensor written (same storage, size, version), else discarded. Holds no
    reference to the residual itself."""

    __slots__ = ("ptr", "numel", "rows", "version", "gm", "gs")

    def __init__(self, out, gm, gs):
        self.ptr, self.numel, self.rows, self.version = out.data_ptr(), out.numel(), out.shape[0], out._version
        self.gm, self.gs = gm, gs

    def matches(self, residual) -> bool:
        return (residual.data_ptr() == self.ptr and residual.numel() == self.numel and residual.shape[0] == self.rows
                and residual._version == self.version and residual.dtype == torch.bfloat16
                and residual.is_contiguous())
