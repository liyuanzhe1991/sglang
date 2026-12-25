"""T21: Layer-calibrated NVFP4/resmx dense projections (wq_b / wo_b) for target & draft models.

Explicitly gated via environment variables (all default OFF -> zero overhead/memory when disabled):
  - AX41_D_WQB_NVFP4: "0" (off) | "resmx" | "w"  (target wq_b, default skips 4 most-sensitive layers)
  - AX41_D_WOB_NVFP4: "0" (off) | "resmx" | "w"  (target wo_b, default skips 8 most-sensitive layers)
  - AX41_D_WQB_SKIP:  comma-separated layer ids to keep in MXFP8 (default "16,32,34,36"; "none" = all 40L)
  - AX41_D_WOB_SKIP:  comma-separated layer ids to keep in MXFP8 (default "16,17,18,22,23,27,31,37"; "none" = all 40L)
  - AX41_D_PROJ_MIN_ROWS: minimum decode rows to activate NVFP4 (default 6 -> covers BS=1/2/3 M=6,12,18; set 18 for BS=3 only)
  - AX41_DRAFT_PROJ_NVFP4: "0" (off) | "resmx" | "w" (draft 3-layer wq_b + wo_b for M in {5, 10, 15})

Notes on Mxfp8SwizzledInput compatibility:
  - Target wq_b receives BF16 q_lora (when _normalize_q_lora is told to skip rmsnorm_mxfp8 for active NVFP4 layers)
    and target wo_b receives BF16 o (when use_flashinfer_mxfp8_wo_b is False or fuse_mxfp8_quant=False for active NVFP4 layers).
  - Outside decode CUDA graph capture/replay (e.g. prefill / large M > 18), falls back cleanly to original MXFP8 forward.
"""
from __future__ import annotations

import ctypes as C
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Dict, Set, Tuple

import torch

logger = logging.getLogger(__name__)

_DEFAULT_WQB_SKIP = "16,32,34,36"
_DEFAULT_WOB_SKIP = "16,17,18,22,23,27,31,37"

_DIMS = {"wq_b": (32768, 1280), "wo_b": (5120, 8192)}
_SHARED_DIMS = {"gate_up_proj": (4608, 5120), "down_proj": (5120, 2304)}
_ALLOWED_MODES = ("", "0", "off", "false", "resmx", "w", "wa")

_lib = None
_lib_has_fast_add = False
_lib_has_wave4 = False
_lib_has_shared_clamp = False
_SCRATCH_CACHE: Dict[Tuple[int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_target_active_layers: Dict[str, Set[int]] = {"wq_b": set(), "wo_b": set()}
_draft_active_layers: Dict[str, Set[int]] = {"wq_b": set(), "wo_b": set()}
_shared_active_layers: Set[int] = set()
_installed_target = False
_installed_draft = False
_installed_shared = False


def wave4_fused_enabled() -> bool:
    return os.environ.get("AX41_WAVE4_FUSE", "0") == "1"


def shared_f3_clamp_enabled() -> bool:
    return os.environ.get("AX41_SHARED_F3_CLAMP", "0") == "1"


def wave4_mhc_resmx_enabled() -> bool:
    return os.environ.get("AX41_WAVE4_MHC_RESMX", "0") == "1"


def d_proj_v8_enabled() -> bool:
    return os.environ.get("AX41_D_PROJ_V8", "0") == "1"


def shared_v8_enabled() -> bool:
    return os.environ.get("AX41_SHARED_V8", "0") == "1"


def select_d_proj_backend_v8(q, m_2x: int) -> str | None:
    """T64 v8 M-aware NVFP4 backend selector for dense projections (wo_b / wq_b).

    When AX41_D_PROJ_V8=1:
      - At 2*M > 64 (resmx M >= 36, BS6/BS7/BS8), FlashInfer sm12x cute-dsl falls back to
        independent_tma (tm=128, tk=256: 43.7-43.9us on wo_b vs b12x 33.9-34.3us, -9.8us/L!).
        Switching to b12x saves -0.31ms/step across 32 wo_b NVFP4 layers with cos >= 0.999999.
      - At 2*M <= 64 (M <= 30), keeps default q.select_backend() (cute-dsl 28.9-29.7us on wo_b,
        b12x 29.8us on wq_b).
    """
    if not d_proj_v8_enabled():
        return None
    if m_2x > 64:
        return "b12x"
    return None


def select_shared_backend_v8(base_backend: str, m: int, m_2x: int) -> str:
    """T64 v8 M-aware NVFP4 backend selector for SharedExpert (gate_up + down).

    When AX41_SHARED_V8=1:
      - Under 4-SM concurrency (with U375 MegaMoE grid=304) and on 156 SMs at M>=36:
        b12x beats cute-dsl for M >= 24 (-44us/L at M=24, -87us/L at M=30, -115us/L at M=36,
        -120us/L at M=42 on 4 SMs; -11us/L at M>=36 on 156 SMs), while cute-dsl wins at M <= 18
        on 4 SMs (231.6us vs 298.7us).
      - Optional AX41_SHARED_V8_B12X_MIN_M (default 24) controls the M threshold (set 36 for
        8-SM / unconstrained-SM preference where b12x wins strictly at 2*M > 64).
    """
    if not shared_v8_enabled():
        return base_backend
    min_m = int(os.environ.get("AX41_SHARED_V8_B12X_MIN_M", "24"))
    if m >= min_m or m_2x > 64:
        return "b12x"
    return base_backend


class Resmx2MOutput:
    """Deferred 2M resmx GEMM output [2*M, N] bf16 awaiting fused downstream consumer (0 bit diffs)."""

    __slots__ = ("y2m", "m")

    def __init__(self, y2m: torch.Tensor, m: int):
        self.y2m = y2m
        self.m = m

    @property
    def shape(self):
        return (self.m, self.y2m.shape[1])

    @property
    def dtype(self):
        return self.y2m.dtype

    @property
    def device(self):
        return self.y2m.device

    def materialize(self) -> torch.Tensor:
        return _resmx_add(self.y2m, self.m)


class RoutedSharedResmx:
    """Deferred (routed [M, 5120], shared_2m [2*M, 5120]) awaiting fused mHC post+combine+norm."""

    __slots__ = ("routed", "shared_2m", "m")

    def __init__(self, routed: torch.Tensor, shared_2m: torch.Tensor, m: int):
        self.routed = routed
        self.shared_2m = shared_2m
        self.m = m

    @property
    def shape(self):
        return self.routed.shape

    @property
    def dtype(self):
        return self.routed.dtype

    @property
    def device(self):
        return self.routed.device

    def materialize(self) -> torch.Tensor:
        if self.m > 0:
            s = _resmx_add(self.shared_2m, self.m)
            return s.add_(self.routed)
        return self.shared_2m.add_(self.routed)


def _parse_mode(env_name: str) -> str:
    raw = os.environ.get(env_name, "0").strip().lower()
    if raw not in _ALLOWED_MODES:
        raise ValueError(f"Unsupported {env_name}={raw!r}; expected 0|resmx|w|wa")
    return "" if raw in ("", "0", "off", "false") else raw


def _parse_skip(env_name: str, default_csv: str, num_layers: int = 40) -> Set[int]:
    raw = os.environ.get(env_name, default_csv).strip().lower()
    if raw in ("", "none", "off"):
        return set()
    out: Set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            for idx in range(int(a), int(b) + 1):
                if 0 <= idx < num_layers:
                    out.add(idx)
        else:
            idx = int(tok)
            if 0 <= idx < num_layers:
                out.add(idx)
    return out


def wqb_mode() -> str:
    return _parse_mode("AX41_D_WQB_NVFP4")


def wob_mode() -> str:
    return _parse_mode("AX41_D_WOB_NVFP4")


def draft_proj_mode() -> str:
    return _parse_mode("AX41_DRAFT_PROJ_NVFP4")


def shared_mode() -> str:
    return _parse_mode("AX41_D_SHARED_NVFP4")


def shared_enabled() -> bool:
    return bool(shared_mode())


def min_target_rows() -> int:
    return int(os.environ.get("AX41_D_PROJ_MIN_ROWS", "6"))


def target_enabled() -> bool:
    return bool(wqb_mode() or wob_mode())


def draft_enabled() -> bool:
    return bool(draft_proj_mode())


def is_target_layer_nvfp4(layer_id: int, proj: str) -> bool:
    return layer_id in _target_active_layers.get(proj, ())


def is_draft_layer_nvfp4(layer_id: int, proj: str) -> bool:
    return layer_id in _draft_active_layers.get(proj, ())


def _load_lib():
    global _lib, _lib_has_fast_add, _lib_has_wave4, _lib_has_shared_clamp
    if _lib is not None:
        return _lib
    so_path = os.environ.get("AX41_PROJ_FLEX_SO", "")
    if not so_path:
        cand = Path(__file__).with_name("proj_flex.so")
        if cand.is_file():
            so_path = str(cand)
        else:
            cand2 = Path(os.environ.get("LOG_DIR", "/tmp")) / "proj_flex.so"
            so_path = str(cand2)
    if not Path(so_path).is_file():
        raise FileNotFoundError(
            f"proj_flex.so not found at {so_path}; compile proj_flex.cu or set AX41_PROJ_FLEX_SO"
        )
    lib = C.CDLL(so_path)
    lib.proj_pack_flex.argtypes = [C.c_void_p] * 4 + [C.c_int] * 3 + [C.c_void_p]
    _lib_has_fast_add = hasattr(lib, "proj_resmx_add_inplace")
    if _lib_has_fast_add:
        lib.proj_resmx_add_inplace.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    _lib_has_wave4 = (
        hasattr(lib, "proj_fused_resmx_q_norm_rope")
        and hasattr(lib, "proj_fused_qnorm_resmx_pack_1280")
        and hasattr(lib, "proj_fused_shared_resmx_swiglu_pack_2304")
    )
    if _lib_has_wave4:
        lib.proj_fused_resmx_q_norm_rope.argtypes = [C.c_void_p] * 4 + [C.c_int] * 5 + [C.c_float, C.c_void_p]
        lib.proj_fused_qnorm_resmx_pack_1280.argtypes = [C.c_void_p] * 6 + [C.c_int, C.c_int, C.c_float, C.c_int, C.c_void_p]
        lib.proj_fused_shared_resmx_swiglu_pack_2304.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_void_p]
    _lib_has_shared_clamp = hasattr(lib, "proj_fused_shared_resmx_swiglu_clamp_pack_2304")
    if _lib_has_shared_clamp:
        lib.proj_fused_shared_resmx_swiglu_clamp_pack_2304.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_float, C.c_void_p]
    _lib = lib
    return lib


def fused_qnorm_resmx_pack_1280(
    q_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    q_lin,
    write_bf16: bool,
) -> Tuple[torch.Tensor | None, Tuple[torch.Tensor, torch.Tensor]]:
    """Wave 4 F2: Fused RMSNorm(1280) + resmx_pack(mode=3, K=1280), 0 bit diffs."""
    lib = _load_lib()
    m = q_raw.shape[0]
    payload, scales = _get_resmx_scratch(q_raw.device, m, 1280)
    y_bf16 = torch.empty((m, 1280), dtype=torch.bfloat16, device=q_raw.device) if write_bf16 else None
    rc = lib.proj_fused_qnorm_resmx_pack_1280(
        q_raw.data_ptr(),
        norm_weight.data_ptr(),
        q_lin.a_mul.data_ptr(),
        y_bf16.data_ptr() if write_bf16 else 0,
        payload.data_ptr(),
        scales.data_ptr(),
        m,
        q_raw.stride(0),
        float(eps),
        1 if write_bf16 else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"proj_fused_qnorm_resmx_pack_1280 failed with CUDA error {rc}")
    return y_bf16, (payload, scales)


def fused_resmx_q_norm_rope(
    q_2m: torch.Tensor,
    q_out: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    apply_norm: bool,
    eps: float,
) -> torch.Tensor:
    """Wave 4 F1: Fused resmx_add([2M, H*512]) + optional per-head RMSNorm + RoPE(64), 0 bit diffs."""
    lib = _load_lib()
    m = q_out.shape[0]
    h = q_out.shape[1]
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    pos_i64 = 1 if positions.dtype == torch.int64 else 0
    rc = lib.proj_fused_resmx_q_norm_rope(
        q_2m.data_ptr(),
        q_out.data_ptr(),
        freqs_real.data_ptr(),
        positions.data_ptr(),
        pos_i64,
        m,
        h,
        q_out.stride(0),
        1 if apply_norm else 0,
        float(eps),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"proj_fused_resmx_q_norm_rope failed with CUDA error {rc}")
    return q_out


def fused_shared_resmx_forward(
    x: torch.Tensor,
    q_gu,
    q_dn,
    backend: str,
    defer_down_add: bool = False,
    swiglu_limit: float | None = None,
):
    """Wave 4 F3 (+ T54 clamp + T64 v8 M-aware backend): gate_up(resmx 2M) -> fused(resmx_add + silu_and_mul[_clamp] + resmx_pack 2304) -> down_proj(resmx 2M)."""
    lib = _load_lib()
    m = x.shape[0]
    eff_backend = select_shared_backend_v8(backend, m, 2 * m)
    a_gu, s_gu = _pack_flex(x.contiguous(), q_gu.a_mul, 2)
    y_gu_2m = q_gu._gemm(a_gu, s_gu, q_gu.weight, q_gu.scales, backend=eff_backend)
    a_dn, s_dn = _get_resmx_scratch(x.device, m, 2304)
    if swiglu_limit is not None:
        rc = lib.proj_fused_shared_resmx_swiglu_clamp_pack_2304(
            y_gu_2m.data_ptr(),
            q_dn.a_mul.data_ptr(),
            a_dn.data_ptr(),
            s_dn.data_ptr(),
            m,
            float(swiglu_limit),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"proj_fused_shared_resmx_swiglu_clamp_pack_2304 failed with CUDA error {rc}")
    else:
        rc = lib.proj_fused_shared_resmx_swiglu_pack_2304(
            y_gu_2m.data_ptr(),
            q_dn.a_mul.data_ptr(),
            a_dn.data_ptr(),
            s_dn.data_ptr(),
            m,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"proj_fused_shared_resmx_swiglu_pack_2304 failed with CUDA error {rc}")
    y_dn_2m = q_dn._gemm(a_dn, s_dn, q_dn.weight, q_dn.scales, backend=eff_backend)
    if defer_down_add:
        return Resmx2MOutput(y_dn_2m, m)
    return _resmx_add(y_dn_2m, m)


def _proj_flex_fast_enabled() -> bool:
    return os.environ.get("AX41_PROJ_FLEX_FAST", "0") == "1"


def _get_resmx_scratch(device: torch.device, m: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_id, m, k)
    cached = _SCRATCH_CACHE.get(key)
    if cached is not None:
        return cached
    out_m = 2 * m
    pad_m = ((out_m + 127) // 128) * 128
    # Never cache a CUDA-graph-pool-private allocation across different graph captures!
    if torch.cuda.is_current_stream_capturing():
        payload = torch.empty((out_m, k // 2), dtype=torch.uint8, device=device)
        scales = torch.zeros((pad_m, k // 16), dtype=torch.float8_e4m3fn, device=device)
        return payload, scales
    payload = torch.empty((out_m, k // 2), dtype=torch.uint8, device=device)
    # Zeroed once; split_rows_nopad writes only valid [0..2*m-1] rows and never touches padding.
    scales = torch.zeros((pad_m, k // 16), dtype=torch.float8_e4m3fn, device=device)
    _SCRATCH_CACHE[key] = (payload, scales)
    return payload, scales


def _pack_flex(x: torch.Tensor, mul: torch.Tensor, mode: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lib = _load_lib()
    m, k = x.shape
    if mode == 2 and _proj_flex_fast_enabled() and m <= 128 and (m * k) % 256 == 0:
        payload, scales = _get_resmx_scratch(x.device, m, k)
        rc = lib.proj_pack_flex(
            x.data_ptr(),
            mul.data_ptr(),
            payload.data_ptr(),
            scales.data_ptr(),
            m,
            k,
            3,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"proj_pack_flex(mode=3) failed with CUDA error {rc} (m={m}, k={k})")
        return payload, scales
    out_m = m * (2 if mode == 2 else 1)
    payload = x.new_empty((out_m, k // 2), dtype=torch.uint8)
    pad_m = ((out_m + 127) // 128) * 128
    scales = x.new_empty((pad_m, k // 16), dtype=torch.float8_e4m3fn)
    rc = lib.proj_pack_flex(
        x.data_ptr(),
        mul.data_ptr(),
        payload.data_ptr(),
        scales.data_ptr(),
        m,
        k,
        mode,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"proj_pack_flex failed with CUDA error {rc} (m={m}, k={k}, mode={mode})")
    return payload, scales


def _resmx_add(y: torch.Tensor, m: int) -> torch.Tensor:
    if _proj_flex_fast_enabled() and _lib_has_fast_add and y.is_contiguous() and y.dtype == torch.bfloat16:
        mn = m * y.shape[1]
        if (mn & 7) == 0:
            rc = _load_lib().proj_resmx_add_inplace(
                y.data_ptr(), mn, torch.cuda.current_stream().cuda_stream
            )
            if rc:
                raise RuntimeError(f"proj_resmx_add_inplace failed with CUDA error {rc}")
            return y[:m]
    return y[:m] + y[m:]


def _apply_nvfp4(x: torch.Tensor, q, method: str) -> torch.Tensor:
    if method == "w":
        return q(x)
    mode = 2 if method == "resmx" else 1
    m = x.shape[0]
    a, s = _pack_flex(x, q.a_mul, mode)
    bk = select_d_proj_backend_v8(q, a.shape[0])
    y = q._gemm(a, s, q.weight, q.scales, backend=bk)
    return _resmx_add(y, m) if mode == 2 else y


def _prepare_weight(module, name: str, amax: float):
    from sglang.srt.models import dp4linear

    n, k = _DIMS[name]
    assert module.weight.dtype == torch.float8_e4m3fn and tuple(module.weight.shape) == (n, k), (
        name,
        module.weight.dtype,
        tuple(module.weight.shape),
    )
    w_bf16 = dp4linear.unpack_weight(module)
    orig = dp4linear.Nvfp4Linear.prepare(w_bf16, amax)
    w_q, s_q = _pack_flex(w_bf16, orig.w_mul, 0)
    del w_bf16
    return replace(orig, weight=w_q, scales=s_q.view_as(orig.scales))


def _load_expected_amax(name: str) -> Dict[str, dict]:
    fname = name.replace("_", "") + "_expected.json"
    p = Path(__file__).with_name(fname)
    if not p.is_file():
        env_dir = os.environ.get("AX41_PROJ_CALIB_DIR", "")
        if env_dir:
            p = Path(env_dir) / fname
    return json.loads(p.read_bytes())


def _wrap_linear(module, q, method: str, valid_rows: Tuple[int, ...], is_target: bool, layer_id: int, name: str):
    original = module.forward
    assert module.bias is None

    def forward(x, *args, **kwargs):
        if (
            torch.is_tensor(x)
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] in valid_rows
            and not args
            and not kwargs.get("skip_all_reduce", False)
            and kwargs.get("output_tensor") is None
        ):
            return _apply_nvfp4(x.contiguous(), q, method), None
        return original(x, *args, **kwargs)

    module.forward = forward
    module._t21_nvfp4_method = method
    module._t21_nvfp4_layer = layer_id
    module._t21_nvfp4_name = name
    module._t21_nvfp4_q = q
    module._t21_nvfp4_valid_rows = valid_rows


def _wrap_shared_mlp(mlp_mod, q_gu, q_dn, method: str, backend: str, valid_rows: Tuple[int, ...]):
    """Wave 4 F3: wrap DeepseekV2MLP.forward for fused shared-expert resmx + swiglu + pack."""
    orig_mlp_fwd = mlp_mod.forward

    def forward(x, forward_batch=None, gemm_output_zero_allocator=None, gateup_pre_quant=None):
        lim = getattr(mlp_mod, "swiglu_limit", None)
        lim_ok = (lim is None) or (shared_f3_clamp_enabled() and _load_lib() is not None and _lib_has_shared_clamp)
        if (
            wave4_fused_enabled()
            and method == "resmx"
            and gateup_pre_quant is None
            and lim_ok
            and torch.is_tensor(x)
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] in valid_rows
            and _proj_flex_fast_enabled()
        ):
            return fused_shared_resmx_forward(
                x,
                q_gu,
                q_dn,
                backend,
                defer_down_add=wave4_mhc_resmx_enabled(),
                swiglu_limit=float(lim) if lim is not None else None,
            )
        return orig_mlp_fwd(
            x,
            forward_batch=forward_batch,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            gateup_pre_quant=gateup_pre_quant,
        )

    mlp_mod.forward = forward


@torch.no_grad()
def install_target(model, emit_fn=None) -> dict:
    """Install calibrated per-layer NVFP4/resmx hooks on target wq_b and/or wo_b."""
    global _installed_target
    if _installed_target or not target_enabled():
        return {}
    _installed_target = True

    modes = {"wq_b": wqb_mode(), "wo_b": wob_mode()}
    skips = {
        "wq_b": _parse_skip("AX41_D_WQB_SKIP", _DEFAULT_WQB_SKIP, len(model.model.layers)),
        "wo_b": _parse_skip("AX41_D_WOB_SKIP", _DEFAULT_WOB_SKIP, len(model.model.layers)),
    }
    min_r = min_target_rows()
    _raw_max_bs = int(os.environ.get("AX41_MAX_BS", "0") or "0")
    _max_bs = _raw_max_bs if _raw_max_bs >= 3 else (5 if os.environ.get("AX41_BS5_ENABLE", "0") == "1" else (4 if os.environ.get("AX41_BS4_ENABLE", "0") == "1" else 3))
    all_target_rows = tuple(6 * i for i in range(1, _max_bs + 1))
    valid_rows = tuple(r for r in all_target_rows if r >= min_r)
    assert valid_rows, f"Invalid AX41_D_PROJ_MIN_ROWS={min_r}"

    summary = {"valid_rows": list(valid_rows), "wq_b": [], "wo_b": [], "backends": {}}
    total_bytes = 0
    for name in ("wq_b", "wo_b"):
        mode = modes[name]
        if not mode:
            continue
        calib = _load_expected_amax(name)
        skip_set = skips[name]
        n, k = _DIMS[name]
        warmed = False
        for i, layer in enumerate(model.model.layers):
            if i in skip_set:
                continue
            attn = layer.self_attn
            assert attn.attn_tp_size == 1
            mod = getattr(attn, name)
            amax = float(calib[str(i)]["amax"])
            q = _prepare_weight(mod, name, amax)
            total_bytes += q.weight.nbytes + q.scales.nbytes
            if not warmed:
                summary["backends"][name] = q.select_backend()
                for r in valid_rows:
                    dummy = torch.ones((r, k), device=q.weight.device, dtype=torch.bfloat16)
                    y = _apply_nvfp4(dummy, q, mode)
                    assert y.shape == (r, n) and torch.isfinite(y).all().item()
                warmed = True
            _wrap_linear(mod, q, mode, valid_rows, True, i, name)
            _target_active_layers[name].add(i)
            summary[name].append(i)
            # Ensure cached use_flashinfer_mxfp8_wo_b reflects BF16 input requirement on wo_b
            if name == "wo_b":
                attn.__dict__["use_flashinfer_mxfp8_wo_b"] = False
                mod._t21_needs_bf16 = True
            elif name == "wq_b":
                mod._t21_needs_bf16 = True
    summary["total_mib"] = round(total_bytes / (1024 * 1024), 2)
    summary["modes"] = modes
    summary["skips"] = {k: sorted(v) for k, v in skips.items()}
    if emit_fn is not None:
        emit_fn("t21_target_proj", **summary)
    logger.info(
        "T21 target dense NVFP4 installed: wq_b=%s(%dL, backend=%s) wo_b=%s(%dL, backend=%s) rows=%s extra=%.1fMiB",
        modes["wq_b"] or "off",
        len(summary["wq_b"]),
        summary["backends"].get("wq_b", "off"),
        modes["wo_b"] or "off",
        len(summary["wo_b"]),
        summary["backends"].get("wo_b", "off"),
        valid_rows,
        summary["total_mib"],
    )
    return summary


@torch.no_grad()
def install_draft(draft_model, emit_fn=None) -> dict:
    """Install NVFP4/resmx hooks on DSpark 3-layer draft wq_b and wo_b."""
    global _installed_draft
    mode = draft_proj_mode()
    if _installed_draft or not mode:
        return {}
    _installed_draft = True

    _raw_max_bs = int(os.environ.get("AX41_MAX_BS", "0") or "0")
    _max_bs = _raw_max_bs if _raw_max_bs >= 3 else (5 if os.environ.get("AX41_BS5_ENABLE", "0") == "1" else (4 if os.environ.get("AX41_BS4_ENABLE", "0") == "1" else 3))
    valid_rows = tuple(5 * i for i in range(1, _max_bs + 1))
    # Conservative amax bounds for draft 3-layer activations (no saturation)
    default_amax = {"wq_b": 24.0, "wo_b": 4.0}
    summary = {"mode": mode, "valid_rows": list(valid_rows), "stages": len(draft_model.stages), "backends": {}}
    total_bytes = 0
    for name in ("wq_b", "wo_b"):
        n, k = _DIMS[name]
        warmed = False
        for i, stage in enumerate(draft_model.stages):
            attn = stage.self_attn
            assert attn.attn_tp_size == 1
            mod = getattr(attn, name)
            q = _prepare_weight(mod, name, default_amax[name])
            total_bytes += q.weight.nbytes + q.scales.nbytes
            if not warmed:
                summary["backends"][name] = q.select_backend()
                for r in valid_rows:
                    dummy = torch.ones((r, k), device=q.weight.device, dtype=torch.bfloat16)
                    y = _apply_nvfp4(dummy, q, mode)
                    assert y.shape == (r, n) and torch.isfinite(y).all().item()
                warmed = True
            _wrap_linear(mod, q, mode, valid_rows, False, i, name)
            _draft_active_layers[name].add(i)
            if name == "wo_b":
                attn.__dict__["use_flashinfer_mxfp8_wo_b"] = False
                mod._t21_needs_bf16 = True
            elif name == "wq_b":
                mod._t21_needs_bf16 = True
    summary["total_mib"] = round(total_bytes / (1024 * 1024), 2)
    if emit_fn is not None:
        emit_fn("t21_draft_proj", **summary)
    logger.info(
        "T21 draft dense NVFP4 installed: mode=%s stages=%d wq_b backend=%s wo_b backend=%s rows=%s extra=%.1fMiB",
        mode,
        len(draft_model.stages),
        summary["backends"].get("wq_b", "off"),
        summary["backends"].get("wo_b", "off"),
        valid_rows,
        summary["total_mib"],
    )
    return summary


def _prepare_shared_weight(module, expected_shape: Tuple[int, int], amax: float, mode: str):
    from sglang.srt.models import dp4linear

    n, k = expected_shape
    assert module.weight.dtype == torch.float8_e4m3fn and tuple(module.weight.shape) == (n, k), (
        expected_shape,
        module.weight.dtype,
        tuple(module.weight.shape),
    )
    w_bf16 = dp4linear.unpack_weight(module)
    orig = dp4linear.Nvfp4Linear.prepare(w_bf16, amax)
    if mode in ("resmx", "wa"):
        w_q, s_q = _pack_flex(w_bf16, orig.w_mul, 0)
        q = replace(orig, weight=w_q, scales=s_q.view_as(orig.scales))
    else:
        q = orig
    del w_bf16
    return q


def _apply_nvfp4_backend(x: torch.Tensor, q, method: str, backend: str) -> torch.Tensor:
    if method == "w":
        from sglang.srt.models import dp4linear
        a, s = dp4linear.pack(x, q.a_mul)
        eff_bk = select_shared_backend_v8(backend, x.shape[0], a.shape[0])
        return q._gemm(a, s, q.weight, q.scales, backend=eff_bk)
    mode = 2 if method == "resmx" else 1
    m = x.shape[0]
    a, s = _pack_flex(x, q.a_mul, mode)
    eff_bk = select_shared_backend_v8(backend, m, a.shape[0])
    y = q._gemm(a, s, q.weight, q.scales, backend=eff_bk)
    return _resmx_add(y, m) if mode == 2 else y


def _wrap_shared_linear(module, q, method: str, backend: str, valid_rows: Tuple[int, ...], layer_id: int, name: str):
    original = module.forward
    assert module.bias is None

    def forward(x, *args, **kwargs):
        if (
            torch.is_tensor(x)
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] in valid_rows
            and not args
            and not kwargs.get("skip_all_reduce", False)
            and kwargs.get("output_tensor") is None
        ):
            return _apply_nvfp4_backend(x.contiguous(), q, method, backend), None
        return original(x, *args, **kwargs)

    module.forward = forward
    module._t32_shared_nvfp4_method = method
    module._t32_shared_nvfp4_layer = layer_id
    module._t32_shared_nvfp4_name = name


@torch.no_grad()
def install_target_shared(model, emit_fn=None) -> dict:
    """T32: Install optional Target Shared Expert NVFP4 cute-dsl hooks (default OFF: AX41_D_SHARED_NVFP4=0)."""
    global _installed_shared
    mode = shared_mode()
    if _installed_shared or not mode:
        return {}
    _installed_shared = True

    skip_set = _parse_skip("AX41_D_SHARED_SKIP", "none", len(model.model.layers))
    min_r = int(os.environ.get("AX41_D_SHARED_MIN_ROWS", "6"))
    _raw_max_bs = int(os.environ.get("AX41_MAX_BS", "0") or "0")
    _max_bs = _raw_max_bs if _raw_max_bs >= 3 else (5 if os.environ.get("AX41_BS5_ENABLE", "0") == "1" else (4 if os.environ.get("AX41_BS4_ENABLE", "0") == "1" else 3))
    all_target_rows = tuple(6 * i for i in range(1, _max_bs + 1))
    valid_rows = tuple(r for r in all_target_rows if r >= min_r)
    assert valid_rows, f"Invalid AX41_D_SHARED_MIN_ROWS={min_r}"

    amax_in = float(os.environ.get("AX41_D_SHARED_AMAX_IN", "24.0"))
    amax_mid = float(os.environ.get("AX41_D_SHARED_AMAX_MID", "12.0"))
    backend = os.environ.get("AX41_D_SHARED_BACKEND", "cute-dsl")

    summary = {
        "mode": mode,
        "backend": backend,
        "valid_rows": list(valid_rows),
        "amax_in": amax_in,
        "amax_mid": amax_mid,
        "layers": [],
        "skips": sorted(skip_set),
    }
    total_bytes = 0
    warmed = False
    for i, layer in enumerate(model.model.layers):
        if i in skip_set:
            continue
        se = getattr(getattr(layer, "mlp", None), "shared_experts", None)
        if se is None:
            continue
        q_gu = _prepare_shared_weight(se.gate_up_proj, _SHARED_DIMS["gate_up_proj"], amax_in, mode)
        q_dn = _prepare_shared_weight(se.down_proj, _SHARED_DIMS["down_proj"], amax_mid, mode)
        total_bytes += q_gu.weight.nbytes + q_gu.scales.nbytes + q_dn.weight.nbytes + q_dn.scales.nbytes
        if not warmed:
            for r in valid_rows:
                d_in = torch.ones((r, 5120), device=q_gu.weight.device, dtype=torch.bfloat16)
                y_gu = _apply_nvfp4_backend(d_in, q_gu, mode, backend)
                assert y_gu.shape == (r, 4608) and torch.isfinite(y_gu).all().item()
                d_mid = torch.ones((r, 2304), device=q_dn.weight.device, dtype=torch.bfloat16)
                y_dn = _apply_nvfp4_backend(d_mid, q_dn, mode, backend)
                assert y_dn.shape == (r, 5120) and torch.isfinite(y_dn).all().item()
            warmed = True
        _wrap_shared_linear(se.gate_up_proj, q_gu, mode, backend, valid_rows, i, "gate_up_proj")
        _wrap_shared_linear(se.down_proj, q_dn, mode, backend, valid_rows, i, "down_proj")
        _wrap_shared_mlp(se, q_gu, q_dn, mode, backend, valid_rows)
        _shared_active_layers.add(i)
        summary["layers"].append(i)

    summary["total_mib"] = round(total_bytes / (1024 * 1024), 2)
    if emit_fn is not None:
        emit_fn("t32_target_shared", **summary)
    logger.info(
        "T32 target shared experts NVFP4 installed: mode=%s backend=%s layers=%d rows=%s extra=%.1fMiB",
        mode,
        backend,
        len(summary["layers"]),
        valid_rows,
        summary["total_mib"],
    )
    return summary
