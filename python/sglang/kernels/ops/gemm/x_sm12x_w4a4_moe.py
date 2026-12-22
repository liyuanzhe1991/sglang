"""Gated NVFP4 routed experts through FlashInfer's SM12x W4A4 CuTe DSL MoE kernel (opt-in).

SGLANG_X_MOE_SM12X_W4A4=1 routes every forward of an ``flashinfer_cutlass`` NVFP4 SwiGLU MoE
(all experts local, no all-to-all) on SM120/SM121 through
``flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_nvfp4_w4a4`` instead of the CUTLASS grouped
GEMM. That kernel reads ``w13`` with the gate rows first, so the weights are then loaded
[Gate, Up] and CUTLASS can no longer read them: the switch applies to the whole process.

The FlashInfer kernel has no SwiGLU clamp. When the model defines one, a copy of the kernel
source with the clamp inserted at its two activation sites is written to the cache directory and
loaded from there (CuTe DSL compiles from source).

The kernel is specialized per token count; token counts are padded up to a small set of buckets
with expert id -1 (dropped by the kernel's router), so only a few shapes are ever compiled.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.getenv("SGLANG_X_MOE_SM12X_W4A4", "0") == "1"

_FUSED_OLD = "                        av = (gv / (cute.exp(-gv) + F32(1.0))) * uv\n"
_ACT_OLD = (
    "                    v[j] = ((x / (cute.exp(-x) + F32(1.0))) * ru[j]).to(BF16).to(F32)\n"
)


def enabled() -> bool:
    return ENABLED


@functools.lru_cache(maxsize=None)
def _kernel_module(limit: Optional[float]):
    if limit is None:
        return importlib.import_module(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_nvfp4_w4a4"
        )
    import flashinfer

    path = os.path.join(
        os.path.dirname(flashinfer.__file__),
        "fused_moe",
        "cute_dsl",
        "blackwell_sm12x",
        "moe_nvfp4_w4a4.py",
    )
    src = open(path).read()
    if src.count(_FUSED_OLD) != 1 or src.count(_ACT_OLD) != 1:
        raise RuntimeError(
            f"SM12x W4A4 MoE source of flashinfer {flashinfer.__version__} does not have the "
            "expected SwiGLU sites; cannot insert the clamp"
        )
    lim = repr(float(limit))
    src = src.replace(
        _FUSED_OLD,
        f"                        gv = -cute.arch.fmax(-gv, F32(-{lim}))\n"
        f"                        uv = cute.arch.fmax(-cute.arch.fmax(-uv, F32(-{lim})), F32(-{lim}))\n"
        + _FUSED_OLD,
    ).replace(
        _ACT_OLD,
        f"                    x = -cute.arch.fmax(-x, F32(-{lim}))\n"
        f"                    xu = cute.arch.fmax(-cute.arch.fmax(-ru[j], F32(-{lim})), F32(-{lim}))\n"
        "                    v[j] = ((x / (cute.exp(-x) + F32(1.0))) * xu).to(BF16).to(F32)\n",
    )
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    cache = os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "sglang",
        "x_sm12x_w4a4",
    )
    os.makedirs(cache, exist_ok=True)
    name = f"x_moe_nvfp4_w4a4_clamp_{digest}"
    target = os.path.join(cache, name + ".py")
    if not os.path.exists(target):
        tmp = f"{target}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, target)
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    logger.info(
        "SM12x W4A4 MoE: flashinfer %s kernel with SwiGLU clamp %s (%s)",
        flashinfer.__version__,
        lim,
        target,
    )
    return module


def _bucket(num_tokens: int) -> int:
    for b in (64, 256, 1024):
        if num_tokens <= b:
            return b
    return (num_tokens + 1023) // 1024 * 1024


_workspaces: dict = {}
_pads: dict = {}
_scales: dict = {}


def _layer_scales(scales):
    """(w13_gs, a13_gs, w2_gs, a2_gs) from the CUTLASS scale list of one layer."""
    key = (scales[2].data_ptr(), scales[5].data_ptr())
    hit = _scales.get(key)
    if hit is None:
        a13, a2 = scales[0].to(torch.float32).reshape(-1), scales[3].to(torch.float32).reshape(-1)
        if not (bool((a13 == a13[0]).all()) and bool((a2 == a2[0]).all())):
            raise RuntimeError("SM12x W4A4 MoE needs one activation scale per layer")
        a13, a2 = a13[:1].contiguous(), a2[:1].contiguous()
        # CUTLASS alphas are input_scale * weight_global_scale; the kernel takes them apart.
        w13_gs = (scales[2].to(torch.float32).reshape(-1) * a13).contiguous()
        w2_gs = (scales[5].to(torch.float32).reshape(-1) * a2).contiguous()
        hit = (w13_gs, a13, w2_gs, a2)
        _scales[key] = hit
    return hit


@torch.no_grad()
def run(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    scales,
    limit: Optional[float],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    mod = _kernel_module(None if limit is None else float(limit))
    T, H = x.shape
    E = w13.shape[0]
    w13 = w13.view(torch.uint8).reshape(E, -1, H // 2)
    I = w13.shape[1] // 2
    w2 = w2.view(torch.uint8).reshape(E, H, I // 2)
    topk = topk_ids.shape[1]
    dev = x.device
    B = _bucket(T)
    wkey = (dev, B, H, I, E, topk)
    ws = _workspaces.get(wkey)
    if ws is None:
        logger.info("SM12x W4A4 MoE: compiling for %d rows (H=%d I=%d E=%d topk=%d)", B, H, I, E, topk)
        ws = mod.allocate_workspace(B, H, I, E, topk, True, dev)
        _workspaces[wkey] = ws
    w13_gs, a13_gs, w2_gs, a2_gs = _layer_scales(scales)
    ids = topk_ids.to(torch.int32)
    wts = topk_weights.to(torch.float32)
    if B == T and x.is_contiguous() and out is not None and out.is_contiguous():
        xb, ib, wb, ob = x, ids.contiguous(), wts.contiguous(), out
    else:
        pad = _pads.get(wkey)
        if pad is None:
            pad = (
                torch.zeros(B, H, dtype=torch.bfloat16, device=dev),
                torch.full((B, topk), -1, dtype=torch.int32, device=dev),
                torch.zeros(B, topk, dtype=torch.float32, device=dev),
                torch.empty(B, H, dtype=torch.bfloat16, device=dev),
            )
            _pads[wkey] = pad
        xb, ib, wb, ob = pad
        xb[:T].copy_(x)
        ib[:T].copy_(ids)
        wb[:T].copy_(wts)
        if T < B:
            xb[T:].zero_()
            ib[T:].fill_(-1)
            wb[T:].zero_()
    mod.run_moe_w4a4(
        xb, ib, wb, w13, scales[1], w13_gs, w2, scales[4], w2_gs, a13_gs, a2_gs, ob, ws
    )
    if ob is out:
        return out
    if out is None:
        return ob[:T].clone()
    out.copy_(ob[:T])
    return out
