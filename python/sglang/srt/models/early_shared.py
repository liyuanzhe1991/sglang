"""Activate the earlier edge only inside a selected, non-breakable CUDA graph."""
import os
from contextvars import ContextVar

enabled = ContextVar("ax41_early_shared", default=False)
allow_draft = ContextVar("ax41_early_shared_draft", default=False)

_RAW_MAX_BS = int(os.environ.get("AX41_MAX_BS", "0") or "0")
_MAX_BS = _RAW_MAX_BS if _RAW_MAX_BS >= 6 else 5
_DRAFT_SHAPES = tuple((5 * s, 5120) for s in range(2, _MAX_BS + 1))
_TARGET_SHAPES = tuple((6 * s, 5120) for s in range(2, _MAX_BS + 1))


def eligible(module, x, batch, cuda, bf16, *, use_mega, external, breakable):
    if not (enabled.get() and external and not use_mega and not breakable
            and module.is_deepseek_v4
            and x.is_cuda and x.dtype == bf16
            and x.is_contiguous() and batch is not None
            and batch.forward_mode.is_target_verify()
            and module.gate.weight.dtype == bf16
            and module.shared_experts is not None and cuda.is_current_stream_capturing()):
        return False
    if module.is_nextn:
        if not (allow_draft.get() and x.shape in _DRAFT_SHAPES):
            return False
    else:
        if x.shape not in _TARGET_SHAPES:
            return False
        if x.shape[0] == 12 and module.gate.tiny_router_gemm_max_tokens < 12:
            return False
    return module.alt_stream != cuda.current_stream()
