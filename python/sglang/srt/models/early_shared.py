"""Activate the earlier edge only inside a selected, non-breakable CUDA graph."""
from contextvars import ContextVar

enabled = ContextVar("ax41_early_shared", default=False)
allow_draft = ContextVar("ax41_early_shared_draft", default=False)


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
        if not (allow_draft.get() and x.shape in ((10, 5120), (15, 5120), (20, 5120), (25, 5120))):
            return False
    else:
        if x.shape not in ((12, 5120), (18, 5120), (24, 5120), (30, 5120)):
            return False
        if x.shape[0] == 12 and module.gate.tiny_router_gemm_max_tokens < 12:
            return False
    return module.alt_stream != cuda.current_stream()
