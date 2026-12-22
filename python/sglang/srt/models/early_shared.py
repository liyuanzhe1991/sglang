"""Activate the earlier edge only inside a selected, non-breakable CUDA graph."""
from contextvars import ContextVar

enabled = ContextVar("ax41_early_shared", default=False)


def eligible(module, x, batch, cuda, bf16, *, use_mega, external, breakable):
    if not (enabled.get() and external and not use_mega and not breakable
            and module.is_deepseek_v4 and not module.is_nextn
            and x.is_cuda and x.dtype == bf16 and x.shape == (12, 5120)
            and x.is_contiguous() and batch is not None
            and batch.forward_mode.is_target_verify()
            and module.gate.weight.dtype == bf16
            and module.gate.tiny_router_gemm_max_tokens >= 12
            and module.shared_experts is not None and cuda.is_current_stream_capturing()):
        return False
    return module.alt_stream != cuda.current_stream()
