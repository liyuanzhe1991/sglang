# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch of the next GEMM's weights while a tensor-parallel all-reduce runs.

Switch: SGLANG_X_AR_L2PF=1 (default off). Bit-identical: a prefetch only moves
bytes into L2 (``prefetch.global.L2::evict_last``); it changes no value.

At decode sizes the PCIe-IPC all-reduce is bound by the PCIe fabric and leaves
the GPU's own memory bandwidth idle for ~25-30 us per call. The model names the
weights its next GEMMs will read (``set_next``); the next all-reduce issued on
the TP group forks a side stream, issues one prefetch per 128-byte line of those
weights from a few CTAs, and joins the side stream back right after the
all-reduce, so the GEMMs after it find their weights in L2.

Knobs: SGLANG_X_AR_L2PF_CTAS (8), SGLANG_X_AR_L2PF_MAX_MB (32, per call),
SGLANG_X_AR_L2PF_MAX_ROWS (256; larger all-reduces skip it: prefill).

SGLANG_X_AR_SLABPF=1 (independent): also prefetch this rank's all-reduce
workspace slab, from SGLANG_X_AR_SLABPF_CTAS (32) CTAs, at the start of each
call. Unit test (RTX 6000D, 48 x 4096, after a 64 MB streaming kernel): 28.3 -> 20.6 us.
"""

import os
from typing import List, Optional, Sequence

import torch

ENABLED = os.environ.get("SGLANG_X_AR_L2PF", "0") == "1"
_CTAS = int(os.environ.get("SGLANG_X_AR_L2PF_CTAS", "8"))
_MAX_BYTES = int(float(os.environ.get("SGLANG_X_AR_L2PF_MAX_MB", "32")) * (1 << 20))
_MAX_ROWS = int(os.environ.get("SGLANG_X_AR_L2PF_MAX_ROWS", "256"))
# SGLANG_X_OPROJ_L2PF=1 (needs SGLANG_X_AR_L2PF=1): when an attention block's input projection
# has been issued, prefetch its o_proj weights on a side stream, so they load during the
# latency-bound recurrence / attention kernels; joined at the next all-reduce.
OPROJ_ENABLED = ENABLED and os.environ.get("SGLANG_X_OPROJ_L2PF", "0") == "1"
_OPROJ_CTAS = int(os.environ.get("SGLANG_X_OPROJ_L2PF_CTAS", "8"))
_pending: List[torch.cuda.Stream] = []
# Separate switch: prefetch the all-reduce's own workspace slab (also bit-identical).
SLAB_ENABLED = os.environ.get("SGLANG_X_AR_SLABPF", "0") == "1"
_SLAB_CTAS = int(os.environ.get("SGLANG_X_AR_SLABPF_CTAS", "32"))

_next: List[torch.Tensor] = []
_side = {}
_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _l2pf_kernel(p, nlines, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            nprog = tl.num_programs(0)
            for start in range(pid * BLOCK, nlines, nprog * BLOCK):
                line = start + tl.arange(0, BLOCK)
                ptrs = p + line.to(tl.int64) * 32
                tl.inline_asm_elementwise(
                    "prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;",
                    "=r,l",
                    [ptrs],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )

        _kernel = _l2pf_kernel
    return _kernel


def weights_of(modules: Sequence[torch.nn.Module], budget: int = 0) -> List[torch.Tensor]:
    """The tensors a decode GEMM of each module reads, in order, up to ``budget``
    bytes (default: the per-call cap). Prefers the W8A16 copy when the skinny
    kernel owns the layer, since the bf16 weight is then never read."""
    budget = budget or _MAX_BYTES
    out, used = [], 0
    for m in modules:
        if m is None:
            continue
        ts = []
        w8 = getattr(m, "skinny_w8_weight", None)
        f8 = getattr(m, "skinny_fp8_weight", None)
        if f8 is not None and not getattr(m, "skinny_fp8_dg_small", False):
            # W8A8 skinny kernel (SGLANG_X_SKINNY_FP8) owns the layer: it reads the packed FP8 copy and its
            # UE8M0 scales, never the BF16 weight (prefetching that one wastes 2x the bytes and misses).
            ts = [getattr(f8, "wq", None), getattr(f8, "wsc", None)]
            ts = [t for t in ts if isinstance(t, torch.Tensor)]
        elif w8 is not None:
            ts = [getattr(w8, "wq", None), getattr(w8, "wsc", None)]
            ts = [t for t in ts if isinstance(t, torch.Tensor)]
        else:
            for name in ("weight", "weight_scale", "weight_scale_inv"):
                t = getattr(m, name, None)
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    ts.append(t)
        for t in ts:
            nb = t.numel() * t.element_size()
            if nb < 4096 or not t.is_contiguous():
                continue
            if used + nb > budget:
                return out
            out.append(t)
            used += nb
    return out


def linear_modules(root: Optional[torch.nn.Module], skip=("experts",)) -> List[torch.nn.Module]:
    """Linear-like submodules of ``root`` in definition order (≈ execution order), skipping
    the routed experts (their weights are chosen per step) and anything under ``skip``."""
    if root is None:
        return []
    out = []
    for name, m in root.named_modules():
        if any(part in skip for part in name.split(".")):
            continue
        if getattr(m, "skinny_w8_weight", None) is not None or isinstance(getattr(m, "weight", None), torch.Tensor):
            if not list(m.children()) or getattr(m, "skinny_w8_weight", None) is not None:
                out.append(m)
    return out


def set_next(tensors: Optional[Sequence[torch.Tensor]]) -> None:
    """Weights the GEMMs after the next all-reduce will read."""
    global _next
    _next = list(tensors) if (ENABLED and tensors) else []


_sms = {}


def _num_sms(dev) -> int:
    n = _sms.get(dev)
    if n is None:
        n = _sms[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


class _RawPtr:
    """A raw device pointer Triton can take as a pointer argument."""

    __slots__ = ("ptr", "dtype")

    def __init__(self, ptr: int):
        self.ptr = ptr
        self.dtype = torch.int32

    def data_ptr(self) -> int:
        return self.ptr


def begin(inp: torch.Tensor, slab: Optional[tuple] = None, ar_blocks: int = 0):
    """Called right before the all-reduce is launched; returns a token for end().
    ``slab`` = (device pointer, bytes) of this rank's all-reduce workspace: with
    SGLANG_X_AR_SLABPF=1 it is prefetched first (the kernel's receive and poll
    lines are otherwise evicted by the weight-streaming kernels before it)."""
    global _next
    targets, _next = _next, []
    use_slab = SLAB_ENABLED and slab is not None and slab[1] > 0
    if not targets and not use_slab:
        return None
    if inp.dim() < 2 or inp.shape[0] > _MAX_ROWS:
        return None
    dev = inp.device
    side = _side.get(dev)
    if side is None:
        side = _side[dev] = torch.cuda.Stream(device=dev)
    cur = torch.cuda.current_stream(dev)
    # The all-reduce kernel holds one 1024-thread block per SM; a prefetch CTA cannot share
    # that SM, so the prefetch CTAs must fit in the SMs the all-reduce leaves free, or some
    # all-reduce blocks wait for them.
    free = _num_sms(dev) - int(ar_blocks)
    if free <= 0:
        free = 2
    w_ctas = min(_CTAS, free) if targets else 0
    s_ctas = min(_SLAB_CTAS, free - w_ctas) if use_slab else 0
    if s_ctas <= 0 and w_ctas <= 0:
        return None
    k = _get_kernel()
    used = []
    if s_ctas > 0:
        side2 = _side.get((dev, 2))
        if side2 is None:
            side2 = _side[(dev, 2)] = torch.cuda.Stream(device=dev)
        side2.wait_stream(cur)
        with torch.cuda.stream(side2):
            k[(s_ctas,)](_RawPtr(slab[0]), slab[1] // 128, BLOCK=256)
        used.append(side2)
    if w_ctas > 0:
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for t in targets:
                flat = t.view(-1).view(torch.uint8)
                nlines = flat.numel() // 128
                if nlines:
                    k[(w_ctas,)](flat[: nlines * 128].view(torch.int32), nlines, BLOCK=256)
        used.append(side)
    return used


def prefetch_async(tensors: Sequence[torch.Tensor], ctas: int = 0) -> None:
    """Prefetch now on a side stream (after the work already queued); joined by the next end()."""
    if not tensors:
        return
    dev = tensors[0].device
    side = _side.get((dev, 3))
    if side is None:
        side = _side[(dev, 3)] = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    k = _get_kernel()
    with torch.cuda.stream(side):
        for t in tensors:
            flat = t.view(-1).view(torch.uint8)
            nlines = flat.numel() // 128
            if nlines:
                k[(ctas or _OPROJ_CTAS,)](flat[: nlines * 128].view(torch.int32), nlines, BLOCK=256)
    if side not in _pending:
        _pending.append(side)


def join_pending() -> None:
    if _pending:
        cur = torch.cuda.current_stream()
        for st in _pending:
            cur.wait_stream(st)
        _pending.clear()


def install_oproj_hook(attn: torch.nn.Module) -> None:
    """Forward hooks on the attention block's linears: the first one to run (in this layer's
    forward) prefetches the o_proj weights; o_proj's own pre-hook re-arms it."""
    if not OPROJ_ENABLED or attn is None:
        return
    o = getattr(attn, "o_proj", None)
    mods = [m for m in linear_modules(attn) if m is not o]
    if o is None or not mods:
        return
    st = {"armed": True, "t": None}

    def hook(_m, _inp, _out):
        if not st["armed"]:
            return
        st["armed"] = False
        if _inp and isinstance(_inp[0], torch.Tensor) and _inp[0].dim() >= 2 and _inp[0].shape[0] > _MAX_ROWS:
            return
        if st["t"] is None:
            st["t"] = weights_of([o])
        prefetch_async(st["t"])

    def rearm(_m, _inp):
        st["armed"] = True

    for m in mods:
        m.register_forward_hook(hook)
    o.register_forward_pre_hook(rearm)


def end(token) -> None:
    join_pending()
    if token:
        cur = torch.cuda.current_stream()
        for st in token:
            cur.wait_stream(st)
