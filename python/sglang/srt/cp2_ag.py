"""Fixed FP4 AG and startup scale validation."""

from collections import Counter
import os
from pathlib import Path
import torch
import torch.distributed as dist

def _log_root():
    raw = os.environ.get("AX41_FOLD_LOG")
    return Path(raw) if raw else None


root = _log_root()
mode = "fp4"
hits = Counter()
scales = {}


def control(rank, sent, got):
    return None


def validate_scale(moe):
    name = moe.layer_id
    if name in scales:
        return
    from sglang.srt import fold_pair
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    cp_size = parallel.attn_cp_size
    s = moe.experts.w13_input_scale_quant
    assert (
        s.numel() == 1
        and s.dtype == torch.float32
        and s.item() > 0
        and torch.isfinite(s).all()
    )
    if fold_pair.pair is not None:
        assert moe.experts.num_local_experts == 192
        group = fold_pair.pair.group
        world = 2
    else:
        group = parallel.tp_group.cpu_group
        world = cp_size
    row = dict(
        layer=name,
        scale=s.item(),
        bits=s.detach().reshape(1).view(torch.int32).item(),
        experts=moe.experts.num_local_experts,
        hash=moe.is_hash,
        route=type(moe.gate).__name__,
        shared=type(moe.shared_experts.gate_up_proj.quant_method).__name__,
    )
    other = [None] * world
    dist.all_gather_object(other, row, group=group)
    if any(r != other[0] for r in other[1:]):
        raise RuntimeError(("EP scales or layouts differ", other))
    scales[name] = row


def record(moe, local, packed, sf, ids, weights):
    from sglang.srt.runtime_context import get_parallel

    cp_size = get_parallel().attn_cp_size
    assert local.dtype == torch.bfloat16 and packed.dtype == torch.uint8
    assert (
        ids.dtype == torch.int32
        and weights.dtype == torch.float32
        and ids.shape == weights.shape
    )
    assert ids.shape == (local.shape[0] * cp_size, 6)
    assert sf.nbytes == ((local.shape[0] * cp_size + 127) // 128) * 128 * 320
    assert packed.shape == (local.shape[0], 2928)
    hits[("sf", moe.layer_id, local.shape[0], sf.nbytes)] += 1
    hits[("packed", moe.layer_id, local.shape[0], packed.shape[1])] += 1
