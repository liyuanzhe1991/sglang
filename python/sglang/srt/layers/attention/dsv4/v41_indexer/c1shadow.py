"""Double-execute C1 on the same Q, weights, K pages and mask in a standalone graph."""
import os
from pathlib import Path

import torch
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer import fp4_index_logits_decode

LAYERS = (20, 24, 28, 32, 36)
C = 32768
FIELDS = (
    "min", "max", "visible", "score_diff", "mask_error", "tail_error",
    "raw_diff", "sorted_diff", "pages_diff", "blocks_diff", "mla_input_diff",
    "mla_diff", "mla_non_finite",
)
enabled = False
data = {}
copies = {}
saved = set()
pending = None


def score(i, q, w, table, req_to_token, lens, narrow):
    """Independent direct-slot reference, retaining the L20 blocks until all consumers run."""
    global pending
    layer = i.layer_id
    assert layer in LAYERS and pending is None
    if layer == 20:
        data.clear()
        copies.clear()
    pending = layer
    full_width = min(i.paged_metadata.max_compressed_seq_len, req_to_token.shape[1])
    assert narrow.shape == (12, C) and full_width == 1048843 and i.compress_ratio == 1
    assert i.indexer.index_topk == 512 and i.paged_metadata.rows_per_request == 6
    a = fp4_index_logits_decode(
        q, w, req_to_token, lens, table, table.shape[1] // 68, req=i.req_rows, lmax=full_width
    )
    if layer == 20:
        assert i.indexer.is_candidate_source
        blocks = select_candidate_block_ids(a, lens[:, None], topk_blocks=2048, block_size=8)
        assert blocks.shape == (12, 2048)
        copies["blocks_full"] = blocks
        logical = a.topk(512, dim=-1, sorted=False).indices
    else:
        assert i.indexer.uses_candidates
        idx = topk_among_blocks(a, lens, copies["blocks_full"], 512, block_size=8)
        logical = idx.masked_fill(idx < 0, full_width)
    order = logical.sort(dim=-1).values
    full_pages = torch.where(
        order < lens[:, None], req_to_token[i.req_rows[:, None], order.clamp_max(full_width-1)], -1
    ).to(torch.int32)
    valid = torch.arange(C, device=lens.device)[None, :] < lens[:, None]
    copies[f"L{layer}_lens"] = lens.clone()
    copies[f"L{layer}_logical_full"] = logical
    copies[f"L{layer}_pages_full"] = full_pages
    data[layer] = dict(
        min=lens.min(), max=lens.max(), visible=lens.sum(),
        score_diff=(a[:, :C].view(torch.int32) != narrow.view(torch.int32)).sum(),
        mask_error=(torch.where(valid, ~torch.isfinite(narrow), ~torch.isneginf(narrow))).sum(),
        tail_error=(~torch.isneginf(a[:, C:])).sum(),
        blocks_diff=lens.new_zeros(()),
    )


def indices(i, logical, ordered):
    layer = i.layer_id
    assert pending == layer
    ref = copies[f"L{layer}_logical_full"]
    pages = i.out_page_indices[:12, :512]
    copies[f"L{layer}_logical"] = logical.clone()
    copies[f"L{layer}_pages"] = pages.clone()
    data[layer].update(
        raw_diff=(logical != ref).sum(),
        sorted_diff=(ordered != ref.sort(-1).values).sum(),
        pages_diff=(pages != copies[f"L{layer}_pages_full"]).sum(),
    )


def publish(blocks):
    assert pending == 20
    data[20]["blocks_diff"] = (blocks != copies["blocks_full"]).sum()
    copies["blocks"] = blocks.clone()


def attention(args, out, decode):
    """Replay the five selected BF16 sparse attention calls with full-width physical slots."""
    global pending
    layer = pending
    if layer is None:
        return
    ids = args[8]
    assert ids is not None and ids.numel() == 12*512
    assert out.dtype == torch.bfloat16 and out.numel() == 12*64*512
    other = copies[f"L{layer}_pages_full"].view_as(ids)
    ref = decode(*args[:8], other, args[9], native_swa=True)[0]
    data[layer].update(
        mla_input_diff=(ids.reshape(12,512) != copies[f"L{layer}_pages"]).sum(),
        mla_diff=(out.view(torch.int16) != ref.view(torch.int16)).sum(),
        mla_non_finite=(~torch.isfinite(out)).sum(),
    )
    pending = None


def check_capture():
    assert pending is None and tuple(data) == LAYERS
    assert all(set(d) == set(FIELDS) for d in data.values())


def readback(state, rank):
    # Only called for arm 08. No counter reads in measured replays.
    counts = torch.stack([data[l][k].long() for l in LAYERS for k in FIELDS])
    values = counts.reshape(len(LAYERS), len(FIELDS)).cpu().tolist()
    state['c1_checks'] = [dict(zip(FIELDS, row)) for row in values]
    uid = state["rids"][0][:8]
    failed = any(row[1] > state['c1_bound'] or any(row[3:]) for row in values)
    if uid not in saved or failed:
        import numpy as np
        p = Path(os.environ["LOG_DIR"])/f"slots_{uid}_{rank}_{state['step']}.npz"
        np.savez(p, **{k:v.cpu().numpy() for k,v in copies.items()})
        saved.add(uid)
    if failed:
        raise RuntimeError(f"C1 mismatch at {state}")
