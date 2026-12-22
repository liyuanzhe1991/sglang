"""Post-process the fixed SM120 C1 verify graph. TopK itself stays in PyTorch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_c1(
    Scores,
    Blocks,
    Lengths,
    Candidates,
    SCORE_ROW: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    # One entry per original candidate column. No compaction or block reordering.
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    block = tl.load(Blocks + row * BLOCK_ROW + col // 8)
    length = tl.load(Lengths + row * LENGTH_STRIDE)
    pos = block * 8 + col % 8
    valid = (block >= 0) & (block < 4096) & (pos < length)
    val = tl.load(Scores + row * SCORE_ROW + pos, valid, -float("inf"))
    tl.store(Candidates + row * 16384 + col, val)


@triton.jit
def _write_c1(
    Picks,
    Values,
    Blocks,
    Lengths,
    Requests,
    Table,
    Pages,
    Raw,
    Ordered,
    PICK_ROW: tl.constexpr,
    PICK_COL: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    PAGE_ROW: tl.constexpr,
    PAGE_COL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    length = tl.load(Lengths + row * LENGTH_STRIDE)
    req = tl.load(Requests + row * REQ_STRIDE).to(tl.int64)
    # Selected indices are bounded by the 32768-column graph. The padding
    # sentinel 32768 must also be representable, even for completely empty rows.
    idx = tl.load(Picks + row * PICK_ROW + col * PICK_COL).to(tl.int32)
    if Blocks is not None:
        block = tl.load(Blocks + row * BLOCK_ROW + idx // 8)
        val = tl.load(Values + row * 512 + col)
        idx = tl.where((val == -float("inf")) | (block < 0), 32768, block * 8 + idx % 8)
    if Raw is not None:
        tl.store(Raw + row * 512 + col, idx)
    idx = tl.sort(idx, descending=False)
    if Ordered is not None:
        tl.store(Ordered + row * 512 + col, idx)
    valid = (idx >= 0) & (idx < length) & (idx < 32768)
    page = tl.load(Table + req * TABLE_ROW + idx, valid, -1)
    tl.store(Pages + row * PAGE_ROW + col * PAGE_COL, page)


def gather(scores, blocks, lens):
    rows = scores.shape[0]
    candidates = scores.new_empty((rows, 16384))
    _gather_c1[(rows, 32)](
        scores,
        blocks,
        lens,
        candidates,
        scores.stride(0),
        blocks.stride(0),
        lens.stride(0),
        512,
        num_warps=4,
    )
    return candidates


def write(picks, values, blocks, lens, req, table, pages, *, audit=False):
    # The service's independent shadow graph compares the unsorted and sorted
    # logical IDs too. Timed graphs omit both stores and both allocations.
    raw = (
        torch.empty_like(picks, memory_format=torch.contiguous_format)
        if audit
        else None
    )
    ordered = torch.empty_like(raw) if audit else None
    _write_c1[(picks.shape[0],)](
        picks,
        values,
        blocks,
        lens,
        req,
        table,
        pages,
        raw,
        ordered,
        picks.stride(0),
        picks.stride(1),
        blocks.stride(0) if blocks is not None else 0,
        lens.stride(0),
        req.stride(0),
        table.stride(0),
        pages.stride(0),
        pages.stride(1),
        num_warps=4,
    )
    return raw, ordered
