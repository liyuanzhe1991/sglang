"""Index scores shared by the full top-k and both candidate schemes: the DeepGEMM
operands and flattened-K scores, the torch per-request scores, and the writes of
a selection back into pool slots."""

from __future__ import annotations

import itertools
from . import c1shadow
import os
from typing import TYPE_CHECKING, Generator, Iterator, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_scores import (
    can_use_candidate_scores,
    candidate_scores,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    finish_paged_indexer_topk,
    flat_selection_slots,
    fp4_index_candidate_logits,
    fp4_index_logits_decode,
    fp4_index_logits_paged,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights
from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import async_h2d

from .types import DecodeInputs, PrefillInputs, RowShard

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

# Set only while capturing the bounded K5 verification graph.
_C1_WIDTH32 = False
_C1_COMPACT = False  # Only enabled while capturing eligible filtered graphs.
_C1_L20_PAGED = False  # Only enabled while capturing eligible filtered 1M graphs.
_C1_ROWS = None
_C1_LIMIT = 32768

# TODO: use a per-forward mqa_logits_budget_bytes() budget that also
# leaves room for candidate block ids and block-selection scratch.
_DEEP_GEMM_SCORE_BUDGET_BYTES = 2 << 30
_C1_REQUESTED = os.environ.get("SGLANG_OPT_SM120_C1_DIRECT_SLOTS") == "1"
_DIRECT_C1 = False  # The isolated harness enables this only for its paired capture.
_c1_trace = None
_C1_FAST = os.environ.get("AX41_C1_FAST", "0") == "1"
_C2_PAGED = os.environ.get("AX41_C2_PAGED", "0") == "1"
_L20_PAGED_ALL = os.environ.get("AX41_L20_PAGED_ALL", "0") == "1"
_RAW_MAX_BS = int(os.environ.get("AX41_MAX_BS", "0") or "0")
_C1_MAX_BS = _RAW_MAX_BS if _RAW_MAX_BS >= 6 else 5
_C1_DIRECT_ROWS = tuple(6 * s for s in range(1, _C1_MAX_BS + 1))
_C1_WIDTH32_ROWS = tuple(6 * s for s in range(2, _C1_MAX_BS + 1))
_C1_WRITE18_ROWS = tuple(6 * s for s in range(3, _C1_MAX_BS + 1))
_TOPK_V2_FIXED_LENS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_fixed_topk_v2_plan(rows: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, rows, width)
    cached = _TOPK_V2_FIXED_LENS.get(key)
    if cached is not None:
        return cached
    lens = torch.full((rows,), width, dtype=torch.int32, device=device)
    plan = plan_topk_v2(lens)
    if not torch.cuda.is_current_stream_capturing():
        _TOPK_V2_FIXED_LENS[key] = (lens, plan)
    return lens, plan


class DeepGEMMDecodeData(msgspec.Struct, frozen=True):
    q_fp4: torch.Tensor  # [rows, 1, heads, 64] int8, packed fp4
    q_sf: torch.Tensor  # [rows, 1, heads] int32, packed ue8m0
    weights: torch.Tensor  # [rows, heads] bf16/fp32 head weights
    k_cache: torch.Tensor  # [pages, page_size, 1, 68] uint8, the layer's index-K pool

    def paged_logits_args(self, metadata, rows=slice(None)):
        """``(q, lengths, page_table, indices)`` for ``deep_gemm_fp4_paged_mqa_logits``
        over ``rows``, ``metadata.rows_per_request`` consecutive rows per request:
        one row per token with ``indices``, else grouped by request."""
        n = metadata.rows_per_request
        q_fp4, q_sf = self.q_fp4[rows], self.q_sf[rows]
        lens = metadata.compressed_seq_lens[rows]
        table = metadata.page_table[rows]
        indices = metadata.deep_gemm_indices
        if indices is not None:
            return (q_fp4, q_sf), lens, table, indices[: lens.shape[0]]
        if n > 1:
            heads = q_fp4.shape[2]
            q_fp4 = q_fp4.view(-1, n, heads, 64)
            q_sf = q_sf.view(-1, n, heads)
            lens = lens.view(-1, n)
            table = table[::n]
        return (q_fp4, q_sf), lens, table, None


class DeepGEMMPrefillData(msgspec.Struct, frozen=True):
    """The rows of one request are consecutive; a selection is a flattened-K
    column, request start plus compressed position."""

    k_slots: torch.Tensor  # [columns] index-K pool slot of each flattened-K column
    request_starts: torch.Tensor  # [rows] int32, first column of the row's request
    lens_per_request: List[int]  # compressed positions at each request's newest token
    rows_per_request: List[int]  # query rows of each request
    compress_lens: torch.Tensor  # [rows] int32, compressed positions the row sees
    q_fp4: torch.Tensor  # [rows, heads, 64] int8, packed fp4
    q_sf: torch.Tensor  # [rows, heads] int32, packed ue8m0
    weights: torch.Tensor  # [rows, heads] fp32 head weights

    @property
    def num_rows(self) -> int:
        return self.q_fp4.shape[0]

    def narrow(self, rows: slice) -> DeepGEMMPrefillData:
        """A contiguous query-row view, retaining the global flattened-K layout
        and score width. Projection stays replicated so its GEMM shape is unchanged."""
        start, stop, step = rows.indices(self.num_rows)
        if step != 1:
            raise ValueError("prefill index data requires contiguous query rows")
        request_offsets = itertools.accumulate(self.rows_per_request, initial=0)
        local_counts = [
            max(0, min(offset + count, stop) - max(offset, start))
            for offset, count in zip(request_offsets, self.rows_per_request)
        ]
        return msgspec.structs.replace(
            self,
            request_starts=self.request_starts[rows],
            rows_per_request=local_counts,
            compress_lens=self.compress_lens[rows],
            q_fp4=self.q_fp4[rows],
            q_sf=self.q_sf[rows],
            weights=self.weights[rows],
        )

    def empty_selection(self, topk: int) -> torch.Tensor:
        return self.request_starts.new_full(
            (self.num_rows, topk), -1, dtype=torch.int32
        )

    def write_page_indices(self, inputs: PrefillInputs) -> None:
        """The pool slots of the request-local ``inputs.out_raw_indices`` rows."""
        if inputs.out_page_indices is None:
            return
        flat_selection_slots(
            inputs.out_raw_indices[: self.num_rows],
            self.request_starts,
            self.k_slots,
            inputs.out_page_indices,
        )

    def write_selection(self, selected: torch.Tensor, inputs: PrefillInputs) -> None:
        """Write flattened-K columns ``selected`` into the selection buffers."""
        num_tokens, topk = selected.shape
        chosen = selected >= 0
        if inputs.out_page_indices is not None:
            inputs.out_page_indices[:num_tokens, :topk] = torch.where(
                chosen, self.k_slots[selected.clamp_min(0)], -1
            ).to(torch.int32)
        inputs.out_raw_indices[:num_tokens, :topk] = torch.where(
            chosen, selected - self.request_starts[:, None], -1
        )


def quantize_index_q(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.quantization.fp4_indexer_quant import (
        quantize_fp4_indexer_tensor,
    )

    rows, heads = q.shape[0], q.shape[1]
    q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0, 1), rne=True)
    return q_fp4.view(rows, heads, 64), q_sf.view(rows, heads)


def get_index_k_cache(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    layer_id: int,
    page_size: int,
) -> torch.Tensor:
    """The layer's index-K pool as ``[pages, page_size, 1, 68]`` uint8."""
    k_cache = token_to_kv_pool.get_index_k_with_scale_buffer(layer_id)
    assert k_cache.dim() == 2
    # fp4: 64 payload + 4 scale per slot
    return k_cache.view(k_cache.shape[0], page_size, 1, 68)


def _index_q_and_weights(
    *,
    indexer: DeepseekV41Indexer,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4 index queries ``[rows, heads, 64]`` int8 with ``[rows, heads]`` packed
    ue8m0 scales, and fp32 head weights ``[rows, heads]``."""
    rows, heads = x.shape[0], indexer.n_local_heads
    q, _ = indexer.wq_b(q_lora)
    q_fp4, q_sf, weights = index_q_rope_pack_weights(
        q.view(rows, heads, indexer.index_head_dim),
        torch.view_as_real(freqs_cis).flatten(-2),
        positions,
        indexer.head_weights_raw(x),
        indexer.head_weight_scale,
    )
    return q_fp4.view(rows, heads, 64), q_sf.view(rows, heads), weights


def get_deep_gemm_decode_data(
    inputs: DecodeInputs, token_to_kv_pool: DeepSeekV4TokenToKVPool
) -> DeepGEMMDecodeData:
    indexer = inputs.indexer
    # The kernel sums head scores locally, so the indexer heads must be replicated.
    assert indexer.n_local_heads == indexer.n_heads
    q_fp4, q_sf, weights = _index_q_and_weights(
        indexer=indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
    )
    bs = q_fp4.shape[0]
    q_fp4 = q_fp4.view(bs, 1, indexer.n_local_heads, 64)
    q_sf = q_sf.view(bs, 1, indexer.n_local_heads)

    # Index pool page (64 slots); metadata.page_table is expanded to match.
    k_cache = get_index_k_cache(
        token_to_kv_pool=token_to_kv_pool,
        layer_id=inputs.layer_id,
        page_size=inputs.paged_metadata.compressed_page_size,
    )
    return DeepGEMMDecodeData(q_fp4, q_sf, weights, k_cache)


def prefill_k_slots(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens_cpu: List[int],
    ratio: int,
) -> torch.Tensor:
    """[columns] int64 index-K pool slot of each flattened-K column: request by
    request, the compressed positions visible at its newest token."""
    device = req_pool_indices.device
    lens_per_request = [s // ratio for s in seq_lens_cpu]
    columns = sum(lens_per_request)
    starts = list(itertools.accumulate(lens_per_request, initial=0))[:-1]
    lens = async_h2d(lens_per_request, dtype=torch.int64, device=device)
    starts_dev = async_h2d(starts, dtype=torch.int64, device=device)
    request = torch.repeat_interleave(
        torch.arange(len(lens_per_request), device=device), lens, output_size=columns
    )
    position = torch.arange(columns, device=device) - starts_dev[request]
    pool_rows = req_pool_indices.to(torch.int64)[request]
    return req_to_token[pool_rows, position * ratio].to(torch.int64) // ratio


class PrefillIndexPlan(msgspec.Struct, frozen=True):
    """The batch-only part of DeepGEMMPrefillData, the same in every layer of one
    compress ratio."""

    request_starts: torch.Tensor  # [rows] int32, first column of the row's request
    lens_per_request: List[int]  # compressed positions at each request's newest token
    compress_lens: torch.Tensor  # [rows] int32, compressed positions the row sees


def prefill_index_plan(inputs: PrefillInputs) -> Optional[PrefillIndexPlan]:
    """None when the chunk has no row or no visible compressed position."""
    ratio = inputs.compress_ratio
    pos = inputs.positions
    assert (
        inputs.seq_lens_cpu is not None
        and inputs.rows_per_request is not None
        and inputs.rows_per_request_device is not None
    ), "the DeepGEMM prefill indexer needs the CPU length vectors"
    device = pos.device
    # Visible compressed positions per request; (pos + 1) // ratio bounds each row.
    lens_per_request = [s // ratio for s in inputs.seq_lens_cpu]
    columns = sum(lens_per_request)
    num_tokens = pos.shape[0]
    if columns == 0 or num_tokens == 0:
        return None
    starts = list(itertools.accumulate(lens_per_request, initial=0))[:-1]
    starts_dev = async_h2d(starts, dtype=torch.int32, device=device)
    return PrefillIndexPlan(
        request_starts=torch.repeat_interleave(
            starts_dev,
            inputs.rows_per_request_device.to(torch.int64),
            output_size=num_tokens,
        ),
        lens_per_request=lens_per_request,
        compress_lens=((pos + 1) // ratio).to(torch.int32),
    )


def get_deep_gemm_prefill_data(inputs: PrefillInputs) -> Optional[DeepGEMMPrefillData]:
    """None when the chunk has no row or no visible compressed position."""
    ratio = inputs.compress_ratio
    plans = inputs.index_plans
    if plans is not None and ratio in plans:
        plan = plans[ratio]
    else:
        plan = prefill_index_plan(inputs)
        if plans is not None:
            plans[ratio] = plan
    if plan is None:
        return None
    q_fp4, q_sf, weights = _index_q_and_weights(
        indexer=inputs.indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
    )
    return DeepGEMMPrefillData(
        k_slots=inputs.k_slots,
        request_starts=plan.request_starts,
        lens_per_request=plan.lens_per_request,
        rows_per_request=inputs.rows_per_request,
        compress_lens=plan.compress_lens,
        q_fp4=q_fp4,
        q_sf=q_sf,
        weights=weights,
    )


def score_tiles(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
) -> Generator[Tuple[slice, torch.Tensor], None, None]:
    """Score tiles whose row slices are relative to this data's query-row view."""
    yield from flat_index_logits_tiles(
        q=(data.q_fp4, data.q_sf),
        kv=kv,
        weights=data.weights,
        starts=data.request_starts,
        lengths=data.compress_lens,
        context_lengths=data.lens_per_request,
        budget_bytes=_DEEP_GEMM_SCORE_BUDGET_BYTES,
    )


def topk_ragged(
    logits: torch.Tensor,
    lens: torch.Tensor,
    *,
    out: torch.Tensor,
    offsets: torch.Tensor,
) -> None:
    """Top-k of each row's first ``lens`` columns plus ``offsets`` into ``out``,
    ``-1`` padded, unordered: DeepSelect for bf16 logits, top-k v2 for fp32."""
    if logits.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.deep_select import topk

        topk(
            logits,
            out.shape[1],
            end=lens,
            output_idx=out,
            output_idx_offset=offsets,
            idx_oob_fill_value=-1,
        )
        return
    from sglang.kernels.ops.attention.dsv4 import topk_transform_ragged_v2

    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out)


def dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
) -> None:
    """Request-local compressed positions of the data's query rows into
    ``out``, one ``out`` row per scored row, ``-1`` padded, unordered."""
    lens = data.compress_lens
    # Score columns are request-relative, so a zero offset emits request-local positions.
    zero_offsets = torch.zeros_like(lens)
    for tile, logits in score_tiles(data, kv):
        topk_ragged(logits, lens[tile], out=out[tile], offsets=zero_offsets[tile])
        # Free this tile's logits before the generator scores the next one.
        del logits


def sharded_dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
    shard: RowShard,
) -> None:
    """``dense_prefill_topk`` over this rank's share of the rows, all-gathered
    into ``out`` for every row."""
    num_rows = data.num_rows
    local = out.new_full((shard.rows_per_rank(num_rows), out.shape[1]), -1)
    dense_prefill_topk(data.narrow(shard.local_rows(num_rows)), kv, out=local)
    out.copy_(shard.gather(local, num_rows))


# ---------- torch ----------


# Arbitrary cap on one bf16 [rows, heads, lc] score chunk; transients run ~3x this.
_TORCH_SCORE_BUDGET_BYTES = 1 << 30


class RequestScores(msgspec.Struct, frozen=True):
    lc: int  # compressed positions visible at its newest row
    k: int
    columns: torch.Tensor  # arange(lc)
    tok: torch.Tensor  # [rows_b] its query rows in the chunk
    lens: torch.Tensor  # [rows_b] compressed positions each row sees
    slots: torch.Tensor  # [lc] index-K pool slot of each position


class ChunkScores(msgspec.Struct, frozen=True):
    rows: slice  # into the request's rows
    tok: torch.Tensor
    lens: torch.Tensor
    # FP32 [rows, lc] position scores or [rows, candidate_width] in block order;
    # invalid positions or candidate columns are -inf.
    scores: torch.Tensor
    candidate_only: bool = False


class DecodeScores(msgspec.Struct, frozen=True):
    bs: int
    lmax: int
    lens: torch.Tensor  # [bs]
    slots: Optional[torch.Tensor]  # [bs, lmax] unless C1 uses the request table
    scores: torch.Tensor  # [bs, lmax] or [bs, 2048 * 8] in source block order
    req_to_token: Optional[torch.Tensor] = None
    compact: bool = False  # lmax is always the original logical capacity.


def prefill_requests(
    *,
    inputs: PrefillInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> Iterator[tuple[RequestScores, Iterator[ChunkScores]]]:
    """Requests with nothing visible yet are skipped."""
    pool = token_to_kv_pool
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    req, pos = inputs.req_rows, inputs.positions
    if req is None:
        # CP query rows are rank-local and remain grouped by request.
        assert inputs.rows_per_request is not None
        repeats = inputs.rows_per_request_device
        if repeats is None:
            repeats = async_h2d(
                inputs.rows_per_request, dtype=torch.int32, device=pos.device
            )
        req = torch.repeat_interleave(
            inputs.req_pool_indices, repeats, output_size=pos.numel()
        )
    assert inputs.seq_lens_cpu is not None
    # First flattened-K column of each request row, as inputs.k_slots lays them out.
    k_starts = dict(
        zip(
            inputs.req_pool_indices.tolist(),
            itertools.accumulate((s // ratio for s in inputs.seq_lens_cpu), initial=0),
        )
    )
    inputs.reset_outputs()
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    # A compressed position is visible once the query has passed its last token.
    compress_lens = (pos + 1) // ratio
    topk = indexer.index_topk
    for r in torch.unique_consecutive(req).tolist():
        tok = (req == r).nonzero().squeeze(1)
        lens = compress_lens[tok]
        lc = int(lens.max().item())
        if lc == 0:
            continue
        j = torch.arange(lc, device=pos.device)
        slots = inputs.k_slots[k_starts[r] : k_starts[r] + lc]
        # Dequantize only this request's visible K rows; the table is pool-sized.
        index_k = pool.get_low_ratio_index_k_dequant(inputs.layer_id, slots)
        # Keep BF16 GEMM output rows aligned for Hopper tensor-core kernels.
        # Pad K once per request; padded positions never enter selection.
        if index_k.is_cuda and index_k.dtype == torch.bfloat16 and lc >= 1024:
            score_width = (lc + 63) // 64 * 64
            if score_width != lc:
                index_k = torch.nn.functional.pad(index_k, (0, 0, 0, score_width - lc))
        request = RequestScores(
            lc=lc, k=min(topk, lc), columns=j, tok=tok, lens=lens, slots=slots
        )
        yield (
            request,
            _score_chunks(
                indexer=indexer,
                q=q,
                weights=weights,
                index_k=index_k,
                request=request,
                candidate_blocks=candidate_blocks,
                candidate_block_size=candidate_block_size,
            ),
        )


def _score_chunks(
    *,
    indexer: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    request: RequestScores,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> Iterator[ChunkScores]:
    lc, j = request.lc, request.columns
    candidate_width = (
        candidate_blocks.shape[1] * candidate_block_size
        if candidate_blocks is not None
        else 0
    )
    candidate_only = can_use_candidate_scores(q, index_k, weights, candidate_width, lc)
    score_width = candidate_width if candidate_only else index_k.shape[0]
    # Chunk rows so the [rows, heads, score_width] BF16 scores stay under budget.
    rows_per_chunk = max(1, _TORCH_SCORE_BUDGET_BYTES // (q.shape[1] * score_width * 2))
    for start in range(0, request.tok.numel(), rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        tok_c, lens_c = request.tok[rows], request.lens[rows]
        if candidate_only:
            s = candidate_scores(
                q[tok_c],
                index_k,
                weights[tok_c],
                candidate_blocks[tok_c],
                lens_c,
                candidate_block_size,
            )
        else:
            s = indexer.scores(q[tok_c], index_k, weights[tok_c])[:, :lc]
            s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
        yield ChunkScores(
            rows=rows, tok=tok_c, lens=lens_c, scores=s, candidate_only=candidate_only
        )


def write_prefill(
    inputs: PrefillInputs,
    request: RequestScores,
    chunk: ChunkScores,
    idx: torch.Tensor,
) -> None:
    k, lc = request.k, request.lc
    idx = idx.sort(dim=-1).values
    reach = idx < chunk.lens[:, None]
    if inputs.out_page_indices is not None:
        inputs.out_page_indices[chunk.tok, :k] = torch.where(
            reach, request.slots[idx.clamp_max(lc - 1)], -1
        ).to(torch.int32)
    inputs.out_raw_indices[chunk.tok, :k] = torch.where(reach, idx, -1).to(torch.int32)


class PagedDecodeScores(msgspec.Struct, frozen=True):
    """Paged decode scores with graph-stable capacity ``lmax``.

    Only positions below each device-side ``lens`` are initialized. Top-k
    consumers must respect those lengths. With ``has_candidate_mask``, masked
    positions have -inf scores and must be discarded during selection writeback.
    """

    bs: int
    lmax: int
    lens: torch.Tensor
    scores: torch.Tensor
    req: torch.Tensor
    req_to_token: torch.Tensor
    ratio: int
    plan: Optional[torch.Tensor]  # None when the caller skips the top-k v2 plan
    has_candidate_mask: bool
    build_decode_mask: bool = True


def decode_scores(
    *,
    inputs: DecodeInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    candidate_mask: Optional[torch.Tensor] = None,
    compute_topk_plan: bool = True,
    candidate_blocks: Optional[torch.Tensor] = None,
) -> Optional[DecodeScores | PagedDecodeScores]:
    """None when there is no row, or nothing visible yet."""
    pool = token_to_kv_pool
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    req, pos = inputs.req_rows, inputs.positions
    paged = get_platform().is_sm90
    bs = req.shape[0]
    assert pos.shape[0] == bs, (
        f"decode expects one token per request, {pos.shape=} {bs=}"
    )
    if bs == 0:
        inputs.reset_outputs()
        return None
    lens = (pos + 1) // ratio
    metadata = inputs.paged_metadata
    # V4 reserves the replay bound in metadata; visibility stays on device.
    # A capture-time length read would both synchronize and truncate replay.
    lmax = min(metadata.max_compressed_seq_len, req_to_token.shape[1] // ratio)
    if lmax == 0:
        inputs.reset_outputs()
        return None
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    if paged:
        lens = lens.to(torch.int32)
        # Prepare the device-side plan before scoring, away from its top-k consumer.
        plan = plan_topk_v2(lens) if compute_topk_plan else None
        scores = fp4_index_logits_paged(
            q,
            weights,
            req,
            req_to_token,
            lens,
            table,
            table.shape[1] // 68,
            lmax,
            ratio,
            candidate_mask,
        )
        return PagedDecodeScores(
            bs=bs,
            lmax=lmax,
            lens=lens,
            scores=scores,
            req=req,
            req_to_token=req_to_token,
            ratio=ratio,
            plan=plan,
            has_candidate_mask=candidate_mask is not None,
        )
    inputs.reset_outputs()
    if (
        _DIRECT_C1 and get_platform().is_sm120 and inputs.is_verify
        and ratio == 1 and metadata.rows_per_request == 6
        and (_C1_ROWS is None or bs == _C1_ROWS) and bs in _C1_DIRECT_ROWS
        and candidate_mask is None and req_to_token.stride(1) == 1
    ):
        # Keep the full request table and page metadata for all other users.
        if _C1_WIDTH32 and (_C1_ROWS is None or bs == _C1_ROWS) and bs in _C1_WIDTH32_ROWS and (
            indexer.is_candidate_source or indexer.uses_candidates
        ):
            lmax = min(lmax, _C1_LIMIT)
        if (
            _C1_COMPACT and candidate_blocks is not None and not c1shadow.enabled
            and inputs.layer_id in (24, 28, 32, 36) and indexer.uses_candidates
            and candidate_blocks.shape == (bs, 2048)
        ):
            scores = fp4_index_candidate_logits(
                q, weights, req_to_token, lens, table, req, candidate_blocks, lmax
            )
            if _c1_trace is not None and torch.cuda.is_current_stream_capturing():
                _c1_trace.append([inputs.layer_id, bs, scores.shape[1], 6, "direct_compact"])
            return DecodeScores(
                bs=bs, lmax=lmax, lens=lens, slots=None, scores=scores,
                req_to_token=req_to_token, compact=True,
            )
        if (
            _C1_L20_PAGED
            and not c1shadow.enabled
            and inputs.layer_id == 20
            and indexer.is_candidate_source
            and (lmax > _C1_LIMIT or _L20_PAGED_ALL)
        ):
            lens_i32 = lens.to(torch.int32)
            plan = plan_topk_v2(lens_i32) if compute_topk_plan else None
            scores = fp4_index_logits_paged(
                q,
                weights,
                req,
                req_to_token,
                lens_i32,
                table,
                table.shape[1] // 68,
                lmax,
                ratio,
                None,
            )
            if _c1_trace is not None and torch.cuda.is_current_stream_capturing():
                _c1_trace.append(
                    [inputs.layer_id, bs, lmax, metadata.rows_per_request, "direct_paged"]
                )
            return PagedDecodeScores(
                bs=bs,
                lmax=lmax,
                lens=lens_i32,
                scores=scores,
                req=req,
                req_to_token=req_to_token,
                ratio=ratio,
                plan=plan,
                has_candidate_mask=False,
                build_decode_mask=False,
            )
        scores = fp4_index_logits_decode(
            q, weights, req_to_token, lens, table, table.shape[1] // 68,
            req=req, lmax=lmax,
        )
        if c1shadow.enabled:
            c1shadow.score(inputs, q, weights, table, req_to_token, lens, scores)
        if _c1_trace is not None and torch.cuda.is_current_stream_capturing():
            _c1_trace.append([inputs.layer_id, bs, lmax, metadata.rows_per_request, "direct"])
        return DecodeScores(
            bs=bs, lmax=lmax, lens=lens, slots=None, scores=scores, req_to_token=req_to_token
        )
    if (
        _C2_PAGED
        and get_platform().is_sm120
        and inputs.is_verify
        and ratio == 2
        and candidate_mask is None
        and req_to_token.stride(1) == 1
        and not c1shadow.enabled
    ):
        lens_i32 = lens.to(torch.int32)
        plan = plan_topk_v2(lens_i32) if compute_topk_plan else None
        scores = fp4_index_logits_paged(
            q,
            weights,
            req,
            req_to_token,
            lens_i32,
            table,
            table.shape[1] // 68,
            lmax,
            ratio,
            None,
        )
        return PagedDecodeScores(
            bs=bs,
            lmax=lmax,
            lens=lens_i32,
            scores=scores,
            req=req,
            req_to_token=req_to_token,
            ratio=ratio,
            plan=plan,
            has_candidate_mask=False,
            build_decode_mask=False,
        )
    j = torch.arange(lmax, device=pos.device)
    valid = j[None, :] < lens[:, None]
    slots = req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
    slots = slots.masked_fill(~valid, 0)
    scores = fp4_index_logits_decode(
        q, weights, slots, lens, table, table.shape[1] // 68
    )
    if _c1_trace is not None and torch.cuda.is_current_stream_capturing():
        _c1_trace.append([inputs.layer_id, bs, lmax, metadata.rows_per_request, "original"])
    return DecodeScores(bs=bs, lmax=lmax, lens=lens, slots=slots, scores=scores)


def select_decode(
    inputs: DecodeInputs, d: DecodeScores | PagedDecodeScores, topk: int
) -> None:
    k = min(topk, d.lmax)
    if isinstance(d, PagedDecodeScores):
        assert d.plan is not None, "paged select_decode needs the top-k v2 plan"
        idx = torch.empty((d.bs, k), dtype=torch.int32, device=d.scores.device)
        topk_transform_paged_v2(d.scores, d.lens, None, idx, 1, d.plan)
        finish_paged_indexer_topk(
            idx,
            d.scores,
            d.lens,
            d.req,
            d.req_to_token,
            inputs.out_page_indices,
            None,
            d.ratio,
            d.has_candidate_mask,
        )
        if (
            _c1_write_trace is not None
            and torch.cuda.is_current_stream_capturing()
            and _C1_WRITE18
            and _C1_WIDTH32
            and d.bs in _C1_WRITE18_ROWS
            and inputs.layer_id == 20
        ):
            _c1_write_trace.append([inputs.layer_id, d.bs, "direct"])
    else:
        write_decode(inputs, d, d.scores.topk(k, dim=-1, sorted=False).indices)


_C1_WRITE = os.environ.get("AX41_C1_WRITE") == "1"
_C1_WRITE18 = False  # Enabled during bounded 18-row capture (AX41_C1_WRITE18=1 or AX41_C1_WRITE=1).
_c1_write_trace = None


def _try_c1_compact_topk_v2(inputs, d, *, blocks, block_size):
    """Bitwise-exact topk_v2 + Triton sorted writeback for compact C1 consumer layers (L24/28/32/36).
    Works for BOTH 32K narrow graphs and 1M mixed/long graphs (rows in 6/12/18)."""
    if not (
        _C1_FAST
        and d.compact
        and d.slots is None
        and not c1shadow.enabled
        and inputs.is_verify
        and inputs.compress_ratio == 1
        and inputs.indexer.index_topk == 512
        and inputs.layer_id in (24, 28, 32, 36)
        and block_size == 8
        and blocks is not None
        and blocks.shape == (d.bs, 2048)
        and blocks.stride(1) == 1
        and blocks.dtype == torch.int32
        and d.scores.is_cuda
        and get_platform().is_sm120
        and d.scores.dtype == torch.float32
        and d.scores.shape == (d.bs, 16384)
        and d.scores.stride(1) == 1
        and d.req_to_token is not None
        and d.req_to_token.ndim == 2
        and d.req_to_token.dtype == torch.int32
        and d.req_to_token.stride(1) == 1
        and inputs.out_page_indices.shape == (d.bs, 512)
        and inputs.out_page_indices.dtype == torch.int32
    ):
        return False

    from sglang.kernels.ops.attention.dsv4 import c1_write

    lens_16k, plan_16k = _get_fixed_topk_v2_plan(d.bs, 16384, d.scores.device)
    idx_v2 = torch.empty((d.bs, 512), dtype=torch.int32, device=d.scores.device)
    topk_transform_paged_v2(d.scores, lens_16k, None, idx_v2, 1, plan_16k)
    c1_write.write_topk_v2(
        idx_v2,
        d.scores,
        blocks,
        d.lens,
        inputs.req_rows,
        d.req_to_token,
        inputs.out_page_indices,
        sentinel=d.lmax,
    )
    if _c1_write_trace is not None and torch.cuda.is_current_stream_capturing() and _C1_WRITE18 and _C1_WIDTH32 and d.bs in _C1_WRITE18_ROWS:
        _c1_write_trace.append([inputs.layer_id, d.bs, "map"])
    return True


def _try_c1_write(inputs, d, idx=None, *, blocks=None, block_size=None):
    """Only the existing direct, bounded K5 capture may select this path."""
    rows = d.bs
    enabled = (rows == 12 and _C1_WRITE) or (rows in _C1_WRITE18_ROWS and _C1_WRITE18)
    if not (
        enabled
        and (_C1_ROWS is None or rows == _C1_ROWS)
        and _C1_WIDTH32
        and _DIRECT_C1
        and d.slots is None
    ):
        return False
    req, table, out = inputs.req_rows, d.req_to_token, inputs.out_page_indices
    expected_cols = 16384 if (d.compact and blocks is not None) else 32768
    if not (
        d.lmax == 32768
        and inputs.is_verify
        and inputs.compress_ratio == 1
        and inputs.paged_metadata.rows_per_request == 6
        and inputs.indexer.index_topk == 512
        and d.scores.is_cuda
        and get_platform().is_sm120
        and d.scores.dtype == torch.float32
        and d.scores.shape == (rows, expected_cols)
        and d.scores.stride(1) == 1
        and table is not None
        and table.ndim == 2
        and table.shape[1] >= 32768
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and req.shape == d.lens.shape == (rows,)
        and req.dtype in (torch.int32, torch.int64)
        and d.lens.dtype in (torch.int32, torch.int64)
        and out.shape == (rows, 512)
        and out.dtype == torch.int32
        and all(t.device == d.scores.device for t in (req, table, out, d.lens))
    ):
        return False

    from sglang.kernels.ops.attention.dsv4 import c1_write

    values = None
    if blocks is not None:
        if not (
            inputs.indexer.uses_candidates
            and (
                rows not in _C1_WRITE18_ROWS
                or (
                    inputs.layer_id in (24, 28, 32, 36)
                    and not inputs.indexer.is_candidate_source
                )
            )
            and block_size == 8
            and blocks.shape == (rows, 2048)
            and blocks.stride(1) == 1
            and blocks.dtype == torch.int32
            and blocks.device == d.scores.device
        ):
            return False
        candidates = (
            d.scores if d.compact else c1_write.gather(d.scores, blocks, d.lens)
        )
        values, idx = candidates.topk(512, dim=-1, sorted=False)
    elif not (
        not d.compact
        and (
            rows not in _C1_WRITE18_ROWS
            or (
                inputs.layer_id == 20
                and inputs.indexer.is_candidate_source
                and not inputs.indexer.uses_candidates
            )
        )
        and idx is not None
        and idx.shape == (rows, 512)
        and idx.dtype == torch.int64
        and idx.device == d.scores.device
    ):
        return False

    audit = c1shadow.enabled
    raw, ordered = c1_write.write(
        idx, values, blocks, d.lens, req, table, out, audit=audit
    )
    if _c1_write_trace is not None and torch.cuda.is_current_stream_capturing():
        _c1_write_trace.append([inputs.layer_id, rows, "direct" if blocks is None else "map"])
    if audit:
        if rows in _C1_WRITE18_ROWS:
            # Compare the pages actually produced by the timed specialization.
            out.fill_(-1)
            c1_write.write(idx, values, blocks, d.lens, req, table, out, audit=False)
        c1shadow.indices(inputs, raw, ordered)
    return True


def write_decode(inputs: DecodeInputs, d: DecodeScores, idx: torch.Tensor) -> None:
    if _try_c1_write(inputs, d, idx):
        return
    k = idx.shape[1]
    raw_idx = idx
    idx = idx.sort(dim=-1).values
    reach = idx < d.lens[:, None]
    columns = idx.clamp_max(d.lmax - 1)
    if d.slots is None:
        # For C1 the request table already holds physical index-K slots.
        pages = d.req_to_token[inputs.req_rows[:, None], columns]
    else:
        pages = d.slots.gather(1, columns)
    inputs.out_page_indices[: d.bs, :k] = torch.where(reach, pages, -1).to(torch.int32)
    if c1shadow.enabled and d.slots is None:
        c1shadow.indices(inputs, raw_idx, idx)
