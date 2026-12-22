"""The candidate scheme carried by dense block ids: a source publishes the ids of
its best blocks, a consumer takes its top-k among them."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax8_varlen,
    amax_topk_blocks,
    candidate_block_mask,
    candidate_row_lens,
    candidate_topk,
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import (
    CANDIDATE_BLOCK_SIZE,
    sort_candidate_blocks,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    FLAT_LOGITS_WIDTH_ALIGN,
    use_prefill_sm120_sparse_indexer,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    topk_transform_ragged_v2,
    topk_transform_sparse,
)
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table

from .scoring import (
    DeepGEMMPrefillData,
    PagedDecodeScores,
    _try_c1_compact_topk_v2,
    _try_c1_write,
    decode_scores,
    get_deep_gemm_prefill_data,
    get_index_k_cache,
    prefill_requests,
    score_tiles,
    select_decode,
    topk_ragged,
    write_decode,
    write_prefill,
)
from .types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
    get_tail_row_indices,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

logger = logging.getLogger(__name__)
_DEFAULT_SM120_PREFILL_SPARSE_MAX_ROWS = 16384
_LOGGED_SM120_PREFILL_SPARSE_CONFIG = False


def sm120_prefill_sparse_max_rows() -> int:
    raw = os.environ.get("SGLANG_SM120_PREFILL_SPARSE_MAX_ROWS")
    if raw is None or not raw.strip():
        return _DEFAULT_SM120_PREFILL_SPARSE_MAX_ROWS
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_SM120_PREFILL_SPARSE_MAX_ROWS


def _log_sm120_prefill_sparse_config(max_rows: int) -> None:
    global _LOGGED_SM120_PREFILL_SPARSE_CONFIG
    if _LOGGED_SM120_PREFILL_SPARSE_CONFIG:
        return
    is_rank0 = (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_rank0:
        logger.info(
            "Configured SM120 prefill M-thresholded sparse indexer (max_rows=%d)",
            max_rows,
        )
    _LOGGED_SM120_PREFILL_SPARSE_CONFIG = True


class BlockIds(CandidateMetadata, msgspec.Struct):
    # [rows, n] int32 block ids of each query row, unordered, -1 padded; n is the
    # largest kept count of the batch, at most topk_blocks
    blocks: torch.Tensor
    # prefill: query rows of each request in row order, for the late-layer tail
    rows_per_request: Optional[List[int]] = None
    # Hopper decode materializes this once at the source and reuses it in consumers.
    decode_mask: Optional[torch.Tensor] = None
    # SM120 CP prefill caches sorted blocks / phys_blocks / valid_lens across consumer layers.
    sparse_sorted_blocks: Optional[torch.Tensor] = None
    sparse_phys_blocks: Optional[torch.Tensor] = None
    sparse_valid_lens: Optional[torch.Tensor] = None

    def tail(self, rows_per_request: List[int]) -> BlockIds:
        assert self.rows_per_request is not None, "prefill block ids missing"
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        return BlockIds(blocks=self.blocks[rows], rows_per_request=rows_per_request)


class DenseBlocksBackend:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        candidate_topk_blocks: int,
        candidate_block_size: int,
        use_deep_gemm_prefill: bool,
    ) -> None:
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.topk_blocks = candidate_topk_blocks
        self.block_size = candidate_block_size
        self.use_deep_gemm_prefill = use_deep_gemm_prefill
        if use_deep_gemm_prefill and use_prefill_sm120_sparse_indexer():
            from sglang.kernels.ops.attention.dsv4.sm120_sparse_mqa import (
                warmup_sm120_sparse_mqa,
            )

            warmup_sm120_sparse_mqa(req_to_token.device)
            _log_sm120_prefill_sparse_config(sm120_prefill_sparse_max_rows())

    def publish_prefill(self, inputs: PrefillInputs):
        if self.use_deep_gemm_prefill:
            return self._deep_gemm_publish_prefill(inputs)
        return self._torch_publish_prefill(inputs)

    def consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        if self.use_deep_gemm_prefill:
            self._deep_gemm_consume_prefill(inputs, published)
        else:
            self._torch_consume_prefill(inputs, published)

    def publish_decode(self, inputs: DecodeInputs):
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
        )
        if d is None:
            return None
        if isinstance(d, PagedDecodeScores):
            assert self.block_size == 8
            nblocks = ((d.lens + 7) // 8).to(torch.int32)
            blocks = amax_topk_blocks(
                d.scores, d.lens, nblocks, self.topk_blocks
            )
            published = BlockIds(
                blocks=blocks,
                decode_mask=(
                    candidate_block_mask(blocks, d.lmax, self.block_size)
                    if d.build_decode_mask
                    else None
                ),
            )
        else:
            published = BlockIds(
                blocks=select_candidate_block_ids(
                    d.scores,
                    d.lens[:, None],
                    topk_blocks=self.topk_blocks,
                    block_size=self.block_size,
                )
            )
        select_decode(inputs, d, inputs.indexer.index_topk)
        from . import c1shadow
        if c1shadow.enabled:
            c1shadow.publish(published.blocks)
        return published

    def consume_decode(
        self,
        inputs: DecodeInputs,
        published: Optional[BlockIds],
    ) -> None:
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidate_mask=published.decode_mask if published is not None else None,
            candidate_blocks=(
                published.blocks
                if published is not None
                and self.block_size == 8
                and self.topk_blocks == 2048
                else None
            ),
        )
        if d is None:
            return
        assert published is not None and published.blocks.shape[0] == d.bs
        if isinstance(d, PagedDecodeScores):
            assert published.decode_mask is not None
            select_decode(inputs, d, inputs.indexer.index_topk)
            return
        if _try_c1_compact_topk_v2(inputs, d, blocks=published.blocks, block_size=self.block_size):
            return
        if _try_c1_write(inputs, d, blocks=published.blocks, block_size=self.block_size):
            return
        k = min(inputs.indexer.index_topk, d.lmax)
        if d.compact:
            idx = candidate_topk(d.scores, published.blocks, k, self.block_size)
        else:
            idx = topk_among_blocks(
                d.scores, d.lens, published.blocks, k, block_size=self.block_size
            )
        write_decode(inputs, d, idx.masked_fill(idx < 0, d.lmax))

    # ---------- DeepGEMM: flattened-K scores ----------

    def _deep_gemm_publish_prefill(self, inputs: PrefillInputs):
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return None
        selected, blocks = _publish_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            topk_blocks=self.topk_blocks,
            block_size=self.block_size,
        )
        data.write_selection(selected, inputs)
        return BlockIds(blocks=blocks, rows_per_request=data.rows_per_request)

    def _deep_gemm_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert published is not None
        use_sparse = use_prefill_sm120_sparse_indexer()
        sparse_max_rows = sm120_prefill_sparse_max_rows() if use_sparse else 0
        if use_sparse:
            _log_sm120_prefill_sparse_config(sparse_max_rows)
        if (
            use_sparse
            and data.num_rows <= sparse_max_rows
            and self.block_size == CANDIDATE_BLOCK_SIZE
            and published.blocks.shape[1] > 0
            and max(data.lens_per_request, default=0)
            > published.blocks.shape[1] * CANDIDATE_BLOCK_SIZE
            and inputs.kv_page_table is not None
            and inputs.kv_page_table.shape[0] >= data.num_rows
        ):
            from sglang.kernels.ops.attention.dsv4.sm120_sparse_mqa import (
                sm120_fp4_sparse_mqa,
            )

            index_page_size = self.token_to_kv_pool.get_index_k_page_size(
                inputs.compress_ratio
            )
            if (
                published.sparse_phys_blocks is None
                or published.sparse_sorted_blocks is None
                or published.sparse_valid_lens is None
                or published.sparse_phys_blocks.shape[0] != data.num_rows
            ):
                index_page_table = expand_index_page_table(
                    inputs.kv_page_table[: data.num_rows],
                    full_page_size=self.token_to_kv_pool.page_size,
                    compress_ratio=inputs.compress_ratio,
                    index_page_size=index_page_size,
                ).contiguous()
                sorted_blocks = published.blocks[: data.num_rows].clone().contiguous()
                _, valid_lens = candidate_row_lens(
                    data.compress_lens, sorted_blocks.shape[1]
                )
                phys_blocks = sort_candidate_blocks(
                    sorted_blocks,
                    data.compress_lens,
                    index_page_table,
                    index_page_size,
                )
                published.sparse_sorted_blocks = sorted_blocks
                published.sparse_phys_blocks = phys_blocks
                published.sparse_valid_lens = valid_lens
            k_cache = get_index_k_cache(
                token_to_kv_pool=self.token_to_kv_pool,
                layer_id=inputs.layer_id,
                page_size=index_page_size,
            )
            logits = sm120_fp4_sparse_mqa(
                data.q_fp4,
                data.q_sf,
                k_cache,
                data.weights,
                published.sparse_phys_blocks,
                published.sparse_valid_lens,
                page_size=index_page_size,
            )
            topk_transform_sparse(
                logits,
                published.sparse_valid_lens,
                published.sparse_sorted_blocks,
                inputs.out_raw_indices[: data.num_rows],
            )
            data.write_page_indices(inputs)
            return
        selected = _consume_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            blocks=published.blocks,
            block_size=self.block_size,
        )
        data.write_selection(selected, inputs)

    # ---------- torch: per-request scores ----------

    def _torch_publish_prefill(self, inputs: PrefillInputs):
        picked = []  # (query rows, their block ids) per scored chunk
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        ):
            for chunk in chunks:
                picked.append(
                    (
                        chunk.tok,
                        select_candidate_block_ids(
                            chunk.scores,
                            chunk.lens[:, None],
                            topk_blocks=self.topk_blocks,
                            block_size=self.block_size,
                        ),
                    )
                )
                idx = chunk.scores.topk(request.k, dim=-1, sorted=False).indices
                write_prefill(inputs, request, chunk, idx)
        width = max((ids.shape[1] for _, ids in picked), default=0)
        blocks = torch.full(
            (inputs.positions.shape[0], width),
            -1,
            dtype=torch.int32,
            device=inputs.positions.device,
        )
        for rows, ids in picked:
            blocks[rows, : ids.shape[1]] = ids
        return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)

    def _torch_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        assert published is not None
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            candidate_blocks=published.blocks,
            candidate_block_size=self.block_size,
        ):
            for chunk in chunks:
                if chunk.candidate_only:
                    idx = candidate_topk(
                        chunk.scores,
                        published.blocks[chunk.tok],
                        request.k,
                        self.block_size,
                    )
                else:
                    idx = topk_among_blocks(
                        chunk.scores,
                        chunk.lens,
                        published.blocks[chunk.tok],
                        request.k,
                        block_size=self.block_size,
                    )
                write_prefill(
                    inputs, request, chunk, idx.masked_fill(idx < 0, request.lc)
                )


def _publish_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    topk_blocks: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    selected = data.empty_selection(topk)
    width = min(topk_blocks, -(-max(data.lens_per_request, default=0) // block_size))
    blocks = torch.full(
        (data.num_rows, width), -1, dtype=torch.int32, device=selected.device
    )
    for tile, logits in score_tiles(data, kv):
        _publish_tile_blocks(
            data=data,
            tile=tile,
            logits=logits,
            blocks=blocks[tile],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        topk_ragged(
            logits,
            data.compress_lens[tile],
            out=selected[tile],
            offsets=data.request_starts[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    return selected, blocks


def _publish_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> None:
    lens = data.compress_lens[tile]
    if (
        use_prefill_sm120_sparse_indexer()
        and block_size == CANDIDATE_BLOCK_SIZE
        and blocks.shape[1] > 0
        and max(data.lens_per_request, default=0)
        > blocks.shape[1] * CANDIDATE_BLOCK_SIZE
        and logits.stride(0) % CANDIDATE_BLOCK_SIZE == 0
    ):
        nblocks = (lens + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
        width_blocks = (
            logits.shape[1] + CANDIDATE_BLOCK_SIZE - 1
        ) // CANDIDATE_BLOCK_SIZE
        keys = logits.new_empty(
            logits.shape[0], (width_blocks + 3) // 4 * 4, dtype=torch.float32
        )
        amax8_varlen(logits, lens, out=keys)
        zero_offsets = torch.zeros_like(lens)
        topk_transform_ragged_v2(
            keys,
            nblocks,
            out_offsets=zero_offsets,
            out_indices=blocks,
        )
        return
    for rows, lc in _requests_in_tile(data, tile):
        scores = logits[rows, :lc]
        scores.masked_fill_(
            torch.arange(lc, device=logits.device)[None, :] >= lens[rows, None],
            -torch.inf,
        )
        ids = select_candidate_block_ids(
            logits=scores,
            compress_lens=lens[rows, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        blocks[rows, : ids.shape[1]] = ids


def _consume_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    blocks: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    selected = data.empty_selection(topk)
    # the block-aligned slices of `_consume_tile_blocks` stay within the logits width
    assert FLAT_LOGITS_WIDTH_ALIGN % block_size == 0
    for tile, logits in score_tiles(data, kv):
        _consume_tile_blocks(
            data=data,
            tile=tile,
            logits=logits,
            blocks=blocks[tile],
            block_size=block_size,
            out=selected[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    return selected


def _consume_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
) -> None:
    lens = data.compress_lens[tile]
    starts = data.request_starts[tile]
    for rows, lc in _requests_in_tile(data, tile):
        # Columns past a row's length hold garbage; topk_among_blocks drops them.
        # The slice is block-aligned (the tile is), so the op gathers in place.
        positions = topk_among_blocks(
            logits[rows, : -(-lc // block_size) * block_size],
            lens[rows],
            blocks[rows],
            out.shape[1],
            block_size=block_size,
        )
        out[rows] = torch.where(positions >= 0, positions + starts[rows, None], -1).to(
            torch.int32
        )


def _requests_in_tile(data: DeepGEMMPrefillData, tile: slice):
    start = 0
    for num_rows, lc in zip(data.rows_per_request, data.lens_per_request):
        end = start + num_rows
        begin, stop = max(start, tile.start), min(end, tile.stop)
        if begin < stop and lc > 0:
            yield slice(begin - tile.start, stop - tile.start), lc
        start = end
