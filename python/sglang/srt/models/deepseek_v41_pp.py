"""State for PP and PP with interleave CP2, eager SM120 DeepSeek V4.1 text prefill.

All tensor slots on the wire are relative to a request or a touched page.
The receiving stage may have allocated entirely different physical page ids.
"""
from __future__ import annotations

import os
import torch
from sglang.srt import fold_test, fold_ipc


def source_at(config, layer):
    ratio = config.compress_ratios[layer]
    if ratio not in (1, 2) or layer in config.kv_source_layer_ids:
        return None
    source = max(
        s for s in config.kv_source_layer_ids
        if s < layer and config.compress_ratios[s] == ratio
    )
    return source, ratio


def touched_pages(batch, core):
    """First output location on each page in request order, including partial pages."""
    page_size = core.page_size
    offsets = []
    cursor = 0
    for prefix, count in zip(batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu):
        prefix, count = int(prefix), int(count)
        if count:
            offsets.append(cursor)
            offsets.extend(range(cursor + page_size - prefix % page_size, cursor + count, page_size))
        cursor += count
    if cursor != core.raw_out_loc.numel():
        raise ValueError("PP requires the unpadded local prefill rows")
    if len(batch.extend_seq_lens_cpu) == 1 and int(batch.extend_prefix_lens_cpu[0]) % page_size == 0:
        locs = core.raw_out_loc[::page_size]
    else:
        pick = torch.tensor(offsets, dtype=torch.long, device="cpu", pin_memory=core.raw_out_loc.is_cuda)
        locs = core.raw_out_loc.index_select(0, pick.to(core.raw_out_loc.device, non_blocking=True))
    return locs.long() // page_size


def _buffers(backend, source, ratio, pages):
    pool = backend.token_to_kv_pool
    idx = pool.sources_by_ratio[ratio].index(source)
    kv = pool.kv_pools[ratio].kv_buffer[idx]
    index = pool.index_pools[ratio]
    fused = index.get_index_k_with_scale_buffer(idx)
    n, rem = divmod(pool.page_size, ratio * index.page_size)
    if rem or n < 1:
        raise ValueError("PP index pages must tile compressed FULL pages")
    subpages = pages[:, None] * n + torch.arange(n, device=pages.device)
    return (("kv", kv, pages), ("index_k_scale", fused, subpages.flatten()))


def _local_slots(raw, core, ratio):
    # core.page_table is indexed by query row and request-local full page id.
    slots = core.page_size // ratio
    physical = core.page_table.gather(1, (raw.clamp_min(0) // slots).long())
    return torch.where(raw >= 0, physical * slots + raw % slots, -1)


def _wire_metadata(config, boundary, backend, batch, nrows):
    # The source writes ALL extend pages. The sparse query and candidate
    # arrays, however, are produced inside the tail and have only tail rows.
    full = backend.forward_metadata
    query = full
    counts = batch.extend_seq_lens_cpu
    if boundary > max(config.kv_source_layer_ids):
        tail_meta = getattr(backend, "tail_forward_metadata", None)
        if tail_meta is not None and batch.forward_mode.is_extend_without_speculative():
            query = tail_meta
            counts = query.late_layer_tail.extend_seq_lens_cpu
    expected = sum(counts)
    cp = getattr(batch, "attn_cp_metadata", None)
    if cp is not None:
        from sglang.srt.layers.cp.interleave import interleave_rows_per_request
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        rank = parallel.attn_cp_rank
        cp_size = parallel.attn_cp_size
        if parallel.attn_tp_size != 1 or (
            cp_size != 2 and not (os.getenv("AX41_REDUCED_PP") == "1" and cp_size >= 2)
        ):
            raise ValueError("expected interleave CP with attention TP1")
        if query is full:
            counts = interleave_rows_per_request(counts, rank, cp_size)
        else:
            # The old global row, not its compact offset, decides ownership.
            tail = query.late_layer_tail
            cp, counts = tail.cp_metadata, tail.local_lens_cpu
            if cp is None or counts is None or sum(counts) + tail.pad_rows != nrows:
                raise ValueError("missing or inconsistent CP tail layout")
        if cp.per_rank_logical_token[rank] != sum(counts):
            raise ValueError("inconsistent CP logical rows")
        expected = cp.per_rank_actual_token[rank]
    if expected != nrows:
        raise ValueError(f"PP boundary {boundary} expected {expected} rows, got {nrows}")
    return query, counts, touched_pages(batch, full.core_metadata)


def publish(config, boundary, backend, batch, residual, pre):
    if pre is None:
        raise ValueError("mHC pre must be materialized at the end of each PP stage")
    payload = {"hidden_states": residual.flatten(1).contiguous(), "mhc_pre": pre.contiguous()}
    edge = source_at(config, boundary)
    if residual.shape[0] != pre.shape[0]:
        raise ValueError("mHC pre and residual row counts differ")
    if edge is None:
        fold_test.inspect_payload("publish",boundary,batch,payload)
        return payload
    source, ratio = edge
    meta, counts, pages = _wire_metadata(config, boundary, backend, batch, pre.shape[0])
    core = meta.core_metadata
    for name, buf, ids in _buffers(backend, source, ratio, pages):
        payload[f"c{ratio}_l{source}_{name}"] = buf.index_select(0, ids)
    if boundary not in config.index_source_layer_ids:
        raw = core.sparse_raw_indices(ratio)
        if raw.shape[0] != pre.shape[0]:
            raise ValueError("sparse rows do not match proxy rows")
        payload["sparse_raw"] = raw.clone()
        if sum(counts) < raw.shape[0]:
            payload["sparse_raw"][sum(counts):].fill_(-1)
    if boundary > config.candidate_source_layer_id and config.candidate_source_layer_id >= 0:
        if meta.candidate_metadata is None:
            raise ValueError("candidate source did not publish its block IDs")
        if meta.candidate_metadata.blocks.shape[0] != sum(counts):
            raise ValueError("candidate blocks must cover logical query rows")
        if getattr(batch, "attn_cp_metadata", None) is not None and (
            meta.candidate_metadata.rows_per_request != list(counts)
        ):
            raise ValueError("candidate request rows do not match the CP shard")
        payload["candidate_blocks"] = meta.candidate_metadata.blocks.contiguous()
    fold_test.inspect_payload("publish",boundary,batch,payload)
    return payload


def restore(config, boundary, backend, batch, payload):
    fold_test.inspect_payload("receive",boundary,batch,payload)
    pre = payload["mhc_pre"]
    if pre.shape[0] != payload["hidden_states"].shape[0]:
        raise ValueError("mHC pre and residual row counts differ")
    edge = source_at(config, boundary)
    if edge is None:
        return pre
    source, ratio = edge
    meta, counts, pages = _wire_metadata(config, boundary, backend, batch, pre.shape[0])
    core = meta.core_metadata
    has_blocks = boundary > config.candidate_source_layer_id >= 0
    if has_blocks and payload["candidate_blocks"].shape[0] != sum(counts):
        raise ValueError("mismatched candidate rows in PP hand-off")
    if boundary not in config.index_source_layer_ids:
        raw = payload["sparse_raw"]
        if core.sparse_raw_indices(ratio).shape != raw.shape:
            raise ValueError("mismatched sparse rows in PP hand-off")
    for name, buf, ids in _buffers(backend, source, ratio, pages):
        buf.index_copy_(0, ids, payload[f"c{ratio}_l{source}_{name}"])
        if fold_ipc.channel is not None and not fold_ipc.channel.quiet:
            stored = fold_test.digest(buf.index_select(0, ids))
            assert stored == fold_test.digest(payload[f"c{ratio}_l{source}_{name}"])
            fold_test.log(
                "restored",
                boundary=boundary,
                source=source,
                field=name,
                items=ids.numel(),
                sha=stored,
            )
    if boundary not in config.index_source_layer_ids:
        core.sparse_raw_indices(ratio).copy_(raw)
        if backend._low_ratio_prefill_reads_page_indices(batch):
            core.sparse_page_indices(ratio).copy_(_local_slots(raw, core, ratio))
    if has_blocks:
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

        meta.candidate_metadata = BlockIds(
            blocks=payload["candidate_blocks"], rows_per_request=list(counts)
        )
    return pre
