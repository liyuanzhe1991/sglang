"""Canonical DSpark PD layer mapping for the SM120 paged V4.1 cache."""
import logging
from collections import defaultdict

log = logging.getLogger(__name__)


def require(flag, message):
    if not flag:
        raise ValueError("DSpark wire: " + message)


def prepare_wire(a, pool):
    from sglang.srt.disaggregation.base.conn import StateType as S
    from sglang.srt.runtime_context import get_spec

    ratios = getattr(a, "mla_compression_ratios", None) or []
    if 2 not in ratios or str(get_spec().speculative_algorithm).upper() != "DSPARK":
        return
    require(
        set(ratios) <= {0, 1, 2} and not pool._unified_kv,
        "expected a paged C1/C2 pool",
    )
    local = list(pool.stage_layer_ids)
    require(bool(local) and not a.num_draft_entries, "DSpark draft is SWA-only")
    groups = []
    for ratio, kv in pool.kv_pools.items():
        ids = list(pool.sources_by_ratio.get(ratio, ()))
        if ratio not in (1, 2) or not ids:
            continue
        index = pool.index_pools[ratio]
        require(
            len(kv.kv_buffer)
            == len(index.contiguous_page_row_buffers())
            == len(ids),
            "KV/Indexer arity",
        )
        # Two occurrences of the same source id are resolved in wire order:
        # the first is its KV, the second its fused Index K + scale.
        groups.extend(ids + ids)
    require(
        len(groups)
        == len(a.kv_data_ptrs)
        == len(a.kv_data_lens)
        == len(a.kv_item_lens),
        "registered KV arity",
    )
    # A source copied into a later stage already has a writer. Never race
    # its owning stage on the same destination page.
    keep = [i for i, g in enumerate(groups) if g in local]
    for key in ("kv_data_ptrs", "kv_data_lens", "kv_item_lens"):
        v = getattr(a, key)
        setattr(a, key, [v[i] for i in keep])
    a.kv_layer_ids = [groups[i] for i in keep]
    pair = [i for i in local if ratios[i] == 2 and i in pool.kv_source_layers]
    has_draft = a.state_types.count(S.SWA) == 2
    expected = (
        [S.SWA]
        + ([S.DSV4_REQUEST_STATE] if pair else [])
        + ([S.SWA, S.REQUEST_ROW] if has_draft else [])
    )
    require(
        list(a.state_types) == expected,
        f"local states {a.state_types} expected {expected}",
    )
    if has_draft and not pair:
        # The last PP stage must align its draft SWA with the third entry
        # on the receiver, even if it owns no C2 pair ring.
        for key, blank in [
            ("types", S.DSV4_REQUEST_STATE),
            ("wire_keys", None),
            ("sub_pools", None),
            ("window_tails", None),
            ("data_ptrs", []),
            ("data_lens", []),
            ("item_lens", []),
            ("layer_ids", []),
            ("dim_per_tensor", []),
            ("slice_outer_counts", []),
            ("conv_shard_groups", []),
        ]:
            getattr(a, "state_" + key).insert(1, blank)
    ids = [local]
    if pair or has_draft:
        ids.append(pair)
    if has_draft:
        require(len(a.state_item_lens[2]) == 3, "expected three DSpark layers")
        ids.extend([list(range(40, 43)), [43]])
    require(len(ids) == len(a.state_types), "state wire arity")
    for g, p, l, i in zip(
        ids, a.state_data_ptrs, a.state_data_lens, a.state_item_lens, strict=True
    ):
        require(len(g) == len(p) == len(l) == len(i), "state region arity")
    a.state_layer_ids = ids
    log.info(
        "DSpark physical wire local=%s owners=%s states=%s",
        local,
        a.kv_layer_ids,
        ids,
    )


def merge(stages):
    root = stages[0]
    expected_types = ["swa", "c128_state", "swa", "request_row"]
    states = [{} for _ in expected_types]
    full = {}
    for rank, x in enumerate(stages):
        require(
            x["gamma"] == root["gamma"] and x["ratios"] == root["ratios"],
            "inconsistent gamma or compression",
        )
        require(x["types"] == expected_types[: len(x["types"])], "state order")
        require(
            (len(x["types"]) == 4) == (rank == len(stages) - 1),
            "draft must appear only on the last stage",
        )
        for n, (ids, lens) in enumerate(zip(x["ids"], x["lens"], strict=True)):
            for layer, size in zip(ids, lens, strict=True):
                require(
                    layer not in states[n] and size > 0,
                    "missing or duplicate state owner",
                )
                states[n][layer] = size
        per_layer = defaultdict(list)
        for layer, length in zip(x["owners"], x["items"], strict=True):
            require(layer in x["ids"][0] and length > 0, "invalid KV owner")
            per_layer[layer].append(length)
        for layer, widths in per_layer.items():
            require(
                layer not in full and len(widths) == 2,
                "each KV + index must have one owner",
            )
            full[layer] = widths
    require(sorted(states[0]) == list(range(40)), "incomplete target")
    require(
        sorted(states[2]) == [40, 41, 42] and sorted(states[3]) == [43],
        "draft or floor missing",
    )
    require(
        set(states[1]) == {i for i in full if root["ratios"][i] == 2},
        "incomplete C2 state",
    )
    require(
        bool(full) and all(root["ratios"][i] in (1, 2) for i in full),
        "invalid C1/C2 owners",
    )
    return dict(
        wire="dsv41-pp-by-layer-v1",
        num_draft_tokens=root["gamma"],
        compression_ratios=root["ratios"],
        kv_pairs=[[i, *full[i]] for i in sorted(full)],
        state_types=expected_types,
        state_regions=[[[i, c[i]] for i in sorted(c)] for c in states],
    )


def spec_layout(a):
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel, get_spec

    ratios = getattr(a, "mla_compression_ratios", None) or []
    if 2 not in ratios or str(get_spec().speculative_algorithm).upper() != "DSPARK":
        return None
    par = get_parallel()
    local = dict(
        gamma=get_spec().speculative_num_draft_tokens,
        ratios=list(ratios),
        owners=list(a.kv_layer_ids),
        items=list(a.kv_item_lens),
        types=[s.value for s in a.state_types],
        ids=a.state_layer_ids,
        lens=a.state_item_lens,
    )
    stages = [local]
    if par.pp_size > 1:
        stages = [None] * par.pp_size
        dist.all_gather_object(stages, local, group=par.pp_group.cpu_group)
    layout = merge(stages)
    log.info("DSpark canonical layout %s", layout)
    return layout
