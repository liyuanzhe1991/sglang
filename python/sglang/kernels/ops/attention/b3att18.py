"""Optional M18 sparse MLA 5+5 (chunks_per_block=5) gate for BS=3 decode graphs.

Default OFF (AX41_B3_MLA_CPB5=0). Strictly restricted to M18 (18-row) dual-cache
target verify graphs where every request has kv_committed_len >= 1023 so both C1
and C2 carry 10 full 64-slot chunks (2 SWA + 8 extra). Never touches BS=1 or BS=2.
"""

import os

import torch

DEP32_ENABLED = os.environ.get("AX41_DEP32_ENABLE", "0") == "1"
_RAW_MAX_BS = int(os.environ.get("AX41_MAX_BS", "0") or "0")
ENABLED = os.environ.get("AX41_B3_MLA_CPB5", "0") == "1"
MIXED_ENABLED = ENABLED and os.environ.get("AX41_B3_MIXED_CPB5", "0") == "1"
BS5_ENABLED = ENABLED and (os.environ.get("AX41_BS5_ENABLE", "0") == "1" or _RAW_MAX_BS >= 5) and os.environ.get("AX41_BS5_MLA_CPB5", "1") == "1"
BS4_ENABLED = ENABLED and (os.environ.get("AX41_BS4_ENABLE", "0") == "1" or BS5_ENABLED or _RAW_MAX_BS >= 4) and os.environ.get("AX41_BS4_MLA_CPB5", "1") == "1"
BS6_ENABLED = ENABLED and _RAW_MAX_BS >= 6 and os.environ.get("AX41_BS6_MLA_CPB5", "1") == "1"
BS7_ENABLED = ENABLED and _RAW_MAX_BS >= 7 and os.environ.get("AX41_BS7_MLA_CPB5", "1") == "1"
BS8_ENABLED = ENABLED and _RAW_MAX_BS >= 8 and os.environ.get("AX41_BS8_MLA_CPB5", "1") == "1"
CPB_V8_ENABLED = os.environ.get("AX41_MLA_CPB_V8", "0") == "1"
BS4_CPB = int(os.environ.get("AX41_BS4_MLA_CPB", "7"))
BS5_CPB = int(os.environ.get("AX41_BS5_MLA_CPB", "9" if CPB_V8_ENABLED else "8"))
BS6_CPB = int(os.environ.get("AX41_BS6_MLA_CPB", "10" if CPB_V8_ENABLED else "8"))
BS7_CPB = int(os.environ.get("AX41_BS7_MLA_CPB", "7" if CPB_V8_ENABLED else "8"))
BS8_CPB = int(os.environ.get("AX41_BS8_MLA_CPB", "7" if CPB_V8_ENABLED else "8"))
MIXED_SUBLOCAL = MIXED_ENABLED and os.environ.get("AX41_MIXED_CPB_SUBLOCAL", "0") == "1"
SUBLOCAL_CPB_M48 = int(os.environ.get("AX41_SUBLOCAL_CPB_M48", "7" if CPB_V8_ENABLED else "8"))
SUBLOCAL_CPB_M42 = int(os.environ.get("AX41_SUBLOCAL_CPB_M42", "10" if CPB_V8_ENABLED else "8"))
SUBLOCAL_CPB_M36 = int(os.environ.get("AX41_SUBLOCAL_CPB_M36", "9" if CPB_V8_ENABLED else "7"))
SUBLOCAL_CPB_M30 = int(os.environ.get("AX41_SUBLOCAL_CPB_M30", "7" if CPB_V8_ENABLED else "6"))
SUBLOCAL_CPB_M24 = int(os.environ.get("AX41_SUBLOCAL_CPB_M24", "5"))
SUBLOCAL_CPB_M18 = int(os.environ.get("AX41_SUBLOCAL_CPB_M18", "4" if CPB_V8_ENABLED else "3"))
SUBLOCAL_CPB_ACT6 = int(os.environ.get("AX41_SUBLOCAL_CPB_ACT6", "2"))
ALLOWED_SIZES = tuple(
    s
    for s, on in (
        (3, True),
        (4, BS4_ENABLED),
        (5, BS5_ENABLED),
        (6, BS6_ENABLED),
        (7, BS7_ENABLED),
        (8, BS8_ENABLED),
    )
    if on
)
ALLOWED_ROWS = tuple(6 * s for s in ALLOWED_SIZES)
ALLOWED_WORLDS = (16, 32) if DEP32_ENABLED else (16,)

# Active only during capture of M18 CPB5 target graph variants.
capturing_cpb5 = False
capturing_cpb_override = 0

# Map (base_variant_label, attention_variant) -> cpb5_variant_label for M18 full graphs.
# Only used when ENABLED=True.
PAIRS = {
    ("single_swa256_32k", "candidate_filtered"): "cpb5_32k",
    ("single_swa256", "candidate_filtered"): "cpb5_full",
    ("single_swa256", "candidate_unfiltered"): "cpb5_short",
}
PRIVATE = tuple(PAIRS.values())
# Map (mixed_variant_label, attention_variant) -> cpb5_mixed_label for size=3 mixed graphs
# where local==3 (so group max head width == 3 -> label == "direct_group" or "group").
MIXED_PAIRS = {
    ("direct_group", "candidate_filtered"): "cpb5_direct_group",
    ("group", "candidate_unfiltered"): "cpb5_group",
}
MIXED_PRIVATE = tuple(MIXED_PAIRS.values())
VOTE_BIT = 1 << 30
keys = {}
mixed_keys = {}


def full_variants(attention_variant, capture_c1_32k):
    """Return M18 CPB5 target graph variant labels to capture for this attention variant."""
    if not ENABLED:
        return ()
    out = []
    if (
        capture_c1_32k
        and ("single_swa256_32k", attention_variant) in PAIRS
    ):
        out.append(PAIRS[("single_swa256_32k", attention_variant)])
    if ("single_swa256", attention_variant) in PAIRS:
        out.append(PAIRS[("single_swa256", attention_variant)])
    return tuple(out)


def enough_history(batch, expected_n=3):
    """Check conservative CPU kv_committed_len lower bound for all expected_n requests.

    Static K5 verify rows see committed+1 .. committed+6. C2 is the limiting
    cache: floor((committed + 1) / 2) >= 512 <=> committed >= 1023 ensures full
    128 SWA + 512 C1/C2 slots (10 chunks total, cleanly split 5+5).
    """
    reqs = getattr(batch, "reqs", None)
    if reqs is None or len(reqs) != expected_n:
        return False
    for req in reqs:
        length = getattr(getattr(req, "kv", None), "kv_committed_len", None)
        if type(length) is not int or length < 1023:
            return False
    return live_ok(getattr(batch, "seq_lens_cpu", None), expected_n)


def live_ok(lengths, expected_n=3):
    if lengths is None:
        return True
    return (
        lengths.device.type == "cpu"
        and lengths.shape == (expected_n,)
        and lengths.dtype in (torch.int32, torch.int64)
        and int(lengths.min()) >= 1023
    )


def vote_bit(batch, n, target_runner):
    """Return VOTE_BIT if this rank is eligible for M18/M24 CPB5 on this step, else 0."""
    if not ENABLED or n not in ALLOWED_SIZES or target_runner is None:
        return 0
    if not all((n, label) in keys for label in PRIVATE):
        return 0
    from sglang.srt.model_executor.runner_backend_utils.replay_hooks import (
        has_replay_hooks,
    )

    if has_replay_hooks():
        return 0
    if not enough_history(batch, n):
        return 0
    backend = target_runner.backend
    if not all((n, label) in keys and backend.can_run(None, keys[(n, label)]) for label in PRIVATE):
        return 0
    if MIXED_ENABLED and not all(
        (n, label) in mixed_keys and backend.can_run(None, mixed_keys[(n, label)])
        for label in MIXED_PRIVATE
    ):
        return 0
    return VOTE_BIT


def choose(plan_dict, raw_votes):
    """All ranks (16, or 16/32 when AX41_DEP32_ENABLE=1) must be full BS>=3 and vote VOTE_BIT to permit CPB5."""
    if not ENABLED or not plan_dict:
        return False
    if not (plan_dict["full"] and plan_dict["size"] in ALLOWED_SIZES):
        return False
    if len(raw_votes) not in ALLOWED_WORLDS:
        return False
    return all((v & VOTE_BIT) != 0 and ((v & ~VOTE_BIT) % 4) == 2 for v in raw_votes)


def mixed_variant_for(name, attention_variant):
    """Return mixed CPB5 label for a base mixed label if enabled, else None."""
    if not MIXED_ENABLED:
        return None
    return MIXED_PAIRS.get((name, attention_variant))


def choose_mixed(plan_dict, raw_votes, rank):
    """In a mixed step (size in ALLOWED_SIZES), allow CPB5 locally on ranks with local==size that voted VOTE_BIT.

    MLA is strictly DP-local (no cross-rank communication). The TP4 LM-head and
    EP U375 collectives are identical between direct_group and cpb5_direct_group.
    Ranks with local < size never take CPB5.
    """
    if not MIXED_ENABLED or not plan_dict:
        return False
    sz = plan_dict["size"]
    if plan_dict["full"] or sz not in ALLOWED_SIZES or plan_dict["local"] != sz:
        return False
    world = len(raw_votes)
    if world not in ALLOWED_WORLDS or not (0 <= rank < world):
        return False
    v = raw_votes[rank]
    return (v & VOTE_BIT) != 0 and ((v & ~VOTE_BIT) % 4) == 2


def override_mixed(state, runner, base_name, key, batch=None):
    """Swap a size=3/4 mixed target graph key to its CPB5 twin on local==size ranks."""
    if not MIXED_ENABLED or not state or not state.get("cpb5_ok"):
        return key, base_name
    cpb_label = MIXED_PAIRS.get((base_name, key.attention_variant))
    if cpb_label is None or batch is None:
        return key, base_name
    dp_local = state.get("dp_local")
    sz = dp_local["size"] if dp_local else 0
    if not (
        dp_local
        and not dp_local["full"]
        and sz in ALLOWED_SIZES
        and dp_local["local"] == sz
        and dp_local["head"] == sz
        and key.size == runner.raw_bs == batch.batch_size == sz
        and runner.raw_num_token == batch.positions.numel() == batch.input_ids.numel() == 6 * sz
        and runner.captured_req_width == 6
        and not runner.ragged_verify_mode
        and batch.forward_mode.is_target_verify()
        and not runner.model_runner.is_draft_worker
    ):
        return key, base_name
    spec_info = getattr(batch, "spec_info", None)
    if not live_ok(getattr(spec_info, "live_seq_lens_cpu", None), sz) or not live_ok(
        getattr(batch, "seq_lens_cpu", None), sz
    ):
        return key, base_name
    cand = mixed_keys.get((sz, cpb_label))
    if (
        cand is None
        or cand.attention_variant != key.attention_variant
        or cand.size != key.size
        or cand.logits_variant != key.logits_variant
        or not runner.backend.can_run(batch, cand)
    ):
        return key, base_name
    return cand, cpb_label


def override(state, runner, key, batch=None):
    """Swap a verified M18/M24 parent graph key to its CPB5 twin when all guards pass."""
    if not ENABLED or not state or not state.get("cpb5_ok"):
        return key
    cpb_label = PAIRS.get((key.variant_label, key.attention_variant))
    if cpb_label is None or batch is None:
        return key
    dp_local = state.get("dp_local")
    sz = dp_local["size"] if dp_local else 0
    if not (
        dp_local
        and dp_local["full"]
        and sz in ALLOWED_SIZES
        and key.size == runner.raw_bs == batch.batch_size == sz
        and runner.raw_num_token == batch.positions.numel() == batch.input_ids.numel() == 6 * sz
        and runner.captured_req_width == 6
        and not runner.ragged_verify_mode
        and batch.forward_mode.is_target_verify()
        and not runner.model_runner.is_draft_worker
    ):
        return key
    spec_info = getattr(batch, "spec_info", None)
    if not live_ok(getattr(spec_info, "live_seq_lens_cpu", None), sz) or not live_ok(
        getattr(batch, "seq_lens_cpu", None), sz
    ):
        return key
    cand = keys.get((sz, cpb_label))
    if (
        cand is None
        or cand.attention_variant != key.attention_variant
        or cand.size != key.size
        or cand.logits_variant != key.logits_variant
        or not runner.backend.can_run(batch, cand)
    ):
        return key
    return cand


def eligible(
    q,
    cache,
    indices,
    output,
    lse,
    topk_length,
    attn_sink,
    extra_kv_cache,
    extra_indices,
    extra_topk_length,
    mid_out,
    mid_lse,
):
    rows = q.shape[0]
    return (
        rows in ALLOWED_ROWS
        and q.shape == output.shape == (rows, 64, 512)
        and lse.shape == (rows, 64)
        and extra_kv_cache is not None
        and extra_indices is not None
        and cache.shape[1:] == (256, 1, 584)
        and extra_kv_cache.shape[1:] in ((128, 1, 584), (256, 1, 584))
        and indices.shape == (rows, 128)
        and extra_indices.shape == (rows, 512)
        and topk_length is not None
        and extra_topk_length is not None
        and attn_sink is not None
        and topk_length.shape == extra_topk_length.shape == (rows,)
        and attn_sink.shape == (64,)
        and mid_out is not None
        and mid_lse is not None
        and mid_out.shape == (rows, 64, 10, 512)
        and mid_lse.shape == (rows, 64, 10)
        and q.dtype == output.dtype == mid_out.dtype == torch.bfloat16
        and indices.dtype
        == extra_indices.dtype
        == topk_length.dtype
        == extra_topk_length.dtype
        == torch.int32
        and lse.dtype == mid_lse.dtype == attn_sink.dtype == torch.float32
        and cache.dtype == extra_kv_cache.dtype == torch.uint8
    )


def sublocal_cpb_for(size: int, base_name: str) -> int:
    """Return optimal chunks_per_block for sub-local mixed target graphs when AX41_MIXED_CPB_SUBLOCAL=1.

    In mixed-load steps (e.g. mix64 size=5, mix48 size=4, mix32 size=3), non-idle ranks with
    local < size (or head < size) still replay a padded size*6 MLA graph whose padded rows have
    topk_length=0. FlashInfer's default CPB heuristic keys off padded M (e.g. M=30 -> CPB=10,
    89 us/L) instead of active rows, causing sub-local ranks to run SLOWER than full ranks!
    For BS4 (size=4) direct_bs3/bs3 (head=3, local<=3) and BS5 (size=5) direct_bs4/bs4 (head=4,
    local<=4), or direct_group/group when local < size, using a calibrated CPB cuts MLA latency
    from ~89 us/L down to ~55-70 us/L (-0.70 to -1.25 ms / 38L) with 0 bit diffs (exact softmax
    algebra; all valid rows have topk_length=128 + extra_topk_length=512, padded rows have 0).
    """
    if not MIXED_SUBLOCAL:
        return 0
    if base_name.startswith("idle_"):
        return 0
    if CPB_V8_ENABLED:
        # T64 v8 calibrated active-row CPB law on RTX 6000D (156 SMs, 0 bit diffs):
        # act=6 (bs1)->2, act=12 (bs2)->4, act=18 (bs3)->5, act=24 (bs4)->7,
        # act=30 (bs5)->9, act=36 (bs6)->10, act=42 (bs7)->7.
        if base_name in ("direct_bs1", "bs1"):
            return SUBLOCAL_CPB_ACT6
        if base_name in ("direct_bs2", "bs2"):
            return SUBLOCAL_CPB_M18
        if base_name in ("direct_bs3", "bs3"):
            return SUBLOCAL_CPB_M24
        if base_name in ("direct_bs4", "bs4"):
            return SUBLOCAL_CPB_M30
        if base_name in ("direct_bs5", "bs5"):
            return SUBLOCAL_CPB_M36
        if base_name in ("direct_bs6", "bs6"):
            return SUBLOCAL_CPB_M42
        if base_name in ("direct_bs7", "bs7"):
            return SUBLOCAL_CPB_M48
        # Fallback for direct_group / group (local <= size - 1)
        _group_map = {
            3: SUBLOCAL_CPB_M18,
            4: SUBLOCAL_CPB_M24,
            5: SUBLOCAL_CPB_M30,
            6: SUBLOCAL_CPB_M36,
            7: SUBLOCAL_CPB_M42,
            8: SUBLOCAL_CPB_M48,
        }
        if base_name in ("direct_group", "group"):
            return _group_map.get(size, 0)
        return 0
    if size == 8:
        if base_name in ("direct_bs3", "bs3", "direct_bs2", "bs2", "direct_bs1", "bs1"):
            return SUBLOCAL_CPB_M24
        if base_name in ("direct_bs4", "bs4"):
            return SUBLOCAL_CPB_M30
        if base_name in ("direct_bs5", "bs5"):
            return SUBLOCAL_CPB_M36
        if base_name in ("direct_bs6", "bs6"):
            return SUBLOCAL_CPB_M42
        if base_name in ("direct_bs7", "bs7", "direct_group", "group"):
            return SUBLOCAL_CPB_M48
    elif size == 7:
        if base_name in ("direct_bs3", "bs3", "direct_bs2", "bs2", "direct_bs1", "bs1"):
            return SUBLOCAL_CPB_M24
        if base_name in ("direct_bs4", "bs4"):
            return SUBLOCAL_CPB_M30
        if base_name in ("direct_bs5", "bs5"):
            return SUBLOCAL_CPB_M36
        if base_name in ("direct_bs6", "bs6", "direct_group", "group"):
            return SUBLOCAL_CPB_M42
    elif size == 6:
        if base_name in ("direct_bs3", "bs3", "direct_bs2", "bs2", "direct_bs1", "bs1"):
            return SUBLOCAL_CPB_M24
        if base_name in ("direct_bs4", "bs4"):
            return SUBLOCAL_CPB_M30
        if base_name in ("direct_bs5", "bs5", "direct_group", "group"):
            return SUBLOCAL_CPB_M36
    elif size == 5:
        if base_name in ("direct_bs3", "bs3", "direct_bs2", "bs2", "direct_bs1", "bs1"):
            return SUBLOCAL_CPB_M24  # <=18 active rows -> CPB=5 (~55 us/L vs 88 us/L)
        if base_name in ("direct_bs4", "bs4", "direct_group", "group"):
            return SUBLOCAL_CPB_M30  # <=24 active rows -> CPB=6 (~70 us/L vs 89 us/L)
    elif size == 4:
        if base_name in ("direct_bs3", "bs3", "direct_bs2", "bs2", "direct_bs1", "bs1", "direct_group", "group"):
            return SUBLOCAL_CPB_M24  # <=18 active rows -> CPB=5 (~55 us/L vs 60 us/L)
    elif size == 3:
        if base_name in ("direct_bs2", "bs2", "direct_bs1", "bs1", "direct_group", "group"):
            return SUBLOCAL_CPB_M18  # <=12 active rows -> CPB=3 (~47 us/L vs 80 us/L)
    return 0


def dispatch(
    q,
    cache,
    indices,
    output,
    lse,
    scale,
    *,
    d_v,
    topk_length,
    attn_sink,
    extra_kv_cache,
    extra_indices,
    extra_topk_length,
    mid_out,
    mid_lse,
):
    """Call FlashInfer SM120 sparse MLA with chunks_per_block=5 when capturing CPB5 M18."""
    from flashinfer.mla import _sparse_mla_sm120 as fi
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring

    def original():
        return fi._sparse_mla_sm120_paged_attention(
            q,
            cache,
            indices,
            output,
            lse,
            scale,
            d_v=d_v,
            topk_length=topk_length,
            attn_sink=attn_sink,
            extra_kv_cache=extra_kv_cache,
            extra_indices=extra_indices,
            extra_topk_length=extra_topk_length,
            mid_out=mid_out,
            mid_lse=mid_lse,
        )

    if (
        not ENABLED
        or not capturing_cpb5
        or d_v != 512
        or scoring.c1shadow.enabled
        or not q.is_cuda
    ):
        return original()
    if not eligible(
        q,
        cache,
        indices,
        output,
        lse,
        topk_length,
        attn_sink,
        extra_kv_cache,
        extra_indices,
        extra_topk_length,
        mid_out,
        mid_lse,
    ):
        return original()
    if (
        torch.cuda.get_device_capability(q.device) != (12, 0)
        or torch.cuda.get_device_properties(q.device).multi_processor_count != 156
    ):
        return original()
    if any(
        t.device != q.device
        for t in (
            cache,
            indices,
            topk_length,
            attn_sink,
            extra_kv_cache,
            extra_indices,
            extra_topk_length,
            mid_out,
            mid_lse,
            output,
            lse,
        )
    ):
        return original()
    _cpb_by_rows = {
        18: 5,
        24: BS4_CPB,
        30: BS5_CPB,
        36: BS6_CPB,
        42: BS7_CPB,
        48: BS8_CPB,
    }
    cpb = capturing_cpb_override if capturing_cpb_override > 0 else _cpb_by_rows.get(q.shape[0], 5)
    fi.sparse_mla_sm120_decode_dsv4(
        q,
        cache,
        indices,
        mid_out,
        mid_lse,
        output,
        lse,
        scale,
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_topk_length,
        chunks_per_block=cpb,
    )
