"""Optional M18 sparse MLA 5+5 (chunks_per_block=5) gate for BS=3 decode graphs.

Default OFF (AX41_B3_MLA_CPB5=0). Strictly restricted to M18 (18-row) dual-cache
target verify graphs where every request has kv_committed_len >= 1023 so both C1
and C2 carry 10 full 64-slot chunks (2 SWA + 8 extra). Never touches BS=1 or BS=2.
"""

import os

import torch

ENABLED = os.environ.get("AX41_B3_MLA_CPB5", "0") == "1"
MIXED_ENABLED = ENABLED and os.environ.get("AX41_B3_MIXED_CPB5", "0") == "1"

# Active only during capture of M18 CPB5 target graph variants.
capturing_cpb5 = False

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


def enough_history(batch):
    """Check conservative CPU kv_committed_len lower bound for all 3 requests.

    Static K5 verify rows see committed+1 .. committed+6. C2 is the limiting
    cache: floor((committed + 1) / 2) >= 512 <=> committed >= 1023 ensures full
    128 SWA + 512 C1/C2 slots (10 chunks total, cleanly split 5+5).
    """
    reqs = getattr(batch, "reqs", None)
    if reqs is None or len(reqs) != 3:
        return False
    for req in reqs:
        length = getattr(getattr(req, "kv", None), "kv_committed_len", None)
        if type(length) is not int or length < 1023:
            return False
    return live_ok(getattr(batch, "seq_lens_cpu", None))


def live_ok(lengths):
    if lengths is None:
        return True
    return (
        lengths.device.type == "cpu"
        and lengths.shape == (3,)
        and lengths.dtype in (torch.int32, torch.int64)
        and int(lengths.min()) >= 1023
    )


def vote_bit(batch, n, target_runner):
    """Return VOTE_BIT if this rank is eligible for M18 CPB5 on this step, else 0."""
    if not ENABLED or n != 3 or target_runner is None:
        return 0
    if len(keys) != len(PRIVATE):
        return 0
    from sglang.srt.model_executor.runner_backend_utils.replay_hooks import (
        has_replay_hooks,
    )

    if has_replay_hooks():
        return 0
    if not enough_history(batch):
        return 0
    backend = target_runner.backend
    if not all(label in keys and backend.can_run(None, keys[label]) for label in PRIVATE):
        return 0
    if MIXED_ENABLED and not all(
        label in mixed_keys and backend.can_run(None, mixed_keys[label])
        for label in MIXED_PRIVATE
    ):
        return 0
    return VOTE_BIT


def choose(plan_dict, raw_votes):
    """All 16 ranks must be full BS=3 and vote VOTE_BIT to permit M18 CPB5."""
    if not ENABLED or not plan_dict:
        return False
    if not (plan_dict["full"] and plan_dict["size"] == 3):
        return False
    if len(raw_votes) != 16:
        return False
    return all((v & VOTE_BIT) != 0 and ((v & ~VOTE_BIT) % 4) == 2 for v in raw_votes)


def mixed_variant_for(name, attention_variant):
    """Return mixed M18 CPB5 label for a base mixed label if enabled, else None."""
    if not MIXED_ENABLED:
        return None
    return MIXED_PAIRS.get((name, attention_variant))


def choose_mixed(plan_dict, raw_votes, rank):
    """In a size=3 mixed step, allow CPB5 locally on ranks with local==3 that voted VOTE_BIT.

    MLA is strictly DP-local (no cross-rank communication). The TP4 LM-head and
    EP16 U375 collectives are identical between direct_group and cpb5_direct_group.
    Ranks with local in (0, 1, 2) never take CPB5.
    """
    if not MIXED_ENABLED or not plan_dict:
        return False
    if plan_dict["full"] or plan_dict["size"] != 3 or plan_dict["local"] != 3:
        return False
    if len(raw_votes) != 16 or not (0 <= rank < 16):
        return False
    v = raw_votes[rank]
    return (v & VOTE_BIT) != 0 and ((v & ~VOTE_BIT) % 4) == 2


def override_mixed(state, runner, base_name, key, batch=None):
    """Swap a size=3 mixed target graph key to its CPB5 twin on local==3 ranks."""
    if not MIXED_ENABLED or not state or not state.get("cpb5_ok"):
        return key, base_name
    cpb_label = MIXED_PAIRS.get((base_name, key.attention_variant))
    if cpb_label is None or batch is None:
        return key, base_name
    dp_local = state.get("dp_local")
    if not (
        dp_local
        and not dp_local["full"]
        and dp_local["size"] == 3
        and dp_local["local"] == 3
        and dp_local["head"] == 3
        and key.size == runner.raw_bs == batch.batch_size == 3
        and runner.raw_num_token == batch.positions.numel() == batch.input_ids.numel() == 18
        and runner.captured_req_width == 6
        and not runner.ragged_verify_mode
        and batch.forward_mode.is_target_verify()
        and not runner.model_runner.is_draft_worker
    ):
        return key, base_name
    spec_info = getattr(batch, "spec_info", None)
    if not live_ok(getattr(spec_info, "live_seq_lens_cpu", None)) or not live_ok(
        getattr(batch, "seq_lens_cpu", None)
    ):
        return key, base_name
    cand = mixed_keys.get(cpb_label)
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
    """Swap a verified M18 parent graph key to its CPB5 twin when all guards pass."""
    if not ENABLED or not state or not state.get("cpb5_ok"):
        return key
    cpb_label = PAIRS.get((key.variant_label, key.attention_variant))
    if cpb_label is None or batch is None:
        return key
    dp_local = state.get("dp_local")
    if not (
        dp_local
        and dp_local["full"]
        and dp_local["size"] == 3
        and key.size == runner.raw_bs == batch.batch_size == 3
        and runner.raw_num_token == batch.positions.numel() == batch.input_ids.numel() == 18
        and runner.captured_req_width == 6
        and not runner.ragged_verify_mode
        and batch.forward_mode.is_target_verify()
        and not runner.model_runner.is_draft_worker
    ):
        return key
    spec_info = getattr(batch, "spec_info", None)
    if not live_ok(getattr(spec_info, "live_seq_lens_cpu", None)) or not live_ok(
        getattr(batch, "seq_lens_cpu", None)
    ):
        return key
    cand = keys.get(cpb_label)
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
    return (
        q.shape == output.shape == (18, 64, 512)
        and lse.shape == (18, 64)
        and extra_kv_cache is not None
        and extra_indices is not None
        and cache.shape[1:] == (256, 1, 584)
        and extra_kv_cache.shape[1:] in ((128, 1, 584), (256, 1, 584))
        and indices.shape == (18, 128)
        and extra_indices.shape == (18, 512)
        and topk_length is not None
        and extra_topk_length is not None
        and attn_sink is not None
        and topk_length.shape == extra_topk_length.shape == (18,)
        and attn_sink.shape == (64,)
        and mid_out is not None
        and mid_lse is not None
        and mid_out.shape == (18, 64, 10, 512)
        and mid_lse.shape == (18, 64, 10)
        and q.dtype == output.dtype == mid_out.dtype == torch.bfloat16
        and indices.dtype
        == extra_indices.dtype
        == topk_length.dtype
        == extra_topk_length.dtype
        == torch.int32
        and lse.dtype == mid_lse.dtype == attn_sink.dtype == torch.float32
        and cache.dtype == extra_kv_cache.dtype == torch.uint8
    )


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
        chunks_per_block=5,
    )
