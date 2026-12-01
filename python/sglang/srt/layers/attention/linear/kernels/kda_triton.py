from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu, is_xpu

_is_hip = is_hip()
if _is_hip:
    from sglang.kernels.ops.attention.linear import kda_gfx950_prefill

if not is_cpu():
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_kda_packed_decode,
    )
    from sglang.kernels.ops.attention.fla.kda import chunk_kda
    from sglang.kernels.ops.attention.linear.fused_recurrent_linear_replayssm import (
        fused_recurrent_linear_replayssm_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


# FlashInfer's SM120 KDA prefill takes one K = V = 128 sequence with the bounded
# gate; shorter extends gain nothing over the Triton chain.
_FI_SM120_KDA_MIN_TOKENS = 1024
_FI_SM120_KDA_DIM = 128
_FI_SM120_KDA_CHUNK = 64
_fi_sm120_kda_prefill = None
_fi_sm120_kda_params = {}
_fi_sm120_kda_track = (None, None)
_fi_sm120_kda_bufs = None


def _fi_sm120_kda_buffers(q, beta, ssm_states):
    """Operands the kernel is always called on.

    FlashInfer caches its call plans and tensor views on buffer addresses and
    keeps those buffers alive, so per-call tensors would pile up in its caches.
    """
    global _fi_sm120_kda_bufs
    bufs = _fi_sm120_kda_bufs
    if (
        bufs is None
        or bufs[0].shape[1] < q.shape[1]
        or bufs[0].shape[2:] != q.shape[2:]
        or bufs[5].dtype != ssm_states.dtype
    ):

        def new(shape, like):
            return torch.empty(shape, dtype=like.dtype, device=like.device)

        bufs = _fi_sm120_kda_bufs = (
            *(new(q.shape, q) for _ in range(4)),
            new(q.shape[:3], beta),
            new((1, *ssm_states.shape[1:]), ssm_states),
            new(q.shape, q),
        )
    return bufs


def _fi_sm120_kda_snapshot_tokens(track_chunk_idx: torch.Tensor) -> int:
    """Tokens of the single sequence before its tracked chunk boundary.

    One host read per forward: every layer of a forward passes the same tensor.
    """
    global _fi_sm120_kda_track
    if _fi_sm120_kda_track[0] is not track_chunk_idx:
        _fi_sm120_kda_track = (track_chunk_idx, track_chunk_idx.tolist())
    return _fi_sm120_kda_track[1][0] * _FI_SM120_KDA_CHUNK


def _load_fi_sm120_kda_prefill():
    """FlashInfer's SM120 KDA prefill entry, or False where it cannot run."""
    global _fi_sm120_kda_prefill
    if _fi_sm120_kda_prefill is None:
        run = False
        if (
            envs.SGLANG_KDA_PREFILL_FLASHINFER_SM120.get()
            and is_cuda()
            and torch.cuda.get_device_capability() == (12, 0)
        ):
            from flashinfer import kda_kernels

            run = kda_kernels.run_kda_prefill_sm120 or False
        _fi_sm120_kda_prefill = run
    return _fi_sm120_kda_prefill


# --- SGLANG_X_KDA_FI_* (n2_kdafi.py, 2026-11-30). All off by default: with none of them
# set, extend() runs the lines it ran before. ---
#   SGLANG_X_KDA_FI_PROBE=1       log only: would the descriptor cache hit with DIRECT
#   SGLANG_X_KDA_FI_OUT_VIEW=1    return the shared output buffer instead of a copy
#   SGLANG_X_KDA_FI_DIRECT=1|2    q / k / v (2: and g) go to the kernel uncopied
#   SGLANG_X_KDA_FI_PACK=1        several sequences in one packed kernel call
#   SGLANG_X_KDA_FI_DESC_CACHE=N  FlashInfer's descriptor cache entries per device
#   SGLANG_X_KDA_FI_STAT_EVERY=N  counter line every N layer calls
_x_kda_os = __import__("os")


def _x_kda_fi_env_int(name: str, default: int = 0) -> int:
    try:
        return int(_x_kda_os.getenv(name, "") or default)
    except ValueError:
        return default


_X_KDA_FI_OUT_VIEW = _x_kda_os.getenv("SGLANG_X_KDA_FI_OUT_VIEW", "0") == "1"
_X_KDA_FI_PROBE = _x_kda_os.getenv("SGLANG_X_KDA_FI_PROBE", "0") == "1"
_X_KDA_FI_DESC_CACHE = _x_kda_fi_env_int("SGLANG_X_KDA_FI_DESC_CACHE")
_X_KDA_FI_STAT_EVERY = max(1, _x_kda_fi_env_int("SGLANG_X_KDA_FI_STAT_EVERY", 2000))
# What can switch itself off in this process: the direct level, the packed call.
_x_kda_fi_live = {
    "direct": min(2, max(0, _x_kda_fi_env_int("SGLANG_X_KDA_FI_DIRECT"))),
    "pack": _x_kda_os.getenv("SGLANG_X_KDA_FI_PACK", "0") == "1",
}
_X_KDA_FI_ANY = bool(
    _X_KDA_FI_OUT_VIEW
    or _X_KDA_FI_PROBE
    or _X_KDA_FI_DESC_CACHE > 0
    or _x_kda_fi_live["direct"]
    or _x_kda_fi_live["pack"]
)
for _x_name, _x_ok in (
    ("SGLANG_X_KDA_FI_OUT_VIEW", ("0", "1")),
    ("SGLANG_X_KDA_FI_PROBE", ("0", "1")),
    ("SGLANG_X_KDA_FI_PACK", ("0", "1")),
    ("SGLANG_X_KDA_FI_DIRECT", ("0", "1", "2")),
):
    if _x_kda_os.getenv(_x_name, "0") not in _x_ok:
        __import__("logging").getLogger(__name__).warning(
            "KDA FI: %s=%r is not one of %s and counts as OFF",
            _x_name,
            _x_kda_os.getenv(_x_name),
            _x_ok,
        )
# Packed call: most sequences, fewest tokens of a sequence and of either part of a
# sequence around its snapshot (the kernel works in 16-token chunks).
_X_KDA_FI_PACK_MAX = 8
_X_KDA_FI_PACK_MIN = 16
# Direct operands go off when FlashInfer's descriptor cache missed on more than this
# share of the last _X_KDA_FI_DIRECT_CALLS kernel calls made with direct operands
# (a forward of a new length misses once per stage even with copies: about 12 %).
_X_KDA_FI_DIRECT_MISS = 0.4
_X_KDA_FI_DIRECT_CALLS = 2000
# The packed call goes off after this many forwards in a row with an exception.
_X_KDA_FI_PACK_ERRORS = 3
# FlashInfer addresses the flat output of one call with a signed 32-bit index.
_X_KDA_FI_PACK_ELEMS = 2**31 - 1
# Fewest tokens of the layer call that compiles the packed kernel (its dummy call
# uses the first 96 tokens of the shared buffers).
_X_KDA_FI_WARM_TOKENS = 96
_x_kda_fi_stat = {"calls": 0}
_x_kda_fi_rt = {
    "init": False,
    "fused": None,
    "runtime": None,
    "device": None,
    "stats": False,
    "last": None,
    "direct": [0, 0],
    "warm": False,
    "errors": 0,
    "warned": 0,
    "broken": False,
    "plans": [],
    "state": None,
}
_x_kda_fi_sims = {}


def _x_kda_fi_log():
    return __import__("logging").getLogger(__name__)


def _x_kda_fi_count(key: str, n: int = 1) -> None:
    stat = _x_kda_fi_stat
    stat[key] = stat.get(key, 0) + n


def _x_kda_fi_desc_stats():
    """FlashInfer's descriptor cache on this device: (hits, misses, evictions,
    entries), or None where it cannot be read."""
    rt = _x_kda_fi_rt
    try:
        s = rt["fused"].descriptor_cache_stats(rt["device"])
        return (int(s.hits), int(s.misses), int(s.evictions), int(s.entries))
    except Exception:  # noqa: BLE001
        return None


def _x_kda_fi_offsets_stats():
    rt = _x_kda_fi_rt
    try:
        s = rt["runtime"].offsets_cache_stats(rt["device"])["packed"]
        return (int(s.hits), int(s.misses), int(s.evictions), int(s.entries))
    except Exception:  # noqa: BLE001
        return None


def _x_kda_fi_init(fi_run, device) -> None:
    """Once per process, at the first layer call that can take the kernel."""
    rt = _x_kda_fi_rt
    live = _x_kda_fi_live
    log = _x_kda_fi_log()
    rt["init"] = True
    rt["device"] = device
    for name in ("fused", "runtime"):
        try:
            rt[name] = __import__("importlib").import_module(
                fi_run.__module__ + "." + name
            )
        except Exception as e:  # noqa: BLE001
            log.warning("KDA FI: no module %s.%s (%r)", fi_run.__module__, name, e)
    entries = None
    if _X_KDA_FI_DESC_CACHE > 0:
        try:
            cache = rt["fused"]._DESCRIPTOR_CACHE
            cache.max_entries = max(int(cache.max_entries), _X_KDA_FI_DESC_CACHE)
            entries = cache.max_entries
        except Exception as e:  # noqa: BLE001
            log.warning("KDA FI: the descriptor cache was not resized (%r)", e)
    stats = _x_kda_fi_desc_stats()
    if live["direct"] and stats is None:
        # No statistics, no way to notice a cache that always misses.
        live["direct"] = 0
        log.warning("KDA FI: direct operands stay OFF, no descriptor statistics")
    rt["stats"] = stats is not None
    log.info(
        "KDA FI switches: out_view=%s direct=%s pack=%s probe=%s desc_cache=%s "
        "stat_every=%s | descriptor statistics %s",
        _X_KDA_FI_OUT_VIEW,
        live["direct"],
        live["pack"],
        _X_KDA_FI_PROBE,
        entries,
        _X_KDA_FI_STAT_EVERY,
        "readable" if stats is not None else "NOT readable",
    )


def _x_kda_fi_tick() -> None:
    """The counter line."""
    _x_kda_fi_log().info(
        "KDA FI x-stat: %s | live %s | descriptors (hits, misses, evictions, "
        "entries) %s | packed offsets %s",
        dict(sorted(_x_kda_fi_stat.items())),
        _x_kda_fi_live,
        _x_kda_fi_desc_stats(),
        _x_kda_fi_offsets_stats(),
    )


def _x_kda_fi_direct_check(calls: int, direct: bool) -> None:
    """Switches direct operands off in this process when FlashInfer's descriptor
    cache misses too often on the kernel calls made with them.

    Called before the kernel calls of a layer call (`calls` of them, `direct` = at
    least one operand goes uncopied): the misses since the previous layer call
    belong to that one, and count when it passed operands directly.
    """
    rt = _x_kda_fi_rt
    if not rt["stats"]:
        return
    now = _x_kda_fi_desc_stats()
    if now is None:
        return
    last = rt["last"]
    rt["last"] = (now[1], calls, direct)
    if last is None or not last[2]:
        return
    seen = rt["direct"]
    seen[0] += now[1] - last[0]
    seen[1] += last[1]
    if seen[1] < _X_KDA_FI_DIRECT_CALLS:
        return
    if _x_kda_fi_live["direct"] and seen[0] > _X_KDA_FI_DIRECT_MISS * seen[1]:
        _x_kda_fi_log().warning(
            "KDA FI: direct operands switched OFF in this process: %d descriptor "
            "misses in %d kernel calls with direct operands",
            seen[0],
            seen[1],
        )
        _x_kda_fi_live["direct"] = 0
        _x_kda_fi_stat["direct_auto_off"] = _x_kda_fi_stat["calls"]
    rt["direct"] = [0, 0]


def _x_kda_fi_probe(q, k, v, g, buf, start: int, end: int, rows: tuple) -> None:
    """One kernel call through simulated descriptor caches. Log only.

    FlashInfer keys a descriptor set on the addresses of q / k / g / v / out / the
    state and the token count. "copy" = today's shared buffers (the addresses follow
    from the token offset and from `buf`, the shared q buffer: all shared buffers
    are replaced together when a longer forward comes); d1 = q / k / v where the
    layer left them; d2 = and g. rows = () on the single-sequence path, (first state
    row, state rows) of a packed call.
    """
    span = (start, end - start, buf.data_ptr()) + rows
    qkv = span + (q.data_ptr(), k.data_ptr(), v.data_ptr())
    qkvg = qkv + (g.data_ptr(),)
    for name, size, key in (
        ("probe_miss_copy_64", 64, span),
        ("probe_miss_d1_64", 64, qkv),
        ("probe_miss_d1_1024", 1024, qkv),
        ("probe_miss_d2_64", 64, qkvg),
        ("probe_miss_d2_1024", 1024, qkvg),
    ):
        sim = _x_kda_fi_sims.get(name)
        if sim is None:
            sim = _x_kda_fi_sims[name] = __import__("collections").OrderedDict()
        if key in sim:
            sim.move_to_end(key)
            continue
        sim[key] = None
        if len(sim) > size:
            sim.popitem(last=False)
        _x_kda_fi_count(name)
    _x_kda_fi_count("probe_calls")


def _x_kda_fi_operands(q, k, v, g, beta, bufs, tokens: int, ranges, packed: bool):
    """The five operands of the kernel calls that follow: copied to the shared
    buffers as before, or, with SGLANG_X_KDA_FI_DIRECT, q / k / v (level 2: and g)
    where they are.

    The kernel takes q / k / v / g by address and keeps no reference to them; beta
    is always copied (a strided slice upstream, and FlashInfer pins its storage).
    ranges: (start, end) token ranges on the single-sequence path (an empty one is
    no call), (start, end, first state row, state rows) of a packed forward.
    """
    level = _x_kda_fi_live["direct"]
    # In a capture a descriptor miss raises, and only the shared addresses hit.
    if level and (_x_kda_fi_rt["broken"] or torch.cuda.is_current_stream_capturing()):
        level = 0
    operands = []
    direct = 0
    for i, (buf, src) in enumerate(zip(bufs, (q, k, v, g, beta))):
        if i < 3 * (level >= 1) + (level >= 2):
            if (
                src.shape == q.shape
                and src.shape[0] == 1
                and src.is_contiguous()
                and src.data_ptr() % 16 == 0
            ):
                operands.append(src[:, :tokens])
                direct += 1
                continue
            _x_kda_fi_count("direct_refused_ops")
        operands.append(buf[:, :tokens].copy_(src[:, :tokens]))
    # Bookkeeping only from here on: it must not be able to fail the forward.
    try:
        calls = 0
        for r in ranges:
            if r[0] == r[1]:
                continue
            calls += 1
            if _X_KDA_FI_PROBE:
                _x_kda_fi_probe(q, k, v, g, bufs[0], r[0], r[1], tuple(r[2:]))
        _x_kda_fi_count("direct_ops", direct)
        _x_kda_fi_count("kernel_calls", calls)
        if not packed:
            _x_kda_fi_count("one_seq_fi")
            if calls > 1:
                _x_kda_fi_count("one_seq_split")
        _x_kda_fi_direct_check(calls, direct > 0)
    except Exception as e:  # noqa: BLE001
        _x_kda_fi_broken(e)
    return operands


def _x_kda_fi_broken(e) -> None:
    """A failure of the bookkeeping: logged once; counters, probe and the checks of
    the direct operands stop (direct operands go off with them)."""
    rt = _x_kda_fi_rt
    if not rt["broken"]:
        rt["broken"] = True
        _x_kda_fi_live["direct"] = 0
        _x_kda_fi_log().warning("KDA FI: bookkeeping failed and is OFF: %r", e)


def _x_kda_fi_params(A_log, dt_bias):
    key = (A_log.data_ptr(), dt_bias.data_ptr())
    params = _fi_sm120_kda_params.get(key)
    if params is None:
        params = _fi_sm120_kda_params[key] = (
            A_log.reshape(-1).float().contiguous(),
            dt_bias.reshape(-1, _FI_SM120_KDA_DIM).float().contiguous(),
        )
    return params


def _x_kda_fi_pack_state(ssm_states):
    """State rows of the packed call: [_X_KDA_FI_PACK_MAX, heads, V, K] in the pool's
    dtype, one per process. The pool itself may be a strided view; it is only read
    and written with index_select / index_copy_."""
    rt = _x_kda_fi_rt
    state = rt["state"]
    if (
        state is None
        or state.shape[1:] != ssm_states.shape[1:]
        or state.dtype != ssm_states.dtype
        or state.device != ssm_states.device
    ):
        state = rt["state"] = torch.empty(
            (_X_KDA_FI_PACK_MAX, *ssm_states.shape[1:]),
            dtype=ssm_states.dtype,
            device=ssm_states.device,
        )
    return state


def _x_kda_fi_pack_usable(
    q, k, v, g, beta, A_log, dt_bias, lower_bound, beta_is_raw, kwargs
) -> bool:
    """The conditions of the single-sequence path that do not depend on the
    sequences, and those of the packed layout."""
    return bool(
        q.shape[0] == 1
        and q.shape[-1] == v.shape[-1] == _FI_SM120_KDA_DIM
        and q.shape[2] == v.shape[2]
        # beta slices at a token offset stay 16-byte aligned only then.
        and q.shape[2] % 8 == 0
        and q.dtype == k.dtype == v.dtype == g.dtype == beta.dtype == torch.bfloat16
        and beta_is_raw
        and A_log is not None
        and dt_bias is not None
        and lower_bound is not None
        and -5.0 <= lower_bound < 0.0
        and not kwargs.get("is_spec_decode")
        and not torch.cuda.is_current_stream_capturing()
    )


def _x_kda_fi_pack_warmup(fi_run, q, beta, ssm_states, A_log, dt_bias, lower_bound):
    """Compile the packed kernel (another artefact than the single-sequence one) on
    dummy data in the shared buffers, before a forward with several sequences
    needs it. Runs inside the first layer call with >= _X_KDA_FI_WARM_TOKENS tokens
    of the process: that call waits for the compilation."""
    live = _x_kda_fi_live
    log = _x_kda_fi_log()
    t0 = __import__("time").perf_counter()
    try:
        bq, bk, bv, bg, bbeta, _, bout = _fi_sm120_kda_buffers(q, beta, ssm_states)
        n = 96
        for buf in (bq, bk, bv, bg):
            buf[:, :n].fill_(0.01)
        bbeta[:, :n].zero_()
        state = _x_kda_fi_pack_state(ssm_states)[:2]
        state.zero_()
        params = _x_kda_fi_params(A_log, dt_bias)
        fi_run(
            q=bq[:, :n],
            k=bk[:, :n],
            v=bv[:, :n],
            g=bg[:, :n],
            beta=bbeta[:, :n],
            A_log=params[0],
            dt_bias=params[1],
            lower_bound=float(lower_bound),
            initial_state=state,
            final_state=state,
            cu_seqlens=torch.tensor([0, 40, n], dtype=torch.int32, device=q.device),
            output=bout[:, :n],
            variant="fused",
        )
        # A call of the packed path that holds one sequence uses the
        # single-sequence artefact: make sure that one is compiled too.
        row = state[:1]
        fi_run(
            q=bq[:, :n],
            k=bk[:, :n],
            v=bv[:, :n],
            g=bg[:, :n],
            beta=bbeta[:, :n],
            A_log=params[0],
            dt_bias=params[1],
            lower_bound=float(lower_bound),
            initial_state=row,
            final_state=row,
            output=bout[:, :n],
            variant="fused",
        )
        torch.cuda.synchronize(q.device)
    except Exception as e:  # noqa: BLE001
        live["pack"] = False
        log.warning("KDA FI pack warm-up FAILED, the packed call stays OFF: %r", e)
        return
    status = None
    try:
        status = _x_kda_fi_rt["runtime"].persistent_cache_status()
    except Exception:  # noqa: BLE001
        pass
    log.info(
        "KDA FI pack warm-up: %.1f s | persistent kernel cache %s",
        __import__("time").perf_counter() - t0,
        status,
    )


def _x_kda_fi_pack_segments(lens, chunks):
    """Kernel calls of a forward with several sequences, or a str: why it is left to
    the Triton chain.

    The kernel takes several sequences in one call but cannot hand the state of a
    sequence out in the middle, so the forward is cut at every snapshot point
    (sequence start + 64 * its tracked chunk): M snapshots give M + 1 calls. A call
    covers the token range [a, b), reads and writes the state rows [first, last) and
    takes the offsets `cu` of its sequences inside the range; the sequence a cut
    falls into is the last one of the call before the cut and the first one of the
    call after it, and its state row at the end of the former is its snapshot.
    Returns [(a, b, first, last, cu, snapshot row or -1)].
    """
    starts = []
    total = 0
    for n in lens:
        starts.append(total)
        total += n
    cuts = {}
    for i, (n, chunk) in enumerate(zip(lens, chunks)):
        if chunk < 0:
            continue  # no snapshot for this sequence
        if chunk == 0:
            return "a snapshot at chunk 0"
        cut = chunk * _FI_SM120_KDA_CHUNK
        if not _FI_SM120_KDA_CHUNK <= cut <= n - _X_KDA_FI_PACK_MIN:
            return "a snapshot near an end"
        cuts[starts[i] + cut] = i
    edges = [0] + sorted(cuts) + [total]
    segments = []
    for a, b in zip(edges, edges[1:]):
        rows = [
            i for i in range(len(lens)) if starts[i] < b and starts[i] + lens[i] > a
        ]
        cu = [0] + [min(starts[i] + lens[i], b) - a for i in rows]
        if (
            not rows
            or rows != list(range(rows[0], rows[-1] + 1))
            or cu[-1] != b - a
            or any(y - x < _X_KDA_FI_PACK_MIN for x, y in zip(cu, cu[1:]))
        ):
            return "segment plan"
        segments.append((a, b, rows[0], rows[-1] + 1, cu, cuts.get(b, -1)))
    return segments


def _x_kda_fi_version(t):
    """Version counter of a tensor, or None (no tensor, or an inference tensor,
    which has none)."""
    try:
        return t._version
    except Exception:  # noqa: BLE001
        return None


def _x_kda_fi_pack_plan(
    q, tokens, cache_indices, query_start_loc, track_state, track_h_src, kwargs
):
    """[key, plan] of this forward: plan = (state slots, kernel calls, sequences), or
    a str: why the forward is left to the Triton chain. Built at the first layer of a
    forward (the host reads are there, where the Triton chain has one too) and
    reused by the others: every layer of a forward passes the same tensors. The
    last four are kept (sub-batches run layer by layer in turn)."""
    rt = _x_kda_fi_rt
    lens = kwargs.get("extend_seq_lens_cpu")
    if lens is None:
        return [None, "no host length list"]
    lens = tuple(int(n) for n in lens)
    track_chunk_idx = kwargs.get("track_chunk_idx") if track_state is not None else None
    per_chunk = bool(
        track_state is None and track_h_src is not None and track_h_src.numel() > 0
    )
    key = (
        query_start_loc,
        cache_indices,
        track_chunk_idx,
        _x_kda_fi_version(query_start_loc),
        _x_kda_fi_version(cache_indices),
        _x_kda_fi_version(track_chunk_idx),
        None if track_state is None else track_state.shape[0],
        per_chunk,
        tokens,
        lens,
    )
    for entry in rt["plans"]:
        old = entry[0]
        if (
            old[0] is key[0]
            and old[1] is key[1]
            and old[2] is key[2]
            and old[3:] == key[3:]
        ):
            return entry
    plan = _x_kda_fi_pack_plan_new(
        q,
        tokens,
        lens,
        cache_indices,
        query_start_loc,
        track_state,
        track_chunk_idx,
        per_chunk,
    )
    entry = [key, plan]
    # A tensor without a version counter could be refreshed in place unseen: its
    # plan is not kept, every layer builds it again.
    if (
        key[3] is not None
        and key[4] is not None
        and (track_chunk_idx is None or key[5] is not None)
    ):
        rt["plans"] = [entry] + rt["plans"][:3]
    if not isinstance(plan, str):
        _x_kda_fi_count("pack_plans")
    return entry


def _x_kda_fi_pack_plan_new(
    q,
    tokens,
    lens,
    cache_indices,
    query_start_loc,
    track_state,
    track_chunk_idx,
    per_chunk,
):
    n = len(lens)
    if (
        not 2 <= n <= _X_KDA_FI_PACK_MAX
        or n != query_start_loc.numel() - 1
        or n != cache_indices.shape[0]
        or sum(lens) != tokens
    ):
        return "sequence count or lengths"
    if min(lens) < _X_KDA_FI_PACK_MIN:
        return "a short sequence"
    if tokens * q.shape[2] * q.shape[3] > _X_KDA_FI_PACK_ELEMS:
        return "too many tokens"
    # The host list and the device offsets can disagree (sub-batches); equal count
    # and sum do not make every length right.
    bounds = [0]
    for m in lens:
        bounds.append(bounds[-1] + m)
    if [int(x) for x in query_start_loc.tolist()] != bounds:
        return "lengths differ from query_start_loc"
    # The Triton chain skips a slot below 0; index_select would not.
    slots = cache_indices.tolist()
    if min(slots) < 0 or len(set(slots)) != n:
        return "state slots"
    chunks = [-1] * n
    if track_state is not None:
        if track_chunk_idx is None:
            return "snapshot rows"
        chunks = [int(c) for c in track_chunk_idx.tolist()]
        if track_state.shape[0] != n or len(chunks) != n:
            return "snapshot rows"
    elif per_chunk:
        return "per-chunk states wanted"
    segments = _x_kda_fi_pack_segments(lens, chunks)
    if isinstance(segments, str):
        return segments
    calls = []
    for a, b, first, last, cu, snap in segments:
        # One sequence: the single-sequence layout, no offsets. Otherwise a device
        # tensor of its own per call (never a slice of a shared one: FlashInfer
        # assumes a 16-byte aligned base), never modified afterwards.
        offsets = None
        if last - first > 1:
            offsets = torch.tensor(cu, dtype=torch.int32, device=q.device)
        calls.append((a, b, first, last, offsets, snap))
    return (cache_indices.to(torch.int64), calls, n)


def _x_kda_fi_pack(
    fi_run,
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log,
    dt_bias,
    lower_bound,
    track_state,
    track_h_src,
    kwargs,
):
    """An extend with several sequences on FlashInfer's packed kernel, or None (the
    forward then runs the Triton chain).

    Every condition is checked before the first kernel call. The state pool is
    written by the last statement, so a Python exception before it leaves the pool
    as it was and the Triton chain can still run the forward (it writes its own
    snapshot rows and output).
    """
    rt = _x_kda_fi_rt
    tokens = q.shape[1]
    entry = None
    try:
        entry = _x_kda_fi_pack_plan(
            q, tokens, cache_indices, query_start_loc, track_state, track_h_src, kwargs
        )
        if isinstance(entry[1], str):
            _x_kda_fi_count("pack_decline: " + entry[1])
            return None
        slots, calls, n = entry[1]
        bq, bk, bv, bg, bbeta, _, bout = _fi_sm120_kda_buffers(q, beta, ssm_states)
        params = _x_kda_fi_params(A_log, dt_bias)
        operands = _x_kda_fi_operands(
            q,
            k,
            v,
            g,
            beta,
            (bq, bk, bv, bg, bbeta),
            tokens,
            [(a, b, first, last - first) for a, b, first, last, _, _ in calls],
            True,
        )
        state = _x_kda_fi_pack_state(ssm_states)[:n]
        # The fused variant keeps the state in the pool's dtype.
        torch.index_select(ssm_states, 0, slots, out=state)
        for a, b, first, last, offsets, snap in calls:
            rows = state[first:last]
            if offsets is None:
                fi_run(
                    q=operands[0][:, a:b],
                    k=operands[1][:, a:b],
                    v=operands[2][:, a:b],
                    g=operands[3][:, a:b],
                    beta=operands[4][:, a:b],
                    A_log=params[0],
                    dt_bias=params[1],
                    lower_bound=float(lower_bound),
                    initial_state=rows,
                    final_state=rows,
                    output=bout[:, a:b],
                    variant="fused",
                )
            else:
                fi_run(
                    q=operands[0][:, a:b],
                    k=operands[1][:, a:b],
                    v=operands[2][:, a:b],
                    g=operands[3][:, a:b],
                    beta=operands[4][:, a:b],
                    A_log=params[0],
                    dt_bias=params[1],
                    lower_bound=float(lower_bound),
                    initial_state=rows,
                    final_state=rows,
                    cu_seqlens=offsets,
                    output=bout[:, a:b],
                    variant="fused",
                )
            if snap >= 0:
                track_state[snap : snap + 1] = state[snap : snap + 1]
        ssm_states.index_copy_(0, slots, state)
    except Exception as e:  # noqa: BLE001
        # The other layers of this forward do not try again; forwards, not layer
        # calls, count towards the switch-off.
        if entry is not None:
            entry[1] = "kernel error"
        rt["errors"] += 1
        _x_kda_fi_count("pack_errors")
        if rt["warned"] < 10:
            rt["warned"] += 1
            _x_kda_fi_log().warning(
                "KDA FI pack: this forward goes to the Triton chain: %r", e
            )
        if rt["errors"] >= _X_KDA_FI_PACK_ERRORS:
            _x_kda_fi_live["pack"] = False
            _x_kda_fi_log().warning("KDA FI pack: switched OFF in this process")
        return None
    rt["errors"] = 0
    _x_kda_fi_count("pack_taken")
    _x_kda_fi_count("pack_cuts_%d" % min(len(calls) - 1, 3))
    if _X_KDA_FI_OUT_VIEW:
        # See the single-sequence path: the caller consumes this before the next
        # extend overwrites the buffer.
        _x_kda_fi_count("out_view")
        return bout[:, :tokens]
    return bout[:, :tokens].clone()


def _x_kda_fi_enter(
    fi_run,
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log,
    dt_bias,
    lower_bound,
    beta_is_raw,
    track_state,
    track_h_src,
    kwargs,
):
    """Called by extend() when a SGLANG_X_KDA_FI_* variable is set: counters, the
    one-time set-up, and the packed call. Returns the output of the packed call, or
    None: extend() then goes on as before."""
    stat = _x_kda_fi_stat
    rt = _x_kda_fi_rt
    tokens = q.shape[1]
    seqs = query_start_loc.numel() - 1
    short = tokens < _FI_SM120_KDA_MIN_TOKENS
    # Bookkeeping: it must not be able to fail the forward.
    if not rt["broken"]:
        try:
            if not rt["init"]:
                _x_kda_fi_init(fi_run, q.device)
            stat["calls"] += 1
            if stat["calls"] == 200 or stat["calls"] % _X_KDA_FI_STAT_EVERY == 0:
                _x_kda_fi_tick()
            kind = "one_seq" if seqs == 1 else "multi_seq"
            _x_kda_fi_count(kind + "_short" if short else kind)
            if seqs > 1:
                _x_kda_fi_count("multi_seq_n%d" % min(seqs, 5))
        except Exception as e:  # noqa: BLE001
            _x_kda_fi_broken(e)
    if not _x_kda_fi_live["pack"]:
        return None
    if (short or seqs < 2) and (rt["warm"] or tokens < _X_KDA_FI_WARM_TOKENS):
        return None
    if not _x_kda_fi_pack_usable(
        q, k, v, g, beta, A_log, dt_bias, lower_bound, beta_is_raw, kwargs
    ):
        if seqs > 1 and not short:
            _x_kda_fi_count("pack_decline: conditions of the single-sequence path")
        return None
    if not rt["warm"]:
        rt["warm"] = True
        _x_kda_fi_pack_warmup(fi_run, q, beta, ssm_states, A_log, dt_bias, lower_bound)
        if not _x_kda_fi_live["pack"]:
            return None
    if short or seqs < 2:
        return None
    return _x_kda_fi_pack(
        fi_run,
        q,
        k,
        v,
        g,
        beta,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        track_state=track_state,
        track_h_src=track_h_src,
        kwargs=kwargs,
    )


class TritonKDAKernel(LinearAttnKernelBase):
    """Triton-based kernel for KDA (Kimi Delta Attention) linear attention."""

    # XPU has no tvm_ffi CUDA JIT kernel for KDA packed decode; route XPU to the
    # non-packed Triton decode() path (fused_sigmoid_gating_delta_rule_update),
    # the same fallback CPU/NPU use. Batched decode is handled via query_start_loc.
    supports_packed_decode: bool = not is_cpu() and not is_npu() and not is_xpu()
    supports_packed_decode_safe_gate: bool = is_cuda()
    supports_fused_chain_verify: bool = not is_cpu() and not is_npu()
    supports_track_state_snapshot: bool = True

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Packed decode fast path: feed the conv-1d output ``mixed_qkv``
        straight into a single fused Triton kernel that does Q/K/V extraction,
        gate/beta computation, l2-norm, and the recurrent state update.

        Returns output tensor of shape [1, B, HV, V] to match the existing
        decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # KDA ReplaySSM buffered decode: drop-in for the packed decode, same
        # args plus the three per-layer ring caches + the per-row write cursor
        # (and optional radix-track force-flush). Uses the gate-generic kernel
        # with is_kda=True (per-K gate); g_cache is [num_slots, HV, L, K].
        # When any ring tensor / cursor is None (flag off) we fall through to
        # the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            lower_bound is None
            and replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            if lower_bound is not None:
                raise NotImplementedError(
                    "KDA safe gate (lower_bound) is not implemented in the "
                    "ReplaySSM decode kernel; disable --enable-linear-replayssm."
                )
            K = ssm_states.shape[-1]  # ssm_states: [num_slots, HV, V, K]
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a.reshape(B, num_v_heads, K).contiguous(),
                b=b.reshape(B, num_v_heads).contiguous(),
                A_log=A_log.reshape(-1),
                dt_bias=dt_bias.reshape(num_v_heads, K).contiguous(),
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
                is_kda=True,
            )
            return out.transpose(0, 1)

        # a may come in as [B, HV, K] (or [B, 1, HV*K]); b may come in as
        # [B, 1, HV]. Flatten both to the 2D shapes the kernel expects.
        if a.dim() != 2:
            a = a.reshape(B, -1)
        if b.dim() != 2:
            b = b.reshape(B, -1)
        fused_recurrent_kda_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log.reshape(-1),
            dt_bias=dt_bias.reshape(-1),
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            lower_bound=lower_bound,
        )
        # [B, 1, HV, V] -> [1, B, HV, V] view to match existing decode layout.
        return out.transpose(0, 1)

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            lower_bound=lower_bound,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        # fused ReplaySSM ring-write (dense verify only; off elsewhere).
        cache_ring: bool = False,
        replayssm_rawv: Optional[torch.Tensor] = None,
        replayssm_rawk: Optional[torch.Tensor] = None,
        replayssm_g: Optional[torch.Tensor] = None,
        replayssm_beta: Optional[torch.Tensor] = None,
        ring_indices: Optional[torch.Tensor] = None,
        fold_meta: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # KDA MTP / speculative-decode verify via the fused KDA kernel (IS_KDA=True),
        # mirroring the GDN triton verify path. Reads the committed state, writes
        # per-draft-token intermediate states to the scratch buffer, does NOT mutate
        # the committed pool (disable_state_update=True), and handles chain + tree
        # (retrieve_parent_token). The verify kernel for the Triton / CuTe DSL KDA
        # decode backends, and the reference the KDA correctness tests assert against.
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=lower_bound,
            cache_ring=cache_ring,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
            ring_indices=ring_indices,
            fold_meta=fold_meta,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = False,
        return_intermediate_states: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        fi_run = _load_fi_sm120_kda_prefill()
        tokens = q.shape[1]
        track_state = kwargs.get("track_state")
        track_h_src = kwargs.get("track_ssm_h_src")
        if _X_KDA_FI_ANY and not fi_run and not _x_kda_fi_rt["init"]:
            _x_kda_fi_rt["init"] = True
            _x_kda_fi_log().warning(
                "KDA FI: SGLANG_X_KDA_FI_* is set but FlashInfer's SM120 KDA "
                "prefill is not available here: nothing is switched on"
            )
        if _X_KDA_FI_ANY and fi_run:
            x_out = _x_kda_fi_enter(
                fi_run,
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                track_state=track_state,
                track_h_src=track_h_src,
                kwargs=kwargs,
            )
            if x_out is not None:
                return (x_out, None) if return_intermediate_states else x_out
        # Tokens before the chunk-boundary state the prefix cache asks for.
        snapshot_tokens = 0
        if (
            fi_run
            and query_start_loc.numel() == 2
            and tokens >= _FI_SM120_KDA_MIN_TOKENS
            and q.shape[-1] == v.shape[-1] == _FI_SM120_KDA_DIM
            and q.shape[2] == v.shape[2]
            and q.dtype == k.dtype == v.dtype == g.dtype == beta.dtype == torch.bfloat16
            and beta_is_raw
            and A_log is not None
            and dt_bias is not None
            and lower_bound is not None
            and -5.0 <= lower_bound < 0.0
            and not kwargs.get("is_spec_decode")
        ):
            if track_state is not None:
                snapshot_tokens = _fi_sm120_kda_snapshot_tokens(
                    kwargs["track_chunk_idx"]
                )
            elif track_h_src is not None and track_h_src.numel() > 0:
                fi_run = False
            # Both parts of a split extend must be ordinary multi-token calls.
            if track_state is not None and not (
                _FI_SM120_KDA_CHUNK <= snapshot_tokens <= tokens - _FI_SM120_KDA_CHUNK
            ):
                fi_run = False
        else:
            fi_run = False
        if fi_run:
            bq, bk, bv, bg, bbeta, state, bout = _fi_sm120_kda_buffers(
                q, beta, ssm_states
            )
            if _X_KDA_FI_ANY:
                operands = _x_kda_fi_operands(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    (bq, bk, bv, bg, bbeta),
                    tokens,
                    ((0, snapshot_tokens), (snapshot_tokens, tokens)),
                    False,
                )
            else:
                operands = []
                for buf, src in ((bq, q), (bk, k), (bv, v), (bg, g), (bbeta, beta)):
                    operands.append(buf[:, :tokens].copy_(src[:, :tokens]))
            key = (A_log.data_ptr(), dt_bias.data_ptr())
            params = _fi_sm120_kda_params.get(key)
            if params is None:
                params = _fi_sm120_kda_params[key] = (
                    A_log.reshape(-1).float().contiguous(),
                    dt_bias.reshape(-1, _FI_SM120_KDA_DIM).float().contiguous(),
                )
            slot = cache_indices[:1].to(torch.int64)
            # The fused variant keeps the state in the pool's dtype.
            torch.index_select(ssm_states, 0, slot, out=state)
            for start, end in ((0, snapshot_tokens), (snapshot_tokens, tokens)):
                if start == end:
                    continue
                fi_run(
                    q=operands[0][:, start:end],
                    k=operands[1][:, start:end],
                    v=operands[2][:, start:end],
                    g=operands[3][:, start:end],
                    beta=operands[4][:, start:end],
                    A_log=params[0],
                    dt_bias=params[1],
                    lower_bound=float(lower_bound),
                    initial_state=state,
                    final_state=state,
                    output=bout[:, start:end],
                    variant="fused",
                )
                if end == snapshot_tokens:
                    track_state[:1] = state
            ssm_states.index_copy_(0, slot, state)
            if _X_KDA_FI_OUT_VIEW and not torch.cuda.is_current_stream_capturing():
                # The shared buffer itself. The caller's o_norm writes into it in
                # place and o_proj consumes it before the next extend overwrites
                # it: after extend returns, nothing may read the kernel output
                # from this buffer, and nothing may keep the returned tensor
                # beyond the next extend.
                out = bout[:, :tokens]
                _x_kda_fi_count("out_view")
            else:
                out = bout[:, :tokens].clone()
            return (out, None) if return_intermediate_states else out
        if _is_hip:
            out = kda_gfx950_prefill.extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                return_intermediate_states=return_intermediate_states,
                **kwargs,
            )
            if out is not None:
                return out
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=beta_is_raw,
            output_intermediate_states=return_intermediate_states,
            track_state=kwargs.get("track_state"),
            track_chunk_idx=kwargs.get("track_chunk_idx"),
            chunk_indices=kwargs.get("chunk_indices"),
            chunk_offsets=kwargs.get("chunk_offsets"),
        )
