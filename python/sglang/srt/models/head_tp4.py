"""Uniform B1/B2/B3 & mixed-load graph variants: TP4 LM-head, native SWA 256, C1 compact/write."""
from datetime import timedelta
from pathlib import Path
import dataclasses
import time
_SHADOW = "shadow_32k"
import json
import os

import torch
import torch.distributed as dist
import sys
from sglang.srt.models import dplocal

_CAPTURE_C1_32K = os.environ.get("AX41_C1_WIDTH32") == "1"
_C1_NARROW = "single_swa256_32k"
_u375_grid = 0
_u375_grid_b3 = 0
_u375_grid_draft = 0
_early_shared_enabled = False
enabled = os.environ.get("AX41_HEAD_TP4", "0") == "1"
_HEAD_MXFP8_MODE = os.environ.get("AX41_HEAD_TP4_MXFP8", "0").strip().lower()
_head_mxfp8_shard = None  # tuple (w_q [N//P, H] fp8, w_sf uint8, backend str, tiles list)
_HEAD_DRAFT_NVFP4_MODE = os.environ.get("AX41_HEAD_TP4_DRAFT_NVFP4", "0").strip().lower()
_head_draft_nvfp4_shard = None  # tuple (Nvfp4Linear, mode: "resmx"|"w", backend: str)
_HEAD_P2P_LOCAL_TP = os.environ.get("SGLANG_DP_LM_HEAD_LOCAL_TP", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_head_p2p_lm_head = None  # (lm_head_module, (w_q, w_sf, backend)) when SGLANG_DP_LM_HEAD_LOCAL_TP=1
seen = set()
P = 4
N = 129280
H = 5120
group = None
subrank = None
capture = None
capture_rows = None
head_parts = {}
called = []
record = None
rank = None
graph_keys = set()
warmed = set()
head_checks = {}
head_saved = set()
state = None
step = 0
stream = None
rng_seen = set()
rng_saved = {}


c1_policy = 0
sim_slot = 0


def pair_rng(rng):
    import hashlib
    if state is None or state["extend"] or not sim_slot or sim_slot in rng_seen:
        return
    rng_seen.add(sim_slot)
    pair = sim_slot // 100
    state["sim_slot"] = sim_slot
    if pair in rng_saved:
        rng.set_state(rng_saved[pair])
    else:
        rng_saved[pair] = rng.get_state().clone()
    state["sim_start"] = hashlib.sha256(bytes(rng.get_state().tolist())).hexdigest()


_prof_active = None
_prof_remaining = 0
_prof_done = False


def _maybe_step_profiler():
    """Opt-in rank-0 CUDA kernel profiler triggered by $LOG_DIR/prof_trigger.txt (default OFF)."""
    global _prof_active, _prof_remaining, _prof_done
    if rank != 0 or os.environ.get("AX41_T54_PROFILE_ENABLE", "0") != "1":
        return
    log_dir = os.environ.get("LOG_DIR")
    if not log_dir:
        return
    trig = Path(log_dir) / "prof_trigger.txt"
    if _prof_active is None:
        if not trig.is_file():
            return
        try:
            parts = trig.read_text().strip().split()
            tag = parts[0] if parts else "prof"
            steps = int(parts[1]) if len(parts) > 1 else 6
            trig.unlink(missing_ok=True)
        except Exception:
            return
        _prof_remaining = steps
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        )
        prof.__enter__()
        _prof_active = (prof, tag, steps)
    else:
        _prof_remaining -= 1
        if _prof_remaining <= 0:
            prof, tag, steps = _prof_active
            _prof_active = None
            torch.cuda.synchronize()
            prof.__exit__(None, None, None)
            events = prof.key_averages()
            rows = []
            for e in events:
                us = float(getattr(e, "device_time_total", 0.0) or getattr(e, "self_device_time_total", 0.0) or 0.0)
                if us <= 0:
                    continue
                rows.append({
                    "name": e.key,
                    "count": int(e.count),
                    "total_us": round(us, 2),
                    "per_step_us": round(us / max(steps, 1), 2),
                    "avg_us": round(us / max(e.count, 1), 2),
                })
            rows.sort(key=lambda r: r["total_us"], reverse=True)
            out_p = Path(log_dir) / f"kernel_profile_{tag}.json"
            out_p.write_text(json.dumps({
                "tag": tag,
                "steps": steps,
                "total_cuda_ms_per_step": round(sum(r["per_step_us"] for r in rows) / 1000.0, 4),
                "kernels": rows[:80],
            }, indent=2))


def finish():
    global stream
    if not enabled or state is None:
        return
    if state.get("mode") == "DECODE" and not state.get("extend"):
        _maybe_step_profiler()
    log_dir = os.environ.get("LOG_DIR")
    if not log_dir:
        return
    if stream is None:
        stream = open(Path(log_dir) / f"rank{rank}.jsonl", "a", buffering=1)
    state["ended_ns"] = time.perf_counter_ns()
    print(json.dumps(state, separators=(",", ":")), file=stream)


def _emit(kind, **fields):
    if "LOG_DIR" not in os.environ:
        print("AX41_HEAD", kind, rank, fields, flush=True)
        return
    f = Path(os.environ["LOG_DIR"]) / f"head{rank}.jsonl"
    with f.open("a") as out:
        print(json.dumps(dict(kind=kind, rank=rank, **fields)), file=out)


def _trials(m, cpu_group):
    if m == 18:
        # One startup vote across all TP ranks. Keep the collective order identical.
        requested = int(dplocal.HEAD_48_24)
        vote = torch.tensor([requested], dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=cpu_group)
        if vote.item():
            return (2, 3)
    if m == 20:
        return (1, 2, 4)
    if m in (24, 25, 30):
        return (1, 2, 4) if m == 25 else (1, 2, 3, 4)
    return (1, 3) if m in (15, 18) else (1,)


def _mm(y, shard, m, parts):
    if parts == 2 and m == 18:
        assert y.shape == (72, H) and shard.shape == (H, N // P)
        # The cut crosses rank 2. Restore all rows before the 4 x 18 exchange.
        return torch.cat([torch.mm(y[:48], shard), torch.mm(y[48:], shard)], dim=0)
    assert parts == 1 or (parts == 3 and m in (15, 18, 24, 30)) or (parts in (2, 4) and m in (20, 24, 25, 30))
    assert y.shape == (P * m, H) and y.shape[0] % parts == 0
    if parts == 1:
        return torch.mm(y, shard)
    return torch.cat([torch.mm(block, shard) for block in y.chunk(parts, 0)], dim=0)


def _parse_u375_grid(raw: str, name: str) -> int:
    val = int(raw or "0")
    if val != 0 and not (256 <= val <= 312 and val % 2 == 0):
        raise RuntimeError(f"Invalid {name}={raw!r}; expected 0 or even integer in [256, 312]")
    return val


def u375_grid_for(role: str, rows: int, variant: str, *, mixed: bool = False) -> tuple[int, bool]:
    """Return (gridcap, use_early_shared) for a captured graph.

    Preserves legacy M12 behavior (AX41_U375_GRID=304 + AX41_EARLY_SHARED=1 on
    full M12 single_swa256_32k), and enables B3/mixed/draft generalization only
    when AX41_U375_GRID_B3 or AX41_U375_GRID_DRAFT is explicitly set non-zero.
    """
    if role == "target":
        if not mixed and variant == _C1_NARROW and rows == 12 and _u375_grid:
            return _u375_grid, _early_shared_enabled
        target_rows = (12, 18, 24, 30) if dplocal.BS5_ENABLE else ((12, 18, 24) if dplocal.BS4_ENABLE else (12, 18))
        if _u375_grid_b3 and rows in target_rows:
            if mixed:
                return _u375_grid_b3, _early_shared_enabled
            if variant != _SHADOW:
                return _u375_grid_b3, _early_shared_enabled
        if ((dplocal.BS4_ENABLE and rows == 24) or (dplocal.BS5_ENABLE and rows == 30)) and _u375_grid and variant != _SHADOW:
            return _u375_grid, (bool(_early_shared_enabled) and not str(variant).startswith("idle_"))
        return 0, False
    if role == "draft":
        draft_rows = (10, 15, 20, 25) if dplocal.BS5_ENABLE else ((10, 15, 20) if dplocal.BS4_ENABLE else (10, 15))
        if _u375_grid_draft and rows in draft_rows:
            return _u375_grid_draft, _early_shared_enabled
        return 0, False
    return 0, False


def _enter_u375_grid(role: str, rows: int, grid_val: int):
    if not grid_val:
        return None, 0
    from sglang.srt.layers.moe.sm120_fp4_mega import _state, draft_fmt
    if role == "target":
        grid_buf = _state["buffer", "nvfp4"]
    else:
        dfmt = draft_fmt()
        grid_buf = _state[("buffer", dfmt, 1) if dfmt == "nvfp4" else ("buffer", dfmt)]
    if (not dplocal.ENABLED or _head_exchange is None or
            torch.cuda.get_device_capability() != (12, 0) or
            grid_buf.transport != "host_p2p" or grid_buf.world != 16 or grid_buf.shared_expert or
            grid_buf.ext.grid_size(2) != 312 or torch.cuda.get_device_properties(
                torch.cuda.current_device()).multi_processor_count != 156):
        raise RuntimeError(f"U375 gridcap={grid_val} requires EP16 host_p2p native grid 312 ({role} M{rows})")
    target_rows = (12, 18, 24, 30) if dplocal.BS5_ENABLE else ((12, 18, 24) if dplocal.BS4_ENABLE else (12, 18))
    draft_rows = (10, 15, 20, 25) if dplocal.BS5_ENABLE else ((10, 15, 20) if dplocal.BS4_ENABLE else (10, 15))
    if role == "target" and rows not in target_rows:
        raise RuntimeError(f"Unsupported target rows {rows} for U375 gridcap")
    if role == "draft" and rows not in draft_rows:
        raise RuntimeError(f"Unsupported draft rows {rows} for U375 gridcap")
    grid_ext = grid_buf.ext
    previous_grid = grid_ext.set_u375_gridcap(grid_val)
    if previous_grid:
        grid_ext.set_u375_gridcap(previous_grid)
        raise RuntimeError("Nested grid selection")
    return grid_ext, previous_grid


def init(model):
    global group, subrank, rank, _u375_grid, _u375_grid_b3, _u375_grid_draft, _early_shared_enabled
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    if group is not None:
        return
    if not enabled:
        if p.tp_size == 16 and p.pp_size == 1 and p.enable_dp_lm_head:
            rank = dist.get_rank()
            with torch.inference_mode(False):
                dplocal.init(sys.modules[__name__], p, model.lm_head.weight)
        return
    assert p.attn_tp_size == 1 and p.tp_size == 16 and p.pp_size == 1 and p.enable_dp_lm_head
    rank = dist.get_rank()
    assert dist.get_world_size() == 16 and rank == p.tp_rank
    with torch.inference_mode(False):
        grid_group = p.tp_group.cpu_group
        if dist.get_backend(grid_group) != "gloo" or dist.get_process_group_ranks(grid_group) != list(range(16)):
            raise RuntimeError("U375 grid control requires an EP16 Gloo group")
        grids = [None] * 16
        request = (
            os.getenv("AX41_U375_GRID", "0"),
            os.getenv("AX41_EARLY_SHARED", "0"),
            os.getenv("AX41_U375_GRID_B3", "0"),
            os.getenv("AX41_U375_GRID_DRAFT", "0"),
        )
        dist.all_gather_object(grids, request, group=grid_group)
        if len(set(grids)) != 1:
            raise RuntimeError(f"Inconsistent U375 grid and shared expert settings {grids!r}")
        g_main, es_flag, g_b3, g_draft = grids[0]
        if es_flag not in ("0", "1"):
            raise RuntimeError(f"Invalid AX41_EARLY_SHARED={es_flag!r}")
        _u375_grid = _parse_u375_grid(g_main, "AX41_U375_GRID")
        _u375_grid_b3 = _parse_u375_grid(g_b3, "AX41_U375_GRID_B3")
        _u375_grid_draft = _parse_u375_grid(g_draft, "AX41_U375_GRID_DRAFT")
        _early_shared_enabled = es_flag == "1"
        if (_u375_grid > 0) != _early_shared_enabled and not _u375_grid_b3 and not _u375_grid_draft:
            raise RuntimeError(f"Inconsistent U375 grid and shared expert settings {grids[0]!r}")
        dplocal.init(sys.modules[__name__], p, model.lm_head.weight)
        from sglang.srt.models import m18_move6
        if m18_move6.ENABLED:
            from sglang.srt.layers.moe.sm120_fp4_mega import _state as _u375_state
            m18_move6.verify_startup(_u375_state["buffer", "nvfp4"], rank)
    for start in range(0, 16, P):
        ranks = list(range(start, start + P))
        mesh = dist.new_group(ranks=ranks, backend="nccl", timeout=timedelta(seconds=90))
        if rank in ranks:
            group = mesh
            subrank = dist.get_rank(mesh)
    assert subrank == rank % P
    from sglang.srt.models import decodeproj
    # No additional low-precision weights or projection hooks in either arm.
    assert not decodeproj.installed
    w = model.lm_head.weight
    assert w.shape == (N, H) and w.dtype == torch.bfloat16
    _emit("group", group_size=P, subrank=subrank, start=rank // P * P,
          weight=list(w.shape), dtype=str(w.dtype), device=str(w.device))
    # Allocate NCCL channels before the serving graph allocator is active.
    with torch.inference_mode(False):
        gen = torch.Generator(device=w.device).manual_seed(20260707 + rank)
        cpu_group = p.tp_group.cpu_group
        assert dist.get_backend(cpu_group) == "gloo" and dist.get_world_size(cpu_group) == 16
        rows_list = (10, 12, 15, 18, 20, 24, 25, 30, 5, 6) if (dplocal.ENABLED and dplocal.BS5_ENABLE) else ((10, 12, 15, 18, 20, 24, 5, 6) if (dplocal.ENABLED and dplocal.BS4_ENABLE) else ((10, 12, 15, 18, 5, 6) if dplocal.ENABLED else (10, 12, 15, 18)))
        for m in rows_list:
            x = torch.randn((m, H), device=w.device, dtype=w.dtype, generator=gen)
            for parts in _trials(m, cpu_group):
                if trial(x, w.detach(), parts, cpu_group):
                    head_parts[m] = parts
                    break
            else:
                raise ValueError(f"No bitwise resident-weight TP4 projection for {m} rows")
        if dplocal.ENABLED:
            for width in (5, 6):
                for size in dplocal.FULL_SIZES:
                    full = torch.randn((size * width, H), device=w.device, dtype=w.dtype, generator=gen)
                    for local in range(1, size):
                        m = local * width
                        # Compare the group's smaller projection with a padded
                        # full-vocabulary GEMM, using the same resident weights.
                        if not trial(full[:m], w.detach(), head_parts[m], cpu_group, full):
                            raise ValueError(f"TP4 compact rows {m}/{len(full)} disagree with parent BF16")
        _prepare_head_pipe(w.detach())
        _prepare_head_mxfp8(w.detach(), cpu_group)
        _prepare_head_draft_nvfp4(w.detach(), cpu_group)
        _prepare_head_p2p_local_tp(model.lm_head, w.detach(), cpu_group)
        from sglang.srt.models import t21_proj
        if t21_proj.target_enabled():
            t21_proj.install_target(model, _emit)
        if t21_proj.shared_enabled():
            t21_proj.install_target_shared(model, _emit)
        if os.environ.get("SGLANG_OPT_SM120_GROUPED_WO_A", "0") == "1":
            from sglang.kernels.ops.gemm.dsv4_wo_a import ensure_sm120_woa_workspace
            ensure_sm120_woa_workspace(w.device)
        if os.environ.get("SGLANG_OPT_FUSED_MHC", "0") == "1":
            from sglang.kernels.ops.layernorm.mhc import ensure_sm120_mhc_workspace
            ensure_sm120_mhc_workspace(w.device)


def _head_draft_nvfp4_active_for(role: str) -> bool:
    return role == "draft" and _head_draft_nvfp4_shard is not None


def _prepare_head_draft_nvfp4(w, cpu_group):
    global _head_draft_nvfp4_shard
    modes = [None] * 16
    dist.all_gather_object(modes, _HEAD_DRAFT_NVFP4_MODE, group=cpu_group)
    if len(set(modes)) != 1:
        raise RuntimeError(f"Inconsistent AX41_HEAD_TP4_DRAFT_NVFP4 across ranks: {modes!r}")
    if _HEAD_DRAFT_NVFP4_MODE in ("", "0", "false", "off", "none"):
        _head_draft_nvfp4_shard = None
        return
    if _HEAD_DRAFT_NVFP4_MODE not in ("1", "true", "on", "resmx", "w", "plain"):
        raise ValueError(f"Unsupported AX41_HEAD_TP4_DRAFT_NVFP4={_HEAD_DRAFT_NVFP4_MODE!r}")
    from sglang.srt.models import dp4linear, t21_proj

    mode = "w" if _HEAD_DRAFT_NVFP4_MODE in ("w", "plain") else "resmx"
    shard_bf16 = w.chunk(P, 0)[subrank].contiguous()  # [32320, 5120]
    n_s, k_s = shard_bf16.shape
    assert n_s % 64 == 0 and k_s % 128 == 0, (n_s, k_s)
    # Conservative amax bound for normalized draft hidden states before lm_head
    amax = float(os.environ.get("AX41_HEAD_TP4_DRAFT_NVFP4_AMAX", "24.0"))
    orig = dp4linear.Nvfp4Linear.prepare(shard_bf16, amax)
    if mode == "resmx":
        w_q, s_q = t21_proj._pack_flex(shard_bf16, orig.w_mul, 0)
        q = dataclasses.replace(orig, weight=w_q, scales=s_q.view_as(orig.scales))
    else:
        q = orig
    backend = "cute-dsl"
    # Warm up FlashInfer cute-dsl kernels for all draft TP4 row counts (20, 40, 60[, 80])
    draft_warm_rows = (20, 40, 60, 80, 100) if dplocal.BS5_ENABLE else ((20, 40, 60, 80) if dplocal.BS4_ENABLE else (20, 40, 60))
    for rows in draft_warm_rows:
        dummy = torch.randn((rows, k_s), device=w.device, dtype=torch.bfloat16)
        _ = _mm_draft_nvfp4_with(dummy, q, mode, backend)
    gen = torch.Generator(device=w.device).manual_seed(20260707 + rank)
    y_chk = torch.randn((60, k_s), device=w.device, dtype=torch.bfloat16, generator=gen) * 1.5
    ref = torch.mm(y_chk, shard_bf16.T)
    got = _mm_draft_nvfp4_with(y_chk, q, mode, backend)
    cos = float(torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0))
    rel = float(torch.linalg.norm(ref.float() - got.float()) / (torch.linalg.norm(ref.float()) + 1e-12))
    assert cos > 0.990 and torch.isfinite(got).all().item(), (cos, rel)
    _head_draft_nvfp4_shard = (q, mode, backend)
    _emit(
        "head_draft_nvfp4",
        mode=mode,
        backend=backend,
        amax=amax,
        shard_shape=[n_s, k_s],
        cos_sim=round(cos, 6),
        rel_l2=round(rel, 6),
    )


def _mm_draft_nvfp4_with(y, q, mode: str, backend: str):
    if mode == "resmx":
        from sglang.srt.models import t21_proj
        m = y.shape[0]
        a, s = t21_proj._pack_flex(y, q.a_mul, 2)
        out2 = q._gemm(a, s, q.weight, q.scales, backend=backend)
        return t21_proj._resmx_add(out2, m)
    from sglang.srt.models import dp4linear
    a, s = dp4linear.pack(y, q.a_mul)
    return q._gemm(a, s, q.weight, q.scales, backend=backend)


def _mm_draft_nvfp4(y):
    q, mode, backend = _head_draft_nvfp4_shard
    return _mm_draft_nvfp4_with(y, q, mode, backend)


def _head_mxfp8_active_for(role: str) -> bool:
    if _head_mxfp8_shard is None:
        return False
    if _HEAD_MXFP8_MODE in ("1", "true", "on", "both", "mxfp8"):
        return True
    if _HEAD_MXFP8_MODE in ("draft_only", "draft"):
        return role == "draft"
    if _HEAD_MXFP8_MODE in ("target_only", "target"):
        return role == "target"
    return False


def _prepare_head_mxfp8(w, cpu_group):
    global _head_mxfp8_shard
    modes = [None] * 16
    dist.all_gather_object(modes, _HEAD_MXFP8_MODE, group=cpu_group)
    if len(set(modes)) != 1:
        raise RuntimeError(f"Inconsistent AX41_HEAD_TP4_MXFP8 across ranks: {modes!r}")
    if _HEAD_MXFP8_MODE in ("", "0", "false", "off", "none"):
        _head_mxfp8_shard = None
        return
    if _HEAD_MXFP8_MODE not in ("1", "true", "on", "both", "mxfp8", "draft_only", "draft", "target_only", "target"):
        raise ValueError(f"Unsupported AX41_HEAD_TP4_MXFP8={_HEAD_MXFP8_MODE!r}")
    from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize

    shard_bf16 = w.chunk(P, 0)[subrank].contiguous()  # [32320, 5120]
    n_s, k_s = shard_bf16.shape
    assert n_s % 64 == 0 and k_s % 128 == 0, (n_s, k_s)
    w_q, w_sf_lin = mxfp8_quantize(shard_bf16, is_sf_swizzled_layout=False)
    w_sf = block_scale_interleave(
        w_sf_lin.view(torch.uint8).reshape(n_s, k_s // 32).contiguous()
    ).contiguous()
    backend = "b12x"
    # Warm up FlashInfer b12x 1-shot kernels outside CUDA graph capture for all TP4 row counts
    mxfp8_warm_rows = (20, 24, 40, 48, 60, 72, 80, 96, 100, 120) if dplocal.BS5_ENABLE else ((20, 24, 40, 48, 60, 72, 80, 96) if dplocal.BS4_ENABLE else (20, 24, 40, 48, 60, 72))
    for rows in mxfp8_warm_rows:
        dummy = torch.randn((rows, k_s), device=w.device, dtype=torch.bfloat16)
        hq, hsf = mxfp8_quantize(dummy, is_sf_swizzled_layout=True, alignment=32)
        _ = mm_mxfp8(hq, w_q.t(), hsf, w_sf, out_dtype=torch.bfloat16, backend=backend)
    # Check numerical sanity on real resident shard
    gen = torch.Generator(device=w.device).manual_seed(20260707 + rank)
    y_chk = torch.randn((72, k_s), device=w.device, dtype=torch.bfloat16, generator=gen)
    ref = torch.mm(y_chk, shard_bf16.T)
    hq, hsf = mxfp8_quantize(y_chk, is_sf_swizzled_layout=True, alignment=32)
    got = mm_mxfp8(hq, w_q.t(), hsf, w_sf, out_dtype=torch.bfloat16, backend=backend)
    cos = float(torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0))
    rel = float(torch.linalg.norm(ref.float() - got.float()) / (torch.linalg.norm(ref.float()) + 1e-12))
    assert cos > 0.998 and torch.isfinite(got).all().item(), (cos, rel)
    _head_mxfp8_shard = (w_q, w_sf, backend, [])
    _emit("head_mxfp8", mode=_HEAD_MXFP8_MODE, backend=backend, shard_shape=[n_s, k_s], cos_sim=round(cos, 6), rel_l2=round(rel, 6), oneshot_b2=True)


def _mm_mxfp8(y):
    from flashinfer import mm_mxfp8, mxfp8_quantize

    w_q, w_sf, backend, _ = _head_mxfp8_shard
    hq, hsf = mxfp8_quantize(y, is_sf_swizzled_layout=True, alignment=32)
    return mm_mxfp8(hq, w_q.t(), hsf, w_sf, out_dtype=torch.bfloat16, backend=backend)


def _prepare_head_p2p_local_tp(lm_head_mod, w, cpu_group):
    """Initialize T47 D2 intra-node CE P2P MXFP8 lm_head outside CUDA Graph capture."""
    global _head_p2p_lm_head
    flags = [None] * 16
    dist.all_gather_object(flags, _HEAD_P2P_LOCAL_TP, group=cpu_group)
    if len(set(flags)) != 1:
        raise RuntimeError(f"Inconsistent SGLANG_DP_LM_HEAD_LOCAL_TP across ranks: {flags!r}")
    if not _HEAD_P2P_LOCAL_TP:
        _head_p2p_lm_head = None
        return
    from flashinfer import block_scale_interleave, mxfp8_quantize
    from sglang.kernels.ops.gemm.sm120_intra_node_lm_head import (
        warmup_intra_node_mxfp8_lm_head,
    )

    n_full, k_full = w.shape
    w_q, w_sf_lin = mxfp8_quantize(w.contiguous(), is_sf_swizzled_layout=False)
    w_sf = block_scale_interleave(
        w_sf_lin.view(torch.uint8).reshape(n_full, k_full // 32).contiguous()
    ).contiguous()
    cache = (w_q, w_sf, "b12x")
    lm_head_mod._mxfp8_weight_cache = cache
    warm_ms = (5, 6, 10, 12, 15, 18, 20, 24, 25, 30) if dplocal.BS5_ENABLE else (
        (5, 6, 10, 12, 15, 18, 20, 24) if dplocal.BS4_ENABLE else (5, 6, 10, 12, 15, 18)
    )
    ok_all = True
    for m in warm_ms:
        dummy = torch.zeros((m, k_full), device=w.device, dtype=torch.bfloat16)
        if not warmup_intra_node_mxfp8_lm_head(dummy, lm_head_mod, cache, force_4g=False):
            ok_all = False
            break
        if m <= 16 and not warmup_intra_node_mxfp8_lm_head(dummy, lm_head_mod, cache, force_4g=True):
            ok_all = False
            break
    votes = [None] * 16
    dist.all_gather_object(votes, ok_all, group=cpu_group)
    if all(votes):
        _head_p2p_lm_head = (lm_head_mod, cache)
        _emit("head_p2p_local_tp", active=True, warm_ms=list(warm_ms), backend="b12x")
    else:
        _head_p2p_lm_head = None
        _emit("head_p2p_local_tp", active=False, votes=votes)


# Keep K intact. These four output tiles were checked for both B2 graph shapes.
_HEAD_TILES = (8192, 8192, 8192, 7744)
_head_exchange = None


def _prepare_head_pipe(w):
    global _head_exchange
    ready = (
        os.getenv("AX41_HEAD_PIPE") == "1" and (P, N, H) == (4, 129280, 5120)
        and w.is_cuda and w.dtype == torch.bfloat16 and w.shape == (N, H)
        and w.is_contiguous() and w.data_ptr() % 128 == 0
        and torch.cuda.get_device_capability(w.device) == (12, 0)
    )
    if ready:
        # torch.mm can select split-K for different N values. Probe the actual
        # resident shard before capture, using a private RNG and both row counts.
        gen = torch.Generator(device=w.device).manual_seed(20260707)
        shard = w.chunk(P, 0)[subrank].T
        for rows in (40, 48):
            y = torch.randn((rows, H), device=w.device, dtype=w.dtype, generator=gen)
            ref = torch.mm(y, shard)
            tiles = [torch.mm(y, block) for block in shard.split(_HEAD_TILES, dim=1)]
            if not torch.equal(ref.view(torch.int16), torch.cat(tiles, dim=1).view(torch.int16)):
                ready = False
                break
    # All ranks must agree on the number and order of collectives, even if
    # environment settings or the local arithmetic check differ. Startup only.
    vote = torch.tensor(int(ready), device=w.device, dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    _head_exchange = torch.cuda.Stream(device=w.device) if vote.item() else None
    _emit("head_pipe", active=_head_exchange is not None, local_ready=ready)


def _project_head_pipe(y, shard, m):
    compute = torch.cuda.current_stream(y.device)
    result = y.new_empty((m, P, N // P))
    sends = []
    # wait_stream records a fresh event on the producer. Keep every send
    # alive until the compute stream joins the exchange and layout work.
    for block, column in zip(shard.split(_HEAD_TILES, 1), result.split(_HEAD_TILES, 2)):
        z = torch.mm(y, block)
        sends.append(z)
        _head_exchange.wait_stream(compute)
        with torch.cuda.stream(_head_exchange):
            v = torch.empty_like(z)
            dist.all_to_all_single(v, z, group=group)
            column.copy_(v.view(P, m, -1).transpose(0, 1))
    compute.wait_stream(_head_exchange)
    return result.view(m, N)


def trial(x, w, parts, cpu_group, padded=None):
    """Real resident BF16 weights. No collective, timer or checker added to ordinary graphs."""
    ops = ('plain', 'gather', 'mm', 'exchange', 'layout')
    samples = []
    m = x.shape[0]
    for i in range(10):
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        stamp = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        stamp[0].record()
        ref = torch.mm(x, w.T) if padded is None else torch.mm(padded, w.T)[:m]
        stamp[1].record()
        y = x.new_empty((P * m, H))
        dist.all_gather_into_tensor(y, x, group=group)
        stamp[2].record()
        shard = w.chunk(P, 0)[subrank].T
        z = _mm(y, shard, m, parts)
        stamp[3].record()
        v = torch.empty_like(z)
        dist.all_to_all_single(v, z, group=group)
        stamp[4].record()
        got = v.view(P, m, -1).transpose(0, 1).contiguous().view(m, N)
        stamp[5].record()
        stamp[5].synchronize()
        if i >= 2:
            samples.append(dict(zip(ops, [a.elapsed_time(b) * 1e3 for a, b in zip(stamp, stamp[1:])])))
    bad = int((ref.view(torch.int16) != got.view(torch.int16)).sum())
    mismatch = torch.tensor([bad], dtype=torch.int64, device="cpu")
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=cpu_group)
    ok = mismatch.item() == 0
    kind = "check" if ok else "reject"
    if padded is not None:
        kind = "compact_" + kind
    _emit(
        kind,
        m=m,
        bad=bad,
        max_bad=mismatch.item(),
        physical_rows=m if padded is None else len(padded),
        parts=parts,
        total=got.numel(),
        samples=samples,
    )
    return ok


def project(x, w, role):
    if capture != role:
        return None
    m = x.shape[0]
    allowed_m = (
        ((5, 10, 15, 20, 25) if role == "draft" else (6, 12, 18, 24, 30))
        if dplocal.BS5_ENABLE
        else (
            ((5, 10, 15, 20) if role == "draft" else (6, 12, 18, 24))
            if dplocal.BS4_ENABLE
            else ((5, 10, 15) if role == "draft" else (6, 12, 18))
        )
    )
    assert m == capture_rows and m in allowed_m
    assert x.shape == (m, H) and x.dtype == w.dtype == torch.bfloat16 and w.shape == (N, H)
    full = x
    if dplocal.capturing:
        m = dplocal.head_rows(dplocal.capturing, capture_rows, role)
        if not m:
            if torch.cuda.is_current_stream_capturing():
                called.append(role)
            return full.new_zeros((capture_rows, N))
        x = full[:m]
    x = x.contiguous()
    from sglang.srt.models import decodeproj as dp
    variant = dp.swa_variant
    use_p2p_local_tp = (
        _head_p2p_lm_head is not None
        and variant not in ("check_head", "check_swa256")
        and torch.cuda.is_current_stream_capturing()
    )
    # Note: In mixed-load graphs (`dplocal.capturing`), all 4 ranks inside a
    # TP4 NUMA group (`group`, size P=4) share the exact same `m` (by dplocal
    # group contract), while the OTHER 4-GPU NUMA group on the same 8-GPU node
    # can have a DIFFERENT `m`!
    # Therefore:
    # - Full uniform graphs (`not dplocal.capturing`): all 8 local GPUs share
    #   identical `m = capture_rows`, so BOTH 8G (m<=16) and 4G (m>=18) plans
    #   are 100% lockstep-safe (`force_4g=False`).
    # - Mixed-load graphs (`dplocal.capturing`): ALWAYS force 4G intra-socket
    #   plans (`force_4g=True`, covering every m in 5..30) so all 4 ranks of
    #   each NUMA socket execute lockstep CE P2P and NEVER synchronize with the
    #   other NUMA socket (which may be running a different `m` or `empty`!).
    if use_p2p_local_tp:
        from sglang.kernels.ops.gemm.sm120_intra_node_lm_head import (
            maybe_intra_node_mxfp8_lm_head,
        )
        lm_mod, p2p_cache = _head_p2p_lm_head
        p2p_out = maybe_intra_node_mxfp8_lm_head(
            x, lm_mod, p2p_cache, force_4g=bool(dplocal.capturing)
        )
        if p2p_out is not None:
            called.append(role)
            if m < capture_rows:
                restored = full.new_zeros((capture_rows, N))
                restored[:m].copy_(p2p_out)
                return restored
            return p2p_out
    y = x.new_empty((P * m, H))
    dist.all_gather_into_tensor(y, x, group=group)
    shard = w.chunk(P, 0)[subrank].T
    use_draft_nvfp4 = _head_draft_nvfp4_active_for(role)
    use_mxfp8 = (not use_draft_nvfp4) and _head_mxfp8_active_for(role)
    if not use_mxfp8 and not use_draft_nvfp4 and _head_exchange is not None and not dplocal.capturing and (role, variant, m) in (
        ("target", "single_swa256", 12), ("draft", "head_single", 10)
    ):
        result = _project_head_pipe(y, shard, m)
    else:
        if use_draft_nvfp4:
            z = _mm_draft_nvfp4(y)
        elif use_mxfp8:
            z = _mm_mxfp8(y)
        elif variant in dp.SINGLE:
            z = _mm(y, shard, m, head_parts[m])
        else:
            z = torch.cat([torch.mm(block, shard) for block in y.chunk(2, 0)], dim=0)
        v = torch.empty_like(z)
        dist.all_to_all_single(v, z, group=group)
        result = v.view(P, m, -1).transpose(0, 1).contiguous().view(m, N)
    if variant in ("check_head", "check_swa256"):
        split = torch.cat([torch.mm(b, shard) for b in y.chunk(2, 0)], dim=0)
        old = torch.empty_like(split)
        dist.all_to_all_single(old, split, group=group)
        old = old.view(P, m, -1).transpose(0, 1).contiguous().view(m, N)
        plain = torch.mm(x, w.T)
        def diff(a, b):
            return (a.view(torch.int16) != b.view(torch.int16)).sum()
        counts = torch.stack((diff(z, split), diff(result, old), diff(result, plain),
                              (~torch.isfinite(result)).sum(), (~torch.isfinite(x)).sum(),
                              (result.argmax(1) != old.argmax(1)).sum(), (x != 0).sum()))
        if torch.cuda.is_current_stream_capturing():
            head_checks[role] = (counts, x.clone())
    if torch.cuda.is_current_stream_capturing():
        called.append(role)
    elif (role, m, variant, capture_rows) not in warmed:
        ref = torch.mm(full, w.T)[:m]
        if use_draft_nvfp4:
            cos = float(torch.nn.functional.cosine_similarity(ref.float().flatten(), result.float().flatten(), dim=0))
            _emit("warm_draft_nvfp4", role=role, variant=variant, m=m, cos_sim=round(cos, 6), total=result.numel())
            warmed.add((role, m, variant, capture_rows))
            if not (torch.isfinite(result).all().item() and (cos > 0.985 or float(ref.float().abs().max()) == 0.0)):
                raise ValueError(f"Captured-head draft NVFP4 warmup invalid: cos={cos}")
        elif use_mxfp8:
            cos = float(torch.nn.functional.cosine_similarity(ref.float().flatten(), result.float().flatten(), dim=0))
            _emit("warm_mxfp8", role=role, variant=variant, m=m, cos_sim=round(cos, 6), total=result.numel())
            warmed.add((role, m, variant, capture_rows))
            if not (torch.isfinite(result).all().item() and (cos > 0.99 or float(ref.float().abs().max()) == 0.0)):
                raise ValueError(f"Captured-head MXFP8 warmup invalid: cos={cos}")
        else:
            bad = int((ref.view(torch.int16) != result.view(torch.int16)).sum())
            _emit("warm", role=role, variant=variant, bad=bad, total=result.numel())
            warmed.add((role, m, variant, capture_rows))
            if bad:
                raise ValueError("Captured-head warmup disagrees with local BF16")
    if m < capture_rows:
        restored = full.new_zeros((capture_rows, N))
        restored[:m].copy_(result)
        return restored
    return result


def extra(runner, key, run_once, hook, n):
    global capture, capture_rows
    if not enabled or not runner.capture_forward_mode.is_target_verify() or key.size not in dplocal.SIZES or runner.ragged_verify_mode:
        return
    role = "draft" if runner.model_runner.is_draft_worker else "target"
    assert group is not None and key.variant_label is None
    assert runner.captured_req_width == (5 if role == "draft" else 6)
    assert n == key.size * runner.captured_req_width
    if dplocal.ENABLED:
        dplocal.extra(sys.modules[__name__], runner, key, run_once, hook, n)
    if key.size == 1:
        return
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    from sglang.srt.models import u375_capture
    from sglang.kernels.ops.attention import b3att18
    assert scoring._C1_REQUESTED
    use_slots = role == "target" and key.attention_variant == "candidate_filtered"
    from sglang.srt.models import decodeproj
    variants = decodeproj.variants(role, key)
    has_bs3 = 3 in runner.capture_bs
    if use_slots and _CAPTURE_C1_32K and runner.captured_req_width == 6:
        variants = (*variants, _C1_NARROW)
        if key.size == (3 if has_bs3 else 2) and os.environ.get("AX41_SKIP_SHADOW", "0") != "1":
            variants = (*variants, _SHADOW)
    if role == "target" and runner.captured_req_width == 6 and (
        (dplocal.MLA_CPB5 and key.size == 3) or (dplocal.BS4_CPB5 and key.size == 4) or (dplocal.BS5_CPB5 and key.size == 5)
    ):
        variants = (*variants, *b3att18.full_variants(key.attention_variant, _CAPTURE_C1_32K))
    for variant in variants:
        candidate = dataclasses.replace(key, variant_label=variant)
        is_cpb5 = variant in b3att18.PRIVATE
        is_narrow = variant in (_C1_NARROW, _SHADOW, "cpb5_32k")
        try:
            called.clear()
            capture = role
            capture_rows = n
            scoring._C1_ROWS = n if use_slots else None
            scoring._C1_WIDTH32 = is_narrow
            scoring._C1_COMPACT = dplocal.COMPACT and use_slots and variant != _SHADOW
            scoring._C1_L20_PAGED = dplocal.L20_PAGED and use_slots and variant != _SHADOW
            scoring._C1_WRITE18 = dplocal.WRITE18 and (n == 18 or (dplocal.BS4_ENABLE and n == 24) or (dplocal.BS5_ENABLE and n == 30)) and is_narrow
            scoring._c1_write_trace = [] if (dplocal.WRITE18 and (n == 18 or (dplocal.BS4_ENABLE and n == 24) or (dplocal.BS5_ENABLE and n == 30)) and use_slots) else None
            scoring.c1shadow.enabled = variant == _SHADOW
            scoring.c1shadow.same_width = scoring._C1_WRITE18
            b3att18.capturing_cpb5 = is_cpb5
            decodeproj.begin("single_swa256" if (is_narrow or is_cpb5) else variant)
            scoring._DIRECT_C1 = use_slots
            u375_capture.begin_capture(role, candidate)
            scoring._c1_trace = []
            from sglang.srt.models import early_shared, m18_move6, t11_route_probe
            move6_on = m18_move6.begin_capture(role, variant, n)
            t11_route_probe.begin_capture(role, n)
            if move6_on:
                grid_val = 0
                use_early = bool(m18_move6.EARLY_SHARED)
            else:
                grid_val, use_early = u375_grid_for(role, n, variant, mixed=False)
            if grid_val and role == "target" and variant == _C1_NARROW and n == 12:
                if not use_slots or not scoring._C1_WRITE:
                    raise RuntimeError("U375 M12 narrow graph requires filtered C1 write")
            grid_ext, previous_grid = _enter_u375_grid(role, n, grid_val)
            try:
                tok_early = early_shared.enabled.set(use_early)
                tok_draft = early_shared.allow_draft.set(use_early and role == "draft")
                try:
                    runner.backend.capture_one(candidate, run_once, capture_inputs=None, post_warmup_hook=hook)
                finally:
                    early_shared.allow_draft.reset(tok_draft)
                    early_shared.enabled.reset(tok_early)
            finally:
                if grid_ext is not None:
                    grid_ext.set_u375_gridcap(previous_grid)
                move6_layers = m18_move6.end_capture()
                t11_route_probe.end_capture()
            if move6_on and move6_layers != list(range(40)):
                raise RuntimeError(f"M18 MOVE6 captured incomplete layers for {candidate}: {len(move6_layers)}")
            if move6_on:
                _emit(
                    "move6_capture",
                    key=str(candidate),
                    rows=n,
                    layers=len(move6_layers),
                    coop=m18_move6.COOP,
                    grid=m18_move6.GRID,
                    early_shared=use_early,
                    cpb5=is_cpb5,
                )
            assert called == [role], (role, called)
            if scoring.c1shadow.enabled:
                scoring.c1shadow.check_capture()
            if scoring._c1_write_trace is not None:
                expected_w = [[20, n, "direct"]] + [[l, n, "map"] for l in (24, 28, 32, 36)]
                if scoring._c1_write_trace != (expected_w if scoring._C1_WRITE18 else []):
                    raise RuntimeError(f"Unexpected C1 writes for {candidate}: {scoring._c1_write_trace}")
                _emit("c1_write18", key=str(candidate), writes=scoring._c1_write_trace)
            if is_cpb5:
                assert role == "target" and n in ((18, 24, 30) if dplocal.BS5_CPB5 else ((18, 24) if dplocal.BS4_CPB5 else (18,)))
                assert (key.size, variant) not in b3att18.keys
                b3att18.keys[(key.size, variant)] = candidate
            else:
                graph_keys.add((role, candidate))
            sampled = u375_capture._active
            seen_layers = list(u375_capture.probe.layers) if sampled else []
            _emit(
                "cpb_capture" if is_cpb5 else "capture",
                single=head_parts[n] == 1,
                head_parts=head_parts[n],
                role=role,
                key=str(candidate),
                rows=n,
                u375_grid=m18_move6.GRID if move6_on else grid_val,
                move6=move6_on,
                early_shared=use_early,
                head_mxfp8=_head_mxfp8_active_for(role),
                c1=scoring._c1_trace,
                stamp_layers=seen_layers,
                projection_calls=decodeproj.check(),
                swa_calls=decodeproj.swa_check(candidate, role),
            )
            if sampled:
                assert seen_layers == list(range(40)), seen_layers
            if use_slots:
                assert len(scoring._c1_trace) == 5, scoring._c1_trace
                width = scoring._C1_LIMIT if scoring._C1_WIDTH32 else 1048843
                assert scoring._c1_trace == dplocal.expected_c1(
                    n, width, scoring._C1_COMPACT, scoring._C1_L20_PAGED
                ), scoring._c1_trace
        finally:
            from sglang.srt.models import m18_move6, t11_route_probe
            m18_move6.end_capture()
            t11_route_probe.end_capture()
            decodeproj.begin("head_tp4")
            u375_capture.end_capture()
            b3att18.capturing_cpb5 = False
            scoring._c1_trace = None
            scoring.c1shadow.enabled = False
            scoring.c1shadow.same_width = False
            scoring._C1_WRITE18 = False
            scoring._c1_write_trace = None
            scoring._C1_WIDTH32 = False
            scoring._C1_COMPACT = False
            scoring._C1_L20_PAGED = False
            scoring._DIRECT_C1 = False
            capture = None
            capture_rows = None
            scoring._C1_ROWS = None


def begin(batch):
    global record, state, step
    if not enabled:
        record = False
        state = None
        return
    step += 1
    state = dict(
        step=step,
        rids=[r.rid for r in batch.reqs],
        mode=batch.forward_mode.name,
        extend=bool(batch.is_extend_in_batch),
        tp4=bool(enabled and getattr(batch, "head_tp4", False)),
    )
    state["direct"] = bool(getattr(batch, "direct_c1", False))
    state["cpb5_ok"] = bool(getattr(batch, "cpb5_ok", False))
    global sim_slot, c1_policy
    if getattr(batch, "sim_slot", 0):
        sim_slot = batch.sim_slot
        c1_policy = batch.c1_policy
    step_policy = c1_policy
    if dplocal.ENABLED:
        p = getattr(batch, "dp_local", None)
        state["dp_local"] = p
        if p and p["full"] and dplocal.STATIC_C1:
            # Set only the current synchronized batch so real PD (PREBUILT -> DECODE)
            # selects bounded 32K full graphs even without a prior EXTEND step,
            # while never clobbering simulator-controlled trial policy when set.
            if not sim_slot:
                step_policy = 1
        elif p and not p["full"]:
            assert p["local"] == len(batch.reqs)
            assert batch.forward_mode.is_idle() == (p["local"] == 0)
    state.update(c1_policy=step_policy, trial_slot=sim_slot)
    state["begin_ns"] = time.perf_counter_ns()
    state["mode_option"] = getattr(batch, "admit_mode", 0)
    if state["extend"]:
        state["rows"] = getattr(batch, "extend_num_tokens", 0)
    record = bool(enabled and getattr(batch, "head_tp4", False))
    if dplocal.ENABLED and state.get("dp_local") and not state["dp_local"]["full"]:
        return
    if record:
        assert batch.forward_mode.is_decode() and len(batch.reqs) in dplocal.FULL_SIZES
        if _CAPTURE_C1_32K:
            from sglang.srt.speculative.dspark_components.dspark_verify import candidate_request_length_bound
            # Reserve one in-flight result and the current six-row verify.
            bound = candidate_request_length_bound(batch.reqs, pending_verify_tokens=6)
            state["c1_bound"] = None if bound is None else bound + 6


def _use_c1_32k(runner, key, batch, bound):
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import _C1_LIMIT
    return (
        _CAPTURE_C1_32K and key.attention_variant == "candidate_filtered"
        and key.size in dplocal.FULL_SIZES and runner.captured_req_width == 6
        and runner.raw_bs == batch.batch_size == key.size and runner.raw_num_token == 6 * key.size
        and batch.forward_mode.is_target_verify() and not runner.ragged_verify_mode
        and batch.positions.numel() == 6 * key.size and bound is not None and 0 < bound <= _C1_LIMIT
    )


def replay(runner, key, batch):
    if dplocal.ENABLED and state and state.get("dp_local") and not state["dp_local"]["full"]:
        return dplocal.replay(sys.modules[__name__], runner, key, batch)
    role = "draft" if runner.model_runner.is_draft_worker else "target"
    if record:
        assert key.size == len(state["rids"]) == runner.raw_bs == batch.batch_size
        assert key.size in dplocal.FULL_SIZES and not runner.ragged_verify_mode
        assert runner.captured_req_width == (5 if role == "draft" else 6)
        assert runner.raw_num_token == runner.captured_req_width * key.size
        from sglang.srt.models import decodeproj
        step_policy = state["c1_policy"]
        variant = decodeproj.select(step_policy)
        if role == "draft":
            variant = decodeproj.draft_label(variant)
        elif variant in (_C1_NARROW, _SHADOW) and (
            (variant == _SHADOW and (role, dataclasses.replace(key, variant_label=_SHADOW)) not in graph_keys)
            or not _use_c1_32k(runner, key, batch, state.get("c1_bound"))
        ):
            variant = "single_swa256"
        elif variant == "check_swa256" and key.attention_variant != "candidate_filtered":
            variant = "single_swa256"
        key = dataclasses.replace(key, variant_label=variant)
        if dplocal.STATIC_C1 and variant == _C1_NARROW and (
            (role, key) not in graph_keys or not runner.backend.can_run(batch, key)
        ):
            # The full-width target has the same TP4 and EP16 collectives.
            key = dataclasses.replace(key, variant_label="single_swa256")
        assert (role, key) in graph_keys
        if role == "target" and dplocal.MLA_CPB5:
            from sglang.kernels.ops.attention import b3att18
            key = b3att18.override(state, runner, key, batch)
    from sglang.srt.models import u375_capture, t11_route_probe
    result = u375_capture.replay(runner, key, batch, state)
    if t11_route_probe.ENABLED and state is not None:
        t11_route_probe.after_replay(role, state, runner.raw_num_token, str(key.variant_label), key.size)
    if record and key.variant_label == _SHADOW:
        from sglang.srt.layers.attention.dsv4.v41_indexer import c1shadow
        state["c1_reference_width"] = 32768 if (dplocal.WRITE18 and key.size == 3) else 1048843
        c1shadow.readback(state, rank)
    if record and role == "target":
        decodeproj.record_shadow(key, state)
    if record and key.variant_label in ("check_head", "check_swa256"):
        counts, x = head_checks[role]
        stats = counts.cpu().tolist()
        state["head_check_" + role] = stats
        log_dir = os.environ.get("LOG_DIR")
        if log_dir and role not in head_saved:
            import numpy as np
            output = Path(log_dir) / f"head_input_{role}_{rank}.npz"
            np.savez(output, x=x.view(torch.int16).cpu().numpy(), rank=rank, step=state["step"],
                     rids=state["rids"], counts=stats)
            head_saved.add(role)
    if state is not None:
        state[role] = dict(size=key.size, rows=runner.raw_num_token, variant=key.variant_label, key=str(key))
        if role == "target":
            state["direct"] = bool(record and key.attention_variant == "candidate_filtered")
    if record and (role, key) not in seen:
        seen.add((role, key))
        _emit("replay", role=role, key=str(key), rows=runner.raw_num_token)
    return result
