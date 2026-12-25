"""Static DSpark K5. Only the model rank and synchronized metadata choose graph keys."""
import dataclasses
import os

ENABLED = os.getenv("AX41_D_UNIFIED") == "1" or os.getenv("AX41_B3_MIXED") == "1"
NARROW = os.getenv("AX41_C1_WIDTH32") == "1"
WRITE = os.getenv("AX41_C1_WRITE") == "1"
WRITE18 = os.getenv("AX41_C1_WRITE18", "1" if WRITE else "0") == "1"
COMPACT = os.getenv("AX41_C1_COMPACT", "1" if ENABLED else "0") == "1"
L20_PAGED = os.getenv("AX41_C1_L20_PAGED", "1" if COMPACT else "0") == "1"
HEAD_48_24 = os.getenv("AX41_B3_HEAD_48_24", "1" if ENABLED else "0") == "1"
MLA_CPB5 = os.getenv("AX41_B3_MLA_CPB5", "0") == "1"
MIXED_CPB5 = MLA_CPB5 and os.getenv("AX41_B3_MIXED_CPB5", "0") == "1"
# Static serving (real PD / non-simulated decode) uses the existing bounded 32K
# full graphs on full BS2/BS3(/BS4..BS8) steps even without a prior EXTEND step.
STATIC_C1 = os.getenv("AX41_B3_STATIC_C1", "1" if (ENABLED and NARROW) else "0") == "1"
DEP32_ENABLE = os.getenv("AX41_DEP32_ENABLE", "0") == "1"
_RAW_MAX_BS = int(os.getenv("AX41_MAX_BS", "0") or "0")
if _RAW_MAX_BS != 0 and not (3 <= _RAW_MAX_BS <= 8):
    raise ValueError(f"Invalid AX41_MAX_BS={_RAW_MAX_BS}; expected 0 or 3..8")
BS5_ENABLE = os.getenv("AX41_BS5_ENABLE", "0") == "1" or _RAW_MAX_BS >= 5
BS4_ENABLE = os.getenv("AX41_BS4_ENABLE", "0") == "1" or BS5_ENABLE or _RAW_MAX_BS >= 4
MAX_BS = _RAW_MAX_BS if _RAW_MAX_BS >= 3 else (5 if BS5_ENABLE else (4 if BS4_ENABLE else 3))
BS4_CPB5 = MLA_CPB5 and BS4_ENABLE and os.getenv("AX41_BS4_MLA_CPB5", "1") == "1"
BS4_MIXED_CPB5 = MIXED_CPB5 and BS4_CPB5
BS5_CPB5 = MLA_CPB5 and BS5_ENABLE and os.getenv("AX41_BS5_MLA_CPB5", "1") == "1"
BS5_MIXED_CPB5 = MIXED_CPB5 and BS5_CPB5
BS6_CPB5 = MLA_CPB5 and MAX_BS >= 6 and os.getenv("AX41_BS6_MLA_CPB5", "1") == "1"
BS6_MIXED_CPB5 = MIXED_CPB5 and BS6_CPB5
BS7_CPB5 = MLA_CPB5 and MAX_BS >= 7 and os.getenv("AX41_BS7_MLA_CPB5", "1") == "1"
BS7_MIXED_CPB5 = MIXED_CPB5 and BS7_CPB5
BS8_CPB5 = MLA_CPB5 and MAX_BS >= 8 and os.getenv("AX41_BS8_MLA_CPB5", "1") == "1"
BS8_MIXED_CPB5 = MIXED_CPB5 and BS8_CPB5


def cpb5_enabled_for_size(size: int) -> bool:
    if size == 3:
        return MLA_CPB5
    if size == 4:
        return BS4_CPB5
    if size == 5:
        return BS5_CPB5
    if size == 6:
        return BS6_CPB5
    if size == 7:
        return BS7_CPB5
    if size == 8:
        return BS8_CPB5
    return False


def mixed_cpb5_enabled_for_size(size: int) -> bool:
    return MIXED_CPB5 and cpb5_enabled_for_size(size)


def allowed_worlds() -> tuple[int, ...]:
    return (16, 32) if DEP32_ENABLE else (16,)


FLAGS = (
    ENABLED,
    NARROW,
    WRITE,
    WRITE18,
    COMPACT,
    L20_PAGED,
    HEAD_48_24,
    MLA_CPB5,
    MIXED_CPB5,
    STATIC_C1,
    DEP32_ENABLE,
    MAX_BS,
    BS4_ENABLE,
    BS4_CPB5,
    BS5_ENABLE,
    BS5_CPB5,
    BS6_CPB5,
    BS7_CPB5,
    BS8_CPB5,
    os.getenv("AX41_HEAD_TP4") == "1",
    os.getenv("SGLANG_OPT_SM120_C1_DIRECT_SLOTS") == "1",
    os.getenv("SGLANG_RAGGED_VERIFY_MODE"),
    os.getenv("AX41_DECODE_PROJ"),
    os.getenv("AX41_U375_STAMPS"),
    os.getenv("AX41_DRAFT_MOE_FMT", "w4a8"),
    os.getenv("AX41_DRAFT_PROJ_NVFP4", "0"),
    os.getenv("AX41_D_WQB_NVFP4", "0"),
    os.getenv("AX41_D_WOB_NVFP4", "0"),
    os.getenv("AX41_D_WQB_SKIP", "16,32,34,36"),
    os.getenv("AX41_D_WOB_SKIP", "16,17,18,22,23,27,31,37"),
    os.getenv("AX41_D_WOB_CUTEDSL", "1"),
    os.getenv("AX41_BS4_MLA_CPB", "7"),
    os.getenv("AX41_D_SHARED_NVFP4", "0"),
    os.getenv("AX41_C1_FAST", "0"),
    os.getenv("AX41_C2_PAGED", "0"),
    os.getenv("AX41_L20_PAGED_ALL", "0"),
    os.getenv("AX41_HEAD_TP4_DRAFT_NVFP4", "0"),
    os.getenv("AX41_WQKV_TILE16", "0"),
    os.getenv("AX41_PROJ_FLEX_FAST", "0"),
    os.getenv("AX41_WAVE4_FUSE", "0"),
    os.getenv("AX41_WAVE4_MHC_RESMX", "0"),
    os.getenv("AX41_WAVE4_MHC_BF16", "0"),
    os.getenv("AX41_WAVE4_ROUTER", "0"),
    os.getenv("AX41_BS5_MLA_CPB", "8"),
    os.getenv("AX41_BS6_MLA_CPB", "8"),
    os.getenv("AX41_BS7_MLA_CPB", "8"),
    os.getenv("AX41_BS8_MLA_CPB", "8"),
    os.getenv("SGLANG_OPT_FUSED_MHC", "0"),
    os.getenv("AX41_WOA_V5", "0"),
    os.getenv("SGLANG_SM120_WOA_R_PER_CTA", ""),
    os.getenv("SGLANG_DP_LM_HEAD_LOCAL_TP", "0"),
    os.getenv("AX41_MHC_BF16_MMA", "0"),
    os.getenv("AX41_MIXED_CPB_SUBLOCAL", "0"),
    os.getenv("AX41_B12X_DECODE_TILES_V6", "0"),
    os.getenv("AX41_SHARED_F3_CLAMP", "0"),
)

SIZES = tuple(range(1, MAX_BS + 1))
FULL_SIZES = tuple(range(2, MAX_BS + 1))
WIDTH = {"draft": 5, "target": 6}
ATTENTION = {"draft": (None,), "target": ("candidate_filtered", "candidate_unfiltered")}
runners, keys, parent = {}, {}, set()
topology_ok = False
capturing = None


def _active_sizes():
    """Return captured batch sizes supported by both runners up to MAX_BS."""
    if len(runners) != 2:
        return ()
    for top in range(MAX_BS, 1, -1):
        req = set(range(1, top + 1))
        if all(req.issubset(runners[r].capture_bs) for r in ("draft", "target")):
            return tuple(range(1, top + 1))
    return ()


def validate_topology(rows):
    world = len(rows)
    if world not in allowed_worlds() or [row[0] for row in rows] != list(range(world)):
        return False
    if any(flags != FLAGS for _, _, _, _, flags in rows):
        return False
    num_hosts = world // 8
    if len({row[3] for row in rows}) != world or len({row[1] for row in rows}) != num_hosts:
        return False
    groups = set()
    for b in range(0, world, 4):
        places = {(host, numa) for _, host, numa, _, _ in rows[b : b + 4]}
        if len(places) != 1 or rows[b][2] < 0 or rows[b][1] != rows[b // 8 * 8][1]:
            return False
        groups.update(places)
    return len(groups) == world // 4


def init(head, parallel, weight):
    """Agree on supported topology and flags before the first TP4 GPU operation."""
    global topology_ok, parent
    import socket
    import subprocess
    from pathlib import Path
    import torch
    import torch.distributed as dist
    from sglang.srt.models import decodeproj

    group = parallel.tp_group.cpu_group
    assert dist.get_backend(group) == "gloo"
    world = parallel.tp_size
    assert world in allowed_worlds(), f"Unsupported world={world} for DEP32_ENABLE={DEP32_ENABLE}"
    assert dist.get_process_group_ranks(group) == list(range(world))
    flags = FLAGS
    # Single CPU agreement across all ranks before any conditional NCCL captures.
    modes = [None] * world
    dist.all_gather_object(modes, flags, group=group)
    if any(m != flags for m in modes):
        raise RuntimeError(f"Inconsistent decode graph flags: {modes}")
    if not ENABLED:
        return
    uid = str(torch.cuda.get_device_properties(weight.device).uuid).lower().replace("gpu-", "").replace("-", "")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=10).splitlines()
    (pci,) = [p.strip().lower() for line in rows for g, p in [line.split(",")]
              if g.lower().replace("gpu-", "").replace("-", "") == uid]
    numa = int((Path("/sys/bus/pci/devices") / pci[-12:] / "numa_node").read_text())
    local = (head.rank, socket.gethostname(), numa, uid, flags)
    gathered = [None] * world
    dist.all_gather_object(gathered, local, group=group)
    if not validate_topology(gathered):
        raise RuntimeError(f"TP4 groups or graph flags disagree: {gathered}")
    if not (
        NARROW and decodeproj.SETTING == "ab" and not decodeproj.installed
        and os.getenv("AX41_U375_STAMPS") == "0"
        and os.getenv("SGLANG_RAGGED_VERIFY_MODE") == "static"
        and parallel.moe_ep_size == parallel.attn_dp_size == world
        and parallel.attn_cp_size == 1 and parallel.attn_dp_rank == head.rank
    ):
        raise RuntimeError(f"Unified decode needs static DP{world}/EP{world} and original MXFP8 projections")
    topology_ok = True
    parent = head.graph_keys
    head._emit("topology", members=gathered)


def labels(role, size, attention):
    # A group's head alone can shrink. The EP/attention shapes remain global.
    groups = ["group"] + [f"bs{n}" for n in range(1, size)]
    if role == "draft":
        return [*groups, "empty"]
    prefix = "direct_" if attention == "candidate_filtered" else ""
    return [prefix + g for g in groups] + ["idle_" + g for g in groups] + ["idle_empty"]


def expected_c1(rows, width, compact, l20_paged=False):
    l20_all = os.getenv("AX41_L20_PAGED_ALL", "0") == "1"
    l20_mode = "direct_paged" if (l20_paged and (width > 32768 or l20_all)) else "direct"
    return [[20, rows, width, 6, l20_mode]] + [
        [layer, rows, 16384, 6, "direct_compact"] if compact
        else [layer, rows, width, 6, "direct"]
        for layer in (24, 28, 32, 36)
    ]


def ready():
    """Only complete, registered static graph families can join a collective."""
    if not topology_ok or len(runners) != 2:
        return False
    sizes = _active_sizes()
    if not sizes:
        return False
    for role, variants in ATTENTION.items():
        runner = runners.get(role)
        if runner is None or runner.ragged_verify_mode or runner.captured_req_width != WIDTH[role]:
            return False
        if not set(sizes).issubset(runner.capture_bs):
            return False
        for size in sizes:
            for attn in variants:
                for name in labels(role, size, attn):
                    key = keys.get((role, size, attn, name))
                    if key is None or not runner.backend.can_run(None, key):
                        return False
    full_sizes = tuple(s for s in sizes if s in FULL_SIZES)
    expected = {
        (size, role, name, attn)
        for size in full_sizes
        for role, name, attn in (
            ("draft", "head_single", None),
            ("target", "single_swa256", "candidate_filtered"),
            ("target", "single_swa256", "candidate_unfiltered"),
        )
    }
    if NARROW:
        for size in full_sizes:
            expected.add((size, "target", "single_swa256_32k", "candidate_filtered"))
        if os.environ.get("AX41_SKIP_SHADOW", "0") != "1":
            shadow_size = 3 if 3 in full_sizes else 2
            expected.add((shadow_size, "target", "shadow_32k", "candidate_filtered"))
    return {(k.size, role, k.variant_label, k.attention_variant) for role, k in parent if k.size in full_sizes} == expected and all(
        runners[role].backend.can_run(None, key) for role, key in parent
    )


def vote(batch, n, eligible):
    """Column 13 low bits are 0 (reject), 1 (idle), 2 (active). Bit 30 carries M18/M24 CPB5 vote."""
    if not eligible or not ready():
        return 0
    sizes = _active_sizes()
    if batch is None:
        return int(n == 0)
    if batch.replace_embeds is not None or len(batch.reqs) != n:
        return 0
    if batch.forward_mode.is_idle():
        return int(n == 0)
    if not batch.forward_mode.is_decode() or n not in sizes:
        return 0
    if cpb5_enabled_for_size(n):
        from sglang.kernels.ops.attention import b3att18
        return 2 | b3att18.vote_bit(batch, n, runners.get("target"))
    return 2


def plan(info, rank):
    """The existing CPU metadata packet also carries TP0's service switch, including on IDLE."""
    world = info.num_dp_ranks
    if (world not in allowed_worlds() or info.tp_size != 1 or info.cp_size != 1
            or not info.can_run_decode_cuda_graph or not info.can_run_draft_cuda_graph
            or info.is_extend_in_batch or info.any_health_check or info.any_shutting_down
            or info.tp0_info_cpu is None):
        return None
    sizes = _active_sizes() or SIZES
    counts = info.global_num_tokens
    if len(counts) != world or max(counts) not in sizes or min(counts) < 0:
        return None
    raw = info.tp0_info_cpu[:, 13].tolist()
    if len(raw) != world:
        return None
    cpb_mask = 1 << 30
    votes = [v & ~cpb_mask for v in raw]
    if votes[0] < 0:
        return None
    votes[0] %= 4
    if votes != [2 if n else 1 for n in counts]:
        return None
    size = max(counts)
    full = min(counts) == size and size in FULL_SIZES
    local = counts[rank]
    start = rank // 4 * 4
    width = max(counts[start : start + 4])
    return dict(
        full=full,
        size=size,
        local=local,
        start=start,
        head=width,
        label="empty" if not width else f"bs{width}" if width < size else "group",
        skip=not local,
    )


def select(p, role, attn):
    name = p["label"]
    if role == "target":
        if p["skip"]:
            name = "idle_" + name
        elif attn == "candidate_filtered":
            name = "direct_" + name
    return name


def head_rows(name, rows, role):
    name = name.removeprefix("idle_").removeprefix("direct_")
    if name == "empty":
        return 0
    if name.startswith("bs") and name[2:].isdigit():
        bs_val = int(name[2:])
        if 1 <= bs_val < MAX_BS:
            count = bs_val * WIDTH[role]
            assert 0 < count < rows
            return count
    assert name == "group", f"Unexpected dplocal head_rows name={name!r} rows={rows} MAX_BS={MAX_BS}"
    return rows


def skip_index(inputs):
    """Omit *both* candidate production and consumption on zero-local-row targets."""
    if not capturing or not capturing.startswith("idle_"):
        return False
    assert inputs.is_verify and inputs.compress_ratio in (1, 2)
    inputs.reset_outputs()
    return True


def idle_attention():
    return bool(capturing and capturing.startswith("idle_"))


def extra(head, runner, key, run_once, hook, n):
    """All ranks capture the same keys. Mixed C1 always keeps the full logical range."""
    global capturing
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    from sglang.srt.models import decodeproj, early_shared, m18_move6, t11_route_probe
    from sglang.kernels.ops.attention import b3att18
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    role = "draft" if runner.model_runner.is_draft_worker else "target"
    attn = key.attention_variant
    if not (
        runner.require_mlp_tp_gather and runner.require_mlp_sync
        and runner.model_runner.spec_algorithm.is_dspark()
        and not runner.enable_two_batch_overlap and not runner.is_encoder_decoder
        and not runner.disable_padding and not runner.ragged_verify_mode
        and runner.model_runner.lora_manager is None and key.logits_variant is None
        and attn in ATTENTION[role] and isinstance(runner.backend, FullCudaGraphBackend)
        and runner.buffers.num_token_non_padded is not None
        and runner.captured_req_width == WIDTH[role] and scoring._C1_REQUESTED
    ):
        raise RuntimeError(f"Unsupported unified static graph {role} {key}")
    assert n == key.size * WIDTH[role] and key.size in SIZES
    existing = runners.setdefault(role, runner)
    if existing is not runner:
        raise RuntimeError(f"Mismatched runner for role {role}")
    capture_items = [(name, name, False) for name in labels(role, key.size, attn)]
    if role == "target" and mixed_cpb5_enabled_for_size(key.size):
        for base_name in labels(role, key.size, attn):
            cpb_name = b3att18.mixed_variant_for(base_name, attn)
            if cpb_name is not None:
                capture_items.append((base_name, cpb_name, True))
    for base_name, variant_name, is_cpb5 in capture_items:
        candidate = dataclasses.replace(key, variant_label=variant_name)
        try:
            capturing = base_name
            head.capture = role
            head.capture_rows = n
            head.called.clear()
            b3att18.capturing_cpb5 = is_cpb5
            b3att18.capturing_cpb_override = 0
            if role == "target" and not is_cpb5 and b3att18.MIXED_SUBLOCAL:
                sub_cpb = b3att18.sublocal_cpb_for(key.size, base_name)
                if sub_cpb > 0:
                    b3att18.capturing_cpb5 = True
                    b3att18.capturing_cpb_override = sub_cpb
            decodeproj.begin("single_swa256" if role == "target" else "head_single")
            scoring._DIRECT_C1 = base_name.startswith("direct_")
            scoring._C1_COMPACT = COMPACT and scoring._DIRECT_C1
            scoring._C1_L20_PAGED = L20_PAGED and scoring._DIRECT_C1
            scoring._C1_ROWS = n if scoring._DIRECT_C1 else None
            assert not scoring._C1_WIDTH32 and not scoring.c1shadow.enabled
            scoring._c1_trace = []
            move6_on = m18_move6.begin_capture(role, variant_name, n)
            t11_route_probe.begin_capture(role, n)
            if move6_on:
                grid_val = 0
                use_early = bool(m18_move6.EARLY_SHARED and not base_name.startswith("idle_"))
            else:
                grid_val, use_early = head.u375_grid_for(role, n, base_name, mixed=True)
            grid_ext, previous_grid = head._enter_u375_grid(role, n, grid_val)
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
                head._emit(
                    "move6_capture",
                    key=str(candidate),
                    rows=n,
                    layers=len(move6_layers),
                    coop=m18_move6.COOP,
                    grid=m18_move6.GRID,
                    early_shared=use_early,
                    cpb5=is_cpb5,
                )
            assert head.called == [role]
            if idle_attention():
                assert not scoring._c1_trace
            if scoring._DIRECT_C1:
                assert scoring._c1_trace == expected_c1(
                    n, 1048843, scoring._C1_COMPACT, scoring._C1_L20_PAGED
                )
            m = head_rows(base_name, n, role)
            head._emit(
                "mixed_cpb_capture" if is_cpb5 else "mixed_capture",
                role=role,
                key=str(candidate),
                rows=n,
                head_rows=m,
                head_parts=head.head_parts.get(m, 0),
                u375_grid=m18_move6.GRID if move6_on else grid_val,
                move6=move6_on,
                early_shared=use_early,
                c1=scoring._c1_trace,
                projection_calls=decodeproj.check(),
                swa_calls=decodeproj.swa_check(candidate, role),
            )
            if is_cpb5:
                assert (key.size, variant_name) not in b3att18.mixed_keys
                b3att18.mixed_keys[(key.size, variant_name)] = candidate
            else:
                keys[role, key.size, attn, base_name] = candidate
        finally:
            m18_move6.end_capture()
            t11_route_probe.end_capture()
            decodeproj.begin("head_tp4")
            b3att18.capturing_cpb5 = False
            b3att18.capturing_cpb_override = 0
            scoring._c1_trace = None
            scoring._DIRECT_C1 = False
            scoring._C1_COMPACT = False
            scoring._C1_L20_PAGED = False
            scoring._C1_ROWS = None
            capturing = head.capture = head.capture_rows = None


def replay(head, runner, key, batch):
    p = head.state["dp_local"]
    role = "draft" if runner.model_runner.is_draft_worker else "target"
    assert role not in head.state and (role == "draft") == ("draft" not in head.state)
    rows = p["local"] * WIDTH[role]
    assert runner is runners[role] and runner.raw_num_token == rows
    assert runner.raw_bs == batch.batch_size == p["local"] and not runner.ragged_verify_mode
    assert runner.captured_req_width == WIDTH[role] and key.attention_variant in ATTENTION[role]
    assert key.size == p["size"] and key.logits_variant is None and key.variant_label is None
    assert bool(rows) != batch.forward_mode.is_idle()
    name = select(p, role, key.attention_variant)
    if role == "target":
        head.state["direct"] = bool(rows and key.attention_variant == "candidate_filtered")
    assert head_rows(name, key.size * WIDTH[role], role) == p["head"] * WIDTH[role]
    key = keys[role, key.size, key.attention_variant, name]
    chosen_name = name
    if role == "target" and MIXED_CPB5:
        from sglang.kernels.ops.attention import b3att18
        key, chosen_name = b3att18.override_mixed(head.state, runner, name, key, batch)
    result = runner.backend.replay(key, batch)
    from sglang.srt.models import t11_route_probe
    if t11_route_probe.ENABLED:
        t11_route_probe.after_replay(role, head.state, key.size * WIDTH[role], chosen_name, key.size)
    entry = dict(
        key=str(key),
        rows=rows,
        size=key.size,
        variant=chosen_name,
        head_rows=p["head"] * WIDTH[role],
        padded_rows=key.size * WIDTH[role],
    )
    head.state[role] = entry
    return result
