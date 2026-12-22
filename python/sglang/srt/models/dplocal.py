"""Static DSpark K5. Only the model rank and synchronized metadata choose graph keys."""
import dataclasses
import os

ENABLED = os.getenv("AX41_D_UNIFIED") == "1"
NARROW = os.getenv("AX41_C1_WIDTH32") == "1"
WRITE = os.getenv("AX41_C1_WRITE") == "1"
WIDTH = {"draft": 5, "target": 6}
ATTENTION = {"draft": (None,), "target": ("candidate_filtered", "candidate_unfiltered")}
runners, keys, parent = {}, {}, set()
topology_ok = False
capturing = None


def validate_topology(rows):
    if len(rows) != 16 or [row[0] for row in rows] != list(range(16)):
        return False
    if any(flags != (ENABLED, NARROW, WRITE) for _, _, _, _, flags in rows):
        return False
    if len({row[3] for row in rows}) != 16 or len({row[1] for row in rows}) != 2:
        return False
    groups = set()
    for b in range(0, 16, 4):
        places = {(host, numa) for _, host, numa, _, _ in rows[b : b + 4]}
        if len(places) != 1 or rows[b][2] < 0 or rows[b][1] != rows[b // 8 * 8][1]:
            return False
        groups.update(places)
    return len(groups) == 4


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
    assert dist.get_process_group_ranks(group) == list(range(16))
    flags = (ENABLED, NARROW, WRITE)
    uid = str(torch.cuda.get_device_properties(weight.device).uuid).lower().replace("gpu-", "").replace("-", "")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=10).splitlines()
    (pci,) = [p.strip().lower() for line in rows for g, p in [line.split(",")]
              if g.lower().replace("gpu-", "").replace("-", "") == uid]
    numa = int((Path("/sys/bus/pci/devices") / pci[-12:] / "numa_node").read_text())
    local = (head.rank, socket.gethostname(), numa, uid, flags)
    gathered = [None] * 16
    dist.all_gather_object(gathered, local, group=group)
    if not validate_topology(gathered):
        raise RuntimeError(f"TP4 groups or graph flags disagree: {gathered}")
    if ENABLED and not (
        NARROW and WRITE and decodeproj.SETTING == "ab" and not decodeproj.installed
        and os.getenv("AX41_U375_STAMPS") == "0"
        and os.getenv("SGLANG_RAGGED_VERIFY_MODE") == "static"
        and parallel.moe_ep_size == parallel.attn_dp_size == 16
        and parallel.attn_cp_size == 1 and parallel.attn_dp_rank == head.rank
    ):
        raise RuntimeError("Unified decode needs static DP16/EP16 and original MXFP8 projections")
    topology_ok = True
    parent = head.graph_keys
    head._emit("topology", members=gathered)


def labels(role, size, attention):
    groups = ["group"] + (["half"] if size == 2 else [])
    if role == "draft":
        return [*groups, "empty"]
    prefix = "direct_" if attention == "candidate_filtered" else ""
    return [prefix + g for g in groups] + ["idle_" + g for g in groups] + ["idle_empty"]


def ready():
    """Only complete, registered static graph families can join a collective."""
    if not topology_ok or len(runners) != 2:
        return False
    for role, variants in ATTENTION.items():
        runner = runners.get(role)
        if runner is None or runner.ragged_verify_mode or runner.captured_req_width != WIDTH[role]:
            return False
        for size in (1, 2):
            for attn in variants:
                names = labels(role, size, attn)
                for name in names:
                    key = keys.get((role, size, attn, name))
                    if key is None or not runner.backend.can_run(None, key):
                        return False
    expected = {("draft", "head_single", None), ("target", "single_swa256", "candidate_filtered"),
                ("target", "single_swa256", "candidate_unfiltered")}
    if NARROW:
        expected.update(("target", v, "candidate_filtered") for v in ("single_swa256_32k", "shadow_32k"))
    return {(role, k.variant_label, k.attention_variant) for role,k in parent if k.size == 2} == expected and all(
        runners[role].backend.can_run(None, key) for role, key in parent
    )


def vote(batch, n, eligible):
    """Column 13 low bits are 0 (reject), 1 (idle), 2 (active). No ID-derived rules."""
    if not eligible or not ready():
        return 0
    if batch is None:
        return int(n == 0)
    if batch.replace_embeds is not None or len(batch.reqs) != n:
        return 0
    if batch.forward_mode.is_idle():
        return int(n == 0)
    if not batch.forward_mode.is_decode() or n not in (1, 2):
        return 0
    return 2


def plan(info, rank):
    """The existing CPU metadata packet also carries TP0's service switch, including on IDLE."""
    if (info.num_dp_ranks != 16 or info.tp_size != 1 or info.cp_size != 1
            or not info.can_run_decode_cuda_graph or not info.can_run_draft_cuda_graph
            or info.is_extend_in_batch or info.any_health_check or info.any_shutting_down
            or info.tp0_info_cpu is None):
        return None
    counts = info.global_num_tokens
    if len(counts) != 16 or max(counts) not in (1, 2) or min(counts) < 0:
        return None
    votes = info.tp0_info_cpu[:, 13].tolist()
    if len(votes) != 16 or votes[0] < 0:
        return None
    setting, votes[0] = divmod(votes[0], 4)
    if votes != [2 if n else 1 for n in counts]:
        return None
    full = min(counts) == 2
    size = max(counts)
    local = counts[rank]
    start = rank // 4 * 4
    width = max(counts[start : start + 4])
    return dict(full=full, size=size, local=local, start=start, head=width,
                label="empty" if not width else "half" if width < size else "group",
                skip=not local)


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
    if name == "half":
        assert rows == 2 * WIDTH[role]
        return WIDTH[role]
    assert name == "group"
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
    """All ranks capture the same key set in the same order. Direct C1 stays full width."""
    global capturing
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    from sglang.srt.models import decodeproj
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
    existing = runners.setdefault(role, runner)
    if existing is not runner:
        raise RuntimeError(f"Mismatched runner for role {role}")
    for name in labels(role, key.size, attn):
        candidate = dataclasses.replace(key, variant_label=name)
        try:
            capturing = name
            head.capture = role
            head.called.clear()
            decodeproj.begin("single_swa256" if role == "target" else "head_single")
            scoring._DIRECT_C1 = name.startswith("direct_")
            assert not scoring._C1_WIDTH32 and not scoring.c1shadow.enabled
            scoring._c1_trace = []
            runner.backend.capture_one(candidate, run_once, capture_inputs=None, post_warmup_hook=hook)
            assert head.called == [role]
            if idle_attention():
                assert not scoring._c1_trace
            if scoring._DIRECT_C1:
                assert scoring._c1_trace == [[i, n, 1048843, 6, "direct"] for i in (20,24,28,32,36)]
            keys[role, key.size, attn, name] = candidate
            decodeproj.check()
            decodeproj.swa_check(candidate, role)
        finally:
            decodeproj.begin("head_tp4")
            scoring._c1_trace = None
            scoring._DIRECT_C1 = False
            capturing = head.capture = None


def replay(head, runner, key, batch):
    p = head.state["dp_local"]
    role = "draft" if runner.model_runner.is_draft_worker else "target"
    assert role not in head.state and (role == "draft") == ("draft" not in head.state)
    rows = p["local"] * WIDTH[role]
    assert runner is runners[role] and runner.raw_num_token == rows
    assert key.size == p["size"] and key.logits_variant is None and key.variant_label is None
    assert bool(rows) != batch.forward_mode.is_idle()
    name = select(p, role, key.attention_variant)
    if role == "target":
        head.state["direct"] = bool(rows and key.attention_variant == "candidate_filtered")
    key = keys[role, key.size, key.attention_variant, name]
    result = runner.backend.replay(key, batch)
    entry = dict(key=str(key), rows=rows, size=key.size, variant=name)
    head.state[role] = entry
    return result
