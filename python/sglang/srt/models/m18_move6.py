"""Service integration for T20 U375 MegaMoE lossless optimizations:
  - b3move6/12 (configurable K slots, 4-rank intra-NUMA or 8-rank intra-HOST)
  - b3launch (parallel row-index table during wait_peers via CompactIndexedMap)
  - FC1 32-row pair weight reuse (arm=3, min_rows=17) selectively enabled for full BS=3 & M12 graphs,
    while mixed-load BS=3 graphs use clean zero-spill b3launch (arm=1)!
  - Optional M12 (size==2, 12-row) coverage for both full BS=2 and mix21 target graphs!

Explicitly gated behind AX41_M18_MOVE6=1. Default OFF: zero overhead or memory footprint when disabled.
"""

from contextlib import ExitStack
from datetime import timedelta
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import torch
import torch.distributed as dist
import numpy as np

logger = logging.getLogger(__name__)

ENABLED = os.getenv("AX41_M18_MOVE6") == "1"
MIX_ENABLED = os.getenv("AX41_M18_MOVE6_MIX", "1") == "1"
M12_ENABLED = os.getenv("AX41_M18_MOVE6_M12", "1") == "1"
M24_ENABLED = os.getenv("AX41_M18_MOVE6_M24", "0") == "1"
M30_ENABLED = os.getenv("AX41_M18_MOVE6_M30", "0") == "1"
COOP = int(os.getenv("AX41_M18_MOVE6_COOP", "1"))
GRID = int(os.getenv("AX41_M18_MOVE6_GRID", "312"))
EARLY_SHARED = os.getenv("AX41_M18_MOVE6_EARLY_SHARED", "0") == "1"
VERIFY = os.getenv("AX41_M18_MOVE6_VERIFY", "1") == "1"
ARM = int(os.getenv("AX41_M18_MOVE6_ARM", "1"))
# T20 dual-arm dispatch: arm=3 (FC1 32-row reuse min=17) for full BS=3 & M12, arm=1 (zero-spill b3launch) for mixed BS=3
FULL_ARM = int(os.getenv("AX41_M18_MOVE6_FULL_ARM", "3"))
MIX_ARM = int(os.getenv("AX41_M18_MOVE6_MIX_ARM", "1"))
M12_ARM = int(os.getenv("AX41_M18_MOVE6_M12_ARM", "3"))
M24_FULL_ARM = int(os.getenv("AX41_M18_MOVE6_M24_FULL_ARM", "3"))
M24_MIX_ARM = int(os.getenv("AX41_M18_MOVE6_M24_MIX_ARM", "1"))
M30_FULL_ARM = int(os.getenv("AX41_M18_MOVE6_M30_FULL_ARM", "3"))
M30_MIX_ARM = int(os.getenv("AX41_M18_MOVE6_M30_MIX_ARM", "1"))

PER_SLOT_BYTES = 4777574400 // 6  # 40 * (3 * 5120 * 2304 * 9 // 16) = 796262400 bytes per slot across 40 layers
SHAPES = [(4608, 2560), (4608, 320), (5120, 1152), (5120, 144)]
INDEX_SHA = "050c4552828f5a7160823fab529d0fa7a8c02651d1e8c9d85eed20017357faa0"
RANKS = list(range(16))
TIMELIMIT = timedelta(seconds=135)

FULL_VARIANTS = frozenset((
    "single_swa256_32k",
    "single_swa256",
    "cpb5_32k",
    "cpb5_full",
    "cpb5_short",
))
MIX_VARIANTS = frozenset((
    "direct_group",
    "direct_bs4",
    "direct_bs3",
    "direct_bs2",
    "direct_bs1",
    "group",
    "bs4",
    "bs3",
    "bs2",
    "bs1",
    "idle_group",
    "idle_bs4",
    "idle_bs3",
    "idle_bs2",
    "idle_bs1",
    "idle_empty",
    "cpb5_direct_group",
    "cpb5_group",
))

_fp = None
_buf = None
_primary_group = None
_team_group = None
_sync_group = None
_placement = None
_files = None
_model_root = None
_k_slots = 6
_host8 = 0
_views = {}       # layer_id -> ((w13_{24+K}, ws13), (w2_{24+K}, ws2), gs_{2+2*(24+K)})
_orig_views = {}  # layer_id -> ((w13_24, ws13_24), (w2_24, ws2_24), gs_50)
_records = {}
_layer_digests = {}
_layer_gs_i32 = {}
_capturing = False
_capture_arm = 1
_capture_rows = 18
_captured_layers = []
_verified = False


def _xor_mask(j: int) -> int:
    if _host8:
        seq = (4, 5, 6, 7, 1, 2, 3)
        return seq[j % 7]
    return 1 + (j % 3)


def _log_dir() -> Path:
    d = Path(os.environ.get("LOG_DIR", "/tmp"))
    d.mkdir(parents=True, exist_ok=True)
    return d


@torch.inference_mode(False)
def _eager_nccl_group():
    from sglang.srt.distributed.parallel_state import get_parallel

    g = get_parallel().moe_ep_group.cpu_group
    rank = dist.get_rank(g)
    assert dist.get_backend(g) == "gloo" and dist.get_process_group_ranks(g) == RANKS
    assert rank % 8 == torch.cuda.current_device()
    dist.barrier(group=g)
    grp = dist.new_group(
        ranks=RANKS,
        backend="nccl",
        timeout=TIMELIMIT,
        device_id=torch.device("cuda", rank % 8),
    )
    assert dist.get_backend(grp) == "nccl" and dist.get_process_group_ranks(grp) == RANKS
    assert grp.rank() == rank and grp._get_backend(torch.device("cuda"))._comm_ptr()
    return grp


def primary_group():
    """Return an eagerly-initialized NCCL group for the primary U375 buffer when MOVE6 is enabled."""
    global _primary_group
    if _primary_group is None:
        _primary_group = _eager_nccl_group()
    return _primary_group


@torch.inference_mode(False)
def _agree(value):
    rows = [None] * 16
    dist.all_gather_object(rows, value, group=_sync_group)
    assert rows == [value] * 16, f"EP16 disagreement: {rows}"


@torch.inference_mode(False)
def _init_window(primary_buf):
    global _fp, _buf, _team_group, _sync_group, _placement, _files, _model_root, _k_slots, _host8
    if _buf is not None:
        return
    assert ENABLED
    assert primary_buf.fmt == "nvfp4" and primary_buf.transport == "host_p2p" and primary_buf.world == 16
    rank = primary_buf.rank
    assert primary_buf.gin_mask == (0xFF00 if rank < 8 else 0xFF)
    assert primary_buf.num_max_tokens_per_rank == 128

    move6_root = Path(os.environ["AX41_M18_MOVE6_ROOT"])
    replicas_path = Path(os.environ["AX41_M18_REPLICAS_NPZ"])
    _model_root = Path(os.environ["AX41_MODEL_PATH"])

    spec = importlib.util.spec_from_file_location(
        "dg_sm120_fp4_move6", move6_root / "deep_gemm" / "mega" / "sm120_fp4.py"
    )
    _fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_fp)

    _sync_group = dist.new_group(ranks=RANKS, backend="gloo", timeout=TIMELIMIT)
    ext = _fp._ext("nvfp4", gin_type=3, world=16)
    cfg = ext.mirror3_config() if hasattr(ext, "mirror3_config") else [6, 0, 4, 0, 0, 0, 25]
    _k_slots = int(cfg[0])
    _host8 = int(cfg[1])
    check_arms = (-1, 0, 1, 2, 3) if hasattr(ext, "mirror3_config") else (-1, 0, 1, 2)
    caps = {i: ext.mirror3_resources(i) for i in check_arms}
    assert all(v[:4] == [1, 156, 2, 312] and v[-1] == 8192 and v[4] <= 128 for v in caps.values()), caps
    assert ext is not primary_buf.ext and ext.__file__ != primary_buf.ext.__file__
    assert ("move6_m18" in ext.__file__) or ("_t20_" in ext.__file__), ext.__file__
    wbytes = ext.window_bytes(rank, 16, 24, 128, 5120, 2304, 6)
    _agree((cfg, caps, wbytes, _fp.M18_WQE, COOP, GRID, EARLY_SHARED, MIX_ENABLED, M12_ENABLED, FULL_ARM, MIX_ARM, M12_ARM))

    _team_group = _eager_nccl_group()
    assert _team_group is not primary_buf.group
    _buf = _fp.Sm120Fp4MegaMoeBuffer(
        _team_group, "nvfp4", 384, 128, 6, 5120, 2304, "host_p2p"
    )
    assert _buf.ext is ext and not _buf.shared_expert and _buf.gin_mask == primary_buf.gin_mask

    _placement = dict(np.load(replicas_path, allow_pickle=False))
    slots_all = _placement["slots"]
    assert slots_all.shape == (40, 16, _k_slots), (slots_all.shape, _k_slots)
    if hasattr(ext, "set_mirror3_plan"):
        ext.set_mirror3_plan(slots_all.astype(np.int64).ravel().tolist())
    for i, slots in enumerate(slots_all):
        assert ext.mirror3_slots(i) == slots.ravel().tolist(), f"slot mismatch layer {i}"

    layout_path = Path(os.environ.get("AX41_LAYOUT_JSON", "/layout/current.json"))
    if layout_path.is_file():
        cur_p2l = np.array(json.loads(layout_path.read_text())["physical_to_logical_map"], dtype=np.int32)
        rep_base = _placement["p2l"][:, :, :24].transpose(1, 0, 2).reshape(40, 384)
        assert np.array_equal(cur_p2l, rep_base), (
            f"replicas.npz base p2l does not match {layout_path}"
        )

    index_bytes = (_model_root / "model.safetensors.index.json").read_bytes()
    assert hashlib.sha256(index_bytes).hexdigest() == INDEX_SHA
    _files = json.loads(index_bytes)["weight_map"]

    free_mem, total_mem = torch.cuda.mem_get_info()
    meta = dict(
        rank=rank,
        cfg=cfg,
        k_slots=_k_slots,
        host8=_host8,
        window_bytes=wbytes,
        wqe_bound=_fp.M18_WQE,
        coop=COOP,
        grid=GRID,
        early_shared=EARLY_SHARED,
        mix_enabled=MIX_ENABLED,
        m12_enabled=M12_ENABLED,
        full_arm=FULL_ARM,
        mix_arm=MIX_ARM,
        m12_arm=M12_ARM,
        replicas_path=str(replicas_path),
        caps=caps,
        ext_file=ext.__file__,
        parent_ext_file=primary_buf.ext.__file__,
        free_bytes=free_mem,
        total_bytes=total_mem,
    )
    (_log_dir() / f"move6_window_{rank}.json").write_text(json.dumps(meta, indent=2))
    logger.info(
        "T20 MOVE window ready rank=%d K=%d host8=%d coop=%d grid=%d early_shared=%s mix=%s m12=%s arms=(%d/%d/%d) free=%.2f GiB",
        rank, _k_slots, _host8, COOP, GRID, EARLY_SHARED, MIX_ENABLED, M12_ENABLED, FULL_ARM, MIX_ARM, M12_ARM, free_mem / (1024**3),
    )


def _load_extra_k(fp, device, layer_id, extra_ids):
    from safetensors import safe_open

    k = len(extra_ids)
    assert k == _k_slots
    with ExitStack() as stack:
        opened = {}

        def get(e, w, part):
            key = f"layers.{layer_id}.ffn.experts.{e}.w{w}.{part}"
            name = _files[key]
            assert Path(name).name == name
            if name not in opened:
                opened[name] = stack.enter_context(
                    safe_open(str(_model_root / name), framework="pt", device="cpu")
                )
            return opened[name].get_tensor(key)

        gs = [
            torch.stack([get(e, w, "weight_scale_2") for e in extra_ids]).reshape(k).float()
            for w in (1, 2, 3)
        ]
        assert torch.equal(gs[0], gs[2])

        def pack(ws, part):
            rows = [torch.cat([get(e, w, part).view(torch.uint8) for w in ws]) for e in extra_ids]
            return torch.stack(rows).to(device)

        t = [pack(ws, p) for ws in ([1, 3], [2]) for p in ("weight", "weight_scale")]
        l1, l2 = fp.transform_fp4_weights_for_mega_moe_sm120(t[:2], t[2:], "nvfp4")
        return (*l1, *l2), [s.to(device) for s in gs[:2]]


def attach_layer(layer, primary_buf, primary_fp4):
    """Append the K replica slots to a layer while keeping ordinary callers on a 24-slot view."""
    if not ENABLED:
        return
    if primary_buf.fmt != "nvfp4":
        return
    _init_window(primary_buf)
    l = int(layer.layer_id)
    r = primary_buf.rank
    assert l not in _records
    ids = _placement["p2l"][r, l]
    slots = _placement["slots"][l, r]
    k = _k_slots
    ex = 24 + k
    assert len(ids) == ex and len(slots) == k

    params = (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
    old_gs = layer._sm120_fp4_global_scales
    device = old_gs.device
    assert old_gs.shape == (50,) and old_gs.dtype == torch.float32

    extra, scales = _load_extra_k(primary_fp4, device, l, ids[24:])
    merged_tensors = []
    for p, e, shape in zip(params, extra, SHAPES):
        assert p.dtype == e.dtype == torch.uint8 and p.device == e.device == device
        assert p.data.shape == (24, *shape) and e.shape == (k, *shape)
        merged = torch.cat((p.data, e), dim=0).contiguous()
        p.data = merged[:24]
        assert p.data.is_contiguous() and p.data.data_ptr() == merged.data_ptr()
        merged_tensors.append(merged)

    gs_ext = torch.cat((old_gs[:26], scales[0], old_gs[26:], scales[1])).contiguous()
    assert gs_ext.shape == (2 + 2 * ex,) and gs_ext.dtype == torch.float32
    gs_ext_i32 = gs_ext.cpu().numpy().view(np.int32)
    if "gs" in _placement:
        assert np.array_equal(
            gs_ext_i32, _placement["gs"][r, l].view(np.int32)
        ), f"scale mismatch rank={r} layer={l}"

    ix = torch.tensor([*map(int, slots), *range(24, ex)], device=device, dtype=torch.int64)
    samples = [t.index_select(0, ix).cpu().numpy() for t in merged_tensors]
    digests = [hashlib.sha256(b"".join(t[j].tobytes() for t in samples)).hexdigest() for j in range(2 * k)]
    if "hashes" in _placement:
        assert digests == _placement["hashes"][r, l].tolist(), f"packed weight hash mismatch rank={r} layer={l}"

    _layer_digests[l] = digests
    _layer_gs_i32[l] = gs_ext_i32.tolist()
    _views[l] = (tuple(merged_tensors[:2]), tuple(merged_tensors[2:]), gs_ext)
    _orig_views[l] = (
        (layer.w13_weight.data, layer.w13_weight_scale.data),
        (layer.w2_weight.data, layer.w2_weight_scale.data),
        old_gs,
    )
    _records[l] = dict(
        rank=r,
        layer=l,
        bytes=sum(t[24:].numel() for t in merged_tensors),
        gs_bytes=gs_ext.nbytes,
    )


def _run_bitwise_suite(primary_buf, rank: int, mode: str, n_rows: int, valid_rows: int, arm: int) -> dict:
    """Run 40-layer eager bitwise check comparing ordinary U375 vs T20 U375."""
    device = torch.device("cuda", rank % 8)
    seed_off = {"full_m18_arm3": 0, "mix32_pad_arm1": 77777, "mix_idle_pad_arm1": 99999, "m12_arm3": 55555}.get(mode, 12345)
    g = torch.Generator(device="cpu").manual_seed(20260707 + seed_off + rank * 1009)
    total_elems = 0
    total_diffs = 0
    nonfinite = 0
    nonzero_elems = 0
    from sglang.srt.layers.moe.sm120_fp4_mega import _fp4 as primary_fp4

    dist.barrier(group=_sync_group)
    for l in range(40):
        x = (torch.randn((n_rows, 5120), generator=g, dtype=torch.float32) * 0.25).to(
            device=device, dtype=torch.bfloat16
        ).contiguous()
        perm = torch.full((n_rows, 6), -1, dtype=torch.int32)
        if valid_rows > 0:
            perm[:valid_rows] = torch.stack([torch.randperm(384, generator=g)[:6] for _ in range(valid_rows)])
        perm = perm.to(device=device, dtype=torch.int32).contiguous()
        w = torch.softmax(
            torch.randn((n_rows, 6), generator=g, dtype=torch.float32), dim=-1
        ).to(device=device, dtype=torch.float32).contiguous()
        y_base = torch.empty_like(x)
        y_cand = torch.empty_like(x)

        ol1, ol2, ogs = _orig_views[l]
        primary_fp4().fp4_mega_moe_sm120(
            y_base, x, perm, w, ol1, ol2, primary_buf, ogs,
            activation_clamp=10.0, tile_tokens=16, stamps=None,
        )
        ml1, ml2, mgs = _views[l]
        _fp.fp4_mega_moe_sm120(
            y_cand, x, perm, w, ml1, ml2, _buf, mgs,
            activation_clamp=10.0, tile_tokens=16, stamps=None,
            mirror3_arm=arm, mirror3_layer=l,
        )
        diffs = int((y_base.view(torch.int16) != y_cand.view(torch.int16)).sum().item())
        nf = int((~torch.isfinite(y_cand)).sum().item())
        nz = int((y_cand[:valid_rows] != 0).sum().item()) if valid_rows > 0 else 0
        pad_nz = int((y_cand[valid_rows:] != 0).sum().item()) if valid_rows < n_rows else 0
        total_elems += y_base.numel()
        total_diffs += diffs
        nonfinite += nf
        nonzero_elems += nz
        assert diffs == 0 and nf == 0 and (valid_rows == 0 or nz > 0) and pad_nz == 0, (
            f"T20 bitwise check FAILED mode={mode} arm={arm} rank={rank} layer={l}: "
            f"diffs={diffs} nf={nf} nz={nz} pad_nz={pad_nz}"
        )
    torch.cuda.synchronize()
    err_base = primary_buf.error()
    err_m6 = _buf.error()
    assert err_base == 0 and err_m6 == 0, (mode, err_base, err_m6)
    _agree((total_elems, total_diffs, nonfinite, err_base, err_m6))
    return dict(
        mode=mode,
        n_rows=n_rows,
        valid_rows=valid_rows,
        arm=arm,
        layers=40,
        total_bf16_elems_per_rank=total_elems,
        total_diffs=total_diffs,
        nonfinite=nonfinite,
        nonzero_elems=nonzero_elems,
        err_base=err_base,
        err_move6=err_m6,
    )


@torch.inference_mode(False)
def verify_startup(primary_buf, rank: int):
    """Verify cross-rank replica weight/scale identity + 40-layer bitwise exactness for M18 (arm=3 & arm=1) & M12."""
    global _verified
    if not ENABLED or _verified:
        return
    assert sorted(_records) == sorted(_views) == list(range(40)), sorted(_records)
    expected_bytes = PER_SLOT_BYTES * _k_slots
    total_bytes = sum(x["bytes"] for x in _records.values())
    assert total_bytes == expected_bytes, (total_bytes, expected_bytes)

    local_meta = (
        [_layer_digests[l] for l in range(40)],
        [_layer_gs_i32[l] for l in range(40)],
    )
    all_meta = [None] * 16
    dist.all_gather_object(all_meta, local_meta, group=_sync_group)
    slots_all = _placement["slots"]
    k = _k_slots
    ex = 24 + k
    for l in range(40):
        for r in range(16):
            for j in range(k):
                owner = r ^ _xor_mask(j)
                q = int(slots_all[l, owner, j])
                assert all_meta[r][0][l][k + j] == all_meta[owner][0][l][j], (
                    f"replica hash mismatch layer={l} r={r} owner={owner} j={j}"
                )
                for off in (2, 2 + ex):
                    assert all_meta[r][1][l][off + 24 + j] == all_meta[owner][1][l][off + q], (
                        f"replica gs mismatch layer={l} r={r} owner={owner} j={j} off={off}"
                    )

    free_mem, total_mem = torch.cuda.mem_get_info()
    bitwise_summary = {"skipped": True}
    if VERIFY:
        s_full = _run_bitwise_suite(primary_buf, rank, "full_m18_arm3", 18, 18, FULL_ARM)
        mix32_layout = "1322323122222221"
        mix32_rows = int(mix32_layout[rank]) * 6
        s_mix32 = _run_bitwise_suite(primary_buf, rank, "mix32_pad_arm1", 18, mix32_rows, MIX_ARM)
        idle_rows = 0 if rank in (0, 7, 15) else (18 if rank in (1, 4, 6) else 6)
        s_idle = _run_bitwise_suite(primary_buf, rank, "mix_idle_pad_arm1", 18, idle_rows, MIX_ARM)
        suites = [s_full, s_mix32, s_idle]
        if M12_ENABLED:
            mix21_layout = "2221110121221111"
            mix21_rows = int(mix21_layout[rank]) * 6
            s_m12 = _run_bitwise_suite(primary_buf, rank, "m12_arm3", 12, mix21_rows, M12_ARM)
            suites.append(s_m12)
        if M24_ENABLED:
            s_m24_full = _run_bitwise_suite(primary_buf, rank, "full_m24_arm3", 24, 24, M24_FULL_ARM)
            mix48_layout = "4443333333333322"
            mix48_rows = int(mix48_layout[rank]) * 6
            s_m24_mix = _run_bitwise_suite(primary_buf, rank, "mix48_pad_arm1", 24, mix48_rows, M24_MIX_ARM)
            suites.extend([s_m24_full, s_m24_mix])
        if M30_ENABLED:
            s_m30_full = _run_bitwise_suite(primary_buf, rank, "full_m30_arm3", 30, 30, M30_FULL_ARM)
            mix64_layout = "3544545344444443"
            mix64_rows = int(mix64_layout[rank]) * 6
            s_m30_mix = _run_bitwise_suite(primary_buf, rank, "mix64_pad_arm1", 30, mix64_rows, M30_MIX_ARM)
            suites.extend([s_m30_full, s_m30_mix])
        bitwise_summary = dict(
            skipped=False,
            replica_cross_rank_verified=True,
            suites=suites,
            total_diffs=sum(s["total_diffs"] for s in suites),
            nonfinite=sum(s["nonfinite"] for s in suites),
        )

    row = dict(
        rank=rank,
        k_slots=_k_slots,
        host8=_host8,
        replica_bytes=total_bytes,
        coop=COOP,
        grid=GRID,
        early_shared=EARLY_SHARED,
        mix_enabled=MIX_ENABLED,
        m12_enabled=M12_ENABLED,
        full_arm=FULL_ARM,
        mix_arm=MIX_ARM,
        m12_arm=M12_ARM,
        free_bytes=free_mem,
        total_bytes=total_mem,
        allocated_bytes=torch.cuda.memory_allocated(),
        max_allocated_bytes=torch.cuda.max_memory_allocated(),
        bitwise=bitwise_summary,
    )
    (_log_dir() / f"move6_ready_{rank}.json").write_text(json.dumps(row, indent=2))
    logger.info(
        "T20 MOVE startup verified rank=%d K=%d replica=%.3f GiB free=%.2f GiB mix=%s m12=%s bitwise_diffs=%s",
        rank, _k_slots, total_bytes / (1024**3), free_mem / (1024**3), MIX_ENABLED, M12_ENABLED, bitwise_summary.get("total_diffs"),
    )
    _verified = True


def begin_capture(role: str, variant: str, n: int) -> bool:
    """Enable T20 U375 MegaMoE for target BS=3 (n=18) full/mixed and optionally BS=2 (n=12) full/mixed graphs."""
    global _capturing, _capture_arm, _capture_rows
    _capturing = False
    _captured_layers.clear()
    if not ENABLED:
        return False
    if role == "target" and n == 18:
        if variant in FULL_VARIANTS:
            _capturing = True
            _capture_arm = FULL_ARM if ARM >= 0 else -1
            _capture_rows = 18
        elif MIX_ENABLED and variant in MIX_VARIANTS:
            _capturing = True
            _capture_arm = MIX_ARM if ARM >= 0 else -1
            _capture_rows = 18
    elif role == "target" and n == 12 and M12_ENABLED:
        if variant in FULL_VARIANTS or (MIX_ENABLED and variant in MIX_VARIANTS):
            _capturing = True
            _capture_arm = M12_ARM if ARM >= 0 else -1
            _capture_rows = 12
    elif role == "target" and n == 24 and M24_ENABLED:
        if variant in FULL_VARIANTS:
            _capturing = True
            _capture_arm = M24_FULL_ARM if ARM >= 0 else -1
            _capture_rows = 24
        elif MIX_ENABLED and variant in MIX_VARIANTS:
            _capturing = True
            _capture_arm = M24_MIX_ARM if ARM >= 0 else -1
            _capture_rows = 24
    elif role == "target" and n == 30 and M30_ENABLED:
        if variant in FULL_VARIANTS:
            _capturing = True
            _capture_arm = M30_FULL_ARM if ARM >= 0 else -1
            _capture_rows = 30
        elif MIX_ENABLED and variant in MIX_VARIANTS:
            _capturing = True
            _capture_arm = M30_MIX_ARM if ARM >= 0 else -1
            _capture_rows = 30
    return _capturing


def end_capture() -> list[int]:
    global _capturing
    layers = list(_captured_layers)
    _capturing = False
    _captured_layers.clear()
    return layers


def active() -> bool:
    return ENABLED and _capturing and torch.cuda.is_current_stream_capturing()


def run_layer(layer_id: int, output, hidden_states, topk_ids, topk_weights, clamp: float):
    assert active() and _buf is not None and layer_id in _views
    n = _capture_rows
    assert hidden_states.shape == output.shape == (n, 5120), (hidden_states.shape, n)
    assert topk_ids.shape == topk_weights.shape == (n, 6), (topk_ids.shape, n)
    arm = _capture_arm
    if arm == -1:
        ol1, ol2, ogs = _orig_views[layer_id]
        _fp.fp4_mega_moe_sm120(
            output,
            hidden_states.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            ol1,
            ol2,
            _buf,
            ogs,
            activation_clamp=clamp,
            tile_tokens=16,
            stamps=None,
            mirror3_arm=-1,
            mirror3_layer=-1,
        )
    else:
        ml1, ml2, mgs = _views[layer_id]
        _fp.fp4_mega_moe_sm120(
            output,
            hidden_states.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            ml1,
            ml2,
            _buf,
            mgs,
            activation_clamp=clamp,
            tile_tokens=16,
            stamps=None,
            mirror3_arm=arm,
            mirror3_layer=layer_id,
        )
    _captured_layers.append(layer_id)


def counters_snapshot() -> dict:
    if not ENABLED or _buf is None:
        return {}
    raw = _buf.ext.counters()
    return {
        "err": int(raw[3]),
        "epoch": int(raw[5]),
        "k_slots": _k_slots,
        "host8": _host8,
        "coop": COOP,
        "grid": GRID,
        "early_shared": EARLY_SHARED,
        "mix_enabled": MIX_ENABLED,
        "m12_enabled": M12_ENABLED,
        "full_arm": FULL_ARM,
        "mix_arm": MIX_ARM,
        "m12_arm": M12_ARM,
    }
