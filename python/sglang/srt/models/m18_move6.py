"""Service integration for b3move6 (six-slot on-demand intra-NUMA transfer) on full M18 (BS=3) & mixed-load (mix32) graphs.

Explicitly gated behind AX41_M18_MOVE6=1. Default OFF: zero overhead or memory footprint when disabled.
Supports:
  - AX41_M18_MOVE6=1: enable six-slot move6 on full M18 (18-row) target CUDA graphs
  - AX41_M18_MOVE6_MIX=1|0: also cover dplocal size==3 mixed-load target graphs with -1 padding (default 1)
  - AX41_M18_MOVE6_COOP=1|0: cooperative launch (1) vs normal launch (0)
  - AX41_M18_MOVE6_GRID=312|304|300: grid CTA count (304 recommended with COOP=0 + EARLY_SHARED=1)
  - AX41_M18_MOVE6_EARLY_SHARED=0|1: fork alt_stream shared expert before router on non-idle M18 move6 graphs
  - AX41_M18_MOVE6_VERIFY=1: run startup 40-layer bitwise check (full BS=3 AND padded mix32 + idle-rank edge case)
    comparing ordinary U375 vs b3move6 U375 bit-for-bit on real weights.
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
COOP = int(os.getenv("AX41_M18_MOVE6_COOP", "1"))
GRID = int(os.getenv("AX41_M18_MOVE6_GRID", "312"))
EARLY_SHARED = os.getenv("AX41_M18_MOVE6_EARLY_SHARED", "0") == "1"
VERIFY = os.getenv("AX41_M18_MOVE6_VERIFY", "1") == "1"
ARM = int(os.getenv("AX41_M18_MOVE6_ARM", "1"))

REPLICAS_BYTES = 4777574400  # 40 * 6 * (3 * 5120 * 2304 * 9 // 16)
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
    "direct_bs2",
    "direct_bs1",
    "group",
    "bs2",
    "bs1",
    "idle_group",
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
_views = {}       # layer_id -> ((w13_30, ws13_30), (w2_30, ws2_30), gs_62)
_orig_views = {}  # layer_id -> ((w13_24, ws13_24), (w2_24, ws2_24), gs_50)
_records = {}
_layer_digests = {}  # layer_id -> list[str] of 12 packed weight hashes
_layer_gs_i32 = {}   # layer_id -> list[int] of 62 fp32 bit patterns
_capturing = False
_captured_layers = []
_verified = False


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
    global _fp, _buf, _team_group, _sync_group, _placement, _files, _model_root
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
    caps = {i: ext.mirror3_resources(i) for i in (-1, 0, 1, 2)}
    assert all(v[:4] == [1, 156, 2, 312] and v[-1] == 8192 and v[4] <= 128 for v in caps.values()), caps
    assert ext is not primary_buf.ext and ext.__file__ != primary_buf.ext.__file__
    assert "move6_m18" in ext.__file__
    wbytes = ext.window_bytes(rank, 16, 24, 128, 5120, 2304, 6)
    _agree((caps, wbytes, _fp.M18_WQE, COOP, GRID, EARLY_SHARED, MIX_ENABLED))

    _team_group = _eager_nccl_group()
    assert _team_group is not primary_buf.group
    _buf = _fp.Sm120Fp4MegaMoeBuffer(
        _team_group, "nvfp4", 384, 128, 6, 5120, 2304, "host_p2p"
    )
    assert _buf.ext is ext and not _buf.shared_expert and _buf.gin_mask == primary_buf.gin_mask

    _placement = dict(np.load(replicas_path, allow_pickle=False))
    slots_all = _placement["slots"]
    assert slots_all.shape == (40, 16, 6), slots_all.shape
    # Upload dynamic mc_plan into device constant memory so any window_tiles layout works seamlessly.
    if hasattr(ext, "set_mirror3_plan"):
        ext.set_mirror3_plan(slots_all.astype(np.int64).ravel().tolist())
    for i, slots in enumerate(slots_all):
        assert ext.mirror3_slots(i) == slots.ravel().tolist(), f"slot mismatch layer {i}"

    # Verify replicas p2l[:,:,:24] matches the currently mounted /layout/current.json if present.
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
        window_bytes=wbytes,
        wqe_bound=_fp.M18_WQE,
        coop=COOP,
        grid=GRID,
        early_shared=EARLY_SHARED,
        mix_enabled=MIX_ENABLED,
        replicas_path=str(replicas_path),
        caps=caps,
        ext_file=ext.__file__,
        parent_ext_file=primary_buf.ext.__file__,
        free_bytes=free_mem,
        total_bytes=total_mem,
    )
    (_log_dir() / f"move6_window_{rank}.json").write_text(json.dumps(meta, indent=2))
    logger.info(
        "M18 MOVE6 window ready rank=%d coop=%d grid=%d early_shared=%s mix=%s window=%d free=%.2f GiB",
        rank, COOP, GRID, EARLY_SHARED, MIX_ENABLED, wbytes, free_mem / (1024**3),
    )


def _load_extra_six(fp, device, layer_id, extra_ids):
    from safetensors import safe_open

    assert len(extra_ids) == 6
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
            torch.stack([get(e, w, "weight_scale_2") for e in extra_ids]).reshape(6).float()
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
    """Append the 6 intra-NUMA replica slots to a layer while keeping ordinary callers on a 24-slot view."""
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
    assert len(ids) == 30 and len(slots) == 6

    params = (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
    old_gs = layer._sm120_fp4_global_scales
    device = old_gs.device
    assert old_gs.shape == (50,) and old_gs.dtype == torch.float32

    extra, scales = _load_extra_six(primary_fp4, device, l, ids[24:])
    merged_tensors = []
    for p, e, shape in zip(params, extra, SHAPES):
        assert p.dtype == e.dtype == torch.uint8 and p.device == e.device == device
        assert p.data.shape == (24, *shape) and e.shape == (6, *shape)
        merged = torch.cat((p.data, e), dim=0).contiguous()
        p.data = merged[:24]
        assert p.data.is_contiguous() and p.data.data_ptr() == merged.data_ptr()
        merged_tensors.append(merged)

    gs62 = torch.cat((old_gs[:26], scales[0], old_gs[26:], scales[1])).contiguous()
    assert gs62.shape == (62,) and gs62.dtype == torch.float32
    gs62_i32 = gs62.cpu().numpy().view(np.int32)
    if "gs" in _placement:
        assert np.array_equal(
            gs62_i32, _placement["gs"][r, l].view(np.int32)
        ), f"scale mismatch rank={r} layer={l}"

    ix = torch.tensor([*map(int, slots), 24, 25, 26, 27, 28, 29], device=device, dtype=torch.int64)
    samples = [t.index_select(0, ix).cpu().numpy() for t in merged_tensors]
    digests = [hashlib.sha256(b"".join(t[j].tobytes() for t in samples)).hexdigest() for j in range(12)]
    if "hashes" in _placement:
        assert digests == _placement["hashes"][r, l].tolist(), f"packed weight hash mismatch rank={r} layer={l}"

    _layer_digests[l] = digests
    _layer_gs_i32[l] = gs62_i32.tolist()
    _views[l] = (tuple(merged_tensors[:2]), tuple(merged_tensors[2:]), gs62)
    _orig_views[l] = (
        (layer.w13_weight.data, layer.w13_weight_scale.data),
        (layer.w2_weight.data, layer.w2_weight_scale.data),
        old_gs,
    )
    _records[l] = dict(
        rank=r,
        layer=l,
        bytes=sum(t[24:].numel() for t in merged_tensors),
        gs_bytes=gs62.nbytes,
    )


def _run_bitwise_suite(primary_buf, rank: int, mode: str, valid_rows: int) -> dict:
    """Run 40-layer eager bitwise check comparing ordinary U375 vs b3move6 U375."""
    device = torch.device("cuda", rank % 8)
    seed_off = 0 if mode == "full_m18" else (77777 if mode == "mix32_pad" else 99999)
    g = torch.Generator(device="cpu").manual_seed(20260707 + seed_off + rank * 1009)
    total_elems = 0
    total_diffs = 0
    nonfinite = 0
    nonzero_elems = 0
    from sglang.srt.layers.moe.sm120_fp4_mega import _fp4 as primary_fp4

    dist.barrier(group=_sync_group)
    for l in range(40):
        x = (torch.randn((18, 5120), generator=g, dtype=torch.float32) * 0.25).to(
            device=device, dtype=torch.bfloat16
        ).contiguous()
        perm = torch.full((18, 6), -1, dtype=torch.int32)
        if valid_rows > 0:
            perm[:valid_rows] = torch.stack([torch.randperm(384, generator=g)[:6] for _ in range(valid_rows)])
        perm = perm.to(device=device, dtype=torch.int32).contiguous()
        w = torch.softmax(
            torch.randn((18, 6), generator=g, dtype=torch.float32), dim=-1
        ).to(device=device, dtype=torch.float32).contiguous()
        y_base = torch.empty_like(x)
        y_move6 = torch.empty_like(x)

        ol1, ol2, ogs = _orig_views[l]
        primary_fp4().fp4_mega_moe_sm120(
            y_base, x, perm, w, ol1, ol2, primary_buf, ogs,
            activation_clamp=10.0, tile_tokens=16, stamps=None,
        )
        ml1, ml2, mgs = _views[l]
        _fp.fp4_mega_moe_sm120(
            y_move6, x, perm, w, ml1, ml2, _buf, mgs,
            activation_clamp=10.0, tile_tokens=16, stamps=None,
            mirror3_arm=1, mirror3_layer=l,
        )
        diffs = int((y_base.view(torch.int16) != y_move6.view(torch.int16)).sum().item())
        nf = int((~torch.isfinite(y_move6)).sum().item())
        nz = int((y_move6[:valid_rows] != 0).sum().item()) if valid_rows > 0 else 0
        pad_nz = int((y_move6[valid_rows:] != 0).sum().item()) if valid_rows < 18 else 0
        total_elems += y_base.numel()
        total_diffs += diffs
        nonfinite += nf
        nonzero_elems += nz
        assert diffs == 0 and nf == 0 and (valid_rows == 0 or nz > 0) and pad_nz == 0, (
            f"M18 MOVE6 bitwise check FAILED mode={mode} rank={rank} layer={l}: "
            f"diffs={diffs} nf={nf} nz={nz} pad_nz={pad_nz}"
        )
    torch.cuda.synchronize()
    err_base = primary_buf.error()
    err_m6 = _buf.error()
    assert err_base == 0 and err_m6 == 0, (mode, err_base, err_m6)
    _agree((total_elems, total_diffs, nonfinite, err_base, err_m6))
    return dict(
        mode=mode,
        valid_rows=valid_rows,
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
    """Verify cross-rank replica weight/scale identity + 40-layer bitwise exactness for full M18 & padded mix32."""
    global _verified
    if not ENABLED or _verified:
        return
    assert sorted(_records) == sorted(_views) == list(range(40)), sorted(_records)
    total_bytes = sum(x["bytes"] for x in _records.values())
    assert total_bytes == REPLICAS_BYTES, (total_bytes, REPLICAS_BYTES)

    # Cross-rank exact hash & scale verification: every replica slot on rank r must match its intra-NUMA owner's primary slot.
    local_meta = (
        [_layer_digests[l] for l in range(40)],
        [_layer_gs_i32[l] for l in range(40)],
    )
    all_meta = [None] * 16
    dist.all_gather_object(all_meta, local_meta, group=_sync_group)
    slots_all = _placement["slots"]
    for l in range(40):
        for r in range(16):
            for j in range(6):
                owner = r ^ (1 + j % 3)
                q = int(slots_all[l, owner, j])
                assert all_meta[r][0][l][6 + j] == all_meta[owner][0][l][j], (
                    f"replica hash mismatch layer={l} r={r} owner={owner} j={j}"
                )
                for off in (2, 32):
                    assert all_meta[r][1][l][off + 24 + j] == all_meta[owner][1][l][off + q], (
                        f"replica gs mismatch layer={l} r={r} owner={owner} j={j} off={off}"
                    )

    free_mem, total_mem = torch.cuda.mem_get_info()
    bitwise_summary = {"skipped": True}
    if VERIFY:
        s_full = _run_bitwise_suite(primary_buf, rank, "full_m18", 18)
        # mix32 layout: 1322323122222221 -> requests per rank * 6 rows
        mix32_layout = "1322323122222221"
        mix32_rows = int(mix32_layout[rank]) * 6
        s_mix32 = _run_bitwise_suite(primary_buf, rank, "mix32_pad", mix32_rows)
        # Also test an idle-rank + mixed-rank pattern (ranks 0, 7, 15 have 0 rows / all -1 padding!)
        idle_rows = 0 if rank in (0, 7, 15) else (18 if rank in (1, 4, 6) else 6)
        s_idle = _run_bitwise_suite(primary_buf, rank, "mix_idle_pad", idle_rows)
        bitwise_summary = dict(
            skipped=False,
            replica_cross_rank_verified=True,
            suites=[s_full, s_mix32, s_idle],
            total_diffs=s_full["total_diffs"] + s_mix32["total_diffs"] + s_idle["total_diffs"],
            nonfinite=s_full["nonfinite"] + s_mix32["nonfinite"] + s_idle["nonfinite"],
        )

    row = dict(
        rank=rank,
        replica_bytes=total_bytes,
        coop=COOP,
        grid=GRID,
        early_shared=EARLY_SHARED,
        mix_enabled=MIX_ENABLED,
        free_bytes=free_mem,
        total_bytes=total_mem,
        allocated_bytes=torch.cuda.memory_allocated(),
        max_allocated_bytes=torch.cuda.max_memory_allocated(),
        bitwise=bitwise_summary,
    )
    (_log_dir() / f"move6_ready_{rank}.json").write_text(json.dumps(row, indent=2))
    logger.info(
        "M18 MOVE6 startup verified rank=%d replica=%.3f GiB free=%.2f GiB mix=%s bitwise_diffs=%s",
        rank, total_bytes / (1024**3), free_mem / (1024**3), MIX_ENABLED, bitwise_summary.get("total_diffs"),
    )
    _verified = True


def begin_capture(role: str, variant: str, n: int) -> bool:
    """Enable b3move6 for full BS=3 (18-row) and optionally dplocal size==3 mixed-load target graphs."""
    global _capturing
    _capturing = False
    _captured_layers.clear()
    if not ENABLED:
        return False
    if role == "target" and n == 18:
        if variant in FULL_VARIANTS:
            _capturing = True
        elif MIX_ENABLED and variant in MIX_VARIANTS:
            _capturing = True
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
    assert hidden_states.shape == output.shape == (18, 5120)
    assert topk_ids.shape == topk_weights.shape == (18, 6)
    if ARM == -1:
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
            mirror3_arm=ARM,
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
        "coop": COOP,
        "grid": GRID,
        "early_shared": EARLY_SHARED,
        "mix_enabled": MIX_ENABLED,
    }
