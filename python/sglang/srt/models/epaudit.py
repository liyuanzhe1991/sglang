"""Startup-only layout evidence. Never alter weights, routing or graph execution."""

import hashlib
import json
import os
from pathlib import Path

import torch

def _log_root():
    raw = os.environ.get("LOG_DIR")
    return Path(raw) if raw else None


root = _log_root()
current = None
routes = set()
weights = set()
pending = None
enabled = os.environ.get("AX41_EP_AUDIT", "0") == "1" and root is not None


def record(rank, kind, row):
    target = _log_root()
    if target is None:
        return
    with (target / f"{kind}{rank}.jsonl").open("a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def metadata(info, rank):
    global current
    if not enabled:
        return
    expected = json.loads(Path("/layout/current.json").read_text())[
        "physical_to_logical_map"
    ]
    actual = info.physical_to_logical_map_cpu.tolist()
    inv = info.logical_to_rank_dispatch_physical_map.cpu().tolist()
    assert actual == expected and len(inv) == 40
    assert all(
        len(row) == 384 and all(inv[i][k] == j for j, k in enumerate(row))
        for i, row in enumerate(actual)
    )
    current = (rank, actual)
    record(
        rank,
        "mapping",
        {
            "sha": hashlib.sha256(
                Path("/layout/current.json").read_bytes()
            ).hexdigest(),
            "slots": 40 * 384,
            "ep": info.ep_size,
        },
    )


def weight(layer, buf, w13, s13, w2, s2, extra=()):
    if not enabled or current is None:
        return
    rank = int(buf.rank)
    key = (buf.fmt, int(layer.layer_id))
    if key in weights:
        return
    weights.add(key)
    n = int(buf.num_local_experts)
    is_target = buf.fmt == "nvfp4"
    assert current is not None and current[0] == rank
    if is_target:
        assert n == 24 and layer.uses_expert_location
        logical = current[1][key[1]][rank * n : (rank + 1) * n]
    else:
        assert n == 8 and not layer.uses_expert_location
        logical = list(range(rank * n, (rank + 1) * n))
    parts = []
    for t in [w13, s13, w2, s2, *extra]:
        assert t.shape[0] == n
        v = t.contiguous().view(torch.uint8).reshape(n, -1)
        # Retain a deterministic byte sample of each weight and scale tensor.
        parts.append(
            (v[:, ::4093] if v.shape[1] > 4093 else v).contiguous().cpu().numpy()
        )
    hashes = []
    for slot in range(n):
        h = hashlib.sha256()
        for a in parts:
            h.update(a[slot].tobytes())
        hashes.append(h.hexdigest())
    record(
        rank,
        "weights",
        {
            "fmt": key[0],
            "layer": key[1],
            "logical": logical,
            "digests": hashes,
            "lengths": [a.shape[1] for a in parts],
        },
    )


def mapped(logical, physical):
    global pending
    if not enabled or len(routes) >= 40 or torch.cuda.is_current_stream_capturing():
        return
    if logical.ndim == 2 and logical.shape[-1] == 6 and logical.shape[0] > 0:
        pending = (logical[:4].detach().clone(), physical[:4].detach().clone())


def u375(layer, buf, ids):
    global pending
    if (
        not enabled
        or buf.fmt != "nvfp4"
        or len(routes) >= 40
        or pending is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    l = int(layer.layer_id)
    if l in routes or not ids.shape[0]:
        return
    a, b = pending
    pending = None
    n = min(len(a), len(ids))
    original = a[:n].cpu().tolist()
    mapped = b[:n].cpu().tolist()
    given = ids[:n].cpu().tolist()
    if not any(x >= 0 for row in given for x in row):
        return
    if mapped != given:
        return
    for src, dst in zip(original, given):
        if any(not (0 <= v < 384 and current[1][l][v] == u) for u, v in zip(src, dst)):
            return
    record(
        int(buf.rank), "routes", {"layer": l, "logical": original, "physical": given}
    )
    routes.add(l)


def disable(rank):
    global enabled, pending
    if not enabled:
        return
    enabled = False
    pending = None
    record(rank, "sealed", {"routes": len(routes), "weights": len(weights)})

