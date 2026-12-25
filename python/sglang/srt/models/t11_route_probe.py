"""Lightweight opt-in 40-layer Top-6 routing collector for M18 / mix32 EPLB analysis.

Disabled by default (AX41_ROUTE_PROBE=0). NEVER enabled during timed benchmark runs.
When AX41_ROUTE_PROBE=1, captures topk_ids[T, 6] across all 40 target MoE layers for up to
AX41_ROUTE_PROBE_STEPS steps into a preallocated GPU ring buffer during CUDA graph replay
(zero CPU sync in hot path) and flushes to $LOG_DIR/routes_rank{rank}.npz when triggered
by touching $LOG_DIR/routes_flush.req (or at process exit via atexit).
"""

import atexit
import os
from pathlib import Path
import threading
import time
import numpy as np
import torch

ENABLED = os.getenv("AX41_ROUTE_PROBE") == "1"
MAX_STEPS = int(os.getenv("AX41_ROUTE_PROBE_STEPS", "64"))
SKIP_STEPS = int(os.getenv("AX41_ROUTE_PROBE_SKIP", "12"))
LAYERS = 40
_RAW_MAX_BS = int(os.getenv("AX41_MAX_BS", "0") or "0")
_MAX_BS = _RAW_MAX_BS if _RAW_MAX_BS >= 3 else (5 if os.getenv("AX41_BS5_ENABLE", "0") == "1" else (4 if os.getenv("AX41_BS4_ENABLE", "0") == "1" else 3))
MAX_ROWS = 6 * _MAX_BS
VALID_ROWS = tuple(6 * i for i in range(1, _MAX_BS + 1))
TOPK = 6

_rank = -1
_device = None
_staging = None     # [LAYERS, MAX_ROWS, TOPK] int32 on GPU
_history = None     # [MAX_STEPS, LAYERS, MAX_ROWS, TOPK] int32 on GPU
_meta = []          # list of (step, rows, variant, size)
_capturing = False
_seen_steps = 0
_recorded = 0
_flushed = False


def init(rank: int, device):
    global _rank, _device, _staging, _history
    if not ENABLED or _staging is not None:
        return
    _rank = int(rank)
    _device = device
    with torch.inference_mode(False):
        _staging = torch.full((LAYERS, MAX_ROWS, TOPK), -1, device=device, dtype=torch.int32)
        _history = torch.full((MAX_STEPS, LAYERS, MAX_ROWS, TOPK), -1, device=device, dtype=torch.int32)
    atexit.register(_flush)
    threading.Thread(target=_watch_flush, daemon=True).start()


def begin_capture(role: str, rows: int):
    global _capturing
    _capturing = bool(ENABLED and role == "target" and rows in VALID_ROWS)


def end_capture():
    global _capturing
    _capturing = False


def record_layer(layer_id: int, topk_ids: torch.Tensor):
    if not (_capturing and _staging is not None and 0 <= layer_id < LAYERS):
        return
    rows = topk_ids.shape[0]
    if rows <= MAX_ROWS and topk_ids.shape[1] == TOPK:
        _staging[layer_id, :rows].copy_(topk_ids.to(torch.int32))
        if rows < MAX_ROWS:
            _staging[layer_id, rows:].fill_(-1)


def after_replay(role: str, state: dict, rows: int, variant: str, size: int):
    global _seen_steps, _recorded
    if not (ENABLED and role == "target" and _history is not None and rows in VALID_ROWS):
        return
    if _recorded >= MAX_STEPS:
        return
    _seen_steps += 1
    if _seen_steps <= SKIP_STEPS:
        return
    _history[_recorded].copy_(_staging, non_blocking=True)
    _meta.append((int(state.get("step", -1)), int(rows), str(variant), int(size)))
    _recorded += 1


def _flush():
    global _flushed
    if not ENABLED or _flushed or _history is None or _recorded == 0:
        return
    _flushed = True
    try:
        torch.cuda.set_device(_device)
        torch.cuda.synchronize()
        arr = _history[:_recorded].cpu().numpy()
        out = Path(os.environ.get("LOG_DIR", "/tmp")) / f"routes_rank{_rank}.npz"
        np.savez_compressed(
            out,
            rank=_rank,
            topk_ids=arr,
            steps=np.array([m[0] for m in _meta], dtype=np.int64),
            rows=np.array([m[1] for m in _meta], dtype=np.int32),
            sizes=np.array([m[3] for m in _meta], dtype=np.int32),
            variants=np.array([m[2] for m in _meta]),
        )
    except Exception as exc:
        err = Path(os.environ.get("LOG_DIR", "/tmp")) / f"routes_rank{_rank}.err"
        err.write_text(repr(exc))


def _watch_flush():
    req = Path(os.environ.get("LOG_DIR", "/tmp")) / "routes_flush.req"
    while not _flushed:
        if req.exists():
            _flush()
            return
        time.sleep(0.5)
