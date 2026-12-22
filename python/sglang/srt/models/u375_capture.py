"""Diagnostic only: freeze eight B2 target replays on their own launch stream."""

import os
import threading
import time
import traceback
from pathlib import Path

import torch

LAYERS = 40
GRID = 312
STAMP_WORDS = GRID * 16
WIDTH = STAMP_WORDS + 12 * 6 // 2
SKIP = 12
SAMPLES = 8
_enabled = os.environ.get("AX41_U375_STAMPS") == "1"
_active = False
probe = None


class Probe:
    def __init__(self, buf, device, *, test=False):
        self.buf = buf
        self.device = device
        self.rank = int(buf.rank)
        assert buf.world == 16 and buf.fmt == "nvfp4" and not buf.shared_expert
        assert buf.transport == "host_p2p" and buf.gin_mask == (
            0xFF00 if self.rank < 8 else 0xFF
        )
        assert (
            buf.num_topk,
            buf.num_local_experts,
            buf.hidden,
            buf.intermediate_hidden,
        ) == (6, 24, 5120, 2304)
        assert buf.ext.grid_size(2) == GRID and os.environ.get(
            "DG_SM120_MEGA_MOE_NT8_E", "0"
        ) in ("", "0")
        assert test or (
            device.type == "cuda" and not torch.cuda.is_current_stream_capturing()
        )
        with torch.inference_mode(False):
            self.staging = torch.empty(
                (LAYERS, WIDTH), device=device, dtype=torch.int64
            )
            self.history = torch.empty(
                (SAMPLES, LAYERS, WIDTH), device=device, dtype=torch.int64
            )
        self.stamps = [row[:STAMP_WORDS].view(GRID, 16) for row in self.staging]
        self.ids = [
            row[STAMP_WORDS:].view(torch.int32).view(12, 6) for row in self.staging
        ]
        self.layers = []
        self.serials = []
        self.count = 0
        self.rids = None
        self.saved_event = None
        self.root = Path(os.environ.get("LOG_DIR", "."))
        if not test:
            threading.Thread(target=self._dump_when_idle, daemon=True).start()

    def reserve(self, state):
        assert (
            len(state["rids"]) == 2
            and state["mode"] == "DECODE"
            and state["tp4"]
            and not state["extend"]
        )
        uid = tuple(sorted(state["rids"]))
        if self.rids is None:
            self.rids = uid
        assert self.rids == uid
        ix = self.count - SKIP
        self.count += 1
        if 0 <= ix < SAMPLES:
            assert len(self.serials) == ix
            if ix:
                assert state["step"] == self.serials[-1] + 1
            self.staging.fill_(-2)
            return ix
        return None

    def done(self, index, state):
        if index is None:
            return
        self.history[index].copy_(self.staging, non_blocking=True)
        self.serials.append(state["step"])
        state["stamp_sample"] = index
        if index == SAMPLES - 1 and self.staging.is_cuda:
            self.saved_event = torch.cuda.Event()
            self.saved_event.record()

    def export(self):
        import numpy as np

        assert len(self.serials) == SAMPLES and self.layers == list(range(LAYERS))
        error = self.buf.error()
        assert error == 0
        cpu = self.history.cpu()
        stamps = (
            cpu[:, :, :STAMP_WORDS]
            .reshape(SAMPLES, LAYERS, GRID, 16)
            .contiguous()
            .numpy()
        )
        ids = (
            cpu[:, :, STAMP_WORDS:]
            .view(torch.int32)
            .reshape(SAMPLES, LAYERS, 12, 6)
            .contiguous()
            .numpy()
        )
        assert (stamps >= 0).all() and (stamps[:, :, :, 0] > 0).all()
        flat = stamps.reshape(-1, GRID, 16)
        assert (flat[1:, :, 0].min(axis=1) > flat[:-1, :, 5].max(axis=1)).all()
        assert ((ids >= 0) & (ids < 384)).all()
        result = dict(
            rank=self.rank,
            seed=20260707,
            role="target",
            fmt=self.buf.fmt,
            transport=self.buf.transport,
            nt=2,
            rows=12,
            ep=self.buf.world,
            gin_mask=int(self.buf.gin_mask),
            error=error,
            shared=int(self.buf.shared_expert),
            step=np.arange(SAMPLES, dtype=np.int64),
            layer=np.arange(LAYERS, dtype=np.int64),
            launch=np.array(self.serials, dtype=np.int64),
            stamps=stamps,
            topk=ids,
            eligible=self.count,
        )
        path = self.root / f"rank{self.rank}.npz"
        assert not path.exists()
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **result)
        tmp.replace(path)

    def _dump_when_idle(self):
        try:
            while not (self.root / "flush.request").exists():
                time.sleep(0.25)
            torch.cuda.set_device(self.device)
            assert self.saved_event is not None
            self.saved_event.synchronize()
            self.export()
        except Exception:
            (self.root / f"rank{self.rank}.dump_error").write_text(
                traceback.format_exc()
            )


def prepare(buf, device):
    global probe
    if _enabled and buf.fmt == "nvfp4" and probe is None:
        probe = Probe(buf, device)


def begin_capture(role, key):
    global _active
    _active = bool(
        _enabled
        and role == "target"
        and key.variant_label == "head_c1"
        and key.size == 2
        and key.attention_variant == "candidate_filtered"
    )
    if _active:
        assert probe is not None and not probe.layers


def end_capture():
    global _active
    _active = False


def slot(layer, buf, tile, ids):
    if not _active:
        return None
    assert buf is probe.buf and tile in (0, 16) and ids.shape == (12, 6)
    assert ids.device == probe.device and ids.dtype in (torch.int32, torch.int64)
    if torch.cuda.is_current_stream_capturing():
        probe.layers.append(layer)
    return probe.stamps[layer]


def keep_ids(layer, ids):
    if _active:
        probe.ids[layer].copy_(ids)


def replay(runner, key, batch, state):
    if not (
        _enabled
        and key.variant_label == "head_c1"
        and key.size == 2
        and not runner.model_runner.is_draft_worker
        and state
        and state["rids"]
        and all(r.startswith("da440102") and r.endswith("-0") for r in state["rids"])
    ):
        return runner.backend.replay(key, batch)
    assert key.attention_variant == "candidate_filtered" and runner.raw_num_token == 12
    assert probe.layers == list(range(LAYERS))
    i = probe.reserve(state)
    stream = torch.cuda.current_stream()
    result = runner.backend.replay(key, batch)
    assert torch.cuda.current_stream() == stream
    probe.done(i, state)
    return result
