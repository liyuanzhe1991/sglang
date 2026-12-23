"""Two distinct GPUs per virtual stage. Eager copies, host rendezvous, no spin kernels."""
import ctypes as ct
import os
from collections import Counter
from datetime import timedelta
import threading
import torch
import torch.distributed as dist
from .fold_ipc import Handle
from .fold_test import MAPPING, log

pair = None
def initialize(runtime, small):
    global pair
    assert pair is None
    pair = Pair(runtime, small)

class Pair:
    def __init__(self, rt, small):
        self.rt = rt
        self.lock = threading.Lock()
        self.closed = False
        self.seq = 0
        self.stats = Counter()
        r = dist.get_rank()
        self.c = r % 2
        self.dev = MAPPING[r]
        self.ranks = [r // 2 * 2, r // 2 * 2 + 1]
        assert MAPPING[r ^ 1] != self.dev
        assert torch.cuda.can_device_access_peer(self.dev, MAPPING[r ^ 1])
        for a in range(0, 16, 2):
            group = dist.new_group([a, a + 1], backend="gloo", timeout=timedelta(seconds=70))
            if a == self.ranks[0]:
                self.group = group
        default_pair_mb = (
            256
            if os.environ.get("SGLANG_FOLD_IPC_LARGE_CHUNK", "0").lower() in ("1", "true")
            else 128
        )
        _pair_mb = int(os.environ.get("AX41_FOLD_PAIR_MB", str(default_pair_mb)))
        self.limit = (2 if small else max(default_pair_mb, _pair_mb)) * 1024**2
        self.slot_bytes = self.limit // 2
        self.read_stream = None
        self.failed = False
        self.event_calls = 0
        self.stream_switches = 0
        self.own = ct.c_void_p()
        self.peer = ct.c_void_p()
        h = Handle()
        rt.call("cudaMalloc", ct.byref(self.own), self.limit)
        rt.call("cudaIpcGetMemHandle", ct.byref(h), self.own)
        # Separate IPC events for even and odd generations. Keep exporters
        # alive until both contexts have drained and closed their imports.
        self.ready = [torch.cuda.Event(interprocess=True) for _ in range(2)]
        handles = [event.ipc_handle() for event in self.ready]
        ids = [None, None]
        dist.all_gather_object(ids, (r, bytes(h), handles), group=self.group)
        self.peer_ready = [
            torch.cuda.Event.from_ipc_handle(self.dev, handle)
            for handle in ids[1-self.c][2]
        ]
        assert [x[0] for x in ids] == self.ranks
        rt.call("cudaIpcOpenMemHandle", ct.byref(self.peer), Handle.from_buffer_copy(ids[1-self.c][1]), 1)
        dist.barrier(group=self.group)
        log("pair_open", ranks=self.ranks, size=self.limit)
    def run(self, ranks, kind, out, inp):
        with self.lock:
            if self.closed or self.failed:
                raise RuntimeError("pair is closed or failed")
            assert list(ranks) == self.ranks
            assert inp.device == out.device and inp.device.index == self.dev and inp.dtype == out.dtype
            c = self.c
            stream = torch.cuda.current_stream()
            assert stream.device.index == self.dev
            # Before any use of borrowed storage, join the last consumer,
            # including its wait on the opposite stream's previous publication.
            if self.read_stream is not None and self.read_stream.cuda_stream != stream.cuda_stream:
                stream.wait_event(self.read_stream.record_event())
                self.stream_switches += 1
            inp.record_stream(stream)
            out.record_stream(stream)
            x = inp.contiguous().view(-1)
            if kind in ("rs", "a2a"):
                assert x.numel() % 2 == 0
                local, send = x.view(2, -1)[c], x.view(2, -1)[1-c]
            else:
                local = send = x
            n = send.nbytes
            if n > self.slot_bytes:
                raise ValueError((kind, n, self.slot_bytes))
            slot = self.seq & 1
            offset = slot * self.slot_bytes
            # An interrupted exchange cannot safely be retried. A failed
            # publication sends a negative length so neither peer waits on it.
            self.failed = True
            try:
                self.rt.copy(self.peer.value + offset, send.data_ptr(), n, stream)
                self.ready[slot].record(stream)
            except RuntimeError:
                abort = torch.tensor([self.seq + 1, -1, -1, 0], device="cpu", dtype=torch.int64)
                dist.all_gather([torch.empty_like(abort) for _ in range(2)], abort, group=self.group)
                raise
            self.seq += 1
            self.stats[kind] += 1
            code = ("ag","rs","ar","a2a").index(kind)
            header = torch.tensor([self.seq,code,n,send.element_size()], device="cpu",dtype=torch.int64)
            headers = [torch.empty_like(header), torch.empty_like(header)]
            dist.all_gather(headers, header, group=self.group)
            if not torch.equal(*headers) or headers[0][0].item() != self.seq:
                raise ValueError(("inconsistent pair", headers))
            # The matching header follows record(n) on both hosts. Before
            # record(n+2) reuses this event, the n+1 header guarantees the
            # peer submitted wait(n). Its wait captured the original state.
            # Our wait(n) also orders write(n+1) after peer read(n-1).
            stream.wait_event(self.peer_ready[slot])
            remote = torch.empty_like(send)
            self.rt.copy(remote.data_ptr(), self.own.value + offset, n, stream)
            self.read_stream = stream
            if kind in ("ag","a2a"):
                assert out.numel() == 2 * remote.numel()
                shards = out.view(2,-1)
                shards[c].copy_(local)
                shards[1-c].copy_(remote)
            else:
                assert out.numel() == local.numel()
                out.copy_((local + remote).view_as(out))
            self.event_calls += 1
            self.failed = False
            return out
    def close(self):
        with self.lock:
            assert not self.closed
            self.closed = True
            torch.cuda.synchronize()
            dist.barrier(group=self.group)
            self.peer_ready.clear()
            self.rt.call("cudaIpcCloseMemHandle", self.peer)
            dist.barrier(group=self.group)
            self.ready.clear()
            self.rt.call("cudaFree", self.own)
            dist.barrier(group=self.group)
            log("pair_close", stats=dict(self.stats), seq=self.seq)
