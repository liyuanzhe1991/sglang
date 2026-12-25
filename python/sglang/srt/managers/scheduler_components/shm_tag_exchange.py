"""Shared-memory all-gather of a few small integers among the ranks of one host.

The scheduler loop runs two tiny CPU collectives on every pass (the request
broadcast size and the HiCache ready counts). Over the gloo backend each one
costs a few hundred microseconds even when every rank is ready. When all ranks
of the group share a host, this exchange replaces them with a shared-memory
table.

Every stored element carries the call's sequence tag in its high bits, and
readers check each element on its own. So the protocol needs no ordering
between stores of different elements, only single-copy atomic aligned 64-bit
loads and stores. The table is double-buffered by sequence parity: a rank can
reuse a slot only after every rank has published the next call, which a rank
does only after it has finished reading the previous call.

Enabled by SGLANG_OPT_SCHEDULER_SHM_SYNC=1 (default off). Groups that span hosts
keep the stock gloo path unless SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST=1 is also
set: then each host exchanges through shared memory and only the host leaders
meet in one small gloo all_gather (HierTagExchange).
"""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import time
from array import array
from multiprocessing import shared_memory
from typing import Dict, List, Optional, Sequence
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device

logger = logging.getLogger(__name__)

_TAG_BITS = 23
_VAL_BITS = 40
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1


class ShmTagExchange:
    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        width: int = 8,
        rows: Optional[int] = None,
    ):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = width
        # One row per rank for allgather; publish_rows / read_rows may use any row count.
        self.rows = self.world if rows is None else rows
        self.seq = 0
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        nbytes = 2 * self.rows * width * 8
        ranks = dist.get_process_group_ranks(group)
        self._creator = self.rank == 0
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name(f"edgex{kind}")
            )
            self.shm.buf[:nbytes] = bytes(nbytes)
            dist.broadcast_object_list([self.shm.name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            # The creator owns unlinking; do not let this process's tracker unlink it.
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])
        self.table = (ctypes.c_int64 * (2 * self.rows * width)).from_buffer(
            self.shm.buf
        )
        dist.barrier(group=group)

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        """Every rank passes the same number of values, each in [0, 2**40)."""
        n = len(values)
        assert n <= self.width and self.rows == self.world
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, values, tag)
        return self._wait_rows(base, n, tag)

    def publish_rows(self, table: Sequence[Sequence[int]]) -> None:
        """Single writer: stores every row of this call; the other ranks call read_rows."""
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        for r, row in enumerate(table):
            self._store(base + r * self.width, row, tag)

    def read_rows(self, n: int) -> List[List[int]]:
        self.seq += 1
        tag = self.seq & _TAG_MASK
        return self._wait_rows((self.seq & 1) * self.rows * self.width, n, tag)

    def _store(self, start: int, values: Sequence[int], tag: int) -> None:
        tagged = tag << _VAL_BITS
        for i, v in enumerate(values):
            if not 0 <= v <= _VAL_MASK:
                raise ValueError(f"shm exchange value out of range: {v}")
            self.table[start + i] = tagged | v

    def _wait_rows(self, base: int, n: int, tag: int) -> List[List[int]]:
        t = self.table
        out: List[List[int]] = []
        deadline = None
        for r in range(self.rows):
            row = base + r * self.width
            vals = []
            for i in range(n):
                x = t[row + i]
                while (x >> _VAL_BITS) != tag:
                    if deadline is None:
                        deadline = time.monotonic() + self.timeout_s
                    elif time.monotonic() > deadline:
                        raise RuntimeError(
                            f"shm exchange timed out after {self.timeout_s:.0f}s waiting "
                            f"for rank {r} (seq {self.seq}); a peer scheduler is stuck or dead"
                        )
                    os.sched_yield()
                    x = t[row + i]
                vals.append(x & _VAL_MASK)
            out.append(vals)
        return out

    def close(self):
        try:
            del self.table
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass


class _LeaderLink:
    """Persistent TCP connection between the two host leaders; one send and one exact
    receive per call (payloads are a few hundred bytes, so the sends never block)."""

    def __init__(self, leaders: dist.ProcessGroup, first: bool, timeout_s: float):
        from sglang.srt.utils.network import get_local_ip_auto

        server = None
        box: List[Optional[tuple]] = [None]
        if first:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind(("0.0.0.0", 0))
            server.listen(1)
            box[0] = (get_local_ip_auto(), server.getsockname()[1])
        src = dist.get_process_group_ranks(leaders)[0]
        dist.broadcast_object_list(box, src=src, group=leaders)
        if first:
            server.settimeout(timeout_s)
            self.sock, _ = server.accept()
            server.close()
        else:
            self.sock = socket.create_connection(box[0], timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def swap(self, payload: bytes) -> bytes:
        self.sock.sendall(len(payload).to_bytes(4, "little") + payload)
        size = int.from_bytes(self._recv_exact(4), "little")
        return self._recv_exact(size)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    "Shared-memory exchange leader link closed by the peer leader"
                )
            buf += chunk
        return bytes(buf)


class _LeaderMesh:
    """Persistent full-mesh TCP_NODELAY links among N >= 2 host leaders.

    Each call sends this leader's payload to all N-1 peers first, then receives
    one exact length-prefixed payload from each peer. Payloads are a few hundred
    bytes (well below SO_SNDBUF), so concurrent sendall never blocks and latency
    is ~1 RTT (~0.08-0.12 ms on 400G bond0) instead of Gloo's multi-round tree.
    """

    def __init__(
        self,
        leaders: dist.ProcessGroup,
        host: int,
        num_hosts: int,
        timeout_s: float,
    ):
        from sglang.srt.utils.network import get_local_ip_auto

        self.host = host
        self.num_hosts = num_hosts
        self.peers: Dict[int, socket.socket] = {}

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("0.0.0.0", 0))
        server.listen(max(1, num_hosts - 1))
        my_addr = (get_local_ip_auto(), server.getsockname()[1])

        addrs: List[Optional[tuple]] = [None] * num_hosts
        dist.all_gather_object(addrs, my_addr, group=leaders)

        # Higher host indices connect to lower host indices; each connector
        # writes its 4-byte host id so the acceptor identifies the peer cleanly.
        for peer in range(host):
            sock = socket.create_connection(addrs[peer], timeout=timeout_s)
            sock.settimeout(timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(host.to_bytes(4, "little"))
            self.peers[peer] = sock

        server.settimeout(timeout_s)
        for _ in range(num_hosts - 1 - host):
            sock, _ = server.accept()
            sock.settimeout(timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            peer_id = int.from_bytes(self._recv_exact(sock, 4), "little")
            self.peers[peer_id] = sock
        server.close()

        assert len(self.peers) == num_hosts - 1

    def allgather_bytes(self, payload: bytes) -> List[bytes]:
        framed = len(payload).to_bytes(4, "little") + payload
        for peer in range(self.num_hosts):
            if peer != self.host:
                self.peers[peer].sendall(framed)
        out: List[bytes] = [b""] * self.num_hosts
        out[self.host] = payload
        for peer in range(self.num_hosts):
            if peer != self.host:
                sock = self.peers[peer]
                size = int.from_bytes(self._recv_exact(sock, 4), "little")
                out[peer] = self._recv_exact(sock, size)
        return out

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    "Shared-memory exchange leader mesh closed by a peer leader"
                )
            buf += chunk
        return bytes(buf)


class HierTagExchange:
    """ShmTagExchange.allgather for a group that spans hosts: ranks exchange through
    shared memory on their host, and only the host leaders run one gloo all_gather."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        width: int = 8,
        leader_tcp: Optional[bool] = None,
    ):
        ranks = dist.get_process_group_ranks(group)
        me = dist.get_rank(group)
        hostnames: List[Optional[str]] = [None] * len(ranks)
        dist.all_gather_object(hostnames, socket.gethostname(), group=group)
        hosts = list(dict.fromkeys(hostnames))
        # Group ranks per host, in group-rank order (new_group keeps that order).
        self.members = [
            [i for i, h in enumerate(hostnames) if h == host] for host in hosts
        ]
        # new_group is collective over the default group: every rank creates every subgroup.
        local_groups = [
            dist.new_group([ranks[i] for i in m], backend="gloo") for m in self.members
        ]
        self.leaders = dist.new_group(
            [ranks[m[0]] for m in self.members], backend="gloo"
        )
        host = hosts.index(hostnames[me])
        self.is_leader = me == self.members[host][0]
        self.host = host
        self.world = len(ranks)
        self.width = width
        self.local_max = max(len(m) for m in self.members)
        self.local = ShmTagExchange(local_groups[host], kind + "l", width)
        self.full = ShmTagExchange(
            local_groups[host], kind + "f", width, rows=self.world
        )
        # Host leaders swap rows over persistent TCP_NODELAY link(s) instead of gloo all_gather.
        self.link = None
        self.mesh = None
        use_tcp = (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get()
            if leader_tcp is None
            else bool(leader_tcp)
        )
        if self.is_leader and use_tcp:
            if len(self.members) == 2:
                self.link = _LeaderLink(self.leaders, host == 0, self.local.timeout_s)
            elif len(self.members) > 2 and os.environ.get("AX41_DEP32_ENABLE", "0") == "1":
                self.mesh = _LeaderMesh(
                    self.leaders, host, len(self.members), self.local.timeout_s
                )

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        n = len(values)
        rows_here = self.local.allgather(values)
        if not self.is_leader:
            return self.full.read_rows(n)
        mine = [v for row in rows_here for v in row]
        if self.link is not None:
            peer = array("q")
            peer.frombytes(self.link.swap(array("q", mine).tobytes()))
            per_host = (
                [mine, peer.tolist()] if self.host == 0 else [peer.tolist(), mine]
            )
        elif self.mesh is not None:
            raw_list = self.mesh.allgather_bytes(array("q", mine).tobytes())
            per_host = []
            for idx, raw in enumerate(raw_list):
                if idx == self.host:
                    per_host.append(mine)
                else:
                    arr = array("q")
                    arr.frombytes(raw)
                    per_host.append(arr.tolist())
        else:
            flat = torch.zeros(self.local_max * n, dtype=torch.int64)
            flat[: len(mine)] = torch.tensor(mine, dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            dist.all_gather(outs, flat, group=self.leaders)
            per_host = [out.tolist() for out in outs]
        table: List[List[int]] = [[] for _ in range(self.world)]
        for m, vals in zip(self.members, per_host):
            for j, g in enumerate(m):
                table[g] = vals[j * n : (j + 1) * n]
        self.full.publish_rows(table)
        return table


_EXCHANGES: Dict[tuple, object] = {}


def get_shm_exchange(
    group: Optional[dist.ProcessGroup],
    kind: str,
    multihost: bool = False,
    *,
    width: int = 8,
    enabled_override: Optional[bool] = None,
    multihost_override: Optional[bool] = None,
    leader_tcp: Optional[bool] = None,
):
    """Collective on first call per (group, kind): every rank of the group must call it
    at the same point. Returns None (stock path) when disabled, under --sleep-on-idle,
    or when the group spans hosts and the caller did not opt in with multihost=True."""
    if group is None:
        return None
    key = (id(group), kind)
    if key not in _EXCHANGES:
        enabled = (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get()
            if enabled_override is None
            else bool(enabled_override)
        )
        allow_multihost = (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get()
            if multihost_override is None
            else bool(multihost_override)
        )
        if (
            not enabled
            # an idle rank 0 sleeps in its poller; the waiting ranks would spin meanwhile
            or get_device().sleep_on_idle
            or dist.get_world_size(group) <= 1
        ):
            _EXCHANGES[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            same = in_the_same_node_as(group, source_rank=0)
            if all(same):
                _EXCHANGES[key] = ShmTagExchange(group, kind, width=width)
                logger.info(
                    "Shared-memory exchange '%s' enabled for a %d-rank group (width=%d)",
                    kind,
                    dist.get_world_size(group),
                    width,
                )
            elif (
                multihost
                and allow_multihost
                and dist.get_world_size() == dist.get_world_size(group)
            ):
                # Only when this group is the whole default group, so the subgroup
                # creation inside is collective over exactly these ranks.
                _EXCHANGES[key] = HierTagExchange(
                    group, kind, width=width, leader_tcp=leader_tcp
                )
                logger.info(
                    "Hierarchical shared-memory exchange '%s' enabled for a %d-rank group on %d hosts (width=%d, tcp=%s)",
                    kind,
                    dist.get_world_size(group),
                    len(_EXCHANGES[key].members),
                    width,
                    (_EXCHANGES[key].link is not None or _EXCHANGES[key].mesh is not None),
                )
            else:
                _EXCHANGES[key] = None
    return _EXCHANGES[key]


def fold_u64(x: int) -> List[int]:
    """Split an arbitrary int into two 32-bit halves of its low 64 bits."""
    x &= (1 << 64) - 1
    return [x & 0xFFFFFFFF, x >> 32]


def encode_i64_row(values: Sequence[int]) -> List[int]:
    """Losslessly encode arbitrary signed 64-bit ints into 32-bit unsigned chunks
    for ShmTagExchange / HierTagExchange (each chunk in [0, 2**32) < 2**40)."""
    out: List[int] = []
    for v in values:
        u = int(v) & 0xFFFFFFFFFFFFFFFF
        out.append(u & 0xFFFFFFFF)
        out.append((u >> 32) & 0xFFFFFFFF)
    return out


def decode_i64_row(chunks: Sequence[int]) -> List[int]:
    """Invert ``encode_i64_row`` back to exact signed 64-bit Python ints."""
    out: List[int] = []
    for i in range(0, len(chunks), 2):
        u = (int(chunks[i]) & 0xFFFFFFFF) | ((int(chunks[i + 1]) & 0xFFFFFFFF) << 32)
        if u >= (1 << 63):
            u -= 1 << 64
        out.append(u)
    return out
