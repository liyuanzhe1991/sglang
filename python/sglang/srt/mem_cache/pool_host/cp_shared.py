from __future__ import annotations

import ctypes
import ctypes.util
import logging
import math
import mmap
import os
import secrets
import socket
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_HUGEPAGE_BYTES_2MB = 2 * 1024 * 1024

try:
    _libc_name = ctypes.util.find_library("c") or "libc.so.6"
    _libc = ctypes.CDLL(_libc_name, use_errno=True)
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.madvise.restype = ctypes.c_int
    _libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    _libc.memset.restype = ctypes.c_void_p
except OSError:
    _libc = None


def is_cp_shared_host_enabled() -> bool:
    """Return True when single-node CP shared Host-L2 backing is requested and active."""
    if not envs.SGLANG_HICACHE_CP_SHARED_HOST.get():
        return False
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return False
    try:
        parallel = get_parallel()
    except (RuntimeError, ValueError):
        return False
    if parallel.attn_cp_size <= 1:
        return False
    if parallel.nnodes > 1:
        # Only share within a single physical host for now; verify co-location.
        return False
    return True


def is_cp_shared_host_owner() -> bool:
    """Return True for the CP rank that owns physical allocation & D2H writes."""
    if not is_cp_shared_host_enabled():
        return True
    return get_parallel().attn_cp_rank == 0


def cp_shared_host_group_size() -> int:
    """Number of CP ranks sharing one physical Host-L2 backing store on this node."""
    if not is_cp_shared_host_enabled():
        return 1
    return max(1, get_parallel().attn_cp_size)


def _send_fd(sock: socket.socket, fd: int, payload: bytes = b"ok") -> None:
    sock.sendmsg(
        [payload],
        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", fd))],
    )


def _recv_fd(sock: socket.socket) -> int:
    _, ancdata, _, _ = sock.recvmsg(16, socket.CMSG_SPACE(4))
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            (fd,) = struct.unpack("i", cmsg_data[:4])
            return fd
    raise RuntimeError("SCM_RIGHTS recvmsg did not deliver a file descriptor")


def _create_shared_memfd(name: str, alloc_bytes: int) -> tuple[int, mmap.mmap]:
    """Create an anonymous shared memfd, size it, and pre-fault all pages."""
    fd = None
    try:
        fd = os.memfd_create(name, flags=getattr(os, "MFD_CLOEXEC", 1))
    except (AttributeError, OSError):
        shm_path = f"/dev/shm/{name}_{secrets.token_hex(6)}.mmap"
        fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            os.unlink(shm_path)
        except OSError:
            pass

    try:
        os.ftruncate(fd, alloc_bytes)
        mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
        base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        if _libc is not None:
            # Best-effort THP hint on tmpfs/shmem; harmless if kernel ignores it.
            _libc.madvise(ctypes.c_void_p(base), ctypes.c_size_t(alloc_bytes), _MADV_HUGEPAGE)
        num_threads = envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.get()
        if num_threads <= 0:
            num_threads = min(16, max(1, (os.cpu_count() or 8) // 8))
        if _libc is not None and num_threads > 1 and alloc_bytes >= 32 * 1024 * 1024:
            chunk = max(_HUGEPAGE_BYTES_2MB, -(-alloc_bytes // num_threads))
            chunk = -(-chunk // _HUGEPAGE_BYTES_2MB) * _HUGEPAGE_BYTES_2MB
            ranges = [
                (off, min(chunk, alloc_bytes - off))
                for off in range(0, alloc_bytes, chunk)
            ]

            def _fault(rng: tuple[int, int]) -> None:
                off, sz = rng
                _libc.memset(ctypes.c_void_p(base + off), 0, ctypes.c_size_t(sz))

            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                list(pool.map(_fault, ranges))
        else:
            try:
                mm.madvise(_MADV_POPULATE_WRITE)
            except (OSError, ValueError):
                if _libc is not None:
                    _libc.memset(
                        ctypes.c_void_p(base), 0, ctypes.c_size_t(alloc_bytes)
                    )
                else:
                    mm.close()
                    mm = mmap.mmap(
                        fd,
                        alloc_bytes,
                        flags=mmap.MAP_SHARED | _MAP_POPULATE,
                        prot=_PROT_RW,
                    )
        return fd, mm
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        raise


def _map_received_fd(fd: int, alloc_bytes: int) -> mmap.mmap:
    """Map an already-prefaulted memfd into a peer process."""
    return mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)


class CPSharedHostBroker:
    """Coordinates single-node CP shared Host-L2 memfd sharing & write-before-read ordering.

    Within each `(node, pp_rank, attn_dp_rank, attn_tp_rank)` attention-CP group:
    - `attn_cp_rank == 0` creates each backing `memfd_create` buffer, pre-faults it,
      and delivers the fd to peers `attn_cp_rank = 1..cp_size-1` over an ephemeral
      Unix domain socket via `SCM_RIGHTS`.
    - All CP ranks also share a tiny 4 KiB control memfd holding an atomic monotonic
      `write_done_seq` counter (`int64[0]`). Every `start_writing()` increments a
      lockstep `submitted_write_seq` on all CP ranks; `CP0` performs the actual D2H
      copies and advances `write_done_seq` after its D2H CUDA event completes (on a
      dedicated lightweight watcher or during `writing_check` / on-demand `wait_writes`),
      while `CP1..N-1` skip redundant D2H copies and wait for `write_done_seq` before
      issuing any H2D load or draining write ACKs.
    """

    def __init__(
        self,
        *,
        cp_group: torch.distributed.ProcessGroup,
        cp_rank: int,
        cp_size: int,
        group_tag: str,
    ):
        self.cp_group = cp_group
        self.cp_rank = cp_rank
        self.cp_size = cp_size
        self.is_owner = cp_rank == 0
        self.group_tag = group_tag
        self._alloc_seq = 0
        self._closed = False
        self._sock_path: Optional[str] = None
        self._srv_sock: Optional[socket.socket] = None
        self._peer_conns: list[socket.socket] = []
        self._client_sock: Optional[socket.socket] = None

        # Verify all CP ranks share the same physical host (hostname + boot_id).
        boot_id = ""
        try:
            with open("/proc/sys/kernel/random/boot_id") as f:
                boot_id = f.read().strip()
        except OSError:
            boot_id = socket.gethostname()
        ident = (socket.gethostname(), boot_id)
        all_idents: list[Optional[tuple[str, str]]] = [None] * cp_size
        torch.distributed.all_gather_object(all_idents, ident, group=cp_group)
        if len(set(all_idents)) != 1:
            raise RuntimeError(
                "SGLANG_HICACHE_CP_SHARED_HOST=1 requires all ranks in an attn_cp_group "
                f"to run on the same physical node, got hosts={all_idents}"
            )

        # Establish ephemeral AF_UNIX socket channel for SCM_RIGHTS fd transfer.
        sock_path_box: list[Optional[str]] = [None]
        if self.is_owner:
            sock_path = os.path.join(
                tempfile.gettempdir(),
                f"sglang_cp_l2_{group_tag}_{os.getpid()}_{secrets.token_hex(4)}.sock",
            )
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(cp_size)
            self._sock_path = sock_path
            self._srv_sock = srv
            sock_path_box[0] = sock_path

        torch.distributed.broadcast_object_list(
            sock_path_box,
            src=torch.distributed.get_process_group_ranks(cp_group)[0],
            group=cp_group,
        )
        sock_path = sock_path_box[0]
        assert sock_path is not None

        if self.is_owner:
            self._srv_sock.settimeout(600.0)
            for _ in range(cp_size - 1):
                conn, _ = self._srv_sock.accept()
                conn.settimeout(600.0)
                self._peer_conns.append(conn)
            self._srv_sock.close()
            self._srv_sock = None
            try:
                os.unlink(sock_path)
            except OSError:
                pass
            self._sock_path = None
        else:
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cli.settimeout(600.0)
            cli.connect(sock_path)
            self._client_sock = cli

        # Create a small shared control page for lockstep D2H completion & read safety.
        # Layout (int64 slots):
        #   [0]: owner_write_done_seq  (monotonic seq of completed CP0 D2H batches)
        #   [1]: owner_write_submitted_seq (monotonic seq submitted by CP0)
        #   [2]: owner_alive_flag (1 while running, 0 on clean shutdown)
        #   [3]: owner_last_alloc_checksum (runtime lockstep assertion for host_indices)
        #   [4..4+cp_size-1]: per-rank load_done_seq (monotonic seq of completed H2D loads)
        #   [4+cp_size..4+2*cp_size-1]: per-rank load_submitted_seq
        self._ctrl_mm, self._ctrl_buf = self._allocate_control_page()
        self._ctrl_slots = 256
        self._ctrl_i64 = (ctypes.c_int64 * self._ctrl_slots).from_buffer(self._ctrl_mm)
        if self.is_owner:
            for i in range(self._ctrl_slots):
                self._ctrl_i64[i] = 0
            self._ctrl_i64[2] = 1

        # Local write & load sequence tracking.
        self._submitted_write_seq = 0
        self._submitted_load_seq = 0
        self._pending_owner_events: list[tuple[int, object]] = []
        self._pending_load_events: list[tuple[int, object]] = []
        self._watcher_lock = threading.Lock()
        self._watcher_cv = threading.Condition(self._watcher_lock)
        self._watcher_stop = False
        self._watcher_thread: Optional[threading.Thread] = None
        if self.is_owner:
            self._watcher_thread = threading.Thread(
                target=self._owner_completion_watcher,
                name=f"hicache-cp-shm-watch-{group_tag}",
                daemon=True,
            )
            self._watcher_thread.start()
        self._load_watcher_lock = threading.Lock()
        self._load_watcher_cv = threading.Condition(self._load_watcher_lock)
        self._load_watcher_stop = False
        self._load_watcher_thread: Optional[threading.Thread] = None
        if not self.is_owner:
            self._load_watcher_thread = threading.Thread(
                target=self._peer_load_completion_watcher,
                name=f"hicache-cp-shm-loadwatch-{group_tag}",
                daemon=True,
            )
            self._load_watcher_thread.start()

        torch.distributed.barrier(group=cp_group)
        logger.info(
            "Initialized CPSharedHostBroker (%s): cp_rank=%d/%d owner=%s",
            group_tag,
            cp_rank,
            cp_size,
            self.is_owner,
        )

    def _allocate_control_page(self) -> tuple[mmap.mmap, torch.Tensor]:
        alloc_bytes = mmap.PAGESIZE
        if self.is_owner:
            fd, mm = _create_shared_memfd(
                f"sglang_cp_ctrl_{self.group_tag}", alloc_bytes
            )
            try:
                for conn in self._peer_conns:
                    _send_fd(conn, fd)
            finally:
                os.close(fd)
        else:
            assert self._client_sock is not None
            fd = _recv_fd(self._client_sock)
            try:
                mm = _map_received_fd(fd, alloc_bytes)
            finally:
                os.close(fd)
        buf = torch.frombuffer(mm, dtype=torch.int64, count=8)
        return mm, buf

    def allocate_shared_tensor(
        self, dims: tuple, dtype: torch.dtype, *, label: str = "kv"
    ) -> torch.Tensor:
        """Allocate (owner) or map (peer) a shared CPU tensor backed by one memfd."""
        self._alloc_seq += 1
        numel = math.prod(dims)
        n_bytes = numel * torch.empty([], dtype=dtype).element_size()
        alloc_bytes = max(mmap.PAGESIZE, math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE)

        t0 = time.perf_counter()
        if self.is_owner:
            fd, mm = _create_shared_memfd(
                f"sglang_cp_l2_{self.group_tag}_{self._alloc_seq}",
                alloc_bytes,
            )
            try:
                for conn in self._peer_conns:
                    _send_fd(conn, fd)
            finally:
                os.close(fd)
        else:
            assert self._client_sock is not None
            fd = _recv_fd(self._client_sock)
            try:
                mm = _map_received_fd(fd, alloc_bytes)
            finally:
                os.close(fd)

        tensor = torch.frombuffer(mm, dtype=dtype, count=numel).reshape(dims)
        setattr(tensor, "_sglang_cp_shared_host", True)
        elapsed = time.perf_counter() - t0
        logger.info(
            "CPSharedHostBroker(%s) seq=%d label=%s: %s %.2f GiB in %.2fs (cp_rank=%d/%d)",
            self.group_tag,
            self._alloc_seq,
            label,
            "allocated+shared" if self.is_owner else "mapped-shared",
            alloc_bytes / (1024**3),
            elapsed,
            self.cp_rank,
            self.cp_size,
        )
        return tensor

    def finalize_setup(self) -> None:
        """Close ephemeral SCM_RIGHTS sockets once all host pools are constructed."""
        for conn in self._peer_conns:
            try:
                conn.close()
            except OSError:
                pass
        self._peer_conns.clear()
        if self._client_sock is not None:
            try:
                self._client_sock.close()
            except OSError:
                pass
            self._client_sock = None
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
            self._srv_sock = None
        if self._sock_path and os.path.exists(self._sock_path):
            try:
                os.unlink(self._sock_path)
            except OSError:
                pass
            self._sock_path = None

    # ---- Write-before-Read ordering between CP0 D2H and CP1..N-1 H2D ----

    def next_write_seq(self) -> int:
        self._submitted_write_seq += 1
        if self.is_owner:
            self._ctrl_i64[1] = self._submitted_write_seq
        return self._submitted_write_seq

    def current_submitted_write_seq(self) -> int:
        return self._submitted_write_seq

    def owner_register_write_event(self, seq: int, finish_event: object) -> None:
        """Record CP0's D2H finish_event so write_done_seq advances once DMA finishes."""
        assert self.is_owner
        with self._watcher_cv:
            self._pending_owner_events.append((seq, finish_event))
            self._watcher_cv.notify()

    def owner_poll_and_publish(self) -> int:
        """Poll completed owner events inline on the scheduler thread and publish seq."""
        if not self.is_owner:
            return int(self._ctrl_i64[0])
        done_seq = int(self._ctrl_i64[0])
        with self._watcher_lock:
            while self._pending_owner_events:
                seq, ev = self._pending_owner_events[0]
                if not ev.query():
                    break
                self._pending_owner_events.pop(0)
                if seq > done_seq:
                    done_seq = seq
            if done_seq > int(self._ctrl_i64[0]):
                self._ctrl_i64[0] = done_seq
        return done_seq

    def _owner_completion_watcher(self) -> None:
        """Background watcher on CP0 so peers waiting for write_done_seq wake promptly."""
        while True:
            with self._watcher_cv:
                while not self._pending_owner_events and not self._watcher_stop:
                    self._watcher_cv.wait(timeout=0.05)
                if self._watcher_stop and not self._pending_owner_events:
                    return
                seq, ev = self._pending_owner_events[0]
            # Wait outside lock so scheduler thread never blocks on enqueueing.
            try:
                ev.synchronize()
            except Exception:
                return
            with self._watcher_lock:
                if self._pending_owner_events and self._pending_owner_events[0][0] == seq:
                    self._pending_owner_events.pop(0)
                if seq > int(self._ctrl_i64[0]):
                    self._ctrl_i64[0] = seq

    def is_write_seq_done(self, seq: int) -> bool:
        if seq <= 0:
            return True
        if self.is_owner:
            return self.owner_poll_and_publish() >= seq
        return int(self._ctrl_i64[0]) >= seq

    def wait_write_seq_done(self, seq: int, timeout_s: float = 120.0) -> None:
        """Block until CP0's D2H write up to `seq` has completed in shared host RAM."""
        if seq <= 0:
            return
        if self.is_owner:
            while self.owner_poll_and_publish() < seq:
                with self._watcher_lock:
                    target = None
                    for s, ev in self._pending_owner_events:
                        if s >= seq:
                            target = ev
                            break
                if target is not None:
                    target.synchronize()
                    self.owner_poll_and_publish()
                    if int(self._ctrl_i64[0]) >= seq:
                        return
                time.sleep(0.0001)
            return

        # Peer rank: spin briefly then sleep lightly until CP0 publishes completion.
        if int(self._ctrl_i64[0]) >= seq:
            return
        deadline = time.monotonic() + timeout_s
        spins = 0
        while int(self._ctrl_i64[0]) < seq:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"CPSharedHostBroker({self.group_tag}): peer cp_rank={self.cp_rank} "
                    f"timed out after {timeout_s:.1f}s waiting for CP0 D2H write_seq={seq} "
                    f"(done_seq={int(self._ctrl_i64[0])}, submitted={int(self._ctrl_i64[1])})"
                )
            if spins < 200:
                spins += 1
            else:
                time.sleep(0.00005)

    def reset_write_seq(self) -> None:
        """Wait for any in-flight CP0 D2H writes and peer H2D loads before a cache reset."""
        self.wait_write_seq_done(self._submitted_write_seq)
        self.poll_load_events()
        if self.is_owner:
            self.wait_all_peers_loads_done(self._submitted_load_seq)

    def register_load_event(self, finish_event: object) -> int:
        """Track a local H2D load event so CP0 never overwrites pages still being read by peers."""
        self._submitted_load_seq += 1
        seq = self._submitted_load_seq
        self._ctrl_i64[4 + self.cp_size + self.cp_rank] = seq
        with self._load_watcher_cv:
            self._pending_load_events.append((seq, finish_event))
            self._load_watcher_cv.notify()
        return seq

    def _peer_load_completion_watcher(self) -> None:
        """Background watcher on peer CP ranks so CP0 wakes promptly when peer H2D completes."""
        done_idx = 4 + self.cp_rank
        while True:
            with self._load_watcher_cv:
                while not self._pending_load_events and not self._load_watcher_stop:
                    self._load_watcher_cv.wait(timeout=0.05)
                if self._load_watcher_stop and not self._pending_load_events:
                    return
                seq, ev = self._pending_load_events[0]
            try:
                ev.synchronize()
            except Exception:
                return
            with self._load_watcher_lock:
                if self._pending_load_events and self._pending_load_events[0][0] == seq:
                    self._pending_load_events.pop(0)
                if seq > int(self._ctrl_i64[done_idx]):
                    self._ctrl_i64[done_idx] = seq

    def poll_load_events(self) -> int:
        """Publish completed local H2D loads to shared control page."""
        done_idx = 4 + self.cp_rank
        done_seq = int(self._ctrl_i64[done_idx])
        with self._load_watcher_lock:
            while self._pending_load_events:
                seq, ev = self._pending_load_events[0]
                if not ev.query():
                    break
                self._pending_load_events.pop(0)
                if seq > done_seq:
                    done_seq = seq
            if done_seq > int(self._ctrl_i64[done_idx]):
                self._ctrl_i64[done_idx] = done_seq
        return done_seq

    def mark_load_done(self) -> None:
        """Called during loading_check after ack.finish_event.synchronize()."""
        self.poll_load_events()

    def current_submitted_load_seq(self) -> int:
        return self._submitted_load_seq

    def wait_all_peers_loads_done(self, target_seq: int, timeout_s: float = 120.0) -> None:
        """On CP0, ensure all peer CP ranks have completed H2D loads up to `target_seq`
        before CP0 overwrites potentially reused host slots."""
        if not self.is_owner or target_seq <= 0:
            return
        deadline = time.monotonic() + timeout_s
        spins = 0
        while True:
            all_done = True
            for r in range(1, self.cp_size):
                if int(self._ctrl_i64[4 + r]) < target_seq:
                    all_done = False
                    break
            if all_done:
                return
            if time.monotonic() > deadline:
                peer_done = [int(self._ctrl_i64[4 + r]) for r in range(self.cp_size)]
                raise TimeoutError(
                    f"CPSharedHostBroker({self.group_tag}): CP0 timed out waiting for peer "
                    f"H2D loads up to seq={target_seq} (peer_done={peer_done})"
                )
            if spins < 200:
                spins += 1
            else:
                time.sleep(0.00005)

    def note_host_eviction(self) -> None:
        """Called when host slots are freed/evicted; remembers the load seq that must
        finish on all peer CP ranks before CP0 overwrites newly reused slots."""
        self._evict_barrier_load_seq = max(
            getattr(self, "_evict_barrier_load_seq", 0), self._submitted_load_seq
        )

    def _hash_host_indices(
        self, host_indices: torch.Tensor, pool_transfers: Optional[list]
    ) -> int:
        """Compute a fast deterministic 63-bit digest of allocated host_indices."""
        h = 1469598103934665603

        def _mix_tensor(t: Optional[torch.Tensor]) -> None:
            nonlocal h
            if t is None or t.numel() == 0:
                h = (h * 1099511628211) & 0x7FFFFFFFFFFFFFFF
                return
            flat = t.detach().cpu().to(torch.int64).reshape(-1)
            n = int(flat.numel())
            first = int(flat[0].item())
            mid = int(flat[n // 2].item())
            last = int(flat[-1].item())
            total = int(flat.sum().item())
            for v in (n, first, mid, last, total):
                h = ((h ^ (v & 0x7FFFFFFFFFFFFFFF)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF

        _mix_tensor(host_indices)
        for tr in pool_transfers or ():
            if getattr(tr, "indices_from_pool", None) is None:
                _mix_tensor(getattr(tr, "host_indices", None))
        return h

    def record_or_verify_write_indices(
        self, seq: int, host_indices: torch.Tensor, pool_transfers: Optional[list]
    ) -> None:
        """Runtime lockstep invariant check: verify CP0 and CP1..N-1 allocated identical host_indices.

        Uses a 64-entry ring buffer in the shared control page (int64 slots [64..127]
        for seq tags and [128..191] for digests) with zero inter-process collectives.
        """
        digest = self._hash_host_indices(host_indices, pool_transfers)
        slot = seq & 63
        if self.is_owner:
            self._ctrl_i64[128 + slot] = digest
            self._ctrl_i64[64 + slot] = seq
        else:
            # Non-blocking check when CP0 has already published this seq (and not overwritten the ring).
            tag = int(self._ctrl_i64[64 + slot])
            if tag == seq:
                owner_digest = int(self._ctrl_i64[128 + slot])
                if owner_digest != digest:
                    raise RuntimeError(
                        f"CPSharedHostBroker({self.group_tag}): lockstep host_indices mismatch "
                        f"at write_seq={seq} on cp_rank={self.cp_rank}: "
                        f"owner_digest={owner_digest:#x} != local_digest={digest:#x}"
                    )

    def owner_wait_for_reused_slots_if_needed(self) -> None:
        """On CP0, before issuing a D2H write, wait for any peer H2D reads that
        predated the last host eviction (read-before-write hazard protection)."""
        if not self.is_owner:
            return
        target = getattr(self, "_evict_barrier_load_seq", 0)
        if target > 0:
            self.wait_all_peers_loads_done(target)
            self._evict_barrier_load_seq = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.finalize_setup()
        if self.is_owner:
            with self._watcher_cv:
                self._watcher_stop = True
                self._watcher_cv.notify_all()
            if self._watcher_thread is not None and self._watcher_thread.is_alive():
                self._watcher_thread.join(timeout=5.0)
            try:
                self._ctrl_i64[2] = 0
            except Exception:
                pass
        else:
            with self._load_watcher_cv:
                self._load_watcher_stop = True
                self._load_watcher_cv.notify_all()
            if (
                self._load_watcher_thread is not None
                and self._load_watcher_thread.is_alive()
            ):
                self._load_watcher_thread.join(timeout=5.0)
        self._ctrl_i64 = None
        self._ctrl_buf = None
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None


class CPSharedWriteEvent:
    """CUDA-Event-compatible handle for CP1..N-1 skipped D2H write acks.

    `query()` returns True only once CP0's D2H write for `seq` has completed,
    and `synchronize()` blocks until CP0's D2H write for `seq` has completed.
    """

    def __init__(self, broker: CPSharedHostBroker, seq: int):
        self._broker = broker
        self._seq = seq

    def query(self) -> bool:
        return self._broker.is_write_seq_done(self._seq)

    def synchronize(self) -> None:
        self._broker.wait_write_seq_done(self._seq)

    def elapsed_time(self, end_event) -> float:
        return 0.0


class CPSharedHostTensorAllocator:
    """HostTensorAllocator adapter backed by CPSharedHostBroker."""

    def __init__(self, broker: CPSharedHostBroker, label: str = "kv"):
        self.broker = broker
        self.label = label
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"CPSharedHostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        return self.broker.allocate_shared_tensor(dims, dtype, label=self.label)

    @classmethod
    def free_hugetlb_bytes(cls) -> int:
        return 0

    @classmethod
    def supports_hugetlb(cls) -> bool:
        return False
