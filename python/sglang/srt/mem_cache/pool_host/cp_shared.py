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

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_COLLAPSE = 25  # Linux >= 6.1
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
_MAP_FIXED = 0x10
_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_HUGEPAGE_BYTES_2MB = 2 * 1024 * 1024
_COLLAPSE_CHUNK_BYTES = 64 * 1024 * 1024

_CUDA_EVENT_DISABLE_TIMING = 0x02
_CUDA_EVENT_INTERPROCESS = 0x04
_CUDA_IPC_EVENT_RING_SIZE = 64
_CUDA_IPC_EVENT_RING_MASK = _CUDA_IPC_EVENT_RING_SIZE - 1
_SYNC_PAGE_BYTES = 4096
_SYNC_STRIDE_BYTES = 64
_SYNC_WAIT_OFFSET_BYTES = 2048
_SYNC_SPIN_TIMEOUT_S = 120.0

try:
    _libc_name = ctypes.util.find_library("c") or "libc.so.6"
    _libc = ctypes.CDLL(_libc_name, use_errno=True)
    _libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    _libc.mmap.restype = ctypes.c_void_p
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.munmap.restype = ctypes.c_int
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.madvise.restype = ctypes.c_int
    _libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    _libc.memset.restype = ctypes.c_void_p
except OSError:
    _libc = None


def get_gpu_numa_node(device_id: int, local_world_size: int = 1) -> int:
    """Return the NUMA node ID for a logical CUDA device."""
    try:
        from sglang.srt.utils.numa_utils import _query_numa_node_for_gpu

        nodes = _query_numa_node_for_gpu(device_id)
        if nodes:
            return int(nodes[0])
    except Exception:
        pass
    try:
        node_dirs = sorted(
            int(name[4:])
            for name in os.listdir("/sys/devices/system/node")
            if name.startswith("node") and name[4:].isdigit()
        )
        if node_dirs and local_world_size > 1:
            idx = (device_id * len(node_dirs)) // local_world_size
            return node_dirs[min(idx, len(node_dirs) - 1)]
    except OSError:
        pass
    return 0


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
    """Return True for the NUMA-domain leader rank that owns physical allocation."""
    if not is_cp_shared_host_enabled():
        return True
    try:
        parallel = get_parallel()
    except (RuntimeError, ValueError):
        return True
    if parallel.attn_cp_rank == 0:
        return True
    if not torch.cuda.is_available():
        return False
    # Check whether this rank is the first CP rank in its NUMA domain.
    local_ranks = max(parallel.launch_world_size // max(parallel.nnodes, 1), 1)
    my_dev = torch.cuda.current_device()
    my_numa = get_gpu_numa_node(my_dev, local_ranks)
    cp_size = parallel.attn_cp_size
    base_dev = my_dev - parallel.attn_cp_rank
    for r in range(parallel.attn_cp_rank):
        if get_gpu_numa_node(max(0, base_dev + r), local_ranks) == my_numa:
            return False
    return True


def cp_shared_host_group_size() -> int:
    """Number of CP ranks sharing one physical NUMA-local Host-L2 backing store."""
    if not is_cp_shared_host_enabled():
        return 1
    try:
        parallel = get_parallel()
    except (RuntimeError, ValueError):
        return 1
    cp_size = max(1, parallel.attn_cp_size)
    local_ranks = max(parallel.launch_world_size // max(parallel.nnodes, 1), 1)
    if torch.cuda.is_available() and local_ranks >= cp_size:
        my_dev = torch.cuda.current_device()
        my_numa = get_gpu_numa_node(my_dev, local_ranks)
        base_dev = max(0, my_dev - parallel.attn_cp_rank)
        same_numa = sum(
            1
            for r in range(cp_size)
            if base_dev + r < local_ranks
            and get_gpu_numa_node(base_dev + r, local_ranks) == my_numa
        )
        if same_numa >= 1:
            return same_numa
    return cp_size


def _mmap_aligned_2m(fd: int, size: int, flags: int) -> tuple[int, ctypes.Array]:
    """Map ``size`` bytes at a 2 MiB-aligned virtual address."""
    if _libc is None:
        raise RuntimeError("libc unavailable for 2 MiB aligned mmap")
    map_failed = ctypes.c_void_p(-1).value
    reserve = _libc.mmap(
        None,
        size + _HUGEPAGE_BYTES_2MB,
        0,  # PROT_NONE
        mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        -1,
        0,
    )
    if reserve == map_failed:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    aligned = (reserve + _HUGEPAGE_BYTES_2MB - 1) & ~(_HUGEPAGE_BYTES_2MB - 1)
    lead = aligned - reserve
    tail = (reserve + size + _HUGEPAGE_BYTES_2MB) - (aligned + size)
    if lead:
        _libc.munmap(ctypes.c_void_p(reserve), lead)
    if tail:
        _libc.munmap(ctypes.c_void_p(aligned + size), tail)
    addr = _libc.mmap(
        ctypes.c_void_p(aligned),
        size,
        _PROT_RW,
        flags | _MAP_FIXED,
        fd,
        0,
    )
    if addr == map_failed:
        err = ctypes.get_errno()
        _libc.munmap(ctypes.c_void_p(aligned), size)
        raise OSError(err, os.strerror(err))
    buf = (ctypes.c_ubyte * size).from_address(aligned)
    return int(aligned), buf


class _CudaIpcEventHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _CudaIpcEventRuntime:
    def __init__(self) -> None:
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            find_loaded_library,
        )

        so_file = find_loaded_library("libcudart")
        lib = ctypes.CDLL(so_file if so_file is not None else "libcudart.so")
        self._event_create = lib.cudaEventCreateWithFlags
        self._event_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self._event_create.restype = ctypes.c_int

        self._event_destroy = lib.cudaEventDestroy
        self._event_destroy.argtypes = [ctypes.c_void_p]
        self._event_destroy.restype = ctypes.c_int

        self._ipc_get_handle = lib.cudaIpcGetEventHandle
        self._ipc_get_handle.argtypes = [
            ctypes.POINTER(_CudaIpcEventHandle),
            ctypes.c_void_p,
        ]
        self._ipc_get_handle.restype = ctypes.c_int

        self._ipc_open_handle = lib.cudaIpcOpenEventHandle
        self._ipc_open_handle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            _CudaIpcEventHandle,
        ]
        self._ipc_open_handle.restype = ctypes.c_int

        self._event_record = lib.cudaEventRecord
        self._event_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._event_record.restype = ctypes.c_int

        self._stream_wait_event = lib.cudaStreamWaitEvent
        self._stream_wait_event.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        self._stream_wait_event.restype = ctypes.c_int

    @staticmethod
    def _check(err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"{op} failed with cudaError={err}")

    def create_ipc_event(self) -> tuple[int, bytes]:
        ev = ctypes.c_void_p()
        self._check(
            self._event_create(
                ctypes.byref(ev),
                _CUDA_EVENT_DISABLE_TIMING | _CUDA_EVENT_INTERPROCESS,
            ),
            "cudaEventCreateWithFlags",
        )
        handle = _CudaIpcEventHandle()
        self._check(
            self._ipc_get_handle(ctypes.byref(handle), ev),
            "cudaIpcGetEventHandle",
        )
        return int(ev.value), bytes(handle.reserved)

    def open_ipc_event(self, raw_handle: bytes) -> int:
        handle = _CudaIpcEventHandle()
        ctypes.memmove(ctypes.byref(handle), raw_handle, 64)
        ev = ctypes.c_void_p()
        self._check(
            self._ipc_open_handle(ctypes.byref(ev), handle),
            "cudaIpcOpenEventHandle",
        )
        return int(ev.value)

    def destroy_event(self, ev: int) -> None:
        self._event_destroy(ctypes.c_void_p(ev))

    def record(self, ev: int, stream_ptr: int) -> None:
        self._check(
            self._event_record(ctypes.c_void_p(ev), ctypes.c_void_p(stream_ptr)),
            "cudaEventRecord",
        )

    def stream_wait(self, stream_ptr: int, ev: int) -> None:
        self._check(
            self._stream_wait_event(
                ctypes.c_void_p(stream_ptr), ctypes.c_void_p(ev), 0
            ),
            "cudaStreamWaitEvent",
        )


_CUDART_IPC_HANDLE: Optional[_CudaIpcEventRuntime] = None


def _get_cudart_ipc() -> _CudaIpcEventRuntime:
    global _CUDART_IPC_HANDLE
    if _CUDART_IPC_HANDLE is None:
        _CUDART_IPC_HANDLE = _CudaIpcEventRuntime()
    return _CUDART_IPC_HANDLE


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


def _create_memfd(name: str, alloc_bytes: int) -> int:
    """Create and size an anonymous memfd (falling back to unlinked /dev/shm)."""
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
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd


class CPSharedHostBroker:
    """Per-NUMA-domain CP shared Host-L2 broker with 2 MiB THP prefault & sharded D2H.

    Partitions the intra-node `attn_cp_group` by `(numa_node, pid_ns)` so:
    - Under `PP=2 (10,30) CP=4`: PP0 (GPU 0-3, NUMA 0) forms 1 domain of 4 ranks on
      NUMA 0; PP1 (GPU 4-7, NUMA 1) forms 1 domain of 4 ranks on NUMA 1.
    - Under `PP=1 CP=8`: GPU 0-3 form Domain 0 (4 ranks on NUMA 0) and GPU 4-7 form
      Domain 1 (4 ranks on NUMA 1) -> 4x RAM savings + ZERO cross-NUMA PCIe traffic!
    - Within each NUMA domain, all peers collaboratively prefault & MADV_COLLAPSE
      their own 2 MiB-aligned slices of each shared memfd on their local NUMA socket.
    - On D2H backup (`backup_from_device_all_layer`), all `domain_size` ranks shard
      the page copy (`host_rows[domain_rank::domain_size]`) for up to 4x aggregate
      D2H PCIe bandwidth, synchronized via a 64-slot CUDA IPC event ring + shared
      memory sequence page, plus strict Write-before-Read and Read-before-Write
      ordering and lockstep `host_indices` ring verification.
    """

    def __init__(
        self,
        *,
        cp_group: torch.distributed.ProcessGroup,
        cp_rank: int,
        cp_size: int,
        group_tag: str,
        gpu_device: Optional[torch.device] = None,
    ):
        self.cp_group = cp_group
        self.cp_rank = cp_rank
        self.cp_size = cp_size
        self.group_tag = group_tag
        self._alloc_seq = 0
        self._closed = False
        self._sock_path: Optional[str] = None
        self._srv_sock: Optional[socket.socket] = None
        self._peer_conns: list[socket.socket] = []
        self._client_sock: Optional[socket.socket] = None
        self._mapped_regions: list[tuple[int, int]] = []
        self._mapped_bufs: list[object] = []

        # Determine GPU device and NUMA domain for this rank.
        self._use_cuda = torch.cuda.is_available()
        if gpu_device is not None:
            self.gpu_device = (
                gpu_device
                if isinstance(gpu_device, torch.device)
                else torch.device(gpu_device)
            )
        elif self._use_cuda:
            self.gpu_device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.gpu_device = torch.device("cpu")
        self._device_index = (
            self.gpu_device.index
            if self.gpu_device.type == "cuda" and self.gpu_device.index is not None
            else (torch.cuda.current_device() if self._use_cuda else 0)
        )
        local_world = (
            torch.cuda.device_count() if self._use_cuda else max(cp_size, 1)
        )
        self.numa_node = (
            get_gpu_numa_node(self._device_index, local_world)
            if self.gpu_device.type == "cuda"
            else 0
        )

        # Verify all CP ranks share the same physical host and partition by NUMA domain.
        boot_id = ""
        try:
            with open("/proc/sys/kernel/random/boot_id") as f:
                boot_id = f.read().strip()
        except OSError:
            boot_id = socket.gethostname()
        try:
            pid_ns = os.stat("/proc/self/ns/pid").st_ino
        except OSError:
            pid_ns = 0
        ident = (socket.gethostname(), boot_id, self.numa_node, pid_ns)
        all_idents: list[Optional[tuple[str, str, int, int]]] = [None] * cp_size
        torch.distributed.all_gather_object(all_idents, ident, group=cp_group)
        host_set = {(x[0], x[1]) for x in all_idents if x is not None}
        if len(host_set) != 1:
            raise RuntimeError(
                "SGLANG_HICACHE_CP_SHARED_HOST=1 requires all ranks in an attn_cp_group "
                f"to run on the same physical node, got hosts={host_set}"
            )

        my_domain_key = (self.numa_node, pid_ns)
        self.domain_ranks = [
            r
            for r, info in enumerate(all_idents)
            if info is not None and (info[2], info[3]) == my_domain_key
        ]
        self.domain_size = len(self.domain_ranks)
        self.domain_rank = self.domain_ranks.index(cp_rank)
        self.leader_cp_rank = self.domain_ranks[0]
        self.num_domains = len(
            {(info[2], info[3]) for info in all_idents if info is not None}
        )
        self.all_numa_nodes = sorted(
            {info[2] for info in all_idents if info is not None}
        )
        self._peer_domain_ranks = [
            d for d in range(self.domain_size) if d != self.domain_rank
        ]
        self.is_owner = self.domain_rank == 0
        self.parallel_d2h = self.domain_size > 1 and self.gpu_device.type == "cuda"

        # Establish per-domain ephemeral AF_UNIX socket channel for SCM_RIGHTS fd transfer.
        sock_path_local: Optional[str] = None
        if self.is_owner and self.domain_size > 1:
            sock_path_local = os.path.join(
                tempfile.gettempdir(),
                f"sglang_cp_l2_{group_tag}_n{self.numa_node}_{os.getpid()}_{secrets.token_hex(4)}.sock",
            )
            if os.path.exists(sock_path_local):
                os.unlink(sock_path_local)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path_local)
            srv.listen(self.domain_size)
            self._sock_path = sock_path_local
            self._srv_sock = srv

        all_sock_paths: list[Optional[str]] = [None] * cp_size
        torch.distributed.all_gather_object(all_sock_paths, sock_path_local, group=cp_group)
        leader_sock_path = all_sock_paths[self.leader_cp_rank]

        if self.domain_size > 1:
            if self.is_owner:
                assert self._srv_sock is not None
                self._srv_sock.settimeout(600.0)
                for _ in range(self.domain_size - 1):
                    conn, _ = self._srv_sock.accept()
                    conn.settimeout(600.0)
                    self._peer_conns.append(conn)
                self._srv_sock.close()
                self._srv_sock = None
                if self._sock_path and os.path.exists(self._sock_path):
                    try:
                        os.unlink(self._sock_path)
                    except OSError:
                        pass
                self._sock_path = None
            else:
                assert leader_sock_path is not None
                cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                cli.settimeout(600.0)
                cli.connect(leader_sock_path)
                self._client_sock = cli

        # Create per-domain shared control page (4 KiB):
        #   [0]: owner_write_done_seq  (legacy single-writer / aggregate done seq)
        #   [1]: owner_write_submitted_seq
        #   [2]: owner_alive_flag (1 while running, 0 on clean shutdown)
        #   [3]: reserved
        #   [4..4+domain_size-1]: per-domain-rank load_done_seq
        #   [4+domain_size..4+2*domain_size-1]: per-domain-rank load_submitted_seq
        #   [32..32+domain_size-1]: per-domain-rank write_done_seq (parallel D2H completion)
        #   [64..127]: 64-slot ring seq tags for lockstep host_indices verification
        #   [128..191]: 64-slot ring digests for lockstep host_indices verification
        self._ctrl_mm, self._ctrl_buf = self._allocate_control_page()
        self._ctrl_slots = 256
        self._ctrl_i64 = (ctypes.c_int64 * self._ctrl_slots).from_buffer(self._ctrl_mm)
        if self.is_owner:
            for i in range(self._ctrl_slots):
                self._ctrl_i64[i] = 0
            self._ctrl_i64[2] = 1

        # Create per-domain 4 KiB IPC sync page + 64-slot CUDA IPC event ring
        # for fast GPU-stream-to-GPU-stream synchronization after sharded D2H writes.
        self._ipc_seq = 0
        self._ipc_sync_addr = 0
        self._ipc_record_seq: list[ctypes.c_uint64] = []
        self._ipc_wait_seq: list[ctypes.c_uint64] = []
        self._my_ipc_events: list[int] = []
        self._peer_ipc_events: dict[int, list[int]] = {}
        self._cudart_ipc: Optional[_CudaIpcEventRuntime] = None

        if self.parallel_d2h:
            self._init_cuda_ipc_ring()

        # Local write & load sequence tracking.
        self._submitted_write_seq = 0
        self._submitted_load_seq = 0
        self._evict_barrier_load_seq = 0
        self._pending_write_events: list[tuple[int, object]] = []
        self._pending_load_events: list[tuple[int, object]] = []
        self._watcher_lock = threading.Lock()
        self._watcher_cv = threading.Condition(self._watcher_lock)
        self._watcher_stop = False
        self._watcher_thread: Optional[threading.Thread] = None
        if self.is_owner or self.parallel_d2h:
            self._watcher_thread = threading.Thread(
                target=self._write_completion_watcher,
                name=f"hicache-cp-shm-watch-{group_tag}-d{self.domain_rank}",
                daemon=True,
            )
            self._watcher_thread.start()

        self._load_watcher_lock = threading.Lock()
        self._load_watcher_cv = threading.Condition(self._load_watcher_lock)
        self._load_watcher_stop = False
        self._load_watcher_thread: Optional[threading.Thread] = None
        if self.domain_size > 1:
            self._load_watcher_thread = threading.Thread(
                target=self._load_completion_watcher,
                name=f"hicache-cp-shm-loadwatch-{group_tag}-d{self.domain_rank}",
                daemon=True,
            )
            self._load_watcher_thread.start()

        torch.distributed.barrier(group=cp_group)
        logger.info(
            "Initialized CPSharedHostBroker (%s): cp_rank=%d/%d numa=%d "
            "domains=%d domain_rank=%d/%d owner=%s parallel_d2h=%s",
            group_tag,
            cp_rank,
            cp_size,
            self.numa_node,
            self.num_domains,
            self.domain_rank,
            self.domain_size,
            self.is_owner,
            self.parallel_d2h,
        )

    def _share_fd_in_domain(self, name: str, alloc_bytes: int) -> int:
        """Create a memfd on domain leader and send it to domain peers via SCM_RIGHTS."""
        if self.domain_size == 1:
            return _create_memfd(name, alloc_bytes)
        if self.is_owner:
            fd = _create_memfd(name, alloc_bytes)
            for conn in self._peer_conns:
                _send_fd(conn, fd)
            return fd
        assert self._client_sock is not None
        return _recv_fd(self._client_sock)

    def _init_cuda_ipc_ring(self) -> None:
        if self.domain_size * _SYNC_STRIDE_BYTES > _SYNC_WAIT_OFFSET_BYTES:
            raise RuntimeError(
                f"CP shared IPC sync page overflow for domain_size={self.domain_size}"
            )
        sync_fd = self._share_fd_in_domain(
            f"sglang_cp_ipc_{self.group_tag}_n{self.numa_node}",
            _SYNC_PAGE_BYTES,
        )
        try:
            assert _libc is not None
            map_failed = ctypes.c_void_p(-1).value
            sync_addr = _libc.mmap(
                None,
                _SYNC_PAGE_BYTES,
                _PROT_RW,
                mmap.MAP_SHARED,
                sync_fd,
                0,
            )
            if sync_addr == map_failed:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
        finally:
            os.close(sync_fd)
        self._ipc_sync_addr = int(sync_addr)
        self._ipc_record_seq = [
            ctypes.c_uint64.from_address(self._ipc_sync_addr + d * _SYNC_STRIDE_BYTES)
            for d in range(self.domain_size)
        ]
        self._ipc_wait_seq = [
            ctypes.c_uint64.from_address(
                self._ipc_sync_addr + _SYNC_WAIT_OFFSET_BYTES + d * _SYNC_STRIDE_BYTES
            )
            for d in range(self.domain_size)
        ]

        self._cudart_ipc = _get_cudart_ipc()
        my_handles: list[bytes] = []
        with torch.cuda.device(self.gpu_device):
            for _ in range(_CUDA_IPC_EVENT_RING_SIZE):
                ev, handle = self._cudart_ipc.create_ipc_event()
                self._my_ipc_events.append(ev)
                my_handles.append(handle)
        all_handles: list[Optional[list[bytes]]] = [None] * self.cp_size
        torch.distributed.all_gather_object(all_handles, my_handles, group=self.cp_group)
        with torch.cuda.device(self.gpu_device):
            for p in self._peer_domain_ranks:
                peer_cp_rank = self.domain_ranks[p]
                peer_handles = all_handles[peer_cp_rank]
                assert peer_handles is not None
                self._peer_ipc_events[p] = [
                    self._cudart_ipc.open_ipc_event(h) for h in peer_handles
                ]

    def _allocate_control_page(self) -> tuple[mmap.mmap, torch.Tensor]:
        alloc_bytes = mmap.PAGESIZE
        fd = self._share_fd_in_domain(
            f"sglang_cp_ctrl_{self.group_tag}_n{self.numa_node}",
            alloc_bytes,
        )
        try:
            mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
        finally:
            os.close(fd)
        buf = torch.frombuffer(mm, dtype=torch.int64, count=8)
        return mm, buf

    def allocate_shared_tensor(
        self, dims: tuple, dtype: torch.dtype, *, label: str = "kv"
    ) -> torch.Tensor:
        """Allocate/map a NUMA-local 2 MiB THP shared CPU tensor across domain peers."""
        self._alloc_seq += 1
        numel = math.prod(dims)
        n_bytes = numel * torch.empty([], dtype=dtype).element_size()
        use_aligned_2m = _libc is not None and n_bytes >= _HUGEPAGE_BYTES_2MB
        if use_aligned_2m:
            map_bytes = (n_bytes + _HUGEPAGE_BYTES_2MB - 1) & ~(_HUGEPAGE_BYTES_2MB - 1)
        else:
            map_bytes = max(
                mmap.PAGESIZE, math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE
            )

        t0 = time.perf_counter()
        fd = self._share_fd_in_domain(
            f"sglang_cp_l2_{self.group_tag}_n{self.numa_node}_{self._alloc_seq}",
            map_bytes,
        )
        try:
            if use_aligned_2m:
                map_addr, buf = _mmap_aligned_2m(fd, map_bytes, mmap.MAP_SHARED)
                self._mapped_regions.append((map_addr, map_bytes))
                self._mapped_bufs.append(buf)
                _libc.madvise(
                    ctypes.c_void_p(map_addr),
                    ctypes.c_size_t(map_bytes),
                    _MADV_HUGEPAGE,
                )
                # Parallel NUMA-local prefault + 2 MiB THP collapse across domain peers:
                # every rank in the NUMA domain faults and collapses its own 2 MiB-aligned
                # slice on its local NUMA socket before cudaHostRegister.
                total_hp = map_bytes // _HUGEPAGE_BYTES_2MB
                start_hp = (total_hp * self.domain_rank) // self.domain_size
                end_hp = (total_hp * (self.domain_rank + 1)) // self.domain_size
                slice_start = start_hp * _HUGEPAGE_BYTES_2MB
                slice_end = end_hp * _HUGEPAGE_BYTES_2MB
                if slice_end > slice_start:
                    chunks = [
                        (off, min(_COLLAPSE_CHUNK_BYTES, slice_end - off))
                        for off in range(slice_start, slice_end, _COLLAPSE_CHUNK_BYTES)
                    ]

                    def _fault_and_collapse(item: tuple[int, int]) -> None:
                        off, length = item
                        rc = _libc.madvise(
                            ctypes.c_void_p(map_addr + off),
                            ctypes.c_size_t(length),
                            _MADV_POPULATE_WRITE,
                        )
                        if rc != 0:
                            np.frombuffer(buf, dtype=np.uint8)[
                                off : off + length : mmap.PAGESIZE
                            ] = 0
                        _libc.madvise(
                            ctypes.c_void_p(map_addr + off),
                            ctypes.c_size_t(length),
                            _MADV_COLLAPSE,
                        )

                    if len(chunks) <= 2:
                        for item in chunks:
                            _fault_and_collapse(item)
                    else:
                        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
                            for _ in ex.map(_fault_and_collapse, chunks):
                                pass
                tensor = torch.frombuffer(buf, dtype=dtype, count=numel).reshape(dims)
            else:
                mm = mmap.mmap(fd, map_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
                self._mapped_bufs.append(mm)
                if self.is_owner:
                    try:
                        mm.madvise(_MADV_POPULATE_WRITE)
                    except (OSError, ValueError):
                        mm[:map_bytes] = b"\x00" * map_bytes
                tensor = torch.frombuffer(mm, dtype=dtype, count=numel).reshape(dims)
        finally:
            os.close(fd)

        # Wait until all domain ranks finish prefaulting + collapsing before cudaHostRegister.
        torch.distributed.barrier(group=self.cp_group)
        setattr(tensor, "_sglang_cp_shared_host", True)
        elapsed = time.perf_counter() - t0
        logger.info(
            "CPSharedHostBroker(%s) seq=%d label=%s: %s %.2f GiB in %.2fs "
            "(numa=%d domain_rank=%d/%d thp_2m=%s)",
            self.group_tag,
            self._alloc_seq,
            label,
            "allocated+shared" if self.is_owner else "mapped-shared",
            map_bytes / (1024**3),
            elapsed,
            self.numa_node,
            self.domain_rank,
            self.domain_size,
            use_aligned_2m,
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

    # ---- CUDA IPC event ring synchronization for sharded parallel D2H ----

    @staticmethod
    def _wait_ipc_counter(
        counter: ctypes.c_uint64, target: int, peer: int, label: str
    ) -> None:
        if counter.value >= target:
            return
        spins = 0
        deadline = time.monotonic() + _SYNC_SPIN_TIMEOUT_S
        while counter.value < target:
            spins += 1
            if spins >= 64:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for CP shared HiCache peer {peer} "
                        f"{label} >= {target} (observed {counter.value})"
                    )
                os.sched_yield()
                spins = 0

    def sync_after_sharded_write(
        self, stream_ptr: int, *, leader_only: bool = False
    ) -> None:
        """GPU-stream-level barrier across domain peers after a sharded D2H copy.

        Ensures every peer's D2H stream waits on all peers' D2H CUDA IPC events
        so the completion event recorded on `stream_ptr` covers the full set of
        sharded pages written by all ranks in the NUMA domain.
        """
        if not self.parallel_d2h:
            return
        assert self._cudart_ipc is not None
        seq = self._ipc_seq + 1
        self._ipc_seq = seq
        slot = (seq - 1) & _CUDA_IPC_EVENT_RING_MASK
        d = self.domain_rank
        cudart = self._cudart_ipc

        if seq > _CUDA_IPC_EVENT_RING_SIZE and (not leader_only or d == 0):
            min_wait = seq - _CUDA_IPC_EVENT_RING_SIZE
            for p in self._peer_domain_ranks:
                self._wait_ipc_counter(self._ipc_wait_seq[p], min_wait, p, "wait_seq")

        if not leader_only or d == 0:
            cudart.record(self._my_ipc_events[slot], stream_ptr)
            self._ipc_record_seq[d].value = seq

        if leader_only:
            if d != 0:
                self._wait_ipc_counter(self._ipc_record_seq[0], seq, 0, "record_seq")
                cudart.stream_wait(stream_ptr, self._peer_ipc_events[0][slot])
        else:
            for p in self._peer_domain_ranks:
                self._wait_ipc_counter(self._ipc_record_seq[p], seq, p, "record_seq")
                cudart.stream_wait(stream_ptr, self._peer_ipc_events[p][slot])

        self._ipc_wait_seq[d].value = seq

    # ---- Write-before-Read & Read-before-Write ordering ----

    def next_write_seq(self) -> int:
        self._submitted_write_seq += 1
        if self.is_owner:
            self._ctrl_i64[1] = self._submitted_write_seq
        return self._submitted_write_seq

    def current_submitted_write_seq(self) -> int:
        return self._submitted_write_seq

    def _write_done_slot(self, domain_rank: int) -> int:
        return 32 + domain_rank

    def register_write_event(self, seq: int, finish_event: object) -> None:
        """Record this rank's D2H finish_event (used by both parallel D2H and legacy CP0)."""
        with self._watcher_cv:
            self._pending_write_events.append((seq, finish_event))
            self._watcher_cv.notify()

    def owner_register_write_event(self, seq: int, finish_event: object) -> None:
        """Backwards-compatible alias for register_write_event."""
        self.register_write_event(seq, finish_event)

    def poll_and_publish_writes(self) -> int:
        """Poll completed local D2H write events and publish completion seq to shm."""
        slot = self._write_done_slot(self.domain_rank)
        done_seq = int(self._ctrl_i64[slot])
        with self._watcher_lock:
            while self._pending_write_events:
                seq, ev = self._pending_write_events[0]
                if not ev.query():
                    break
                self._pending_write_events.pop(0)
                if seq > done_seq:
                    done_seq = seq
            if done_seq > int(self._ctrl_i64[slot]):
                self._ctrl_i64[slot] = done_seq
            if self.is_owner and done_seq > int(self._ctrl_i64[0]):
                self._ctrl_i64[0] = done_seq
        return done_seq

    def owner_poll_and_publish(self) -> int:
        """Backwards-compatible alias for poll_and_publish_writes."""
        return self.poll_and_publish_writes()

    def _write_completion_watcher(self) -> None:
        """Background watcher so domain peers wake promptly when D2H DMA finishes."""
        slot = self._write_done_slot(self.domain_rank)
        while True:
            with self._watcher_cv:
                while not self._pending_write_events and not self._watcher_stop:
                    self._watcher_cv.wait(timeout=0.05)
                if self._watcher_stop and not self._pending_write_events:
                    return
                seq, ev = self._pending_write_events[0]
            try:
                ev.synchronize()
            except Exception:
                return
            with self._watcher_lock:
                if (
                    self._pending_write_events
                    and self._pending_write_events[0][0] == seq
                ):
                    self._pending_write_events.pop(0)
                if seq > int(self._ctrl_i64[slot]):
                    self._ctrl_i64[slot] = seq
                if self.is_owner and seq > int(self._ctrl_i64[0]):
                    self._ctrl_i64[0] = seq

    def _all_writers_done(self, seq: int) -> bool:
        if self.parallel_d2h:
            for d in range(self.domain_size):
                if int(self._ctrl_i64[self._write_done_slot(d)]) < seq:
                    return False
            return True
        return int(self._ctrl_i64[0]) >= seq

    def is_write_seq_done(self, seq: int) -> bool:
        if seq <= 0:
            return True
        if self.is_owner or self.parallel_d2h:
            self.poll_and_publish_writes()
        return self._all_writers_done(seq)

    def wait_write_seq_done(self, seq: int, timeout_s: float = 120.0) -> None:
        """Block until all writer ranks in this NUMA domain have finished D2H up to `seq`."""
        if seq <= 0:
            return
        if self.is_owner or self.parallel_d2h:
            while self.poll_and_publish_writes() < seq:
                with self._watcher_lock:
                    target = None
                    for s, ev in self._pending_write_events:
                        if s >= seq:
                            target = ev
                            break
                if target is not None:
                    target.synchronize()
                    self.poll_and_publish_writes()
                    if int(self._ctrl_i64[self._write_done_slot(self.domain_rank)]) >= seq:
                        break
                time.sleep(0.0001)
            if not self.parallel_d2h:
                return

        if self._all_writers_done(seq):
            return
        deadline = time.monotonic() + timeout_s
        spins = 0
        while not self._all_writers_done(seq):
            if time.monotonic() > deadline:
                done_vec = [
                    int(self._ctrl_i64[self._write_done_slot(d)])
                    for d in range(self.domain_size)
                ]
                raise TimeoutError(
                    f"CPSharedHostBroker({self.group_tag}): domain_rank={self.domain_rank} "
                    f"timed out after {timeout_s:.1f}s waiting for D2H write_seq={seq} "
                    f"(done_vec={done_vec}, owner_done={int(self._ctrl_i64[0])})"
                )
            if spins < 200:
                spins += 1
            else:
                time.sleep(0.00005)

    def reset_write_seq(self) -> None:
        """Wait for any in-flight D2H writes and peer H2D loads before a cache reset."""
        self.wait_write_seq_done(self._submitted_write_seq)
        self.poll_load_events()
        self.wait_all_peers_loads_done(self._submitted_load_seq)

    def register_load_event(self, finish_event: object) -> int:
        """Track a local H2D load event so writers never overwrite pages still being read."""
        self._submitted_load_seq += 1
        seq = self._submitted_load_seq
        self._ctrl_i64[4 + self.domain_size + self.domain_rank] = seq
        with self._load_watcher_cv:
            self._pending_load_events.append((seq, finish_event))
            self._load_watcher_cv.notify()
        return seq

    def _load_completion_watcher(self) -> None:
        """Background watcher so writers wake promptly when peer H2D loads complete."""
        done_idx = 4 + self.domain_rank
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
                if (
                    self._pending_load_events
                    and self._pending_load_events[0][0] == seq
                ):
                    self._pending_load_events.pop(0)
                if seq > int(self._ctrl_i64[done_idx]):
                    self._ctrl_i64[done_idx] = seq

    def poll_load_events(self) -> int:
        """Publish completed local H2D loads to shared control page."""
        done_idx = 4 + self.domain_rank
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

    def wait_all_peers_loads_done(
        self, target_seq: int, timeout_s: float = 120.0
    ) -> None:
        """Ensure all peer ranks in this NUMA domain completed H2D loads up to `target_seq`
        before overwriting potentially reused host slots (RbW protection)."""
        if target_seq <= 0 or self.domain_size <= 1:
            return
        self.poll_load_events()
        deadline = time.monotonic() + timeout_s
        spins = 0
        while True:
            all_done = True
            for d in self._peer_domain_ranks:
                if int(self._ctrl_i64[4 + d]) < target_seq:
                    all_done = False
                    break
            if all_done:
                return
            if time.monotonic() > deadline:
                peer_done = [int(self._ctrl_i64[4 + d]) for d in range(self.domain_size)]
                raise TimeoutError(
                    f"CPSharedHostBroker({self.group_tag}): domain_rank={self.domain_rank} "
                    f"timed out waiting for peer H2D loads up to seq={target_seq} "
                    f"(peer_done={peer_done})"
                )
            if spins < 200:
                spins += 1
            else:
                time.sleep(0.00005)

    def note_host_eviction(self) -> None:
        """Record the load seq that must finish on all domain peers before slot reuse."""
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
        """Runtime lockstep invariant check: verify all domain peers allocated identical host_indices."""
        digest = self._hash_host_indices(host_indices, pool_transfers)
        slot = seq & 63
        if self.is_owner:
            self._ctrl_i64[128 + slot] = digest
            self._ctrl_i64[64 + slot] = seq
        else:
            tag = int(self._ctrl_i64[64 + slot])
            if tag == seq:
                owner_digest = int(self._ctrl_i64[128 + slot])
                if owner_digest != digest:
                    raise RuntimeError(
                        f"CPSharedHostBroker({self.group_tag}): lockstep host_indices mismatch "
                        f"at write_seq={seq} on cp_rank={self.cp_rank} "
                        f"(domain_rank={self.domain_rank}): "
                        f"owner_digest={owner_digest:#x} != local_digest={digest:#x}"
                    )

    def wait_for_reused_slots_if_needed(self) -> None:
        """Before issuing a D2H write, wait for any peer H2D reads predating host eviction."""
        target = getattr(self, "_evict_barrier_load_seq", 0)
        if target > 0:
            self.wait_all_peers_loads_done(target)
            self._evict_barrier_load_seq = 0

    def owner_wait_for_reused_slots_if_needed(self) -> None:
        """Backwards-compatible alias for wait_for_reused_slots_if_needed."""
        if not self.is_owner and not self.parallel_d2h:
            return
        self.wait_for_reused_slots_if_needed()

    def close_threads_and_ipc(self) -> None:
        """Stop background watcher threads and destroy IPC events before unmapping buffers."""
        self.finalize_setup()
        if self._watcher_thread is not None:
            with self._watcher_cv:
                self._watcher_stop = True
                self._watcher_cv.notify_all()
            if self._watcher_thread.is_alive():
                self._watcher_thread.join(timeout=5.0)
            self._watcher_thread = None
            if self.is_owner and self._ctrl_i64 is not None:
                try:
                    self._ctrl_i64[2] = 0
                except Exception:
                    pass
        if self._load_watcher_thread is not None:
            with self._load_watcher_cv:
                self._load_watcher_stop = True
                self._load_watcher_cv.notify_all()
            if self._load_watcher_thread.is_alive():
                self._load_watcher_thread.join(timeout=5.0)
            self._load_watcher_thread = None
        if self._ipc_sync_addr and _libc is not None:
            try:
                _libc.munmap(ctypes.c_void_p(self._ipc_sync_addr), _SYNC_PAGE_BYTES)
            except Exception:
                pass
            self._ipc_sync_addr = 0
        self._ipc_record_seq = []
        self._ipc_wait_seq = []
        if self._cudart_ipc is not None and (
            self._my_ipc_events or self._peer_ipc_events
        ):
            try:
                for ev in self._my_ipc_events:
                    self._cudart_ipc.destroy_event(ev)
                for evs in self._peer_ipc_events.values():
                    for ev in evs:
                        self._cudart_ipc.destroy_event(ev)
            except Exception:
                pass
            self._my_ipc_events = []
            self._peer_ipc_events = {}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.close_threads_and_ipc()

        # Release mapped tensor buffers & munmap aligned 2 MiB regions.
        for buf in self._mapped_bufs:
            if isinstance(buf, mmap.mmap):
                try:
                    buf.close()
                except Exception:
                    pass
        self._mapped_bufs.clear()
        if _libc is not None:
            for map_addr, map_bytes in self._mapped_regions:
                try:
                    _libc.munmap(ctypes.c_void_p(map_addr), ctypes.c_size_t(map_bytes))
                except Exception:
                    pass
        self._mapped_regions.clear()

        self._ctrl_i64 = None
        self._ctrl_buf = None
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None


class CPSharedWriteEvent:
    """CUDA-Event-compatible handle for CP shared Host-L2 write acks.

    `query()` returns True only once all writer ranks in the NUMA domain have
    completed D2H up to `seq`, and `synchronize()` blocks until completion.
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
