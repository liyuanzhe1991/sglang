from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import json
import logging
import math
import mmap
import os
import resource
import threading
import time
import weakref
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Union

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import (
    alloc_mmap,
    hugetlb_pool_free_bytes,
    tensor_uses_hugepage,
)
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import hugepage_size_requested
from sglang.srt.runtime_context import get_memory
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

_is_hip = is_hip()

_CUDA_HOST_REGISTERED_RANGES_ATTR = "_sglang_cuda_host_registered_ranges"
_HOST_LOCKED_RANGE_ATTR = "_sglang_host_locked_range"
_MADV_DONTNEED = getattr(mmap, "MADV_DONTNEED", 4)
_PAGE_SIZE = mmap.PAGESIZE

_CUDA_HOST_REGISTERED_LOCK = threading.Lock()
_CUDA_HOST_REGISTERED_ENTRIES: list[
    tuple[weakref.ref | None, list[tuple[int, int]], bool]
] = []
_CUDA_HOST_ATEXIT_REGISTERED = False


def _madvise_dontneed_ranges(ranges: list[tuple[int, int]]) -> None:
    try:
        lib = _libc()
    except OSError:
        return
    for ptr, size in ranges:
        if not ptr or size < _PAGE_SIZE:
            continue
        aligned_start = (ptr + _PAGE_SIZE - 1) & ~(_PAGE_SIZE - 1)
        aligned_end = (ptr + size) & ~(_PAGE_SIZE - 1)
        if aligned_end > aligned_start:
            lib.madvise(
                ctypes.c_void_p(aligned_start),
                ctypes.c_size_t(aligned_end - aligned_start),
                _MADV_DONTNEED,
            )


def _track_cuda_host_registered_ranges(
    buffer: torch.Tensor, registered_ranges: list[tuple[int, int]]
) -> None:
    if not isinstance(buffer, torch.Tensor):
        return
    global _CUDA_HOST_ATEXIT_REGISTERED
    try:
        buf_ref = weakref.ref(buffer)
    except TypeError:
        buf_ref = None
    is_hugepage = tensor_uses_hugepage(buffer) or getattr(
        buffer, "_sglang_cp_shared_host", False
    )
    with _CUDA_HOST_REGISTERED_LOCK:
        _CUDA_HOST_REGISTERED_ENTRIES.append((buf_ref, registered_ranges, is_hugepage))
        if not _CUDA_HOST_ATEXIT_REGISTERED:
            atexit.register(_unregister_all_cuda_host_ranges_atexit)
            _CUDA_HOST_ATEXIT_REGISTERED = True


def _unregister_all_cuda_host_ranges_atexit() -> None:
    with _CUDA_HOST_REGISTERED_LOCK:
        pending: list[tuple[list[tuple[int, int]], bool]] = []
        for buf_ref, ranges, is_hugepage in reversed(_CUDA_HOST_REGISTERED_ENTRIES):
            if not ranges:
                continue
            if buf_ref is not None and buf_ref() is None:
                ranges.clear()
                continue
            pending.append((list(ranges), is_hugepage))
            ranges.clear()
        _CUDA_HOST_REGISTERED_ENTRIES.clear()
    if not pending:
        return
    try:
        cudart = torch.cuda.cudart()
    except Exception:
        return
    for ranges, is_hugepage in pending:
        try:
            remaining = _cuda_host_unregister_ranges(
                cudart, ranges, operation="atexit cleanup", parallel=is_hugepage
            )
            if not remaining and not is_hugepage:
                _madvise_dontneed_ranges(ranges)
        except Exception:
            pass


class HostTensorAllocator:
    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        if (
            not envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.is_set()
            and envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.get() == 0
        ):
            default_threads = min(8, max(1, (os.cpu_count() or 8) // 8))
            with envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(
                default_threads
            ):
                return alloc_mmap(dims, dtype)
        return alloc_mmap(dims, dtype)

    @classmethod
    def free_hugetlb_bytes(cls) -> int:
        """Free hugetlb-pool bytes allocate() could map from, else 0.

        Only the base allocate() maps MAP_HUGETLB (alloc_mmap honors
        SGLANG_HUGEPAGE_SIZE). A subclass that overrides allocate() gets its
        memory elsewhere and is credited nothing unless it overrides this too.
        """
        if not cls.supports_hugetlb():
            return 0
        return hugetlb_pool_free_bytes()

    @classmethod
    def supports_hugetlb(cls) -> bool:
        """Whether allocate() can honor the SGLANG hugepage policy."""
        return cls.allocate is HostTensorAllocator.allocate


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def _get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """The allocator class a storage backend resolves to, without instantiation.

    Each backend probe performs the third-party import the allocator's own
    construction performs, so an unimportable backend raises here exactly as
    get_allocator_from_storage() sees at instantiation (and falls back to the
    default allocator); tensorcast's SCRATCH transfer mode resolves there too.
    """
    if allocator_type == "mooncake":
        # MooncakeHostTensorAllocator.__init__ imports this.
        from mooncake.store import MooncakeHostMemAllocator  # noqa: F401

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeHostTensorAllocator,
        )

        return MooncakeHostTensorAllocator
    if allocator_type == "mori":
        from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
            UMBPHostTensorAllocator,
            _import_umbp,
        )

        _import_umbp()
        return UMBPHostTensorAllocator
    if allocator_type == "shm":
        return ShmHostTensorAllocator
    if allocator_type == "tensorcast":
        from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
            tensorcast_host_allocator_class_from_runtime,
        )

        return tensorcast_host_allocator_class_from_runtime()
    return HostTensorAllocator


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    if allocator_type == "mori":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    if allocator_type == "tensorcast":
        try:
            from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
                get_tensorcast_host_allocator_from_runtime,
            )

            return get_tensorcast_host_allocator_from_runtime()
        except ImportError:
            logger.warning(
                "TensorCast's tensor allocator requires tensorcast >= 0.1.1. Please install TensorCast by 'pip install tensorcast' or build from source by following https://tensorcast.ai/development/build-from-source/. Fallback to use default allocator"
            )
            return HostTensorAllocator()
    return _get_allocator_class_from_storage(allocator_type)()


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        extra_config_str = get_memory().hicache_storage_backend_extra_config
        if extra_config_str:
            try:
                config = json.loads(extra_config_str)
                if config.get("allocator") == "shm":
                    return "shm"
            except Exception:
                pass
    return backend or "default"


def get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """Best-effort allocator class for preflight budget checks."""
    try:
        return _get_allocator_class_from_storage(allocator_type)
    except (ImportError, RuntimeError):
        return HostTensorAllocator


def compute_host_register_chunk_bytes(
    total_bytes: int,
    registration_granularity_bytes: int | None,
    *,
    alignment_floor_bytes: int = 1,
    chunk_limit_bytes: int,
    fallback_alignment_floors: tuple[int, ...] = (),
    allow_single_chunk_fallback: bool = False,
) -> int:
    if registration_granularity_bytes is None:
        return total_bytes
    if registration_granularity_bytes <= 0:
        raise ValueError(
            "registration_granularity_bytes must be positive, got "
            f"{registration_granularity_bytes}"
        )
    if chunk_limit_bytes <= 0:
        raise ValueError(
            f"chunk_limit_bytes must be positive, got {chunk_limit_bytes}"
        )
    for floor in (alignment_floor_bytes, *fallback_alignment_floors):
        if floor <= 0:
            raise ValueError(
                f"alignment_floor_bytes must be positive, got {floor}"
            )
        alignment_bytes = math.lcm(registration_granularity_bytes, floor)
        if alignment_bytes <= chunk_limit_bytes:
            return (chunk_limit_bytes // alignment_bytes) * alignment_bytes
    if allow_single_chunk_fallback:
        return total_bytes
    alignment_bytes = math.lcm(registration_granularity_bytes, alignment_floor_bytes)
    raise ValueError(
        "Host registration alignment exceeds the configured chunk limit: "
        f"granularity={registration_granularity_bytes}, "
        f"hugepage={alignment_floor_bytes}, alignment={alignment_bytes}, "
        f"chunk_limit={chunk_limit_bytes}"
    )


def _cuda_host_register(
    buffer: torch.Tensor, registration_granularity_bytes: int | None = None
) -> None:
    # Avoid oversized cudaHostRegister calls on large host pools.
    cudart = torch.cuda.cudart()
    base = buffer.data_ptr()
    total = buffer.numel() * buffer.element_size()
    is_cp_shared = getattr(buffer, "_sglang_cp_shared_host", False)
    # cudaHostRegister requires hugetlb-backed ranges whose base or size are
    # hugepage-aligned, so round the size up to the hugepage size.
    hugepage_size = hugepage_size_requested() if tensor_uses_hugepage(buffer) else 0
    if hugepage_size:
        total = -(-total // hugepage_size) * hugepage_size
    if is_cp_shared:
        # 64 GiB chunk cap on CP shared memfd pools enables 4-thread parallel
        # cudaHostUnregister for <=18s SIGTERM teardown.
        chunk_limit_bytes = min(
            max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3,
            64 * 1024**3,
        )
        alignment_floor = 2 * 1024 * 1024
        fallback_floors: tuple[int, ...] = (_PAGE_SIZE,)
        allow_fallback = True
    else:
        chunk_limit_bytes = (
            max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3
        )
        alignment_floor = hugepage_size or 1
        fallback_floors = ()
        allow_fallback = False
    # Preserve the legacy single-call behavior unless the caller provides a
    # copy granularity. Splitting an unknown page-first layout at an arbitrary
    # byte offset can make one cudaMemcpyBatchAsync span two registrations.
    # Every internal boundary must align to both a complete copy unit and
    # a hugepage. Rounding to either grid separately can break the other.
    chunk_bytes = compute_host_register_chunk_bytes(
        total,
        registration_granularity_bytes,
        alignment_floor_bytes=alignment_floor,
        chunk_limit_bytes=chunk_limit_bytes,
        fallback_alignment_floors=fallback_floors,
        allow_single_chunk_fallback=allow_fallback,
    )
    registered_ranges: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < total:
            size = min(chunk_bytes, total - offset)
            ptr = base + offset
            err = cudart.cudaHostRegister(ptr, size, 0)
            rc = int(err)
            if rc != 0:
                raise RuntimeError(
                    f"cudaHostRegister failed (rc={rc}, "
                    f"{cudart.cudaGetErrorString(err)}) at offset={offset} size={size} "
                    f"(total={total}, chunk_limit={chunk_bytes}); host buffer is not "
                    f"pinned and device transfers may silently return stale data."
                )
            registered_ranges.append((ptr, size))
            offset += size

        # Keep the exact registration bases alive with the tensor. CUDA requires
        # cudaHostUnregister to receive each base pointer, not just the tensor's
        # original base once after several independent registrations.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
        if registered_ranges:
            _track_cuda_host_registered_ranges(buffer, registered_ranges)
    except Exception:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise


def _cuda_host_unregister_ranges(
    cudart,
    registered_ranges: list[tuple[int, int]],
    *,
    operation: str,
    parallel: bool = False,
) -> list[tuple[int, int]]:
    failed_ranges = []
    if parallel and len(registered_ranges) > 1:
        device_index: int | None = None
        try:
            if torch.cuda.is_available():
                device_index = torch.cuda.current_device()
        except Exception:
            device_index = None
        failed_lock = threading.Lock()

        def _unreg_one(item: tuple[int, int]) -> None:
            ptr, size = item
            if device_index is not None:
                try:
                    torch.cuda.set_device(device_index)
                except Exception:
                    pass
            err = cudart.cudaHostUnregister(ptr)
            rc = int(err)
            if rc != 0:
                with failed_lock:
                    failed_ranges.append((ptr, size))
                logger.warning(
                    "cudaHostUnregister failed during %s (rc=%d, %s) for ptr=%#x size=%d",
                    operation,
                    rc,
                    cudart.cudaGetErrorString(err),
                    ptr,
                    size,
                )

        with ThreadPoolExecutor(max_workers=min(4, len(registered_ranges))) as ex:
            for _ in ex.map(_unreg_one, list(reversed(registered_ranges))):
                pass
        return failed_ranges

    for ptr, size in reversed(registered_ranges):
        err = cudart.cudaHostUnregister(ptr)
        rc = int(err)
        if rc != 0:
            failed_ranges.append((ptr, size))
            logger.warning(
                "cudaHostUnregister failed during %s (rc=%d, %s) for ptr=%#x size=%d",
                operation,
                rc,
                cudart.cudaGetErrorString(err),
                ptr,
                size,
            )
    failed_ranges.reverse()
    return failed_ranges


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    registered_ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is None:
        # Compatibility for buffers registered before range metadata was added.
        registered_ranges = [
            (buffer.data_ptr(), buffer.numel() * buffer.element_size())
        ]
    if not registered_ranges:
        return

    with _CUDA_HOST_REGISTERED_LOCK:
        ranges_to_unregister = list(registered_ranges)
        registered_ranges.clear()

    if not ranges_to_unregister:
        return

    is_cp_shared = getattr(buffer, "_sglang_cp_shared_host", False)
    remaining_ranges = _cuda_host_unregister_ranges(
        cudart,
        ranges_to_unregister,
        operation="host-pool destroy",
        parallel=is_cp_shared,
    )
    with _CUDA_HOST_REGISTERED_LOCK:
        registered_ranges.extend(remaining_ranges)
        if not registered_ranges:
            _CUDA_HOST_REGISTERED_ENTRIES[:] = [
                entry
                for entry in _CUDA_HOST_REGISTERED_ENTRIES
                if entry[1] is not registered_ranges
            ]
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
    if not remaining_ranges:
        _munlock_host_buffer(buffer)
        if (
            isinstance(buffer, torch.Tensor)
            and not tensor_uses_hugepage(buffer)
            and not is_cp_shared
        ):
            _madvise_dontneed_ranges(ranges_to_unregister)


@lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mlock.restype = ctypes.c_int
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munlock.restype = ctypes.c_int
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.madvise.restype = ctypes.c_int
    return lib


def _memlock_state() -> str:
    """This process's memlock limits, CAP_IPC_LOCK and locked memory, for logs."""
    status = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            status[key] = value.strip()
    cap_eff = status.get("CapEff")
    cap_ipc_lock = None if cap_eff is None else bool((int(cap_eff, 16) >> 14) & 1)
    soft, hard = (
        "unlimited" if limit == resource.RLIM_INFINITY else limit
        for limit in resource.getrlimit(resource.RLIMIT_MEMLOCK)
    )
    return (
        f"RLIMIT_MEMLOCK soft={soft} hard={hard}, CAP_IPC_LOCK={cap_ipc_lock}, "
        f"VmLck {status.get('VmLck')}"
    )


def _mlock_host_buffer(buffer: torch.Tensor) -> None:
    """mlock a pinned host buffer so that page aging never scans its pages.

    Pinning keeps the pages resident but leaves them on the evictable LRU, and
    aging clears the accessed flag of every page it scans there. Where the GPU
    reads host memory through the CPU page tables (ATS), its next access to such
    a page takes a page fault, which slows copies out of the buffer. Locked pages
    sit on the unevictable LRU and are not scanned.

    The lock only keeps device reads fast; the buffer is pinned either way. So a
    refused lock (a memlock limit below the buffer size without CAP_IPC_LOCK, as
    in many containers) logs a warning with the limits instead of failing.
    """
    ptr = buffer.data_ptr()
    size = buffer.numel() * buffer.element_size()
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and (
        hard == resource.RLIM_INFINITY or soft < hard
    ):
        # Raising the soft limit up to the hard limit needs no privilege.
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
    start = time.perf_counter()
    rc = _libc().mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size))
    err = ctypes.get_errno()
    elapsed = time.perf_counter() - start
    if rc != 0:
        logger.warning(
            "mlock of a %.2f GiB pinned host buffer at %#x failed: errno %d (%s); "
            "%s. The buffer stays pinned but unlocked, so where the GPU reads host "
            "memory through the CPU page tables, page aging can make its reads of "
            "the buffer fault. Raise the memlock limit or grant CAP_IPC_LOCK.",
            size / 2**30,
            ptr,
            err,
            os.strerror(err),
            _memlock_state(),
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, (ptr, size))
    logger.info(
        "Host buffer mlock: %.2f GiB at [%#x, %#x) locked in %.2f s; %s",
        size / 2**30,
        ptr,
        ptr + size,
        elapsed,
        _memlock_state(),
    )


def _munlock_host_buffer(buffer: torch.Tensor) -> None:
    locked_range = getattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)
    if locked_range is None:
        return
    ptr, size = locked_range
    if _libc().munlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size)) != 0:
        err = ctypes.get_errno()
        logger.warning(
            "munlock failed during host-pool destroy (errno %d, %s) for ptr=%#x size=%d",
            err,
            os.strerror(err),
            ptr,
            size,
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)


@lru_cache(maxsize=1)
def _hip_runtime() -> ctypes.CDLL:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    # Bind the copy torch loaded; dlopen by soname could load a second HIP runtime.
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in this process")
    lib = ctypes.CDLL(path)
    lib.hipHostMalloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipHostMalloc.restype = ctypes.c_int
    lib.hipHostFree.argtypes = [ctypes.c_void_p]
    lib.hipHostFree.restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _hip_host_malloc(nbytes: int) -> int:
    lib = _hip_runtime()
    ptr = ctypes.c_void_p()
    # hipHostMallocDefault, the flags torch's pinned allocator uses.
    rc = lib.hipHostMalloc(ctypes.byref(ptr), nbytes, 0)
    if rc != 0:
        raise RuntimeError(
            f"hipHostMalloc of {nbytes / 1e9:.2f} GB for a HiCache host pool failed "
            f"(rc={rc}, {lib.hipGetErrorString(rc).decode()}). With "
            "HSA_USERPTR_FOR_PAGED_MEM=0 host pools are GTT memory, which all ranks "
            "on a node share up to /sys/class/drm/card*/device/mem_info_gtt_total. "
            "Reduce --hicache-size or unset HSA_USERPTR_FOR_PAGED_MEM."
        )
    return ptr.value


def _hip_host_free(ptr: int) -> None:
    rc = _hip_runtime().hipHostFree(ptr)
    if rc != 0:
        logger.warning("hipHostFree failed (rc=%d) for ptr=%#x", rc, ptr)


@lru_cache(maxsize=1)
def _log_hip_owned_host_pool() -> None:
    logger.info(
        "HSA_USERPTR_FOR_PAGED_MEM=0: allocating HiCache host pools with "
        "hipHostMalloc (GTT) instead of hipHostRegister (USERPTR)."
    )
    if envs.SGLANG_HUGEPAGE_SIZE.get():
        logger.warning(
            "SGLANG_HUGEPAGE_SIZE is ignored for hipHostMalloc HiCache host pools."
        )


def _uses_hip_owned_host_memory(
    pin_memory: bool, allocator: HostTensorAllocator
) -> bool:
    # hipHostRegister memory is USERPTR even with HSA_USERPTR_FOR_PAGED_MEM=0; any page
    # migration in it stalls every GPU queue while KFD revalidates. GTT never migrates.
    return (
        _is_hip
        and pin_memory
        # Storage allocators own their backing (shm fds, registered transfer buffers).
        and type(allocator) is HostTensorAllocator
        and os.environ.get("HSA_USERPTR_FOR_PAGED_MEM") == "0"
    )


def _alloc_hip_host_tensor(dims: tuple, dtype: torch.dtype) -> torch.Tensor:
    # Not torch pin_memory: its host allocator rounds each block up to a power of
    # two, so a 180 GB pool would pin 256 GiB of GTT.
    numel = math.prod(dims)
    nbytes = numel * dtype.itemsize
    ptr = _hip_host_malloc(nbytes)
    try:
        array = (ctypes.c_uint8 * nbytes).from_address(ptr)
        buffer = torch.frombuffer(array, dtype=dtype, count=numel).reshape(dims)
    except BaseException:
        _hip_host_free(ptr)
        raise
    # Freed with the tensor's last view; at interpreter exit the driver reclaims it.
    weakref.finalize(array, _hip_host_free, ptr).atexit = False
    # Not host-registered, so HostKVCache.destroy() must not cudaHostUnregister it.
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, [])
    return buffer


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor and pin host memory: register it with cudaHostRegister, then
    mlock it. Pinning only applies when pin_memory=True. On ROCm with
    HSA_USERPTR_FOR_PAGED_MEM=0, default-allocator pools come from hipHostMalloc.
    """
    if _uses_hip_owned_host_memory(pin_memory=pin_memory, allocator=allocator):
        assert device == "cpu", f"HiCache host pools are CPU memory; got {device!r}"
        _log_hip_owned_host_pool()
        return _alloc_hip_host_tensor(dims=dims, dtype=dtype)
    buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if pin_memory:
        _cuda_host_register(buffer, registration_granularity_bytes)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


def alloc_with_pin_memory_npu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate an NPU host tensor using the configured host-memory backend.
    """
    from sglang.srt.mem_cache.pool_host.npu_host_memory import get_host_memory_backend

    backend = get_host_memory_backend()
    if backend is not None:
        return backend.alloc(dims, dtype, device, pin_memory, allocator)
    return alloc_with_pin_memory(dims, dtype, device, pin_memory, allocator)


def alloc_with_pin_memory_xpu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """`alloc_with_pin_memory`, failing on a null pinned buffer.

    torch-xpu returns `data_ptr() == 0` from a failed pinned allocation instead of
    raising; an empty tensor has a null pointer on every backend and is fine.
    """
    buffer = alloc_with_pin_memory(
        dims=dims,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory,
        allocator=allocator,
    )
    if pin_memory and buffer.numel() > 0 and buffer.data_ptr() == 0:
        n_bytes = buffer.numel() * buffer.element_size()
        raise RuntimeError(
            f"Pinned host memory allocation of {n_bytes / (1024**3):.1f} GiB "
            f"({n_bytes} bytes) returned a null pointer"
        )
    return buffer


@lru_cache(maxsize=1)
def _resolve_device_accessible_ptr_fn():
    try:
        from sgl_kernel.kvcacheio import get_device_accessible_ptr
    except ImportError:
        get_device_accessible_ptr = None
    else:
        if not hasattr(torch.ops.sgl_kernel, "get_device_accessible_ptr"):
            get_device_accessible_ptr = None

    if get_device_accessible_ptr is None:
        # CUDA's UVA makes host and device addresses equal; on HIP they differ.
        if _is_hip:
            raise ImportError(
                "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
                "installed sglang-kernel. It is required on ROCm, where registered "
                "host memory carries a distinct device address. Rebuild sglang-kernel "
                "from python/sglang/kernels/aot (setup_rocm.py)."
            )
        logger.warning(
            "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
            "installed sglang-kernel; using raw host addresses for kernel pointer "
            "tables. Build sglang-kernel from python/sglang/kernels/aot to enable it."
        )
    return get_device_accessible_ptr


def make_kernel_ptr_table(
    tensors: list[torch.Tensor],
    target_device: torch.device | str,
    *,
    host_memory_registered: bool,
) -> torch.Tensor:
    device = torch.device(target_device)
    get_device_accessible_ptr = (
        _resolve_device_accessible_ptr_fn()
        if host_memory_registered and device.type == "cuda"
        else None
    )
    if get_device_accessible_ptr is not None:
        if device.index is None:
            device_index = torch.cuda.current_device()
        else:
            device_index = device.index
        pointers = [
            get_device_accessible_ptr(tensor, device_index) for tensor in tensors
        ]
    else:
        pointers = [tensor.data_ptr() for tensor in tensors]
    return torch.tensor(
        pointers,
        dtype=torch.uint64,
        device=device,
    )


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory_npu,
        "musa": alloc_with_pin_memory,
        "xpu": alloc_with_pin_memory_xpu,
    },
)


def device_uses_allocator(device: Union[str, torch.device]) -> bool:
    """Whether allocations for ``device`` go through the HostTensorAllocator.

    npu/musa allocate with torch.empty(pin_memory=True) and never see it.
    """
    # ALLOC_MEMORY_FUNCS is keyed by device *type* string ("npu"/"musa"/...);
    # an indexed "npu:0" string or a torch.device must collapse to the type
    # first, or the defaultdict silently reports the host-register default.
    if isinstance(device, torch.device):
        key = device.type
    else:
        key = str(device).partition(":")[0]
    return ALLOC_MEMORY_FUNCS[key] is alloc_with_host_register
