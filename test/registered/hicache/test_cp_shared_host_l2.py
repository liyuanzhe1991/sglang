import multiprocessing as mp
import os
import socket
import time

import pytest
import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.common import (
    _cuda_host_register,
    _cuda_host_unregister,
    compute_host_register_chunk_bytes,
)
from sglang.srt.mem_cache.pool_host.cp_shared import (
    CPSharedHostBroker,
    CPSharedHostTensorAllocator,
    CPSharedWriteEvent,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _read_smaps_kb(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(f"/proc/{pid}/smaps_rollup") as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                if k in ("Rss", "Pss", "Shared_Dirty", "Private_Dirty", "ShmemPmdMapped"):
                    out[k] = int(v.strip().split()[0])
    return out


class _DummyEvent:
    def __init__(self, delay_s: float = 0.0):
        self._ready_at = time.monotonic() + delay_s

    def query(self) -> bool:
        return time.monotonic() >= self._ready_at

    def synchronize(self) -> None:
        rem = self._ready_at - time.monotonic()
        if rem > 0:
            time.sleep(rem)


def _worker_shared_memfd_and_ordering(rank: int, world_size: int, port: int, result_q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    cp_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() >= world_size
    if use_cuda:
        torch.cuda.set_device(rank)
        gpu_dev = torch.device(f"cuda:{rank}")
    else:
        gpu_dev = torch.device("cpu")

    broker = CPSharedHostBroker(
        cp_group=cp_group,
        cp_rank=rank,
        cp_size=world_size,
        group_tag="ut_cp4",
        gpu_device=gpu_dev,
    )
    alloc = CPSharedHostTensorAllocator(broker, label="test_pool")
    n_pages = 32
    page_bytes = 1024 * 1024  # 32 MiB shared buffer (16 x 2 MiB aligned)
    buf = alloc.allocate((n_pages, page_bytes), dtype=torch.uint8, device="cpu")
    broker.finalize_setup()

    # Check 2 MiB alignment of shared mmap buffer.
    aligned_2m = (buf.data_ptr() % (2 * 1024 * 1024)) == 0

    if use_cuda:
        _cuda_host_register(buf, registration_granularity_bytes=page_bytes)

    dist.barrier(group=cp_group)
    smaps = (
        _read_smaps_kb(os.getpid())
        if os.path.exists(f"/proc/{os.getpid()}/smaps_rollup")
        else {}
    )

    # --- Test 1: Write-before-read ordering & lockstep checksum ---
    host_idx = torch.arange(0, 16 * 256, dtype=torch.int64)
    seq1 = broker.next_write_seq()
    broker.record_or_verify_write_indices(seq1, host_idx, None)
    if broker.parallel_d2h:
        # Sharded CPU write across all domain ranks
        ev = _DummyEvent(delay_s=0.03)
        for p in range(broker.domain_rank, 16, broker.domain_size):
            buf[p].fill_(0x5A)
        broker.register_write_event(seq1, ev)
        broker.wait_write_seq_done(seq1)
        assert int(buf[:16].min().item()) == 0x5A
        assert int(buf[:16].max().item()) == 0x5A
    elif broker.is_owner:
        ev = _DummyEvent(delay_s=0.05)
        buf[:16].fill_(0x5A)
        broker.owner_register_write_event(seq1, ev)
    else:
        ev = CPSharedWriteEvent(broker, seq1)
        broker.wait_write_seq_done(seq1)
        assert ev.query()
        assert int(buf[:16].min().item()) == 0x5A
        assert int(buf[:16].max().item()) == 0x5A

    dist.barrier(group=cp_group)

    # --- Test 2: Real 4-way sharded CUDA D2H + IPC sync + concurrent H2D ---
    cuda_diffs = 0
    if use_cuda:
        torch.manual_seed(42)
        ref = torch.randint(
            0, 256, (16, page_bytes), dtype=torch.uint8, device=f"cuda:{rank}"
        )
        dst = torch.empty((16, page_bytes), dtype=torch.uint8, device=f"cuda:{rank}")
        seq2 = broker.next_write_seq()
        broker.record_or_verify_write_indices(seq2, host_idx, None)
        stream = torch.cuda.Stream()
        done_ev = torch.cuda.Event()
        with torch.cuda.stream(stream):
            if broker.parallel_d2h:
                for p in range(broker.domain_rank, 16, broker.domain_size):
                    buf[16 + p].copy_(ref[p], non_blocking=True)
                broker.sync_after_sharded_write(stream.cuda_stream, leader_only=False)
                done_ev.record(stream)
                broker.register_write_event(seq2, done_ev)
            elif broker.is_owner:
                buf[16:32].copy_(ref, non_blocking=True)
                done_ev.record(stream)
                broker.owner_register_write_event(seq2, done_ev)
        broker.wait_write_seq_done(seq2)

        load_stream = torch.cuda.Stream()
        load_ev = torch.cuda.Event()
        with torch.cuda.stream(load_stream):
            dst.copy_(buf[16:32], non_blocking=True)
            load_ev.record(load_stream)
        broker.register_load_event(load_ev)
        load_ev.synchronize()
        broker.mark_load_done()
        cuda_diffs = int((dst != ref).sum().item())

        # --- Test 3: Slot eviction & reuse (read-before-write hazard protection) ---
        broker.note_host_eviction()
        seq3 = broker.next_write_seq()
        ref2 = (ref ^ 0xFF).contiguous()
        broker.wait_for_reused_slots_if_needed()
        stream2 = torch.cuda.Stream()
        done_ev2 = torch.cuda.Event()
        with torch.cuda.stream(stream2):
            if broker.parallel_d2h:
                for p in range(broker.domain_rank, 16, broker.domain_size):
                    buf[16 + p].copy_(ref2[p], non_blocking=True)
                broker.sync_after_sharded_write(stream2.cuda_stream, leader_only=False)
                done_ev2.record(stream2)
                broker.register_write_event(seq3, done_ev2)
            elif broker.is_owner:
                buf[16:32].copy_(ref2, non_blocking=True)
                done_ev2.record(stream2)
                broker.owner_register_write_event(seq3, done_ev2)
        broker.wait_write_seq_done(seq3)

        dst.copy_(buf[16:32], non_blocking=True)
        torch.cuda.synchronize()
        cuda_diffs += int((dst != ref2).sum().item())

    dist.barrier(group=cp_group)

    # --- Test 4: Runtime lockstep mismatch detection ---
    mismatch_caught = False
    seq4 = broker.next_write_seq()
    if broker.is_owner:
        broker.record_or_verify_write_indices(
            seq4, torch.arange(0, 256, dtype=torch.int64), None
        )
        dist.barrier(group=cp_group)
    else:
        dist.barrier(group=cp_group)
        try:
            broker.record_or_verify_write_indices(
                seq4, torch.arange(256, 512, dtype=torch.int64), None
            )
        except RuntimeError as exc:
            mismatch_caught = "lockstep host_indices mismatch" in str(exc)

    dist.barrier(group=cp_group)

    if use_cuda:
        _cuda_host_unregister(buf)
    broker.close()
    dist.destroy_process_group()
    result_q.put(
        (
            rank,
            use_cuda,
            cuda_diffs,
            mismatch_caught,
            smaps,
            aligned_2m,
            broker.numa_node,
            broker.domain_size,
            broker.num_domains,
        )
    )


def test_env_default_is_false():
    assert envs.SGLANG_HICACHE_CP_SHARED_HOST.default is False


def test_compute_host_register_chunk_bytes_alignment():
    # Page-first row size that does not divide 64 GiB cleanly (e.g. 6,291,456 B * 3 = 18 MiB)
    gran = 3 * 2 * 1024 * 1024
    limit = 64 * 1024**3
    chunk = compute_host_register_chunk_bytes(
        200 * 1024**3,
        gran,
        alignment_floor_bytes=2 * 1024 * 1024,
        chunk_limit_bytes=limit,
        fallback_alignment_floors=(4096,),
        allow_single_chunk_fallback=True,
    )
    assert chunk <= limit
    assert chunk % gran == 0
    assert chunk % (2 * 1024 * 1024) == 0


def test_cp_shared_host_broker_4ranks():
    ctx = mp.get_context("spawn")
    world_size = 4
    port = _find_free_port()
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_shared_memfd_and_ordering,
            args=(r, world_size, port, q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=90) for _ in range(world_size)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"

    results.sort(key=lambda x: x[0])
    for (
        rank,
        use_cuda,
        cuda_diffs,
        mismatch_caught,
        smaps,
        aligned_2m,
        numa_node,
        domain_size,
        num_domains,
    ) in results:
        assert aligned_2m, f"rank {rank} shared memfd not 2 MiB aligned"
        assert cuda_diffs == 0, f"rank {rank} had {cuda_diffs} byte mismatches"
        if rank > 0:
            assert mismatch_caught, f"rank {rank} failed to catch host_indices mismatch"
        if smaps:
            assert smaps.get("Shared_Dirty", 0) >= 32 * 1024
            assert smaps.get("Pss", 0) < smaps.get("Rss", 0)


def test_cp_shared_host_broker_8ranks_two_numa_domains():
    if not (torch.cuda.is_available() and torch.cuda.device_count() >= 8):
        pytest.skip("Requires 8 GPUs for 2-NUMA-socket CP8 test")
    ctx = mp.get_context("spawn")
    world_size = 8
    port = _find_free_port()
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_shared_memfd_and_ordering,
            args=(r, world_size, port, q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=120) for _ in range(world_size)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"

    results.sort(key=lambda x: x[0])
    numa_set = set()
    for (
        rank,
        use_cuda,
        cuda_diffs,
        mismatch_caught,
        smaps,
        aligned_2m,
        numa_node,
        domain_size,
        num_domains,
    ) in results:
        assert aligned_2m
        assert cuda_diffs == 0
        numa_set.add(numa_node)
        assert domain_size == 4, f"Expected 4 ranks per NUMA socket, got {domain_size}"
        assert num_domains == 2, f"Expected 2 NUMA domains on 8-GPU node, got {num_domains}"
    assert len(numa_set) == 2


if __name__ == "__main__":
    test_env_default_is_false()
    test_compute_host_register_chunk_bytes_alignment()
    test_cp_shared_host_broker_4ranks()
    if torch.cuda.is_available() and torch.cuda.device_count() >= 8:
        test_cp_shared_host_broker_8ranks_two_numa_domains()
    print("ALL T46 CP SHARED HOST-L2 UNIT TESTS PASSED")
