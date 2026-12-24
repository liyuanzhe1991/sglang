from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    LoadSnapshot,
    LoRAMetrics,
    MemoryMetrics,
    QueueMetrics,
    SpeculativeMetrics,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.runtime_context import get_lora, get_parallel
from sglang.srt.utils import get_bool_env_var

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler_components.pool_stats_observer import (
        SchedulerPoolStatsObserver,
    )
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


logger = logging.getLogger(__name__)


def _prefill_load_exclude_evictable_enabled() -> bool:
    """Opt-in (default OFF): report only non-evictable active running KV tokens
    for PD prefill workers and include HiCache Host-L2 capacity in LoadStat so
    sgl-router hard KV admission never evicts warm multi-turn sessions off
    their prefix owner."""
    return get_bool_env_var("SGLANG_PREFILL_LOAD_EXCLUDE_EVICTABLE", "false")


def _compute_prefill_non_evictable_active_tokens(
    pool_stats: Any,
    num_used_tokens: int,
    sending_reqs: Iterable[Any],
) -> int:
    """Compute truly pinned/non-evictable active KV tokens on a PD prefill node.

    1. Ensures evictable radix pages (`full_evictable_size` / window
       `evictable_size`) are excluded even if a pool-stats provider counted them
       in `num_used_tokens`.
    2. Excludes transient `PD_SENDING` inflight requests whose prefill compute
       is already finished and whose GPU KV slots are released as soon as the
       asynchronous RDMA transfer completes.
    """
    non_evictable = max(0, int(num_used_tokens))
    full_cap = getattr(pool_stats, "full_capacity", None)
    full_avail = getattr(pool_stats, "full_available_size", None)
    full_evict = getattr(pool_stats, "full_evictable_size", None)
    if (
        isinstance(full_cap, int)
        and isinstance(full_avail, int)
        and isinstance(full_evict, int)
        and full_cap > 0
    ):
        candidates = [max(0, full_cap - (full_avail + full_evict))]
        for w in getattr(pool_stats, "windows", ()) or ():
            w_cap = getattr(w, "capacity", None)
            w_avail = getattr(w, "available_size", None)
            w_evict = getattr(w, "evictable_size", None)
            if (
                isinstance(w_cap, int)
                and isinstance(w_avail, int)
                and isinstance(w_evict, int)
                and w_cap > 0
            ):
                candidates.append(max(0, w_cap - (w_avail + w_evict)))
        non_evictable = min(non_evictable, max(candidates))
    elif isinstance(full_evict, int) and full_evict > 0:
        non_evictable = max(0, non_evictable - full_evict)

    sending_tokens = 0
    for req in sending_reqs:
        seqlen = getattr(req, "seqlen", 0)
        if isinstance(seqlen, int) and seqlen > 0:
            sending_tokens += seqlen
    return max(0, non_evictable - sending_tokens)


def _get_hicache_host_total_tokens(pool_stats_observer: Any) -> int:
    """Return HiCache Host-L2 logical Full-KV token capacity if enabled, else 0."""
    tree_cache = getattr(pool_stats_observer, "tree_cache", None)
    if tree_cache is None:
        return 0
    host_pool = getattr(tree_cache, "token_to_kv_pool_host", None) or getattr(
        tree_cache, "full_kv_pool_host", None
    )
    if host_pool is None:
        host_pool_group = getattr(tree_cache, "host_pool_group", None)
        entry_map = getattr(host_pool_group, "entry_map", None)
        if isinstance(entry_map, dict):
            for key, entry in entry_map.items():
                if str(key).lower() in ("kv", "poolname.kv") or getattr(
                    key, "value", None
                ) == "kv":
                    host_pool = getattr(entry, "host_pool", None)
                    break
    if host_pool is None:
        return 0
    logical_size = getattr(host_pool, "logical_size", 0)
    if isinstance(logical_size, int) and logical_size > 0:
        return logical_size
    return 0


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerLoadInquirer:
    disaggregation_mode: DisaggregationMode
    server_args: ServerArgs
    max_total_num_tokens: int
    max_running_requests: int
    pool_stats_observer: SchedulerPoolStatsObserver
    tp_worker: BaseTpWorker
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    spec_algorithm: SpeculativeAlgorithm
    get_running_batch: Callable
    get_waiting_queue: Callable
    waiting_queue_prefix_matched: Callable
    get_recent_cache_hit_rate: Callable
    get_stats: Callable
    get_chunked_req: Callable
    get_request_lists: Callable
    get_disagg_decode_prealloc_queue: Callable
    get_spec_total_num_accept_tokens: Callable
    get_spec_total_num_forward_ct: Callable
    get_total_prefill_uncached_tokens: Callable
    get_total_prefill_busy_us: Callable
    get_decode_moment_totals: Callable
    get_waiting_storage_span: (
        Callable[[CacheRequestHandle], tuple[int, int] | None] | None
    ) = None

    def _get_num_pending_tokens(self, chunk_deduct: int = 0) -> int:
        """Get the total number of tokens pending prefill.

        This includes tokens from waiting queue requests plus remaining tokens
        from the currently chunked request.

        Args:
            chunk_deduct: extra tokens to subtract from the chunked request's
                remaining count. At batch-scheduling time the current chunk
                has been planned but ``prefix_len`` does not yet include it,
                so callers pass ``extend_input_len`` here. At load-reporting
                time ``prefix_len`` is already up-to-date, so the default
                0 is correct.
        """
        num_pending_tokens = sum(req.seqlen for req in self.get_waiting_queue())
        if self.get_chunked_req() is not None:
            req = self.get_chunked_req()
            num_pending_tokens += req.seqlen - req.prefix_len - chunk_deduct
        return num_pending_tokens

    def get_num_waiting_uncached_tokens(self) -> int:
        """Estimate input tokens waiting for prefill compute."""
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            return 0
        waiting_queue_prefix_matched = self.waiting_queue_prefix_matched()
        cache_miss_rate = 1.0 - self.get_recent_cache_hit_rate()
        num_tokens = 0
        for req in self.get_waiting_queue():
            if waiting_queue_prefix_matched:
                matched = req.num_matched_prefix_tokens
                uncached = max(0, req.seqlen - matched)
                if self.get_waiting_storage_span is not None:
                    span = self.get_waiting_storage_span(req.cache_request_handle)
                    if span is not None:
                        storage_tokens = max(
                            0, min(span[1], req.seqlen) - max(span[0], matched)
                        )
                        uncached -= storage_tokens
            else:
                # The historical hit rate already includes admitted storage hits.
                uncached = int(req.seqlen * cache_miss_rate)
            num_tokens += uncached
        cr = self.get_chunked_req()
        if cr is not None:
            num_tokens += max(0, cr.seqlen - cr.prefix_len)
        return num_tokens

    def get_loads(self) -> LoadSnapshot:
        """Build the per-DP-rank load snapshot for DP balancing and /v1/loads."""
        stats = self.get_stats()
        num_running_reqs = len(self.get_running_batch().reqs)

        lists = self.get_request_lists()
        waiting_queues = [self.get_waiting_queue()]
        pending_token_queues = [self.get_waiting_queue()]
        awaiting_kv_tokens = 0
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            prefill_bootstrap_queue = lists[ListKind.PD_BOOTSTRAP]
            waiting_queues.append(prefill_bootstrap_queue)
            pending_token_queues.append(prefill_bootstrap_queue)
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            decode_prealloc_queue = lists[ListKind.PD_PREALLOC]
            decode_transfer_queue = lists[ListKind.PD_RECEIVING]
            decode_retracted_queue = lists[ListKind.PD_RETRACTED]
            waiting_queues.append(decode_prealloc_queue)
            waiting_queues.append(decode_transfer_queue)
            waiting_queues.append(decode_retracted_queue)
            # In disaggregated decode, transfer-queue requests and transferred
            # waiting-queue requests have already pre-allocated decode-side KV
            # slots, so they are already included in num_used_tokens.
            pending_token_queues = [decode_prealloc_queue, decode_retracted_queue]
            # KV not yet arrived from the prefill side.
            awaiting_kv_tokens = sum(
                req.seqlen
                for queue in (decode_prealloc_queue, decode_transfer_queue)
                for req in queue
            )

        num_waiting_reqs = sum(len(queue) for queue in waiting_queues)
        pool_stats = self.pool_stats_observer.get_pool_stats()
        num_used_tokens, kv_token_usage = pool_stats.get_kv_token_stats()
        num_total_tokens = num_used_tokens + sum(
            req.seqlen for queue in pending_token_queues for req in queue
        )
        effective_max_total_num_tokens = self.max_total_num_tokens
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and _prefill_load_exclude_evictable_enabled()
        ):
            # Opt-in: report only non-evictable active running KV tokens
            # (excluding evictable radix pages, transient PD_SENDING inflight
            # transfers, and queued requests holding no KV) and include HiCache
            # Host-L2 capacity so sgl-router hard KV admission never rejects a
            # warm multi-turn prefix owner while keeping waiting-uncached queue
            # metrics 100% intact for cold-burst balancing.
            sending_reqs = lists.get(ListKind.PD_SENDING, ()) if isinstance(lists, dict) else ()
            active_non_evictable = _compute_prefill_non_evictable_active_tokens(
                pool_stats, num_used_tokens, sending_reqs
            )
            host_total_tokens = _get_hicache_host_total_tokens(self.pool_stats_observer)
            effective_max_total_num_tokens = self.max_total_num_tokens + host_total_tokens
            num_used_tokens = active_non_evictable
            num_total_tokens = active_non_evictable
            kv_token_usage = (
                active_non_evictable / effective_max_total_num_tokens
                if effective_max_total_num_tokens > 0
                else 0.0
            )
        elif (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and envs.SGLANG_PREFILL_LOAD_USED_TOKENS_ONLY.get()
        ):
            # Queued prefill requests hold no KV; see environ.py.
            num_total_tokens = num_used_tokens
        num_active_tokens = max(0, num_total_tokens - awaiting_kv_tokens)

        memory = None
        try:
            memory = MemoryMetrics(
                weight_gb=round(self.tp_worker.model_runner.weight_load_mem_usage, 3),
                kv_cache_gb=round(
                    self.token_to_kv_pool_allocator.get_kvcache().mem_usage, 3
                ),
                graph_gb=round(sum(self.tp_worker.graph_memory_usage.values()), 3),
                token_capacity=int(self.max_total_num_tokens),
            )
        except (AttributeError, TypeError) as e:
            logger.debug(f"Memory metrics not available: {e}")

        speculative = None
        if (
            not self.spec_algorithm.is_none()
            and self.get_spec_total_num_forward_ct() > 0
        ):
            speculative = SpeculativeMetrics(
                accept_length=(
                    self.get_spec_total_num_accept_tokens()
                    / self.get_spec_total_num_forward_ct()
                ),
                accept_rate=stats.spec_accept_rate,
            )

        lora = None
        if get_lora().enable_lora:
            lora = LoRAMetrics(
                slots_used=stats.lora_pool_slots_used,
                slots_total=stats.lora_pool_slots_total,
                utilization=stats.lora_pool_utilization,
            )

        mode_str = "null"
        prefill_bootstrap = prefill_inflight = 0
        decode_prealloc = decode_transfer = decode_retracted = 0
        decode_prealloc_ready = 0
        num_prealloc_ready_tokens = 0
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            mode_str = "prefill"
            prefill_bootstrap = len(lists[ListKind.PD_BOOTSTRAP])
            prefill_inflight = len(lists[ListKind.PD_SENDING])
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            mode_str = "decode"
            decode_prealloc = len(lists[ListKind.PD_PREALLOC])
            decode_transfer = len(lists[ListKind.PD_RECEIVING])
            decode_retracted = len(lists[ListKind.PD_RETRACTED])
            ready_reqs = [
                decode_req.req
                for decode_req in self.get_disagg_decode_prealloc_queue().queue.items()
                if decode_req.waiting_for_input
            ]
            decode_prealloc_ready = len(ready_reqs)
            num_prealloc_ready_tokens = sum(req.seqlen for req in ready_reqs)
        disaggregation = DisaggregationMetrics(
            mode=mode_str,
            prefill_bootstrap_queue_reqs=prefill_bootstrap,
            prefill_inflight_queue_reqs=prefill_inflight,
            decode_prealloc_queue_reqs=decode_prealloc,
            decode_transfer_queue_reqs=decode_transfer,
            decode_retracted_queue_reqs=decode_retracted,
            kv_transfer_speed_gb_s=stats.kv_transfer_speed_gb_s,
            kv_transfer_latency_ms=stats.kv_transfer_latency_ms,
        )

        queues = QueueMetrics(
            waiting=len(self.get_waiting_queue()),
            grammar=stats.num_grammar_queue_reqs,
            paused=stats.num_paused_reqs,
            retracted=stats.num_retracted_reqs,
            prealloc_ready=decode_prealloc_ready,
        )

        totals = self.get_decode_moment_totals()
        decode_moments = list(totals) if totals[0] > 0 else None

        return LoadSnapshot(
            dp_rank=int(get_parallel().dp_rank)
            if get_parallel().dp_rank is not None
            else 0,
            timestamp=time.time(),
            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
            num_waiting_uncached_tokens=self.get_num_waiting_uncached_tokens(),
            num_used_tokens=num_used_tokens,
            num_total_tokens=num_total_tokens,
            num_active_tokens=num_active_tokens,
            num_prealloc_ready_tokens=num_prealloc_ready_tokens,
            max_total_num_tokens=effective_max_total_num_tokens,
            max_running_requests=self.max_running_requests,
            token_usage=round(kv_token_usage, 4),
            gen_throughput=round(stats.gen_throughput, 2),
            cache_hit_rate=round(stats.cache_hit_rate, 4),
            utilization=round(stats.utilization, 4),
            memory=memory,
            speculative=speculative,
            lora=lora,
            disaggregation=disaggregation,
            queues=queues,
            total_prefill_uncached_tokens=self.get_total_prefill_uncached_tokens(),
            total_prefill_busy_us=self.get_total_prefill_busy_us(),
            decode_moments=decode_moments,
        )
