"""Unit tests for T55 opt-in Prefill LoadStat non-evictable KV + Host-L2 reporting
and SPF deadline token-rate configuration."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_policy import (
    _SPF_DEADLINE_TOKEN_RATE,
    _parse_spf_deadline_token_rate,
)
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
    _compute_prefill_non_evictable_active_tokens,
    _get_hicache_host_total_tokens,
)
from sglang.srt.managers.scheduler_components.load_publisher import (
    LoadStat,
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    PoolStats,
    WindowPoolStats,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_LOAD_INQUIRER_MOD = "sglang.srt.managers.scheduler_components.load_inquirer"


def _make_req(seqlen: int, matched: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        seqlen=seqlen,
        num_matched_prefix_tokens=matched,
        cache_request_handle=None,
    )


def _make_prefill_inquirer(
    *,
    disaggregation_mode: DisaggregationMode = DisaggregationMode.PREFILL,
    gpu_capacity: int = 2_097_152,
    full_available: int = 20_971,
    full_evictable: int = 1_876_181,
    full_num_used: int | None = None,
    window_stats: tuple[WindowPoolStats, ...] = (),
    running_reqs: list[SimpleNamespace] | None = None,
    waiting_reqs: list[SimpleNamespace] | None = None,
    bootstrap_reqs: list[SimpleNamespace] | None = None,
    sending_reqs: list[SimpleNamespace] | None = None,
    host_total_tokens: int = 0,
    host_attr: str = "token_to_kv_pool_host",
    total_prefill_uncached: int = 5_000_000,
    total_prefill_busy_us: int = 66_666_666,
) -> SchedulerLoadInquirer:
    if full_num_used is None:
        full_num_used = gpu_capacity - (full_available + full_evictable)
    pool_stats = PoolStats(
        full_num_used=full_num_used,
        full_token_usage=full_num_used / gpu_capacity,
        full_available_size=full_available,
        full_evictable_size=full_evictable,
        full_capacity=gpu_capacity,
        windows=window_stats,
    )
    if host_total_tokens > 0:
        if host_attr == "host_pool_group":
            class _FakePoolKey:
                value = "kv"

                def __str__(self) -> str:
                    return "PoolName.KV"

            kv_key = _FakePoolKey()
            tree_cache = SimpleNamespace(
                host_pool_group=SimpleNamespace(
                    entry_map={
                        kv_key: SimpleNamespace(
                            host_pool=SimpleNamespace(logical_size=host_total_tokens)
                        )
                    }
                )
            )
        else:
            tree_cache = SimpleNamespace(
                **{host_attr: SimpleNamespace(logical_size=host_total_tokens)}
            )
    else:
        tree_cache = SimpleNamespace()

    observer = SimpleNamespace(
        get_pool_stats=lambda: pool_stats,
        tree_cache=tree_cache,
    )
    waiting = list(waiting_reqs or [])
    bootstrap = list(bootstrap_reqs or [])
    sending = list(sending_reqs or [])
    running = list(running_reqs or [])
    return SchedulerLoadInquirer(
        disaggregation_mode=disaggregation_mode,
        server_args=None,
        max_total_num_tokens=gpu_capacity,
        max_running_requests=32,
        pool_stats_observer=observer,
        tp_worker=None,
        token_to_kv_pool_allocator=None,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        get_running_batch=lambda: SimpleNamespace(reqs=running),
        get_waiting_queue=lambda: waiting,
        waiting_queue_prefix_matched=lambda: True,
        get_recent_cache_hit_rate=lambda: 0.95,
        get_stats=SchedulerStats,
        get_chunked_req=lambda: None,
        get_request_lists=lambda: {
            ListKind.WAITING: waiting,
            ListKind.PD_BOOTSTRAP: bootstrap,
            ListKind.PD_SENDING: sending,
            ListKind.PD_PREALLOC: [],
            ListKind.PD_RECEIVING: [],
            ListKind.PD_RETRACTED: [],
        },
        get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(
            queue=SimpleNamespace(items=lambda: [])
        ),
        get_spec_total_num_accept_tokens=lambda: 0,
        get_spec_total_num_forward_ct=lambda: 0,
        get_total_prefill_uncached_tokens=lambda: total_prefill_uncached,
        get_total_prefill_busy_us=lambda: total_prefill_busy_us,
        get_decode_moment_totals=lambda: (0,),
    )


def _get_loads_patched(inquirer: SchedulerLoadInquirer):
    with (
        patch(
            f"{_LOAD_INQUIRER_MOD}.get_lora",
            return_value=SimpleNamespace(enable_lora=False),
        ),
        patch(
            f"{_LOAD_INQUIRER_MOD}.get_parallel",
            return_value=SimpleNamespace(dp_rank=0),
        ),
    ):
        return inquirer.get_loads()


class TestT55PrefillLoadExcludeEvictable(unittest.TestCase):
    def test_default_off_preserves_legacy_behavior(self):
        """With env OFF (default), get_loads() matches stock e074579 exactly."""
        inquirer = _make_prefill_inquirer(
            gpu_capacity=2_097_152,
            full_available=100_000,
            full_evictable=597_152,  # full_num_used = 1,400,000
            waiting_reqs=[_make_req(500_000, matched=480_000)],
            sending_reqs=[_make_req(1_200_000)],
            host_total_tokens=132_918_272,
        )
        with patch.dict(
            os.environ,
            {
                "SGLANG_PREFILL_LOAD_EXCLUDE_EVICTABLE": "0",
                "SGLANG_PREFILL_LOAD_USED_TOKENS_ONLY": "0",
            },
            clear=False,
        ):
            snap = _get_loads_patched(inquirer)
        self.assertEqual(snap.num_used_tokens, 1_400_000)
        self.assertEqual(snap.num_total_tokens, 1_900_000)
        self.assertEqual(snap.max_total_num_tokens, 2_097_152)

    def test_exclude_evictable_strips_evictable_sending_and_waiting_and_adds_host_l2(self):
        """Opt-in flag reports only active non-evictable KV + Host-L2 capacity,
        preventing sgl-router hard KV admission from rejecting 894K warm turns,
        while preserving exact waiting-uncached queue depth for cold balancing."""
        inquirer = _make_prefill_inquirer(
            gpu_capacity=2_097_152,
            full_available=20_971,
            full_evictable=251_659,  # full_num_used = 1,824,522 (87% GPU full)
            running_reqs=[_make_req(24_522)],
            waiting_reqs=[
                _make_req(600_000, matched=580_000),  # 20K uncached
                _make_req(100_000, matched=0),  # 100K cold uncached
            ],
            bootstrap_reqs=[_make_req(200_000)],
            sending_reqs=[_make_req(200_000) for _ in range(9)],  # 1.8M PD_SENDING
            host_total_tokens=132_918_272,
            host_attr="host_pool_group",
        )
        with patch.dict(
            os.environ,
            {"SGLANG_PREFILL_LOAD_EXCLUDE_EVICTABLE": "1"},
            clear=False,
        ):
            snap = _get_loads_patched(inquirer)

        # Active non-evictable = 1,824,522 - 1,800,000 = 24,522
        self.assertEqual(snap.num_used_tokens, 24_522)
        self.assertEqual(snap.num_total_tokens, 24_522)
        self.assertEqual(snap.num_active_tokens, 24_522)
        self.assertEqual(snap.max_total_num_tokens, 2_097_152 + 132_918_272)
        # Hard admission check from sgl-router (admission.rs:560) MUST admit 894K warm turn
        self.assertLessEqual(
            snap.num_total_tokens + 894_174, snap.max_total_num_tokens
        )
        # Cold-burst balancing signals MUST remain 100% accurate
        self.assertEqual(snap.num_running_reqs, 1)
        self.assertEqual(snap.num_waiting_reqs, 3)  # 2 waiting + 1 bootstrap
        self.assertEqual(snap.num_waiting_uncached_tokens, 120_000)
        self.assertEqual(snap.total_prefill_uncached_tokens, 5_000_000)
        self.assertEqual(snap.total_prefill_busy_us, 66_666_666)

    def test_exclude_evictable_handles_unsubtracted_pool_stats(self):
        """Even if a pool-stats provider reports num_used including evictable pages
        (99% full GPU L1 RadixCache), non-evictable helper strips evictable_size."""
        ps = PoolStats(
            full_num_used=2_076_181,  # 99% full if evictable wasn't subtracted
            full_token_usage=0.99,
            full_available_size=20_971,
            full_evictable_size=2_050_000,
            full_capacity=2_097_152,
        )
        active = _compute_prefill_non_evictable_active_tokens(ps, 2_076_181, [])
        self.assertEqual(active, 26_181)

    def test_exclude_evictable_does_not_affect_decode_mode(self):
        """Decode workers must keep exact stock KV accounting even if env is set."""
        inquirer = _make_prefill_inquirer(
            disaggregation_mode=DisaggregationMode.DECODE,
            gpu_capacity=2_097_152,
            full_available=500_000,
            full_evictable=597_152,  # full_num_used = 1,000,000
            host_total_tokens=132_918_272,
        )
        with patch.dict(
            os.environ,
            {"SGLANG_PREFILL_LOAD_EXCLUDE_EVICTABLE": "1"},
            clear=False,
        ):
            snap = _get_loads_patched(inquirer)
        self.assertEqual(snap.num_used_tokens, 1_000_000)
        self.assertEqual(snap.max_total_num_tokens, 2_097_152)

    def test_host_total_tokens_supports_all_tree_cache_shapes(self):
        for attr in ("token_to_kv_pool_host", "full_kv_pool_host", "host_pool_group"):
            with self.subTest(attr=attr):
                inq = _make_prefill_inquirer(
                    host_total_tokens=132_918_272, host_attr=attr
                )
                self.assertEqual(
                    _get_hicache_host_total_tokens(inq.pool_stats_observer),
                    132_918_272,
                )

    def test_load_publisher_wire_format_with_exclude_evictable(self):
        """Published msgpack LoadStat keeps exact 11-element positional contract."""
        sent_frames = []

        class _FakeSock:
            def send_multipart(self, parts):
                sent_frames.append(parts)

            def close(self):
                pass

        pub = object.__new__(SchedulerLoadPublisher)
        pub._socket = _FakeSock()
        pub._rank = 0
        pub._seq = iter(range(10))
        pub._publish_counter = 0
        pub._publish_interval = 1
        pub._last_counts = None
        pub._last_publish_ts = 0.0
        pub._publish_failed = False

        inquirer = _make_prefill_inquirer(
            gpu_capacity=2_097_152,
            full_available=20_971,
            full_evictable=2_000_000,
            running_reqs=[_make_req(76_181)],
            waiting_reqs=[_make_req(80_000, matched=0)],
            host_total_tokens=132_918_272,
        )
        with patch.dict(
            os.environ,
            {"SGLANG_PREFILL_LOAD_EXCLUDE_EVICTABLE": "1"},
            clear=False,
        ):
            snap = _get_loads_patched(inquirer)
        pub.publish_load_stat(lambda: snap, force=True)

        self.assertEqual(len(sent_frames), 1)
        topic, seq, payload = sent_frames[0]
        self.assertEqual(topic, b"load")
        self.assertEqual(int.from_bytes(seq, "big"), 0)
        decoded = msgspec.msgpack.decode(payload)
        # ["LoadStat", running, waiting, num_tokens, max_total, dp_rank,
        #  waiting_uncached, num_total_tokens, max_running, cum_uncached, cum_busy_us]
        self.assertEqual(len(decoded), 11)
        self.assertEqual(decoded[0], "LoadStat")
        self.assertEqual(decoded[1], 1)  # running
        self.assertEqual(decoded[2], 1)  # waiting
        self.assertEqual(decoded[3], 76_181)  # num_tokens (non-evictable)
        self.assertEqual(decoded[4], 2_097_152 + 132_918_272)  # max_total (L1 + L2)
        self.assertEqual(decoded[5], 0)  # attn_dp_rank
        self.assertEqual(decoded[6], 80_000)  # num_waiting_uncached_tokens
        self.assertEqual(decoded[7], 76_181)  # num_total_tokens
        self.assertEqual(decoded[8], 32)  # max_running_requests
        self.assertEqual(decoded[9], 5_000_000)
        self.assertEqual(decoded[10], 66_666_666)

    def test_spf_deadline_token_rate_env_parsing(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_SPF_DEADLINE_TOKEN_RATE", None)
            self.assertEqual(_parse_spf_deadline_token_rate(), _SPF_DEADLINE_TOKEN_RATE)
        with patch.dict(os.environ, {"SGLANG_SPF_DEADLINE_TOKEN_RATE": "75000"}, clear=False):
            self.assertEqual(_parse_spf_deadline_token_rate(), 75000.0)
        for bad in ("0", "-100", "nan", "abc"):
            with patch.dict(os.environ, {"SGLANG_SPF_DEADLINE_TOKEN_RATE": bad}, clear=False):
                self.assertEqual(
                    _parse_spf_deadline_token_rate(), _SPF_DEADLINE_TOKEN_RATE
                )


if __name__ == "__main__":
    unittest.main()
