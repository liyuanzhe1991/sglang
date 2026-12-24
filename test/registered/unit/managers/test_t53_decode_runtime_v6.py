"""Unit tests for T53 v6 Decode Runtime & Scheduler Zero-Loss Step Compression."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    decode_i64_row,
    encode_i64_row,
)


class TestT53ShmInt64Codec(unittest.TestCase):
    def test_encode_decode_roundtrip_edge_cases(self):
        samples = [
            0,
            1,
            -1,
            -2,
            -(1 << 31),
            (1 << 31) - 1,
            1 << 30,
            2 | (1 << 30),
            (1 << 40) - 1,
            1 << 40,
            1 << 45,
            -(1 << 45),
            (1 << 63) - 1,
            -(1 << 63),
            -1234567890123456789,
            1234567890123456789,
        ]
        encoded = encode_i64_row(samples)
        self.assertEqual(len(encoded), 2 * len(samples))
        for chunk in encoded:
            self.assertGreaterEqual(chunk, 0)
            self.assertLess(chunk, 1 << 32)
        decoded = decode_i64_row(encoded)
        self.assertEqual(decoded, samples)

    def test_dp_attn_14col_row_roundtrip(self):
        # Realistic 14-column MLPSyncBatchInfo row including negative head_vote and huge attention_pairs
        row = [
            5,             # num_tokens
            5,             # num_tokens_for_logprob
            1,             # can_run_decode_cuda_graph
            0,             # is_extend_in_batch
            1,             # local_can_run_tbo
            2,             # local_forward_mode
            0,             # can_run_prefill_cuda_graph
            0,             # prefill_cuda_graph_max_prefix_len
            1,             # can_run_draft_cuda_graph
            0,             # is_health_check
            1 << 42,       # attention_pairs (can exceed 2**40 on long prefill)
            0,             # is_shutting_down
            8,             # drain_state
            -3,            # negative head_vote
        ]
        self.assertEqual(decode_i64_row(encode_i64_row(row)), row)


class TestT53ExchangeSyncRows(unittest.TestCase):
    def test_exchange_sync_rows_shm_path_exact_match(self):
        from sglang.srt.managers.scheduler_components import dp_attn

        world = 4
        width = 14
        all_rows = [
            [
                r,
                r,
                1,
                0,
                1,
                2,
                0,
                0,
                1,
                0,
                (1 << 41) + r * 1024,
                0,
                8,
                -r if r % 2 else (2 | (1 << 30)),
            ]
            for r in range(world)
        ]

        class _FakeExchange:
            def __init__(self):
                self.calls = 0

            def allgather(self, values):
                self.calls += 1
                self.assert_len = len(values)
                return [encode_i64_row(r) for r in all_rows]

        fake_ex = _FakeExchange()
        group = object()
        local_row = torch.tensor(all_rows[0], dtype=torch.int64)
        global_flat = torch.zeros(world * width, dtype=torch.int64)

        with (
            patch.dict(os.environ, {"SGLANG_OPT_DP_ATTN_SHM_SYNC": "1"}),
            patch("torch.distributed.get_world_size", return_value=world),
            patch.object(dp_attn, "get_shm_exchange", return_value=fake_ex) as mock_get,
        ):
            dp_attn.exchange_sync_rows(global_flat, local_row, group)

        self.assertEqual(fake_ex.calls, 1)
        mock_get.assert_called_once()
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["width"], width * 2)
        self.assertTrue(kwargs["multihost"])
        self.assertTrue(kwargs["enabled_override"])
        self.assertTrue(kwargs["multihost_override"])
        self.assertTrue(kwargs["leader_tcp"])
        expected = torch.tensor(all_rows, dtype=torch.int64).flatten()
        self.assertTrue(torch.equal(global_flat, expected))

    def test_exchange_sync_rows_default_off_uses_gloo(self):
        from sglang.srt.managers.scheduler_components import dp_attn

        world = 4
        width = 14
        local_row = torch.zeros(width, dtype=torch.int64)
        global_flat = torch.zeros(world * width, dtype=torch.int64)
        group = object()

        with (
            patch.dict(os.environ, {"SGLANG_OPT_DP_ATTN_SHM_SYNC": "0"}),
            patch("torch.distributed.get_world_size", return_value=world),
            patch("torch.distributed.get_global_rank", return_value=0),
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.gather") as mock_gather,
            patch("torch.distributed.broadcast") as mock_bcast,
            patch.object(dp_attn, "get_shm_exchange") as mock_get,
        ):
            dp_attn.exchange_sync_rows(global_flat, local_row, group)

        mock_get.assert_not_called()
        mock_gather.assert_called_once()
        mock_bcast.assert_called_once()


class TestT53DpMegaRuntimeGating(unittest.TestCase):
    def test_dp_mega_runtime_default_off(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            _dp_mega_runtime_enabled,
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_OPT_DSV41_DP_MEGA_RUNTIME", None)
            self.assertFalse(_dp_mega_runtime_enabled())
        with patch.dict(os.environ, {"SGLANG_OPT_DSV41_DP_MEGA_RUNTIME": "1"}):
            self.assertTrue(_dp_mega_runtime_enabled())

    def test_epilogue_record_io_only_skips_in_graph_ops(self):
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            DsparkVerifyEpilogue,
        )

        tp_sync = MagicMock()
        tp_sync.enabled.return_value = False
        ep = DsparkVerifyEpilogue(
            max_bs=5,
            verify_num_draft_tokens=6,
            device="cpu",
            tp_sync=tp_sync,
            record_io_only=True,
        )
        self.assertTrue(ep.record_io_only)

        bs = 4
        fb = SimpleNamespace(
            batch_size=bs,
            input_ids=torch.zeros(bs * 6, dtype=torch.int64),
            seq_lens=torch.ones(bs, dtype=torch.int64),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            out_cache_loc=torch.zeros(bs * 6, dtype=torch.int64),
            positions=torch.zeros(bs * 6, dtype=torch.int64),
        )
        out = SimpleNamespace(
            next_token_logits=torch.zeros(bs * 6, 32),
            hidden_states=torch.zeros(bs * 6, 16),
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch.object(ep, "run_static") as mock_run,
        ):
            ep._static_epilogue(out, fb)

        mock_run.assert_not_called()
        self.assertIn(bs, ep.static_io)
        self.assertIs(ep.static_io[bs].logits, out.next_token_logits)
        self.assertIs(ep.static_io[bs].hidden, out.hidden_states)

    def test_epilogue_record_io_only_ignores_dplocal_idle_capture(self):
        from sglang.srt.models import dplocal
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            DsparkVerifyEpilogue,
        )

        tp_sync = MagicMock()
        tp_sync.enabled.return_value = False
        ep = DsparkVerifyEpilogue(
            max_bs=5,
            verify_num_draft_tokens=6,
            device="cpu",
            tp_sync=tp_sync,
            record_io_only=True,
        )
        bs = 1
        fb = SimpleNamespace(
            batch_size=bs,
            input_ids=torch.zeros(bs * 6, dtype=torch.int64),
            seq_lens=torch.ones(bs, dtype=torch.int64),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            out_cache_loc=torch.zeros(bs * 6, dtype=torch.int64),
            positions=torch.zeros(bs * 6, dtype=torch.int64),
        )
        active_out = SimpleNamespace(
            next_token_logits=torch.zeros(bs * 6, 32),
            hidden_states=torch.zeros(bs * 6, 16),
        )
        idle_out = SimpleNamespace(
            next_token_logits=torch.zeros(bs * 6, 32),
            hidden_states=torch.zeros(bs * 6, 16),
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch.object(dplocal, "capturing", "group"),
        ):
            ep._static_epilogue(active_out, fb)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch.object(dplocal, "capturing", "idle_empty"),
        ):
            ep._static_epilogue(idle_out, fb)

        # Idle capture must NOT overwrite active static_io[bs]!
        self.assertIs(ep.static_io[bs].logits, active_out.next_token_logits)
        self.assertIs(ep.static_io[bs].hidden, active_out.hidden_states)

    def test_sampling_accept_graph_rejects_mismatched_variant_hidden_ptr(self):
        from sglang.srt.speculative.dspark_components.dspark_sampling_accept_graph import (
            DsparkSamplingAcceptGraph,
        )
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            DsparkVerifyEpilogue,
        )

        tp_sync = MagicMock()
        tp_sync.enabled.return_value = False
        ep = DsparkVerifyEpilogue(
            max_bs=5,
            verify_num_draft_tokens=6,
            device="cpu",
            tp_sync=tp_sync,
            record_io_only=True,
        )
        bs = 4
        fb = SimpleNamespace(
            batch_size=bs,
            input_ids=torch.zeros(bs * 6, dtype=torch.int64),
            seq_lens=torch.ones(bs, dtype=torch.int64),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            out_cache_loc=torch.zeros(bs * 6, dtype=torch.int64),
            positions=torch.zeros(bs * 6, dtype=torch.int64),
        )
        captured_out = SimpleNamespace(
            next_token_logits=torch.zeros(bs * 6, 32),
            hidden_states=torch.zeros(bs * 6, 16),
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            ep._static_epilogue(captured_out, fb)

        sampler = SimpleNamespace(
            greedy_draft=True,
            step_logits=None,
            params=SimpleNamespace(
                temperatures=torch.ones(5), greedy_mask=torch.zeros(5, dtype=torch.bool)
            ),
        )
        sag = DsparkSamplingAcceptGraph(
            epilogue=ep,
            resolve_draft_sampler=lambda: sampler,
            tp_sync=tp_sync,
            block_verification=False,
            device="cpu",
            standalone_dp=True,
        )
        # Matching hidden_states pointer replays the captured graph.
        with patch.object(sag, "_run") as mock_match:
            res_ok = sag.run(
                bs=bs,
                target_logits=captured_out.next_token_logits,
                target_hidden=captured_out.hidden_states,
                graph_bs_override=bs,
            )
        mock_match.assert_called_once()
        self.assertIsNotNone(res_ok)

        # Different target-verify variant hidden_states pointer must safely fall back
        # to eager accept (return None) rather than injecting stale hidden states.
        other_variant_hidden = torch.ones(bs * 6, 16)
        with patch.object(sag, "_run") as mock_mismatch:
            res_skip = sag.run(
                bs=bs,
                target_logits=captured_out.next_token_logits,
                target_hidden=other_variant_hidden,
                graph_bs_override=bs,
            )
        mock_mismatch.assert_not_called()
        self.assertIsNone(res_skip)


if __name__ == "__main__":
    unittest.main()
