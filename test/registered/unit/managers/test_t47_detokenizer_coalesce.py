import os
import types
import unittest
from array import array
from collections import deque
from unittest import mock

import zmq

from sglang.srt.arg_groups import serving_hook
from sglang.srt.managers.detokenizer_manager import (
    DetokenizerManager,
    _merge_batch_token_id_outputs,
)
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    DetokenizeReleaseReq,
    row_output_ids,
)
from sglang.srt.managers.multi_tokenizer_mixin import (
    _extract_output_ids_by_indices,
    _split_batch_by_key,
)


def _make_batch(
    rids,
    token_lists,
    *,
    dp_ranks=None,
    spec_verify_ct=None,
    spec_num_correct_drafts=None,
    spec_correct_drafts_histogram=None,
    http_worker_ipcs=None,
    customized_info=None,
    typecode="i",
):
    n = len(rids)
    flat = array(typecode)
    offsets = [0]
    for toks in token_lists:
        flat.extend(toks)
        offsets.append(len(flat))
    return BatchTokenIDOutput(
        rids=list(rids),
        http_worker_ipcs=http_worker_ipcs,
        finished_reasons=[None] * n,
        output_ids_flat=flat,
        output_ids_offsets=offsets,
        reasoning_tokens=[0] * n,
        completion_tokens=[len(t) for t in token_lists],
        input_token_logprobs_val=None,
        input_token_logprobs_idx=None,
        output_token_logprobs_val=None,
        output_token_logprobs_idx=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        output_top_logprobs_val=None,
        output_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        output_token_ids_logprobs_val=None,
        output_token_ids_logprobs_idx=None,
        output_token_entropy_val=None,
        output_token_sampling_mask=None,
        output_hidden_states=None,
        routed_experts=None,
        indexer_topk=None,
        placeholder_tokens_idx=None,
        placeholder_tokens_val=None,
        customized_info=customized_info,
        dp_ranks=dp_ranks,
        spec_verify_ct=spec_verify_ct,
        spec_num_correct_drafts=spec_num_correct_drafts,
        spec_correct_drafts_histogram=spec_correct_drafts_histogram,
    )


class _DummyWatchdog:
    def disable(self):
        class _Ctx:
            def __enter__(self_inner):
                return None

            def __exit__(self_inner, exc_type, exc, tb):
                return False

        return _Ctx()


class TestDetokenizerCoalesceAndFanout(unittest.TestCase):
    def test_merge_batch_preserves_typecode_and_spec_counters(self):
        b1 = _make_batch(
            ["r1", "r2"],
            [[10, 11], [20]],
            dp_ranks=[0, 0],
            spec_verify_ct=[2, 3],
            spec_num_correct_drafts=[5, 7],
            spec_correct_drafts_histogram=[[0, 1], [1, 0]],
            http_worker_ipcs=["ipc://w0", "ipc://w1"],
        )
        b2 = _make_batch(
            ["r3"],
            [[30, 31, 32]],
            dp_ranks=[1],
            spec_verify_ct=None,
            spec_num_correct_drafts=None,
            spec_correct_drafts_histogram=None,
            http_worker_ipcs=["ipc://w0"],
        )
        merged = _merge_batch_token_id_outputs([b1, b2])
        self.assertIsNotNone(merged)
        self.assertEqual(merged.rids, ["r1", "r2", "r3"])
        self.assertEqual(merged.output_ids_flat.typecode, "i")
        self.assertEqual(list(row_output_ids(merged, 0)), [10, 11])
        self.assertEqual(list(row_output_ids(merged, 1)), [20])
        self.assertEqual(list(row_output_ids(merged, 2)), [30, 31, 32])
        self.assertEqual(merged.dp_ranks, [0, 0, 1])
        self.assertEqual(merged.spec_verify_ct, [2, 3, 0])
        self.assertEqual(merged.spec_num_correct_drafts, [5, 7, 0])
        self.assertEqual(merged.spec_correct_drafts_histogram, [[0, 1], [1, 0], []])
        self.assertEqual(merged.http_worker_ipcs, ["ipc://w0", "ipc://w1", "ipc://w0"])

    def test_merge_rejects_mismatched_typecode(self):
        b1 = _make_batch(["r1"], [[1, 2]], typecode="i")
        b2 = _make_batch(["r2"], [[3, 4]], typecode="q")
        self.assertIsNone(_merge_batch_token_id_outputs([b1, b2]))

    def test_recv_next_obj_coalesces_and_preserves_control_and_rid_order(self):
        mgr = DetokenizerManager.__new__(DetokenizerManager)
        mgr.soft_watchdog = _DummyWatchdog()
        mgr.recv_from_scheduler = object()
        mgr.coalesce_dp_detokenize = True
        mgr.coalesce_dp_detokenize_max = 16
        mgr._pending_recvs = deque()

        b1 = _make_batch(["r1"], [[1]], dp_ranks=[0])
        b2 = _make_batch(["r2"], [[2]], dp_ranks=[1])
        ctrl = DetokenizeReleaseReq(rid="r1")
        b3 = _make_batch(["r1"], [[3]], dp_ranks=[0])
        b4 = _make_batch(["r4"], [[4]], dp_ranks=[2])

        queue = deque([b1, b2, ctrl, b3, b4])

        def fake_sock_recv(_sock, flags=0):
            if not queue:
                if flags & zmq.NOBLOCK:
                    raise zmq.Again()
                raise RuntimeError("unexpected blocking recv on empty queue")
            return queue.popleft()

        with mock.patch("sglang.srt.managers.detokenizer_manager.sock_recv", side_effect=fake_sock_recv):
            out1 = mgr._recv_next_obj()
            self.assertEqual(out1.rids, ["r1", "r2"])
            out2 = mgr._recv_next_obj()
            self.assertIs(out2, ctrl)
            out3 = mgr._recv_next_obj()
            self.assertEqual(out3.rids, ["r1", "r4"])

    def test_recv_next_obj_stops_at_duplicate_rid(self):
        mgr = DetokenizerManager.__new__(DetokenizerManager)
        mgr.soft_watchdog = _DummyWatchdog()
        mgr.recv_from_scheduler = object()
        mgr.coalesce_dp_detokenize = True
        mgr.coalesce_dp_detokenize_max = 16
        mgr._pending_recvs = deque()

        b1 = _make_batch(["r1"], [[1]])
        b2 = _make_batch(["r1"], [[2]])
        queue = deque([b1, b2])

        def fake_sock_recv(_sock, flags=0):
            if not queue:
                raise zmq.Again()
            return queue.popleft()

        with mock.patch("sglang.srt.managers.detokenizer_manager.sock_recv", side_effect=fake_sock_recv):
            out1 = mgr._recv_next_obj()
            self.assertEqual(list(row_output_ids(out1, 0)), [1])
            out2 = mgr._recv_next_obj()
            self.assertEqual(list(row_output_ids(out2, 0)), [2])

    def test_split_batch_single_key_fast_path_and_multi_key_split(self):
        b_single = _make_batch(["r1", "r2"], [[10, 11], [20]], http_worker_ipcs=["ipc://w0", "ipc://w0"])
        res_single = _split_batch_by_key(b_single, b_single.http_worker_ipcs)
        self.assertEqual(len(res_single), 1)
        self.assertEqual(res_single[0][0], "ipc://w0")
        self.assertIs(res_single[0][1], b_single)

        b_multi = _make_batch(
            ["r1", "r2", "r3"],
            [[10, 11], [20], [30, 31]],
            http_worker_ipcs=["ipc://w0", "ipc://w1", "ipc://w0"],
        )
        ext = _extract_output_ids_by_indices(b_multi, [0, 2])
        self.assertEqual(ext["output_ids_flat"].typecode, "i")
        self.assertEqual(list(ext["output_ids_flat"]), [10, 11, 30, 31])
        self.assertEqual(ext["output_ids_offsets"], [0, 2, 4])

        res_multi = _split_batch_by_key(b_multi, b_multi.http_worker_ipcs)
        self.assertEqual([k for k, _ in res_multi], ["ipc://w0", "ipc://w1"])
        self.assertEqual(res_multi[0][1].rids, ["r1", "r3"])
        self.assertEqual(res_multi[1][1].rids, ["r2"])

    def test_serving_hook_decode_http_workers_resolution(self):
        cfg = types.SimpleNamespace(
            skip_tokenizer_init=False,
            enable_tokenizer_batch_encode=False,
            enable_dynamic_batch_tokenizer=False,
            attn_dp_size=16,
            tokenizer_worker_num=1,
            grpc_port=None,
            enable_elastic_ep=False,
            enable_http2=False,
        )
        declared = {}

        def fake_declare(_args, _tag, **kwargs):
            declared.update(kwargs)

        with mock.patch.dict(os.environ, {"SGLANG_DECODE_HTTP_WORKERS": "4"}, clear=False), mock.patch.object(
            serving_hook, "resolving_view", return_value=cfg
        ), mock.patch.object(serving_hook, "declare_resolution", side_effect=fake_declare):
            serving_hook.handle_tokenizer_batching(object())
        self.assertEqual(
            declared,
            {"tokenizer_worker_num": 4, "enable_http_worker_reuseport": True},
        )

        # Default OFF when unset
        declared.clear()
        with mock.patch.dict(os.environ, {"SGLANG_DECODE_HTTP_WORKERS": ""}, clear=False), mock.patch.object(
            serving_hook, "resolving_view", return_value=cfg
        ), mock.patch.object(serving_hook, "declare_resolution", side_effect=fake_declare):
            serving_hook.handle_tokenizer_batching(object())
        self.assertEqual(declared, {})


if __name__ == "__main__":
    unittest.main()
