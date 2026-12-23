"""Unit tests for SGLANG_PP_FAST_BOOTSTRAP (T36) PP+CP bootstrap consensus and tag isolation."""

import os
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.distributed.communication_tags import P2PTag


class _FakeConsensusStore:
    def __init__(self, local_status, peer_statuses):
        self._local = local_status
        self._peers = peer_statuses
        self.collect_called = False

    def __getitem__(self, room):
        return self._local[room]

    def collect(self, room):
        self.collect_called = True
        return [self._local.get(room)] + list(self._peers.get(room, []))


class TestPPFastBootstrap(unittest.TestCase):
    def _make_manager(self, is_dummy_cp_rank: bool, local_status, peer_statuses):
        mgr = object.__new__(CommonKVManager)
        mgr.is_dummy_cp_rank = is_dummy_cp_rank
        mgr.request_status = _FakeConsensusStore(local_status, peer_statuses)
        return mgr

    def test_dummy_cp_rank_fast_bootstrap_skips_pp_collect_and_returns_local(self):
        # PP0 dummy CP rank is WaitingForInput, while PP1..PP7 have not ingested yet (None)
        mgr = self._make_manager(
            is_dummy_cp_rank=True,
            local_status={42: KVPoll.WaitingForInput},
            peer_statuses={42: [None, None, None, None, None, None, None]},
        )
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "0"}):
            self.assertEqual(mgr.check_status_pp_consensus(42), KVPoll.Bootstrapping)
            self.assertTrue(mgr.request_status.collect_called)

        mgr.request_status.collect_called = False
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "1"}):
            self.assertEqual(mgr.check_status_pp_consensus(42), KVPoll.WaitingForInput)
            self.assertFalse(mgr.request_status.collect_called)

    def test_dummy_cp_rank_fast_bootstrap_preserves_abort_failed(self):
        mgr = self._make_manager(
            is_dummy_cp_rank=True,
            local_status={99: KVPoll.Failed},
            peer_statuses={99: [None, None, None]},
        )
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "1"}):
            self.assertEqual(mgr.check_status_pp_consensus(99), KVPoll.Failed)

    def test_real_cp_rank_still_enforces_full_pp_consensus(self):
        # Real CP0 rank must still wait for all PP1..PP7 real ranks to receive Decode TransferInfo
        mgr = self._make_manager(
            is_dummy_cp_rank=False,
            local_status={7: KVPoll.WaitingForInput},
            peer_statuses={7: [KVPoll.WaitingForInput, None, KVPoll.WaitingForInput]},
        )
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "1"}):
            self.assertEqual(mgr.check_status_pp_consensus(7), KVPoll.Bootstrapping)
            self.assertTrue(mgr.request_status.collect_called)

        # Once all PP ranks receive TransferInfo (WaitingForInput), consensus succeeds
        mgr_ready = self._make_manager(
            is_dummy_cp_rank=False,
            local_status={7: KVPoll.WaitingForInput},
            peer_statuses={7: [KVPoll.WaitingForInput] * 3},
        )
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "1"}):
            self.assertEqual(mgr_ready.check_status_pp_consensus(7), KVPoll.WaitingForInput)
            self.assertTrue(mgr_ready.request_status.collect_called)

    def test_real_cp_rank_propagates_peer_failure(self):
        mgr = self._make_manager(
            is_dummy_cp_rank=False,
            local_status={8: KVPoll.WaitingForInput},
            peer_statuses={8: [KVPoll.WaitingForInput, KVPoll.Failed, KVPoll.WaitingForInput]},
        )
        with patch.dict(os.environ, {"SGLANG_PP_FAST_BOOTSTRAP": "1"}):
            self.assertEqual(mgr.check_status_pp_consensus(8), KVPoll.Failed)

    def test_release_p2p_tag_is_unique(self):
        tags = [int(t) for t in P2PTag]
        self.assertEqual(len(tags), len(set(tags)))
        self.assertNotEqual(P2PTag.DISAGG_RELEASE_PP_SYNC, P2PTag.DEFAULT)
        self.assertNotEqual(
            P2PTag.DISAGG_RELEASE_PP_SYNC, P2PTag.DISAGG_BOOTSTRAP_PP_SYNC
        )


if __name__ == "__main__":
    unittest.main()
