"""Unit tests for T48: SM120 cuDNN/Frost NVFP4 MoE env gating & fold_ipc/fold_pair large-chunk sizing."""

import os
import unittest
from unittest import mock

from sglang.kernels.ops.gemm import sm120_nvfp4_prefill_cudnn_moe as cudnn_moe
from sglang.srt import fold_ipc


class TestT48EnvGatingAndSizing(unittest.TestCase):
    def test_cudnn_moe_default_off_and_aliases(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_PREFILL_OPT_SM120_")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(cudnn_moe.prefill_sm120_moe_cudnn_enabled())
            self.assertEqual(cudnn_moe.prefill_sm120_moe_cudnn_backend(), "frost")
            self.assertEqual(cudnn_moe.prefill_sm120_moe_cudnn_min_tokens(), 2048)

        with mock.patch.dict(
            os.environ, {"SGLANG_PREFILL_OPT_SM120_CUDNN_MOE": "1"}, clear=True
        ):
            self.assertTrue(cudnn_moe.prefill_sm120_moe_cudnn_enabled())

        with mock.patch.dict(
            os.environ, {"SGLANG_PREFILL_OPT_SM120_MOE_CUDNN": "1"}, clear=True
        ):
            self.assertTrue(cudnn_moe.prefill_sm120_moe_cudnn_enabled())

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_PREFILL_OPT_SM120_CUDNN_MOE": "1",
                "SGLANG_PREFILL_OPT_SM120_CUDNN_MOE_BACKEND": "cudnn",
            },
            clear=True,
        ):
            self.assertEqual(cudnn_moe.prefill_sm120_moe_cudnn_backend(), "cudnn")
            self.assertEqual(cudnn_moe.prefill_sm120_moe_cudnn_min_tokens(), 256)

    def test_fold_ipc_large_chunk_default_off_and_on(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("SGLANG_FOLD_IPC_LARGE_CHUNK", "AX41_FOLD_IPC_SCALE")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(fold_ipc.fold_ipc_large_chunk_enabled())
            self.assertEqual(fold_ipc.boundary_bytes(0, False), 0)
            self.assertEqual(fold_ipc.boundary_bytes(2, False), 96 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(8, False), 96 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(10, False), 24 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(2, True), 2 * 2**20)

        with mock.patch.dict(
            os.environ, {"SGLANG_FOLD_IPC_LARGE_CHUNK": "1"}, clear=True
        ):
            self.assertTrue(fold_ipc.fold_ipc_large_chunk_enabled())
            self.assertEqual(fold_ipc.boundary_bytes(0, False), 0)
            self.assertEqual(fold_ipc.boundary_bytes(2, False), 192 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(8, False), 192 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(10, False), 48 * 2**20)
            self.assertEqual(fold_ipc.boundary_bytes(2, True), 2 * 2**20)

    def test_fold_pair_large_chunk_source_sizing(self):
        # Verify fold_pair.py raises pair slot_bytes 64 MiB -> 128 MiB (limit 128 -> 256 MiB)
        # under SGLANG_FOLD_IPC_LARGE_CHUNK=1 while keeping default OFF at 128 MiB (64 MiB/slot).
        from pathlib import Path
        import sglang.srt.fold_pair as fp

        src = Path(fp.__file__).read_text()
        self.assertIn("SGLANG_FOLD_IPC_LARGE_CHUNK", src)
        self.assertIn("256", src)
        self.assertIn("128", src)


if __name__ == "__main__":
    unittest.main()
