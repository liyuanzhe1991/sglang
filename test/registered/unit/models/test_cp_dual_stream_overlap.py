"""Unit tests for T39 kept lossless Prefill CP dual-stream overlap levers (L1 + L2)."""
import ast
import pathlib
import unittest

REPO = pathlib.Path("/tmp/sglang-t39-cp-overlap/python/sglang")


class TestT39KeptLevers(unittest.TestCase):
    def test_l1_moe_transport_rs_shared_overlap_general_cp(self):
        src = (REPO / "srt/models/deepseek_common/moe_transport.py").read_text()
        self.assertIn("SGLANG_CP_RS_SHARED_OVERLAP", src)
        self.assertIn("SGLANG_EXPERIMENT_CP2_RS_SHARED", src)
        self.assertIn("cp_overlap_rs_general", src)
        self.assertIn("_cp_size >= 2", src)
        # Ensure legacy folded CP2 gate remains preserved
        self.assertIn("_cp_size == 2 and 0 <= moe.layer_id < 20", src)
        # Ensure graph capture guard remains in place
        self.assertIn("not torch.cuda.is_current_stream_capturing()", src)
        ast.parse(src)

    def test_l2_kv_ag_overlap_env_gate_and_stream_sync(self):
        src_v4 = (REPO / "srt/models/deepseek_v4.py").read_text()
        self.assertIn("SGLANG_CP_KV_AG_OVERLAP", src_v4)
        self.assertIn("_get_cp_kv_ag_stream", src_v4)
        self.assertIn("comm_stream.wait_stream(main_stream)", src_v4)
        self.assertIn("main_stream.wait_stream(comm_stream)", src_v4)
        self.assertIn("kv_local.record_stream(comm_stream)", src_v4)
        self.assertIn("kv.record_stream(main_stream)", src_v4)
        self.assertIn("not torch.cuda.is_current_stream_capturing()", src_v4)
        ast.parse(src_v4)

        src_il = (REPO / "srt/layers/cp/interleave.py").read_text()
        self.assertIn("with torch.cuda.stream(stream):", src_il)
        ast.parse(src_il)

    def test_default_off_env_gates(self):
        # Verify default-off semantics (get_bool_env_var defaults to False)
        src_mt = (REPO / "srt/models/deepseek_common/moe_transport.py").read_text()
        self.assertIn('get_bool_env_var("SGLANG_CP_RS_SHARED_OVERLAP")', src_mt)
        src_v4 = (REPO / "srt/models/deepseek_v4.py").read_text()
        self.assertIn('get_bool_env_var("SGLANG_CP_KV_AG_OVERLAP")', src_v4)


if __name__ == "__main__":
    unittest.main()
