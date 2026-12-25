"""Unit tests for T65 (v8 Track C) 100% lossless Prefill optimizations."""

import os
import unittest
from unittest import mock

import torch


class TestT65PrefillV8Flags(unittest.TestCase):
    def test_all_flags_default_off(self):
        from sglang.srt.models import deepseek_v4_prefill_opt as opt

        env_keys = (
            "SGLANG_PREFILL_CP_COMPRESSOR_LOCAL_PROJ",
            "SGLANG_PREFILL_CP_COMPRESSOR_FUSED_C2",
            "SGLANG_PREFILL_CP_COMPRESSOR_AG_OVERLAP",
            "SGLANG_PREFILL_CP_MHC_FUSED_POST_COMBINE",
            "SGLANG_PREFILL_CP_MHC_STATS_OVERLAP",
            "SGLANG_PREFILL_CP_MHC_ATTN_STATS_OVERLAP",
            "SGLANG_PREFILL_PP_SKIP_UNUSED_TAIL_METADATA",
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in env_keys}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(opt.cp_compressor_local_proj_enabled())
            self.assertFalse(opt.cp_compressor_fused_c2_enabled())
            self.assertFalse(opt.cp_compressor_ag_overlap_enabled())
            self.assertFalse(opt.cp_mhc_fused_post_combine_enabled())
            self.assertFalse(opt.cp_mhc_stats_overlap_enabled())
            self.assertFalse(opt.cp_mhc_attn_stats_overlap_enabled())
            self.assertFalse(opt.pp_skip_unused_tail_metadata_enabled())
            self.assertEqual(opt.cp_compressor_local_proj_min_tokens(), 512)

    def test_skip_unused_tail_metadata_predicate(self):
        from sglang.srt.models import deepseek_v4_prefill_opt as opt

        class _Inner:
            def __init__(self, end_layer, late_layer_start):
                self.end_layer = end_layer
                self.late_layer_start = late_layer_start

        class _Model:
            def __init__(self, end_layer, late_layer_start):
                self.model = _Inner(end_layer, late_layer_start)

        class _Runner:
            def __init__(self, end_layer, late_layer_start):
                self.model = _Model(end_layer, late_layer_start)

        class _Backend:
            def __init__(self, end_layer, late_layer_start):
                self.model_runner = _Runner(end_layer, late_layer_start)

        with mock.patch.dict(
            os.environ, {"SGLANG_PREFILL_PP_SKIP_UNUSED_TAIL_METADATA": "1"}
        ):
            # PP0 in (11,29): end_layer=11 <= late_layer_start=20 -> skip!
            self.assertTrue(opt.should_skip_unused_tail_metadata(_Backend(11, 20)))
            # PP0 in (20,20): end_layer=20 <= late_layer_start=20 -> skip!
            self.assertTrue(opt.should_skip_unused_tail_metadata(_Backend(20, 20)))
            # PP1 in (11,29): end_layer=40 > late_layer_start=20 -> keep!
            self.assertFalse(opt.should_skip_unused_tail_metadata(_Backend(40, 20)))
            # Non-bounded model (late_layer_start=None) -> keep!
            self.assertFalse(opt.should_skip_unused_tail_metadata(_Backend(11, None)))

    def test_pending_ffn_stats_stash_pointer_match(self):
        from sglang.srt.models import deepseek_v4_prefill_opt as opt

        opt.clear_pending_ffn_stats()
        r1 = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
        r2 = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
        opt.set_pending_ffn_stats_spec("hc_obj", r1)
        spec = opt.take_pending_ffn_stats_spec()
        self.assertEqual(spec[0], "hc_obj")
        self.assertIs(spec[1], r1)
        self.assertIsNone(opt.take_pending_ffn_stats_spec())

        triplet = (torch.ones(1), torch.ones(1), torch.ones(1))
        opt.store_pending_ffn_stats_result(r1, triplet)
        # Mismatched residual pointer returns None and clears state
        self.assertIsNone(opt.pop_pending_ffn_stats_result(r2))
        opt.store_pending_ffn_stats_result(r1, triplet)
        self.assertEqual(opt.pop_pending_ffn_stats_result(r1), triplet)
        self.assertIsNone(opt.pop_pending_ffn_stats_result(r1))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestT65PrefillV8CudaExactness(unittest.TestCase):
    def test_mhc_post_combine_norm_prefill_exact_sm120(self):
        major, _ = torch.cuda.get_device_capability()
        if major < 10:
            self.skipTest("Blackwell SM100/SM120 required")
        from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
        from sglang.kernels.ops.layernorm.mhc import mhc_post_tilelang
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import (
            mhc_post_combine_norm_prefill,
        )

        torch.manual_seed(2026)
        dev = torch.device("cuda:0")
        M, H, HC = 4096, 5120, 4
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
        res = torch.randn((M, HC, H), dtype=torch.bfloat16, device=dev)
        post_mix = torch.rand((M, HC), dtype=torch.float32, device=dev)
        comb = torch.rand((M, HC, HC), dtype=torch.float32, device=dev)
        pre = torch.rand((M, HC), dtype=torch.float32, device=dev)
        w = torch.randn((H,), dtype=torch.bfloat16, device=dev)
        eps = 1e-6

        upd_ref = torch.empty_like(res)
        mhc_post_tilelang(comb, res, post_mix, x, upd_ref, HC, H, num_h_blocks=1)
        norm_ref = hc_combine_norm(upd_ref.flatten(1), pre, w, eps)

        upd_got, norm_got = mhc_post_combine_norm_prefill(
            x, res, post_mix, comb, pre, w, eps
        )
        # Residual update must be 100% bit-exact (0 byte diffs)
        self.assertEqual(
            (upd_ref.view(torch.int16) != upd_got.view(torch.int16)).sum().item(), 0
        )
        # Normed output matches within 1 BF16 ULP (<= 0.015625) with >99.999% bit-exact
        self.assertLessEqual((norm_ref - norm_got).abs().max().item(), 0.015625)
        ne_frac = (
            (norm_ref.view(torch.int16) != norm_got.view(torch.int16))
            .float()
            .mean()
            .item()
        )
        self.assertLess(ne_frac, 1e-5)

    def test_compressor_local_proj_exactness_c2(self):
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        cp_size = 4
        M_total = 16384
        x_global = torch.randn((M_total, 5120), dtype=torch.bfloat16, device=dev)
        w = torch.randn((1024, 5120), dtype=torch.bfloat16, device=dev) * 0.02

        ref = linear_bf16_fp32(x_global, w)
        # Local projection on each CP interleaved shard + re-interleave
        shards = [
            linear_bf16_fp32(x_global[r::cp_size].contiguous(), w)
            for r in range(cp_size)
        ]
        got = (
            torch.stack(shards, dim=0)
            .transpose(0, 1)
            .reshape(M_total, 1024)
            .contiguous()
        )
        max_diff = (ref - got).abs().max().item()
        self.assertLess(max_diff, 1e-3)


if __name__ == "__main__":
    unittest.main()
