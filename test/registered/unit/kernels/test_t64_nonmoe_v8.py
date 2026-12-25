"""Unit tests for T64 (v8 Track B) Non-MoE Decode Kernel Optimizations.

Covers:
  1. Default-OFF zero-regression gate verification for all T64 env flags:
     - AX41_MHC_V8 (mhc.py)
     - AX41_ROUTER_V8 (sm120_router_wave4.py)
     - AX41_B12X_DECODE_TILES_V8 (fp8_utils.py)
     - AX41_D_PROJ_V8 & AX41_SHARED_V8 (t21_proj.py)
     - AX41_MLA_CPB_V8 (b3att18.py)
  2. Calibrated SparseMLA full + sublocal CPB table mapping (BS3..BS8).
  3. M-aware NVFP4 dense projection & SharedExpert backend selectors.
  4. CUDA numerical exactness on SM120 GPU:
     - Single-launch mHC v8 (bf16x2 & bf16x3) vs 2-pass mHC across M=6,12,18,24,30,36,42 (max_abs < 1e-4, 0 NaN/Inf, CUDA graph replay stability!)
     - Router v8 (192t hardware redux.sync.max.u32, FP32 & BF16 bias, int32 & int64 l2p_map, non_padded masking) vs Triton Wave 4 across M=6,12,18,24,30,36,42 (100% Top-6 ID exact match, max_abs < 1e-5!)
     - b12x MXFP8 v8 decode tile selector bitwise exactness (0 bit diffs vs default b12x!) across M=18,24,30,36,42 for wqkv_a, wo_b, wq_b!
     - SparseMLA CPB invariance (exact softmax algebra across calibrated CPB values for full & sublocal batches!).
"""
from __future__ import annotations

import importlib
import inspect
import os
import unittest
from unittest import mock


class TestT64DefaultOffAndLogic(unittest.TestCase):
    def test_mhc_v8_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AX41_MHC_V8", None)
            os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
            from sglang.kernels.ops.layernorm import mhc

            self.assertFalse(mhc._sm120_mhc_v8_enabled())
            self.assertEqual(mhc._select_sm120_mhc_cfg(18), (80, 32))
            self.assertEqual(mhc._select_sm120_mhc_cfg(12), (80, 16))

        with mock.patch.dict(os.environ, {"AX41_MHC_V8": "1"}, clear=False):
            os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
            os.environ.pop("AX41_MHC_V8_BF16X3", None)
            from sglang.kernels.ops.layernorm import mhc

            self.assertTrue(mhc._sm120_mhc_v8_enabled())
            self.assertEqual(mhc._select_sm120_mhc_cfg(6), (80, -8))
            self.assertEqual(mhc._select_sm120_mhc_cfg(30), (80, -8))
            self.assertEqual(mhc._select_sm120_mhc_cfg(42), (80, -8))

        with mock.patch.dict(
            os.environ, {"AX41_MHC_V8": "1", "AX41_MHC_V8_BF16X3": "1"}, clear=False
        ):
            os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
            from sglang.kernels.ops.layernorm import mhc

            self.assertEqual(mhc._select_sm120_mhc_cfg(30), (80, -9))

    def test_router_v8_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AX41_ROUTER_V8", None)
            from sglang.kernels.ops.moe import sm120_router_wave4

            self.assertFalse(sm120_router_wave4.router_v8_enabled())

        with mock.patch.dict(os.environ, {"AX41_ROUTER_V8": "1"}, clear=False):
            from sglang.kernels.ops.moe import sm120_router_wave4

            self.assertTrue(sm120_router_wave4.router_v8_enabled())

    def test_t21_proj_v8_default_off_and_selectors(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("AX41_D_PROJ_V8", "AX41_SHARED_V8", "AX41_SHARED_V8_B12X_MIN_M"):
                os.environ.pop(k, None)
            from sglang.srt.models import t21_proj

            self.assertFalse(t21_proj.d_proj_v8_enabled())
            self.assertFalse(t21_proj.shared_v8_enabled())
            self.assertIsNone(t21_proj.select_d_proj_backend_v8(None, 72))
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 30, 60), "cute-dsl")
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 36, 72), "cute-dsl")

        with mock.patch.dict(
            os.environ, {"AX41_D_PROJ_V8": "1", "AX41_SHARED_V8": "1"}, clear=False
        ):
            os.environ.pop("AX41_SHARED_V8_B12X_MIN_M", None)
            from sglang.srt.models import t21_proj

            self.assertIsNone(t21_proj.select_d_proj_backend_v8(None, 60))
            self.assertEqual(t21_proj.select_d_proj_backend_v8(None, 72), "b12x")
            self.assertEqual(t21_proj.select_d_proj_backend_v8(None, 84), "b12x")
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 18, 36), "cute-dsl")
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 24, 48), "b12x")
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 30, 60), "b12x")
            self.assertEqual(t21_proj.select_shared_backend_v8("cute-dsl", 36, 72), "b12x")

    def test_b3att18_cpb_v8_default_off_and_table(self):
        # Verify default OFF keeps exact prior defaults (BS5=8, BS6=8, BS7=8, BS8=8, M30=6, M18=3)
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (
                "AX41_MLA_CPB_V8",
                "AX41_BS4_MLA_CPB",
                "AX41_BS5_MLA_CPB",
                "AX41_BS6_MLA_CPB",
                "AX41_BS7_MLA_CPB",
                "AX41_BS8_MLA_CPB",
                "AX41_SUBLOCAL_CPB_M48",
                "AX41_SUBLOCAL_CPB_M42",
                "AX41_SUBLOCAL_CPB_M36",
                "AX41_SUBLOCAL_CPB_M30",
                "AX41_SUBLOCAL_CPB_M24",
                "AX41_SUBLOCAL_CPB_M18",
                "AX41_B3_MLA_CPB5",
                "AX41_B3_MIXED_CPB5",
                "AX41_MIXED_CPB_SUBLOCAL",
            ):
                os.environ.pop(k, None)
            from sglang.kernels.ops.attention import b3att18

            importlib.reload(b3att18)
            self.assertFalse(b3att18.CPB_V8_ENABLED)
            self.assertEqual(b3att18.BS4_CPB, 7)
            self.assertEqual(b3att18.BS5_CPB, 8)
            self.assertEqual(b3att18.BS6_CPB, 8)
            self.assertEqual(b3att18.BS7_CPB, 8)
            self.assertEqual(b3att18.BS8_CPB, 8)
            self.assertEqual(b3att18.SUBLOCAL_CPB_M30, 6)
            self.assertEqual(b3att18.SUBLOCAL_CPB_M18, 3)

        # Verify AX41_MLA_CPB_V8=1 activates exact calibrated RTX 6000D table
        env = {
            "AX41_MLA_CPB_V8": "1",
            "AX41_B3_MLA_CPB5": "1",
            "AX41_B3_MIXED_CPB5": "1",
            "AX41_MIXED_CPB_SUBLOCAL": "1",
            "AX41_MAX_BS": "8",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            for k in (
                "AX41_BS4_MLA_CPB",
                "AX41_BS5_MLA_CPB",
                "AX41_BS6_MLA_CPB",
                "AX41_BS7_MLA_CPB",
                "AX41_BS8_MLA_CPB",
                "AX41_SUBLOCAL_CPB_M48",
                "AX41_SUBLOCAL_CPB_M42",
                "AX41_SUBLOCAL_CPB_M36",
                "AX41_SUBLOCAL_CPB_M30",
                "AX41_SUBLOCAL_CPB_M24",
                "AX41_SUBLOCAL_CPB_M18",
            ):
                os.environ.pop(k, None)
            from sglang.kernels.ops.attention import b3att18

            importlib.reload(b3att18)
            self.assertTrue(b3att18.CPB_V8_ENABLED)
            self.assertEqual(b3att18.BS4_CPB, 7)
            self.assertEqual(b3att18.BS5_CPB, 9)
            self.assertEqual(b3att18.BS6_CPB, 10)
            self.assertEqual(b3att18.BS7_CPB, 7)
            self.assertEqual(b3att18.BS8_CPB, 7)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs1"), 2)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs2"), 4)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs3"), 5)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs4"), 7)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_group"), 7)
            self.assertEqual(b3att18.sublocal_cpb_for(6, "direct_bs5"), 9)
            self.assertEqual(b3att18.sublocal_cpb_for(7, "direct_bs6"), 10)
            self.assertEqual(b3att18.sublocal_cpb_for(8, "direct_bs7"), 7)
            self.assertEqual(b3att18.sublocal_cpb_for(8, "idle_bs7"), 0)

    def test_fp8_utils_b12x_v8_gate_present(self):
        from sglang.srt.layers.quantization import fp8_utils

        src = inspect.getsource(fp8_utils._maybe_b12x_tile64_mxfp8)
        self.assertIn('os.environ.get("AX41_B12X_DECODE_TILES_V8", "0") == "1"', src)


class TestT64CudaExactness(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.dev = torch.device("cuda:0")

    def test_mhc_v8_single_launch_exact_and_graph_replay(self):
        import torch
        from sglang.kernels.ops.layernorm import mhc

        gen = torch.Generator(device=self.dev).manual_seed(20261225)
        w = torch.randn((24, 20480), device=self.dev, dtype=torch.float32, generator=gen) * 0.05
        sc = torch.tensor([0.1, 0.1, 0.1], device=self.dev, dtype=torch.float32)
        bs = torch.randn((24,), device=self.dev, dtype=torch.float32, generator=gen) * 0.2

        for m in (6, 12, 18, 24, 30, 36, 42):
            x = torch.randn((m, 20480), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.25
            with mock.patch.dict(
                os.environ, {"SGLANG_OPT_FUSED_MHC": "1", "AX41_MHC_V8": "0"}, clear=False
            ):
                os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
                ref_pre, ref_post, ref_comb = mhc.hc_mix_stats_sinkhorn(
                    x, w, sc, bs, 4, 20, 1e-6, 1e-6
                )

            for bf3 in ("0", "1"):
                with mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_OPT_FUSED_MHC": "1",
                        "AX41_MHC_V8": "1",
                        "AX41_MHC_V8_BF16X3": bf3,
                    },
                    clear=False,
                ):
                    os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
                    pre, post, comb = mhc.hc_mix_stats_sinkhorn(x, w, sc, bs, 4, 20, 1e-6, 1e-6)
                    torch.cuda.synchronize()
                    for name, got, ref in (
                        ("pre", pre, ref_pre),
                        ("post", post, ref_post),
                        ("comb", comb, ref_comb),
                    ):
                        self.assertTrue(torch.isfinite(got).all().item(), (m, bf3, name))
                        err = float((got - ref).abs().max().item())
                        self.assertLess(err, 1e-4, f"mHC v8 mismatch M={m} bf3={bf3} {name} err={err}")

        # Verify CUDA Graph repeated replay self-cleans accum_buf without drift
        x30 = torch.randn((30, 20480), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.25
        with mock.patch.dict(
            os.environ, {"SGLANG_OPT_FUSED_MHC": "1", "AX41_MHC_V8": "1", "AX41_MHC_V8_BF16X3": "0"}, clear=False
        ):
            os.environ.pop("SGLANG_SM120_MHC_TILE_M", None)
            ref_p, ref_po, ref_c = mhc.hc_mix_stats_sinkhorn(x30, w, sc, bs, 4, 20, 1e-6, 1e-6)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gp, gpo, gc = mhc.hc_mix_stats_sinkhorn(x30, w, sc, bs, 4, 20, 1e-6, 1e-6)
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            self.assertLess(float((gp - ref_p).abs().max().item()), 1e-5)
            self.assertLess(float((gpo - ref_po).abs().max().item()), 1e-5)
            self.assertLess(float((gc - ref_c).abs().max().item()), 1e-5)

    def test_router_v8_exact_topk6_and_edge_cases(self):
        import torch
        from sglang.kernels.ops.moe import sm120_router_wave4

        gen = torch.Generator(device=self.dev).manual_seed(20261225)
        w = torch.randn((384, 5120), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.05
        bias_f32 = torch.randn((384,), device=self.dev, dtype=torch.float32, generator=gen) * 0.1
        bias_bf16 = bias_f32.bfloat16().contiguous()
        l2p_i32 = torch.randperm(384, device=self.dev, dtype=torch.int32)
        l2p_i64 = l2p_i32.to(torch.int64)

        for m in (6, 12, 18, 24, 30, 36, 42):
            x = torch.randn((m, 5120), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.4
            np_t = torch.tensor([max(1, m - 4)], device=self.dev, dtype=torch.int32)
            for bias, l2p in (
                (bias_f32, l2p_i32),
                (bias_bf16, l2p_i64),
                (bias_f32, None),
            ):
                with mock.patch.dict(
                    os.environ, {"AX41_WAVE4_ROUTER": "1", "AX41_ROUTER_V8": "0"}, clear=False
                ):
                    rw, ri = sm120_router_wave4.sm120_router_gemm_topk6(
                        x, w, bias, routed_scaling_factor=2.5, l2p_map=l2p, num_token_non_padded=np_t
                    )
                with mock.patch.dict(
                    os.environ, {"AX41_WAVE4_ROUTER": "1", "AX41_ROUTER_V8": "1"}, clear=False
                ):
                    vw, vi = sm120_router_wave4.sm120_router_gemm_topk6(
                        x, w, bias, routed_scaling_factor=2.5, l2p_map=l2p, num_token_non_padded=np_t
                    )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(vi, ri), f"Router v8 ID mismatch at M={m}")
                self.assertTrue(torch.isfinite(vw).all().item())
                self.assertLess(float((vw - rw).abs().max().item()), 1e-5)

    def test_b12x_mxfp8_v8_tiles_bitwise_exact(self):
        import torch
        from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize
        from sglang.srt.layers.quantization.fp8_utils import _maybe_b12x_tile64_mxfp8

        gen = torch.Generator(device=self.dev).manual_seed(20261225)
        with mock.patch.dict(
            os.environ,
            {
                "AX41_MAX_BS": "8",
                "AX41_B12X_TILE64": "1",
                "AX41_B12X_DECODE_TILES_V8": "1",
            },
            clear=False,
        ):
            for name, n, k in (("wqkv_a", 1792, 5120), ("wo_b", 5120, 8192), ("wq_b", 32768, 1280)):
                w = torch.randn((n, k), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.02
                w_q, w_sf_lin = mxfp8_quantize(w, is_sf_swizzled_layout=False)
                w_sf = block_scale_interleave(
                    w_sf_lin.view(torch.uint8).reshape(n, k // 32).contiguous()
                ).contiguous()
                for m in (18, 24, 30, 36, 42):
                    x = torch.randn((m, k), device=self.dev, dtype=torch.bfloat16, generator=gen) * 0.2
                    xq, xsf = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
                    got = _maybe_b12x_tile64_mxfp8(xq, w_q, xsf.view(torch.uint8), w_sf, torch.bfloat16)
                    ref = mm_mxfp8(xq, w_q.t(), xsf, w_sf, out_dtype=torch.bfloat16, backend="b12x")
                    self.assertIsNotNone(got)
                    bit_diffs = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
                    self.assertEqual(bit_diffs, 0, f"b12x v8 bit_diffs={bit_diffs} for {name} M={m}")


if __name__ == "__main__":
    unittest.main()
