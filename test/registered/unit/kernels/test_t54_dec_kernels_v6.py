"""Unit tests for T54 v6 Decode GPU Kernel Deep Compression levers (all opt-in env-gated, default OFF)."""

import importlib
import os
import sys
import unittest
from unittest import mock


class TestT54DefaultOffAndEnvGates(unittest.TestCase):
    def test_b3att18_sublocal_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (
                "AX41_B3_MLA_CPB5",
                "AX41_B3_MIXED_CPB5",
                "AX41_MIXED_CPB_SUBLOCAL",
            ):
                os.environ.pop(k, None)
            from sglang.kernels.ops.attention import b3att18

            importlib.reload(b3att18)
            self.assertFalse(b3att18.MIXED_SUBLOCAL)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_group"), 0)
            self.assertEqual(b3att18.sublocal_cpb_for(4, "direct_bs3"), 0)
            self.assertEqual(b3att18.sublocal_cpb_for(3, "direct_bs2"), 0)

    def test_b3att18_sublocal_enabled_mapping(self):
        env = {
            "AX41_B3_MLA_CPB5": "1",
            "AX41_B3_MIXED_CPB5": "1",
            "AX41_BS5_ENABLE": "1",
            "AX41_MIXED_CPB_SUBLOCAL": "1",
            "AX41_SUBLOCAL_CPB_M30": "6",
            "AX41_SUBLOCAL_CPB_M24": "5",
            "AX41_SUBLOCAL_CPB_M18": "3",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            from sglang.kernels.ops.attention import b3att18

            importlib.reload(b3att18)
            self.assertTrue(b3att18.MIXED_SUBLOCAL)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_group"), 6)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs4"), 6)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "direct_bs3"), 5)
            self.assertEqual(b3att18.sublocal_cpb_for(5, "idle_group"), 0)
            self.assertEqual(b3att18.sublocal_cpb_for(4, "direct_group"), 5)
            self.assertEqual(b3att18.sublocal_cpb_for(4, "direct_bs3"), 5)
            self.assertEqual(b3att18.sublocal_cpb_for(4, "idle_bs3"), 0)
            self.assertEqual(b3att18.sublocal_cpb_for(3, "direct_group"), 3)
            self.assertEqual(b3att18.sublocal_cpb_for(3, "direct_bs2"), 3)
            self.assertEqual(b3att18.sublocal_cpb_for(3, "idle_empty"), 0)

    def test_t21_proj_shared_f3_clamp_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AX41_SHARED_F3_CLAMP", None)
            from sglang.srt.models import t21_proj

            self.assertFalse(t21_proj.shared_f3_clamp_enabled())
        with mock.patch.dict(os.environ, {"AX41_SHARED_F3_CLAMP": "1"}, clear=False):
            from sglang.srt.models import t21_proj

            self.assertTrue(t21_proj.shared_f3_clamp_enabled())

    def test_dplocal_flags_include_t54_gates(self):
        env = {
            "AX41_MHC_BF16_MMA": "1",
            "AX41_MIXED_CPB_SUBLOCAL": "1",
            "AX41_B12X_DECODE_TILES_V6": "1",
            "AX41_SHARED_F3_CLAMP": "1",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            from sglang.srt.models import dplocal

            importlib.reload(dplocal)
            self.assertEqual(dplocal.FLAGS[-4:], ("1", "1", "1", "1"))

    def test_mhc_bf16_parts_f32_cache(self):
        import torch
        from sglang.kernels.ops.layernorm import mhc

        w = torch.randn((24, 64), dtype=torch.float32)
        h, mid, lo = mhc.split_bf16_hc_weight(w)
        cached = mhc._BF16_PARTS_TO_F32_CACHE.get(
            (h.data_ptr(), mid.data_ptr(), lo.data_ptr())
        )
        self.assertIs(cached, w)

    def test_b12x_decode_tiles_v6_default_off_and_override(self):
        from sglang.srt.layers.quantization import fp8_utils

        # Verify source contains opt-in gate default OFF ("0") and exact expected tiles
        import inspect

        src = inspect.getsource(fp8_utils._maybe_b12x_tile64_mxfp8)
        self.assertIn('os.environ.get("AX41_B12X_DECODE_TILES_V6", "0") == "1"', src)
        self.assertIn("(16, 128) if m <= 16 else (32, 128)", src)
        self.assertIn("(16, 64) if m <= 16 else (32, 64)", src)

    def test_shared_f3_clamp_bitwise_exact_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from sglang.srt.models import t21_proj
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

        lib = t21_proj._load_lib()
        if not getattr(t21_proj, "_lib_has_shared_clamp", False):
            self.skipTest("proj_flex.so without proj_fused_shared_resmx_swiglu_clamp_pack_2304")

        dev = torch.device("cuda:0")
        g = torch.Generator(device="cpu").manual_seed(20261224)
        mul = torch.tensor([1.0], device=dev, dtype=torch.float32)
        for m in (6, 12, 18, 24, 30):
            # Include large values (>10.0 and <-10.0) so clamp is actively exercised
            y_2m = (torch.randn((2 * m, 4608), generator=g, dtype=torch.float32) * 8.0).to(
                device=dev, dtype=torch.bfloat16
            ).contiguous()
            # Reference path: resmx_add -> silu_and_mul_clamp(10.0) -> proj_pack_flex(mode=3)
            y_ref_add = (y_2m[:m] + y_2m[m:]).contiguous()
            act_ref = torch.empty((m, 2304), device=dev, dtype=torch.bfloat16)
            silu_and_mul_clamp(y_ref_add, act_ref, 10.0)
            pad_m = ((2 * m + 127) // 128) * 128
            pay_ref = torch.empty((2 * m, 2304 // 2), device=dev, dtype=torch.uint8)
            sf_ref = torch.zeros((pad_m, 2304 // 16), device=dev, dtype=torch.uint8)
            rc = lib.proj_pack_flex(
                act_ref.data_ptr(), mul.data_ptr(), pay_ref.data_ptr(), sf_ref.data_ptr(),
                m, 2304, 3, torch.cuda.current_stream(dev).cuda_stream,
            )
            self.assertEqual(rc, 0)

            pay_fused = torch.empty_like(pay_ref)
            sf_fused = torch.zeros_like(sf_ref)
            rc2 = lib.proj_fused_shared_resmx_swiglu_clamp_pack_2304(
                y_2m.data_ptr(), mul.data_ptr(), pay_fused.data_ptr(), sf_fused.data_ptr(),
                m, 10.0, torch.cuda.current_stream(dev).cuda_stream,
            )
            self.assertEqual(rc2, 0)
            torch.cuda.synchronize(dev)
            self.assertTrue(torch.equal(pay_ref, pay_fused), f"payload mismatch at M={m}")
            self.assertTrue(torch.equal(sf_ref, sf_fused), f"scale mismatch at M={m}")


if __name__ == "__main__":
    unittest.main()
