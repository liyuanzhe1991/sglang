"""Unit tests for T52 v6 100% lossless SM120 Prefill optimizations."""

import os
import unittest
from unittest import mock

import torch


def _is_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) == (12, 0)


class TestT52PrefillV6(unittest.TestCase):
    def test_default_off_flags(self):
        from sglang.kernels.ops.gemm.dsv4_wo_a_prefill_mxfp8 import (
            prefill_sm120_wo_a_fused_invrope_enabled,
            prefill_sm120_wo_a_mxfp8_enabled,
        )
        from sglang.srt.layers.engram import Engram

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "SGLANG_PREFILL_CP_ENGRAM_ASYNC",
                "SGLANG_PREFILL_SM120_EP4_CUTLASS_TACTIC",
                "SGLANG_PREFILL_OPT_SM120_WOA_MXFP8",
                "SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE",
                "SGLANG_PREFILL_CP_REPLICATE_EMBED",
            )
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(Engram.cp_engram_async_enabled())
            self.assertFalse(prefill_sm120_wo_a_mxfp8_enabled())
            self.assertFalse(prefill_sm120_wo_a_fused_invrope_enabled())

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_PREFILL_CP_ENGRAM_ASYNC": "1",
                "SGLANG_PREFILL_OPT_SM120_WOA_MXFP8": "1",
                "SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE": "1",
            },
            clear=False,
        ):
            self.assertTrue(Engram.cp_engram_async_enabled())
            self.assertTrue(prefill_sm120_wo_a_fused_invrope_enabled())

        # Fused inv_rope must stay OFF if WOA MXFP8 itself is OFF.
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_PREFILL_OPT_SM120_WOA_MXFP8": "0",
                "SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE": "1",
            },
            clear=False,
        ):
            self.assertFalse(prefill_sm120_wo_a_fused_invrope_enabled())

    @unittest.skipUnless(_is_sm120(), "Requires SM120 GPU")
    def test_wo_a_fused_invrope_bit_exact(self):
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace
        from sglang.kernels.ops.gemm.dsv4_wo_a_prefill_mxfp8 import (
            _fused_invrope_transpose_mxfp8_quant_kernel,
            _transpose_mxfp8_quant_kernel,
            can_run_prefill_mxfp8_wo_a_fused_invrope,
            pack_prefill_mxfp8_wo_a,
            run_prefill_mxfp8_wo_a,
        )

        G, R, D = 8, 1024, 4096
        torch.manual_seed(2026)
        wo_a = torch.randn((G, R, D), dtype=torch.bfloat16, device="cuda:0") * 0.05
        pack = pack_prefill_mxfp8_wo_a(wo_a)
        self.assertIsNotNone(pack)

        angles = torch.randn((16384, 32), device="cuda:0", dtype=torch.float32)
        freqs_cis = torch.complex(torch.cos(angles), torch.sin(angles)).contiguous()
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_PREFILL_OPT_SM120_WOA_MXFP8": "1",
                "SGLANG_PREFILL_OPT_SM120_WOA_FUSED_INVROPE": "1",
            },
            clear=False,
        ):
            # Below min_tokens=384 must return False
            o_small = torch.randn((128, 64, 512), dtype=torch.bfloat16, device="cuda:0")
            pos_small = torch.arange(128, device="cuda:0", dtype=torch.int32)
            self.assertFalse(
                can_run_prefill_mxfp8_wo_a_fused_invrope(
                    o_small, G, pack, 64, freqs_cis, pos_small
                )
            )

            for T in (500, 1536, 4096, 4100):
                o_orig = (
                    torch.randn((T, 64, 512), dtype=torch.bfloat16, device="cuda:0")
                    * 0.2
                )
                positions = torch.randint(
                    0, 8192, (T,), device="cuda:0", dtype=torch.int64
                )
                self.assertTrue(
                    can_run_prefill_mxfp8_wo_a_fused_invrope(
                        o_orig, G, pack, 64, freqs_cis, positions
                    )
                )

                # Reference separate path
                o_ref = o_orig.clone()
                fused_rope_inplace(
                    o_ref[..., -64:],
                    None,
                    freqs_cis,
                    positions=positions,
                    inverse=True,
                )
                T_pad = ((T + 127) // 128) * 128
                q_ref = torch.empty(
                    (G, T_pad, D), dtype=torch.float8_e4m3fn, device="cuda:0"
                )
                sf_ref = torch.empty(
                    (G * (T_pad // 128) * (D // 128) * 512,),
                    dtype=torch.uint8,
                    device="cuda:0",
                )
                grid = (T_pad, D // (128 * 8), G)
                o_ref_3d = o_ref.view(T, G, D)
                _transpose_mxfp8_quant_kernel[grid](
                    o_ref_3d,
                    q_ref,
                    sf_ref,
                    T,
                    T_pad,
                    o_ref_3d.stride(0),
                    o_ref_3d.stride(1),
                    G=G,
                    D=D,
                    K_TILES=8,
                    num_warps=2,
                )

                # Fused path
                o_in_3d = o_orig.view(T, G, D)
                q_fus = torch.empty_like(q_ref)
                sf_fus = torch.empty_like(sf_ref)
                _fused_invrope_transpose_mxfp8_quant_kernel[grid](
                    o_in_3d,
                    freqs_real,
                    positions,
                    q_fus,
                    sf_fus,
                    T,
                    T_pad,
                    o_in_3d.stride(0),
                    o_in_3d.stride(1),
                    freqs_real.stride(0),
                    G=G,
                    D=D,
                    K_TILES=8,
                    num_warps=2,
                )
                torch.cuda.synchronize()
                self.assertEqual(
                    int((q_ref.view(torch.uint8) != q_fus.view(torch.uint8)).sum()),
                    0,
                    f"FP8 quantized output mismatch at T={T}",
                )
                self.assertEqual(
                    int((sf_ref != sf_fus).sum()),
                    0,
                    f"UE8M0 scale mismatch at T={T}",
                )

                # Full GEMM end-to-end equivalence
                y_ref = run_prefill_mxfp8_wo_a(o_ref_3d, pack)
                y_fus = run_prefill_mxfp8_wo_a(
                    o_in_3d, pack, freqs_cis=freqs_cis, positions=positions
                )
                self.assertIsNotNone(y_ref)
                self.assertIsNotNone(y_fus)
                self.assertEqual(
                    float((y_ref.float() - y_fus.float()).abs().max()),
                    0.0,
                    f"Full wo_a GEMM mismatch at T={T}",
                )


if __name__ == "__main__":
    unittest.main()
