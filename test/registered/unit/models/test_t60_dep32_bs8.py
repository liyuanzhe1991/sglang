"""Unit tests for T60 DEP32 (4-node / 32-GPU) + MAX_BS=6..8 + EP32 gridcap/router/wo_a."""
from __future__ import annotations

import importlib
import os
import sys
import unittest
from types import SimpleNamespace

import torch


def _reload_with_env(mod_names: list[str], overrides: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        mods = []
        for name in mod_names:
            mod = importlib.import_module(name)
            mods.append(importlib.reload(mod))
        return mods
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_topology_rows(world: int, flags) -> list[tuple]:
    rows = []
    for r in range(world):
        host = f"hlj-gpu-{80 + r // 8:03d}"
        numa = (r % 8) // 4
        uid = f"uuid-{r:02d}"
        rows.append((r, host, numa, uid, flags))
    return rows


def _make_sync_info(counts: list[int], raw_votes: list[int]) -> SimpleNamespace:
    world = len(counts)
    tp0 = torch.zeros((world, 16), dtype=torch.int64)
    for r, v in enumerate(raw_votes):
        tp0[r, 13] = v
    return SimpleNamespace(
        num_dp_ranks=world,
        tp_size=1,
        cp_size=1,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        is_extend_in_batch=False,
        any_health_check=False,
        any_shutting_down=False,
        tp0_info_cpu=tp0,
        global_num_tokens=counts,
    )


class TestT60Dep32Bs8Cpu(unittest.TestCase):
    def test_default_off_zero_regression_ep16(self):
        [dplocal, b3att18] = _reload_with_env(
            ["sglang.srt.models.dplocal", "sglang.kernels.ops.attention.b3att18"],
            {
                "AX41_D_UNIFIED": "1",
                "AX41_DEP32_ENABLE": None,
                "AX41_MAX_BS": None,
                "AX41_BS4_ENABLE": "1",
                "AX41_BS5_ENABLE": "1",
                "AX41_B3_MLA_CPB5": "1",
                "AX41_B3_MIXED_CPB5": "1",
            },
        )
        self.assertFalse(dplocal.DEP32_ENABLE)
        self.assertEqual(dplocal.MAX_BS, 5)
        self.assertEqual(dplocal.SIZES, (1, 2, 3, 4, 5))
        self.assertEqual(dplocal.FULL_SIZES, (2, 3, 4, 5))
        self.assertEqual(dplocal.allowed_worlds(), (16,))
        self.assertTrue(dplocal.validate_topology(_make_topology_rows(16, dplocal.FLAGS)))
        self.assertFalse(dplocal.validate_topology(_make_topology_rows(32, dplocal.FLAGS)))
        self.assertEqual(b3att18.ALLOWED_SIZES, (3, 4, 5))
        self.assertEqual(b3att18.ALLOWED_ROWS, (18, 24, 30))
        self.assertEqual(b3att18.ALLOWED_WORLDS, (16,))

    def test_dep32_bs8_topology_plan_head_rows(self):
        [dplocal, b3att18] = _reload_with_env(
            ["sglang.srt.models.dplocal", "sglang.kernels.ops.attention.b3att18"],
            {
                "AX41_D_UNIFIED": "1",
                "AX41_DEP32_ENABLE": "1",
                "AX41_MAX_BS": "8",
                "AX41_B3_MLA_CPB5": "1",
                "AX41_B3_MIXED_CPB5": "1",
                "AX41_MIXED_CPB_SUBLOCAL": "1",
            },
        )
        self.assertTrue(dplocal.DEP32_ENABLE)
        self.assertEqual(dplocal.MAX_BS, 8)
        self.assertEqual(dplocal.SIZES, (1, 2, 3, 4, 5, 6, 7, 8))
        self.assertEqual(dplocal.FULL_SIZES, (2, 3, 4, 5, 6, 7, 8))
        self.assertEqual(dplocal.allowed_worlds(), (16, 32))
        self.assertTrue(dplocal.validate_topology(_make_topology_rows(16, dplocal.FLAGS)))
        self.assertTrue(dplocal.validate_topology(_make_topology_rows(32, dplocal.FLAGS)))

        # Reject broken NUMA group or duplicate UUID
        bad_rows = _make_topology_rows(32, dplocal.FLAGS)
        r0 = bad_rows[4]
        bad_rows[4] = (r0[0], r0[1], 0, r0[3], r0[4])  # wrong NUMA for rank 4
        self.assertFalse(dplocal.validate_topology(bad_rows))

        # Test head_rows for bs1..bs7 and group/empty
        for bs in range(1, 8):
            self.assertEqual(dplocal.head_rows(f"direct_bs{bs}", 48, "target"), 6 * bs)
            self.assertEqual(dplocal.head_rows(f"idle_bs{bs}", 48, "target"), 6 * bs)
            self.assertEqual(dplocal.head_rows(f"bs{bs}", 40, "draft"), 5 * bs)
        self.assertEqual(dplocal.head_rows("direct_group", 48, "target"), 48)
        self.assertEqual(dplocal.head_rows("empty", 40, "draft"), 0)

        # Test 32-rank full BS=7 plan + b3att18.choose
        counts_full = [7] * 32
        votes_full = [2 | b3att18.VOTE_BIT] * 32
        info_full = _make_sync_info(counts_full, votes_full)
        for r in (0, 7, 15, 23, 31):
            p = dplocal.plan(info_full, r)
            self.assertIsNotNone(p)
            self.assertTrue(p["full"])
            self.assertEqual(p["size"], 7)
            self.assertEqual(p["head"], 7)
            self.assertEqual(p["label"], "group")
            self.assertTrue(b3att18.choose(p, votes_full))

        # Test 32-rank mixed BS=6 plan (varying across 8 TP4 groups) + b3att18.choose_mixed + sublocal_cpb
        counts_mix = [6, 5, 4, 3] + [5, 5, 5, 5] + [4, 4, 4, 4] + [0, 0, 0, 0] + [6, 6, 6, 6] + [3, 2, 1, 0] + [5, 4, 3, 2] + [6, 5, 4, 3]
        votes_mix = [(2 | b3att18.VOTE_BIT) if c == 6 else (2 if c > 0 else 1) for c in counts_mix]
        info_mix = _make_sync_info(counts_mix, votes_mix)
        p0 = dplocal.plan(info_mix, 0)
        self.assertFalse(p0["full"])
        self.assertEqual(p0["size"], 6)
        self.assertEqual(p0["head"], 6)
        self.assertEqual(p0["label"], "group")
        self.assertTrue(b3att18.choose_mixed(p0, votes_mix, 0))
        p1 = dplocal.plan(info_mix, 1)
        self.assertFalse(b3att18.choose_mixed(p1, votes_mix, 1))
        p4 = dplocal.plan(info_mix, 4)
        self.assertEqual(p4["label"], "bs5")
        p12 = dplocal.plan(info_mix, 12)
        self.assertTrue(p12["skip"])
        self.assertEqual(p12["label"], "empty")

        self.assertEqual(b3att18.ALLOWED_SIZES, (3, 4, 5, 6, 7, 8))
        self.assertEqual(b3att18.ALLOWED_ROWS, (18, 24, 30, 36, 42, 48))
        self.assertEqual(b3att18.sublocal_cpb_for(6, "direct_bs5"), b3att18.SUBLOCAL_CPB_M36)
        self.assertEqual(b3att18.sublocal_cpb_for(6, "direct_bs4"), b3att18.SUBLOCAL_CPB_M30)
        self.assertEqual(b3att18.sublocal_cpb_for(7, "direct_bs6"), b3att18.SUBLOCAL_CPB_M42)
        self.assertEqual(b3att18.sublocal_cpb_for(8, "direct_bs7"), b3att18.SUBLOCAL_CPB_M48)
        self.assertEqual(b3att18.sublocal_cpb_for(7, "idle_group"), 0)

    def test_u375_grid_for_bs2_to_bs8(self):
        [dplocal, head_tp4] = _reload_with_env(
            ["sglang.srt.models.dplocal", "sglang.srt.models.head_tp4"],
            {
                "AX41_D_UNIFIED": "1",
                "AX41_DEP32_ENABLE": "1",
                "AX41_MAX_BS": "7",
                "AX41_HEAD_TP4": "1",
            },
        )
        head_tp4._u375_grid = 304
        head_tp4._u375_grid_b3 = 304
        head_tp4._u375_grid_draft = 300
        head_tp4._early_shared_enabled = True
        for rows in (12, 18, 24, 30, 36, 42):
            self.assertEqual(head_tp4.u375_grid_for("target", rows, "single_swa256_32k", mixed=False), (304, True))
            self.assertEqual(head_tp4.u375_grid_for("target", rows, "direct_group", mixed=True), (304, True))
            self.assertEqual(head_tp4.u375_grid_for("target", rows, "idle_group", mixed=True), (304, False))
        for rows in (10, 15, 20, 25, 30, 35):
            self.assertEqual(head_tp4.u375_grid_for("draft", rows, "head_single", mixed=False), (300, True))

    def test_eplb_fair_same_node_dispatch_no_pileup(self):
        import json
        from collections import Counter
        from pathlib import Path
        from sglang.srt.eplb import expert_location as el

        p = Path("/tmp/dsv41f_runs/t60_dep32_phase2/ep32_eplb_rep32_true_logical.json")
        if not p.is_file():
            p = Path("/data/lyz/dsv41f_t60_p2/bundle/ep32_eplb_rep32_true_logical.json")
        if not p.is_file():
            self.skipTest("ep32_eplb_rep32_true_logical.json not present")
        p2l = json.loads(p.read_text())["physical_to_logical_map"]
        # L28 hot_e=315 has 11 copies across 4 hosts: {0:3, 1:3, 2:3, 3:2}
        slots = [phys for phys, log_e in enumerate(p2l[28]) if log_e == 315]
        self.assertEqual(len(slots), 11)

        saved = os.environ.get("AX41_EPLB_FAIR_DISPATCH")
        try:
            os.environ["AX41_EPLB_FAIR_DISPATCH"] = "1"
            picks = [
                el._find_nearest_expert(
                    candidate_physical_expert_ids=slots,
                    num_local_gpu_physical_experts=13,
                    moe_ep_rank=r,
                    num_gpus_per_node=8,
                    num_local_node_physical_experts=104,
                    rotate_seed=28 * 131 + 315,
                )
                for r in range(32)
            ]
            self.assertTrue(all(x in slots for x in picks))
            counts = Counter(picks)
            vals = sorted(counts.values())
            # 3 hosts with 3 replicas -> [3,3,2] each; 1 host with 2 replicas -> [4,4]
            self.assertEqual(vals, [2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4])
            # Also verify _nearest_expert_dispatch produces identical fair spread
            cands = torch.tensor(slots, dtype=torch.int64).view(1, 1, -1)
            nval = torch.tensor([[len(slots)]], dtype=torch.int64)
            mat = el._nearest_expert_dispatch(
                cands,
                nval,
                ep_size=32,
                num_local_gpu_physical_experts=13,
                num_gpus_per_node=8,
                num_local_node_physical_experts=104,
            )
            vec_counts = Counter(mat[0, 0].tolist())
            self.assertEqual(sorted(vec_counts.values()), [2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4])
        finally:
            if saved is None:
                os.environ.pop("AX41_EPLB_FAIR_DISPATCH", None)
            else:
                os.environ["AX41_EPLB_FAIR_DISPATCH"] = saved


class TestT60Dep32Bs8Gpu(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sm120_router_wave4_m36_42_48(self):
        from sglang.kernels.ops.moe.sm120_router_wave4 import sm120_router_gemm_topk6

        device = torch.device("cuda:0")
        gen = torch.Generator(device=device).manual_seed(20261224)
        w = torch.randn((384, 5120), device=device, dtype=torch.bfloat16, generator=gen) * 0.02
        bias = torch.randn((384,), device=device, dtype=torch.float32, generator=gen) * 0.1
        l2p = torch.randint(0, 416, (384,), device=device, dtype=torch.int32, generator=gen)
        scale = 2.5

        for m in (30, 36, 42, 48):
            x = torch.randn((m, 5120), device=device, dtype=torch.bfloat16, generator=gen)
            non_pad = torch.tensor(m - 3, dtype=torch.int32, device=device)
            got_w, got_i = sm120_router_gemm_topk6(
                x, w, bias, routed_scaling_factor=scale, l2p_map=l2p, num_token_non_padded=non_pad
            )
            # PyTorch FP32 reference
            logits = torch.matmul(x.float(), w.float().t())
            sp = torch.where(logits > 20.0, logits, torch.log1p(torch.exp(logits)))
            act = torch.sqrt(sp)
            biased = act + bias[None, :]
            _, ref_idx = torch.topk(biased, k=6, dim=-1, largest=True, sorted=True)
            ref_val = torch.gather(act, 1, ref_idx)
            ref_w = ref_val / (ref_val.sum(dim=-1, keepdim=True) + 1e-20) * scale
            ref_p = l2p[ref_idx].to(torch.int32)
            # Check valid rows [0 : m-3]
            valid = m - 3
            cos = torch.nn.functional.cosine_similarity(
                got_w[:valid].flatten(), ref_w[:valid].flatten(), dim=0
            ).item()
            exact_rate = (got_i[:valid] == ref_p[:valid]).float().mean().item()
            self.assertGreater(cos, 0.9999, f"m={m} cos={cos}")
            self.assertGreaterEqual(exact_rate, 0.99, f"m={m} exact_rate={exact_rate}")
            # Check padded rows [m-3 : m]
            self.assertTrue(torch.all(got_i[valid:] == -1).item())
            self.assertTrue(torch.all(got_w[valid:] == 0.0).item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_wo_a_w8a16_m36_42_48(self):
        from sglang.kernels.ops.gemm.dsv4_wo_a import (
            pack_lossless_fp8_wo_a,
            wo_a_w8a16_small_batch,
        )

        device = torch.device("cuda:0")
        gen = torch.Generator(device=device).manual_seed(20261225)
        g = 8
        # Build exact FP8-e4m3 + UE8M0-32x32 originated BF16 weight matching real checkpoint
        w_raw = torch.randn((g, 1024, 4096), device=device, dtype=torch.bfloat16, generator=gen) * 0.02
        w_fp8 = w_raw.to(torch.float8_e4m3fn)
        w = w_fp8.to(torch.bfloat16).contiguous()
        pack = pack_lossless_fp8_wo_a(w)
        self.assertIsNotNone(pack)
        for m in (30, 36, 42, 48):
            x = torch.randn((m, g, 4096), device=device, dtype=torch.bfloat16, generator=gen)
            got = wo_a_w8a16_small_batch(x, *pack, fuse_mxfp8=False)
            ref = torch.einsum("mgd,grd->mgr", x.float(), w.float()).to(torch.bfloat16)
            cos = torch.nn.functional.cosine_similarity(
                got.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.998, f"wo_a m={m} cos={cos}")
            self.assertTrue(torch.isfinite(got).all().item())
            # Also verify fuse_mxfp8=True runs without error
            q_out, sf_out = wo_a_w8a16_small_batch(x, *pack, fuse_mxfp8=True)
            self.assertEqual(q_out.shape, (m, g * 1024))
            self.assertTrue(sf_out.numel() > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
