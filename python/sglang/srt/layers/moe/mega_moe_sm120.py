# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SM120 (RTX PRO 6000 / 6000D) Mega-MoE for the decode of NVFP4 MoE models (GLM-5.3-Flash).

With SGLANG_SM120_MEGA_MOE=1 on top of attention DP + MoE EP over FlashInfer RDMA and the FlashInfer CUTLASS NVFP4
runner (--moe-a2a-backend flashinfer_rdma --moe-runner-backend flashinfer_cutlass --quantization modelopt_fp4), the
routed experts of a decode / verify round (no rank extending, every rank at most
SGLANG_SM120_MEGA_MOE_MAX_TOKENS_PER_RANK rows, default --flashinfer-rdma-max-tokens-per-rank) run
`fp4_mega_moe_sm120` (megamoe_basedondeepgemm, format 'nvfp4'): one persistent kernel per rank that quantizes this
rank's rows, pushes them to the experts' ranks (PCIe P2P, or NCCL GIN for the pairs SGLANG_SM120_MEGA_MOE_TRANSPORT
sends over the NIC), runs FC1 + SwiGLU + FC2 there and combines the weighted partials back here. It replaces the
RDMA dispatch -> CUTLASS -> combine of those rounds and returns the same value (sum of top-k weight x expert output;
the routed scaling and the shared expert stay with the caller). Prefill and mixed rounds keep the configured path.

One copy of the weights: at load the layer's FlashInfer NVFP4 weights and swizzled block scales are permuted in place
into the kernel's layout (the same bytes); a call on the configured path rebuilds that layer's FlashInfer layout into
one shared scratch (`sm120_row_major_weights`, ~0.9 ms per layer at GLM-5.3's EP8 shape), so the token capacity must
cover every decode CUDA graph bucket (rows = requests per rank x verify tokens).

SGLANG_SM120_MEGA_MOE_SHARED_FP4=1 (changes numerics; evaluate accuracy): the kernel also runs the layer's shared
expert, from an NVFP4 copy made at load (per-tensor global scale, E4M3 scale per 16 weights; the BF16 weights stay for
the configured path), on this rank's rows: it no longer runs beside the kernel. Its FC1 input takes the routed experts'
quantization of the hidden states; its FC2 input scale is the routed experts' unless
SGLANG_SM120_MEGA_MOE_SHARED_FP4_A2 gives one. Needs the shared intermediate size to equal the routed experts'.

The kernel modules are loaded by path from SGLANG_SM120_MEGA_MOE_DIR (the `kernel/` directory of a
megamoe_basedondeepgemm checkout with sm120_fp4_relayout_nvfp4.py); the torch extension builds on first use for
sm_120a into DG_SM120_MEGA_MOE_BUILD_DIR.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import sys
import weakref

import torch

logger = logging.getLogger(__name__)

_FMT = "nvfp4"
_MODS: dict = {}
_STATE: dict = {}  # "buffer": Sm120Fp4MegaMoeBuffer, "key": its geometry, "scratch": FlashInfer-layout tensors
_LOGGED: set = set()
_SHARED_MLPS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()  # FusedMoE -> its layer's shared expert MLP


def sm120_mega_moe_enabled() -> bool:
    return os.environ.get("SGLANG_SM120_MEGA_MOE", "0") == "1"


def _shared_fp4_enabled() -> bool:
    return sm120_mega_moe_enabled() and os.environ.get("SGLANG_SM120_MEGA_MOE_SHARED_FP4", "0") == "1"


def register_sm120_shared_expert(experts, shared_mlp) -> None:
    """At model construction: the shared expert MLP of the MoE layer whose routed experts are `experts`."""
    if _shared_fp4_enabled() and experts is not None and shared_mlp is not None:
        _SHARED_MLPS[experts] = shared_mlp


def sm120_mega_moe_shared_in_kernel(experts) -> bool:
    """The kernel runs this layer's shared expert (SGLANG_SM120_MEGA_MOE_SHARED_FP4)."""
    return getattr(experts, "mega_sm120_shared", None) is not None


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quantize_nvfp4(w: torch.Tensor):
    """[N, K] weight -> (E2M1 bytes [N, K/2], low nibble first; E4M3 scale bytes [N, K/16]; per-tensor global scale):
    scale = E4M3(block amax / 6 / g), g = amax / (6 * 448), values rounded to the nearest E2M1 (ties to even)."""
    w = w.float()
    n, k = w.shape
    g = float(w.abs().max().clamp_min(1e-12)) / (6 * 448)
    blk = w.view(n, k // 16, 16)
    sf = (blk.abs().amax(-1, keepdim=True) / 6 / g).clamp(max=448).to(torch.float8_e4m3fn)
    sfd = sf.float() * g
    v = torch.where(sfd > 0, blk / sfd.clamp_min(1e-30), torch.zeros_like(blk)).clamp(-6, 6)
    a = v.abs()
    q = torch.where(a < 2, torch.round(a * 2) / 2, torch.where(a < 4, torch.round(a), torch.round(a / 2) * 2))
    table = torch.tensor(_E2M1, device=w.device)
    codes = torch.searchsorted(table, q.contiguous()).to(torch.uint8) | ((v < 0) & (q > 0)).to(torch.uint8) << 3
    codes = codes.view(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, sf.view(torch.uint8).view(n, k // 16).contiguous(), g


def _prepare_shared(layer, fp4, a2: float):
    """The kernel-layout NVFP4 copy of the layer's shared expert: ((w13, sf13), (w2, sf2)) and its 3 global scales."""
    mlp = _SHARED_MLPS.get(layer)
    if mlp is None:
        return None, None
    w13, w2 = mlp.gate_up_proj.weight.data, mlp.down_proj.weight.data  # [2 I, H] gate rows first, [H, I]
    hidden, inter = layer.hidden_size, layer.intermediate_size_per_partition
    if w13.dtype != torch.bfloat16 or tuple(w13.shape) != (2 * inter, hidden) or tuple(w2.shape) != (hidden, inter):
        raise ValueError(
            f"SGLANG_SM120_MEGA_MOE_SHARED_FP4 needs a BF16 shared expert of the routed experts' shape: gate_up "
            f"{tuple(w13.shape)} {w13.dtype}, down {tuple(w2.shape)}, routed (2 x {inter}, {hidden})"
        )
    q13, s13, g13 = _quantize_nvfp4(w13)
    q2, s2, g2 = _quantize_nvfp4(w2)
    l1, l2 = fp4.transform_fp4_weights_for_mega_moe_sm120((q13[None], s13[None]), (q2[None], s2[None]), _FMT)
    a2s = float(os.environ.get("SGLANG_SM120_MEGA_MOE_SHARED_FP4_A2", a2))
    return (l1, l2), (g13, g2, a2s)


def sm120_mega_moe_shared_overlap() -> bool:
    """SGLANG_SM120_MEGA_MOE_SHARED_OVERLAP=1: on kernel rounds the shared experts keep running on the alt stream,
    alongside the kernel (default: before it, on the current stream; the kernel holds every SM)."""
    return os.environ.get("SGLANG_SM120_MEGA_MOE_SHARED_OVERLAP", "0") == "1"


def _module(name: str):
    if name not in _MODS:
        # The kernel's spin waits time out after 30 s by default, and a timed-out rank stays out of step with its peers
        # for every later call. Ranks of an engine can start a round minutes apart (one rank JIT-compiling, an
        # autotune pass), so build with a limit beyond any such skew; SGLang's watchdog still catches a real hang.
        os.environ.setdefault("DG_SM120_MEGA_MOE_SPIN_S", "900")
        if "sm120_fp4" not in _MODS and name != "sm120_fp4":
            _module("sm120_fp4")  # the relayout module finds it in sys.modules
        root = os.environ.get("SGLANG_SM120_MEGA_MOE_DIR", "/work/megamoe/kernel")
        path = os.path.join(root, "deep_gemm", "mega", f"{name}.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # its dataclasses look their module up there
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    return _MODS[name]


def _capacity(experts) -> int:
    env = os.environ.get("SGLANG_SM120_MEGA_MOE_MAX_TOKENS_PER_RANK")
    if env:
        return int(env)
    cap = getattr(getattr(experts, "dispatcher", None), "capacity", None)
    if not cap:
        raise ValueError(
            "SM120 MegaMoE: set SGLANG_SM120_MEGA_MOE_MAX_TOKENS_PER_RANK or use --moe-a2a-backend flashinfer_rdma "
            "(its --flashinfer-rdma-max-tokens-per-rank is the default)"
        )
    return int(cap)


def _clamp(experts):
    cfg = experts.moe_runner_config
    return cfg.gemm1_clamp_limit or cfg.swiglu_limit


def _supported(layer) -> str:
    from sglang.srt.layers.moe import get_moe_a2a_backend

    cfg = layer.moe_runner_config
    if not get_moe_a2a_backend().is_flashinfer_rdma():
        return "needs --moe-a2a-backend flashinfer_rdma"
    if not (cfg.is_gated and cfg.activation == "silu") or cfg.gemm1_alpha is not None:
        return f"needs a SwiGLU MoE (activation {cfg.activation}, gated {cfg.is_gated}, alpha {cfg.gemm1_alpha})"
    if cfg.apply_router_weight_on_input or getattr(cfg, "num_fused_shared_experts", 0):
        return "needs routed experts only, weighted after the experts"
    if layer.num_experts != layer.num_local_experts * cfg.moe_ep_size or cfg.moe_tp_size != 1:
        return "needs pure EP (every rank holds whole experts)"
    if layer.w13_input_scale_quant.numel() != 1 or layer.w2_input_scale_quant.numel() != 1:
        return "needs per-tensor NVFP4 input scales"
    return ""


def maybe_prepare_sm120_mega_moe(layer) -> None:
    """At load, after FlashInfer CUTLASS's NVFP4 processing of `layer` (a FusedMoE): kernel global scales, weights and
    block scales permuted in place into the kernel layout, the process' buffer (collective) and fallback scratch."""
    if not sm120_mega_moe_enabled():
        return
    reason = _supported(layer)
    if reason:
        if "unsupported" not in _LOGGED:
            _LOGGED.add("unsupported")
            logger.warning("SM120 MegaMoE disabled for this model: %s", reason)
        return
    fp4, rl = _module("sm120_fp4"), _module("sm120_fp4_relayout_nvfp4")
    w13, s13 = layer.w13_weight.data, layer.w13_blockscale_swizzled.data
    w2, s2 = layer.w2_weight.data, layer.w2_blockscale_swizzled.data
    rl.check_shapes(w13, s13, w2, s2)
    # dequant factors as CUTLASS uses them: g1 = fc1 input scale x W13 weight_scale_2 (per expert), g2 likewise
    a1 = float((1.0 / layer.w13_input_scale_quant.float()).reshape(-1)[0])
    a2 = float((1.0 / layer.w2_input_scale_quant.float()).reshape(-1)[0])
    ws13 = layer.w13_weight_scale_2.float().reshape(layer.num_local_experts, -1)[:, 0]
    ws2 = layer.w2_weight_scale_2.float().reshape(layer.num_local_experts, -1)[:, 0]
    shared, shared_scales = _prepare_shared(layer, fp4, a2) if _shared_fp4_enabled() else (None, None)
    layer.mega_sm120_shared = shared
    layer.mega_sm120_gscale = fp4.nvfp4_global_scales(a1, a2, ws13.contiguous(), ws2.contiguous(), shared=shared_scales)
    rl.to_packed_(w13, s13, w2, s2)
    layer.mega_sm120_packed = True
    key = (layer.num_experts, layer.moe_runner_config.top_k, layer.hidden_size,
           layer.intermediate_size_per_partition, _capacity(layer), shared is not None)
    if "buffer" not in _STATE:
        from sglang.srt.runtime_context import get_parallel

        transport = os.environ.get("SGLANG_SM120_MEGA_MOE_TRANSPORT", "p2p")
        group = get_parallel().tp_group.device_group  # the RDMA dispatcher's EP group
        _STATE["buffer"] = fp4.Sm120Fp4MegaMoeBuffer(group, _FMT, key[0], key[4], key[1], key[2], key[3], transport,
                                                     shared_expert=key[5])
        _STATE["key"] = key
        _STATE["scratch"] = [torch.empty_like(t) for t in (w13, s13, w2, s2)]
        buf = _STATE["buffer"]
        if buf.rank == 0:
            logger.info(
                "SM120 MegaMoE: EP%d, %d experts / top-%d, H %d, I %d, %d rows per rank, transport %s%s%s; "
                "fallback scratch %.0f MB",
                buf.world, key[0], key[1], key[2], key[3], key[4], transport,
                "; shared expert in the kernel (NVFP4, FC2 input scale %.3g)" % shared_scales[2] if key[5] else "",
                "" if buf.transport == "p2p" else f" (NIC to ranks {[w for w in range(buf.world) if buf.gin_mask >> w & 1]} of rank 0)",
                sum(t.numel() * t.element_size() for t in _STATE["scratch"]) / 2**20,
            )
    elif _STATE["key"] != key:
        raise ValueError(f"SM120 MegaMoE: one MoE geometry per process, {_STATE['key']} then {key}")
    torch.cuda.empty_cache()


def use_sm120_mega_moe(experts, hidden_states: torch.Tensor) -> bool:
    """Rank-uniform: a decode / verify round (no rank extending) with every rank's rows within the capacity; during
    CUDA graph capture, the captured batch."""
    if not getattr(experts, "mega_sm120_packed", False):
        return False
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    from sglang.srt.model_executor.runner import get_is_capture_mode

    cap = _STATE["key"][4]
    if get_is_extend_in_batch():
        use = False
    elif get_is_capture_mode():
        use = hidden_states.shape[0] <= cap
    else:
        sizes = get_dp_global_num_tokens()
        use = bool(sizes) and max(sizes) <= cap
    if use not in _LOGGED:
        _LOGGED.add(use)
        logger.info("SM120 MegaMoE: first %s call (%d local rows)", "kernel" if use else "configured-path",
                    hidden_states.shape[0])
    return use


def run_sm120_mega_moe(experts, hidden_states: torch.Tensor, topk_output, shared_weight: float = 1.0) -> torch.Tensor:
    """The routed experts of this rank's rows: [T, H] bf16, sum over k of topk_weights x expert(x); with the shared
    expert in the kernel, plus shared_weight x shared_expert(x)."""
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    fp4 = _module("sm120_fp4")
    t = hidden_states.shape[0]
    y = torch.empty((t, hidden_states.shape[1]), dtype=torch.bfloat16, device=hidden_states.device)
    fp4.fp4_mega_moe_sm120(
        y,
        hidden_states,
        topk_output.topk_ids,
        topk_output.topk_weights,
        (experts.w13_weight.data, experts.w13_blockscale_swizzled.data),
        (experts.w2_weight.data, experts.w2_blockscale_swizzled.data),
        _STATE["buffer"],
        experts.mega_sm120_gscale,
        activation_clamp=_clamp(experts),
        shared=None
        if experts.mega_sm120_shared is None
        else (*experts.mega_sm120_shared, shared_weight),
    )
    if os.environ.get("SGLANG_SM120_MEGA_MOE_CHECK", "0") == "1":  # debug: the kernel's error word after eager calls
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if not get_is_capture_mode():
            err = _STATE["buffer"].error()
            if err:
                raise RuntimeError(
                    f"SM120 MegaMoE kernel error word {err} (1 dispatch, 2 FC1 rows, 3 combine, 4 route wait "
                    f"timed out) at {t} local rows; the ranks are out of step"
                )
    return y


@contextlib.contextmanager
def sm120_row_major_weights(experts):
    """Around a call on the configured path: the layer's FlashInfer layout rebuilt into the shared scratch and swapped
    in for the call, the kernel layout swapped back after."""
    if not getattr(experts, "mega_sm120_packed", False):
        yield
        return
    from sglang.srt.model_executor.runner import get_is_capture_mode

    if get_is_capture_mode():
        raise RuntimeError(
            "SM120 MegaMoE: a CUDA graph bucket exceeds SGLANG_SM120_MEGA_MOE_MAX_TOKENS_PER_RANK; raise it to cover "
            "every decode bucket (rows per rank = requests per rank x verify tokens)"
        )
    params = (experts.w13_weight, experts.w13_blockscale_swizzled, experts.w2_weight, experts.w2_blockscale_swizzled)
    packed = [p.data for p in params]
    scratch = _STATE["scratch"]
    _module("sm120_fp4_relayout_nvfp4").to_row_major(*packed, *scratch)
    for p, s in zip(params, scratch):
        p.data = s
    try:
        yield
    finally:
        for p, d in zip(params, packed):
            p.data = d
