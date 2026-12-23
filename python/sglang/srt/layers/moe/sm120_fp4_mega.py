"""Routed NVFP4 and DSpark MXFP4 experts on the SM120 MegaMoE kernel.

One persistent kernel per rank does dispatch, FC1 + SwiGLU, FC2 and combine over
the expert-parallel group (NVFP4 weights x NVFP4 activations), in place of
dispatch + grouped GEMM + combine. Off unless SGLANG_SM120_FP4_MEGA_MOE is set
to the kernel's transport ("p2p", "lsa_where_reachable", ...); "<transport>:<n>"
also forces n tokens per work item (8 / 16 / 32 / 64).

The kernel repository is loaded by file path from SGLANG_SM120_FP4_MEGA_MOE_ROOT.
With the flag on, the expert weights of every layer are kept in the kernel's
layout only, so the fused MoE path is not available in that process.
"""

import importlib.util
import logging
import os
import threading
import time

import torch

logger = logging.getLogger(__name__)

_ENV = "SGLANG_SM120_FP4_MEGA_MOE"
_ROOT_ENV = "SGLANG_SM120_FP4_MEGA_MOE_ROOT"
# Rows per rank per call: a decode verify forward has requests x draft-block rows. At least 128 (17 requests x 6 rows);
# more when the launch line's a2a capacity (--flashinfer-rdma-max-tokens-per-rank = requests x block) says so.
_MAX_ROWS_PER_RANK = 128
_ERROR_POLL_SECONDS = 30.0

_state = {}


def _max_rows() -> int:
    if "rows" not in _state:
        from sglang.srt.runtime_context import get_exec

        cap = int(
            getattr(get_exec().moe, "flashinfer_rdma_max_tokens_per_rank", 0) or 0
        )
        _state["rows"] = max(_MAX_ROWS_PER_RANK, cap)
    return _state["rows"]


def enabled() -> bool:
    return bool(os.environ.get(_ENV))


def _transport_and_tile():
    transport, _, tile = os.environ[_ENV].partition(":")
    return transport, int(tile or 0)


def _fp4():
    if "fp4" not in _state:
        root = os.environ.get(_ROOT_ENV, "/work/dgk/root")
        path = os.path.join(root, "deep_gemm", "mega", "sm120_fp4.py")
        spec = importlib.util.spec_from_file_location("dg_sm120_fp4", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _state["fp4"] = module
    return _state["fp4"]


def _watch_errors(buffer, rank: int, device: torch.device) -> None:
    # The kernel's waits time out after 30 s into a sticky error word; it does
    # not raise and leaves the output unwritten.
    torch.cuda.set_device(device)
    seen = 0
    while True:
        time.sleep(_ERROR_POLL_SECONDS)
        try:
            code = buffer.error()
        except Exception as e:  # noqa: BLE001
            logger.error("SM120 FP4 MegaMoE: reading the error word failed: %s", e)
            return
        if code != seen:
            seen = code
            logger.error(
                "SM120 FP4 MegaMoE kernel error word %d on rank %d: a wait on a "
                "peer timed out, outputs since then are not valid",
                code,
                rank,
            )


def draft_fmt() -> str:
    """Draft MoE format on SM120 U375 MegaMoE: w4a8 (default) | mxfp4 | nvfp4."""
    raw = os.environ.get("AX41_DRAFT_MOE_FMT", "w4a8").strip().lower()
    if raw in ("", "0", "off", "w4a8"):
        return "w4a8"
    if raw in ("mxfp4", "w4a4"):
        return "mxfp4"
    if raw in ("nvfp4", "nvfp4_w4a4"):
        return "nvfp4"
    raise ValueError(f"Unsupported AX41_DRAFT_MOE_FMT={raw!r}; expected w4a8|mxfp4|nvfp4")


def _convert_e8m0_to_nvfp4_scales(s_e8m0: torch.Tensor):
    """Lossless E8M0 (per-32) -> E4M3FN (per-16) + per-expert FP32 global scale.

    Proven 384/384 exact on DeepSeek-V4.1-Flash-1017 DSpark experts (draft_fp4_weight):
      e = s_e8m0.int() - 127
      n = max(e) - 8  (per expert)
      d = e - n in [-6, 8]  -> E4M3FN normal code (d + 7) * 8 (or subnormal 1 << (d + 9) for d in [-9, -7])
      G = 2^n (exact FP32), q * F * G == q * 2^e bitwise for every E2M1 code.
    """
    e = s_e8m0.view(torch.uint8).to(torch.int32) - 127
    if bool((s_e8m0.view(torch.uint8) == 255).any()):
        raise ValueError("Non-finite E8M0 scale byte 255 in DSpark weights")
    e_max = e.amax(dim=(1, 2))  # [E]
    n = e_max - 8               # [E]
    d = e - n[:, None, None]    # [E, N, K/32]
    d_min = int(d.min().item())
    d_max = int(d.max().item())
    if d_min < -9 or d_max > 8:
        raise ValueError(f"DSpark E8M0 exponent span out of E4M3FN range: [{d_min}, {d_max}]")
    sub = torch.bitwise_left_shift(torch.ones_like(d), (d + 9).clamp(min=0, max=2))
    norm = (d + 7) * 8
    code = torch.where(d < -6, sub, norm).to(torch.uint8)
    # Repeat along K from per-32 to per-16
    sf16 = code.repeat_interleave(2, dim=2).contiguous()
    g_fp32 = torch.pow(2.0, n.to(torch.float32)).contiguous()
    return sf16, g_fp32


def _buffer(layer, hidden: int, intermediate: int, fmt="nvfp4", slot: int = 0):
    # Collective over the EP group; has to exist before CUDA graph capture.
    key = ("buffer", fmt, slot) if slot else ("buffer", fmt)
    if key not in _state:
        from sglang.srt.distributed.parallel_state import get_parallel

        transport, tile = _transport_and_tile()
        from sglang.srt.models import m18_move6
        group = (
            m18_move6.primary_group()
            if (m18_move6.ENABLED and fmt == "nvfp4" and slot == 0)
            else get_parallel().moe_ep_group.device_group
        )
        buffer = _fp4().Sm120Fp4MegaMoeBuffer(
            group,
            fmt,
            layer.num_experts,
            _max_rows(),
            layer.top_k,
            hidden,
            intermediate,
            transport,
            slot=slot,
        )
        _state[key] = buffer
        logger.info(
            "SM120 FP4 MegaMoE buffer: EP%d rank %d, fmt=%s slot=%d, %d experts (%d local) / top-%d, "
            "hidden %d, intermediate %d, %d rows per rank, transport %s, tile %s",
            buffer.world,
            buffer.rank,
            fmt,
            slot,
            layer.num_experts,
            buffer.num_local_experts,
            layer.top_k,
            hidden,
            intermediate,
            _max_rows(),
            buffer.transport,
            tile or "auto",
        )
        threading.Thread(
            target=_watch_errors,
            args=(buffer, buffer.rank, layer.w13_weight.device),
            daemon=True,
        ).start()
    buf = _state[key]
    if (buf.num_experts, buf.num_topk, buf.hidden, buf.intermediate_hidden) != (
        layer.num_experts, layer.top_k, hidden, intermediate
    ):
        raise ValueError(f"Inconsistent SM120 {fmt} expert geometry")
    from sglang.srt.models import u375_capture, t11_route_probe
    if slot == 0:
        u375_capture.prepare(buf, layer.w13_weight.device)
        if fmt == "nvfp4":
            t11_route_probe.init(buf.rank, layer.w13_weight.device)
    layer._sm120_fp4_buffer = buf
    return buf


def build_dspark_weights(layer, up_first: bool) -> None:
    """Repack DSpark MXFP4 weights for SM120 U375 MegaMoE (w4a8 | mxfp4 | nvfp4)."""
    w13, s13 = layer.w13_weight.data, layer.w13_weight_scale_inv.data
    w2, s2 = layer.w2_weight.data, layer.w2_weight_scale_inv.data
    if s13.dtype != torch.float8_e8m0fnu or s2.dtype != s13.dtype:
        raise ValueError("Expected native E8M0 scale bytes for DSpark")
    fmt = draft_fmt()
    slot = 1 if fmt == "nvfp4" else 0
    buf = _buffer(layer, w13.shape[2] * 2, w13.shape[1] // 2, fmt, slot=slot)
    if w13.shape[0] != buf.num_local_experts:
        raise ValueError("DSpark expert partition disagrees with the EP group")
    if up_first:
        w13, s13 = [torch.cat(t.view(torch.uint8).chunk(2, dim=1)[::-1], dim=1)
                    for t in (w13, s13)]
    from sglang.srt.models import epaudit
    epaudit.weight(layer, buf, w13, s13, w2, s2)
    if fmt == "nvfp4":
        sf13, g13 = _convert_e8m0_to_nvfp4_scales(s13)
        sf2, g2 = _convert_e8m0_to_nvfp4_scales(s2)
        l1, l2 = _fp4().transform_fp4_weights_for_mega_moe_sm120(
            (w13.view(torch.uint8), sf13),
            (w2.view(torch.uint8), sf2),
            "nvfp4",
        )
        # Activation global scale for DSpark NVFP4 W4A4: default 1/64 (~amax=172 covers spikes with high precision)
        a1 = float(os.environ.get("AX41_DRAFT_NVFP4_A1_SCALE", "0.015625"))
        a2 = float(os.environ.get("AX41_DRAFT_NVFP4_A2_SCALE", "0.015625"))
        layer._sm120_fp4_global_scales = _fp4().nvfp4_global_scales(
            a1, a2, g13.contiguous(), g2.contiguous()
        )
        layer.w13_weight.data, layer.w13_weight_scale_inv.data = l1[0].contiguous(), l1[1].contiguous()
        layer.w2_weight.data, layer.w2_weight_scale_inv.data = l2[0].contiguous(), l2[1].contiguous()
        layer._sm120_fp4_use_scale_inv = True
    else:
        l1, l2 = _fp4().transform_fp4_weights_for_mega_moe_sm120(
            (w13.view(torch.uint8), s13.view(torch.uint8)),
            (w2.view(torch.uint8), s2.view(torch.uint8)),
            fmt,
        )
        layer.w13_weight.data, layer.w13_weight_scale_inv.data = l1[0].contiguous(), l1[1].contiguous()
        layer.w2_weight.data, layer.w2_weight_scale_inv.data = l2[0].contiguous(), l2[1].contiguous()
        layer._sm120_fp4_global_scales = None
        layer._sm120_fp4_use_scale_inv = True


def build_layer_weights(layer, up_first: bool) -> None:
    """Checkpoint NVFP4 -> kernel layout, replacing the checkpoint tensors.

    Has to run before any other post-processing of the block scales.
    `up_first`: W13 and its block scales were loaded as [Up, Gate].
    """
    fp4 = _fp4()
    w13 = layer.w13_weight.data.view(torch.uint8)
    sf13 = layer.w13_weight_scale.data.view(torch.uint8)
    w2 = layer.w2_weight.data.view(torch.uint8)
    sf2 = layer.w2_weight_scale.data.view(torch.uint8)
    intermediate, hidden = w13.shape[1] // 2, w13.shape[2] * 2
    if up_first:  # the kernel takes gate rows, then up rows
        w13 = torch.cat((w13[:, intermediate:], w13[:, :intermediate]), dim=1)
        sf13 = torch.cat((sf13[:, intermediate:], sf13[:, :intermediate]), dim=1)

    # One dequant scale per expert for W13: gate and up have to share it.
    w13_scale_2 = layer.w13_weight_scale_2.data.to(torch.float32)
    if w13_scale_2.dim() == 2:
        if not torch.equal(w13_scale_2[:, 0], w13_scale_2[:, 1]):
            raise ValueError(
                "SM120 FP4 MegaMoE needs one W13 weight_scale_2 per expert, but "
                "gate and up differ in this checkpoint"
            )
        w13_scale_2 = w13_scale_2[:, 0]
    w2_scale_2 = layer.w2_weight_scale_2.data.to(torch.float32)

    buffer = _buffer(layer, hidden, intermediate)
    assert w13.shape[0] == buffer.num_local_experts, (
        w13.shape,
        buffer.num_local_experts,
    )
    from sglang.srt.models import epaudit
    epaudit.weight(layer, buffer, w13, sf13, w2, sf2, (w13_scale_2, w2_scale_2))
    l1, l2 = fp4.transform_fp4_weights_for_mega_moe_sm120(
        (w13, sf13), (w2, sf2), "nvfp4"
    )
    # Input scales as the fused MoE path takes them: one value per tensor.
    layer._sm120_fp4_global_scales = fp4.nvfp4_global_scales(
        float(layer.w13_input_scale.max()),
        float(layer.w2_input_scale.max()),
        w13_scale_2.contiguous(),
        w2_scale_2.contiguous(),
    )
    # Free the checkpoint layout.
    layer.w13_weight.data = l1[0].contiguous()
    layer.w13_weight_scale.data = l1[1].contiguous()
    layer.w2_weight.data = l2[0].contiguous()
    layer.w2_weight_scale.data = l2[1].contiguous()
    # The kernel does not read *_blockscale_swizzled; alias to free the
    # placeholders from create_weights.
    layer.w13_blockscale_swizzled = layer.w13_weight_scale
    layer.w2_blockscale_swizzled = layer.w2_weight_scale
    layer._mega_moe_nvfp4 = True  # the fused MoE path refuses these weights
    from sglang.srt.models import m18_move6
    if m18_move6.ENABLED:
        m18_move6.attach_layer(layer, buffer, fp4)


def run_routed_experts(layer, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
    """sum_k weight_k * expert_k(x) for this rank's rows, BF16 [rows, hidden].

    Every rank of the EP group has to call this for every layer of a forward.
    Rows with expert id -1 are not routed.
    """
    buffer = layer._sm120_fp4_buffer
    key = ("aligned", buffer.fmt)
    if key not in _state:
        # The kernel waits 30 s for its peers; the ranks reach their first
        # forward further apart than that at boot (rank 0 compiles alone).
        from sglang.srt.distributed.parallel_state import get_parallel

        get_parallel().moe_ep_group.barrier()
        _state[key] = True
        logger.info("U375 HP first call rank=%d format=%s rows=%d GIN=%#x kernel=%s",
                    buffer.rank, buffer.fmt, hidden_states.shape[0], buffer.gin_mask,
                    buffer.ext.__file__)
    _, tile = _transport_and_tile()
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    rows = hidden_states.shape[0]
    topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
    # Context preparation may be longer than a decode window. All EP ranks
    # must issue the same number of calls, including ranks with no local rows.
    cap = buffer.num_max_tokens_per_rank
    if get_is_extend_in_batch():
        sizes = get_dp_global_num_tokens()
        longest = max(sizes) if sizes else rows
        if longest > cap:
            if not sizes or rows > longest:
                raise ValueError("Missing or inconsistent DP lengths for U375 prefill")
            return torch.cat([
                _run_chunk(layer, hidden_states[i:i+cap], topk_ids[i:i+cap],
                           topk_weights[i:i+cap], buffer, tile)
                for i in range(0, longest, cap)
            ])
    if rows > cap:
        raise ValueError(f"SM120 verify rows {rows} exceed capacity {cap}")
    return _run_chunk(layer, hidden_states, topk_ids, topk_weights, buffer, tile)


def _run_chunk(layer, hidden_states, topk_ids, topk_weights, buffer, tile):
    rows = hidden_states.shape[0]
    from sglang.srt.models import u375_capture, m18_move6, t11_route_probe
    is_target_nvfp4 = buffer.fmt == "nvfp4" and buffer.slot == 0
    use_move6 = is_target_nvfp4 and m18_move6.active()
    if rows == 0:  # a rank without rows still enters the kernel: unrouted -1 rows
        pad_rows = m18_move6._capture_rows if use_move6 else 1
        hidden_states = hidden_states.new_zeros((pad_rows, hidden_states.shape[1]))
        topk_ids = torch.full(
            (pad_rows, layer.top_k), -1, dtype=torch.int32, device=hidden_states.device
        )
        topk_weights = torch.zeros(
            (pad_rows, layer.top_k), dtype=torch.float32, device=hidden_states.device
        )
    if getattr(layer, "_sm120_fp4_use_scale_inv", False) or buffer.fmt in ("w4a8", "mxfp4"):
        s13, s2 = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    else:
        s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    output = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    from sglang.srt.models import epaudit
    if epaudit.enabled:
        epaudit.u375(layer, buffer, topk_ids)
    sample = u375_capture.slot(int(layer.layer_id), buffer, tile, topk_ids) if is_target_nvfp4 else None
    if use_move6:
        m18_move6.run_layer(
            int(layer.layer_id),
            output,
            hidden_states,
            topk_ids,
            topk_weights,
            layer.moe_runner_config.swiglu_limit,
        )
    else:
        _fp4().fp4_mega_moe_sm120(
            output,
            hidden_states,
            topk_ids,
            topk_weights,
            (layer.w13_weight.data, s13.data),
            (layer.w2_weight.data, s2.data),
            buffer,
            layer._sm120_fp4_global_scales,
            activation_clamp=layer.moe_runner_config.swiglu_limit,
            tile_tokens=tile,
            stamps=sample,
        )
    if is_target_nvfp4 and t11_route_probe.ENABLED:
        t11_route_probe.record_layer(int(layer.layer_id), topk_ids)
    if sample is not None:
        u375_capture.keep_ids(int(layer.layer_id), topk_ids)
    if not layer.__dict__.get("_u375_audited", False):
        layer.__dict__["_u375_audited"] = True
        logger.info(
            "U375 layer call rank=%d format=%s slot=%d layer=%s GIN=%#x transport=%s",
            buffer.rank, buffer.fmt, buffer.slot, layer.layer_id,
            buffer.gin_mask, buffer.transport,
        )
    return output[:rows]
