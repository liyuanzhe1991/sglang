"""Routed experts of an NVFP4 MoE layer on the DeepGEMM-based SM120 mega kernel.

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


def _buffer(layer, hidden: int, intermediate: int):
    # Collective over the EP group; has to exist before CUDA graph capture.
    if "buffer" not in _state:
        from sglang.srt.distributed.parallel_state import get_parallel

        transport, tile = _transport_and_tile()
        group = get_parallel().moe_ep_group.device_group
        buffer = _fp4().Sm120Fp4MegaMoeBuffer(
            group,
            "nvfp4",
            layer.num_experts,
            _max_rows(),
            layer.top_k,
            hidden,
            intermediate,
            transport,
        )
        _state["buffer"] = buffer
        logger.info(
            "SM120 FP4 MegaMoE buffer: EP%d rank %d, %d experts (%d local) / top-%d, "
            "hidden %d, intermediate %d, %d rows per rank, transport %s, tile %s",
            buffer.world,
            buffer.rank,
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
    return _state["buffer"]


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


def run_routed_experts(layer, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
    """sum_k weight_k * expert_k(x) for this rank's rows, BF16 [rows, hidden].

    Every rank of the EP group has to call this for every layer of a forward.
    Rows with expert id -1 are not routed.
    """
    buffer = _state["buffer"]
    if "aligned" not in _state:
        # The kernel waits 30 s for its peers; the ranks reach their first
        # forward further apart than that at boot (rank 0 compiles alone).
        from sglang.srt.distributed.parallel_state import get_parallel

        get_parallel().moe_ep_group.barrier()
        _state["aligned"] = True
    _, tile = _transport_and_tile()
    rows = hidden_states.shape[0]
    topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
    if rows == 0:  # a rank without rows still enters the kernel: one unrouted row
        hidden_states = hidden_states.new_zeros((1, hidden_states.shape[1]))
        topk_ids = torch.full(
            (1, layer.top_k), -1, dtype=torch.int32, device=hidden_states.device
        )
        topk_weights = torch.zeros(
            (1, layer.top_k), dtype=torch.float32, device=hidden_states.device
        )
    if hidden_states.shape[0] > _max_rows():
        raise RuntimeError(
            f"SM120 FP4 MegaMoE takes at most {_max_rows()} rows per rank, "
            f"got {hidden_states.shape[0]}"
        )
    output = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    _fp4().fp4_mega_moe_sm120(
        output,
        hidden_states,
        topk_ids,
        topk_weights,
        (layer.w13_weight.data, layer.w13_weight_scale.data),
        (layer.w2_weight.data, layer.w2_weight_scale.data),
        buffer,
        layer._sm120_fp4_global_scales,
        activation_clamp=layer.moe_runner_config.swiglu_limit,
        tile_tokens=tile,
    )
    return output[:rows]
