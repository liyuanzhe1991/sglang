"""Experimental inference-only P. Change only the full-context leg's wo_b."""

import json
import os
from pathlib import Path

import flashinfer
import torch
import torch.distributed as dist

from .distributed.utils import get_group_rank_size
from .p4linear import Nvfp4Linear, unpack_weight
from .runtime_context import get_disagg, get_parallel


class Projection(torch.nn.Module):
    def __init__(self, packed):
        super().__init__()
        self.packed = packed

    def forward(self, x, skip_all_reduce=False):
        if skip_all_reduce:
            raise RuntimeError("Only local TP1 projection is supported")
        return self.packed(x), None


def local_layers(model):
    p = get_parallel()
    if not (
        get_disagg().disaggregation_mode == "prefill"
        and os.environ.get("AX41_FOLD") == "1"
        and p.pp_size == 8 and dist.get_world_size() == 16
        and p.tp_size == p.attn_cp_size == p.moe_ep_size == 2
        and p.attn_tp_size == p.attn_dp_size == 1
        and p.enable_prefill_cp and p.cp_strategy == "interleave"
        and not p.enable_cp_decode_attn_tp
        and p.pp_rank == dist.get_rank() // 2
        and model.start_layer == 5 * p.pp_rank
        and model.end_layer == model.start_layer + 5
        and flashinfer.__version__ == "0.7.4"
        and torch.cuda.get_device_capability() == (12, 0)
    ):
        raise RuntimeError("wo_b experiment requires CP2 5+5 folded P on SM120")
    for i in range(model.start_layer, model.end_layer):
        attention = model.layers[i].self_attn
        if attention.layer_id != i or not attention.is_dsv41:
            raise RuntimeError(f"Unexpected layer {i}")
        yield i, attention


def prepare(attn, amax):
    linear = attn.wo_b
    if not (
        attn.attn_tp_size == 1
        and not attn.use_mega_attention
        and not attn.use_flashinfer_mxfp8_wo_b
        and linear.parallel_group == "attn_tp"
        and get_group_rank_size(linear.tp_group) == (0, 1)
        and linear.input_size_per_partition == 8192
        and linear.bias is None
        and not linear.reduce_results
        and not linear.use_decode_attn_tp
        and linear.weight.shape == (5120, 8192)
        and linear.weight.dtype == torch.float8_e4m3fn
        and linear.weight_scale_inv.shape == (160, 256)
        and linear.weight_scale_inv.dtype == torch.float32
        and getattr(linear, "block_fp8_mxfp8_ready", False)
        and linear.quant_method.mxfp8_dense_backend.is_flashinfer_cutlass()
    ):
        raise RuntimeError(f"Expected TP1 CUTLASS MXFP8 wo_b at layer {attn.layer_id}")
    return Nvfp4Linear.prepare(unpack_weight(linear), amax)


def calibration():
    return json.loads(Path(__file__).with_name("wo_b_dev.json").read_bytes())


def uses_nvfp4(layer_id, restore_pp3):
    return layer_id < (15 if restore_pp3 else 20)


@torch.no_grad()
def install(model):
    restore_pp3 = os.getenv("SGLANG_EXPERIMENT_CP2_WOB15") == "1"
    scales = calibration()
    for i, attn in local_layers(model):
        if uses_nvfp4(i, restore_pp3):
            attn.wo_b = Projection(prepare(attn, scales[f"{i}.wo_b"]))
