"""Target-only W4A4 graph variants. Keep MXFP8 available for ordinary forwards."""

import json
import os
from pathlib import Path
import torch
from sglang.srt.models.dp4linear import Nvfp4Linear, unpack_weight

MODES = {
    "head_tp4": (),
    "swa256": (),
    "head_single": (),
    "single_swa256": (),
    "dp4_swa256": ("wo_b", "wq_b"),
    "check_swa256": (),
}
ARMS = {"01":"head_tp4", "02":"swa256", "03":"head_single",
        "04":"single_swa256", "05":"dp4_swa256", "06":"check_swa256"}
ARMS["07"] = "single_swa256_32k"
ARMS["08"] = "shadow_32k"
SINGLE = {"shadow_32k", "single_swa256_32k", "head_single", "single_swa256", "dp4_swa256", "check_swa256", "check_head"}


def draft_label(target):
    if target == "check_swa256":
        return "check_head"
    return "head_single" if target in SINGLE else "head_tp4"


swa_variant = None
swa_calls = []
shadow = []
shadow_graphs = {}


def swa_check(key,role):
    if role != "target":
        assert not swa_calls
        return []
    assert len(swa_calls)==40, len(swa_calls)
    assert all(v[0] == 6*key.size and v[1] == v[3] == 256 for v in swa_calls)
    if key.variant_label == "check_swa256":
        assert len(shadow)==40
        shadow_graphs[key] = list(shadow)
    return list(swa_calls)


def record_shadow(key,state):
    if key.variant_label == "check_swa256":
        # This readback is confined to the separate, untimed shadow trial.
        counts = torch.stack(shadow_graphs[key]).cpu().tolist()
        state["swa_shadow"] = counts


SETTING = os.environ.get("AX41_DECODE_PROJ", "off")
assert SETTING in ("off", "ab", "wo_b", "wq_b", "both")
active = ()
called = []
installed = set()


def variants(role, key):
    from sglang.srt.models import dplocal
    assert key.size in dplocal.FULL_SIZES and SETTING == "ab"
    if role == "draft":
        return ("head_single",)
    if role == "target":
        return ("single_swa256",)
    return ("head_tp4",)


def select(policy):
    # Controller setting shared on prior EXTEND. The original graph is the default.
    return {0: "single_swa256", 1: "single_swa256_32k", 2: "shadow_32k"}[policy]


def begin(variant):
    global active, swa_variant
    swa_variant=variant
    swa_calls.clear()
    shadow.clear()
    active = () if variant == "check_head" else MODES[variant]
    called.clear()


def check():
    expected = [(i, key) for i in range(40) for key in active]
    assert sorted(called) == sorted(expected), (len(called), len(expected))
    return list(called)


def attach(i, key, mod, q):
    original = mod.forward
    assert mod.bias is None

    def project(x, *args, **kwargs):
        if key not in active:
            return original(x, *args, **kwargs)
        assert (
            not args
            and not kwargs.get("skip_all_reduce", False)
            and kwargs.get("output_tensor") is None
        )
        assert (
            torch.is_tensor(x) and x.shape[0] in (6, 12) and x.dtype == torch.bfloat16
        ), (key, i, type(x))
        if torch.cuda.is_current_stream_capturing():
            called.append((i, key))
        return q(x), None

    mod.forward = project


@torch.no_grad()
def install(model, rank):
    if SETTING == "off":
        return
    assert SETTING == "ab"
    assert not installed
    scales = json.loads((Path(os.environ["ROOT"]) / "amax.json").read_bytes())
    count = 0
    f = Path(os.environ["LOG_DIR"]) / f"dp4{rank}.jsonl"
    with f.open("x", buffering=1) as out:
        for i in range(40):
            att = model.model.layers[i].self_attn
            assert att.attn_tp_size == 1
            for key, shape in (("wo_b", (5120, 8192)), ("wq_b", (32768, 1280))):
                mod = getattr(att, key)
                assert tuple(mod.weight.shape) == shape
                w = unpack_weight(mod)
                am = scales[key][i]
                q = Nvfp4Linear.prepare(w, am)
                del w
                count += q.weight.numel() + q.scales.numel()
                # Allocate and warm FlashInfer b12x outside graph capture.
                if i == 0:
                    for rows in (6, 12):
                        x = torch.ones(
                            (rows, shape[1]),
                            device=q.weight.device,
                            dtype=torch.bfloat16,
                        )
                        y = q(x)
                        assert (
                            y.shape == (rows, shape[0])
                            and torch.isfinite(y).all().item()
                        )
                attach(i, key, mod, q)
                installed.add((i, key))
                print(
                    json.dumps(
                        dict(
                            layer=i,
                            key=key,
                            shape=shape,
                            amax=am,
                            a_mul=q.a_mul.item(),
                            w_mul=q.w_mul.item(),
                            alpha=q.alpha.item(),
                            packed=q.weight.numel(),
                            scales=q.scales.numel(),
                        )
                    ),
                    file=out,
                )
    assert len(installed) == 80
    print("DECODEPROJ prepared", rank, len(installed), count, flush=True)
