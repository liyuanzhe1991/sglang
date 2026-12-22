"""B1 graph variant: gather the four inputs and return only each rank's own logits."""
from datetime import timedelta
from pathlib import Path
import dataclasses
import time
_SHADOW = "shadow_32k"
import json
import os

import torch
import torch.distributed as dist
import sys
from sglang.srt.models import dplocal

_CAPTURE_C1_32K = os.environ.get("AX41_C1_WIDTH32") == "1"
_C1_NARROW = "single_swa256_32k"
_u375_grid = 0
enabled=os.environ.get("AX41_HEAD_TP4","0")=="1"
seen=set()
P=4
N=129280
H=5120
group=None
subrank=None
capture=None
called=[]
record=None
rank=None
graph_keys=set()
warmed=set()
head_checks={}
head_saved=set()
state=None
step=0
stream=None
rng_seen=set()
rng_saved={}


c1_policy = 0
sim_slot = 0


def pair_rng(rng):
    import hashlib
    if state is None or state["extend"] or not sim_slot or sim_slot in rng_seen:
        return
    rng_seen.add(sim_slot)
    pair = sim_slot // 100
    state["sim_slot"] = sim_slot
    if pair in rng_saved:
        rng.set_state(rng_saved[pair])
    else:
        rng_saved[pair]=rng.get_state().clone()
    state["sim_start"]=hashlib.sha256(bytes(rng.get_state().tolist())).hexdigest()


def finish():
    global stream
    if not enabled or state is None:
        return
    log_dir = os.environ.get("LOG_DIR")
    if not log_dir:
        return
    if stream is None:
        stream=open(Path(log_dir)/f"rank{rank}.jsonl","a",buffering=1)
    state["ended_ns"]=time.perf_counter_ns()
    print(json.dumps(state,separators=(",",":")),file=stream)


def _emit(kind,**fields):
    if "LOG_DIR" not in os.environ:
        print("AX41_HEAD",kind,rank,fields,flush=True)
        return
    f=Path(os.environ["LOG_DIR"])/f"head{rank}.jsonl"
    with f.open('a') as out:
        print(json.dumps(dict(kind=kind,rank=rank,**fields)),file=out)


def init(model):
    global group, subrank, rank, _u375_grid
    if not enabled:return
    from sglang.srt.runtime_context import get_parallel
    p=get_parallel()
    assert p.attn_tp_size==1 and p.tp_size==16 and p.pp_size==1 and p.enable_dp_lm_head
    if group is not None:
        return
    rank=dist.get_rank()
    assert dist.get_world_size()==16 and rank==p.tp_rank
    with torch.inference_mode(False):
        grid_group = p.tp_group.cpu_group
        if dist.get_backend(grid_group) != "gloo" or dist.get_process_group_ranks(grid_group) != list(range(16)):
            raise RuntimeError("U375 grid control requires an EP16 Gloo group")
        grids = [None] * 16
        request = (os.getenv("AX41_U375_GRID", "0"), os.getenv("AX41_EARLY_SHARED", "0"))
        dist.all_gather_object(grids, request, group=grid_group)
        if len(set(grids)) != 1 or grids[0] not in (("0", "0"), ("304", "1")):
            raise RuntimeError(f"Inconsistent U375 grid and shared expert settings {grids!r}")
        _u375_grid = int(grids[0][0])
        dplocal.init(sys.modules[__name__], p, model.lm_head.weight)
    for start in range(0,16,P):
        ranks=list(range(start,start+P))
        mesh=dist.new_group(ranks=ranks,backend="nccl",timeout=timedelta(seconds=90))
        if rank in ranks:
            group=mesh
            subrank=dist.get_rank(mesh)
    assert subrank==rank%P
    from sglang.srt.models import decodeproj
    # No additional low-precision weights or projection hooks in either arm.
    assert not decodeproj.installed
    w=model.lm_head.weight
    assert w.shape==(N,H) and w.dtype==torch.bfloat16
    _emit("group",group_size=P,subrank=subrank,start=rank//P*P,
          weight=list(w.shape),dtype=str(w.dtype),device=str(w.device))
    # Allocate NCCL channels before the serving graph allocator is active.
    with torch.inference_mode(False):
        gen=torch.Generator(device=w.device).manual_seed(20260707+rank)
        for m in (10,12):
            x=torch.randn((m,H),device=w.device,dtype=w.dtype,generator=gen)
            trial(x,w.detach())
        _prepare_head_pipe(w.detach())

# Keep K intact. These four output tiles were checked for both B2 graph shapes.
_HEAD_TILES = (8192, 8192, 8192, 7744)
_head_exchange = None


def _prepare_head_pipe(w):
    global _head_exchange
    ready = (
        os.getenv("AX41_HEAD_PIPE") == "1" and (P, N, H) == (4, 129280, 5120)
        and w.is_cuda and w.dtype == torch.bfloat16 and w.shape == (N, H)
        and w.is_contiguous() and w.data_ptr() % 128 == 0
        and torch.cuda.get_device_capability(w.device) == (12, 0)
    )
    if ready:
        # torch.mm can select split-K for different N values. Probe the actual
        # resident shard before capture, using a private RNG and both row counts.
        gen = torch.Generator(device=w.device).manual_seed(20260707)
        shard = w.chunk(P, 0)[subrank].T
        for rows in (40, 48):
            y = torch.randn((rows, H), device=w.device, dtype=w.dtype, generator=gen)
            ref = torch.mm(y, shard)
            tiles = [torch.mm(y, block) for block in shard.split(_HEAD_TILES, dim=1)]
            if not torch.equal(ref.view(torch.int16), torch.cat(tiles, dim=1).view(torch.int16)):
                ready = False
                break
    # All ranks must agree on the number and order of collectives, even if
    # environment settings or the local arithmetic check differ. Startup only.
    vote = torch.tensor(int(ready), device=w.device, dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    _head_exchange = torch.cuda.Stream(device=w.device) if vote.item() else None
    _emit("head_pipe", active=_head_exchange is not None, local_ready=ready)


def _project_head_pipe(y, shard, m):
    compute = torch.cuda.current_stream(y.device)
    result = y.new_empty((m, P, N // P))
    sends = []
    # wait_stream records a fresh event on the producer. Keep every send
    # alive until the compute stream joins the exchange and layout work.
    for block, column in zip(shard.split(_HEAD_TILES, 1), result.split(_HEAD_TILES, 2)):
        z = torch.mm(y, block)
        sends.append(z)
        _head_exchange.wait_stream(compute)
        with torch.cuda.stream(_head_exchange):
            v = torch.empty_like(z)
            dist.all_to_all_single(v, z, group=group)
            column.copy_(v.view(P, m, -1).transpose(0, 1))
    compute.wait_stream(_head_exchange)
    return result.view(m, N)



def trial(x,w):
    """Real resident BF16 weights. No collective, timer or checker added to ordinary graphs."""
    ops=('plain','gather','mm','exchange','layout')
    samples=[]
    m=x.shape[0]
    for i in range(10):
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        stamp=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
        stamp[0].record()
        ref=torch.mm(x,w.T)
        stamp[1].record()
        y=x.new_empty((P*m,H))
        dist.all_gather_into_tensor(y,x,group=group)
        stamp[2].record()
        shard=w.chunk(P,0)[subrank].T
        if m in (5,6):
            z=torch.mm(y,shard)
        else:
            z=torch.cat([torch.mm(block,shard) for block in y.chunk(2,0)],dim=0)
        stamp[3].record()
        v=torch.empty_like(z)
        dist.all_to_all_single(v,z,group=group)
        stamp[4].record()
        got=v.view(P,m,-1).transpose(0,1).contiguous().view(m,N)
        stamp[5].record()
        stamp[5].synchronize()
        if i>=2:
            samples.append(dict(zip(ops,[a.elapsed_time(b)*1e3 for a,b in zip(stamp,stamp[1:])])))
    bad=int((ref.view(torch.int16)!=got.view(torch.int16)).sum())
    _emit("check",m=m,bad=bad,total=got.numel(),samples=samples)
    if bad:
        raise ValueError(f"TP4 head changed resident-weight projection, {bad} elements")


def project(x,w,role):
    if capture!=role:
        return None
    m=x.shape[0]
    assert m in ((5,10) if role=="draft" else (6,12))
    assert x.shape==(m,H) and x.dtype==w.dtype==torch.bfloat16 and w.shape==(N,H)
    full = x
    if dplocal.capturing:
        m = dplocal.head_rows(dplocal.capturing, full.shape[0], role)
        if not m:
            if torch.cuda.is_current_stream_capturing():
                called.append(role)
            result = full.new_zeros((full.shape[0], N))
            return result
        x = full[:m]
    x=x.contiguous()
    y=x.new_empty((P*m,H))
    dist.all_gather_into_tensor(y,x,group=group)
    shard=w.chunk(P,0)[subrank].T
    from sglang.srt.models import decodeproj as dp
    variant=dp.swa_variant
    if _head_exchange is not None and not dplocal.capturing and (role, variant, m) in (
        ("target", "single_swa256", 12), ("draft", "head_single", 10)
    ):
        result = _project_head_pipe(y, shard, m)
    else:
        if variant in dp.SINGLE:
            z=torch.mm(y,shard)
        else:
            z=torch.cat([torch.mm(block,shard) for block in y.chunk(2,0)],dim=0)
        v=torch.empty_like(z)
        dist.all_to_all_single(v,z,group=group)
        result=v.view(P,m,-1).transpose(0,1).contiguous().view(m,N)
    if variant in ("check_head", "check_swa256"):
        split=torch.cat([torch.mm(b,shard) for b in y.chunk(2,0)],dim=0)
        old=torch.empty_like(split)
        dist.all_to_all_single(old,split,group=group)
        old=old.view(P,m,-1).transpose(0,1).contiguous().view(m,N)
        plain=torch.mm(x,w.T)
        def diff(a,b):
            return (a.view(torch.int16)!=b.view(torch.int16)).sum()
        counts=torch.stack((diff(z,split),diff(result,old),diff(result,plain),
                            (~torch.isfinite(result)).sum(),(~torch.isfinite(x)).sum(),
                            (result.argmax(1)!=old.argmax(1)).sum(),(x!=0).sum()))
        if torch.cuda.is_current_stream_capturing():
            head_checks[role]=(counts,x.clone())
    if torch.cuda.is_current_stream_capturing():
        called.append(role)
    elif (role,m,variant) not in warmed:
        ref=torch.mm(x,w.T)
        bad=int((ref.view(torch.int16)!=result.view(torch.int16)).sum())
        _emit("warm",role=role,variant=variant,bad=bad,total=result.numel())
        warmed.add((role,m,variant))
        if bad:
            raise ValueError("Captured-head warmup disagrees with local BF16")
    if dplocal.capturing:
        if m < full.shape[0]:
            restored = full.new_zeros((full.shape[0], N))
            restored[:m].copy_(result)
            result = restored
    return result


def extra(runner,key,run_once,hook,n):
    global capture
    if not enabled or not runner.capture_forward_mode.is_target_verify() or key.size not in (1, 2) or runner.ragged_verify_mode:
        return
    role="draft" if runner.model_runner.is_draft_worker else "target"
    assert group is not None and key.variant_label is None
    assert n==key.size*(5 if role=="draft" else 6)
    if dplocal.ENABLED:
        dplocal.extra(sys.modules[__name__], runner, key, run_once, hook, n)
    if key.size != 2:
        return
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    from sglang.srt.models import u375_capture
    assert scoring._C1_REQUESTED
    use_slots = role == "target" and key.attention_variant == "candidate_filtered"
    from sglang.srt.models import decodeproj
    variants = decodeproj.variants(role,key)
    if use_slots and _CAPTURE_C1_32K and runner.captured_req_width == 6:
        variants = (*variants, _C1_NARROW, _SHADOW)
    for variant in variants:
        candidate=dataclasses.replace(key, variant_label=variant)
        try:
            called.clear()
            capture=role
            scoring._C1_WIDTH32 = variant in (_C1_NARROW, _SHADOW)
            scoring.c1shadow.enabled = variant == _SHADOW
            decodeproj.begin("single_swa256" if scoring._C1_WIDTH32 else variant)
            scoring._DIRECT_C1 = use_slots
            u375_capture.begin_capture(role,candidate)
            scoring._c1_trace = []
            from sglang.srt.models import early_shared
            grid_ext = None
            if _u375_grid and role == "target" and variant == _C1_NARROW:
                from sglang.srt.layers.moe.sm120_fp4_mega import _state
                grid_buf = _state["buffer", "nvfp4"]
                if (not use_slots or n != 12 or not dplocal.ENABLED or _head_exchange is None or
                        not scoring._C1_WRITE or torch.cuda.get_device_capability() != (12, 0) or
                        grid_buf.transport != "host_p2p" or grid_buf.world != 16 or grid_buf.shared_expert or
                        grid_buf.ext.grid_size(2) != 312 or torch.cuda.get_device_properties(
                            torch.cuda.current_device()).multi_processor_count != 156):
                    raise RuntimeError("U375 requires full M12 filtered graph, native grid 312 and separate shared experts")
                grid_ext = grid_buf.ext
                previous_grid = grid_ext.set_u375_gridcap(_u375_grid)
            try:
                if grid_ext is not None and previous_grid:
                    raise RuntimeError("Nested grid selection")
                token = early_shared.enabled.set(grid_ext is not None)
                try:
                    runner.backend.capture_one(candidate,run_once,capture_inputs=None,post_warmup_hook=hook)
                finally:
                    early_shared.enabled.reset(token)
            finally:
                if grid_ext is not None:
                    grid_ext.set_u375_gridcap(previous_grid)
            assert called==[role],(role,called)
            if scoring.c1shadow.enabled:
                scoring.c1shadow.check_capture()
            graph_keys.add((role,candidate))
            sampled=u375_capture._active
            seen_layers=list(u375_capture.probe.layers) if sampled else []
            _emit("capture",single=variant in decodeproj.SINGLE,role=role,key=str(candidate),rows=n,c1=scoring._c1_trace,stamp_layers=seen_layers,projection_calls=decodeproj.check(),swa_calls=decodeproj.swa_check(candidate,role))
            if sampled:
                assert seen_layers==list(range(40)),seen_layers
            if use_slots:
                assert len(scoring._c1_trace)==5,scoring._c1_trace
                if scoring._C1_WIDTH32:
                    assert scoring._c1_trace == [
                        [layer, 12, scoring._C1_LIMIT, 6, "direct"] for layer in (20,24,28,32,36)
                    ], scoring._c1_trace
        finally:
            decodeproj.begin("head_tp4")
            u375_capture.end_capture()
            scoring._c1_trace = None
            scoring.c1shadow.enabled = False
            scoring._C1_WIDTH32 = False
            scoring._DIRECT_C1 = False
            capture=None


def begin(batch):
    global record, state, step
    if not enabled:
        record = False
        state = None
        return
    step+=1
    state=dict(step=step,rids=[r.rid for r in batch.reqs],mode=batch.forward_mode.name,
               extend=bool(batch.is_extend_in_batch),tp4=bool(enabled and getattr(batch,"head_tp4",False)))
    state["direct"] = bool(getattr(batch,"direct_c1",False))
    global sim_slot, c1_policy
    if getattr(batch,"sim_slot",0):
        sim_slot = batch.sim_slot
        c1_policy = batch.c1_policy
    if dplocal.ENABLED:
        p = getattr(batch, "dp_local", None)
        state["dp_local"] = p
        if p:
            assert p["local"] == len(batch.reqs)
            assert batch.forward_mode.is_idle() == (p["local"] == 0)
            c1_policy = 1
    state.update(c1_policy=c1_policy, trial_slot=sim_slot)
    state["begin_ns"]=time.perf_counter_ns()
    state["mode_option"]=getattr(batch,"admit_mode",0)
    if state["extend"]:
        state["rows"]=getattr(batch,"extend_num_tokens",0)
    record=bool(enabled and getattr(batch,"head_tp4",False))
    if dplocal.ENABLED and state["dp_local"] and not state["dp_local"]["full"]:
        return
    if record:
        assert batch.forward_mode.is_decode() and len(batch.reqs) in (1,2)
        if _CAPTURE_C1_32K and len(batch.reqs) == 2:
            from sglang.srt.speculative.dspark_components.dspark_verify import candidate_request_length_bound
            # Reserve one in-flight result and the current six-row verify.
            bound = candidate_request_length_bound(batch.reqs, pending_verify_tokens=6)
            state["c1_bound"] = None if bound is None else bound + 6


def _use_c1_32k(runner, key, batch, bound):
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import _C1_LIMIT
    return (
        _CAPTURE_C1_32K and key.attention_variant == "candidate_filtered"
        and key.size == 2 and runner.captured_req_width == 6
        and runner.raw_bs == batch.batch_size == 2 and runner.raw_num_token == 12
        and batch.forward_mode.is_target_verify() and not runner.ragged_verify_mode
        and batch.positions.numel() == 12 and bound is not None and 0 < bound <= _C1_LIMIT
    )


def replay(runner,key,batch):
    if dplocal.ENABLED and state and state.get("dp_local") and not state["dp_local"]["full"]:
        return dplocal.replay(sys.modules[__name__], runner, key, batch)
    role="draft" if runner.model_runner.is_draft_worker else "target"
    if record:
        assert key.size == 2 and not runner.ragged_verify_mode
        from sglang.srt.models import decodeproj
        variant=decodeproj.select(c1_policy)
        if role=="draft":
            variant=decodeproj.draft_label(variant)
        elif variant in (_C1_NARROW, _SHADOW) and not _use_c1_32k(runner,key,batch,state.get("c1_bound")):
            variant="single_swa256"
        elif variant=="check_swa256" and key.attention_variant!="candidate_filtered":
            variant="single_swa256"
        key=dataclasses.replace(key,variant_label=variant)
        assert (role,key) in graph_keys
    from sglang.srt.models import u375_capture
    result=u375_capture.replay(runner,key,batch,state)
    if record and key.variant_label == _SHADOW:
        from sglang.srt.layers.attention.dsv4.v41_indexer import c1shadow
        c1shadow.readback(state, rank)
    if record and role=="target":
        state["direct"] = key.attention_variant == "candidate_filtered"
        decodeproj.record_shadow(key,state)
    if record and key.variant_label in ("check_head","check_swa256"):
        counts,x=head_checks[role]
        stats=counts.cpu().tolist()
        state["head_check_"+role]=stats
        if role not in head_saved:
            import numpy as np
            output=Path(os.environ["LOG_DIR"])/f"head_input_{role}_{rank}.npz"
            np.savez(output,x=x.view(torch.int16).cpu().numpy(),rank=rank,step=state["step"],
                     rids=state["rids"],counts=stats)
            head_saved.add(role)
    if state is not None:
        state[role]=dict(size=key.size,rows=runner.raw_num_token,variant=key.variant_label,key=str(key))
    if record and (role,key) not in seen:
        seen.add((role,key))
        _emit("replay",role=role,key=str(key),rows=runner.raw_num_token)
    return result
