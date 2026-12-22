"""Bounded, functional fold diagnostics. Every physical device is visible twice in logical order."""
import hashlib,json,os
from pathlib import Path
import torch
import torch.distributed as dist

MAPPING=tuple(2*g+c for g in (0,1,2,3,3,2,1,0) for c in (0,1))
def verify(rank,gpu):
    assert os.environ.get('AX41_FOLD')=='1'
    assert 0<=rank<16 and gpu==MAPPING[rank]
    assert torch.cuda.device_count()==8 and torch.cuda.current_device()==gpu
    assert dist.get_rank()==rank and dist.get_world_size()==16 and dist.get_backend()=='gloo'
    ids=[None]*16
    dist.all_gather_object(ids,(rank,gpu,os.getpid()))
    assert [g for r,g,p in ids]==list(MAPPING)
    assert len({p for r,g,p in ids})==16
    log('startup',gpu=gpu,rank=rank,world=dist.get_backend(),participants=ids)

def log(kind,**kwargs):
    raw_dir=os.environ.get('AX41_FOLD_LOG')
    if not raw_dir or os.environ.get('AX41_FOLD')!='1':
        return
    gpu=torch.cuda.current_device()
    r=dist.get_rank()
    assert gpu==MAPPING[r]
    folder=Path(raw_dir)
    record=dict(kind=kind,pp=r//2,cp=r%2,physical=gpu,pid=os.getpid(),alloc=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),peak=torch.cuda.max_memory_allocated(),
                free=torch.cuda.mem_get_info()[0],**kwargs)
    with (folder/f'fold{r}.jsonl').open('a')as fd:
        print(json.dumps(record,separators=(',',':')),file=fd)
def raw(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
def digest(t):
    return hashlib.sha256(raw(t).numpy().tobytes()).hexdigest()
def staged(t,group):
    assert dist.get_backend(group)=='gloo'
    return raw(t)
def received(t,group,src):
    assert dist.get_backend(group)=='gloo'
    stage=torch.empty(t.numel()*t.element_size(),dtype=torch.uint8,device='cpu')
    dist.irecv(stage,src=src,group=group).wait()
    t.copy_(stage.view(t.dtype).reshape(t.shape))
def inspect_payload(kind,boundary,batch,tensors):
    from . import fold_ipc
    if fold_ipc.channel is None or fold_ipc.channel.quiet:return
    rows={k:list(t.shape)for k,t in tensors.items()if isinstance(t,torch.Tensor)}
    # Hash actual source and restored GPU payloads, not a separate request.
    log(kind,boundary=boundary,prefix=list(batch.extend_prefix_lens_cpu),
        extend=list(batch.extend_seq_lens_cpu),sizes=rows,
        hashes={k:digest(tensors[k])for k in rows})
