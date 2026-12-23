"""Single-node eager CP2/EP2 prefill only. Dedicated receiver-owned CUDA inbox per edge."""
import ctypes as ct
import json,os,threading,time,secrets
from datetime import timedelta
from pathlib import Path
import torch

import torch.distributed as dist
from .fold_test import MAPPING, log

def _root():
    raw = os.environ.get("AX41_FOLD_LOG")
    return Path(raw) if raw else None


ROOT = _root()
KEY="__ax41_ipc_v1__"
ACK=38102
class Handle(ct.Structure):
    _fields_=[("bytes",ct.c_char*64)]
class Runtime:
    def __init__(self):
        path=next(x.split()[-1]for x in Path('/proc/self/maps').read_text().splitlines()
                  if '/libcudart.so.'in x and x.split()[-1].startswith('/'))
        self.lib=lib=ct.CDLL(path)
        v,p,N,I,U=ct.c_void_p,ct.POINTER,ct.c_size_t,ct.c_int,ct.c_uint
        for name,args in dict(cudaMalloc=[p(v),N],cudaFree=[v],cudaIpcGetMemHandle=[p(Handle),v],
              cudaIpcOpenMemHandle=[p(v),Handle,U],cudaIpcCloseMemHandle=[v],
              cudaMemcpyAsync=[v,v,N,I,v]).items():
            fn=getattr(lib,name);fn.argtypes=args;fn.restype=I
        lib.cudaGetErrorString.argtypes=[I];lib.cudaGetErrorString.restype=ct.c_char_p
    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        if rc:raise RuntimeError((name,rc,self.lib.cudaGetErrorString(rc)))
    def copy(self,dst,src,n,stream):
        if n:self.call("cudaMemcpyAsync",dst,src,n,3,stream.cuda_stream)

def aligned(n):return ((n+255)//256)*256
def fold_ipc_large_chunk_enabled():
    return os.environ.get("SGLANG_FOLD_IPC_LARGE_CHUNK", "0").lower() in ("1", "true")

def boundary_bytes(r,small):
    r=r//2
    if r==0:return 0
    _scale = max(1, int(os.environ.get("AX41_FOLD_IPC_SCALE", "1")))
    if small:
        return 2 * 2**20
    if fold_ipc_large_chunk_enabled():
        # Unlock chunk=8192 on Folded PP=8 CP=2: at 4096 local tokens/rank, mHC 4-stream
        # hidden_states alone is 160 MiB plus KV/index/sparse_raw (~20-32 MiB), so raise
        # PP0..3 inbox 96 -> 192 MiB (and PP4..7 tail inbox 24 -> 48 MiB).
        base_mb = 192 if r <= 4 else 48
    else:
        base_mb = 96 if r <= 4 else 24
    return base_mb * _scale * 2**20

class Inbox:
    def __init__(self,small):
        self.rank=r=dist.get_rank()
        self.dev=MAPPING[r]
        assert dist.get_world_size()==16 and torch.cuda.current_device()==self.dev
        assert dist.get_backend()=='gloo'
        self.pg=dist.new_group(ranks=list(range(16)),backend='gloo',timeout=timedelta(seconds=100))
        self.runtime=Runtime()
        self.ptr=ct.c_void_p()
        self.remote=ct.c_void_p()
        self.sent=self.got=0
        self.quiet=os.environ.get("AX41_FOLD_DEBUG")!="1"
        self.pending=None
        self.lock=threading.RLock()
        self.closed=False
        self.failed=False
        self.use_ready=os.environ.get("AX41_PP_IPC_READY")=="1"
        self.ready=self.peer_ready=None
        self.published=self.waited=0
        self.sources=()
        # One inbox and one event per outgoing PP0..3 edge. The existing
        # synchronous read ACK is the generation boundary on EVERY stream.
        if self.use_ready and r<8:
            self.ready=torch.cuda.Event(interprocess=True)
        self.size=boundary_bytes(r,small)
        self.target_size=boundary_bytes(r+2,small) if r<14 else 0
        handle=Handle()
        if r>=2:
            self.runtime.call("cudaMalloc",ct.byref(self.ptr),self.size)
            self.runtime.call("cudaIpcGetMemHandle",ct.byref(handle),self.ptr)
        all_meta=[None]*16
        dist.all_gather_object(all_meta,(self.dev,bytes(handle),secrets.randbits(50)),group=self.pg)
        self.epoch=all_meta[r%2][2]
        if r<14:
            device,other,_=all_meta[r+2]
            assert device==MAPPING[r+2]
            if device!=self.dev:
                assert torch.cuda.can_device_access_peer(self.dev,device)
            self.runtime.call("cudaIpcOpenMemHandle",ct.byref(self.remote),Handle.from_buffer_copy(other),1)
        if self.use_ready:
            handles=[None]*16
            handle=self.ready.ipc_handle() if self.ready is not None else None
            dist.all_gather_object(handles,handle,group=self.pg)
            if 2<=r<10:
                self.peer_ready=torch.cuda.Event.from_ipc_handle(self.dev,handles[r-2])
        dist.barrier(group=self.pg)
        log('ipc_open',inbox=self.size,peer=MAPPING[r+2]if r<14 else -1,epoch=self.epoch)
    def drain(self):
        if self.failed:
            raise RuntimeError("IPC channel failed")
        if self.pending is not None:
            work,answer,seq=self.pending
            # A timeout, negative acknowledgement or the wrong generation
            # must never authorize a new write or re-record of the event.
            self.failed=True
            if not work.wait():
                raise TimeoutError("IPC release timed out")
            if answer.tolist()!=[self.epoch,seq,self.rank+2]:
                raise RuntimeError("unexpected IPC release")
            self.pending=None
            self.sources=()
            self.failed=False
    def transmit(self,tensors,dst):
        with self.lock:
            if self.closed or self.failed or dst!=self.rank+2 or dst>=16:
                raise RuntimeError("IPC sender closed, failed or wrong peer")
            self.drain()
            stream=torch.cuda.current_stream()
            if sum(aligned(x.nbytes) for x in tensors)>self.target_size:raise ValueError("IPC payload too large")
            if stream.device.index!=self.dev:
                raise RuntimeError("wrong IPC send device")
            use_ready=self.use_ready and self.rank<8
            self.failed=True
            keep=[]
            offset=0
            for t in tensors:
                assert t.is_cuda and t.device.index==self.dev
                if use_ready:
                    t.record_stream(stream)
                x=t.contiguous();keep.append(x)
                if use_ready and x is not t:
                    x.record_stream(stream)
                size=x.numel()*x.element_size()
                assert offset+size<=self.target_size,(offset,size,self.target_size)
                self.runtime.copy(self.remote.value+offset,x.data_ptr(),size,stream)
                offset+=aligned(size)
            if use_ready:
                # Retain original storages and contiguous temporaries through
                # the ACK, in addition to allocator stream tracking on failure.
                self.sources=tuple(tensors)+tuple(keep)
                self.ready.record(stream)
                self.published+=1
            else:
                stream.synchronize()
            self.sent+=1
            recv=torch.empty(3,dtype=torch.int64,device='cpu')
            self.pending=(dist.irecv(recv,src=dst,group=self.pg,tag=ACK),recv,self.sent)
            if not self.quiet:log('ipc_send',dst=dst,gen=self.sent,span=offset)
            self.failed=False
            header=(self.epoch,self.sent,self.rank,offset)
            return header+("ready",) if use_ready else header
    def receive(self,meta,src):
        with self.lock:
            if self.closed or self.failed or self.rank<2:
                raise RuntimeError("IPC receiver closed or failed")
            self.failed=True
            header,fields=meta
            use_ready=self.use_ready and self.rank<10
            if header[4:] != (("ready",) if use_ready else ()):
                raise RuntimeError("inconsistent IPC publication protocol")
            epoch,seq,origin,length=header[:4]
            if self.closed or epoch!=self.epoch or origin!=src or src!=self.rank-2 or seq!=self.got+1 or length>self.size:
                raise RuntimeError('stale or out-of-order CUDA IPC generation')
            stream=torch.cuda.current_stream()
            if stream.device.index!=self.dev:
                raise RuntimeError("wrong IPC receive device")
            if use_ready:
                # A descriptor is sent only after the peer has issued record().
                # No later record is possible until our D2D copies complete.
                stream.wait_event(self.peer_ready)
                self.waited+=1
            result={}
            offset=0
            for key,dtype,shape in fields:
                assert key not in result
                x=torch.empty(shape,dtype=dtype,device=self.dev)
                size=x.numel()*x.element_size()
                assert offset+size<=self.size
                self.runtime.copy(x.data_ptr(),self.ptr.value+offset,size,stream)
                result[key]=x;offset+=aligned(size)
            assert offset==length
            stream.synchronize() # a private destination now owns each tensor
            self.got=seq
            ack=torch.tensor([epoch,seq,self.rank],dtype=torch.int64,device='cpu')
            dist.send(ack,dst=src,group=self.pg,tag=ACK)
            if not self.quiet:log('ipc_recv',src=src,gen=seq,span=offset)
            self.failed=False
            return result
    def close(self):
        with self.lock:
            if self.closed:
                raise RuntimeError("IPC channel closed")
            self.closed=True
            if self.failed:
                # Unknown completion. Do not free or permit a retry. The
                # bounded job supervisor must tear down the failed group.
                raise RuntimeError("unresolved IPC release")
            if self.pending is not None:
                self.drain()
            torch.cuda.synchronize()
            dist.barrier(group=self.pg)
            self.peer_ready=None
            if self.remote.value:self.runtime.call("cudaIpcCloseMemHandle",self.remote)
            dist.barrier(group=self.pg)
            self.ready=None
            self.sources=()
            if self.ptr.value:self.runtime.call("cudaFree",self.ptr)
            dist.barrier(group=self.pg)
            from . import fold_pair
            fold_pair.pair.close()
            log('ipc_close',sent=self.sent,got=self.got,published=self.published,waited=self.waited,failed=self.failed)
    def watch(self):
        torch.cuda.set_device(self.dev)
        from . import cp2_ag
        while True:
            cp2_ag.control(self.rank,self.sent,self.got)
            root=_root()
            if root is not None:
                if (root/'CLOSE').exists():
                    self.close()
                    (root/f'closed{self.rank}').write_text('ok\n')
                    return
                if (root/'QUIET').exists() and not (root/f'quiet{self.rank}').exists():
                    with self.lock:
                        self.drain()
                        self.quiet=True
                        (root/f'quiet{self.rank}').write_text(str(self.sent)+'\n')
            time.sleep(.08)
channel=None
def initialize(small=False):
    global channel
    assert channel is None
    channel=Inbox(small)
    from . import fold_pair
    fold_pair.initialize(channel.runtime,small)
    if not small:threading.Thread(target=channel.watch,daemon=True).start()
    return channel

def put(tensor_dict,dst):
    tensors=[]
    fields=[]
    for key,x in tensor_dict.items():
        if key=='__msg_type__':
            assert x=='proxy'
            continue
        assert isinstance(x,torch.Tensor) and x.is_cuda
        fields.append((key,x.dtype,tuple(x.shape)))
        tensors.append(x)
    return channel.transmit(tensors,dst),fields
def get(meta,src):
    payload=channel.receive(meta,src)
    payload['__msg_type__']='proxy'
    return payload
