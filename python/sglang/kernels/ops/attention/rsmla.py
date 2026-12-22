"""Opt-in sparse MLA for folded CP2 P, native 256-token SWA plus optional C2."""
import ctypes as ct
import functools
from pathlib import Path

import torch

@functools.lru_cache(None)
def _library(device, dual):
    import flashinfer

    if flashinfer.__version__ != "0.7.4" or torch.cuda.get_device_capability(device) != (12, 0):
        return None
    path = Path(__file__).with_name("librsmla.so")
    if not path.is_file():
        return None
    ptr, i = ct.c_void_p, ct.c_int
    lib = ct.CDLL(str(path), mode=ct.RTLD_LOCAL)
    lib.setup.argtypes = [i, ptr]
    lib.call.argtypes = [ptr, i, ct.c_float, ptr, ptr, ptr, i, i, ptr, ptr, ptr, ptr, i, i, ptr, ptr, ptr]
    attrs = (i * 5)()
    rc = lib.setup(dual, attrs)
    if rc or attrs[3] != 120 or attrs[4] < 1:
        raise RuntimeError(f"rsmla setup failed rc={rc}, attrs={list(attrs)}")
    lib.attrs = tuple(attrs)
    return lib


def run(q, kv, ix, out, lse, sm_scale, length, sink, extra, ex, ex_length):
    """Return False to use the existing FlashInfer path for untested metadata."""
    n = q.shape[0]
    if n != 2048 or q.shape != (n, 64, 512) or not q.is_cuda:
        return False
    if torch.cuda.is_current_stream_capturing() or q.get_device() != torch.cuda.current_device():
        return False
    if type(sm_scale) is not float or length is None or sink is None:
        return False

    def dense(t, shape, dtype, alignment):
        return (t is not None and t.shape == shape and t.dtype == dtype
                and t.device == q.device and t.is_contiguous() and t.data_ptr() % alignment == 0)

    def cache(t, page, pitch):
        return (t is not None and t.ndim == 4 and t.shape[1:] == (page, 1, 584)
                and t.size(0) > 0 and t.dtype == torch.uint8 and t.device == q.device
                and t.stride(0) == pitch and t.stride(1) == 584 and t.stride(3) == 1
                and t.data_ptr() % 16 == 0)

    if not (dense(q, (n, 64, 512), torch.bfloat16, 16)
            and dense(out, (n, 64, 512), torch.bfloat16, 16)
            and dense(lse, (n, 64), torch.float32, 4)
            and dense(ix, (n, 128), torch.int32, 4)
            and dense(length, (n,), torch.int32, 4)
            and dense(sink, (64,), torch.float32, 4)
            and cache(kv, 256, 149760)):
        return False
    dual = extra is not None
    if dual:
        if not (cache(extra, 128, 74880) and dense(ex, (n, 512), torch.int32, 4)
                and dense(ex_length, (n,), torch.int32, 4)):
            return False
    elif ex is not None or ex_length is not None:
        return False

    lib = _library(q.get_device(), dual)
    if lib is None:
        return False
    rc = lib.call(torch.cuda.current_stream().cuda_stream, n, sm_scale, q.data_ptr(),
                  kv.data_ptr(), ix.data_ptr(), kv.stride(0), kv.size(1),
                  length.data_ptr(), sink.data_ptr(),
                  extra.data_ptr() if dual else None, ex.data_ptr() if dual else None,
                  extra.stride(0) if dual else 0, extra.size(1) if dual else 0,
                  ex_length.data_ptr() if dual else None,
                  out.data_ptr(), lse.data_ptr())
    if rc:
        raise RuntimeError(f"rsmla kernel launch failed with CUDA error {rc}")
    return True
