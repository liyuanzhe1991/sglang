# SM120 skinny-M block-FP8 GEMM (skinny_fp8.cu): out[M, N] = x[M, K] @ w[N, K]^T with the operands of the decode
# path's DeepGEMM call (block-FP8 weight with UE8M0 128 x 128 scales, activations quantized per token per 128 with UE8M0
# scales), M <= 192 per launch (larger M runs in 192-row chunks). Used by unquant.py under SGLANG_X_SKINNY_FP8.
import os
import threading

import torch

MAX_M = 192
_mod = None
_lock = threading.Lock()


def _ext():
    global _mod
    if _mod is None:
        with _lock:
            if _mod is None:
                from torch.utils.cpp_extension import load

                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skinny_fp8.cu")
                build = os.environ.get("SGLANG_X_SKINNY_FP8_BUILD_DIR")
                if build:
                    os.makedirs(build, exist_ok=True)
                _mod = load(name="sm120_skinny_fp8_ext", sources=[src], build_directory=build or None,
                            verbose=False,
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a",
                                               "--use_fast_math"])
    return _mod


class SkinnyWeight:
    __slots__ = ("wq", "wsc", "N", "K")

    def __init__(self, wq, wsc, N, K):
        self.wq, self.wsc, self.N, self.K = wq, wsc, N, K


def supported(N: int, K: int) -> bool:
    return K % 128 == 0 and N % 4 == 0  # epilogue stores 4 bf16 per n-group; rows are padded to 128 at load


def prepare_weight(w: torch.Tensor, s: torch.Tensor) -> SkinnyWeight:
    """w [N, K] float8_e4m3fn, s [ceil(N/128), K/128] fp32 powers of two (quant_weight_ue8m0). Fragment order
    [R][KB][warp 8][t 4][g 8][c 4][j 2][h 2][i 4] from natural (row = r*128 + w*16 + h*8 + g, k = kb*128 + t*32 + 8c + 4j + i)."""
    N, K = w.shape
    assert supported(N, K) and w.dtype == torch.float8_e4m3fn
    _ext()  # build once, at weight load (not during graph capture)
    R, KB = (N + 127) // 128, K // 128
    wp = w.view(torch.uint8)
    if R * 128 != N:
        wp = torch.cat([wp, wp.new_zeros(R * 128 - N, K)])
    wp = wp.view(R, 8, 2, 8, KB, 4, 4, 2, 4).permute(0, 4, 1, 5, 3, 6, 7, 2, 8).contiguous().view(-1)
    assert s.shape == (R, KB), (s.shape, R, KB)
    bits = s.float().contiguous().view(torch.int32)
    assert bool(((bits & 0x7FFFFF) == 0).all()), "weight scales must be powers of two (UE8M0)"
    wsc = ((bits >> 23) & 0xFF).to(torch.uint8).contiguous().view(-1)
    return SkinnyWeight(wp, wsc, N, K)


_bufs = {}
_sms = {}
_FUSEDQ = os.environ.get("SGLANG_X_SKINNY_FP8_FUSEDQ", "0") == "1"
# Shapes "NxK" that use the fused activation quant (it pays only where K is long and N large; RTX 6000D sweep at 40 rows:
# 3336x4096 20.8 -> 18.3 us; 1024x4096 / 512x4096 / 4096x2048 / 2048x1536 / 4096x1024 are faster two-step).
_FUSEDQ_SHAPES = frozenset(
    tuple(int(d) for d in v.split("x"))
    for v in os.environ.get("SGLANG_X_SKINNY_FP8_FUSEDQ_SHAPES", "3336x4096").split(",")
    if v.strip()
)
_UNITS_PER_CTA = int(os.environ.get("SGLANG_X_SKINNY_FP8_UPC", "0"))
_GRID_BY_K = os.environ.get("SGLANG_X_SKINNY_FP8_GRID_BY_K", "0") == "1"
_DEPTH = int(os.environ.get("SGLANG_X_SKINNY_FP8_DEPTH", "1"))
_xs_dummy = {}


def _empty_xs(dev):
    t = _xs_dummy.get(dev)
    if t is None:
        t = _xs_dummy[dev] = torch.zeros(1, device=dev, dtype=torch.float32)
    return t


def _grid(dev_index: int, N: int, K: int):
    sms = _sms.get(dev_index)
    if sms is None:
        sms = _sms[dev_index] = torch.cuda.get_device_properties(dev_index).multi_processor_count
    units = (N + 127) // 128 * (K // 128)
    if _UNITS_PER_CTA > 0:
        upc = _UNITS_PER_CTA
    elif _GRID_BY_K:
        # SGLANG_X_SKINNY_FP8_GRID_BY_K=1 (sweep at 40 rows, RTX 6000D 2026-11-30): short K needs more CTAs to pull
        # full bandwidth (4096x1024: 11.4 -> 7.9 us, 4096x256: 8.6 -> 2.8 us); long K keeps 5 units per CTA.
        kb = K // 128
        upc = 2 if kb <= 8 else (3 if kb <= 12 else 5)
    else:
        upc = 5
    return max(1, min(sms, -(-units // upc))), sms  # >= ~upc units per CTA (default 5, sweep: N = 1024)


def gemm(xq: torch.Tensor, xs: torch.Tensor, w: SkinnyWeight, out: torch.Tensor, fq: bool = False) -> torch.Tensor:
    """xq [M, K] e4m3 contiguous, xs [M, K/128] fp32 (UE8M0 values), out [M, N] bf16 contiguous, M <= 192.
    fq=True: xq is the BF16 activation itself and the kernel quantises it (xs is ignored)."""
    dev = xq.device.index
    grid, sms = _grid(dev, w.N, w.K)
    stream = torch.cuda.current_stream().cuda_stream
    b = _bufs.get((dev, stream))
    if b is None:  # per stream: the stream-K partials and tile counters (counters reset themselves)
        b = (torch.empty(2 * sms * MAX_M * 128, device=xq.device, dtype=torch.float32),
             torch.zeros(4096, device=xq.device, dtype=torch.int32))
        _bufs[(dev, stream)] = b
    _ext().gemm(xq, xs, w.wq, w.wsc, out, b[0], b[1], w.N, w.K, grid, True, _DEPTH, fq)
    return out


def linear(x: torch.Tensor, w: SkinnyWeight) -> torch.Tensor:
    """bf16 x [..., K] -> bf16 [..., N]; activation quant as the DeepGEMM path (per token per 128, UE8M0)."""
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

    x2 = x.view(-1, x.shape[-1])
    M = x2.shape[0]
    out = torch.empty(M, w.N, device=x.device, dtype=torch.bfloat16)
    if M > 0 and _FUSEDQ and M <= 64 and (w.N, w.K) in _FUSEDQ_SHAPES:
        # SGLANG_X_SKINNY_FP8_FUSEDQ=1: the kernel quantises x itself (bit-identical to the separate quant launch).
        x2 = x2.contiguous()
        for m0 in range(0, M, MAX_M):
            m1 = min(M, m0 + MAX_M)
            gemm(x2[m0:m1], _empty_xs(x2.device), w, out[m0:m1], fq=True)
    elif M > 0:
        xq, xs = sglang_per_token_group_quant_fp8(x2, 128, scale_ue8m0=True)
        for m0 in range(0, M, MAX_M):
            m1 = min(M, m0 + MAX_M)
            gemm(xq[m0:m1], xs[m0:m1], w, out[m0:m1])
    return out.view(*x.shape[:-1], w.N)
