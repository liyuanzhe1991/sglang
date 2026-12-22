# SM120 skinny-M GEMM with FP8 (e4m3) weights and BF16 activations (W8A16), M <= 64.
# Source of truth: ~/work/skinny_bf16 on the jump host (csrc/skinny_bf16.cu, bench.py). Kernel: swap-AB mma.sync m16n8k16
# bf16, weights streamed from fragment-ordered e4m3 with one fp32 scale per 128 x 128 block and converted exactly to bf16
# in registers; stream-K with a fixed-order last-CTA reduction (deterministic); PDL. No activation quantization and no
# separate reduction kernel: one launch per linear. Engine switch: SGLANG_X_SKINNY_W8=1 (unquant.py).
import os
import threading

import torch

MAX_M = 64
_mod = None
_lock = threading.Lock()


def _ext():
    global _mod
    if _mod is None:
        with _lock:
            if _mod is None:
                from torch.utils.cpp_extension import load

                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skinny_w8.cu")
                build = os.environ.get("SGLANG_X_SKINNY_W8_BUILD_DIR")
                if build:
                    os.makedirs(build, exist_ok=True)
                _mod = load(name="sm120_skinny_w8_ext", sources=[src], build_directory=build or None, verbose=False,
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a", "--use_fast_math"])
    return _mod


class SkinnyW8Weight:
    __slots__ = ("wq", "wsc", "N", "K")

    def __init__(self, wq, wsc, N, K):
        self.wq, self.wsc, self.N, self.K = wq, wsc, N, K


def supported(N: int, K: int) -> bool:
    return K % 128 == 0 and N % 4 == 0


def prepare_weight(w: torch.Tensor) -> SkinnyW8Weight:
    """bf16 [N, K] -> e4m3 in fragment order [R][KB][warp 8][q 4][g 8][c 4][s 2][p 2][h 2][e 2] from natural
    (row = r*128 + warp*16 + h*8 + g, k = kb*128 + (2q+s)*16 + 4c + 2p + e) and fp32 amax/448 scales per 128 x 128 block."""
    N, K = w.shape
    assert supported(N, K) and w.dtype == torch.bfloat16
    _ext()  # build once, at weight load (not during graph capture)
    R, KB = (N + 127) // 128, K // 128
    wp = w.float()
    if R * 128 != N:
        wp = torch.cat([wp, wp.new_zeros(R * 128 - N, K)])
    b = wp.view(R, 128, KB, 128)
    sc = (b.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    q = (b / sc[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(R * 128, K)
    del b, wp
    qp = q.view(torch.uint8).view(R, 8, 2, 8, KB, 4, 2, 4, 2, 2).permute(0, 4, 1, 5, 3, 7, 6, 8, 2, 9).contiguous().view(-1)
    return SkinnyW8Weight(qp, sc.contiguous().view(-1), N, K)


_bufs = {}
_sms = {}


def _grid(dev_index: int, N: int, K: int):
    sms = _sms.get(dev_index)
    if sms is None:
        sms = _sms[dev_index] = torch.cuda.get_device_properties(dev_index).multi_processor_count
    units = (N + 127) // 128 * (K // 128)
    return max(1, min(sms, -(-units // 4))), sms


def gemm(x: torch.Tensor, w: SkinnyW8Weight, out: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16 (unit stride in K, 16-B aligned rows), out [M, N] bf16 contiguous, 1 <= M <= 64."""
    dev = x.device.index
    grid, sms = _grid(dev, w.N, w.K)
    stream = torch.cuda.current_stream().cuda_stream
    b = _bufs.get((dev, stream))
    if b is None:  # per stream: the stream-K partials and tile counters (counters reset themselves)
        b = (torch.empty(2 * sms * MAX_M * 128, device=x.device, dtype=torch.float32),
             torch.zeros(4096, device=x.device, dtype=torch.int32))
        _bufs[(dev, stream)] = b
    _ext().gemm(x, w.wq, w.wsc, out, b[0], b[1], w.N, w.K, grid, True, 1)
    return out


def applies(x: torch.Tensor, w: SkinnyW8Weight) -> bool:
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[-1] != w.K:
        return False
    m = x.numel() // w.K
    return 1 <= m <= MAX_M


def linear(x: torch.Tensor, w: SkinnyW8Weight, bias=None, out=None) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
        x2 = x2.contiguous()
    M = x2.shape[0]
    if out is None:
        out = torch.empty(M, w.N, device=x.device, dtype=torch.bfloat16)
    gemm(x2, w, out.view(M, w.N))
    if bias is not None:
        out.add_(bias)
    return out.view(*x.shape[:-1], w.N)


def linear_chunked(x: torch.Tensor, w: SkinnyW8Weight) -> torch.Tensor:
    """Any row count, in 64-row chunks (for the drafter candidate head: rows = requests x block)."""
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
        x2 = x2.contiguous()
    M = x2.shape[0]
    out = torch.empty(M, w.N, device=x.device, dtype=torch.bfloat16)
    for m0 in range(0, M, MAX_M):
        m1 = min(M, m0 + MAX_M)
        gemm(x2[m0:m1], w, out[m0:m1])
    return out.view(*x.shape[:-1], w.N)
