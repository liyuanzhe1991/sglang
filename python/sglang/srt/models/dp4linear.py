"""Standalone b12x NVFP4 linear for bias-free, local 1017 projections.

Pass an original BF16 activation, and a maximum absolute activation computed
over a separate calibration set for that projection. Build once per weight.
"""

from dataclasses import dataclass
import os

import flashinfer
import torch


def unpack_weight(module):
    """Expand SGLang's plain E4M3 + unswizzled [N/32,K/32] scales."""
    w = module.weight.detach()
    if w.dtype == torch.bfloat16:
        return w
    assert w.dtype == torch.float8_e4m3fn, w.dtype
    assert not getattr(module, "aiter_bpreshuffled", False)
    assert getattr(module, "weight_scale_inv_shuffled", None) is None
    n, k = w.shape
    scale = module.weight_scale_inv.detach()
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e8m0fnu)
    assert scale.shape in [(n // 32, k // 32), (n, k // 32)], scale.shape
    assert n % 32 == k % 32 == 0 and scale.dtype in (
        torch.float32,
        torch.float8_e8m0fnu,
    )
    s = scale.float().view(scale.shape[0], 1, k // 32, 1)
    return (w.view(scale.shape[0], -1, k // 32, 32).float() * s).view(n, k).bfloat16()


def pack(x, multiplier):
    packed, sf = flashinfer.fp4_quantize(
        x.contiguous(),
        multiplier,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
        is_sf_8x4_layout=False,
    )
    assert packed.dtype == torch.uint8 and packed.shape == (x.shape[0], x.shape[1] // 2)
    assert sf.numel() == ((x.shape[0] + 127) // 128 * 128) * (x.shape[1] // 16)
    return packed, sf.view(torch.float8_e4m3fn)


@dataclass(frozen=True)
class Nvfp4Linear:
    weight: torch.Tensor
    scales: torch.Tensor
    a_mul: torch.Tensor
    w_mul: torch.Tensor
    alpha: torch.Tensor
    groups: int

    @staticmethod
    @torch.no_grad()
    def prepare(w, activation_amax):
        # 2d [out,in] or wo_a [group,out,in], one global scale per weight tensor.
        assert w.is_cuda and w.dtype == torch.bfloat16 and w.ndim in (2, 3)
        groups = w.shape[0] if w.ndim == 3 else 1
        assert w.shape[-1] % 64 == 0 and (groups == 1 or w.shape[1] % 128 == 0)
        am = torch.as_tensor(
            activation_amax, dtype=torch.float32, device=w.device
        ).reshape(1)
        lo, hi = torch.aminmax(w)
        wm = torch.maximum(-lo, hi).float().reshape(1)
        assert ((am > 0) & (wm > 0) & torch.isfinite(am) & torch.isfinite(wm)).item()
        a_mul, w_mul = 2688.0 / am, 2688.0 / wm
        weight, scales = pack(w.reshape(-1, w.shape[-1]), w_mul)
        return Nvfp4Linear(
            weight, scales, a_mul, w_mul, (a_mul * w_mul).reciprocal(), groups
        )

    def select_backend(self, w: torch.Tensor | None = None) -> str:
        wt = self.weight if w is None else w
        # T23 verified on SM120 (RTX 6000D): for wide-K / small-N projections
        # like wo_b (N=5120, K=8192 -> w.shape=(5120, 4096)), b12x launches only
        # 40/156 SMs (35.4us/L) whereas cute-dsl achieves 24.7us/L (-10.75us/L,
        # 0 bit diffs on real checkpoint weights M=6/12/15/18 -> -0.372 ms/step).
        use_cute = (
            os.environ.get("AX41_D_WOB_CUTEDSL", "1") == "1"
            and wt.ndim == 2
            and wt.shape[0] <= 8192
            and wt.shape[1] >= 2048
        )
        return "cute-dsl" if use_cute else "b12x"

    def _gemm(self, a, a_sf, w, w_sf, backend: str | None = None):
        if backend is None:
            backend = self.select_backend(w)
        return flashinfer.mm_fp4(
            a,
            w.t(),
            a_sf,
            w_sf.t(),
            self.alpha,
            torch.bfloat16,
            block_size=16,
            use_nvfp4=True,
            backend=backend,
        )

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.shape[-1] == 2 * self.weight.shape[-1]
        if self.groups == 1:
            assert x.ndim == 2
            return self._gemm(*pack(x, self.a_mul), self.weight, self.scales)
        # wo_a has eight independent matrix products. Pack all rows at once
        # when the swizzled activation scale tiles already end on a boundary.
        m, g, k = x.shape
        assert g == self.groups
        xt = x.transpose(0, 1).contiguous()
        if m % 128 == 0:
            a, s = pack(xt.view(g * m, k), self.a_mul)
            inputs = zip(a.chunk(g), s.chunk(g))
        else:
            inputs = (pack(t, self.a_mul) for t in xt.unbind())
        ys = [
            self._gemm(a, s, w, ws)
            for (a, s), w, ws in zip(inputs, self.weight.chunk(g), self.scales.chunk(g))
        ]
        return torch.stack(ys, dim=1)
