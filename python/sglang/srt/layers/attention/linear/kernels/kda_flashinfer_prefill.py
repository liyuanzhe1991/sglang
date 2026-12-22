"""FlashInfer 0.7 CuTe DSL KDA prefill with radix-cache checkpoints."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.kda_input_pack import contiguous_kda_inputs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def build_flashinfer_kda_checkpoint_plan(
    forward_batch: ForwardBatch,
    metadata: ForwardMetadata,
    device: torch.device,
    chunk_size: int,
) -> None:
    """Plan scheduler-generated tracked boundaries, asserting their validity.

    Host track metadata follows build_prefill_track_plan's unaligned-row order.
    """
    extend_lens = forward_batch.extend_seq_lens_cpu
    track_lens = forward_batch.mamba_track_seqlens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    track_mask = forward_batch.mamba_prefill_track_mask_cpu

    checkpoint_counts = [length // chunk_size for length in extend_lens]
    checkpoint_starts = list(accumulate(checkpoint_counts, initial=0))
    # NOTE(kpham-sgl): FlashInfer GDN writes all periodic checkpoints for SGLang
    # to select from; FlashInfer KDA writes only mapped destinations (-1 skips).
    checkpoint_destinations = [-1] * checkpoint_starts[-1]
    num_tracked_checkpoints = 0
    for row, tracked in enumerate(track_mask):
        if not tracked:
            continue
        relative_track_len = track_lens[row] - prefix_lens[row]
        if relative_track_len % chunk_size == 0:
            continue
        completed_chunks = relative_track_len // chunk_size
        assert 0 < completed_chunks <= checkpoint_counts[row], (
            f"Invalid KDA checkpoint metadata: row={row}, "
            f"relative_track_len={relative_track_len}, extend_len={extend_lens[row]}, "
            f"chunk_size={chunk_size}"
        )
        checkpoint_destinations[checkpoint_starts[row] + completed_chunks - 1] = (
            num_tracked_checkpoints
        )
        num_tracked_checkpoints += 1

    assert num_tracked_checkpoints == metadata.track_ssm_h_batch_src.numel(), (
        "KDA checkpoint rows disagree with the prefill tracking metadata"
    )
    metadata.state_checkpoint_cu_starts = torch.tensor(
        checkpoint_starts, dtype=torch.int64, device=device
    )
    metadata.num_state_checkpoints = num_tracked_checkpoints
    metadata.state_checkpoint_every_n_tokens = chunk_size
    metadata.state_checkpoint_indices = torch.tensor(
        checkpoint_destinations, dtype=torch.int32, device=device
    )


class FlashInferKDAPrefillKernel(LinearAttnKernelBase):
    """Execute KDA prefill; FlashInfer validates the tensor contract."""

    uses_state_checkpoints = True
    # FlashInfer memoizes cu_seqlens host contents on tensor identity, but casts an
    # int32 one to a new int64 tensor per call; one int64 tensor per forward hits it.
    wants_int64_query_start_loc = True
    supports_track_state_snapshot = True
    supports_safe_gate = True

    def __init__(self):
        import os

        allowed = [(10, 0), (10, 3)]
        if os.getenv("SGLANG_X_KDA_PREFILL_SM120", "0") == "1":
            # FlashInfer 0.7.4 ships an SM120 prefill backend behind the same public entry.
            allowed.append((12, 0))
        if torch.cuda.get_device_capability() not in allowed:
            raise ValueError("FlashInfer KDA prefill requires SM100 or SM103")
        self._sm120 = torch.cuda.get_device_capability() == (12, 0)
        if self._sm120:
            # The SM120 backend memoizes flat views of the call's tensors (256 entries by
            # default); with prefill-sized activations that pins tens of GB. A serving
            # forward never passes the same activation tensor twice, so keep one call's worth.
            _x_sm120_bound_caches()
        from flashinfer import kda

        self._recurrent_kda = kda.recurrent_kda
        # Older FlashInfer installations retain the eager BCG break.
        self.prefill_graph_wrapper_cls = getattr(
            kda, "RecurrentKDAPrefillWrapper", None
        )

    def decode(self, *args, **kwargs):
        raise NotImplementedError("FlashInferKDAPrefillKernel is prefill-only")

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        query_start_loc_i64: Optional[torch.Tensor] = None,
        return_intermediate_states: bool = False,
        state_checkpoint_cu_starts: Optional[torch.Tensor] = None,
        num_state_checkpoints: int = 0,
        state_checkpoint_every_n_tokens: int = 0,
        state_checkpoint_indices: Optional[torch.Tensor] = None,
        track_ssm_h_batch_src: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._sm120:
            return self._extend_sm120(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=(
                    query_start_loc
                    if query_start_loc_i64 is None
                    else query_start_loc_i64
                ),
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                return_intermediate_states=return_intermediate_states,
                state_checkpoint_cu_starts=state_checkpoint_cu_starts,
                num_state_checkpoints=num_state_checkpoints,
                state_checkpoint_every_n_tokens=state_checkpoint_every_n_tokens,
                state_checkpoint_indices=state_checkpoint_indices,
                track_ssm_h_batch_src=track_ssm_h_batch_src,
                track_state=kwargs.get("track_state"),
            )
        needs_checkpoint = (
            return_intermediate_states and kwargs.get("track_state") is not None
        )
        checkpoints = (
            ssm_states.new_empty((num_state_checkpoints, *ssm_states.shape[1:]))
            if needs_checkpoint
            else None
        )
        q, k, v, g, beta = contiguous_kda_inputs(
            q, k, v, g[:, : q.shape[1]], beta[:, : q.shape[1]]
        )
        result = self._recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log.reshape(-1).float().contiguous(),
            # FlashInfer's grouped-CTA recurrent kernel (extends with a cached prefix)
            # indexes dt_bias as a flat [H*K] tensor and asserts a unit leading stride.
            dt_bias=dt_bias.reshape(-1).float().contiguous(),
            initial_state=ssm_states,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=(
                query_start_loc if query_start_loc_i64 is None else query_start_loc_i64
            ),
            ssm_state_indices=cache_indices.to(torch.int32),
            beta_is_logit=True,
            state_checkpoints=checkpoints,
            checkpoint_cu_starts=(
                state_checkpoint_cu_starts if needs_checkpoint else None
            ),
            checkpoint_state_indices=(
                state_checkpoint_indices if needs_checkpoint else None
            ),
            checkpoint_every_n_tokens=(
                state_checkpoint_every_n_tokens if needs_checkpoint else 0
            ),
            backend="cute-dsl",
        )
        if needs_checkpoint:
            kwargs["track_state"][track_ssm_h_batch_src] = checkpoints.float()
        output = result[0]
        return (output, None) if return_intermediate_states else output


def _x_sm120_extend(
    self,
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log,
    dt_bias,
    lower_bound,
    return_intermediate_states,
    state_checkpoint_cu_starts,
    num_state_checkpoints,
    state_checkpoint_every_n_tokens,
    state_checkpoint_indices,
    track_ssm_h_batch_src,
    track_state,
):
    """KDA prefill through FlashInfer's SM120 backend.

    That backend takes one BF16 state per sequence (no state pool) and writes no periodic
    checkpoints. The pool rows are therefore gathered to BF16 for the call and written back
    afterwards, and a sequence with a tracked chunk boundary is run in two (or more) calls
    split at the boundary, whose state is the checkpoint.
    """
    q, k, v, g, beta = contiguous_kda_inputs(
        q, k, v, g[:, : q.shape[1]], beta[:, : q.shape[1]]
    )
    a_log = A_log.reshape(-1).float().contiguous()
    bias = dt_bias.reshape(-1).float().contiguous()
    idx = cache_indices.long()
    state = ssm_states[idx].to(torch.bfloat16).contiguous()
    out = torch.empty_like(v)
    needs_checkpoint = return_intermediate_states and track_state is not None

    def call(sl, st, cu):
        # FlashInfer updates a supplied initial_state in place.
        self._recurrent_kda(
            q=q[:, sl],
            k=k[:, sl],
            v=v[:, sl],
            g=g[:, sl],
            beta=beta[:, sl],
            A_log=a_log,
            dt_bias=bias,
            initial_state=st,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=cu,
            beta_is_logit=True,
            output=out[:, sl],
            backend="cute-dsl",
        )

    num_seqs = idx.numel()
    if not needs_checkpoint or num_state_checkpoints == 0:
        call(slice(None), state, query_start_loc if num_seqs > 1 else None)
        checkpoints = None
    else:
        bounds, starts, dests = _x_host_lists(
            query_start_loc, state_checkpoint_cu_starts, state_checkpoint_indices
        )
        every = int(state_checkpoint_every_n_tokens)
        checkpoints = ssm_states.new_empty(
            (num_state_checkpoints, *ssm_states.shape[1:])
        )
        for row in range(num_seqs):
            lo, hi = bounds[row], bounds[row + 1]
            st = state[row : row + 1]
            cur = lo
            for c in range(starts[row], starts[row + 1]):
                if dests[c] < 0:
                    continue
                cut = lo + (c - starts[row] + 1) * every
                if cut > cur:
                    call(slice(cur, cut), st, None)
                    cur = cut
                checkpoints[dests[c]] = st[0].to(checkpoints.dtype)
            if hi > cur:
                call(slice(cur, hi), st, None)
    _x_sm120_bound_caches()
    ssm_states[idx] = state.to(ssm_states.dtype)
    if checkpoints is not None:
        track_state[track_ssm_h_batch_src] = checkpoints.float()
    return (out, None) if return_intermediate_states else out


FlashInferKDAPrefillKernel._extend_sm120 = _x_sm120_extend


# SGLANG_X_KDA_HOST_SYNC_FIX (default off until the engine A/B): every KDA layer of a forward passes the same metadata tensors, so their
# host copies (three .tolist() syncs per layer in the checkpoint branch) are taken once per forward. The cache keeps
# the tensors themselves (identity + version check), so a later forward's new tensors can never alias an old entry.
_X_HOST_SYNC_FIX = __import__("os").getenv("SGLANG_X_KDA_HOST_SYNC_FIX", "0") == "1"
_x_host_lists_cache: list = []  # [(tensors, versions, lists)] -- the current forward's entry only


def _x_host_lists(*tensors):
    if not _X_HOST_SYNC_FIX:
        return tuple(t.tolist() for t in tensors)
    versions = tuple(t._version for t in tensors)
    if _x_host_lists_cache:
        cached, cached_versions, lists = _x_host_lists_cache[0]
        if all(a is b for a, b in zip(cached, tensors)) and cached_versions == versions:
            return lists
    lists = tuple(t.tolist() for t in tensors)
    _x_host_lists_cache[:] = [(tensors, versions, lists)]
    return lists


def _x_install_chunk_table_memo() -> None:
    """FlashInfer's SM120 decomp plan builds its chunk tables (cu_seqlens, cu_chunks, chunk_to_seq) from host offsets
    with three blocking torch.tensor(..., device=cuda) copies, and without a workspace it does so on every call --
    there is no cache on that path. KDA layers of one forward (and the per-segment calls of tracked sequences) repeat
    the same offsets, so memoize the tables by content. Same contents, same tensors read: results are unchanged."""
    import collections
    import sys

    mod = sys.modules.get("flashinfer.kda_kernels.sm120_prefill.decomp")
    if mod is None or getattr(mod, "_x_chunk_table_memo", False) or not hasattr(mod, "chunk_tables"):
        return
    orig = mod.chunk_tables
    capturing = getattr(mod, "capturing", lambda: False)
    memo: collections.OrderedDict = collections.OrderedDict()

    def chunk_tables(offsets, device, resources=None):
        if resources is not None or capturing():
            return orig(offsets, device, resources)
        key = (tuple(offsets.host), str(torch.device(device)))
        meta = memo.get(key)
        if meta is None:
            meta = orig(offsets, device, resources)
            memo[key] = meta
            if len(memo) > 256:
                memo.popitem(last=False)
        else:
            memo.move_to_end(key)
        return meta

    mod.chunk_tables = chunk_tables
    mod._x_chunk_table_memo = True


def _x_install_nonblocking_staging() -> None:
    """FlashInfer's SM120 runtime.upload_bytes keeps one pinned staging buffer per payload size and, before reusing it,
    waits for that buffer's previous H2D copy (event.synchronize()). The descriptor uploads repeat the same sizes every
    KDA layer, so the host can never run more than about one layer ahead of the GPU. Take a fresh pinned buffer when
    the cached one is still in flight instead of waiting (PyTorch's host allocator keeps a pinned block alive until the
    copies recorded on it complete). The bytes uploaded are the same."""
    import sys

    base = "flashinfer.kda_kernels.sm120_prefill"
    rt = sys.modules.get(base + ".runtime")
    if rt is None or getattr(rt, "_x_nonblocking_staging", False) or not hasattr(rt, "upload_bytes"):
        return
    orig = rt.upload_bytes

    def upload_bytes(payload, device):
        if device.type != "cuda" or not torch.cuda.is_available() or rt.capturing():
            return orig(payload, device)
        size = len(payload)
        with rt._PINNED_STAGING_LOCK:
            entry = rt._PINNED_STAGING.get(size)
            if entry is not None and entry[1] is not None and not entry[1].query():
                rt._PINNED_STAGING.pop(size)  # still in flight: leave it to the allocator, stage in a fresh buffer
        return orig(payload, device)

    for name in (base, base + ".runtime", base + ".decomp", base + ".fused"):
        m = sys.modules.get(name)
        if m is not None and getattr(m, "upload_bytes", None) is orig:
            m.upload_bytes = upload_bytes
    rt._x_nonblocking_staging = True


_X_FUSED_UPLOAD_STAGING = __import__("os").getenv("SGLANG_X_KDA_FUSED_UPLOAD_STAGING", "0") == "1"


def _x_install_fused_upload_staging() -> None:
    """SGLANG_X_KDA_FUSED_UPLOAD_STAGING=1: the fused kernel's build_upload copies its descriptor bytes to the device with a
    blocking .to(device) from pageable memory, which waits for all GPU work queued before it -- once per KDA layer on every
    descriptor-cache miss. Stage the same bytes through runtime.upload_bytes (pinned, non-blocking) instead. Encoding,
    de-duplication, alignment check and the returned object are the original's."""
    import sys

    base = "flashinfer.kda_kernels.sm120_prefill"
    fused = sys.modules.get(base + ".fused")
    rt = sys.modules.get(base + ".runtime")
    if fused is None or rt is None or getattr(fused, "_x_upload_staging", False):
        return
    if not all(hasattr(fused, n) for n in ("build_upload", "DESCRIPTOR_ROLES", "DESCRIPTOR_BYTES", "DESCRIPTOR_ALIGN", "TensorMapUpload")) or not hasattr(rt, "upload_bytes"):
        return
    orig = fused.build_upload

    def build_upload(specs, device):
        if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available() or rt.capturing():
            return orig(specs, device)
        blobs = []
        slot_of = {}
        role_slot = {}
        for role in fused.DESCRIPTOR_ROLES:
            spec = specs.get(role)
            if spec is None:
                continue
            slot = slot_of.get(spec)
            if slot is None:
                slot = len(blobs)
                slot_of[spec] = slot
                blobs.append(spec.encode())
            role_slot[role] = slot
        if not blobs:
            return orig(specs, device)
        packed = bytearray()
        for blob in blobs:
            packed += blob
        storage = rt.upload_bytes(packed, device)
        ptr = storage.data_ptr()
        if ptr % fused.DESCRIPTOR_ALIGN:
            return orig(specs, device)
        addresses = {role: ptr + slot * fused.DESCRIPTOR_BYTES for role, slot in role_slot.items()}
        return fused.TensorMapUpload(storage=storage, addresses=addresses, specs=dict(specs))

    fused.build_upload = build_upload
    fused._x_upload_staging = True
    print("[X KDA] fused upload staging installed (non-blocking descriptor upload)", flush=True)


_x_sm120_bounded: set = set()


def _x_sm120_bound_caches() -> None:
    """Shrink the SM120 backend's memo caches (flat views, call plans, descriptors).

    They are sized for a caller that reuses its buffers; a serving forward passes fresh
    prefill-sized activations every time, so the default sizes pin tens of GB of them. The
    variant modules load lazily, hence the repeated (cheap) check.
    """
    import sys

    if _X_HOST_SYNC_FIX:
        _x_install_chunk_table_memo()
        _x_install_nonblocking_staging()
    if _X_FUSED_UPLOAD_STAGING:
        _x_install_fused_upload_staging()
    base = "flashinfer.kda_kernels.sm120_prefill"
    for name, attrs in (
        (base, {"RESOLVED_CALL_MAX_ENTRIES": 1}),
        (base + ".runtime", {"FLAT_VIEW_MAX_ENTRIES": 12}),
        (base + ".decomp", {"CALL_PLAN_MAX_ENTRIES": 1}),
        (base + ".fused", {"CALL_PLAN_MAX_ENTRIES": 1}),
    ):
        module = sys.modules.get(name)
        if module is None or name in _x_sm120_bounded:
            continue
        for attr, value in attrs.items():
            if hasattr(module, attr):
                setattr(module, attr, value)
        cache_cls = getattr(sys.modules.get(base + ".runtime"), "BoundedDeviceCache", None)
        if cache_cls is not None:
            for obj in vars(module).values():
                if isinstance(obj, cache_cls):
                    obj.max_entries = min(obj.max_entries, 4)
        _x_sm120_bounded.add(name)
