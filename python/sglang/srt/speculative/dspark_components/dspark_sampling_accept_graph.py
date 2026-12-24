"""CUDA graphs of the temperature-sampling verify accept of static DSpark decode steps
(SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH).

The static verify graph folds only the greedy accept (DsparkVerifyEpilogue). On an
all-sampled step the rest ran eagerly after the replay: the draft and target softmax,
the rejection kernel, the bonus gather, the accept-site TP broadcast, the engram
history commit, the future relay and the target-hidden KV commit. This module captures
that region once per verify-graph batch size and replays it right after the verify
graph.

The region reads the verify graph's static inputs and outputs (``static_io``) and the
draft sampler's static buffers, which hold this step's values after both replays, so a
replay stages nothing. Its accept outputs land in the epilogue's static accept buffers,
like the greedy fold. Per key the first step runs eagerly (it compiles kernels and warms
allocations), the second captures, later steps replay. The uniform draws come from
torch's default generator, whose graph-safe offsets make a replay draw what the eager
accept draws at the same generator state; with block-wise rejection they come from the
worker's one RejectionNoise, whose device step counter a replay advances like an eager
call. The DSPARK_ACCEPT_SAMPLE broadcast stays in
the region (pynccl inside the graph), so TP ranks agree as in the eager path. With the
deferred draft KV store, the verify graph already joined this step's projection, so
the region stages the stores from it.

The caller routes only all-sampled steps without top-k / top-p, logit adjustments or
grammar; everything else keeps the eager accept. Under SGLANG_SIMULATE_ACC_LEN the region
draws the bonus at the simulated row from the buffers the caller stages with
begin_sim_bonus.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import RejectionNoise
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    AcceptOuts,
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    accept_draft_tokens,
    build_accept_outs,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

logger = logging.getLogger(__name__)


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """The SamplingBatchInfo fields the sampling accept reads, for an all-sampled
    batch without top-k / top-p."""

    temperatures: torch.Tensor
    is_all_greedy: bool = False
    is_any_greedy: bool = False
    need_top_k_sampling: bool = False
    need_top_p_sampling: bool = False


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
) -> Optional[torch.Tensor]:
    """The eager sampling accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    params = draft_sampler.params
    draft_tokens = io.candidates[:, 1:]
    draft_block = DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        ),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=draft_sampler.greedy_draft,
    )
    correct_len, bonus, cap_trim_lens = accept_draft_tokens(
        candidates=io.candidates,
        target_logits=io.logits,
        draft_block=draft_block,
        # params.temperatures is the batch's, clamped at 1e-5 (resolve_draft_params).
        sampling_info=GraphSamplingInfo(temperatures=params.temperatures[:bs]),
        draft_input=None,
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        block_verification=block_verification,
        rejection_noise=rejection_noise,
    )
    bonus_logits = io.logits
    if epilogue.simulated_correct_len is not None:
        bonus = epilogue.sim_bonus(io.logits, bs).to(bonus.dtype).view_as(bonus)
        bonus_logits = None
    commit_lens = build_accept_outs(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_correct_len=epilogue.simulated_correct_len,
        target_logits=bonus_logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
    ).commit_lens
    if not gated:
        return None
    return torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-batch-size CUDA graphs of the sampling accept region of static verify."""

    # One key per verify-graph batch size is expected; more means addresses move,
    # and the further keys run eagerly. Arbitrary bound.
    MAX_GRAPHS = 32

    def __init__(
        self,
        *,
        epilogue: DsparkVerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
        standalone_dp: bool = False,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._block_verification = block_verification
        self._rejection_noise = rejection_noise
        # Under attention DP (attn_tp=1), there is no accept-site TP broadcast, so
        # capture runs strictly rank-locally without entering global graph_capture().
        self._standalone_dp = bool(standalone_dp)
        self._capture_stream: Optional[torch.cuda.Stream] = None
        # Dedicated stream for replaying the captured sampling-accept graph? No, replay runs on current stream.
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        # Startup-only gate=0 used during prewarm_all warmup/capture so dummy inputs
        # never corrupt KV/engram while still letting live serving read verify_lens_buf!
        self._graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._warmed_up: set[Hashable] = set()
        self._pool = None
        self.disabled = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False

    def prewarm_all(self, *, batch_sizes: list[int]) -> None:
        """Startup-only prewarm + capture of every static verify batch size so live
        serving never runs lazy CUDA graph capture (which can stall peers or trigger
        illegal memory access during mixed-load steps)."""
        if self.disabled or not self._standalone_dp:
            return
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return
        epilogue = self._epilogue
        # Ensure temperatures are positive during warmup/capture and save/restore state.
        saved_temps = draft_sampler.params.temperatures.clone()
        saved_vlen = epilogue.verify_lens_buf.clone()
        saved_sim_temps = epilogue.sim_temperatures_buf.clone()
        saved_sim_seed = epilogue.sim_seed_buf.clone()
        saved_sim_clen = (
            epilogue.simulated_correct_len.clone()
            if epilogue.simulated_correct_len is not None
            else None
        )
        saved_noise_step = (
            self._rejection_noise.step.clone()
            if self._rejection_noise is not None
            and hasattr(self._rejection_noise, "step")
            else None
        )
        try:
            draft_sampler.params.temperatures.fill_(1.0)
            epilogue.sim_temperatures_buf.fill_(1.0)
            epilogue.sim_seed_buf.zero_()
            if epilogue.simulated_correct_len is not None:
                epilogue.simulated_correct_len.zero_()
            # Disarm writes during startup warmup/capture (gate=0 -> commit=0)
            # so dummy startup buffers never corrupt KV or engram history, while
            # keeping verify_lens_buf non-zero during warmup/capture if needed.
            self._gate.zero_()
            epilogue.verify_lens_buf.fill_(epilogue.stride)
            # Ensure engram_history / kv pool / future_relay are initialized before capture.
            for bs in sorted(set(batch_sizes)):
                io = epilogue.static_io.get(bs)
                if io is None:
                    continue
                # Make sure dummy seq_lens / req_pool_indices / out_cache_loc / positions
                # are safe in-bounds zeros/ones during startup warmup & capture.
                saved_seq = io.seq_lens.clone()
                saved_req = io.req_pool_indices.clone()
                saved_loc = io.out_cache_loc.clone()
                saved_pos = io.positions.clone()
                saved_cand = io.candidates.clone()
                try:
                    io.seq_lens.fill_(1)
                    io.req_pool_indices.zero_()
                    io.out_cache_loc.zero_()
                    io.positions.zero_()
                    io.candidates.zero_()
                    key = (
                        bs,
                        io.logits.data_ptr(),
                        draft_sampler.params.temperatures.data_ptr(),
                        0
                        if draft_sampler.step_logits is None
                        else draft_sampler.step_logits.data_ptr(),
                    )
                    if key in self._graphs:
                        continue
                    region = partial(
                        epilogue.run_static,
                        io,
                        accept=partial(
                            sampling_accept_commit_lens,
                            draft_sampler=draft_sampler,
                            epilogue=epilogue,
                            tp_sync=self._tp_sync,
                            block_verification=self._block_verification,
                            rejection_noise=self._rejection_noise,
                        ),
                        gate=self._gate,
                        kv_projected=False,
                    )
                    # Two eager warmups to compile/allocate all Triton/FlashInfer kernels.
                    region()
                    region()
                    torch.cuda.synchronize()
                    self._warmed_up.add(key)
                    self._capture(key, region)
                    torch.cuda.synchronize()
                finally:
                    io.seq_lens.copy_(saved_seq)
                    io.req_pool_indices.copy_(saved_req)
                    io.out_cache_loc.copy_(saved_loc)
                    io.positions.copy_(saved_pos)
                    io.candidates.copy_(saved_cand)
        finally:
            self._gate.fill_(1)
            draft_sampler.params.temperatures.copy_(saved_temps)
            epilogue.verify_lens_buf.copy_(saved_vlen)
            epilogue._static_step_state = None
            epilogue.sim_temperatures_buf.copy_(saved_sim_temps)
            epilogue.sim_seed_buf.copy_(saved_sim_seed)
            if saved_sim_clen is not None:
                epilogue.simulated_correct_len.copy_(saved_sim_clen)
            if saved_noise_step is not None:
                self._rejection_noise.step.copy_(saved_noise_step)
            torch.cuda.synchronize()

    def run(
        self,
        *,
        bs: int,
        target_logits: torch.Tensor,
        target_hidden: Optional[torch.Tensor] = None,
        graph_bs_override: Optional[int] = None,
    ) -> Optional[AcceptOuts]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every TP rank holds identically."""
        if self.disabled:
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        if graph_bs_override is not None:
            graph_bs = (
                graph_bs_override
                if graph_bs_override in epilogue.static_io and graph_bs_override >= bs
                else min(
                    (b for b in epilogue.static_io if b >= max(bs, graph_bs_override)),
                    default=None,
                )
            )
        else:
            graph_bs = min((b for b in epilogue.static_io if b >= bs), default=None)
        if graph_bs is None:
            return None
        io = epilogue.static_io[graph_bs]
        # Under DP mixed-load (bs < graph_bs), slicing io to exact local `bs` keeps
        # softmax/rejection/KV-commit strictly over the local active rows (0 padded compute!).
        if self._standalone_dp and bs < graph_bs and bs in epilogue.static_io:
            local_io = epilogue.static_io[bs]
            if (
                target_logits.data_ptr() == local_io.logits.data_ptr()
                and io.candidates.data_ptr() == local_io.candidates.data_ptr()
                and io.hidden.data_ptr() == local_io.hidden.data_ptr()
                and io.seq_lens.data_ptr() == local_io.seq_lens.data_ptr()
                and io.req_pool_indices.data_ptr()
                == local_io.req_pool_indices.data_ptr()
                and io.out_cache_loc.data_ptr() == local_io.out_cache_loc.data_ptr()
                and io.positions.data_ptr() == local_io.positions.data_ptr()
            ):
                io = local_io
                graph_bs = bs
        # The replayed verify graph must be the one whose buffers were recorded
        # (verify BOTH logits and hidden_states data_ptr so per-variant hidden
        # allocations without shared aux_hidden_states_buffer never inject stale
        # hidden states into the draft KV cache).
        if target_logits.data_ptr() != io.logits.data_ptr():
            return None
        if target_hidden is not None and target_hidden.data_ptr() != io.hidden.data_ptr():
            return None
        key = (
            graph_bs,
            io.logits.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
            ),
            gate=self._gate,
            kv_projected=not self._standalone_dp,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def _run(self, key: Hashable, region: Callable[[], object]) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) < self.MAX_GRAPHS:
                    self._warmed_up.add(key)
                region()
                return
            graph = self._capture(key, region)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _capture(
        self, key: Hashable, region: Callable[[], object]
    ) -> Optional[torch.cuda.CUDAGraph]:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        # Under standalone_dp, capture is rank-local and uses the current stream's
        # preceding verify replay outputs. Synchronize only the capture stream to
        # the current stream (never global torch.cuda.synchronize()) so we never
        # stall peers or race with in-flight cross-GPU MegaMoE/P2P work!
        if self._standalone_dp:
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream()
            curr_stream = torch.cuda.current_stream()
            self._capture_stream.wait_stream(curr_stream)
            # Ensure warmup allocations / kernels on current stream are finished
            # before capturing on _capture_stream; capture records into graph without
            # calling global torch.cuda.synchronize().
            try:
                with torch.cuda.stream(self._capture_stream):
                    graph.capture_begin(
                        pool=self._pool, capture_error_mode="thread_local"
                    )
                    try:
                        region()
                    finally:
                        graph.capture_end()
            except Exception:
                logger.warning(
                    "DSpark sampling-accept graph capture failed for %s; sampling steps "
                    "take the eager accept from now on.",
                    key,
                    exc_info=True,
                )
                self.disabled = True
                region()
                return None
            logger.info("Captured the DSpark sampling-accept region for %s.", key)
            self._graphs[key] = graph
            return graph
        try:
            # graph_capture() enables pynccl, which the in-graph accept broadcast needs.
            with (
                graph_capture() as ctx,
                torch.cuda.graph(
                    graph,
                    pool=self._pool,
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ),
            ):
                region()
        except Exception:
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; sampling steps "
                "take the eager accept from now on.",
                key,
                exc_info=True,
            )
            self.disabled = True
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph
