# GLM-5.3-Flash (NVFP4) AgentX Benchmark Suite on RTX 6000D

Self-contained reproduction guide and launch scripts for **GLM-5.3-Flash-NVFP4** with **DFlash (`ft-ctl-r8`, block 6)** disaggregated serving on 8-GPU **NVIDIA RTX 6000D (SM120)** nodes, using a **single unified SGLang branch (`toklin/glm53-dev`)** for both Prefill and Decode roles.

---

## 1. Validated Milestone Results (`12-02-14` Current Best, `12-02-05`, & `12-01-11`)

### 1.1 Current Best: `12-02-14` (`683.43 tok/s/GPU`, Git Tag `agx-15ms-12-02-14`, `configs/run_12_02_14.env`)

- **Throughput**: `27,337.03 output tok/s` across `40 GPUs` (`6 x PP4` Prefill + `DEP16` Decode, **both roles booted from the identical `toklin/glm53-dev` commit**) = **`683.43 tok/s/GPU`** (**`+2.14%`** over `12-02-05`, **`+11.30%`** over `12-01-11`)
- **Latency (SLA: TPOT p50 <= 15.75 ms, TTFT p90 <= 20.0 s)**:
  - TPOT (`inter_token_latency`) p50: **`13.87 ms`** (p90 `14.62 ms`, `1.88 ms` headroom below SLA)
  - TTFT (`time_to_first_token`) p90: **`11.92 s`** (p50 `5.81 s`)
- **Reliability & Compliance (`[AUDIT postrun] COMPLIANT`)**:
  - `aiperf 0.13.0` (`inferencex-agentx-mvp`, `1,920` lanes, `3,629.87 s` window, `98,322` completed requests), **`0` errors**, **`0` store evictions** (`69.6%` of watermark at window end), **`0` retractions**, **`0` MegaMoE error words**, measured acceptance length **`4.200`** on both decode nodes (`DSEF=0` pure precision-preserving);
  - Configuration delta vs `12-02-05`: `CHUNK=8192` (`PCK=1`), Mooncake L3 expanded to all 5 in-denominator PD GPU nodes (`MCN="80 86 84 83 82"`, `16.0 TB` total), and concurrency raised from `1,824` to `1,920` lanes.

### 1.2 Milestone `12-02-05` (`669.09 tok/s/GPU`, Git Tag `agx-15ms-12-02-05`, `configs/run_12_02_05.env`)

- **Throughput**: `26,763.42 output tok/s` across `40 GPUs` (`6 x PP4` Prefill + `DEP16` Decode) = **`669.09 tok/s/GPU`** (**`+8.96%`** over `12-01-11`, beating pre-registered predictions `645.37–646.60` floor / `656.32` expected)
- **Latency (SLA: TPOT p50 <= 15.75 ms, TTFT p90 <= 20.0 s)**:
  - TPOT (`inter_token_latency`) p50: **`13.80 ms`** (p90 `14.60 ms`, `-1.30 ms` faster than `12-01-11`)
  - TTFT (`time_to_first_token`) p90: **`11.06 s`** (p50 **`3.25 s`**, `-38.8%` vs `12-01-11`)
- **Reliability & Compliance (`[AUDIT postrun] COMPLIANT`)**:
  - `aiperf 0.13.0` (`inferencex-agentx-mvp`, dataset `semianalysisai/cc-traces-weka-062126`, seed `20260707`, `1,824` lanes, `3,629.5 s` window, `96,544` completed requests), **`0` errors**, **`0` store evictions**, **`0` retractions**, **`0` MegaMoE error words**, measured acceptance length **`4.200`** on both decode nodes (`DSEF=0` pure precision-preserving);
  - Mooncake L3 store strictly on 4 active PD GPU nodes (`3.20 TB/node`, `MCN subseteq PN U DN`);
  - Configuration: `CAP=26 + XS=6` (`32` total slots/rank), `CACHE_AWARE_ROUTING=1` (`8,192`-token threshold, `88.70%` router cache hit), Prefill `SGLANG_X_DFLASH_RING_KEPT_ROWS=2` + `SGLANG_X_KVC_MISS_LOG=1`, Decode `kdaprep` + `dsmall` v3 + `rdmaovl` v2 + `idxdec` v2.

### 1.3 Initial Clean Baseline: `12-01-11` (`fx2d`, `614.07 tok/s/GPU`, `configs/fx2d_baseline.env`)

- **Throughput**: `24,562.80 output tok/s` across `40 GPUs` (3 Prefill nodes `6 x PP4` + 2 Decode nodes `DEP16`) = **`614.07 tok/s/GPU`**
- **Latency**: TPOT p50 **`15.10 ms`** (p90 `15.64 ms`), TTFT p90 **`11.40 s`** (p50 `5.32 s`), `1,760` lanes, `0` errors, `0` retractions, Mooncake L3 `2.95 TB/node` strictly on active PD GPU nodes, golden acceptance length **`4.20`**.

---

## 2. Prerequisites & Environment Setup

1. **Hardware & Networking**:
   - 5 x 8-GPU RTX 6000D nodes (3 Prefill nodes = 24 GPUs running `6 x PP4`; 2 Decode nodes = 16 GPUs running `DEP16`), interconnected via 8 RoCEv2 NICs per node (`mlx5_1..mlx5_8`, `configs/ib_map.example.json`);
   - 1 stateless CPU host for `sgl-router` and `aiperf 0.13.0` client.
2. **Container Image & Overlays**:
   - Base image: `lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439`;
   - Checkout this unified branch (`toklin/glm53-dev`) at `/root/glm53-wideep/sglang` on each GPU node (mounted at `/work/sglang` in the container, `PYTHONPATH=/work/sglang/python`; `scripts/node_engine.sh box` automatically populates prebuilt Rust/C++ `*.so` extensions from the container image into a fresh git checkout if absent);
   - Place the FlashInfer RDMA MoE all-to-all overlay under `/root/glm53-wideep/overlay_rdma/` (installed automatically at container boot by `scripts/node_engine.sh box`) and the SM120 DeepGEMM MegaMoE kernel under `/root/glm53-wideep/dgk/`;
   - Default PD bootstrap ports use `9200`/`9201` on Prefill (`PREFILL_BOOTSTRAP_PORT_A/B`) and `8998` on Decode to avoid colliding with Prometheus `node_exporter` (`:9100`).
3. **Model Weights & Static Expert Placement**:
   - Target model: `/root/models/GLM-5.3-Flash-NVFP4`;
   - Draft model: `/root/glm53-wideep/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8` (`/work/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8` in container);
   - Static EP16 expert placement tensor: `/work/placement/ep16_deepseek_agentx.pt` (generated from an AgentX expert-distribution stat recording pass so per-rank routed-expert load imbalance drops from ~1.72x to ~1.25x; omit `EXPERT_PLACEMENT_PATH` to run uniform placement).
4. **Authentication**:
   - Export an admin API key in your shell before running any script (no credentials are hardcoded in this repository):
     ```bash
     export ADMIN_KEY="<your-admin-api-key>"
     ```

---

## 3. Step-by-Step Reproduction

### 3.1 Calibrate Golden Acceptance Length (SPEED-Bench Coding)

Whenever draft weights, block size, or numerical precision changes, calibrate natural acceptance length first (`ACC=nat` on Decode):

```bash
export ADMIN_KEY="<your-admin-api-key>"
source configs/fx2d_baseline.env
export PINNED_ACCEPT_LEN=nat

# Boot 1x Prefill node + DEP16 Decode in natural-acceptance mode, then run:
python3 scripts/calibrate_speedbench_al.py \
  --url http://127.0.0.1:29000 \
  --prompts /path/to/speedbench_coding_70.jsonl \
  --decode-log /root/glm53-wideep/logs/dec-calib.node0.log \
  --decode-log /root/glm53-wideep/logs/dec-calib.node1.log
```

Expected calibration output on `ft-ctl-r8` (block 6, BF16 shared expert): **`4.20`** (`176,801` accepted tokens / `42,079` verify steps).

### 3.2 Run ID Convention (`MM-DD-HH`) & Built-in Spread Primer Warm-up

1. **Experiment ID Convention (`MM-DD-HH`)**:
   - Tag every run with its start timestamp `MM-DD-HH` (for example `12-01-11` or `12-02-05`). If no argument is passed to `scripts/run_e2e.sh`, it defaults to `$(date +%m-%d-%H)-repro`. This tag isolates both `/work/out/agentx/<RUN_TAG>` artifacts and the Mooncake `extra_backend_tag` namespace (`L3TAG`).
2. **Cold Cache Start + Built-in Spread Primer Warm-up**:
   - Pre-warming L1/L2/L3 caches with external scripts prior to `aiperf` is **prohibited**. `scripts/mc_up.sh start` wipes the Mooncake NVMe spill directory and `scripts/run_e2e.sh` runs a 1-request connectivity probe followed immediately by `/flush_cache` on every Prefill engine before starting `aiperf`.
   - `aiperf 0.13.0` (`--scenario inferencex-agentx-mvp --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75`) **automatically executes the official trajectory spread primer warm-up phase** (~3.2–3.4 hours at 1,760–1,824 lanes) to populate L1/L2/L3 prefix caches organically. Once warm-up finishes, `aiperf` logs `(profiling) started` and records metrics exclusively over the subsequent `3,600 s` scored window (`profile_export_aiperf.json`).
   - Decode readiness timeout defaults to `1,800 s` (`DECODE_READY_TIMEOUT=1800`) to accommodate cold JIT compilation and 16,384-entry DeepGEMM warm-up when `SGLANG_X_RDMA_ALLOW_OVERLAP=1` is enabled.
3. **Cache-Aware Routing Wiring (`CACHE_AWARE_ROUTING=0|1`)**:
   - `CACHE_AWARE_ROUTING=0` (used in `12-01-11`): launches Prefill without ZMQ KV-event publishers and starts `sgl-router` with `--policy session_aware --session-id-header x-session-id --session-idle-secs 14400`.
   - `CACHE_AWARE_ROUTING=1` (used in `12-02-05`): `launch_prefill.sh` automatically injects `--kv-events-config` (`tcp://*:5557/5558` on engine `a`, `tcp://*:5567/5568` on engine `b`), `launch_router.sh` switches to `--policy cache_aware --cache-affinity-min-matched-tokens 8192` (omitting incompatible session-stickiness flags), and `run_e2e.sh` verifies all Prefill ZMQ publishers are subscribed before starting `aiperf`.

### 3.3 Run Full 40-GPU AgentX End-to-End Benchmark (`12-02-14` / `12-02-05` / `12-01-11`)

```bash
export ADMIN_KEY="<your-admin-api-key>"

# Reproduce current best 12-02-14 record (683.43 tok/s/GPU, tag agx-15ms-12-02-14):
source configs/run_12_02_14.env
./scripts/run_e2e.sh 12-02-14-repro

# Reproduce 12-02-05 milestone (669.09 tok/s/GPU, tag agx-15ms-12-02-05):
source configs/run_12_02_05.env
./scripts/run_e2e.sh 12-02-05-repro

# Or reproduce 12-01-11 (fx2d) baseline (614.07 tok/s/GPU):
source configs/fx2d_baseline.env
./scripts/run_e2e.sh 12-01-11-repro
```

---

## 4. Environment Switches & Specialization Boundaries (`[G0/G1/G2]`)

All custom optimizations on `toklin/glm53-dev` default to **OFF** and are orthogonal across Prefill (`--disaggregation-mode prefill`) and Decode (`--disaggregation-mode decode`):

| Switch | Role | Tier | Description & Safe Operating Boundary |
|---|---|---|---|
| `SGLANG_SM120_FP4_MEGA_MOE` | Decode | `[G1]` | Persistent SM120 NVFP4 MegaMoE (`lsa_where_reachable`); auto-sizes row cap to `max(128, flashinfer_rdma_max_tokens_per_rank)`. |
| `SGLANG_PREFILL_FP8_PROJ_SHAPES` + `MIN_ROWS` | Both | `[G1]` | Block-FP8 copies of selected BF16 projections; `MIN_ROWS=1024` keeps BF16 for small batches on P, `MIN_ROWS=1` serves decode and releases BF16 weights. |
| `SGLANG_X_DFLASH_FA4_RING=1` | Both | `[G0]` | Enables DFLASH draft KV ring with `fa4`: row ring (`base=1`) on PD prefill, page-aligned ring (`base=page_size`) on decode. |
| `SGLANG_X_DFLASH_DP_DRAFT_GRAPH=1` | Decode | `[G0]` | Captures per-rank DFLASH draft CUDA graphs under attention DP. |
| `SGLANG_X_DFLASH_DRAFT_FP8=1` / `HEAD_FP8=1` | Decode | `[G1]` | Block-FP8 copies for draft linear layers and candidate-scoring LM head (target verify keeps BF16 LM head). |
| `SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048` | Prefill | `[G2]` | Publishes one near-tail chunk Mamba state for cold multi-chunk prompts (`HOST_ONLY_CHECKPOINT=1` required). |
| `SGLANG_X_MAMBA_STORAGE_DELAY_TOKENS=2000000` | Prefill | `[G2]` | Delays L3 Mamba state writes by `N` prompt tokens under `@rank_consensus`; requires `--hicache-storage-prefetch-retry-poll-interval 0`. |
| `SGLANG_X_KDA_DEFERRED_FOLD=1` + `VERIFY_BV=8` | Decode | `[G1]` | Defers ReplaySSM state fold across verify steps (`ring_len >= 2 * block`); incompatible with decode prefix cache or host retraction. |
| `SGLANG_X_KDA_FI_{OUT_VIEW,DIRECT,PACK,DESC_CACHE}` | Prefill | `[G1]` | Zero-copy output view, aligned direct operands (auto-disables if descriptor misses > 40%), and 2..8 sequence packed SM120 KDA prefill. |
| `SGLANG_X_DSA_DEC_WIDE_BLOCK=1` (`MIN_ROWS=80`) | Decode | `[G1]` | 64-head single-wave TileLang FP8 sparse decode kernel for `[80, num_sms]` rows; automatically falls back below 80 rows (e.g. 10 ms SLA tier) or above `num_sms`. |
| `SGLANG_X_FAST_TOKEN_IDS=1` | Both | `[G0]` | Validates `/generate` `input_ids` via C-level `msgspec.convert`, falling back to per-element error reporting on invalid input. |
| `SGLANG_X_KDA_VERIFY_PREP=1` | Decode | `[G0]` | Factors K-vector gate/norm prep into one launch per `(req, head)` before V-tile recurrent verify (`DEFERRED_FOLD=1` required). |
| `SGLANG_X_UNIT_TEMP_SKIP=1` / `EPLB_PAD_MASK=1` / `KDA_SKIP_VALID_CMP=1` | Decode | `[G0]` | Bit-exact removals of `logits / 1.0` division, separate padded-row top-k mask kernel, and unused non-PP_SPEC comparison. |
| `SGLANG_X_DFLASH_RING_KEPT_ROWS=2` | Prefill | `[G1]` | Projects/writes draft K/V on the last PP stage only for prompt-end window rows (`span + 192` margin). |
| `SGLANG_X_RDMA_ALLOW_OVERLAP=1` | Decode | `[G1]` | Enables overlap scheduling with `flashinfer_rdma` and re-clears admitted requests' deferred fold/ring cursors after forward-stream sync. |
| `SGLANG_X_DSA_DEC_NATIVE_INDEXER=1` | Decode | `[G1/G2]` | Shared page-table 2D native paged-MQA layout (`NATIVE_MIN_ROWS=12`) + L2-adaptive synchronized SM schedule (`SYNC_MIN_ROWS=120`, `SYNC_MIN_KEYS=1250000`) for kpool decode verify; bit-identical valid logits. |
| `--chunked-prefill-size 8192` (`CHUNK=8192`) | Prefill | `[G2]` | Increases P capacity ~+4.0%, but adds ~0.7 s P residency (`early_slot=1` coupling); enable only when P reaches >= 0.90 utilization bottleneck. |
