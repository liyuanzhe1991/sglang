#!/usr/bin/env bash
# Execute or summarize official AgentX benchmark run (aiperf 0.13.0, inferencex-agentx-mvp).
# Note: `--scenario inferencex-agentx-mvp` with `--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75`
# executes the official staggered spread-primer warm-up (~3.3 hours at 1,824 lanes) BEFORE starting the 3,600 s
# scored profiling window. During spread-primer, `--cache-bust first_turn_prefix` intentionally yields ~0-2%
# router cache_hit; cache_hit health checks MUST only run AFTER `(profiling) started` appears in the aiperf log.
set -euo pipefail

CMD="${1:?run|show}"
TAG="${2:?run tag}"
CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
AIPERF_VENV="${AIPERF_VENV:-/work/aiperf-venv}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
TOKENIZER_PATH="${TOKENIZER_PATH:-local/glm53-tok}"
WARMUP_WAIT_MAX_SECS="${WARMUP_WAIT_MAX_SECS:-21600}"
CACHE_AWARE_ROUTING="${CACHE_AWARE_ROUTING:-0}"

OFF_ENV=(-e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)
AIP_ENV=(-e AIPERF_DATASET_CONFIGURATION_TIMEOUT=3600 -e AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=3600 -e AIPERF_DATASET_MMAP_CACHE_DIR=/work/aiperf_mmap_cache)

router_ca_counts() {
  curl -s -m 5 http://127.0.0.1:29000/metrics 2>/dev/null | awk '
    /^sgl_router_cache_aware_decisions_total\{.*decision="cache_hit"\}/  {h += $NF}
    /^sgl_router_cache_aware_decisions_total\{.*decision="cache_miss"\}/ {m += $NF}
    END {printf "%d %d\n", h+0, m+0}
  '
}

case "${CMD}" in
  run)
    CONC="${3:?concurrency}"
    DUR="${4:-3600}"
    shift 4 || true
    docker exec "${CLI_CONTAINER}" bash -c "rm -rf /work/out/agentx/${TAG} && mkdir -p /work/out/agentx/${TAG} /work/aiperf_mmap_cache /work/logs"
    docker exec -d "${OFF_ENV[@]}" "${AIP_ENV[@]}" "${CLI_CONTAINER}" bash -c "
      echo \$\$ > /work/logs/agx-${TAG}.aiperf.pid
      exec ${AIPERF_VENV}/bin/aiperf profile \
        --scenario inferencex-agentx-mvp \
        --url http://127.0.0.1:29000 \
        --model ${MODEL_PATH} \
        --tokenizer ${TOKENIZER_PATH} \
        --endpoint-type chat \
        --public-dataset semianalysis_cc_traces_weka_062126 \
        --concurrency ${CONC} \
        --use-server-token-count \
        --streaming \
        --extra-inputs ignore_eos:true \
        --cache-bust first_turn_prefix \
        --benchmark-duration ${DUR} \
        --random-seed 20260707 \
        --trajectory-start-min-ratio 0.25 \
        --trajectory-start-max-ratio 0.75 \
        --max-context-length 1048576 \
        --session-header x-session-id \
        --artifact-dir /work/out/agentx/${TAG} \
        --ui none --no-gpu-telemetry --no-server-metrics $* \
        > /work/logs/agx-${TAG}.aiperf.log 2>&1
    "
    echo "[aiperf] Started ${TAG} (CONC=${CONC}): running official spread-primer warm-up followed by ${DUR}s scored window..."
    t0="$(date +%s)"
    prof_started=0
    ca_base_hit=0
    ca_base_miss=0
    while true; do
      if docker exec "${CLI_CONTAINER}" test -f "/work/out/agentx/${TAG}/.aiperf_results_ready.json" 2>/dev/null; then
        echo "[aiperf] Completed ${TAG} after $(( $(date +%s) - t0 )) s."
        break
      fi
      if ! docker exec "${CLI_CONTAINER}" bash -c "kill -0 \$(cat /work/logs/agx-${TAG}.aiperf.pid 2>/dev/null || echo 999999999)" >/dev/null 2>&1; then
        echo "[aiperf ERROR] aiperf exited before writing .aiperf_results_ready.json; tail of log:" >&2
        docker exec "${CLI_CONTAINER}" tail -n 30 "/work/logs/agx-${TAG}.aiperf.log" >&2 || true
        exit 1
      fi
      # Phase-gated cache_aware check (12-02-05 lesson): evaluate ONLY during active `(profiling)` window, NEVER during spread-primer!
      if (( prof_started == 0 )); then
        if docker exec "${CLI_CONTAINER}" grep -aq "(profiling) started" "/work/logs/agx-${TAG}.aiperf.log" 2>/dev/null; then
          prof_started=1
          read -r ca_base_hit ca_base_miss <<< "$(router_ca_counts)"
          echo "[aiperf] Scored profiling window started at +$(( $(date +%s) - t0 ))s (baseline ca hit=${ca_base_hit} miss=${ca_base_miss})."
        fi
      elif [[ "${CACHE_AWARE_ROUTING}" == "1" ]] && ! docker exec "${CLI_CONTAINER}" grep -aq "(profiling) completed" "/work/logs/agx-${TAG}.aiperf.log" 2>/dev/null; then
        read -r cur_hit cur_miss <<< "$(router_ca_counts)"
        dh=$(( cur_hit - ca_base_hit ))
        dm=$(( cur_miss - ca_base_miss ))
        dtot=$(( dh + dm ))
        if (( dtot >= 500 && dh * 100 < dtot * 80 )); then
          echo "[aiperf WARN] cache_aware hit ratio during profiling window is $(( dh * 100 / dtot ))% (< 80%, dh=${dh}, dm=${dm})" >&2
        fi
      fi
      if (( $(date +%s) - t0 > DUR + WARMUP_WAIT_MAX_SECS )); then
        echo "[aiperf ERROR] Timeout waiting for spread-primer warm-up + ${DUR}s window" >&2
        exit 1
      fi
      sleep 30
    done
    ;;

  show)
    TOTAL_GPUS="${3:-40}"
    docker exec -i "${CLI_CONTAINER}" python3 - "${TAG}" "${TOTAL_GPUS}" <<'PY'
import glob
import json
import sys

tag, total_gpus = sys.argv[1], int(sys.argv[2])
files = glob.glob(f"/work/out/agentx/{tag}/**/profile_export_aiperf.json", recursive=True)
if not files:
    sys.exit("profile_export_aiperf.json not found")
j = json.load(open(files[0], encoding="utf-8"))
r = j.get("records", j)
out_tps = r["output_token_throughput"]["avg"]
print(f"Output tok/s:     {out_tps:.2f}")
print(f"tok/s/GPU ({total_gpus}g): {out_tps / total_gpus:.2f}")
print(f"TPOT p50 (ms):    {r['inter_token_latency']['p50']:.2f}")
print(f"TTFT p90 (ms):    {r['time_to_first_token']['p90']:.2f}")
print(f"Errors:           {r.get('error_request_count', 0)}")
PY
    ;;

  *)
    echo "Usage: run_aiperf.sh {run TAG CONC DUR | show TAG [TOTAL_GPUS]}" >&2
    exit 2
    ;;
esac
