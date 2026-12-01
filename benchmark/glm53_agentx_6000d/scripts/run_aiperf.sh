#!/usr/bin/env bash
# Execute or summarize official AgentX benchmark run (aiperf 0.13.0, inferencex-agentx-mvp).
set -euo pipefail

CMD="${1:?run|show}"
TAG="${2:?run tag}"
CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
AIPERF_VENV="${AIPERF_VENV:-/work/aiperf-venv}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
TOKENIZER_PATH="${TOKENIZER_PATH:-local/glm53-tok}"

OFF_ENV=(-e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)
AIP_ENV=(-e AIPERF_DATASET_CONFIGURATION_TIMEOUT=3600 -e AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=3600 -e AIPERF_DATASET_MMAP_CACHE_DIR=/work/aiperf_mmap_cache)

case "${CMD}" in
  run)
    CONC="${3:?concurrency}"
    DUR="${4:-3600}"
    shift 4 || true
    docker exec "${CLI_CONTAINER}" bash -c "mkdir -p /work/out/agentx/${TAG} /work/aiperf_mmap_cache /work/logs"
    docker exec "${OFF_ENV[@]}" "${AIP_ENV[@]}" "${CLI_CONTAINER}" bash -c "
      ${AIPERF_VENV}/bin/aiperf profile         --scenario inferencex-agentx-mvp         --url http://127.0.0.1:29000         --model ${MODEL_PATH}         --tokenizer ${TOKENIZER_PATH}         --endpoint-type chat         --public-dataset semianalysis_cc_traces_weka_062126         --concurrency ${CONC}         --use-server-token-count         --streaming         --extra-inputs ignore_eos:true         --cache-bust first_turn_prefix         --benchmark-duration ${DUR}         --random-seed 20260707         --trajectory-start-min-ratio 0.25         --trajectory-start-max-ratio 0.75         --max-context-length 1048576         --session-header x-session-id         --artifact-dir /work/out/agentx/${TAG}         --ui none --no-gpu-telemetry --no-server-metrics $*         > /work/logs/agx-${TAG}.aiperf.log 2>&1
    "
    ;;

  show)
    TOTAL_GPUS="${3:-40}"
    docker exec "${CLI_CONTAINER}" python3 -c "
import glob, json, sys
files = glob.glob('/work/out/agentx/${TAG}/**/profile_export_aiperf.json', recursive=True)
if not files:
    sys.exit('profile_export_aiperf.json not found')
j = json.load(open(files[0]))
r = j.get('records', j)
out_tps = r['output_token_throughput']['avg']
gpus = int('${TOTAL_GPUS}')
print(f'Output tok/s:     {out_tps:.2f}')
print(f'tok/s/GPU ({gpus}g): {out_tps / gpus:.2f}')
print(f'TPOT p50 (ms):    {r["inter_token_latency"]["p50"]:.2f}')
print(f'TTFT p90 (ms):    {r["time_to_first_token"]["p90"]:.2f}')
print(f'Errors:           {r.get("error_request_count", 0)}')
"
    ;;

  *)
    echo "Usage: run_aiperf.sh {run TAG CONC DUR | show TAG [TOTAL_GPUS]}" >&2; exit 2 ;;
esac
