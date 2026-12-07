#!/usr/bin/env bash
# Start or stop sgl-router inside `sglang-cli` (auto-created from `${IMG}` if not running).
set -euo pipefail

ACTION="${1:?start|stop}"
DECODE_NODE0_IP="${2:-}"
PREFILL_URLS="${3:-}"
IMG="${IMG:-sglang-glm53f-6000d:repro}"
CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
CLI_WORK_DIR="${CLI_WORK_DIR:-/data/glm53-wideep}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
CACHE_AWARE_ROUTING="${CACHE_AWARE_ROUTING:-0}"
CACHE_AFFINITY_MIN_TOKENS="${CACHE_AFFINITY_MIN_TOKENS:-8192}"
ROUTER_TOKENIZER_PATH="${ROUTER_TOKENIZER_PATH:-/opt/glm53-assets/tok/glm53/tokenizer.json}"
TOKENIZER_FLAG="${ROUTER_TOKENIZER_FLAG:---tokenizer-path ${ROUTER_TOKENIZER_PATH}}"

if [[ "${ACTION}" == "stop" ]]; then
  if docker inspect "${CLI_CONTAINER}" >/dev/null 2>&1; then
    docker exec "${CLI_CONTAINER}" bash -c 'for p in /proc/[0-9]*; do grep -qa "bin/sgl-route[r]" "$p/cmdline" 2>/dev/null && kill "${p#/proc/}"; done; true' || true
  fi
  exit 0
fi

if ! docker inspect -f '{{.State.Running}}' "${CLI_CONTAINER}" 2>/dev/null | grep -q true; then
  docker rm -f "${CLI_CONTAINER}" >/dev/null 2>&1 || true
  mkdir -p "${CLI_WORK_DIR}/logs" "${CLI_WORK_DIR}/out/agentx" "${CLI_WORK_DIR}/aiperf_mmap_cache"
  docker run -d --name "${CLI_CONTAINER}" --network host --ipc host \
    --ulimit nofile=1048576 --ulimit memlock=-1 \
    -v "${CLI_WORK_DIR}:/work" -w /work \
    --entrypoint sleep "${IMG}" infinity >/dev/null
  for _ in $(seq 1 15); do docker exec "${CLI_CONTAINER}" true 2>/dev/null && break; sleep 1; done
fi

docker exec "${CLI_CONTAINER}" bash -c 'for p in /proc/[0-9]*; do grep -qa "bin/sgl-route[r]" "$p/cmdline" 2>/dev/null && kill "${p#/proc/}"; done; true'

if [[ "${CACHE_AWARE_ROUTING}" == "1" || "${ROUTER_POLICY:-}" == "cache_aware" ]]; then
  POLICY="cache_aware"
  POLICY_ARGS="--policy cache_aware --cache-affinity-min-matched-tokens ${CACHE_AFFINITY_MIN_TOKENS}"
else
  POLICY="${ROUTER_POLICY:-session_aware}"
  POLICY_ARGS="--policy ${POLICY} --session-id-header x-session-id --session-idle-secs 14400"
fi

sleep 2
docker exec -d -e SGLANG_ROUTER_MAX_BODY_BYTES=268435456 "${CLI_CONTAINER}" bash -c "
  mkdir -p /work/logs
  exec /opt/sglang/bin/sgl-router \
    --host 0.0.0.0 --port 29000 \
    --model-id ${MODEL_PATH} ${TOKENIZER_FLAG} \
    --worker-urls ${PREFILL_URLS} http://${DECODE_NODE0_IP}:30000 \
    ${POLICY_ARGS} \
    --dp-aware --dp-rank-policy ${DP_RANK_POLICY:-least_in_flight} \
    --request-timeout-secs 10800 --stream-idle-timeout-secs 10800 --stale-request-timeout-secs 14400 \
    --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0 \
    --log-level info ${ROUTER_EXTRA_ARGS:-} > /work/logs/router.log 2>&1
"

for _ in $(seq 1 40); do
  code="$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:29000/readyz || true)"
  if [[ "${code}" == "200" ]]; then
    echo "Router ready on :29000 (policy=${POLICY}, CACHE_AWARE_ROUTING=${CACHE_AWARE_ROUTING})"
    exit 0
  fi
  sleep 3
done
echo "ERROR: sgl-router failed to become ready; tail of /work/logs/router.log:" >&2
docker exec "${CLI_CONTAINER}" tail -n 30 /work/logs/router.log >&2 || true
exit 1
