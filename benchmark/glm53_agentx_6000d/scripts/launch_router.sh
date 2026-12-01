#!/usr/bin/env bash
# Start or stop sgl-router on the client/router CPU host.
# Honors CACHE_AWARE_ROUTING=1 (switches to --policy cache_aware --cache-affinity-min-matched-tokens 8192
# and omits --session-id-header / --session-idle-secs which sgl-router rejects under cache_aware).
set -euo pipefail

ACTION="${1:?start|stop}"
DECODE_NODE0_IP="${2:-}"
PREFILL_URLS="${3:-}"
CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
CACHE_AWARE_ROUTING="${CACHE_AWARE_ROUTING:-0}"
CACHE_AFFINITY_MIN_TOKENS="${CACHE_AFFINITY_MIN_TOKENS:-8192}"
TOKENIZER_FLAG="${ROUTER_TOKENIZER_FLAG:---tokenizer-path ${MODEL_PATH}}"

docker exec "${CLI_CONTAINER}" bash -c 'for p in /proc/[0-9]*; do grep -qa "bin/sgl-route[r]" "$p/cmdline" 2>/dev/null && kill "${p#/proc/}"; done; true'
if [[ "${ACTION}" == "stop" ]]; then
  exit 0
fi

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
echo "ERROR: sgl-router failed to become ready" >&2
exit 1
