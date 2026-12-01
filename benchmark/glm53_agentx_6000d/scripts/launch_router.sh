#!/usr/bin/env bash
# Start or stop sgl-router on the client/router CPU host.
set -euo pipefail

ACTION="${1:?start|stop}"
DECODE_NODE0_IP="${2:-}"
PREFILL_URLS="${3:-}"
CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
POLICY="${ROUTER_POLICY:-session_aware}"
TOKENIZER_FLAG="${ROUTER_TOKENIZER_FLAG:---tokenizer-path ${MODEL_PATH}}"

docker exec "${CLI_CONTAINER}" bash -c 'for p in /proc/[0-9]*; do grep -qa "bin/sgl-route[r]" "$p/cmdline" 2>/dev/null && kill "${p#/proc/}"; done; true'
if [[ "${ACTION}" == "stop" ]]; then
  exit 0
fi

sleep 2
docker exec -d -e SGLANG_ROUTER_MAX_BODY_BYTES=268435456 "${CLI_CONTAINER}" bash -c "
  exec /opt/sglang/bin/sgl-router     --host 0.0.0.0 --port 29000     --model-id ${MODEL_PATH} ${TOKENIZER_FLAG}     --worker-urls ${PREFILL_URLS} http://${DECODE_NODE0_IP}:30000     --policy ${POLICY} --session-id-header x-session-id --session-idle-secs 14400     --dp-aware --dp-rank-policy ${DP_RANK_POLICY:-least_in_flight}     --request-timeout-secs 10800 --stream-idle-timeout-secs 10800 --stale-request-timeout-secs 14400     --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0     --log-level info ${ROUTER_EXTRA_ARGS:-} > /work/logs/router.log 2>&1
"

for _ in $(seq 1 40); do
  code="$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:29000/readyz || true)"
  if [[ "${code}" == "200" ]]; then
    echo "Router ready on :29000 (policy=${POLICY})"
    exit 0
  fi
  sleep 3
done
echo "ERROR: sgl-router failed to become ready" >&2
exit 1
