#!/usr/bin/env bash
# End-to-end reproducible orchestrator for GLM-5.3-Flash AgentX on RTX 6000D.
#
# Standard experiment ID convention (`MM-DD-HH`, e.g. `12-02-05`):
#   Defaults to `$(date +%m-%d-%H)-repro` if omitted.
#
# Lifecycle (strictly compliant with AgentX rules):
#   1) Boot Mooncake L3 strictly on PD GPU nodes (STORE_NODES subseteq PREFILL_NODES U DECODE_NODES);
#   2) Boot 6xPP4 Prefill + DEP16 Decode from the identical unified SGLANG_PY commit & start sgl-router;
#   3) Verify Prefill KV-event subscription (excluding the Decode worker URL, which does not publish KV events),
#      run a 1-request PD connectivity smoke probe, then flush all Prefill L1/L2 caches so the scored run starts 100% clean;
#   4) Launch `aiperf 0.13.0` (`--scenario inferencex-agentx-mvp`), which executes the official built-in
#      spread-primer warm-up (~3.2-3.4 h at 1,824 lanes) followed immediately by the 3,600 s scored window;
#   5) Export summary metrics and tear down all containers/stores via EXIT trap.
set -euo pipefail

: "${ADMIN_KEY:?Please export ADMIN_KEY before running}"
RUN_TAG="${1:-$(date +%m-%d-%H)-repro}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
PREFILL_NODES="${PREFILL_NODES:-86 80 84}"
DECODE_NODES="${DECODE_NODES:-82 83}"
STORE_NODES="${STORE_NODES:-80 86 84 83}"
CACHE_AWARE_ROUTING="${CACHE_AWARE_ROUTING:-0}"
PD_ALL_NODES="${PREFILL_NODES} ${DECODE_NODES}"
export PD_ALL_NODES CACHE_AWARE_ROUTING

echo "[run_e2e] Run ID: ${RUN_TAG} | P=[${PREFILL_NODES}] D=[${DECODE_NODES}] Store=[${STORE_NODES}] | cache_aware=${CACHE_AWARE_ROUTING}"

cleanup() {
  echo "[cleanup] Stopping router, engines, and Mooncake L3..."
  "${SCRIPT_DIR}/launch_router.sh" stop || true
  for n in ${PREFILL_NODES} ${DECODE_NODES}; do
    ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "bash ${HOST_WORK_DIR:-/root/glm53-wideep}/scripts/node_engine.sh down" || true
  done
  "${SCRIPT_DIR}/mc_up.sh" stop "${STORE_NODES}" || true
  for n in ${STORE_NODES}; do ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "docker rm -f sglang-mc >/dev/null 2>&1 || true" || true; done
}
trap cleanup EXIT INT TERM

# 1. Start Mooncake L3 shared store strictly inside PD GPU nodes (clears old L3 data)
FIRST_STORE="$(awk '{print $1}' <<< "${STORE_NODES}")"
export MCMASTER_IP="${CLUSTER_SUBNET}.${FIRST_STORE}"
export L3TAG="${RUN_TAG}"
"${SCRIPT_DIR}/mc_up.sh" start "${STORE_NODES}" "${MOONCAKE_SEGMENT_SIZE:-64gb}" s2 "${MOONCAKE_DISK_CAP_BYTES:-3200000000000}"

# 2. Launch 6xPP4 Prefill engines (injects ZMQ KV-events automatically when CACHE_AWARE_ROUTING=1)
PREFILL_URLS=""
for n in ${PREFILL_NODES}; do
  "${SCRIPT_DIR}/launch_prefill.sh" "pf-${RUN_TAG}-${n}" "${n}" 240 9000000 0.85 32 &
  PREFILL_URLS="${PREFILL_URLS} http://${CLUSTER_SUBNET}.${n}:30000 http://${CLUSTER_SUBNET}.${n}:30300"
done
wait

# 3. Launch DEP16 Decode engine (1800 s readiness budget for cold JIT / RDMA overlap warmup)
DECODE_RANKS=$(( $(wc -w <<< "${DECODE_NODES}") * 8 ))
"${SCRIPT_DIR}/launch_decode.sh" "dec-${RUN_TAG}" "${DECODE_RANKS}" "${DECODE_NODES}" \
  "${DECODE_MAX_RUNNING_PER_RANK:-26}" 8000000 "${PINNED_ACCEPT_LEN:-4.2}" "${DECODE_RESERVED_TOKENS:-8192}"

# 4. Start sgl-router, verify Prefill KV-events if cache_aware (excluding Decode worker URL!), probe, and flush caches
DECODE_NODE0="$(awk '{print $1}' <<< "${DECODE_NODES}")"
DECODE_URL="http://${CLUSTER_SUBNET}.${DECODE_NODE0}:30000"
"${SCRIPT_DIR}/launch_router.sh" start "${CLUSTER_SUBNET}.${DECODE_NODE0}" "${PREFILL_URLS}"

if [[ "${CACHE_AWARE_ROUTING}" == "1" ]]; then
  CLI_CONTAINER="${CLI_CONTAINER:-sglang-cli}"
  sleep 5
  sub_cnt="$(docker exec "${CLI_CONTAINER}" grep -a -c "kv-events: subscribing" /work/logs/router.log || true)"
  # Exclude DECODE_URL: decode runs --disable-radix-cache without KV-event publisher by design (12-02-05 lesson)
  nopub_cnt="$(docker exec "${CLI_CONTAINER}" bash -c "grep -a 'not publishing' /work/logs/router.log 2>/dev/null | grep -Fv '${DECODE_URL}' | wc -l" | tr -d ' ')"
  exp_eng="$(wc -w <<< "${PREFILL_URLS}" | tr -d ' ')"
  if (( sub_cnt < exp_eng || nopub_cnt > 0 )); then
    echo "ERROR: cache_aware Prefill KV-event subscription check failed (subscribing=${sub_cnt}/${exp_eng}, prefill_not_publishing=${nopub_cnt})" >&2
    exit 1
  fi
  echo "[run_e2e] Verified cache_aware router subscribed to ${sub_cnt}/${exp_eng} prefill engines (prefill_not_publishing=0)."
fi

curl -sf -m 120 -X POST "http://127.0.0.1:29000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -d "{\"model\": \"${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}\", \"messages\": [{\"role\": \"user\", \"content\": \"ping\"}], \"max_tokens\": 8}" >/dev/null

for url in ${PREFILL_URLS}; do
  curl -sf -X POST -H "Authorization: Bearer ${ADMIN_KEY}" "${url}/flush_cache" >/dev/null
done

# 5. Run official aiperf 0.13.0 AgentX benchmark (built-in spread-primer warm-up + 3,600 s scored window)
echo "[run_e2e] Starting aiperf 0.13.0 (built-in spread-primer warm-up ~3.2-3.4h + ${BENCHMARK_DURATION:-3600}s scored window)..."
TOTAL_GPUS=$(( ( $(wc -w <<< "${PREFILL_NODES}") + $(wc -w <<< "${DECODE_NODES}") ) * 8 ))
"${SCRIPT_DIR}/run_aiperf.sh" run "${RUN_TAG}" "${CONCURRENCY:-1824}" "${BENCHMARK_DURATION:-3600}"
"${SCRIPT_DIR}/run_aiperf.sh" show "${RUN_TAG}" "${TOTAL_GPUS}"
