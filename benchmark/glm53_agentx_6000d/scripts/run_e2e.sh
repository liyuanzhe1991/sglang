#!/usr/bin/env bash
# End-to-end reproducible orchestrator for GLM-5.3-Flash AgentX on RTX 6000D.
# Boots Mooncake L3, 6xPP4 Prefill, DEP16 Decode (all from the same unified SGLang commit),
# flushes caches, runs aiperf 0.13.0 for 3,600 s, prints results, and cleans up all resources on exit.
set -euo pipefail

: "${ADMIN_KEY:?Please export ADMIN_KEY before running}"
RUN_TAG="${1:?run tag (e.g. fx2d_repro)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
PREFILL_NODES="${PREFILL_NODES:-86 80 84}"
DECODE_NODES="${DECODE_NODES:-82 83}"
STORE_NODES="${STORE_NODES:-80 86 84 83}"
PD_ALL_NODES="${PREFILL_NODES} ${DECODE_NODES}"
export PD_ALL_NODES

cleanup() {
  echo "[cleanup] Stopping router, engines, and Mooncake L3..."
  "${SCRIPT_DIR}/launch_router.sh" stop || true
  for n in ${PREFILL_NODES} ${DECODE_NODES}; do
    ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "bash ${HOST_WORK_DIR:-/root/glm53-wideep}/scripts/node_engine.sh stop" || true
  done
  "${SCRIPT_DIR}/mc_up.sh" stop "${STORE_NODES}" || true
}
trap cleanup EXIT INT TERM

# 1. Start Mooncake L3 shared store strictly inside PD GPU nodes
FIRST_STORE="$(awk '{print $1}' <<< "${STORE_NODES}")"
export MCMASTER_IP="${CLUSTER_SUBNET}.${FIRST_STORE}"
export L3TAG="${RUN_TAG}"
"${SCRIPT_DIR}/mc_up.sh" start "${STORE_NODES}" "${MOONCAKE_SEGMENT_SIZE:-64gb}" s2 "${MOONCAKE_DISK_CAP_BYTES:-2950000000000}"

# 2. Launch 6xPP4 Prefill engines
PREFILL_URLS=""
for n in ${PREFILL_NODES}; do
  "${SCRIPT_DIR}/launch_prefill.sh" "pf-${RUN_TAG}-${n}" "${n}" 240 9000000 0.85 32 &
  PREFILL_URLS="${PREFILL_URLS} http://${CLUSTER_SUBNET}.${n}:30000 http://${CLUSTER_SUBNET}.${n}:30300"
done
wait

# 3. Launch DEP16 Decode engine
DECODE_RANKS=$(( $(wc -w <<< "${DECODE_NODES}") * 8 ))
"${SCRIPT_DIR}/launch_decode.sh" "dec-${RUN_TAG}" "${DECODE_RANKS}" "${DECODE_NODES}"   "${DECODE_MAX_RUNNING_PER_RANK:-24}" 8000000 "${PINNED_ACCEPT_LEN:-4.2}" "${DECODE_RESERVED_TOKENS:-8192}"

# 4. Flush caches and start sgl-router
for url in ${PREFILL_URLS}; do
  curl -sf -X POST -H "Authorization: Bearer ${ADMIN_KEY}" "${url}/flush_cache" >/dev/null
done
DECODE_NODE0="$(awk '{print $1}' <<< "${DECODE_NODES}")"
"${SCRIPT_DIR}/launch_router.sh" start "${CLUSTER_SUBNET}.${DECODE_NODE0}" "${PREFILL_URLS}"

# 5. Run official aiperf 0.13.0 AgentX scored window and display results
TOTAL_GPUS=$(( ( $(wc -w <<< "${PREFILL_NODES}") + $(wc -w <<< "${DECODE_NODES}") ) * 8 ))
"${SCRIPT_DIR}/run_aiperf.sh" run "${RUN_TAG}" "${CONCURRENCY:-1760}" "${BENCHMARK_DURATION:-3600}"
"${SCRIPT_DIR}/run_aiperf.sh" show "${RUN_TAG}" "${TOTAL_GPUS}"
