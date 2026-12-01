#!/usr/bin/env bash
# Controlled single-component stress runner (Prefill single-stress or Decode single-stress)
# using the identical unified SGLang tree (SGLANG_PY). Requires ADMIN_KEY in environment.
# Usage:
#   ./scripts/run_single_stress.sh prefill TAG PREFILL_NODE DECODE_NODE [INFLIGHT_LIST="12 20"]
#   ./scripts/run_single_stress.sh decode  TAG DECODE_NODES PREFILL_NODE [PER_RANK_LIST="20 22 24"]
set -euo pipefail

: "${ADMIN_KEY:?Please export ADMIN_KEY before running}"
MODE="${1:?prefill|decode}"
TAG="${2:?stress tag}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"

case "${MODE}" in
  prefill)
    PNODE="${3:?prefill node id}"
    DNODE="${4:?backing decode node id}"
    INFLIGHT_LIST="${5:-12 20}"
    cleanup_p() {
      for n in "${PNODE}" "${DNODE}"; do
        ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "bash ${HOST_WORK_DIR:-/root/glm53-wideep}/scripts/node_engine.sh stop" || true
      done
    }
    trap cleanup_p EXIT INT TERM
    "${SCRIPT_DIR}/launch_prefill.sh" "pfstress-${TAG}" "${PNODE}" 240 9000000 0.85 32
    "${SCRIPT_DIR}/launch_decode.sh" "decback-${TAG}" 8 "${DNODE}" 24 8000000 "${PINNED_ACCEPT_LEN:-4.2}" 8192
    echo "Prefill single-stress stack ready on P=${CLUSTER_SUBNET}.${PNODE}:{30000,30300}, D=${CLUSTER_SUBNET}.${DNODE}:30000 (inflight=${INFLIGHT_LIST})"
    ;;
  decode)
    DNODES="${3:?decode node(s)}"
    PNODE="${4:?backing prefill node id}"
    PER_RANK_LIST="${5:-20 22 24}"
    cleanup_d() {
      for n in ${DNODES} "${PNODE}"; do
        ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "bash ${HOST_WORK_DIR:-/root/glm53-wideep}/scripts/node_engine.sh stop" || true
      done
    }
    trap cleanup_d EXIT INT TERM
    DRANKS=$(( $(wc -w <<< "${DNODES}") * 8 ))
    "${SCRIPT_DIR}/launch_prefill.sh" "pfback-${TAG}" "${PNODE}" 240 9000000 0.85 32
    "${SCRIPT_DIR}/launch_decode.sh" "decstress-${TAG}" "${DRANKS}" "${DNODES}" 26 8000000 "${PINNED_ACCEPT_LEN:-4.2}" 8192
    echo "Decode single-stress stack ready on D=[${DNODES}] (DEP${DRANKS}), P=${CLUSTER_SUBNET}.${PNODE} (levels=${PER_RANK_LIST})"
    ;;
  *)
    echo "Usage: run_single_stress.sh {prefill|decode} TAG ..." >&2
    exit 2
    ;;
esac
