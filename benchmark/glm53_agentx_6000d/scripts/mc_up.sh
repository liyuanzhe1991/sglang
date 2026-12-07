#!/usr/bin/env bash
# Cluster Mooncake L3 tier launcher with strict PD-node boundary check (MCN subset of PN U DN).
set -euo pipefail

CMD="${1:?start|stop}"
STORE_NODES="${2:?space-separated store node ids}"
SEG="${3:-64gb}"
SUBDIR="${4:-s2}"
CAP_BYTES="${5:-2950000000000}"

CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
HOST_WORK_DIR="${HOST_WORK_DIR:-/root/glm53-wideep}"
HOST_MC_SSD_DIR="${HOST_MC_SSD_DIR:-/data/sglang-mc}"
SSH_OPTS="-n -o BatchMode=yes -o ConnectTimeout=10"

# Enforce anti-cheat rule: store nodes must belong to the active PD GPU nodes if PD_ALL_NODES is set
if [[ -n "${PD_ALL_NODES:-}" ]]; then
  for n in ${STORE_NODES}; do
    if [[ " ${PD_ALL_NODES} " != *" ${n} "* ]]; then
      echo "COMPLIANCE ERROR: store node ${n} is outside PD GPU nodes [${PD_ALL_NODES}]" >&2
      exit 1
    fi
  done
fi

FIRST_NODE="$(awk '{print $1}' <<< "${STORE_NODES}")"
MASTER_IP="${CLUSTER_SUBNET}.${FIRST_NODE}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${CMD}" in
  start)
    for n in ${STORE_NODES}; do
      ip="${CLUSTER_SUBNET}.${n}"
      ssh ${SSH_OPTS} "root@${ip}" "mkdir -p ${HOST_WORK_DIR}/scripts"
      scp -q -o BatchMode=yes "${SCRIPT_DIR}/mc_node.sh" "root@${ip}:${HOST_WORK_DIR}/scripts/mc_node.sh"
      ssh ${SSH_OPTS} "root@${ip}" "IMG='${IMG:-sglang-glm53f-6000d:repro}' bash ${HOST_WORK_DIR}/scripts/mc_node.sh box && rm -rf ${HOST_MC_SSD_DIR}/${SUBDIR}"
      avail="$(ssh ${SSH_OPTS} "root@${ip}" "df --output=avail -B1 ${HOST_MC_SSD_DIR} | tail -n 1")"
      need=$(( CAP_BYTES / 10 * 9 + 200000000000 ))
      if (( avail <= need )); then
        echo "BLOCKED: node ${n} has ${avail} B free, need >= ${need} B (0.9 * CAP + 200 GB)" >&2
        exit 1
      fi
    done
    ssh ${SSH_OPTS} "root@${MASTER_IP}" "bash ${HOST_WORK_DIR}/scripts/mc_node.sh master"
    for n in ${STORE_NODES}; do
      ip="${CLUSTER_SUBNET}.${n}"
      ssh ${SSH_OPTS} "root@${ip}" "MCENV='MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=${CAP_BYTES}' bash ${HOST_WORK_DIR}/scripts/mc_node.sh store ${SEG} ${MASTER_IP} ${SUBDIR}"
    done
    sleep 15
    echo "Mooncake L3 ready: master=${MASTER_IP}:50051, nodes=[${STORE_NODES}], cap=${CAP_BYTES}"
    ;;
  stop)
    for n in ${STORE_NODES}; do
      ip="${CLUSTER_SUBNET}.${n}"
      ssh ${SSH_OPTS} "root@${ip}" "bash ${HOST_WORK_DIR}/scripts/mc_node.sh stop && rm -rf ${HOST_MC_SSD_DIR}/${SUBDIR}" || true
    done
    ;;
  *)
    echo "Usage: mc_up.sh {start|stop} "STORE_NODES" [SEG] [SUBDIR] [CAP_BYTES]" >&2; exit 2 ;;
esac
