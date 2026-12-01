#!/usr/bin/env bash
# Node-local Mooncake L3 store container manager (isolated from engine container restarts).
set -euo pipefail

IMG="${IMG:-lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439}"
MC_CONTAINER="${MC_CONTAINER:-sglang-mc}"
HOST_WORK_DIR="${HOST_WORK_DIR:-/root/glm53-wideep}"
HOST_MC_SSD_DIR="${HOST_MC_SSD_DIR:-/data/sglang-mc}"
NET_IFACE="${NET_IFACE:-bond0}"
IB_DEVS="${IB_DEVS:-mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"

MY_IP="$(ip -4 -o addr show "${NET_IFACE}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || hostname -I | awk '{print $1}')"
cmd="${1:-}"
shift || true

case "${cmd}" in
  box)
    docker rm -f "${MC_CONTAINER}" >/dev/null 2>&1 || true
    mkdir -p "${HOST_MC_SSD_DIR}" "${HOST_WORK_DIR}/logs" "${HOST_WORK_DIR}/mc"
    docker run -d --name "${MC_CONTAINER}" --gpus all --network host --ipc host --privileged       --ulimit memlock=-1 --ulimit nofile=1048576 --ulimit core=0       -v "${HOST_WORK_DIR}:/work" -v "${HOST_MC_SSD_DIR}:/ssd" -w /work       -e MC_GID_INDEX=3 --entrypoint sleep "${IMG}" infinity >/dev/null
    for _ in $(seq 1 20); do docker exec "${MC_CONTAINER}" true 2>/dev/null && break; sleep 1; done
    ;;
  master)
    docker exec "${MC_CONTAINER}" bash -c "pgrep -x mooncake_master >/dev/null" && exit 0
    docker exec -d "${MC_CONTAINER}" bash -c "exec /opt/sglang/bin/mooncake_master --rpc_port=50051 --metrics_port=9003 --eviction_high_watermark_ratio=${MCWM:-0.90} --eviction_ratio=0.05 --enable_offload=true > /work/logs/mc-master.log 2>&1"
    sleep 3
    ;;
  store)
    SEG="${1:?segment size (e.g. 64gb)}"
    MASTER_IP="${2:?master ip}"
    SUBDIR="${3:-s2}"
    mkdir -p "${HOST_MC_SSD_DIR}/${SUBDIR}" "${HOST_WORK_DIR}/mc"
    printf '%s
' "{"local_hostname": "${MY_IP}", "metadata_server": "P2PHANDSHAKE", "master_server_address": "${MASTER_IP}:50051", "protocol": "rdma", "device_name": "${IB_DEVS}", "global_segment_size": "${SEG}", "local_buffer_size": 0, "enable_ssd_offload": true, "ssd_offload_path": "/ssd/${SUBDIR}"}" > "${HOST_WORK_DIR}/mc/mc_store.json"
    docker exec "${MC_CONTAINER}" bash -c 'sed "s/web.TCPSite(runner, "0.0.0.0", port)/web.TCPSite(runner, "127.0.0.1", port)/" /opt/sglang/lib/python3.12/site-packages/mooncake/mooncake_store_service.py > /work/mc/mc_store_service.py'
    ENV_FLAGS=()
    for kv in ${MCENV:-}; do ENV_FLAGS+=("-e" "${kv}"); done
    docker exec -d "${ENV_FLAGS[@]}" "${MC_CONTAINER}" bash -c "exec /opt/sglang/bin/python3 /work/mc/mc_store_service.py --config=/work/mc/mc_store.json --port=8081 > /work/logs/mc-store.log 2>&1"
    ;;
  stop)
    docker restart -t 20 "${MC_CONTAINER}" >/dev/null 2>&1 || true
    ;;
  down)
    docker rm -f "${MC_CONTAINER}" >/dev/null 2>&1 || true
    ;;
  *)
    echo "Usage: mc_node.sh {box|master|store|stop|down}" >&2; exit 2 ;;
esac
