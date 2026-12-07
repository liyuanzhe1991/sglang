#!/usr/bin/env bash
# Node-local container and SGLang engine lifecycle helper (supports both PP prefill and DEP/TP decode).
# Runs on a GPU worker node. Both prefill and decode mount and execute the SAME unified SGLang tree.
set -euo pipefail

IMG="${IMG:-sglang-glm53f-6000d:repro}"
CONTAINER_NAME="${CONTAINER_NAME:-sglang-glm53}"
HOST_WORK_DIR="${HOST_WORK_DIR:-/root/glm53-wideep}"
HOST_MODEL_DIR="${HOST_MODEL_DIR:-/root/models}"
HOST_L3_DIR="${HOST_L3_DIR:-/data/sglang-l3}"
MODEL_PATH="${MODEL_PATH:-/root/models/GLM-5.3-Flash-NVFP4}"
NET_IFACE="${NET_IFACE:-$(ip route show default 2>/dev/null | awk '{print $5}' | head -n 1 || echo bond0)}"
IB_DEVS="${IB_DEVS:-mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
SGLANG_PY="${SGLANG_PY:-/opt/sglang-glm53-dev/python}"

MY_IP="$(ip -4 -o addr show "${NET_IFACE}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || hostname -I | awk '{print $1}')"
cmd="${1:-}"
shift || true

case "${cmd}" in
  box)
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker stop -t 10 toklin-n2 >/dev/null 2>&1 || true
    mkdir -p "${HOST_L3_DIR}" "${HOST_WORK_DIR}/logs" "${HOST_WORK_DIR}/rec" "${HOST_WORK_DIR}/jit_cache"
    docker run -d --name "${CONTAINER_NAME}" --gpus all --network host --ipc host --privileged \
      --ulimit memlock=-1 --ulimit nofile=1048576 --ulimit core=0 \
      -v "${HOST_MODEL_DIR}:/root/models:ro" \
      -v "${HOST_WORK_DIR}:/work" \
      -v "${HOST_L3_DIR}:/l3" \
      -v "${HOST_WORK_DIR}/jit_cache:/root/.cache" \
      -w /work \
      -e "SGLANG_HOST_IP=${MY_IP}" -e "HOST_IP=${MY_IP}" \
      -e "NCCL_SOCKET_IFNAME=${NET_IFACE}" -e "GLOO_SOCKET_IFNAME=${NET_IFACE}" \
      -e "NCCL_IB_HCA==${IB_DEVS}" \
      -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TC=160 \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      --entrypoint sleep "${IMG}" infinity
    for _ in $(seq 1 20); do
      docker exec "${CONTAINER_NAME}" true 2>/dev/null && break
      sleep 1
    done
    if [[ "${SGLANG_PY}" != "/opt/sglang-glm53-dev/python" && -d "${HOST_WORK_DIR}/overlay_rdma/flashinfer_overlay/flashinfer" ]]; then
      docker exec "${CONTAINER_NAME}" bash -c '
        d=$(python3 -c "import flashinfer, os; print(os.path.dirname(flashinfer.__file__))")
        cp -r /work/overlay_rdma/flashinfer_overlay/flashinfer/. "$d"/
        echo "flashinfer RDMA overlay installed into $d"
      '
    fi
    # Populate prebuilt C/Rust extension .so binaries into a fresh git checkout if absent.
    # Use `python3 -I` so `/work/sglang` in cwd is not shadowed as a PEP 420 namespace package.
    docker exec -e "SGLANG_PY=${SGLANG_PY}" "${CONTAINER_NAME}" bash -c '
      if [[ -d "${SGLANG_PY}/sglang" ]]; then
        img_root=$(python3 -I -c "import pathlib, sglang; print(pathlib.Path(sglang.__file__).resolve().parents[1])")
        if [[ -n "${img_root}" && "${img_root}" != "${SGLANG_PY}" ]]; then
          cd "${img_root}"
          for so in $(find sglang -name "*.so"); do
            mkdir -p "$(dirname "${SGLANG_PY}/${so}")"
            [[ -f "${SGLANG_PY}/${so}" ]] || cp -p "${so}" "${SGLANG_PY}/${so}"
          done
        fi
      fi
    '
    ;;

  serve-prefill)
    TAG="${1:?tag}"
    LAYOUT="${2:?layout (pp|dep|tp)}"
    N="${3:?parallel size}"
    shift 3
    case "${LAYOUT}" in
      pp)  PAR="--pp-size ${N} --tp-size ${TPN:-1}" ;;
      dep) PAR="--tp-size ${N} --attn-dp-size ${N} --ep-size ${N} --moe-a2a-backend ${A2A:-flashinfer_rdma} --enable-dp-lm-head --moe-dense-tp-size 1" ;;
      tp)  PAR="--tp-size ${N}" ;;
      *)   echo "Unknown layout: ${LAYOUT}" >&2; exit 2 ;;
    esac
    KVEV_ARG=""
    if [[ -n "${KV_EVENTS_PORT_PAIR:-}" ]]; then
      pub_port="${KV_EVENTS_PORT_PAIR%%:*}"
      rep_port="${KV_EVENTS_PORT_PAIR##*:}"
      KVEV_ARG="--kv-events-config '{\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:${pub_port}\",\"replay_endpoint\":\"tcp://*:${rep_port}\",\"buffer_steps\":1000}'"
    fi
    mkdir -p "${HOST_WORK_DIR}/logs" "${HOST_WORK_DIR}/rec"
    LOG="/work/logs/${TAG}.node0.log"
    ARGS="--model-path ${MODEL_PATH} --host 0.0.0.0 --port ${PORT:-30000} ${PAR} --base-gpu-id ${BASE_GPU:-0} \
      --moe-runner-backend flashinfer_cutlass --quantization modelopt_fp4 \
      --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend tilelang --dsa-decode-backend tilelang \
      --incremental-streaming-output --enable-metrics ${KVEV_ARG} $*"
    printf '%s\n' "${ARGS}" > "${HOST_WORK_DIR}/logs/${TAG}.node0.args"
    ENV_FLAGS=()
    for kv in ${ENVS:-}; do ENV_FLAGS+=("-e" "${kv}"); done
    docker exec -d "${ENV_FLAGS[@]}" -e SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/work/rec \
      "${CONTAINER_NAME}" bash -c "exec python3 -m sglang.launch_server ${ARGS} > ${LOG} 2>&1"
    echo "started prefill ${TAG} (${LAYOUT} ${N}) -> ${LOG}"
    ;;

  serve-decode)
    TAG="${1:?tag}"
    N="${2:?total ranks}"
    NNODES="${3:?nnodes}"
    NODE_RANK="${4:?node_rank}"
    NODE0_IP="${5:?node0_ip}"
    BMAX="${6:?bmax_per_rank}"
    shift 6
    DIST=""
    if (( NNODES > 1 )); then
      DIST="--nnodes ${NNODES} --node-rank ${NODE_RANK} --dist-init-addr ${NODE0_IP}:5000"
    fi
    PAR="--tp-size ${N} --attn-dp-size ${N} --ep-size ${N} --moe-a2a-backend ${A2A:-flashinfer_rdma} --enable-dp-lm-head --moe-dense-tp-size 1"
    REQ="--max-running-requests $(( N * BMAX )) --cuda-graph-max-bs-decode ${BMAX}"
    mkdir -p "${HOST_WORK_DIR}/logs" "${HOST_WORK_DIR}/rec"
    LOG="/work/logs/${TAG}.node${NODE_RANK}.log"
    ARGS="--model-path ${MODEL_PATH} --host 0.0.0.0 --port ${PORT:-30000} ${PAR} \
      --moe-runner-backend flashinfer_cutlass --quantization modelopt_fp4 \
      --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend tilelang --dsa-decode-backend tilelang \
      ${REQ} --incremental-streaming-output --enable-metrics ${DIST} $*"
    printf '%s\n' "${ARGS}" > "${HOST_WORK_DIR}/logs/${TAG}.node${NODE_RANK}.args"
    ENV_FLAGS=()
    for kv in ${ENVS:-}; do ENV_FLAGS+=("-e" "${kv}"); done
    docker exec -d "${ENV_FLAGS[@]}" -e SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/work/rec \
      "${CONTAINER_NAME}" bash -c "exec python3 -m sglang.launch_server ${ARGS} > ${LOG} 2>&1"
    echo "started decode ${TAG} rank ${NODE_RANK}/${NNODES} on ${MY_IP} -> ${LOG}"
    ;;

  stop)
    docker restart -t 20 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    echo "engine stopped on ${MY_IP}"
    ;;

  down)
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker stop -t 10 toklin-n2 >/dev/null 2>&1 || true
    echo "container removed on ${MY_IP}"
    ;;

  *)
    echo "Usage: node_engine.sh {box|serve-prefill|serve-decode|stop|down} ..." >&2
    exit 2
    ;;
esac
