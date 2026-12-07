#!/usr/bin/env bash
# Launch two PP4 PD-prefill engines (GPUs 0-3 port 30000, GPUs 4-7 port 30300) on a single 8-GPU node
# using the unified SGLang branch (SGLANG_PY). Requires ADMIN_KEY in environment.
# When CACHE_AWARE_ROUTING=1, automatically enables ZMQ KV-event publishing (5557/5558 on a, 5567/5568 on b).
set -euo pipefail

: "${ADMIN_KEY:?Please export ADMIN_KEY before launching engines}"
TAG="${1:?engine tag}"
NODE="${2:?node id}"
SLOTS="${3:-240}"
MTT="${4:-9000000}"
MEMF="${5:-0.85}"
BMAX="${6:-32}"

CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
IP="${CLUSTER_SUBNET}.${NODE}"
HOST_WORK_DIR="${HOST_WORK_DIR:-/root/glm53-wideep}"
SGLANG_PY="${SGLANG_PY:-/opt/sglang-glm53-dev/python}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/work/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE:-6}"
CHUNK="${CHUNK:-4096}"
HICACHE_GB="${HICACHE_GB:-150}"
PAGING="${PAGING:-0.05}"
IB_MAP_PATH="${IB_MAP_PATH:-/opt/glm53-assets/ib_map.json}"
CACHE_AWARE_ROUTING="${CACHE_AWARE_ROUTING:-0}"
READY_TIMEOUT_SECS="${PREFILL_READY_TIMEOUT:-${READY_TIMEOUT_SECS:-1800}}"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=10"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PP_ENV="SGLANG_PP_LAYER_PARTITION=12,11,11,11 SGLANG_PP_COMM_OVERLAP=1 SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1 SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1"
OPT_ENV="SGLANG_PREFILL_FP8_PROJ_SHAPES=${PREFILL_FP8_SHAPES:-24896x4096,4096x8192,4096x4096,4096x2048,4096x16384,16384x1536} SGLANG_DSA_TILELANG_FP8_PREFILL_WIDE_BLOCK=1 SGLANG_KDA_PREFILL_FLASHINFER_SM120=1 SGLANG_MOE_PREFILL_FLASHINFER_SM120_W4A4=1"
DFLASH_ENV="SGLANG_X_DFLASH_FA4_RING=1 SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 SGLANG_X_DFLASH_PP_KEEP_ROWS=2304 SGLANG_X_DFLASH_KEEP_ROWS_HOST=1"
COMMON_ENV="PYTHONPATH=${SGLANG_PY} NCCL_GIN_TYPE=3 NCCL_CUMEM_ENABLE=1 SGLANG_LOG_MS=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=14400 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=14400 SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=120 MC_GID_INDEX=3 SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1 SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1"

ssh -n ${SSH_OPTS} "root@${IP}" "mkdir -p ${HOST_WORK_DIR}/scripts ${HOST_WORK_DIR}/mc"
scp -q -o BatchMode=yes "${SCRIPT_DIR}/node_engine.sh" "${SCRIPT_DIR}/wait_ready.sh" "root@${IP}:${HOST_WORK_DIR}/scripts/"
ssh -n ${SSH_OPTS} "root@${IP}" "IMG='${IMG:-sglang-glm53f-6000d:repro}' SGLANG_PY='${SGLANG_PY}' bash ${HOST_WORK_DIR}/scripts/node_engine.sh box"

L3_ARGS_A=""
L3_ARGS_B=""
MC_ENV=""
if [[ -n "${MCMASTER_IP:-}" ]]; then
  for e in a b; do
    devs="mlx5_1,mlx5_2,mlx5_3,mlx5_4"
    [[ "${e}" == "b" ]] && devs="mlx5_5,mlx5_6,mlx5_7,mlx5_8"
    ssh ${SSH_OPTS} "root@${IP}" python3 - "${MCMASTER_IP}" "${devs}" "${L3PT:-8192}" "${L3TAG:-glm53}" "${HOST_WORK_DIR}/mc/l3-${TAG}-${e}.json" <<'PY'
import json
from pathlib import Path
import sys

master_ip, devs, l3pt, l3tag, out_path = sys.argv[1:6]
cfg = {
    "master_server_address": f"{master_ip}:50051",
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "rdma",
    "device_name": devs,
    "global_segment_size": 0,
    "local_buffer_size": 16777216,
    "prefetch_threshold": int(l3pt),
    "extra_backend_tag": f"{l3tag}-pp4-12-11-11-11",
}
p = Path(out_path)
p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
json.loads(p.read_text(encoding="utf-8"))
PY
  done
  L3_ARGS_A="--hicache-storage-backend mooncake --hicache-storage-backend-extra-config @/work/mc/l3-${TAG}-a.json --hicache-storage-prefetch-retry-poll-interval 0"
  L3_ARGS_B="--hicache-storage-backend mooncake --hicache-storage-backend-extra-config @/work/mc/l3-${TAG}-b.json --hicache-storage-prefetch-retry-poll-interval 0"
  MC_ENV="MOONCAKE_LOCAL_HOSTNAME=${IP} SGLANG_HICACHE_MOONCAKE_REUSE_TE=0"
fi

KVEV_A=""
KVEV_B=""
if [[ "${CACHE_AWARE_ROUTING}" == "1" ]]; then
  KVEV_A="5557:5558"
  KVEV_B="5567:5568"
fi

BASE_ARGS="--max-running-requests ${BMAX} --cuda-graph-max-bs-decode ${BMAX} --disable-prefill-cuda-graph \
  --max-mamba-cache-size ${SLOTS} --chunked-prefill-size ${CHUNK} --dtype bfloat16 \
  --speculative-algorithm DFLASH --speculative-draft-model-path ${DRAFT_MODEL_PATH} \
  --speculative-draft-attention-backend fa4 --speculative-num-draft-tokens ${DRAFT_BLOCK_SIZE} \
  --mem-fraction-static ${MEMF} --max-total-tokens ${MTT} --mamba-ssm-dtype float32 \
  --enable-hierarchical-cache --hicache-size ${HICACHE_GB} --hicache-write-policy write_through --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor ${PAGING} \
  --decode-log-interval 1 --enable-cache-report --admin-api-key ${ADMIN_KEY} \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake --disaggregation-ib-device ${IB_MAP_PATH}"

ALL_ENV="${COMMON_ENV} ${PP_ENV} ${OPT_ENV} ${DFLASH_ENV} ${MC_ENV} ${PREFILL_EXTRA_ENV:-}"

PREFILL_BOOTSTRAP_PORT_A="${PREFILL_BOOTSTRAP_PORT_A:-9200}"
PREFILL_BOOTSTRAP_PORT_B="${PREFILL_BOOTSTRAP_PORT_B:-9201}"

ssh -n ${SSH_OPTS} "root@${IP}" "SGLANG_PY='${SGLANG_PY}' PORT=30000 BASE_GPU=0 KV_EVENTS_PORT_PAIR='${KVEV_A}' ENVS='${ALL_ENV}' bash ${HOST_WORK_DIR}/scripts/node_engine.sh serve-prefill ${TAG}-a pp 4 ${BASE_ARGS} --disaggregation-bootstrap-port ${PREFILL_BOOTSTRAP_PORT_A} ${L3_ARGS_A} ${PREFILL_EXTRA_ARGS:-}"
if [[ "${SKIP_ENGINE_B:-0}" != "1" ]]; then
  sleep 10
  ssh -n ${SSH_OPTS} "root@${IP}" "SGLANG_PY='${SGLANG_PY}' PORT=30300 BASE_GPU=4 KV_EVENTS_PORT_PAIR='${KVEV_B}' ENVS='${ALL_ENV}' bash ${HOST_WORK_DIR}/scripts/node_engine.sh serve-prefill ${TAG}-b pp 4 ${BASE_ARGS} --disaggregation-bootstrap-port ${PREFILL_BOOTSTRAP_PORT_B} ${L3_ARGS_B} ${PREFILL_EXTRA_ARGS:-}"
fi

ssh -n ${SSH_OPTS} "root@${IP}" "bash ${HOST_WORK_DIR}/scripts/wait_ready.sh ${HOST_WORK_DIR}/logs/${TAG}-a.node0.log ${READY_TIMEOUT_SECS} 30000"
if [[ "${SKIP_ENGINE_B:-0}" != "1" ]]; then
  ssh -n ${SSH_OPTS} "root@${IP}" "bash ${HOST_WORK_DIR}/scripts/wait_ready.sh ${HOST_WORK_DIR}/logs/${TAG}-b.node0.log ${READY_TIMEOUT_SECS} 30300"
fi
