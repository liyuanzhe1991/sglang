#!/usr/bin/env bash
# Launch DEP-N PD-decode engine across DECODE_NODES using the unified SGLang branch (SGLANG_PY).
# Requires ADMIN_KEY in environment. Default readiness timeout is 1800 s to cover cold JIT
# and 16,384-item DeepGEMM warmup when SGLANG_X_RDMA_ALLOW_OVERLAP=1 is enabled.
set -euo pipefail

: "${ADMIN_KEY:?Please export ADMIN_KEY before launching engines}"
TAG="${1:?engine tag}"
TOTAL_RANKS="${2:?total EP/DP ranks (e.g. 16)}"
NODES="${3:?space-separated decode node ids}"
BMAX="${4:-24}"
MTT="${5:-8000000}"
ACC="${6:-4.2}"
RES="${7:-8192}"
shift 7 || true

CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
HOST_WORK_DIR="${HOST_WORK_DIR:-/root/glm53-wideep}"
SGLANG_PY="${SGLANG_PY:-/opt/sglang-glm53-dev/python}"
IB_MAP_PATH="${IB_MAP_PATH:-/opt/glm53-assets/ib_map.json}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/work/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE:-6}"
EXTRA_SLOTS="${DECODE_EXTRA_SLOTS:-8}"
MFS="${DECODE_MEM_FRACTION:-0.9}"
DECODE_READY_TIMEOUT="${DECODE_READY_TIMEOUT:-${READY_TIMEOUT_SECS:-1800}}"
SSH_OPTS="-n -o BatchMode=yes -o ConnectTimeout=10"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NODE0="$(awk '{print $1}' <<< "${NODES}")"
NODE0_IP="${CLUSTER_SUBNET}.${NODE0}"
NNODES="$(wc -w <<< "${NODES}" | tr -d ' ')"

COMMON_ENV="PYTHONPATH=${SGLANG_PY} NCCL_GIN_TYPE=3 NCCL_CUMEM_ENABLE=1 SGLANG_JIT_DEEPGEMM_FAST_WARMUP=${DEEPGEMM_FAST_WARMUP:-1} SGLANG_LOG_MS=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=14400 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=14400 SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=120 MC_GID_INDEX=3 SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1"
DFLASH_ENV="SGLANG_X_DFLASH_FA4_RING=1 SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 SGLANG_X_DFLASH_DP_DRAFT_GRAPH=${DGRAPH:-1} SGLANG_X_DFLASH_HEAD_FP8=${DFP8:-1} SGLANG_X_DFLASH_DRAFT_FP8=${DFP8:-1}"
DEFAULT_FP8_SHAPES="24896x4096,4096x8192,4096x16384,16384x1536"
if [[ "${DSEF:-0}" == "1" ]]; then
  if [[ -z "${ACCSEF:-}" ]]; then
    echo "COMPLIANCE ERROR: DSEF=1 (shared-expert FP8) requires recalibrated ACCSEF!" >&2
    exit 1
  fi
  ACC="${ACCSEF}"
  DEFAULT_FP8_SHAPES="${DEFAULT_FP8_SHAPES},4096x4096,4096x2048"
fi
OPT_ENV="SGLANG_DSA_TILELANG_ALL_DIVISOR_GROUPS=1 SGLANG_PREFILL_FP8_PROJ_SHAPES=${DECODE_FP8_SHAPES:-${DEFAULT_FP8_SHAPES}} SGLANG_PREFILL_FP8_PROJ_MIN_ROWS=1"

SIM_ENV=""
if [[ "${ACC}" != "nat" ]]; then
  SIM_ENV="SGLANG_SIMULATE_ACC_LEN=${ACC} SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"
fi

ALL_ENV="${COMMON_ENV} ${DFLASH_ENV} ${OPT_ENV} ${SIM_ENV} ${DECODE_EXTRA_ENV:-}"

PLACE_ARGS=""
if [[ -n "${EXPERT_PLACEMENT_PATH:-}" ]]; then
  PLACE_ARGS="--init-expert-location ${EXPERT_PLACEMENT_PATH}"
fi

rank=0
for n in ${NODES}; do
  ip="${CLUSTER_SUBNET}.${n}"
  ssh ${SSH_OPTS} "root@${ip}" "mkdir -p ${HOST_WORK_DIR}/scripts"
  scp -q -o BatchMode=yes "${SCRIPT_DIR}/node_engine.sh" "${SCRIPT_DIR}/wait_ready.sh" "root@${ip}:${HOST_WORK_DIR}/scripts/"
  ssh ${SSH_OPTS} "root@${ip}" "IMG='${IMG:-sglang-glm53f-6000d:repro}' SGLANG_PY='${SGLANG_PY}' bash ${HOST_WORK_DIR}/scripts/node_engine.sh box"
  ssh ${SSH_OPTS} "root@${ip}" "SGLANG_PY='${SGLANG_PY}' A2A=flashinfer_rdma ENVS='${ALL_ENV}' bash ${HOST_WORK_DIR}/scripts/node_engine.sh serve-decode ${TAG} ${TOTAL_RANKS} ${NNODES} ${rank} ${NODE0_IP} ${BMAX} \
    --disable-prefill-cuda-graph --disable-radix-cache \
    --max-mamba-cache-size $(( TOTAL_RANKS * (BMAX + EXTRA_SLOTS) )) \
    --chunked-prefill-size $(( TOTAL_RANKS * 1024 )) --dtype bfloat16 \
    --flashinfer-rdma-max-tokens-per-rank $(( BMAX * DRAFT_BLOCK_SIZE )) \
    --speculative-algorithm DFLASH --speculative-draft-model-path ${DRAFT_MODEL_PATH} \
    --speculative-draft-attention-backend fa4 --speculative-num-draft-tokens ${DRAFT_BLOCK_SIZE} \
    --enable-linear-replayssm-spec --mem-fraction-static ${MFS} --max-total-tokens ${MTT} \
    --decode-log-interval 1 --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 4096 \
    --stream-interval 20 --admin-api-key ${ADMIN_KEY} \
    --disaggregation-mode decode --disaggregation-transfer-backend mooncake --disaggregation-bootstrap-port 8998 \
    --disaggregation-ib-device ${IB_MAP_PATH} --num-reserved-decode-tokens ${RES} \
    --disaggregation-decode-extra-slots ${EXTRA_SLOTS} --enable-cache-report ${PLACE_ARGS} $*"
  rank=$(( rank + 1 ))
done

ssh ${SSH_OPTS} "root@${NODE0_IP}" "bash ${HOST_WORK_DIR}/scripts/wait_ready.sh ${HOST_WORK_DIR}/logs/${TAG}.node0.log ${DECODE_READY_TIMEOUT} 30000"
