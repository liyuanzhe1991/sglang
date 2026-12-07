#!/usr/bin/env bash
# Assemble build context on gpu79 from the freshly cloned repository + prebuilt binary assets,
# build `sglang-glm53f-6000d:repro` on gpu79, and build/verify identically across Pool A GPU nodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${BENCH_DIR}/../.." && pwd)"

IMAGE_TAG="${IMAGE_TAG:-sglang-glm53f-6000d:repro}"
TARGET_NODES="${TARGET_NODES:-80 82 83 84 86}"
CLUSTER_SUBNET="${CLUSTER_SUBNET:-10.33.1}"
ASSET_SRC_NODE="${ASSET_SRC_NODE:-83}"
BUILD_WS="${BUILD_WS:-/data/lyz/glm53f_repro/image_build_ctx}"
SAVE_TAR="${SAVE_TAR:-/data/lyz/glm53f_repro/context_bundle.tar.gz}"

echo "=== [1/4] Assembling clean Docker build context at ${BUILD_WS} ==="
rm -rf "${BUILD_WS}"
mkdir -p "${BUILD_WS}/build_ctx/sglang" \
         "${BUILD_WS}/build_ctx/prebuilt_so/srt/rust_extensions" \
         "${BUILD_WS}/build_ctx/prebuilt_so/srt/mem_cache/rust_tree_core" \
         "${BUILD_WS}/build_ctx/overlay_rdma" \
         "${BUILD_WS}/build_ctx/assets/dgk" \
         "${BUILD_WS}/build_ctx/assets/placement" \
         "${BUILD_WS}/build_ctx/assets/tok"

cp "${BENCH_DIR}/Dockerfile" "${BUILD_WS}/Dockerfile"
git -C "${REPO_DIR}" archive --format=tar HEAD | tar -xf - -C "${BUILD_WS}/build_ctx/sglang"
git -C "${REPO_DIR}" rev-parse HEAD > "${BUILD_WS}/build_ctx/sglang/COMMIT_SHA.txt"

SRC_IP="${CLUSTER_SUBNET}.${ASSET_SRC_NODE}"
scp -q -r -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/overlay_rdma/flashinfer_overlay" "${BUILD_WS}/build_ctx/overlay_rdma/"
scp -q -r -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/dgk/build_root" "${BUILD_WS}/build_ctx/assets/dgk/"
scp -q -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/placement/ep16_deepseek_agentx.pt" "${BUILD_WS}/build_ctx/assets/placement/"
scp -q -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/ib_map.json" "${BUILD_WS}/build_ctx/assets/ib_map.json"
scp -q -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/n2/sglang-unified-dev/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so" \
  "${BUILD_WS}/build_ctx/prebuilt_so/srt/mem_cache/rust_tree_core/"
scp -q -o BatchMode=yes "root@${SRC_IP}:/root/glm53-wideep/n2/sglang-unified-dev/python/sglang/srt/rust_extensions/"*.so \
  "${BUILD_WS}/build_ctx/prebuilt_so/srt/rust_extensions/"
cp -r /data/glm53-wideep/tok/glm53 "${BUILD_WS}/build_ctx/assets/tok/"

tar -czf "${SAVE_TAR}" -C "${BUILD_WS}" Dockerfile build_ctx
ls -lh "${SAVE_TAR}"

echo "=== [2/4] Building ${IMAGE_TAG} on orchestrator (gpu79) ==="
docker build -t "${IMAGE_TAG}" "${BUILD_WS}"

echo "=== [3/4] Distributing build bundle & building ${IMAGE_TAG} across Pool A nodes [${TARGET_NODES}] in parallel ==="
pids=()
for n in ${TARGET_NODES}; do
  (
    ip="${CLUSTER_SUBNET}.${n}"
    ssh -n -o BatchMode=yes "root@${ip}" "rm -rf /tmp/glm53f_img_ctx && mkdir -p /tmp/glm53f_img_ctx"
    scp -q -o BatchMode=yes "${SAVE_TAR}" "root@${ip}:/tmp/glm53f_img_ctx/ctx.tar.gz"
    ssh -n -o BatchMode=yes "root@${ip}" "cd /tmp/glm53f_img_ctx && tar -xzf ctx.tar.gz && docker build -q -t '${IMAGE_TAG}' . && rm -rf /tmp/glm53f_img_ctx"
    echo "  [node ${n}] Built ${IMAGE_TAG} OK"
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

echo "=== [4/4] CPU-Only Self-Check inside ${IMAGE_TAG} across gpu79 + [${TARGET_NODES}] ==="
VERIFY_PY='import os, sglang, flashinfer; p=sglang.__file__; assert "/opt/sglang-glm53-dev/python" in p, p; import sglang.srt.mem_cache.rust_tree_core.mem_cache as mc; print("IMAGE_VERIFY_OK:", p, os.path.exists("/opt/glm53-assets/placement/ep16_deepseek_agentx.pt"), os.path.exists("/opt/glm53-assets/tok/glm53/tokenizer.json"))'
docker run --rm -e CUDA_VISIBLE_DEVICES="" --entrypoint python3 "${IMAGE_TAG}" -c "${VERIFY_PY}"
for n in ${TARGET_NODES}; do
  ssh -n -o BatchMode=yes "root@${CLUSTER_SUBNET}.${n}" "docker run --rm -e CUDA_VISIBLE_DEVICES='' --entrypoint python3 '${IMAGE_TAG}' -c '${VERIFY_PY}'"
done
echo "[ALL NODES IMAGE READY] ${IMAGE_TAG}"
