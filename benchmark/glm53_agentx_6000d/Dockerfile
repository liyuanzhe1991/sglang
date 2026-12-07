# Self-contained SGLang + GLM-5.3-Flash-NVFP4 Reproduction Image for NVIDIA RTX 6000D (SM120)
# Base image includes CUDA 13.0, PyTorch, FlashInfer, TileLang, DeepGEMM, sgl-router, and Mooncake.
ARG BASE_IMAGE=docker.m.daocloud.io/lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439
FROM ${BASE_IMAGE}

# 1. Install FlashInfer RDMA MoE all-to-all overlay directly into site-packages
COPY build_ctx/overlay_rdma/flashinfer_overlay/flashinfer/ /opt/sglang/lib/python3.12/site-packages/flashinfer/

# 2. Harden Mooncake store REST endpoint to bind 127.0.0.1 instead of 0.0.0.0
RUN python3 -c 'import pathlib; p = pathlib.Path("/opt/sglang/lib/python3.12/site-packages/mooncake/mooncake_store_service.py"); s = p.read_text(); p.write_text(s.replace("web.TCPSite(runner, \"0.0.0.0\", port)", "web.TCPSite(runner, \"127.0.0.1\", port)"))'

# 3. Bake unified SGLang `toklin/glm53-dev` source tree + prebuilt Rust/C++ .so extensions
COPY build_ctx/sglang/ /opt/sglang-glm53-dev/
COPY build_ctx/prebuilt_so/ /opt/sglang-glm53-dev/python/sglang/

# 4. Bake SM120 DeepGEMM MegaMoE cubins, static EP16 expert placement, RoCEv2 NIC map, and tokenizer metadata
COPY build_ctx/assets/ /opt/glm53-assets/

ENV PYTHONPATH=/opt/sglang-glm53-dev/python \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NCCL_IB_GID_INDEX=3 \
    NCCL_IB_TC=160 \
    MC_GID_INDEX=3

WORKDIR /work
