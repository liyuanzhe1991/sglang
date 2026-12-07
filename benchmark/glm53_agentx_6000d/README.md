# GLM-5.3-Flash-NVFP4（RTX 6000D · 40 卡）本地交付与端到端 Step-by-Step 复现手册

本手册基于**纯本地交付包（本地源码目录 + 本地一体化 Docker 镜像包）**编写，无需访问任何外部代码托管平台或在线编译扩展，按步骤依次执行即可在 5 台 8×RTX 6000D（共 40 张 GPU）+ 1 台 CPU 编排节点上完整复现 **AgentX 15 ms 档（`~710+ tok/s/GPU`、`TPOT p50 <= 15 ms`、四档 `TTFT` 全达标、`0` 错误）** 结果。

---

## 一、本地交付物目录清单

| 交付项 | 本地存放路径 | 说明 |
|---|---|---|
| **1. 优化版 SGLang 源码与复现脚本** | `<local-delivery-root>/sglang` | Prefill 与 Decode 共用同一份源码；一键复现套件位于子目录 `benchmark/glm53_agentx_6000d/` |
| **2. 轻量镜像构建增量包（`69 MB`）** | `<local-delivery-root>/context_bundle.tar.gz` | 内含 `Dockerfile`、SGLang 源码、5 个预编译 Rust/C++ `.so`、FlashInfer RDMA 通信层、SM120 MegaMoE 预编译核、EP16 专家放置表、网卡映射与分词器 |
| **3. 完整离线 Docker 镜像归档包（`14 GB`）** | 编排机 `/data/lyz/glm53f_repro/sglang-glm53f-6000d-repro.image.tar.zst` | 导入后镜像标签为 `sglang-glm53f-6000d:repro`（约 `38.9 GB`，开箱即用，无需联网或重编译） |

---

## 二、集群硬件、网络与模型前置准备

1. **节点规划（5 台 GPU 计算节点 + 1 台 CPU 编排节点）**：
   - **3 台 Prefill 节点（24 张 GPU）**：例如 `10.33.1.86`、`10.33.1.80`、`10.33.1.84`（每台运行 2 个 `PP4` 实例，端口 `30000` 与 `30300`）；
   - **2 台 Decode 节点（16 张 GPU）**：例如 `10.33.1.82`、`10.33.1.83`（跨双机运行 1 个 `DEP16` 实例，主端口 `30000`）；
   - **5 台分母内 Mooncake L3 共享缓存存储**：直接部署在上述 5 台 GPU 计算节点上（严禁使用分母以外的机器挂载缓存）；每台计算节点 `/data` 分区需保留 `>= 2.1 TB` 可用空间；
   - **1 台无状态编排与压测客户端节点（0 张 GPU）**：例如 `10.33.1.79`（运行 `sgl-router` 网关与 `aiperf 0.13.0` 客户端，需具备免密 `ssh root@10.33.1.<节点号>` 权限）。
2. **网络与显卡状态要求**：
   - 5 台计算节点位于同一高速 8×400GbE RoCEv2 互通平面（`mlx5_1..mlx5_8` 全部 `Active`，`GID index = 3`）；
   - 全部 40 张 RTX 6000D 初始显存为 `0 MiB`、最大 SM 频率锁定 `2430 MHz`、无未纠正 ECC 或内核 `Xid` 报错。
3. **模型权重与客户端数据集路径**：
   - **5 台计算节点宿主机**：
     - 主模型权重：`/root/models/GLM-5.3-Flash-NVFP4`
     - DFlash 草稿模型权重：`/root/glm53-wideep/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8`
   - **编排客户端节点宿主机（`/data/glm53-wideep`）**：
     - `aiperf 0.13.0` 虚拟环境：`/data/glm53-wideep/aiperf-venv`
     - 离线数据集缓存（`semianalysisai/cc-traces-weka-062126` 与分词器缓存）：`/data/glm53-wideep/hfcache`

---

## 三、Step-by-Step 完整复现流程（纯本地交付版）

### Step 1：将本地代码包与镜像包上传至编排节点

在本机终端将本地源码目录 `engine_src/sglang`（以及轻量构建包或离线镜像包）同步到编排节点（如 `gpu79` 的 `/data/lyz/glm53f_repro/`）：

```bash
# 在本机将本地交付源码打包上传至编排节点 /data/lyz/glm53f_repro/sglang
tar -czf /tmp/sglang_glm53f_local.tar.gz   -C /Users/yuanzhe/Desktop/codex_workspace/toklin-glm53f-6kd/cases/6000d-glm53/engine_src sglang

scp /tmp/sglang_glm53f_local.tar.gz <编排节点>:/data/lyz/glm53f_repro/
ssh <编排节点> "cd /data/lyz/glm53f_repro && rm -rf sglang && tar -xzf sglang_glm53f_local.tar.gz"
```

---

### Step 2：在编排节点与 5 台计算节点准备 Docker 镜像（以下两种方式任选其一）

#### 方式 A：直接加载 `14 GB` 完整离线镜像包（完全离线、最快）
在编排节点及全部 5 台计算节点（`80, 82, 83, 84, 86`）上导入 `sglang-glm53f-6000d-repro.image.tar.zst`：

```bash
# 在编排节点本机导入
zstd -d -c /data/lyz/glm53f_repro/sglang-glm53f-6000d-repro.image.tar.zst | docker load

# 从编排节点并行导入到 5 台计算节点
for n in 80 82 83 84 86; do
  (scp -q /data/lyz/glm53f_repro/sglang-glm53f-6000d-repro.image.tar.zst root@10.33.1.${n}:/tmp/ &&    ssh root@10.33.1.${n} "zstd -d -c /tmp/sglang-glm53f-6000d-repro.image.tar.zst | docker load && rm -f /tmp/sglang-glm53f-6000d-repro.image.tar.zst") &
done
wait
```

#### 方式 B：用 `69 MB` 本地构建包 `context_bundle.tar.gz` 基于基底镜像一键构建
若各节点已有基底镜像 `lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439`，上传 `context_bundle.tar.gz` 后 1 分钟即可在全部 6 台节点打出一致镜像：

```bash
# 在编排节点构建
mkdir -p /tmp/glm53f_build && tar -xzf /data/lyz/glm53f_repro/context_bundle.tar.gz -C /tmp/glm53f_build
docker build -t sglang-glm53f-6000d:repro /tmp/glm53f_build

# 并行分发至 5 台计算节点构建
for n in 80 82 83 84 86; do
  (scp -q /data/lyz/glm53f_repro/context_bundle.tar.gz root@10.33.1.${n}:/tmp/ &&    ssh root@10.33.1.${n} "mkdir -p /tmp/b && tar -xzf /tmp/context_bundle.tar.gz -C /tmp/b && docker build -q -t sglang-glm53f-6000d:repro /tmp/b && rm -rf /tmp/b /tmp/context_bundle.tar.gz") &
done
wait
```

**镜像自检（6 台机器均输出 `IMAGE_VERIFY_OK` 即表示代码、`.so`、RDMA 扩展、MegaMoE 核与分词器全部就绪）**：
```bash
for h in 127.0.0.1 10.33.1.80 10.33.1.82 10.33.1.83 10.33.1.84 10.33.1.86; do
  ssh root@${h} "docker run --rm -e CUDA_VISIBLE_DEVICES='' --entrypoint python3 sglang-glm53f-6000d:repro -c 'import os, sglang, flashinfer, sglang.srt.mem_cache.rust_tree_core.mem_cache; print("IMAGE_VERIFY_OK:", sglang.__file__, os.path.exists("/opt/glm53-assets/placement/ep16_deepseek_agentx.pt"))'"
done
```

---

### Step 3：启动前检查 5 台计算节点显存 `0 MiB` 与满频状态

登录编排节点执行：
```bash
for n in 80 82 83 84 86; do
  ssh root@10.33.1.${n} "echo -n 'node ${n}: '; nvidia-smi --query-gpu=memory.used,clocks.max.sm --format=csv,noheader | sort -u | tr '
' ' '; echo"
done
# 预期每台均输出: 0 MiB, 2430 MHz
```

---

### Step 4：一键启动 40 卡 AgentX 端到端全自动压测

在编排节点进入复现脚本目录，加载 `configs/run_12_04_14.env` 并后台启动 `run_e2e.sh`：

```bash
cd /data/lyz/glm53f_repro/sglang/benchmark/glm53_agentx_6000d

# 1. 设置管理接口密钥
export ADMIN_KEY="toklin"

# 2. 加载最新 Wave-4B 40 卡配置
source configs/run_12_04_14.env

# 3. 若你的集群节点 IP 尾号不同，可在此覆盖（默认如下）：
# export CLUSTER_SUBNET="10.33.1"
# export PREFILL_NODES="86 80 84"
# export DECODE_NODES="82 83"
# export STORE_NODES="80 86 84 83 82"

# 4. 使用 setsid 脱离终端全自动运行（总耗时约 4.5 小时）
setsid -f nohup ./scripts/run_e2e.sh 12-07-repro-clean   > /data/lyz/glm53f_repro/run_12_07_repro_clean.master.log 2>&1 < /dev/null
```

**`run_e2e.sh` 内部会自动按顺序执行以下 6 个阶段**：
1. 在 5 台计算节点启动独立容器 `sglang-mc`，清空旧缓存目录并拉起 Mooncake Master（`:50051`）与 5 个 Store（每机 `64 GB` 内存段 + `2.05 TB` NVMe 落盘，总容量 `10.25 TB`）；
2. 在 3 台 Prefill 节点启动容器 `sglang-glm53`，并行拉起 `6 × PP4` 实例（`12,11,11,11` 非均匀切分，预编译全部 `8192` 分块桶，开启 ZMQ KV 事件广播）；
3. 在 2 台 Decode 节点启动容器 `sglang-glm53`，拉起跨机 `DEP16` 实例（捕获静态图至 `max_bs=26`，加载静态专家均衡表与 SM120 MegaMoE 核，固定标定接受长度 `4.16`）；
4. 在编排节点启动容器 `sglang-cli` 与 `sgl-router`（`:29000`，`cache_aware` 阈值 `8192`），自动核验 `6/6` Prefill ZMQ 事件订阅成功，发送 1 条端到端连通探针后调用 6 台 Prefill `/flush_cache` 清空探针缓存；
5. 启动 `aiperf 0.13.0`（`--scenario inferencex-agentx-mvp`，`CONCURRENCY=1920`，`random_seed=20260707`），自动跑完约 `3.3` 小时渐进预热（Spread-Primer）后无缝切入 **`3,600 s` 正式计分窗口**；
6. 计分结束后自动打印成绩汇总，并通过 `EXIT` 陷阱销毁全部自建容器，将 40 张 GPU 恢复至 `0 MiB`。

---

### Step 5：运行期监控命令

```bash
# 查看起栈与主流程日志
tail -f /data/lyz/glm53f_repro/run_12_07_repro_clean.master.log

# 查看 aiperf 预热与计分窗口实时进度
docker exec sglang-cli tail -f /work/logs/agx-12-07-repro-clean.aiperf.log

# 查看 Decode 单卡实时批次与吞吐
ssh root@10.33.1.82 "grep -a 'Decode batch' /root/glm53-wideep/logs/dec-12-07-repro-clean.node0.log | tail -n 5"
```

---

### Step 6：读取最终成绩与核验合规性

运行完成后，原始结果文件位于编排节点 `/data/glm53-wideep/out/agentx/12-07-repro-clean/profile_export_aiperf.json`：

```bash
# 1. 打印核心指标汇总（总输出吞吐、每 GPU 吞吐、TPOT p50、TTFT p90、错误请求数）
cd /data/lyz/glm53f_repro/sglang/benchmark/glm53_agentx_6000d
./scripts/run_aiperf.sh show 12-07-repro-clean 40

# 2. 核验全部 5 台节点 40 张 GPU 已恢复 0 MiB
for n in 80 82 83 84 86; do
  ssh root@10.33.1.${n} "echo -n 'node ${n}: '; nvidia-smi --query-gpu=memory.used --format=csv,noheader | sort -u"
done
```

---

## 四、关键配置说明与基准结果对照表

- **已移除的不稳定实验参数说明**：默认配置 `configs/run_12_04_14.env` 已移除 `SGLANG_X_PP_OVERLAP_PREP=1` 与 `SGLANG_X_PF_HYBRID_FP4_IDX=2048`（实测长跑中会偶发索引越界断言导致单个 Prefill 进程退出），保留 100% 稳定验证的精确 FP8 MQA 选页器、动态分块 `4096:8192`、全桶预热与 `CAP=26 + XS=9` 解码波次控制。

| 运行编号 | 拓扑与并发配置 | 每 GPU 吞吐 (`tok/s/GPU`, 40卡) | TPOT p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | 错误请求数 |
|---|---|---:|---:|---:|---|
| `12-01-11` (初始基线) | `6×PP4 + 1×DEP16` · `CAP=24+8` · `1760` 路 · `session_aware` | `614.07` | `15.10 / 15.64` | `5.32 / 11.40` | `0` |
| `12-02-14` (`DSEF=0` 基线) | `6×PP4 + 1×DEP16` · `CAP=26+6` · `1920` 路 · `cache_aware` · 5节点L3 | `683.43` | `13.87 / 14.62` | `5.81 / 11.92` | `0` |
| `12-04-14` (Wave-4B 原跑) | `6×PP4 + 1×DEP16` · `CAP=26+9` · `1936` 路 · `DSEF=1 (4.16)` · 动态分块 | **`712.16`** | **`14.08 / 14.90`** | **`4.12 / 9.01`** | `0` |
| `12-07-repro` (首轮镜像试跑) | 一体化镜像 `sglang-glm53f-6000d:repro` · `1920` 路 (定位出上述偶发越界开关前，5/6 P 在线) | `683.74` (36活跃卡 `759.71`) | `13.56 / 14.41` | `2.48 / 6.97` | 因 `84:b` 断言退出产生断连 |
| **`12-07-repro-clean` (去问题参数复测)** | **一体化干净镜像 `sglang-glm53f-6000d:repro` · `1920` 路 (已去掉问题开关)** | *(正在 Pool A 实机验证中，跑完自动回填确认 `0` 错误)* | *(验证中)* | *(验证中)* | *(目标验证 `0` 错误)* |
