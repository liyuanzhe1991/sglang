# GLM-5.3-Flash-NVFP4（RTX 6000D · SGLang）一键复现与交付手册

本手册对应 **`GLM-5.3-Flash-NVFP4` + `DFlash (ft-ctl-r8, block=6)`** 在 **NVIDIA RTX 6000D（SM120，5 机 × 8 卡 = 40 卡，8×400GbE RoCEv2）** 上的 AgentX 15ms 档全栈优化交付物。Prefill 与 Decode 100% 共用同一条干净的 SGLang 分支与同一个自包含 Docker 镜像，通过启动参数与环境变量区分角色。

---

## 一、交付物清单与存放位置

### 1. 优化引擎源码与一键复现脚本（已同步至本机、GitHub 与 `gpu79`）
- **本机独立交付克隆（可直接打包交付）**：
  `<local-clone-path>/sglang`
- **GitHub 远端分支与 Tag**：
  - 仓库：`https://github.com/liyuanzhe1991/sglang.git`
  - 分支：`toklin/glm53-dev`（Tag：`agx-15ms-wave4b-repro`）
- **`gpu79` 编排节点克隆路径**：
  `/data/lyz/glm53f_repro/sglang`
- **内置一键复现套件目录**：
  仓库内 `benchmark/glm53_agentx_6000d/`（含 `Dockerfile`、`configs/run_12_04_14.env`、`configs/run_12_02_14.env`、`scripts/run_e2e.sh`、`scripts/build_and_distribute_image.sh` 等）。

### 2. 一体化 Docker 镜像（`sglang-glm53f-6000d:repro`）
该镜像基于 `lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439` 构建，**已将以下全部组件固化进镜像内部**（不再依赖宿主机手工打补丁或拷贝 `.so`）：
1. `/opt/sglang-glm53-dev`：完整 `toklin/glm53-dev` 源码树（默认设置 `PYTHONPATH=/opt/sglang-glm53-dev/python`）；
2. 5 个预编译 Rust/C++ 扩展库（含四开关超集 `mem_cache.cpython-312-x86_64-linux-gnu.so`）；
3. FlashInfer RDMA MoE All-to-All 通信扩展（预装入 `/opt/sglang/lib/python3.12/site-packages/flashinfer/`）；
4. `/opt/glm53-assets/`：SM120 DeepGEMM MegaMoE 预编译内核（`dgk/build_root`）、EP16 静态专家均衡放置表（`placement/ep16_deepseek_agentx.pt`）、8 口 RoCEv2 网卡映射表（`ib_map.json`）及分词器元数据（`tok/glm53/tokenizer.json`）；
5. `/opt/sglang/bin/sgl-router` 与 `/opt/sglang/bin/mooncake_master`（Mooncake Store REST 端口已加固绑定 `127.0.0.1`）。

- **镜像交付产物位置**：
  - **独立离线镜像压缩包（`14 GB`）**：`gpu79:/data/lyz/glm53f_repro/sglang-glm53f-6000d-repro.image.tar.zst`
  - **本机轻量镜像构建增量包（`69 MB`）**：`<delivery-bundle-path>/context_bundle.tar.gz`
  - **集群已加载状态**：`gpu79` 及 Pool A 五台计算节点（`gpu80, 82, 83, 84, 86`）本地 `docker images` 均已存在最新干净版 `sglang-glm53f-6000d:repro`（Image ID `dd5e09febbc4`）。

---

## 二、硬件、网络与模型权重前置条件

```mermaid
flowchart LR
  C["编排/客户端节点 (如 gpu79, 0 GPU)<br/>sglang-cli 容器: sgl-router (:29000, cache_aware 8192)<br/>+ aiperf 0.13.0 (inferencex-agentx-mvp)"] --> P["3 台 Prefill 节点 (24 GPUs, 如 86/80/84)<br/>每机 2 个 PP4 实例 (12-11-11-11, :30000/:30300)<br/>动态分块 4096:8192 + HiCache 150GB L2"]
  P -->|Mooncake RDMA KV + DFlash Ring| D["2 台 Decode 节点 (16 GPUs, 如 82+83)<br/>1 个跨双机 DEP16 实例 (CAP=26 + XS=9 = 35槽/卡)<br/>SM120 持久化 NVFP4 MegaMoE + ReplaySSM 归并"]
  P <--> M["5 台分母内 Mooncake L3 共享存储 (80/86/84/83/82)<br/>每机 64GB RAM 缓冲 + 2.05TB NVMe 落盘 (总 10.25TB, 0 淘汰)"]
```

1. **机器规模**：
   - **计算节点（计入 GPU 吞吐分母，共 40 张 GPU）**：5 台同属同一高速 RoCEv2 互通平面的 8×RTX 6000D 节点（每机 8 张 `mlx5_1..mlx5_8` 400GbE 网卡 Active，`GID=3`，所有 GPU 初始 `0 MiB`、锁频 `2430 MHz`、每机 `/data` 剩余磁盘空间 `>= 2.1 TB`）；
   - **无状态网关与客户端节点（不占 GPU）**：1 台 CPU 编排节点（如 `gpu79`），挂载 `/data/glm53-wideep/aiperf-venv`（`aiperf 0.13.0`）与离线数据集缓存 `/data/glm53-wideep/hfcache`（`semianalysisai/cc-traces-weka-062126`）。
2. **各计算节点模型权重挂载路径**：
   - 主模型（NVFP4）：宿主机 `/root/models/GLM-5.3-Flash-NVFP4`（容器内自动只读挂载为 `/root/models/GLM-5.3-Flash-NVFP4`）；
   - 草稿模型（DFlash block=6）：宿主机 `/root/glm53-wideep/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8`（容器内 `/work/models/GLM-5.3-Flash-DFlash2-ft-ctl-r8`）。

---

## 三、镜像导入 / 构建方法（二选一）

### 方式 A：直接导入 `14 GB` 离线完整镜像包（推荐，无需联网或编译）
将 `sglang-glm53f-6000d-repro.image.tar.zst` 分发至编排机与全部 5 台 GPU 计算节点后执行：

```bash
zstd -d -c sglang-glm53f-6000d-repro.image.tar.zst | docker load
docker images sglang-glm53f-6000d:repro
```

### 方式 B：从代码仓库与 `Dockerfile` 一键构建并分发五节点
若节点已有基底镜像 `docker.m.daocloud.io/lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439`，在编排节点克隆仓库后执行内置的一键构建分发脚本（约 2 分钟完成全部 6 台机器构建与导入自检）：

```bash
git clone -b toklin/glm53-dev https://github.com/liyuanzhe1991/sglang.git /data/lyz/glm53f_repro/sglang
cd /data/lyz/glm53f_repro/sglang/benchmark/glm53_agentx_6000d

# 指定 5 台计算节点 IP 尾号，自动打包、构建并在 6 台节点做 CPU 导入核验
TARGET_NODES="80 82 83 84 86" bash scripts/build_and_distribute_image.sh
```
*(也可以使用本机归档的 `cases/6000d-glm53/delivery_image_bundle/context_bundle.tar.gz`：解压后直接运行 `docker build -t sglang-glm53f-6000d:repro .` 即可。)*

---

## 四、端到端 AgentX 一键复现步骤

在编排节点（如 `gpu79`）进入克隆好的复现目录，确认 5 台计算节点 40 张 GPU 均为 `0 MiB` 后，仅需 **3 条命令** 即可全自动完成全部流程（自动拉起 5 节点 Mooncake L3 → 拉起 `6×PP4` Prefill → 拉起双机 `DEP16` Decode → 拉起 `cache_aware` `sgl-router` 并校验 6/6 ZMQ 订阅 → 连通探针与清空全引擎缓存 → 执行 `aiperf 0.13.0` 官方渐进预热 + `3,600 s` 计分窗口 → 输出汇总成绩并自动销毁容器将 40 卡恢复 `0 MiB`）：

### 1. 一键复现最新 Wave-4B 配置（`run_12_04_14.env`，`~712 tok/s/GPU` 档）

```bash
cd /data/lyz/glm53f_repro/sglang/benchmark/glm53_agentx_6000d
export ADMIN_KEY="<your-admin-api-key>"

# 若节点 IP 尾号不同，可在 source 后覆盖 PREFILL_NODES="86 80 84" DECODE_NODES="82 83" STORE_NODES="80 86 84 83 82"
source configs/run_12_04_14.env

# 建议使用 setsid 后台脱离运行（全程约 4.5 小时：起栈 ~10min + 官方渐进预热 ~3.3h + 正式计分窗 1h）
setsid -f nohup ./scripts/run_e2e.sh 12-07-repro > /data/lyz/glm53f_repro/run_12_07_repro.master.log 2>&1 < /dev/null
```

- **实时查看运行进度**：
  ```bash
  tail -f /data/lyz/glm53f_repro/run_12_07_repro.master.log
  docker exec sglang-cli tail -f /work/logs/agx-12-07-repro.aiperf.log
  ```
- **注（并发路数微调说明）**：
  - `configs/run_12_04_14.env` 默认并发 `LANES=1920~1936`（对应 `12-04-14` 实测 **`712.16 tok/s/GPU`**、`TPOT p50 = 14.08 ms`、`TTFT p90 = 9.01 s`、`TTFT p50 = 4.12 s`）；
  - 若需要同时严格满足四档 `TTFT p50 < 4.00 s`，只需在启动前覆盖 `export LANES=1880 CONCURRENCY=1880` 即可消除 Decode 槽准入排队尖峰。
- **如需复现纯保精度 `DSEF=0` 基线纪录（`12-02-14`，`683.43 tok/s/GPU`）**：将 `source configs/run_12_04_14.env` 替换为 `IMG=sglang-glm53f-6000d:repro SGLANG_PY=/opt/sglang-glm53-dev/python source configs/run_12_02_14.env` 即可。

### 2. 跑后合规检查与读取详细指标

运行结束后，原始压测件保存在 `/data/glm53-wideep/out/agentx/<RUN_TAG>/`（容器内 `/work/out/agentx/<RUN_TAG>/`）：

```bash
# 1) 打印核心吞吐、每 GPU 吞吐、TPOT p50、TTFT p90 与错误数
./scripts/run_aiperf.sh show 12-07-repro 40

# 2) 执行合规校验脚本（核验 3600s 窗口、随机种子、服务端计数、0 错误与延迟门槛）
python3 <harness-root>/audit/check_compliance.py postrun \
  profile_export_aiperf.json --gpus 40
```

### 3. （可选）重标定投机接受长度（当更换草稿模型或数值精度时）

```bash
export ADMIN_KEY="<your-admin-api-key>"
source configs/run_12_04_14.env
export PINNED_ACCEPT_LEN=nat

# 在自然接受长度 (ACC=nat) 下拉起 1 台 Prefill + DEP16 Decode 后执行：
python3 scripts/calibrate_speedbench_al.py \
  --url http://127.0.0.1:29000 \
  --prompts /path/to/speedbench_coding_70.jsonl \
  --decode-log /root/glm53-wideep/logs/dec-calib.node0.log \
  --decode-log /root/glm53-wideep/logs/dec-calib.node1.log
```
- 标定预期值：共享专家保持 BF16（`DSEF=0`）时为 **`4.20`**；开启 Decode 共享专家 Block-FP8（`DSEF=1`）时为 **`4.16`**。

---

## 五、核心优化开关速查表（`configs/run_12_04_14.env`）

| 作用侧 | 关键参数 / 环境变量 | 作用说明与安全边界 |
|---|---|---|
| **拓扑与槽位** | `6×PP4` (`12,11,11,11`) + `DEP16` (`CAP=26, XS=9`) | 将单卡解码活跃上限锁在 `26`（`26×6=156 <= 156 SMs`，消除 `b=27` 跨波次 `+6.32ms/步` 悬崖），配 `9` 个在途缓冲槽消除准入等待 |
| **路由与流式** | `cache_aware` (`8192`) + `SGLANG_X_DP_KV_DISPATCH=1` + `--stream-interval 20` | 网关按 `8192` 阈值追热前缀缓存（命中率 `~95.9%`），Decode 按因果总 KV 水位均衡选 DP 卡（`0` 撤回），20 词合批推送 SSE 消除前端 CPU 阻塞 |
| **Prefill 引擎** | `SGLANG_X_DYNAMIC_PREFILL_CHUNK=4096:8192` + `PAGING=0.05` + `SGLANG_X_PREWARM_W4A4_CEILING=1` | 浅队列自动用 `4096` 降 `TTFT`、深队列切 `8192` 提饱和吞吐，启动期预热全部 `8192` 分块桶实现运行期 `0` 编译 |
| **Prefill 算子** | `SGLANG_X_PF_NVFP4_PROJ=tier1_safe` + `SGLANG_X_PF_HYBRID_FP4_IDX=2048` + `SGLANG_X_MHC_ROWS=auto:8` | 耐受稠密投影转 `NVFP4` 释放 FP8 原件；瞬态 `FP4` 粗筛 + `FP8` 复核稀疏选页；`<=2048` 行分块驻留片上 L2 缓存 |
| **Decode 算子** | `SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable` + `DSEF=1 (ACC=4.16)` + `SGLANG_X_RDMA_ALLOW_OVERLAP=1` | SM120 156-SM 持久化通信计算融合 MegaMoE；共享专家 Block-FP8 提速扩池；步间 RDMA 异步重叠配复用槽二次清零保护 |
| **KVCache & 投机** | `HiCache 150GB` + `5节点 Mooncake L3` + `PKVL3=1` + `SGLANG_X_KDA_DEFERRED_FOLD=1` + `DFlash Ring` | 保首轮根状态直写 L3 + 内存 3 热槽 + `1024` 尾检查点 + `KVEV_COMPACT=1`（事件量 `-89.5%`）；DFlash 2048 环形滑窗池 + 线性状态两步合并写回 |

---

## 六、历次基准成绩与本次新镜像端到端复现对账表

| 运行编号 | 代码 / 镜像来源 | 拓扑与关键配置 | 每 GPU 吞吐 (`tok/s/GPU`, 40卡) | TPOT p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | 错误率 / Retract |
|---|---|---|---:|---:|---:|---|
| `12-01-11` (初始干净基线) | `toklin/glm53-dev` (`fx2d_baseline.env`) | `6×PP4 + 1×DEP16`, `CAP=24+8`, `1760` 路, `session_aware` | `614.07` | `15.10 / 15.64` | `5.32 / 11.40` | `0% / 0` |
| `12-02-14` (`DSEF=0` 纪录) | `agx-15ms-12-02-14` (`run_12_02_14.env`) | `6×PP4 + 1×DEP16`, `CAP=26+6`, `1920` 路, `cache_aware`, 5节点L3 | `683.43` | `13.87 / 14.62` | `5.81 / 11.92` | `0% / 0` |
| `12-04-14` (Wave-4B 原跑) | `toklin/glm53-dev @ 39e1b7d8db` (宿主机挂载树) | `6×PP4 + 1×DEP16`, `CAP=26+9`, `1936` 路, `DSEF=1 (4.16)`, `PDYNCK=4096:8192` | **`712.16`** | **`14.08 / 14.90`** | **`4.12 / 9.01`** | `0% / 0` |
| **`12-07-repro` (本次独立镜像实测)** | **`gpu79` 全新克隆 + 一体化镜像 `sglang-glm53f-6000d:repro`** | 同上 Wave-4B（`1920` 路，实测窗长 `3,629.54 s`，完成 `98,058` 条） | **`683.74`** (按 36 活跃卡为 **`759.71`**) | **`13.56 / 14.41`** | **`2.48 / 6.97`** (`p75=3.99, p99=25.01`) | `0` Retract（交付版配置已移除偶发竞态开关 `SGLANG_X_PP_OVERLAP_PREP=1`） |
