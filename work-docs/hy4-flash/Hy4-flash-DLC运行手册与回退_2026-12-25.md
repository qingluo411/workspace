# Hy4-flash-Mix DLC 运行手册、验证与回退（更新至 2026-12-27）

配套方案文档：`Hy4-flash-DLC适配路线与里程碑_2026-12-24.md`（第 11 节为滚动进展，11.23 为 M10 深度性能优化与 DFly 补齐记录）。

## 1. 工作树与环境

| 项 | 值 |
|---|---|
| 模型 | `/data/models/Hy4-flash-Mix`（43 个索引分片 / AWQ 4-bit，draft MLP 亦 AWQ） |
| vLLM | `data/hy4-flash/vllm`（detached `d9af2e9ffa` + 本地改动，未提交） |
| vllm-cl | `data/hy4-flash/vllm-cl`（detached `3b3ca94d` + 本地改动，未提交） |
| Python | `/root/workspace/.venv/bin/python`（3.10，torch 2.5.0 `17c895e853`） |
| 驱动 | `v26.4.11`（Api 26），8 卡 `/dev/cltech0..7` |
| 推荐生产环境变量 | `VLLM_USE_DLC_COL_MAJOR_MATMUL=1 DLC_SYN_GRAPH_CACHE=1 DLC_SYN_COPY_ASYNC=O2 DLC_SYN_URING=0 DLCCL_ORDERED_BF16_ALLREDUCE=1 PYTHONPATH=/root/workspace/data/hy4-flash/vllm:/root/workspace/data/hy4-flash/vllm-cl VLLM_PLUGINS=dlc,dlc_patches` |
| 融合算子与 DFly 开关 | 默认全开（设为 `0` 可逐项回退）：`DLC_HY4_FUSED_IHC=1`、`DLC_HY4_FUSED_INDEXER=1`、`DLC_HY4_FUSED_WINDOW=1`、`DLC_HY4_FUSED_ENGRAM=1`、`DLC_HY4_DLC_ENGRAM_HASH=1`、`DLC_HY4_FAST_LM_HEAD=1`、`DLC_DFLY_GRAPH=1`、`DLC_DFLY_LOCAL_ARGMAX=1`；诊断开关：`DLC_DFLY_STATS=1`、`DLC_PROFILE_DECODE=1` |
| 关键算子库（最新） | `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so` sha256 `db74362d53e2e3b85cba4c16f85d4da03b7ede4efa4eb565b11853c5e9626bde`（含 M9 合并的 3119 kernel + M10 新增 7 个 Hy4 专属 DLC 融合算子）；M9 回退备份 `data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.merged-3119.bak`（sha256 `95468b07…3b18`）；Hy4-only 备份 `libcustom_dlc_perf_lib.so.hy4-only.gz` |

## 2. 推荐生产启动方式（`vllm serve` / LLM API）

### 2.1 在线服务 — 低延迟 / 中小并发推荐（DFly-5 全图 + 概率采样 + VL）

并发 1–8 吞吐全面领先（C=1 **46.85 tok/s**，TPOT **20.64 ms**，C=8 **172.62 tok/s**），同时支持文本、VL 图片/视频、前缀缓存与概率采样：

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_DFLY_GRAPH=1 \
PYTHONPATH=/root/workspace/data/hy4-flash/vllm:/root/workspace/data/hy4-flash/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/python -B -m vllm.entrypoints.openai.api_server \
    --model /data/models/Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 8192 \
    --max-num-seqs 16 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
    --port 8000
```

> 说明：DFly-5 已支持 `--async-scheduling`（输出逐 token 一致），但同步调度在 DFly-5 下避免异步 spec 元数据修正开销、延迟更低（B=1 47.8 vs 36.7 tok/s），推荐 DFly-5 使用 `--no-async-scheduling`。

### 2.2 在线服务 — 超高并发（C≥16）峰值吞吐推荐（非投机 + 异步调度 + 全图）

并发 16 吞吐达到 **256.6–287.3 tok/s**：去掉上述命令中的 `--speculative-config` 并将 `--no-async-scheduling` 改为 `--async-scheduling` 即可。

### 2.3 Python `LLM` API

```python
LLM(
    model="/data/models/Hy4-flash-Mix",
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=8192,
    max_num_seqs=16,
    tensor_parallel_size=8,
    enable_expert_parallel=True,
    gpu_memory_utilization=0.85,
    enable_prefix_caching=True,
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    speculative_config={
        "method": "dfly",
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",  # 或 "greedy"
    },
)
```

## 3. 已验证性能与回归汇总（8×TYD, TP8+EP8）

### 3.1 优化前后性能对比

| 指标 | M8 初始基线（eager） | 非投机满血全图（Async） | **DFly-5 满血全图** | 较初始基线提升 |
|---|---:|---:|---:|---:|
| 离线 Decode B=1 | 6.15 tok/s (162.5 ms/step) | 30.38 tok/s (32.92 ms/step) | **47.79 tok/s**（最高 60.05） | **7.77×** |
| 离线 Decode B=8 | 47.1 tok/s | **177.80 tok/s** | 168.22 tok/s | **3.78×** |
| 离线 Decode B=16 | — | **287.29 tok/s** | 228.79 tok/s | — |
| `vllm serve` C=1 (greedy) | — | 26.79 tok/s (TPOT 36.2 ms) | **46.85 tok/s** (TPOT **20.6 ms**, TTFT 109 ms) | DFly +74.9% |
| `vllm serve` C=4 (greedy) | — | 80.00 tok/s (TPOT 47.9 ms) | **114.19 tok/s** (TPOT **30.1 ms**) | DFly +42.7% |
| `vllm serve` C=8 (greedy) | — | 129.10 tok/s (TPOT 59.2 ms) | **172.62 tok/s** (TPOT **37.4 ms**) | DFly +33.7% |
| `vllm serve` C=16 (greedy) | — | **256.61 tok/s** (TPOT 57.8 ms) | 226.38 tok/s (TPOT 60.1 ms) | Non-Spec +13.4% |
| `vllm serve` 概率采样 C=1 / C=4 | — | 26.01 / 77.48 tok/s | **30.96 / 82.90 tok/s** | DFly +19% / +7% |
| 长上下文 Prefill (4K / 8K / 16K) | 4K DFly 132.32 s | **2.34 s / 4.57 s / 9.42 s** (~1,760 tok/s) | 3K TTFT **1.55 s** (2,089 tok/s)；4K DFly **3.31 s** | **40.0×** |
| DFly 接受率（自然语言 / VL+概率） | 16.1%（含 prefill 虚高） | — | **33.86%** (`mean=1.69`) / **41.98%** (`mean=2.10`) | 超 NVIDIA 参考 29.77% |

### 3.2 回归验证矩阵（2026-12-27 全部通过）

- `work-tests/hy4-flash/smoke_graph.py`：PASS（图捕获 1s / 0.02 GiB；`SHORT 0.24s`、`CHUNKED 0.66s`、`BATCH4 0.51s`）。
- `work-tests/hy4-flash/smoke_dfly.py`：PASS（`HELLO32 1.07s`、`P64_32 1.37s`、`LONG4K 3.31s`，`accept_rate=0.280`）。
- `work-tests/hy4-flash/smoke_dfly_batch.py`：PASS（`BATCH4 1.39s`、`REPEAT cached=512 0.46s`，`accept_rate=0.592`）。
- `work-tests/hy4-flash/smoke_vl.py`：PASS（图片/前缀缓存 512/换图 0/文本/视频全部一致）。
- `work-tests/hy4-flash/smoke_dfly_vl_prob.py`：PASS（DFly + VL 图片/前缀缓存/对话/视频 + 概率采样 `T=0.7, top_p=0.9` + 贪心/随机混合批 + VL 概率采样 + FULL DLC 图捕获，`accept_rate=0.420`）。
- `work-tests/hy4-flash/smoke_longctx.py`（4K/8K/16K, chunk=2048）：PASS（2.34 s / 4.57 s / 9.42 s）。
- GLM 组件回归：`pytest tests/test_glm5*.py tests/test_glm53*.py` → **407 passed, 11 skipped**（3 个既有 MHC BF16 1–2 ULP 差异，与 M9 完全一致）。

## 4. 仍存边界说明

- **概率采样草稿路径**：`draft_sample_method="probabilistic"` 下，当批次中存在 `temperature > 0` 请求时草稿阶段自动回退 eager（保证动态 temperature/top_k/top_p 与 Gumbel-max 精确采样），全贪心批次自动命中 DFly FULL DLC 图。
- **V2 model runner（Triton）**：DLC 无 Triton 后端，继续使用 V1 DLC model runner。
- **GLM 整模回归**：本机仍无 `/data/models/GLM-5.3-Flash-Mix`，继续以 407 项 GLM 组件回归验证零跨模型回归。
- **候选 wheel**：M10 新改动当前位于 `data/hy4-flash/{vllm,vllm-cl}` 源码工作树，如需重新打包隔离 wheel 可按第 6 节命令重建。

## 5. 回退

运行时回退（无需改代码）：

- 图 → eager：`enforce_eager=True` 或 `compilation_config={"cudagraph_mode": "NONE"}`
- 单独关闭 DFly 图 / 局部 argmax：`DLC_DFLY_GRAPH=0`、`DLC_DFLY_LOCAL_ARGMAX=0`
- 单独关闭 M10 融合算子：`DLC_HY4_FUSED_IHC=0`、`DLC_HY4_FUSED_INDEXER=0`、`DLC_HY4_FUSED_WINDOW=0`、`DLC_HY4_FUSED_ENGRAM=0`、`DLC_HY4_DLC_ENGRAM_HASH=0`、`DLC_HY4_FAST_LM_HEAD=0`
- 关闭 col-major / graph cache：`VLLM_USE_DLC_COL_MAJOR_MATMUL=0`、`DLC_SYN_GRAPH_CACHE=0`
- 关闭 DFly：去掉 `speculative_config`
- 算子库回退至 M9（3119 kernel）：
  `cp -f /root/workspace/data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.merged-3119.bak /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`

源码回退：

```bash
git -C /root/workspace/data/hy4-flash/vllm checkout -- .
git -C /root/workspace/data/hy4-flash/vllm clean -fd
git -C /root/workspace/data/hy4-flash/vllm-cl checkout -- .
git -C /root/workspace/data/hy4-flash/vllm-cl clean -fd
git -C /root/workspace/DLC_Custom_Kernel checkout -- .
git -C /root/workspace/DLC_Custom_Kernel clean -fd
```

## 6. 候选 wheel 构建、安装与验证

```bash
# 1) 隔离构建 vllm
mkdir -p /tmp/hy4-wheel-build/dist
cp -a /root/workspace/data/hy4-flash/vllm /tmp/hy4-wheel-build/vllm
cd /tmp/hy4-wheel-build/vllm
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.1rc0+dlc VLLM_SKIP_VERSION_SUFFIX=1 \
  /root/workspace/.venv/bin/python -m pip wheel . --no-build-isolation --no-deps \
  --wheel-dir /tmp/hy4-wheel-build/dist

# 2) 隔离构建 vllm-cl（带 vllm_cl_C，含 M10 新增 8 个 C++ 算子绑定）
cp -a /root/workspace/data/hy4-flash/vllm-cl /tmp/hy4-wheel-build/vllm-cl
cd /tmp/hy4-wheel-build/vllm-cl
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev280+g3b3ca94db.d20261227.hy4m10 \
CMAKE_BUILD_TYPE=Release COMPILE_CUSTOM_KERNELS=1 VLLM_DLC_MODE=legacy \
  /root/workspace/.venv/bin/python -m pip wheel . --no-build-isolation --no-deps \
  --wheel-dir /tmp/hy4-wheel-build/dist

# 3) 隔离安装并验证导入/平台
/root/workspace/.venv/bin/python -m pip install --no-deps --target /tmp/hy4-site \
  /tmp/hy4-wheel-build/dist/vllm-*.whl /tmp/hy4-wheel-build/dist/vllm_cl-*.whl
cd /tmp
PYTHONPATH=/tmp/hy4-site VLLM_PLUGINS=dlc,dlc_patches /root/workspace/.venv/bin/python -B \
  /root/workspace/work-tests/hy4-flash/smoke_wheel.py
```
