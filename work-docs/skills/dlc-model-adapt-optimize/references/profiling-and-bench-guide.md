# 清洁 Profiling、64K 压测与跨模型防回归验收指南

## 1. 性能测量铁律（避免一切伪数据）

1. **正式基线与 A/B 对比严禁挂 Profiler / 统计同步**：
   - 必须设置 `BENCH_PROF=0`、`DLC_DFLY_STATS=0`；
   - 任何带 `torch.dlc.synchronize()` 的打点都会破坏异步流水和图重叠，仅允许在**独立诊断跑次**开启，且严禁拿带 Profiler 的总墙钟时间作为性能结论。
2. **投机解码严禁使用 `--dataset-name random` 评估真实吞吐**：
   - `random` 生成均匀随机 token，任何草稿模型都无法预测下一个 token，接受率会跌至 `~0%`，吞吐反而低于非投机；
   - **正确做法**：
     - 评估投机解码（DFly / MTP / Eagle）：使用真实自然语言数据集（`sharegpt` / 业务对话 / 涵盖问答+代码+推理的自定义 JSONL）；
     - `random` 仅用于评估**非投机吞吐上限**或**纯 Prefill TTFT**。
3. **必须校验输出一致性与前缀命中数**：
   - 每次 64K 压测必须打印 `cached=XXXX/YYYY (95.0%)` 确认真实触发 Prefix Cache（防止 block_size 对齐错位或 prompt 头部差异导致假命中）；
   - 贪心模式下（`temperature=0`）必须打印前 120–160 字符 `head='...'`，核对优化前后**逐字一致**。

---

## 2. 轻量化模块拆解 Profiling 范式

当 `BENCH_PROF=0` 测出端到端墙钟后，若需定位热点，采用**仅在 TP0 生效、按阶段分桶（`prefill` / `decode_c1` / `decode_c4`）的轻量 Hook**：
1. **第一层拆解（Runner 级）**：包裹 `DLCModelRunner.execute_model`、`sample_tokens`、`DraftProposer.propose`、Metadata Prep，分清时间花在 **Target Forward / Draft / Sampler / Host Prep** 哪一块；
2. **第二层拆解（层内模块级）**：在 Target Forward 内部抽样少量步数，按 **Attention（DSA vs SWA）/ Indexer / MoE（Router + Routed + Shared）/ Linear+AllReduce+Norm / 特殊模块（Engram/iHC）** 汇总单步毫秒数与占比；
3. **第三层验证（单核微基准）**：针对排名前 2 的热点，编写独立单卡 micro-benchmark 脚本，直接测量不同 `T`（`1, 6, 12, 24, 512, 4096`）和不同 `seq_len`（`4K, 8K, 16K, 20K, 24K, 32K, 64K`）下原核 vs 新核的耗时与最大误差（`max_abs` / `cosine` / `top-k overlap`），确认**既快且准**再接入整模。

---

## 3. 目标 64K + 95% 共享前缀压测矩阵范式

面向长文档问答 / 代码库分析 / Agent 多轮场景的标准压测流程（单次拉起引擎，依次覆盖 4 档）：
1. **COLD 64K**（`cached=0`，`~65,515 in + 16 out`）：填充约 `62,208` tokens 的共享前缀物理 KV 块，测量纯冷启动 64K Prefill 耗时；
2. **WARM C=1**（`cached=62,208 / ~65,514 (95.0%)`，`+512 out`）：测单流 3.3K 增量后缀 Prefill + 512 步 64K Decode 端到端时间与有效速率（`eff_tps`），核对 `head` 文本；
3. **WARM C=2**（2 并发同前缀，各 `+512 out`，共 `1,024 out`）：测双流系统吞吐（`sys_tps`）与单流速率；
4. **WARM C=4**（4 并发同前缀，各 `+512 out`，共 `2,048 out`）：测 4 并发共享 1 份 64K 前缀下的系统吞吐（`sys_tps`）与显存稳定性；
5. **WARM C=6 / C=8（高并发扩容验收，如 FP8 A+B+C）**：验证 KV 压缩 3× 后单机能否同批零排队承载 6–8 路 64K 并发（核对 `0 waiting` 与系统峰值吞吐，如 `143–174 tok/s`）。

### 3.1 FP8 / 低精度量化专项必过精度红线
凡涉及 KV Cache / IndexPool / 嵌入表低精度量化，除吞吐外必须额外通过四项实机精度校验：
1. **64K 三针大海捞针（NIAH）**：在 61K+ 真实自然语言长文中于 **10% / 50% / 90%** 三个深度植入唯一随机密钥，要求 BF16 与 FP8 均达到 **`3/3`（100% 精确逐字召回）**；
2. **多样化生成一致性（greedy）**：涵盖数学、代码、架构设计、结构化 JSON 4 路提示，对比前 120 字符与 BF16 基线的一致性（Hy4 FP8 A+B+C 达成 **4/4 100% 一致**）；
3. **投机接受率红线**：开启 `DLC_DFLY_STATS=1` 单独测一次，核对 DFly-5 接受率及 `pos0` 接受率无显著跌落；
4. **全套 FP8 算子 SIM 校验**：`DLC_SYN_USE_SIM=1 DLC_SYN_BLOCKING=1` 零告警零错误，核验 RoPE 误差 `max_rope_err=0.0`、注意力 `rel_l2 ≤ 2e-4`、Top-K 召回率达标。

---

## 4. 五重发布前防回归门禁（每次 Push / Rebase 必跑）

```bash
# 公共生产环境（务必从 /tmp 运行，避免导入当前目录未编译包）
cd /tmp
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_URING=0
export DLCCL_ORDERED_BF16_ALLREDUCE=1
export PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl
export VLLM_PLUGINS=dlc,dlc_patches
PY=/root/workspace/.venv/bin/python
```

| 门禁 | 覆盖目标 | 执行方式与通过标准 |
|---|---|---|
| **Gate 1：单卡 ABI 与算子注册自检**（5s） | 验证 `torch-cl`、`vllm_cl_C`、全部 `torch.ops._C_dlc.*` 与模型注册 | Python 一行导入全部自定义 op + 校验上游敏感 ABI（如 5 参 `convert_req_index_to_global_index`），全部成功且 8 卡 `mem_get_info` 空闲 |
| **Gate 2：综合功能 Smoke（Sync + Async `O3`）** | 覆盖 FULL 图、DFly/投机、VL 图片/视频、Prefix Cache、概率采样混合批、3D M-RoPE 零竞态 | 分别在 `DLC_SYN_COPY_ASYNC=O2 DFLY_ASYNC=0` 与 `DLC_SYN_COPY_ASYNC=O3 DFLY_ASYNC=1` 运行 `smoke_dfly_vl_prob.py`，均须输出 `SMOKE_DFLY_VL_PROB_PASSED`；大改动补跑 `smoke_graph` / `smoke_dfly` / `smoke_longctx` |
| **Gate 3：目标场景 64K 清洁压测** | 验证端到端性能无退化 + 贪心输出一致性 | `BENCH_PROF=0` 跑通 COLD + WARM C=1/C=2/C=4，核对 `cached=62208`、`head` 文本与耗时无退化 |
| **Gate 4：FP8 双态回归（`1/1/1` 与 `0/0/0` 回退）** | 覆盖 FP8 全开下的 VL 3D MRoPE、非投机图、4K–32K 分块 Prefill，及默认全关零回归 | `DLC_HY4_FP8_{ENGRAM,KV,INDEXPOOL}=1` 跑 `smoke_dfly_vl_prob` / `smoke_graph` / `smoke_longctx`（`chunk=1024`）全 PASS；全 `0` 跑 `smoke_graph` 零回归 |
| **Gate 5：纯 CPU 布局与跨模型隔离 Pytest**（~50s） | 验证新模型布局单测与 GLM5/GLM5.3/KPool/Zeroing 零侵入 | `pytest -q tests/test_hy4_fp8_cache_layout.py tests/test_group_owned_zeroing.py tests/test_kpool_*.py tests/test_glm5_kv_grouping_dlc.py tests/test_glm5_kpool_*.py tests/test_glm53_*.py tests/test_mla_indexer_graph_buffer.py`（**442 passed, 0 failed**） |

**收尾检查与硬件软复位**：
- 清理 `/tmp` 临时日志，确认 `lsof /dev/cltech*` 0 进程占用、`/usr/bin/cltech_smi` 全卡 `0.00 MB`；
- 若异常退出后设备挂起，执行标准软复位：`lsof -t /dev/cltech* | xargs -r kill -9 && cltechpd_clnt -s --full`。
