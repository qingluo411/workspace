---
name: dlc-model-adapt-optimize
description: >-
  Chipltech DLC/TYD AI 加速器上的大模型（vLLM + vllm-cl + DLC_Custom_Kernel + torch-cl）端到端适配、
  多模态/投机解码打通、长上下文深度性能优化与发布回归标准作业程序（SOP）。当需要在 DLC/TYD 平台上适配新架构模型、
  定位并优化 Prefill/Decode 吞吐与延迟瓶颈、设计自定义 DLC 融合算子、排查图捕获或异步调度退化、
  或执行上游 main rebase 与跨模型防回归发布时启用本 skill。
metadata:
  version: "1.0.0"
  platform: "Chipltech DLC / TYD (8x64GiB, TP+EP)"
  origin: "Distilled from Hy4-flash-Mix (M0-M10 -> P0 -> P1 -> P2 -> main rebase -> P3)"
  tags:
    - dlc
    - tyd
    - vllm
    - model-adaptation
    - performance-optimization
    - sop
---

# DLC/TYD 大模型适配与深度性能优化 SOP

本 SOP 沉淀自 `Hy4-flash-Mix`（混合稀疏 DSA + 滑窗 SWA + Latent MoE + iHC + Engram + 多模态 VL + DFly-5 并行投机解码）在 8× Chipltech TYD 上从零打通到 64K 场景提速 **+37% ~ +54%** 的完整工程实践，用于指导后续所有新模型在 DLC 平台上的标准化适配与持续优化。

> **按需阅读专题参考（Progressive Disclosure）**：
> - 算子分层架构、TYD 硬件编写法则、ABI 协同与负收益反例：[references/kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md)
> - FULL DLC 图捕获、Sync/Async 调度（`O2`/`O3`）与投机解码调优：[references/runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md)
> - 清洁 Profiling、64K 共享前缀压测与防回归验收门禁：[references/profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md)
> - Hy4-flash-Mix 全周期量化复盘（M0–M10 → P0 → P1 → P2 → Rebase → P3）：[references/hy4-flash-case-study.md](./references/hy4-flash-case-study.md)

---

## 最高优先级工程铁律（贯穿全周期）

1. **先澄清目标场景，再开始优化**：优化前必须明确目标硬件卡数、并发档位（如 `C=1..4` vs `C=16+`）、输入/输出长度分布、Prefix Cache 命中模式（单份共享 vs 多份独立）及是否开启投机/多模态；不同场景下的最优策略截然相反（例如同步 vs 异步、`N=5` vs `N=3`）。
2. **数据驱动，拒绝盲目融合**：一切优化前先采**零 Profiler 污染**（`BENCH_PROF=0`、`DLC_DFLY_STATS=0`）的端到端基线，再在独立诊断窗口挂轻量计时器定位 Top 瓶颈。**任何实测负收益的改动必须立即回退并记录根因**（如 `dlc_gated_mla_epilogue` 反例）。
3. **三仓解耦，严控污染边界**：
   - 模型专属设备端核放 `DLC_Custom_Kernel`；C++ 绑定优先放 `vllm-cl/csrc/<model>_ops.cpp` 通过 `TORCH_LIBRARY_FRAGMENT(_C_dlc, ...)` 注册为 `torch.ops._C_dlc.*`，**避免为单模型修改 `pytorch`（`torch-cl`）私有分支**；
   - **禁止**污染其它已发布模型（如 GLM/Qwen）的既有算子与公共路径；发布分支仅提交目标模型专属文件与必要的最小公共改动。
4. **单点可控回退**：所有新增优化（Python 快路径、自定义核、图融合、异步纠偏）必须具备环境变量开关（默认开启，设为 `0` 即一键回退），且所有运行中不重编 `.so`、不留残留 `VLLM::` 进程、不在运行目录直接导入源码包（始终 `cd /tmp` 启动）。
5. **精度与确定性红线不可突破**：每项优化落地后必须核验贪心输出逐字一致（或量化场景满足 PPL/RULER/接受率红线）、Prefix Cache 命中一致、多模态+概率采样零竞态，并跑通跨模型单元测试。

---

## 端到端 7 阶段标准作业流程（SOP）

### Stage 0：环境勘测、基线冻结与模型画像（M0–M1）

**目标**：在不修改系统公共库的前提下，摸清硬件状态、多仓版本边界与模型计算/显存结构。

1. **硬件与进程预检**：运行 `/usr/bin/cltech_smi` 确认全部加速卡显存为 `0.00 MB`、温度/PCIe 链路正常，检查无残留 `VLLM::` / `EngineCore` 进程。
2. **冻结四仓基线与隔离开发**：
   - 记录 `vllm`、`vllm-cl`、`DLC_Custom_Kernel`、`pytorch`（`torch-cl`）当前 commit 与分支；
   - **备份当前系统算子库**：`cp -f /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so <backup_dir>/libcustom_dlc_perf_lib.so.bak.<date>`；
   - 确认运行环境为干净的 editable/独立 site-packages，切勿随意运行 `helper/update.sh` 或 `pytorch/build.sh`（后者默认 `DEBUG=1`）。
3. **建立模型静态画像**：整理权重分片与量化格式（AWQ W4A16 g128 / FP8 / BF16）、层类型分布（MLA/DSA/SWA/GQA/Linear Attn）、MoE 拓扑（路由专家数/Top-K/Shared Expert/TP+EP 布局）、特殊模块（iHC/mHC、Engram、Sandwich Norm、ViT/M-RoPE）与投机解码结构（DFly/MTP/Eagle），计算单卡权重显存与目标长度 KV 显存预算。

**退出门禁**：四仓基线清晰、备份就绪、CPU 侧可无报错解析 `config.json` / `tokenizer` / 权重 key 映射清单。

---

### Stage 1：组件对齐与最小 Eager 整模打通（M2–M4）

**目标**：先让纯文本 4K 整模在 Eager 模式下跑通、无 NaN、输出确定、显存达标，**切忌过早手写复杂融合核**。

1. **Rank-Aware 权重加载**：打通量化权重布局转换（如 AWQ 列打包）、Latent MoE / Shared Expert / Embedding / 特殊表（如 Engram）的分片加载，核对零缺失/零多余 key。
2. **逐组件参考对齐**：按「Norm/残差混合 → Attention/Indexer → MoE/MLP → 特殊模块」顺序，在单卡以固定随机种子对比 CPU/Torch 参考实现与 DLC 实现，覆盖边界 shape（`T=1`、`T` 非 128 对齐、空索引、Top-K 截断）。
3. **打通 4K 纯文本 Eager 整模**：启用标准生产基础环境（见 [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) 第 1 节），记录首版 TTFT、TPOT、峰值 HBM 与确定性贪心文本。

**退出门禁**：纯文本短/4K 提示稳定输出语义连贯文本，两次运行贪心结果一致，无 HBM OOM 或设备挂死。

---

### Stage 2：全特性补齐（混合缓存、长上下文、多模态、投机解码与 FULL 图）（M5–M8）

**目标**：在进入深度性能攻坚前，先把目标业务所需的全部功能维度在统一主干上打通并固化成自动化 Smoke 套件。

1. **真实 KV Cache 与 Prefix Cache**：为混合注意力层建立独立 KV 规格（如 DSA + SWA 混合），验证 Prefix Cache 同前缀 100% 命中、换前缀 0 命中、Chunked Prefill 与回滚无脏页。
2. **长上下文阶梯验证**：按 `4K → 8K → 16K → 32K → 64K` 递增跑通（`smoke_longctx.py`），尽早暴露 `index_topk` 溢出、block table 越界或大 chunk workspace OOM。
3. **多模态（VL）与 M-RoPE**：验证图片/视频编码、图文混排 Prefix Cache（同图命中、换图不命中）及 3D M-RoPE 位置索引在图模式/异步模式下零竞态。
4. **投机解码（DFly / MTP / Eagle）完整闭环**：
   - 打通 Target/Draft 联动、共享 KV/索引快照、概率采样与贪心混合批、拒绝回滚；
   - 开启 `FULL_DECODE_ONLY`（Target + Draft 全图捕获），确保 eager 与 graph 输出语义一致；
   - **重要**：投机解码接受率评估**必须使用自然语言数据集**，严禁拿 `--dataset-name random` 的接受率下结论。

**退出门禁**：6 项标准 Smoke（`smoke_graph`、`smoke_dfly`、`smoke_dfly_batch`、`smoke_vl`、`smoke_dfly_vl_prob`、`smoke_longctx`）全部 `PASS`，冻结为 **M-Baseline**。

---

### Stage 3：面向目标场景的清洁 Profiling 与瓶颈画像

**目标**：用量化证据而非直觉确定 P0 / P1 / P2 攻坚排序。详情见 [profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md)。

1. **构建贴合业务的压测脚本**：如 `64K 输入 + 95% 共享前缀（单份 KV）+ 512 输出`，覆盖目标并发（如 `C=1 / C=2 / C=4`），先跑 **`BENCH_PROF=0` 清洁基线**。
2. **分阶段轻量 Profiling**：仅在 TP0 挂非侵入计时 hook，把单步/单 Chunk 耗时拆解到具体模块：
   - Prefill 拆解：Attention（DSA/SWA）、Indexer/TopK、线性投影 + AllReduce + Norm、MoE（Routed vs Shared）、特殊模块（Engram/iHC）、Host 调度与 H2D/D2H；
   - Decode 拆解：Target Execute（Attention / MoE / Linear / AllReduce）、Host Metadata Prep、Sampler / Spec Verify、Draft Propose（图捕获 vs 图外纠偏）、Async Copy / 同步等待。
3. **建立 ROI 排序表**：按「**实测耗时占比 × 可压降比例 ÷ 工程/精度风险**」排序，严格执行 **P0（零内核）→ P1（中低风险图内/Host/轻量融合）→ P2（高收益重内核与系统流水重构）→ P3（架构级/低精度量化）** 推进顺序。

**退出门禁**：产出带真实毫秒级拆解的瓶颈表与分期计划文档，且每项优化标明目标指标与回退开关。

---

### Stage 4：P0 零内核系统与调度优化（最快见效，通常贡献 15%–25% 收益）

优先榨干 Python 编排、内存布局、调度参数与已有算子潜力，再动 C++/设备端内核：

1. **消除热路径 Host 同步与碎拷贝**：清理图外隐式 `.item()` / `.cpu()` / `.nonzero()` / 临时小张量分配；将每步重复构造的索引/元数据改为预分配静态缓冲（如 SWA 全局索引缓存、MoE permute workspace 复用、Fast Router / Fast LM Head）。
2. **调优 Chunked Prefill 与 Batch 策略**：在 HBM 预算内调大 `max_num_batched_tokens`（如 `512 → 4096`）显著摊薄每 Chunk 的权重读取与调度开销；验证静态 FULL 图与动态策略取舍（注意上游动态 `num_speculative_tokens_per_batch_size` 会强退 `PIECEWISE` 图，DLC 上通常劣于静态 FULL 图）。
3. **环境变量与通信/拷贝等级标定**：确认开启 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1`、`DLC_SYN_GRAPH_CACHE=1`、`DLC_SYN_URING=0`、`DLCCL_ORDERED_BF16_ALLREDUCE=1`，并分别实测 Sync (`O2`/`O3`) 与 Async (`O3`) 在目标并发下的真实表现，切勿盲信“异步一定比同步快”（详见 [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) 第 3 节）。

**退出门禁**：P0 各项开关可独立消融，64K/目标场景清洁压测显著提升，输出逐字一致。

---

### Stage 5：P1 / P2 分层内核融合与长上下文/异步流水重构

仅对 Stage 3 定位出的 **Top 热点（单模块占比 ≥ 5%）** 编写自定义 DLC 算子，遵循 [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) 的硬件法则：

1. **P1（小核消除与边界融合）**：
   - 将层间/步间串联的碎小算子（如 iHC 前后边界、DFly Draft 准备、IndexPool 全局索引选取、SWA Prefill 专用核）融合为单核，消除数十至数百次 kernel launch 与中间 HBM 往返；
   - **必须单核 A/B 实测**：若新核在 HBM 搬运或列主序适配上劣于原组合（如 `dlc_gated_mla_epilogue`），立刻回退。
2. **P2（带宽与算力瓶颈重构）**：
   - **KV 带宽摊薄**：对多 Query 共享同份 KV 的场景（如投机解码 `Q=6` 共享 KV、Prefill 组内 `Bq=32` 联合索引共享 KV），通过多 Query 合并读一次 KV 换取 MXU 满载；
   - **长度分层路由**：对含固定开销（如排序/去重）的长上下文核，**务必按序列长度设路由门限**（如 `max_seq_len >= 20480`），避免短上下文退化；
   - **算法级减算**：利用线性变换等价性压缩计算量（如 IndexPool v2 折叠 16 个线性头使 GEMM 降 16×，或 SMEM 位图替代 VPU 排序）；
   - **异步投机流水去瓶颈**：将异步模式下十余个图外 metadata/slot/M-RoPE 纠偏小核融为单核（如 `hy4_async_spec_prepare`），配合 `DLC_SYN_COPY_ASYNC=O3`、Ping-Pong 双缓冲与全路径非阻塞（警惕异步路径意外退回低速设备端标量核，如 Engram Hash 32-bit 位循环）。
3. **低精度量化（KV Cache / IndexPool FP8 等，归入高风险专项）**：必须单独立项并设置严格精度红线（长文本 PPL `<0.3%`、RULER/NIAH `<=0.5%`、投机接受率波动 `<0.005`），通过后再开启默认开关。

**退出门禁**：每次新增内核均先通过单算子精度+性能微基准，再通过 8 卡端到端清洁压测与全套 Smoke 回归。

---

### Stage 6：上游对齐（Rebase）、跨模型防回归、文档与发布（M9）

1. **三仓 + PyTorch 协同升级与 ABI 检查**：
   - 当 `DLC_Custom_Kernel` 与 `vllm-cl` rebase 到最新 `origin/main` 时，**必须同步审计 `pytorch`（`torch-cl`）`origin/main` 的新增 commit**（三仓存在严格 ABI 耦合，如算子参数个数变更、padded buffer 布局等）；
   - 重编严格按顺序：**`DLC_Custom_Kernel` → `pytorch`（Release 增量 `ninja install`）→ `vllm-cl`（`setup.py build_ext --inplace` 或打 wheel）**；
   - 编译前确认无运行中的 vLLM worker 进程。
2. **发布前四重门禁**：
   - 单卡 ABI 与全部自定义 op 注册自检；
   - 8 卡核心 Smoke（含 Sync 与 Async `O3` 下的 VL + 概率采样 + 投机解码）；
   - 8 卡目标压力场景（64K）清洁压测与贪心输出一致性核对；
   - 跨模型组件回归（如 `pytest -q tests/test_glm5*.py tests/test_punica_dlc.py`），确保 **0 新增失败**。
3. **安全推送与文档同步**：
   - Rebase 后使用 `git push --force-with-lease`（严禁裸 `--force`）；
   - 同步更新部署与测试指南中的四仓 commit SHA、算子库核数、自检命令、实测基线表、同步/异步选型建议与常见 ABI 排错条目；
   - 清理 `/tmp` 临时日志，用 `cltech_smi` 确认所有加速卡空闲健康（`0.00 MB`）后交付。

---

## 快速排查与决策速查表

| 遇到的问题现象 | 首要排查点 | 对应参考 |
|---|---|---|
| 吞吐远低于预期（如 B=1 仅 6–15 tok/s） | 漏开 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1` / `DLC_SYN_GRAPH_CACHE=1`、未捕获 FULL 图、漏关 `DLC_DFLY_STATS=1` | [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) |
| 投机解码压测接受率接近 0% | 误用了 `--dataset-name random`（随机乱码不可预测），需换自然语言数据集 | [profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md) |
| 投机模式下异步比同步更慢 | 检查图外纠偏是否已单核融合、`DLC_SYN_COPY_ASYNC` 是否为 `O3`、异步是否禁用了快速 CPU 路径（如 Engram）、单缓冲等待及 C≥2 1-step 管线滞后 | [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) |
| 新融合核实测反慢或短上下文退化 | 检查是否引入非对齐 HBM 搬运/破坏列主序 GEMM、或存在固定排序开销未设长度路由门限 | [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) |
| Rebase 后报算子参数个数/签名不匹配 | `pytorch`（`torch-cl`）落后于 `vllm-cl` / `DLC_Custom_Kernel` 上游 `main`，需同步 `pytorch` 并增量 Release 重编 | [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) |
