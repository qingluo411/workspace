---
name: dlc-model-adapt-optimize
description: >-
  Chipltech DLC/TYD AI 加速器上的大模型（vLLM + vllm-cl + DLC_Custom_Kernel + torch-cl）端到端适配、
  多模态/投机解码打通、长上下文与通算融合深度优化、无原生指令 FP8 显存/并发扩展、环境变量收口治理与
  发布回归标准作业程序（SOP）。当需要在 DLC/TYD 平台上适配新架构模型、定位并优化 Prefill/Decode 瓶颈、
  设计自定义 DLC 融合算子或通算融合核、在无原生 FP8 硬件指令下做 FP8 量化压缩、排查图捕获或异步调度退化、
  或执行上游 main rebase 与跨模型防回归发布时启用本 skill。
metadata:
  version: "2.0.0"
  platform: "Chipltech DLC / TYD (8x64GiB, TP+EP)"
  origin: "Distilled from Hy4-flash-Mix (M0-M10 -> P0-P4 Comm-Compute Fusion -> FP8 Pillars A/B/C/D -> Release Hygiene)"
  tags:
    - dlc
    - tyd
    - vllm
    - model-adaptation
    - performance-optimization
    - comm-compute-fusion
    - fp8
    - sop
---

# DLC/TYD 大模型适配与深度性能优化 SOP（v2.0）

本 SOP 沉淀自 `Hy4-flash-Mix`（混合稀疏 DSA + 滑窗 SWA + W4A16 MoE + iHC + Engram + 多模态 VL + DFly-5 并行投机解码）在 8× Chipltech TYD 上从零打通到 64K 场景 **COLD Prefill -38.7%（`44.46s → 27.27s`）、WARM C=1 +82.1%（`29.3 → 53.3 tok/s`）、WARM C=2 +79.1%（`51.6 → 92.4 tok/s`）、FP8 3.12× 总 KV 容量与 8 路 64K 并发峰值 `174.0 tok/s`（+69.1%）** 的完整全栈工程实践。

> **按需阅读专题参考（Progressive Disclosure）**：
> - 算子分层架构、TYD 硬件/ISA 法则、通算融合与负收益反例：[references/kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md)
> - FULL DLC 图捕获、Sync/Async 调度（`O2`/`O3`）、投机解码与分场景部署：[references/runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md)
> - **无硬件原生 FP8 指令下的 FP8 量化工程实践（布局/VPU 原语/vllm-cl 集成）**：[references/fp8-without-native-isa-guide.md](./references/fp8-without-native-isa-guide.md)
> - 清洁 Profiling、64K 高并发压测、精度红线与防回归验收门禁：[references/profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md)
> - Hy4-flash-Mix 全周期量化复盘（M0–M10 → P0–P4 → FP8 → 收口发布）：[references/hy4-flash-case-study.md](./references/hy4-flash-case-study.md)

---

## 最高优先级工程铁律（贯穿全周期）

1. **先澄清目标场景，再开始优化**：优化前必须明确目标卡数、并发档位（低并发低延迟 `C=1–4` vs 高并发峰值吞吐 `C=6–16+`）、输入/输出长度、Prefix Cache 命中模式（单份共享 vs 多份独立）及是否启用投机/多模态；不同场景下的最优策略截然不同（如 BF16 极速 vs FP8 3.12× 扩容、DFly 同步 `O2` vs 非投机异步 `O3`）。
2. **数据驱动，拒绝盲目融合与盲目量化**：一切优化前先采**零 Profiler 污染**（`BENCH_PROF=0`、`DLC_DFLY_STATS=0`）的端到端基线，再在独立诊断跑次挂轻量计时器定位 Top 瓶颈。**任何实测负收益的改动必须立即回退并记录根因**（如 `dlc_gated_mla_epilogue`、MMAR、无硬件 FP8 下的稠密层 W8A16-FP8）。
3. **三仓解耦，严控污染边界**：
   - 模型专属设备端核放 `DLC_Custom_Kernel`；C++ 绑定放 `vllm-cl/csrc/<model>_ops.cpp` 通过 `TORCH_LIBRARY_FRAGMENT(_C_dlc, ...)` 注册为 `torch.ops._C_dlc.*`，**避免为单模型维护 `pytorch`（`torch-cl`）私有分支**；
   - **禁止**污染其它已发布模型（如 GLM5/GLM5.3/Qwen）的既有算子与公共路径；发布分支仅提交目标模型专属文件与最小公共改动。
4. **开发期单点可控，发布期环境变量收口**：
   - **开发/消融阶段**：每项新增优化应配临时环境变量开关便于安全回退与逐项 A/B 消融；
   - **发布收口阶段**：所有经全量门禁验证、确定永久默认开启的优化应**及时移除冗余环境变量并固化为内置默认路径**，仅保留真正按业务场景切换的 opt-in 开关（如 `DLC_HY4_FP8_*`）和按需诊断开关（`DLC_DFLY_STATS` / `DLC_PROFILE_DECODE`），杜绝文档与部署配置膨胀！
   - 运行中绝不重编 `.so`、不留残留 `VLLM::` 进程、始终 `cd /tmp` 启动避免导入源码包。
5. **精度、确定性与模拟器门禁红线**：
   - 新核上真卡前必过 `DLC_SYN_USE_SIM=1 DLC_SYN_BLOCKING=1` 零告警验证；
   - 非量化优化须核验贪心输出逐字一致，FP8/量化专项须过 64K 三针大海捞针（10%/50%/90% 深度）、多样化生成一致性、投机接受率红线及跨模型纯 CPU 隔离单测。

---

## 端到端 7 阶段标准作业流程（SOP）

### Stage 0：环境勘测、基线冻结与模型画像（M0–M1）

**目标**：在不修改系统公共库的前提下，摸清硬件状态、多仓版本边界与模型计算/显存结构。

1. **硬件与进程预检**：运行 `/usr/bin/cltech_smi` 确认全部加速卡显存为 `0.00 MB`，检查无残留 `VLLM::` / `EngineCore` 进程；掌握标准软复位命令以备硬件挂起时恢复：`lsof -t /dev/cltech* | xargs -r kill -9 && cltechpd_clnt -s --full`。
2. **冻结四仓基线与隔离开发**：记录 `vllm`、`vllm-cl`、`DLC_Custom_Kernel`、`pytorch` 当前 commit；**备份系统算子库** `libcustom_dlc_perf_lib.so.bak.<date>`；切勿运行 `pytorch/build.sh`（默认 `DEBUG=1`）。
3. **建立模型静态画像与显存账本**：整理权重分片/量化格式、混合注意力拓扑（DSA/SWA/MLA/GQA）、MoE 布局、特殊模块（iHC/Engram/ViT/M-RoPE）与投机结构（DFly/MTP），精确核算单卡模型显存与每个逻辑块的物理对齐字节数（含 TYD 512B 对齐 padding）。

**退出门禁**：四仓基线清晰、算子库备份就绪、CPU 侧可无报错解析配置与权重映射清单。

---

### Stage 1：组件对齐与最小 Eager 整模打通（M2–M4）

**目标**：先让纯文本 4K 整模在 Eager 模式下跑通、无 NaN、输出确定、显存达标，**切忌过早手写复杂融合核**。

1. **Rank-Aware 权重加载**：打通量化权重布局转换、MoE/Shared Expert/Embedding/特殊表分片加载，核对零缺失/零多余 key。
2. **逐组件参考对齐**：按「Norm/残差混合 → Attention/Indexer → MoE/MLP → 特殊模块」顺序单卡对齐参考实现，覆盖奇数 `T`、非 128/256 对齐与空索引边界。
3. **打通 4K 纯文本 Eager 整模**：启用基础性能环境（见 [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) 第 1 节），记录首版基线。

**退出门禁**：短/4K 提示稳定输出语义连贯文本，两次运行贪心结果一致，无 OOM 或设备挂死。

---

### Stage 2：全特性补齐（混合缓存、长上下文、多模态、投机解码与 FULL 图）（M5–M8）

**目标**：进入深度性能攻坚前，先把全部业务特性在统一主干打通并固化成自动化 Smoke 套件。

1. **真实 KV Cache 与 Prefix Cache**：为混合注意力建立独立 KV 规格，验证同前缀 100% 命中、换前缀 0 命中、Chunked Prefill 无脏页（同时审查 `tokens_per_state × block_size` 是否与物理块行数 1:1 对齐，防前缀覆盖隐患）。
2. **长上下文阶梯验证**：按 `4K → 8K → 16K → 32K → 64K` 递增跑通（`smoke_longctx.py`），尽早暴露 `index_topk` / `MAX_PAGES` 越界或大 chunk workspace OOM。
3. **多模态（VL）与 3D M-RoPE**：验证图片/视频编码、图文 Prefix Cache 及 3D M-RoPE 在图模式/异步模式下零竞态。
4. **投机解码 + FULL 图闭环**：同时捕获 Target 与 Draft 的 `FULL_DECODE_ONLY` 图；验证贪心/概率采样混合批与拒绝回滚；**投机接受率必须用自然语言数据集评估，严禁使用 `--dataset-name random`**。

**退出门禁**：6 项标准 Smoke（`smoke_graph`、`smoke_dfly`、`smoke_dfly_batch`、`smoke_vl`、`smoke_dfly_vl_prob`、`smoke_longctx`）全部 `PASS`，冻结为 **M-Baseline**。

---

### Stage 3：面向目标场景的清洁 Profiling 与瓶颈画像

**目标**：用量化证据确定 P0 → P1/P2/P3 → P4（Decode 破墙 + 通算融合）→ FP8 专题的 ROI 排序。详情见 [profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md)。

1. **清洁基线**：构建贴合业务的压测脚本（如 `64K + 95% 共享前缀 + 512 输出`），先采 **`BENCH_PROF=0`、`DLC_DFLY_STATS=0`** 的端到端墙钟。
2. **三层拆解**：Runner 级（Target / Draft / Sampler / Host H2D+Prep）→ 层内模块级（DSA / SWA / Indexer / MoE / Linear+AR+Norm / 特殊模块）→ 单核微基准（多 `T` × 多 `seq_len` 扫描）。
3. **ROI 排序**：优先攻占单模块占比 `≥ 5%` 或高固定延迟（如同步小 H2D、全词表 AllGather、79× AllReduce+Norm）的热点。

**退出门禁**：产出带真实毫秒拆解的瓶颈表与分期攻坚方案。

---

### Stage 4：P0 零内核系统与调度优化（通常贡献 15%–25% 收益）

1. **消除热路径 Host 同步与碎拷贝**：清理图外隐式 `.item()`/`.cpu()`/`.nonzero()`；将重复索引/cast/元数据改为持久化静态缓冲或单步 `ForwardContext` 缓存（如 `pos_i32`、`slot_mapping_i32`、SWA 全局索引缓存、MoE workspace 复用、Fast Router / Fast LM Head）。
2. **调优 Chunk 与静态 FULL 图**：在 HBM 预算内调大 `max_num_batched_tokens`（`512 → 4096`）摊薄 64K Prefill；避免上游动态投机深度导致退化为 `PIECEWISE` 图。
3. **标定 Sync vs Async（`O2` / `O3`）**：实测确认目标并发下的最优调度模式（详见 [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) 第 3 节）。

---

### Stage 5：P1–P4 分层内核融合、Decode 破墙、通算融合与 FP8 专题

遵循 [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) 与 [fp8-without-native-isa-guide.md](./references/fp8-without-native-isa-guide.md) 按层攻坚：

1. **P1–P3（小核消除、多 Query 共享 KV、VPU 压榨与异步去瓶颈）**：
   - 合并层间/图外碎小核（iHC Sandwich 边界、MLA QKV+Norm、4 路交错 SigMul、Draft Prep、单核异步纠偏）；
   - 通过多 Query 共享 KV（`Q=6` 共享 KV、`Bq=32` 联合索引）打满 MXU，带固定开销的核按 `seq_len` 设路由门限；
   - 坚持 **1024-wide VPU 压榨而非标量循环**（如 VPU 7 轮 Segmented-OR 位图去重替代标量去重）。
2. **P4（Decode 低延迟破墙与通算融合）**：
   - **同步 `O2` H2D 打包**：将同一步多个小张量 H2D 合并为 1 次 int32 打包拷贝 + 单核解包（省 `2.5+ ms/step`）；
   - **通信降量**：Target Greedy 局部 Argmax（48B 跨卡同步替代 MB 级全词表 FP32 Logits AllGather）+ 草稿层 BF16 `lm_head`；
   - **Split-KV 双 XYS 并行**：超过数百次随机小 DMA 时改用双 XYS 分页流式读 + CMEM 在线 Log-Sum-Exp 合并；
   - **2-hop CMEM 通算融合**：利用独占 CMEM 槽 `[28, 31) MiB` 与独占 SyncFlag，把 TP `AllReduce` 与后续 Sandwich RMSNorm/iHC 融合为单核，以纯向量 FMA 替代串行 `m_fakemul`，且固定物理序累加保 **跨 8 卡 0 比特差**。
3. **FP8 专题（显存与高并发吞吐乘数）**：
   - 在无原生 FP8 指令硬件（如 TYD v2）上，**先测软件反量化带宽屋顶**（跳过负收益的稠密线性层 Pillar D），精准落刀 **超大嵌入表（Pillar A）+ 单张量 Hybrid KV（Pillar B，RoPE 无损 BF16）+ 1:1 前缀对齐压缩 IndexPool（Pillar C）**；
   - 扩容后**必须同步审计 `MAX_PAGES` 上限**与 VL 3D MRoPE 路径，过全量精度与五道门禁后按需 opt-in 交付。

---

### Stage 6：上游 Rebase、环境变量收口、注释沉淀与防回归发布

1. **四仓 ABI 协同与每次推送前必 Rebase**：
   - **每次推送前必须 `git fetch origin && git rebase origin/main`**，同步审计 `pytorch`（`torch-cl`）上游 ABI 变更；
   - 严格按 **`DLC_Custom_Kernel` → `pytorch`（Release 增量 `ninja install`）→ `vllm-cl`** 顺序重编。
2. **环境变量收口与知识沉淀**：
   - 清理已经全量稳定的默认开启 `DLC_<MODEL>_*` 环境变量，仅留场景切换开关（FP8）与诊断开关；
   - 对复杂核心算子（通算融合、FP8 位运算/DMA 核）补充详尽架构/位推导注释，并用**去注释比对脚本验证 100% 零代码变更**；
   - 按业务场景编写「选型决策矩阵 + 完整可复制部署命令」（如低延迟 BF16 / 均衡 FP8 A+C / 高并发 FP8 A+B+C / 非投机批处理）。
3. **五重发布前防回归门禁**：
   - Gate 1：单卡 ABI 与全部 `torch.ops._C_dlc.*` 注册自检；
   - Gate 2：8 卡综合功能 Smoke（Sync + Async + FP8 开启与关闭双态 + VL 图/视频 + 概率采样 + 长文分块 Prefill）；
   - Gate 3：8 卡 64K 清洁压测与精度红线（贪心一致 / 64K 三针召回）；
   - Gate 4：跨模型零回归与纯 CPU 布局隔离单测（`test_<model>_*` + `test_glm5*` + `test_kpool_*` + `test_group_owned_zeroing.py`）；
   - Gate 5：设备与工作区洁净检查（`lsof /dev/cltech*` 0 进程、`cltech_smi` 全卡 `0.00 MB`、不误提交无关模型未跟踪文件），用 `git push --force-with-lease` 推送。

---

## 快速排查与决策速查表

| 遇到的问题现象 | 首要排查点 | 对应参考 |
|---|---|---|
| 吞吐远低于预期（如 B=1 仅 6–15 tok/s） | 漏开 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1` / `DLC_SYN_GRAPH_CACHE=1` / `DLC_SYN_URING=0`、未捕获 FULL 图、漏关 `DLC_DFLY_STATS=1` | [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) |
| 投机解码压测接受率接近 0% | 误用了 `--dataset-name random`，须换自然语言数据集 | [profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md) |
| 投机模式下异步 vs 同步怎么选 | P4 同步 `O2`（含打包 H2D + Local Argmax + AR+iHC）全档快于异步 `O3`；非投机高并发（C≥16）用异步 `O3` | [runtime-graph-async-playbook.md](./references/runtime-graph-async-playbook.md) |
| 开启 FP8 后 C=1–2 略慢于 BF16 | TYD v2 无原生 FP8 指令的正常权衡：低并发极速用 BF16，均衡扩容用 FP8 A/A+C，高并发/128K 开 A+B+C 吃 3.12× 容量与 1.69× 峰值 | [fp8-without-native-isa-guide.md](./references/fp8-without-native-isa-guide.md) |
| 开启 FP8 高容量后大上下文崩溃或 SWA 算错页大小 | 检查稀疏核 `MAX_PAGES` 是否已扩至 `1024+`、`isinstance` 是否覆盖 `SlidingWindowMLASpec`、VL 3D 路径位移前是否转 `int32` | [fp8-without-native-isa-guide.md](./references/fp8-without-native-isa-guide.md) |
| 新融合核实测反慢、真卡 NaN 或挂卡 | 查是否破坏列主序/缺长度门限/`Gemm_vmem` 非 256 倍数 `aw` 尾行未清零/bit31 有符号饱和死循环/64-bit 移位未定义符号 | [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) |
| Rebase 后报算子参数个数/签名不匹配 | `pytorch`（`torch-cl`）落后于上游 `main`，同步 `pytorch` 后按序 Release 增量重编 | [kernel-and-op-architecture.md](./references/kernel-and-op-architecture.md) |
| 设备卡死或 `Free memory less than desired` | 清理残留进程并软复位：`lsof -t /dev/cltech* \| xargs -r kill -9 && cltechpd_clnt -s --full` | [profiling-and-bench-guide.md](./references/profiling-and-bench-guide.md) |
