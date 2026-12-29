# Hy4-flash-Mix 全周期适配与优化复盘（M0–M10 → P0–P4 通算融合 → FP8 专题 → 收口发布）

本复盘记录 `Hy4-flash-Mix` 在 **8× Chipltech TYD（TP=8 + EP=8）** 上从零适配到深度优化的真实量化演进，作为后续新模型估算各阶段 ROI 与规避同类陷阱的参照基准。

---

## 1. 全周期端到端性能演进总表（64K + 95% 共享前缀 + 512 输出）

测试配置：`chunk=4096`，`N=5`（DFly-5），`BENCH_PROF=0`，全套生产环境变量，贪心输出逐字一致：

| 阶段 | COLD 64K Prefill<br>(`65,515 in + 16 out`) | WARM C=1<br>(`512 out`) | WARM C=2<br>(`1,024 out`) | WARM C=4<br>(`2,048 out`) | 关键落地项 |
|---|---:|---:|---:|---:|---|
| **M10 初始可用基线** | `44.46 s` | `17.48 s` (`29.29 tok/s`) | `19.84 s` (`51.61 tok/s`) | `31.68 s` (`64.65 tok/s`) | M0–M9 全特性打通 + 基础 7 融合核 + 30 `topk2176` + FULL 图 |
| **P0 + P1（Sync `O2`）** | `34.41 s` (`-22.6%`) | `12.88 s` (`39.74 tok/s`, `+35.7%`) | `15.76 s` (`64.99 tok/s`, `+25.9%`) | `25.46 s` (`80.44 tok/s`, `+24.4%`) | `chunk=4096`、SWA 全局缓存、Fast Router、P1 4 融合核（Global IndexPool / iHC Boundary / DFly Prep / SWA Prefill）；回退负收益 `dlc_gated_mla_epilogue` |
| **P2（Sync `O2/O3`）** | `31.66 s` (`-28.8%`) | `11.76 s` (`43.53 tok/s`, `+48.6%`) | `13.11 s` (`78.08 tok/s`, `+51.3%`) | `23.14 s` (`88.49 tok/s`, `+36.9%`) | P2 4 新核（`hy4_dsa_shared_kv_q6_576`、`hy4_dsa_prefill_group_union_576` `Bq=32 & >=20K`、`hy4_indexpool_select_topk_v2`、`hy4_async_spec_prepare`）+ DFly 全图 + MoE workspace 复用；`N=5` 全档反超 `N=3` |
| **P2（Fused Async `O3`）** | `33.37 s` | `11.52 s` (`44.45 tok/s`, `+51.8%`) | `14.83 s` (`69.07 tok/s`) | `23.43 s` (`87.42 tok/s`) | 裸异步从慢 11%–19% 逆转为 C=1 最快，同时暴露 Engram 标量核 / 单缓冲 / 管线滞后 4 大异步残余瓶颈 |
| **P2 + 上游 `main` Rebase + `pytorch f9a6e4dad8`（Sync `O2`）** | **`31.33 s`** (**`-29.5%`**) | **`11.33 s` (`45.17 tok/s`, `+54.2%`)** | **`12.88 s` (`79.48 tok/s`, `+54.0%`)** | **`23.05 s` (`88.84 tok/s`, `+37.4%`)** | 同步上游 `#9055` W4A16 MoE、`#6208` TYD BF16 MatMul、`#8986` RoPE、`#268` MLA `BMTRANS`，全档刷新纪录 |
| **P3（3A+3B+3C，Sync `O2`）** | **`27.40 s`** (**`-38.4%`**) | **`11.09 s` (`46.18 tok/s`, `+57.7%`)** | `14.00 s` (`73.12 tok/s`) | **`20.59 s` (`99.45 tok/s`, `+53.8%`)** | P3 5 新核（Sandwich iHC、Engram v2、VPU-Dedup DSA `t_q≥32`、MLA QKV+Norm、4 路交错 SigMul）+ `pos_i32` 单次缓存；32K Prefill `-18.8%`（峰值 `2,655 tok/s`） |
| **P3（3A+3B+3C，Fused Async `O3`）** | **`27.37 s`** (**`-38.4%`**) | `11.13 s` (`45.98 tok/s`, `+57.0%`) | **`12.92 s` (`79.28 tok/s`, `+53.6%`)** | **`21.21 s` (`96.55 tok/s`, `+49.3%`)** | 异步纯 Prefill CPU Engram + 合并异步 D2H 流，异步 COLD 反超同步、C=2 较 P2 异步 `+14.8%` |
| **P4（Wave 1 + Wave 2B，Sync `O2`）** | **`27.37 s`** (**`-38.4%`**) | **`9.60 s` (`53.34 tok/s`, `+82.1%`)** | **`11.08 s` (`92.42 tok/s`, `+79.1%`)** | **`19.90 s` (`102.91 tok/s`, `+59.2%`)** | 4 新核 + SWA 升级（Split-KV DSA、Flash-SWA Decode、MLA Q Absorb+Cat、Sync Spec 打包 H2D、79× 2-hop CMEM AR+iHC 向量 FMA 融合）+ Greedy 局部 Argmax + DFly BF16 `lm_head`；Sync `O2` 全档反超 Async `O3` |
| **P4（Wave 1 + Wave 2B，Fused Async `O3`）** | **`27.29 s`** (**`-38.6%`**) | **`9.80 s` (`52.24 tok/s`, `+78.4%`)** | **`11.67 s` (`87.76 tok/s`, `+70.0%`)** | **`20.57 s` (`99.57 tok/s`, `+54.0%`)** | Async `O3` 同步获得核内 + 79× AR+iHC + Local Argmax 全套提速，C=1/C=2/C=4 均较 P3 显著提升 |
| **FP8 Pillar A（`1/0/0`，Sync `O2`）** | **`27.27 s`** (**`-38.7%`**) | `10.41 s` (`49.2 tok/s`) | `12.80 s` (`80.0 tok/s`) | **`19.51 s` (`105.0 tok/s`, `+62.3%`)** | 16-Row Super-Row 零 padding FP8 Engram，模型直省 `7.73 GiB/卡`，KV `+27.5%`，C=4 反超 BF16 |
| **FP8 Pillar A+C（`1/0/1`，Sync `O2`）** | **`27.32 s`** (**`-38.6%`**) | `10.26 s` (`49.9 tok/s`) | `12.55 s` (`81.6 tok/s`) | `20.72 s` (`98.8 tok/s`) | 叠加 15.06× IndexPool 压缩（KV `3.62×` 64K）+ 1:1 256-tok 前缀安全隔离，Prefill 零降速 |
| **FP8 Pillar A+B+C（`1/1/1`，Sync `O2`）** | `32.04 s` | `10.82 s` (`47.3 tok/s`) | `12.82 s` (`79.9 tok/s`) | `22.25 s` (`92.0 tok/s`) | **单张量 Hybrid FP8 KV（RoPE 无损 BF16）**：KV 容量 **3.12×（`543K tok / 8.17×` 64K）**，解锁 **C=6 `143.0` / C=8 `174.0 tok/s`（1.69× BF16 峰值，零排队）**，64K 三针召回 100% |

---

## 2. 各阶段最具价值的工程沉淀

### M0–M9（基础适配阶段）
- **先建隔离工作树打通全栈，再把纯模型专属文件干净收口至顶层 `hy4-flash-release` 分支**，保证跨模型 GLM-5.3 零污染（`407 -> 409 passed`）。
- 仅靠 7 个精准基础融合核（iHC Pre-RMSNorm / Head、Window Indices、IndexPool Select/Update、Engram Hash/Gated Update）+ 30 个 `topk2176` 核，就在不改动 `pytorch` 的前提下跑通全特性（文本 + VL 图/视频 + Prefix Cache + 概率采样 + DFly-5 + FULL 图）。

### P0 → P1（快速提速与“反直觉”认知建立）
- **最大收益来自 P0+P1 组合**：COLD 64K 直接下降 **10.05 s（-22.6%）**，WARM C=1 提速 **+35.7%**。
- **两大反直觉教训**：
  1. **`dlc_gated_mla_epilogue` 负收益并回退** → 证明“图内小算子不可盲目手写融合”，带宽与列主序匹配决定成败；
  2. **`async_scheduling=False` 显著快于裸 `True`** → 促使系统性剖析图外纠偏与 `O2` 同步 D2H，催生 P2-3d 单核纠偏 + `O3` 方案。

### P2（架构级突破）
- **KV 共享重构改变最优超参**：P0+P1 时因 KV 带宽瓶颈不得不在 C=2/C=4 退回 `N=3`；P2 落地 `hy4_dsa_shared_kv_q6_576` 与 `hy4_dsa_prefill_group_union_576` 后，**`N=5` 在 C=1/C=2/C=4 全面反超 `N=3`**。
- **长度门限救活短上下文**：通过 `max_seq_len >= 20480` 门限，兼得短上下文（4K–16K 最高 `2,295 tok/s`）与长上下文（64K `-29.5%`）两头最优。
- **异步投机去退化**：`hy4_async_spec_prepare` 把十余个图外纠偏小核压为 1 个核，配合 `O3` 在 C=1 首次反超同步，并精确锁定剩余异步差距根因（Engram Hash 回退、单缓冲、双拷贝流、1-step 滞后）。

### 上游 Rebase 与 `pytorch` 协同（维护阶段）
- 及时将 `hy4-flash-release` rebase 至 `origin/main` 不仅消除了分支漂移，还免费吃到上游通用核红利（C=1 从 `43.53` 跃升至 `45.17 tok/s`，C=2 逼近 `80 tok/s`）；
- 同时验证了 **`DLC_Custom_Kernel` + `vllm-cl` + `pytorch` 三仓强 ABI 耦合** 的升级铁律。

### P3（Phase 3A–3C：Prefill 极限压榨与异步补齐）
- **P3A–3C 落地**：5 颗新核（Sandwich iHC、Engram v2、1024-wide VPU 位图去重 DSA、MLA QKV+Norm、4 路交错 SigMul）+ `pos_i32` 单次缓存 + 异步纯 Prefill CPU Engram，将 64K COLD 压至 `27.37 s`、32K Prefill 推至 `12.53 s（2,655 tok/s）`。
- **关键架构认知**：在 FULL DLCGraph 下，单流 Decode `C=1` 剩下的真正硬墙是 **同步 H2D 往返 + 全词表 Logits AllGather + 79× TP AllReduce + SWA/DSA/MLA Decode 瓶颈**，由此明确导向 P4 通算融合与 FP8 专题。


### P4（Wave 1 + Wave 2B 已落地 — Decode C=1/C=2 破墙，FP8 独立专题待推）
- **Decode 瓶颈实证**：全速图内 Profiling 揭示同步 `O2` 下 5 次小张量 H2D（`3.77 ms`）、全词表 FP32 Logits AllGather（`3.3 ms`）、79× `AllReduce + iHC Sandwich`（`7.9–9.3 ms`）及 30L SWA 回退/47L MLA Q cat/12L DSA Verify 是核心硬墙；
- **三大硬件级突破**：
  1. **6 KB 随机 DMA vs 3 MB 流式页读权衡**：`512` 次 6 KB 随机 DMA 耗 `0.30 ms`（描述符固定成本 ~0.58 µs），千级随机 DMA 反而劣于流式读；改用 **双 XYS Split-KV + CMEM 在线合并**直接减半 HBM 页读（`T=6` **1.50×**）；
  2. **同步 `O2` H2D 打包 + Target Greedy Local Argmax**：单核打包 5 次小 H2D 节省 `2.5 ms/step`，局部 Argmax（48B 同步替代 3–12 MB 全词表 FP32 AllGather）再省 `2.5 ms/step`；
  3. **2-hop 层次化 CMEM `AR + iHC Sandwich` 融合 + 向量 FMA**：复用 `[28 MiB, 29.125 MiB)` 独立 CMEM 槽与 `340..347` 同步标志，将 384 KB `fn_weight` 与残差 HBM 预取 100% 掩蔽在 Hop 1 RDMA 传输窗口内，同时用纯向量 FMA 替代 `ihc_matmul` 中 48 次串行 `m_fakemul/m_pop_mrf` 停顿（周期骤降 **2.59×**），在 `T=6` 下融合整套 `AR + iHC` 仅需 **`68.2 µs`**（快于单独 `dist.all_reduce` 的 `71.0 µs`），且固定顺序累加保证 **跨 8 卡 0 比特差**。
- **MMAR 实证排雷**：上游 `torch.dlc_matmul_allreduce_col_major_` 在 `down_proj (3072×3072)` 全线 0.52×–0.81× 倒退且 `o_proj` 与列主序权重存在数值错误，验证“通信算子接入必须先做 8 卡微基准与数值对拍”。
### FP8 专题（Pillar A / B / C 生产上线 + Pillar D 屋顶实证）
- **实证定边界**：在无硬件原生 FP8 指令的 TYD v2 上，先测出 4-op FTZ 软件反量化带宽屋顶仅 **`~340 GB/s`**（低于 BF16 `706 GB/s`），果断放弃稠密线性层 Pillar D，将全部算力聚焦在 **大显存/稀疏访存结构**（Pillar A Engram / Pillar B Hybrid MLA KV / Pillar C 1:1 前缀对齐 IndexPool），新增 13 颗设备端 FP8 核；
- **3.12× 容量与 1.69× 峰值突破**：单卡模型降 `7.73 GiB`（`30.2 → 22.47 GiB`），每逻辑块 KV 从 `17.625 MiB` 压至 `7.201 MiB`，GPU KV 容量从 `174K` 暴增至 **`543,650 tokens`（8.17× 64K）**，首次解锁 8 路 64K 并发 **`174.02 tok/s`** 零排队，且 64K 三针召回率 100%、VL 图+视频 3D MRoPE 与 442 项纯 CPU 隔离单测全量通过。

### 收口发布与工程治理（文档、源码注释与环境变量清扫）
- **源码知识沉淀**：为 `hy4_allreduce_ihc_sandwich_3072` 与全部 16 个 FP8 核/头文件补齐详尽架构、位运算推导与 DMA/VPU 注释，并用去注释脚本验证 100% 零代码变更；
- **环境变量收口**：移除 46 个已经全量稳定的默认开启 P0–P4 / DFly 开关与 1 个负收益废弃开关，整个 `vllm-cl` 仅保留 **3 个按需 FP8 场景开关 + 2 个诊断开关**（默认全 `0`），并重构部署指南为「6 套分场景决策矩阵 + 开箱即用完整命令」。
