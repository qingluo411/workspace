# Qwen4-35B-A3B 四卡 TYD Phase 3 深度优化与 1M 上下文融合实施计划

> **版本日期**：2026-12-30  
> **前置基线**：Phase 1 + Phase 2（Wave 1–5）全量落地并推送（`vllm-cl` `2c8b3668`、`DLC_Custom_Kernel` `1336c4a81`、`vllm` `d9af2e9ffa`）  
> **核心双目标**：
> 1. **主线性能冲刺（Phase 3）**：将 4×TYD 64K 共享前缀 4 并发解码步长从 `~68.2 ms` 压向 **`35–42 ms/step`**（端到端 `~100–128 tok/s`），自然语言 `C=1 / C=4` 进一步提速，65.5K 冷 Prefill 从 `26.83 s` 压向 **`16–20 s`**；
> 2. **1M 超长上下文承载（`1,048,576` tokens）**：在 4×TYD（单卡 64 GiB HBM）上先以 **纯 BF16 跑通 1M 端到端（`max_model_len = 1048576`，近恒定解码延迟 + 1M 三针大海捞针 100% 召回）**，再按需通过无原生 ISA 软件 **FP8（Pillar A/B/C）** 扩展至 **4×TYD 多路 1M 并发 / 8×TYD 极速 1M Prefill**。  
> **关联文档**：[后续分阶段优化计划（2026-12-28）](Qwen4-35B-A3B_TYD后续分阶段优化计划_2026-12-28.md) · [DLC 部署与测试指南](Qwen4-35B-A3B_DLC部署与测试指南_2026-12-28.md) · [DLC 优化 SOP v2.0](../skills/dlc-model-adapt-optimize/SKILL.md) · [Hy4-flash P5 高并发计划](../hy4-flash/Hy4-flash-Mix_64K高并发P5深度优化计划_2026-12-29.md)

---

## 1. Phase 1–2 达成复盘与剩余差距锚点

### 1.1 实测达成 vs 原计划 Phase 2 目标

| 场景 / 指标（4×TYD，TP4+EP4，BF16，MTP3） | 初始 `base` | `batch6` (12/28) | 原计划 Phase 2 目标 | **Phase 2 实际达成** | 达成结论 |
|---|---:|---:|---:|---:|---|
| **64K 共享前缀 4c 解码步长** | `173.76 ms` | `150.79 ms` | `~70–74 ms` | **`~68.2 ms`** | **超额达标**（`2.55×`） |
| **64K 共享前缀 4c 批次 E2E** | `26.50 s` | `22.11 s` | `~8.2 s` | **`8.13 s`**（最快 `8.06 s`） | **达标**（`3.26×`） |
| **64K 共享前缀 4c 输出吞吐** | `19.32 tok/s` | `23.15 tok/s` | `~62 tok/s` | **`62.98 tok/s`**（最快 `63.52`） | **超额达标**（`3.26×`） |
| **64K 共享前缀 4c Max TTFT** | `16.38 s` | `13.62 s` | `~4.2–4.8 s` | **`4.66 s`**（最快 `4.50 s`） | **达标**（`3.52×`） |
| **64K–65.5K 冷 Prefill** | `97.85 / 101.18 s` | `91.53 s` | `~24–28 s` | **`26.73 s / 26.83 s`**（`2,443 tok/s`） | **达标**（`3.66×–3.77×`） |
| **自然语言 `vllm bench serve` C=1** | `33.72 tok/s` *(12/24)* | — | — | **`73.80 tok/s`**（ITL `31.74 ms`） | **`2.19×`** |
| **自然语言 `vllm bench serve` C=4** | `56.11 tok/s` *(12/24)* | — | — | **`173.05 tok/s`**（ITL `42.14 ms`） | **`3.08×`** |
| **65.5K 非共享解码步时（C=1 / C=4 QSA）** | `~150+ ms` | — | — | C=1 **`49.3 ms/step`**；QSA `0.79 ms/L` | 较 4K 仅增 `7.2 ms/step` |

### 1.2 已提前完成的原 Phase 3 项 vs 尚未解决的剩余瓶颈

- **已提前落地**：HC 令牌上限放宽至 `65536` + 双缓冲、全部辅助线性层（HC/QSA/PLE/MTP/GDN）Col-major 化、80 个残差边界 TP4 1-Hop CMEM `AR + HC_inject + next_HC_norm` 通算融合、GDN `post_conv_prep` 与 `norm_gate` 融合。
- **尚未解决的核心缺口**：
  1. **图外 Host 准备 / 同步气泡尚未消除**：原计划预估 `~20–28 ms/step`（每步仍因 CPU 端 PLE N-gram 强制读回草稿 `input_ids`，以及逐层/逐张量 metadata 与小 H2D 拷贝）；
  2. **64K 共享前缀（`68.2 ms`）vs NL（`42.1 ms`）的 `~26 ms/step` 差距**：`use_shared=True` 仍走旧 `SharedKVPool` + `M=4` 逐 query `replay_gqa`，且 `vllm_kpool_select_topk` 仍将 4 条请求的公共前缀压缩键重复读 4 遍 + 每步 `173 MB` `index_copy_bf16`；
  3. **Target 图剩余碎核**：30 层 `causal_conv1d_update`（`~2.2 ms`）尚未融入 GDN decode 核；10 层 QSA `QK-Norm + Partial RoPE + KV Write` 仍分散为数百次微核；
  4. **65.5K / 1M 冷 Prefill 主瓶颈转移**：40 层 EP4 MoE + 80 次大 Shape (`T=4096`, 16 MB) TP4 AllReduce 已占总 Prefill 时长的 **`>50%`**；
  5. **1M 上下文承载硬墙**：图内存估算虚高 `14.66 GiB/卡`、Mamba `align` 1M 快照 `30 GiB` OOM、`vllm_kpool_select_topk` 在 `262,144` pools 下的 VMEM 爆炸与 `O(N²)` 算力墙（`~330 s`）、`MAX_CONTEXT = 67584` 硬编码及 QSA 16 窗口空转。

---

## 2. 4×TYD 承载 1M 上下文（`1,048,576` tokens）的精确显存账本

`Qwen4-35B-A3B` 模型原生 `max_position_embeddings = 1,048,576`（`rope_theta = 10,000,000`，`partial_rotary_factor = 0.25`），仅 10 层 Target + 1 层 MTP 为全注意力且仅 `num_key_value_heads = 2`（TP4 每卡 1 head），天生极其适合超长上下文。

### 2.1 单卡 `63.87 GiB` HBM 精确拆解（基于真机实测权重与分配日志）

| 显存项 | 当前 64K 实测 / 1M 核算 | 根因与优化动作 |
|---|---:|---|
| **模型权重（BF16，TP4+EP4）** | **`27.38 GiB`** | 其中 **PLE 3-gram 嵌入表独占 `9.54 GiB/卡`**（4 卡 `38.15 GiB`），其余 40 层 MoE/GDN/QSA/MTP/ViT 共 `17.84 GiB/卡`。复刻 `hy4-flash` **FP8 Pillar A** 在线压缩 PLE 可直接释放 **`+4.77 GiB/卡`** |
| **DLC 图池占用** | 实占 **`5.89 GiB`**<br>*(虚估 **`20.54 GiB`**!)* | `dlc_model_runner.py` 预估高出实际 `249%`，**白白锁死 `14.66 GiB/卡`**！修复后单卡可用 KV 空间立刻由 `8.57 GiB` 升至 **`~22.5 GiB`** |
| **1M QSA KV Cache（11 层，1h，d=256）** | BF16 **`11.00 GiB`** | 4×TYD 纯 BF16 即可容纳；若按需叠加 **FP8 Pillar B**（64 维 RoPE 无损 BF16 + 192 维 NoPE/256 维 V 走 FP8），1M KV 可压至 **`~6.2 GiB/卡`** |
| **1M KPool 压缩键（11 层，262,144 pools）** | 当前 DLC padded **`1.38 GiB`** | 因 DLC `dim0=128` BF16 填充至 512B 浪费 50%；双行紧致打包=`0.69 GiB`；**FP8 Pillar C**（`int32` 打包 0% padding）=`0.34 GiB/1M` |
| **1M GDN Mamba 状态（30 层）** | `align` (每 512 块): **`~30 GiB` (OOM!)**<br>`none` (按并发 `B=4`): **`0.03 GiB`** | `align` 模式将 Mamba 页 pad `82.86%` 至 `512 KiB/层` 并按 512 token 存 2,048 份快照导致 OOM；1M 必须切换 `none` 或实现 **16K/32K 稀疏快照步长**（1M 仅占 `0.5–1.0 GiB`） |
| **1M `SharedKVPool`（旧方案）** | 整池重复副本 **`+11.00 GiB`** | **彻底淘汰**：1M 统一改走物理页直读 `qwen4_qsa::decode_verify`，零副本开销 |

### 2.2 两种 1M 部署形态容量对比

| 形态 | 单卡总显存构成（除 KV 外） | 单卡可用 KV/KPool 空间 | 4×TYD 最大 1M 承载能力 |
|---|---|---|---|
| **形态 1：纯 BF16 1M（Phase 3 Wave 3 交付）** | 权重 `27.38` + 图池 `5.89` + Mamba `0.03` + 余量 `~7.5` | **`~23.0 GiB`** | **1 路完整 1M（总槽位 ~1.8M，零量化精度无损）** |
| **形态 2：FP8 扩容 1M（Phase 3 Wave 4 / Phase 4）** | 权重 `22.61`（PLE FP8）+ 图池 `5.89` + Mamba `0.03` + 余量 `~7.5` | **`~27.8 GiB`** | **3–4 路独立 1M 上下文**（QSA KV `6.2 GiB` + KPool `0.34 GiB` = `6.54 GiB/1M`） |

---

## 3. Phase 3 + 1M 六大源码级攻坚点

1. **图外 Host 设备化 & 上游 5 核审阅接入（P3-1）**：
   - `DLC_Custom_Kernel/dlc_kernels/vllm/` 已包含 5 个上游核（`qwen4_ple_ngram_index_native.c`、`qwen4_ple_packed_lookup.cpp`、`qwen4_mtp_decode_metadata.cpp`、`qwen4_gdn_state_metadata.cpp`、`qwen4_mtp_readback.cpp`），且 `vllm_cl/qwen4/` 已预留 `fusion_dispatch` 派发点，但 `vllm-cl/csrc/` 尚无对应 C++ 绑定。
   - **要求**：先逐核审阅源码、ABI、边界保护（尤其 `max_pages = 4096` 1M 兼容性与 `DLCsim` 零告警），补齐绑定并合入 `step_metadata_pack` / `kpool_commit`，彻底拆除 `execute_model` 中草稿 `input_ids` 的 D2H 同步屏障。
2. **`vllm_kpool_select_topk.cpp` 流式分块在线 Top-512 + 跨请求共享单遍 + Paged KPool（P3-2 + 1M 核心）**：
   - **解决 1M VMEM 爆炸**：当前 `sort_len = sort_line_scratch_len(max_seq_len / 4)` 在 1M 时为 `262,144` words（`1 MiB/行`），在 16 MiB VMEM 中把 `TM=32` 压崩至 `TM=2..4`；改造成 **Streaming Chunked Online Top-512**（按 16K/32K pool 窗口循环打分并在片上合并 Top-512），使 VMEM 占用与序列长度解耦为 O(1)，1M 仍满跑 `TM=32`！
   - **解决 1M `O(N²)` 算力墙（`~330 s → ~15–25 s`）**：将 `sparse.py:append_keys` 的逐请求几何倍增 `_key_storage` 改为分页式 KPool（消除 1M 翻倍峰值 `2.76 GiB/req` 与整池拷贝），叠加紧凑无填充/FP8 压缩（带宽降 `2×–4×`）+ Prefill VPU 组共享粗筛（严守 100% 召回）。
   - **解决 64K 共享前缀重复读 4 遍（P3-2）**：入口探测跨请求公共前缀块，单遍满载 MXU（`M = B × W × H`）批量打分，再补算各自私有后缀 + “bank + patch” 零拷贝（消除每步 `1.20 ms / 173 MB` `index_copy_bf16`）。
3. **QSA `SharedKVPool` 共享多查询核 + 1M 16 窗口跳空优化（P3-2 + 1M 核心）**：
   - 对 64K 97% 共享前缀（`use_shared=True`）提供多查询位图并集验证核（覆盖 Target 10 层 + Draft 3 步），补齐 Wave 5 Hybrid 遗留的共享前缀 QSA 差距；
   - 对物理页直读 `qwen4_qsa_prefill_sparse.cpp` 与 `qwen4_qsa_decode_verify.cpp` 加入 **1 遍 `active_win_mask` 预分桶跳空**，在 1M（16 个 64K 窗口）下 O(1) 跳过空窗口，确保 **1M Decode QSA 耗时与 64K 基本持平（`~0.8–1.2 ms/L`）**。
4. **GDN / QSA 剩余碎核融合（P3-3）**：
   - 将 30 层 `causal_conv1d_update`（`~2.2 ms`）融入 `fused_sigmoid_gating_delta_rule_update.cpp` 的 VMEM 流水（省 `~2.0 ms/step`）；
   - 融合 10 层 QSA `QK-Norm + Partial RoPE + KV Write`，削减数百次 `slice_16bit` / `reshape_offset` / `cat` 微核并同步瘦身 Proposal Graph。
5. **解除 64K 硬编码 & 修复 `14.66 GiB` 图池虚估（1M 打通）**：
   - 定位并修复 `dlc_model_runner.py:7671` `Estimated CUDA graph memory: 20.54 GiB`（实占 `5.89 GiB`）的虚高根因；
   - 解除 `sparse.py:18`（`MAX_CONTEXT = 67584`）、`text.py:549`、`qsa.py:90`、`prefix.py:70` 与 `csrc/qwen4_qsa.cpp` 的 64K 硬限制；
   - `>64K` 统一走物理页直读 `decode_verify` 单图（`kv_pages[B, 4096]` 仅 `64 KB`），校验 `rotary_emb` 在 `1,048,576` 位置的 FP32 相位精度与核内全链路 `int32` 无溢出。
6. **65.5K / 1M 冷 Prefill 主瓶颈攻坚（P3-4）**：
   - 深度剖析 4K Prefill chunk 中占比 `>50%` 的 **40 层 EP4 MoE + 80 次大 Shape（`T=4096`, 16 MB）TP4 AllReduce**（当前有效带宽仅 `~4.6 GB/s`），结合 `max_num_batched_tokens`（4096 → 8192）与中大 `T` 通算融合评估，目标将 65.5K 冷 Prefill 从 `26.83 s` 压向 **`16–20 s`**，4×TYD 1M 冷 Prefill 从理论 `~6 min` 压向 **`~3–3.5 min`**。

---

## 4. Phase 3 + 1M 分 Wave 实施路线图

### Step 0 · Phase 2 清洁 Profiling 摸底 + 图池虚估定位（前置必做）
- **目标**：不盲目开写！先拿齐 Phase 2（`~68.2 ms` 64K 4c、`42.1 ms` NL 4c、`26.83 s` 65.5K Prefill）精确分项毫秒拆解（Host 准备/同步 vs Target 图内各模块 vs Proposal 图 vs Prefill 4K chunk），并查清 `dlc_model_runner.py` 虚估 `14.66 GiB` 的具体计算路径。
- **产出**：精确瓶颈毫秒账单（锁定每个 Wave 的真实理论上限）与图池显存修复方案。

### Wave 1（P3-1）· 图外 Host 设备化 & 上游 5 核审阅接入（按 1M 兼容设计）
- **改动仓**：`DLC_Custom_Kernel`（按需审阅优化 5 核）+ `vllm-cl`（新增 `csrc/qwen4_meta.cpp` / `qwen4_ple.cpp` 绑定 + `vllm_cl/qwen4/{ple,metadata,readback,graph,proposal_graph,proposer}.py`）。
- **核心任务**：
  1. 逐一审阅上游 `qwen4_ple_ngram_index_native.c`、`qwen4_ple_packed_lookup.cpp`、`qwen4_mtp_decode_metadata.cpp`、`qwen4_gdn_state_metadata.cpp`、`qwen4_mtp_readback.cpp`（检查 `DLCsim` 零告警、`max_pages=4096` 兼容、性能与边界）；
  2. 接入 `ple_ngram_index` + `ple_packed_lookup`，拆除 `execute_model` 中草稿 `input_ids` 的 D2H 同步屏障；
  3. 接入 `mtp_decode_metadata` + `gdn_state_metadata` + `mtp_readback` + `step_metadata_pack` / `kpool_commit`，消除图外 Python 循环与多小张量 H2D；
  4. 每个子位点均保留 `QWEN4_FUSE_*` / 独立开关便于逐项消融，最终经门禁验证后默认启用。
- **预期收益**：4c 64K 解码省 **`~15–22 ms/step`**（`68.2 → ~46–53 ms`），NL `C=1 / C=4` ITL 同步大幅下降。

### Wave 2（P3-2 + 1M 核心算子）· `KPool` 流式在线 Top-512 / 跨请求共享 + `QSA` 1M 跳空与共享验证核
- **改动仓**：`DLC_Custom_Kernel`（`vllm_kpool_select_topk.cpp`、`qwen4_qsa_prefill_sparse.cpp`、`qwen4_qsa_decode_verify.cpp`）+ `vllm-cl`（`csrc/qwen4_qsa.cpp`、`vllm_cl/qwen4/{sparse,sparse_replay,sparse_proposal,qsa}.py`）。
- **核心任务**：
  1. **`vllm_kpool_select_topk` 双重升级**：
     - 跨请求共享前缀单遍批量 GEMM（4 条请求公共块只读 HBM 1 遍）+ “bank + patch” 零拷贝（省 `1.20 ms / 173 MB`）；
     - **Streaming Chunked Online Top-512**：支持 `262,144` pools（1M）下 O(1) VMEM 保持 `TM=32` 满载 MXU，彻底消除 1M VMEM 崩塌与大幅压低 `O(N²)` 开销；
  2. **QSA 共享前缀多查询核 + 1M 16 窗口跳空**：
     - 针对 `SharedKVPool` `[N, 512]` 实现多查询位图并集验证核（覆盖 Target 10L + Draft 3 步），补齐 64K 97% 共享前缀最后一块 QSA 加速；
     - 在 `qwen4_qsa_prefill_sparse.cpp` 与 `qwen4_qsa_decode_verify.cpp` 加入 1 遍 `active_win_mask` 跳过空 64K 窗口，确保 1M Decode QSA 与 64K 同量级；
  3. **Paged KPool 迁移**：消除 `sparse.py:append_keys` 在 1M 下的几何倍增显存尖峰与整池拷贝。
- **预期收益**：64K 共享前缀再省 **`~7–10 ms/step`**（步时进入 **`~38–44 ms`**）；同时打通 1M 算子层全部瓶颈。

### Wave 3（P3-3 + 1M BF16 端到端正式打通）· 碎核融合 + 修复 `14.66 GiB` 虚估 + 4×TYD 1M 验收
- **改动仓**：`DLC_Custom_Kernel` + `vllm-cl`。
- **核心任务**：
  1. **GDN Decode `causal_conv1d_update + recurrent` 融合**（省 `~2.0 ms/step`）+ **QSA `QK-Norm + Partial RoPE + KV Write` 融合** + Proposal Graph 同步瘦身（再省 `~2–4 ms/step`）；
  2. **修复图池 `14.66 GiB` 显存虚估**（核查并修正 `dlc_model_runner.py` graph pool profiling 逻辑，释放可用 KV 池至 `~22.5 GiB/卡`）；
  3. **解除 64K 上限打通 1M BF16**：将 `MAX_CONTEXT` 放宽至 `1,048,576`、`>64K` 统一走物理页直读 `decode_verify` 单图、验证 1M `--mamba-cache-mode none`（并评估 16K/32K 稀疏 Mamba 检查点）、核验 RoPE 1M 位置 FP32 相位精度；
  4. **4×TYD 真机 1M 端到端 + 1M 大海捞针三深度（10% / 50% / 90%）召回验收**！
- **预期收益**：4c 64K 解码步长进入 **`~35–40 ms/step`**（端到端 `~100–120 tok/s`）；4×TYD 纯 BF16 正式具备 **1M 上下文服务能力**。

### Wave 4（P3-4 + 1M 提速与扩容）· Prefill MoE / AllReduce 攻坚 & FP8 1M 多并发扩容
- **改动仓**：`DLC_Custom_Kernel` + `vllm-cl`。
- **核心任务**：
  1. **65.5K / 1M 冷 Prefill 提速**：剖析并优化 40 层 EP4 MoE + 80 次大 Shape (`T=4096`, 16 MB) TP4 AllReduce（排查 16 MB 仅 `4.6 GB/s` 瓶颈），评估 `max_num_batched_tokens = 8192` 与 Prefill `kpool_select_topk` VPU 组共享粗筛；
  2. **FP8 1M 显存与并发扩容（opt-in，复刻 `hy4-flash` 成熟路径）**：
     - Pillar A：9.54 GiB PLE 嵌入表加载期在线 FP8 量化（白省 `+4.77 GiB/卡`，零降速）；
     - Pillar C：KPool 压缩键池 FP8 `int32` 打包（1M `1.38 → 0.34 GiB/卡`，4× 带宽缩减同步加速 1M Prefill KPool）；
     - Pillar B（按需）：QSA KV Hybrid FP8（64 维 RoPE 100% 无损 BF16 + 其余 FP8，1M `11.0 → 6.2 GiB/卡`），解锁 **4×TYD 3–4 路独立 1M 并发**；
  3. **长远探索（如 1M TTFT 需 `< 2 min`）**：评估 8×TYD 并行（`TP8+EP8` 或 `CP=2 × TP4` Prefill 切分）。

---

## 5. 分阶段目标预测表（4×TYD，BF16 主线 + 1M 里程碑）

| 里程碑 | 64K 4c 解码步长 | 64K 4c 批次 E2E / 吞吐 | NL C=1 / C=4 吞吐 | 65.5K 冷 Prefill | 1M 上下文承载与性能 |
|---|---:|---:|---:|---:|---|
| **Phase 2 基线（当前）** | `~68.2 ms` | `8.13 s` / `63.0 tok/s` | `73.8 / 173.1 tok/s` | `26.83 s` | 不支持（上限 `67,584`） |
| **Wave 1 完成（Host 设备化）** | `~46–52 ms` | `~6.5–7.0 s` / `~75 tok/s` | `~85–95 / ~215+ tok/s` | `~25–26 s` | Metadata/PLE 核完成 1M 页表兼容 |
| **Wave 2 完成（KPool 流式 + QSA 共享/跳空）** | `~39–44 ms` | `~5.2–5.8 s` / `~90–98 tok/s` | `~90–100 / ~230+ tok/s` | `~23–25 s` | 1M 算子层打通（KPool 摆脱 `O(N²)` VMEM 崩塌） |
| **Wave 3 完成（碎核融合 + 1M BF16 打通）** | **`~35–40 ms`** | **`~4.5–5.2 s` / `~100–115 tok/s`** | **`~95–105 / ~245+ tok/s`** | `~22–24 s` | **4×TYD BF16 正式跑通 1M**：解码 `~52–60 ms/step`、三针召回 `3/3` |
| **Wave 4 完成（Prefill MoE/AR + FP8 扩容）** | `~33–38 ms` | `~3.8–4.5 s` / `~115–135 tok/s` | `~100+ / ~260+ tok/s` | **`~16–20 s`** | **1M 冷 Prefill `~3–3.5 min`**；FP8 档支持 **3–4 路独立 1M 并发** |

---

## 6. 统一验证门禁与工程红线（遵循 SOP v2.0）

1. **模拟器零告警门禁**：所有新增/修改算子上真卡前必过 `DLC_SYN_USE_SIM=1 DLC_SYN_BLOCKING=1` 零告警校验（含 1M `kv_len = 1,048,576`、`max_pages = 4096`、`num_pools = 262,144` 合成边界用例）。
2. **CPU 隔离单测门禁**：`vllm-cl` Qwen4 核心单测（`215/215`）+ 跨模型 GLM5/KPool 单测零新增失败，严禁污染其它已发布模型路径。
3. **4×TYD 清洁性能与防回归门禁**：
   - 64K 97% 共享前缀 3 轮中位数 + 4K→65.5K 冷输入 + NL `vllm bench serve` C=1/C=4 + 多并发缩槽/`>2052` 边界回归；
   - **1M 专项门禁**：4×TYD `max_model_len = 1048576` 跑通长文生成 + **1M 三针大海捞针（10% / 50% / 90% 深度）3/3 精确召回** + 0 ERROR + 停服后 8 卡显存归零（`0.00 MB`）。
4. **开发可控、发布收口**：开发期每项优化配独立开关便于 A/B 消融，全量验证稳定后按 SOP v2.0 收口为内置默认（仅保留场景切换开关如 FP8 与诊断开关）。

---

## 7. Phase 3 + 1M 执行结项与真机验收汇总（2026-12-30）

### 7.1 最终交付与提交基线

- **系统算子库已安装并验证**：`/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`（已备份原库至 `.bak.20261230_p3`，包含全部 **19 个** Qwen4/KPool 算子符号，通过 `DLCsim` `scatter_` 预检与 4×TYD 方案 B 实时冒烟）
- **`DLC_Custom_Kernel`**（分支 `qingluo_feat_qwen4_261221`，HEAD `157e1b760`，本地已提交、暂未推送）：
  1. `19c794978` `feat(qwen4): add Phase 3 front-end fusion kernels (gdn_decode_conv_split, qsa_qkv_prep, qsa_norm_rope_128, ple 256K)`
  2. `845714e80` `feat(qwen4): enable 1M streaming KPool/QSA sparse attention, interleaved 8-page single-DMA decode_verify, and fused complete_patch`
  3. `157e1b760` `perf(qwen4): add tiled prefill and dual-XYS 4-root fast local HC+norm to tp4_ar_hc_boundary`
- **`vllm-cl`**（分支 `qingluo_feat_qwen4_261221`，HEAD `fb3572c2`，本地已提交、暂未推送）：
  1. `8a84f3c1` `feat(qwen4): add Phase 3 C++ custom op bindings (GDN decode_conv_split, QSA prep/norm_rope/complete_patch, PLE lookup, tiled AR+HC)`
  2. `bf427cc9` `perf(qwen4): integrate Phase 3 kernel fusions, in-place col_major lm_head, shared KPoolBank, and 1M BF16 serving`
  3. `fb3572c2` `feat(qwen4): ship built-in vllm_cl.qwen4.chat_plugin module for wheel-only deployments`

### 7.2 4×TYD 真机实测达成总表（Wave 4C 终版 + Wave 3C 1M BF16）

| 场景 / 指标（4×TYD，TP4+EP4，BF16，MTP3） | Phase 2 基线 | Wave 3A | Wave 3B | Wave 4B | **Phase 3 终版（Wave 4C）** | 相对 Phase 2 提升 |
|---|---:|---:|---:|---:|---:|---|
| **NL C=1 E2E / Decode (tok/s)** | `73.8 / ~78` | `93.34 / 99.30` | — | `97.94 / 104.33` | **`98.67 / 104.93`**（TTFT `154.9 ms`） | **`+33.7%`**（突破 104 tok/s） |
| **NL C=4 E2E / Decode (tok/s)** | `173.1 / ~190` | `242.25 / 269.55` | — | `234.16 / 245.97` | **`235.76 / 247.58`** | **`+36.2%`** |
| **63.5K Cold Prefill (s)** | `26.0–26.8` | `23.96` | `23.30` | `22.96` | **`22.93`**（`2,772 tok/s`） | **`-3.5 s (-13%)`** |
| **4c 64K Shared-Prefix（256 输出）`output_tps`** | `~74–76` | `92.47` | `92.56` | `96.70` | **`98.47`（R1 峰值 `101.39`）** | **`+30–35%`**（突破 100 tok/s） |
| **4c 64K Batch 耗时 / `max_ttft` (s)** | `~13.5 / ~6.0` | `11.08 / 5.14` | `11.06 / 4.96` | `10.59 / 4.90` | **`10.41`（R1 `10.10`）/ `4.90`** | **`-3.1 s / -1.1 s`** |
| **4c 64K Decode `step_p50` / `p25` (ms)** | `67.21` | `52.84–53.62` | `52.99–53.03` | `52.17 / 51.49` | **`50.65 / 49.70`** | **`-16.56 ms (-24.6%)`** |
| **CUDA Graph 池显存 (64K 4c)** | `12.20 GiB` | `12.20 GiB` | `0.71 GiB` | `0.71 GiB` | **`0.71 GiB`（捕获 8s）** | **`-11.49 GiB (-94.2%)`** |
| **可用 KV Cache 容量 (64K 4c)** | `10.98 GiB` | `10.98 GiB` | `27.42 GiB` | `27.42 GiB` | **`27.42 GiB`（2.35M tok）** | **`+16.44 GiB (+150%)`** |
| **60K 三针精度守门** | `3/3` | — | — | `3/3`（`18.05 s`） | **`3/3`（`18.17 s`），`0 ERROR`** | 100% 精确召回 |

**1M（`1,048,576` tokens）纯 BF16 4×TYD 真机端到端验收（Wave 3C）**：
- **配置**：`max_model_len=1048576`、`max_num_seqs=2`、`gpu_memory_utilization=0.85`、`--enable-prefix-caching --mamba-cache-mode align --mamba-ssm-cache-dtype bfloat16 --async-scheduling`、MTP3、`cudagraph_capture_sizes=[4,8]`。
- **显存余量**：可用 KV Cache **`19.55 GiB`**（`1,849,620` tokens = `1.76×` 1M），CUDA Graph 仅 **`2.80 GiB`**（捕获 6s），实跑 946K 上下文时单卡仍有 **`7.92 GiB` HBM 空闲**。
- **`128k_3needle`（`130,941` tokens，跨 `131072→262144` 桶切换）**：**`3/3` 精确召回**，TTFT `70.02 s`（`1,870.0 tok/s`），Decode **`51.90 tok/s`**（`median_step = 48.73 ms`）。
- **`1m_3needle`（`1,015,916` tokens，`bucket 1048576`）**：**`3/3` 精确召回**（10%/50%/90% 深度全命中），TTFT `1,155.56 s`（`879.2 tok/s`），Decode **`32.63 tok/s`**（`median_step = 83.85 ms`），全流程 **`0 ERROR`**。

### 7.3 关键落地成果与反回归排障记录

1. **显存与图池重构**：引入共享 `KPoolBank` 并移除无用 `self.ready` 缓冲，CUDA Graph 池从 `12.20 GiB` 压至 **`0.71 GiB`**（1M 下 `2.80 GiB`），彻底解除 1M BF16 显存硬墙；`ParallelLMHead` 原地列主序转换实现 `0.00 MiB` 显存增量。
2. **Wave 4B→4C 关键性能回退根治**：
   - **`gdn_decode_conv_split` 零命中修复**：对齐显存池 `kv_cache[0]` 的 `stride(0) = 262144` 非连续布局，补充 `state_row_stride` 与 `ssm_state_indices` 传递并修复 `enable_fused_gdn_decode=False` 遗漏开关，成功将 30 层 GDN Decode 前端 10 launches 压为 1 launch（`-270` launches/step）；
   - **`complete_patch` Target 零命中修复**：Target 侧 `ik` 为 `[T, 640]` 的非连续切片 `[:, 512:]`，新增 `flags` bit 2 零拷贝直读 packed-640 列（`err = 0.0`，`3.28 µs`）；
   - **`decode_verify` 交错布局正确性与带宽双修**：根治交错 KV 布局（`bpr=512, vpr=256`）多页合并错位（128K `1/3 → 3/3`）后，用**单 DMA 连续 8 页交错超级突发**将 DMA 描述符缩减 `16×`，单层由 `609.6 → 513.4 µs/层`；
   - **`tp4_ar_hc_boundary` 大 `T` Prefill 加速**：新增双缓冲 + 四流 NWS 流水化的 `run_local_prefill_fast`（Card 4 本地 HC+Norm `1922 → 1098 µs`，4 卡 `T=4096` `2.944 → 2.078 ms`）；
   - **图外冗余拷贝清理**：清除 `sparse_replay.py` 26+ 处无效小包 H2D `.copy_()`，单步再降 `-1.52 ms`（`52.17 → 50.65 ms`，4c 64K 峰值突破 `101.39 tok/s`）。
3. **交付工程化**：新增内置 `vllm_cl/qwen4/chat_plugin.py` 模块并同步更新面向纯 Wheel/SO 交付同事的部署测试指南，消除所有源码路径与本地配置依赖；CPU 单测 `195 passed, 0 failed`，所有 8 张 TYD 卡停服后显存归零。

### 7.4 后续可选演进方向（Phase 4 / 按需启动）

1. **FP8 1M 多路并发与 Prefill 加速（Pillar A/B/C）**：PLE 表 FP8 量化（`+4.77 GiB/卡`）、KPool FP8 `int32` 打包（1M `1.38 → 0.34 GiB/卡`，同步加速 1M KPool 打分）与 QSA Hybrid FP8 KV，可将 4×TYD 扩展至 **3–4 路独立 1M 并发**；
2. **8×TYD 超长 Prefill 扩展**：若业务要求 1M 冷 TTFT 压至 `< 5 min`，可评估 `TP8+EP8` 或 `CP=2 × TP4` Prefill 切分；
3. **剩余 64K/NL 步时压榨**：继续深化 EP4 MoE 路由/All-to-All 通信与 Host/Device 元数据流水。
