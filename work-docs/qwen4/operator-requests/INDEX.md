# Qwen4-35B-A3B 算子需求总览

更新时间：2026-12-28 UTC

这些文件是提交到 `DLC_Custom_Kernel` 算子需求模板的完整 Issue 正文。原 11 项（`P0-01`～`P2-01`）已在 GitHub 创建，修订不新建重复 Issue、直接在原 Issue 评论同步；**2026-12-28 新增 4 项（`P0-06`、`P0-07`、`P1-06`、`P1-07`）需新建 GitHub Issue**。框架接入、Roofline 分析与分阶段实施顺序见[后续分阶段优化计划（2026-12-28）](../Qwen4-35B-A3B_TYD后续分阶段优化计划_2026-12-28.md)及[历史优化计划（2026-12-23）](../Qwen4-35B-A3B_TYD性能优化计划_2026-12-23.md)。  
每份 P0/P1/P2 Issue 正文均内嵌 PyTorch native reference，作为逻辑语义和边界行为的唯一文字内参考。

### 修订历史
- **2026-12-25**：`P1-02` 正文扩充 graph replay 变体（`qwen4_qsa_append_groups_replay`）和键池按行写回语义，替代 `SparseReplay.complete` 全历史广播。
- **2026-12-28**：基于 TYD 单卡实测 Roofline（HBM `810.6 GB/s`、BF16 MXU `135.8 TFLOPS`）与 `final` 代码 4 卡真机 `klog`（`prof-final-261228-C7htBZ`），定位到 70%–85% 设备耗时集中在 GDN 解码/预填充、QSA 预填充与 HC/碎核：
  - **新增 4 份需求**：`P0-06`（GDN 真 Chunkwise WY 预填充 + 双核 `causal_conv1d`）、`P0-07`（QSA 多 Query 分块稀疏注意力 + Paged KV 直读）、`P1-06`（HC 上限放宽至 4096 + Col-major/融合）、`P1-07`（高频 `<10 µs` 微算子融合：RMSNorm / QK-Norm+Partial-RoPE / Gated-Act）。
  - **升级与修订 7 份既有需求**：`P1-04` 升级为 **P0**（补充 `77.04 ms` / 405× 根因与分步重写目标）；同步修订 `P1-03`、`P1-02`（正式定义 `bank + patch` 零拷贝键池）、`P0-04`（澄清非共享 64K 盲区与 `P0-07` 关系）、`P0-05`、`P1-01`（明确其为消除 `input_ids` D2H 全异步解码的唯一解锁项）与 `P0-01`（补充 Phase 3 合并边界与单流红线）。

## 目标和边界

Qwen4 在 TYD 上以四卡 TP4+EP4（BF16、Col-major、动态 MoE、MTP3、async scheduling、prefix caching）为主线。算子团队负责 kernel、性能调优和算子级测试；Qwen4 适配侧负责 PyTorch/vllm-cl 绑定、设备与 CPU 回退、metadata 生命周期、图捕获和整模回归。HC 注册已并入现有 `vllm_cl_C` 扩展，不要求新建独立 `.so`。

所有需求必须保留清晰的 reference 路径，算子不可用时必须能回退到现有分段实现。

## GLM-5.3-Flash 可复用经验

- DLC_Custom_Kernel `ad227703f927950bf6aacce99d05bc027831614d` 新增 `custom_glm53_flash_mtp_decode_metadata` 和 `custom_kpool_commit`。
- DLC_Custom_Kernel `36d83272becc53d323810682a223da02c05c8938` 是同一组实现的对应提交。
- vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 接入了 fused decode metadata、GDN metadata、KPool commit 和一次性 readback。
- vllm-cl `8a668453` 融合了 uniform decode indexer metadata 和多请求 gseq。
- vllm-cl `8877152a` 删除了 speculative snapshot 中每步不必要的 D2H/H2D。
- vllm-cl `8b7cd6ce` 按 cache group 路由 MTP draft 并刷新 KPool metadata。

GLM metadata kernel 的核心做法是让设备一次读取 runner-owned 的 positions、lengths、slot mapping、pool table 和 state table，直接写入图拥有的输出缓冲区。Qwen4 应复用这个思路（Phase 3），并按 QSA、GDN 和 PLE 布局重新定义 ABI。

## 需求优先级总表（15 项，按 2026-12-28 阶段重排）

| 编号 | 文件 | 需求 | 状态 | 阶段 | 新优先级 | 核心收益与定位 |
|---|---|---|---|---|---:|---|
| **P1-04** | `P1_qwen4_gdn_conv_recurrent.md` | **GDN 解码核重写 + conv1d 融合** | **已修订（升级）** | Phase 1 | **P0** | 4c 解码占 **77.04 ms（63.8% Target 图，慢 405×）**；修 `mask=1` 与 `dim0_padded` 对齐可压至 `≤4.5 ms`，融 `conv1d_update` 再省 `~2.0 ms` |
| **P0-06** | `P0_qwen4_gdn_chunk_prefill.md` | **GDN 真 Chunkwise WY 预填充 + 双核 `causal_conv1d`** | **新增** | Phase 1 | **P0** | 64K 预填充占 **44.18 s（50.6%）**、2K TTFT 占 **6.08 s（44.3%）**；MXU 分块矩阵化 + 双 XYS 可降 15×–20× |
| **P0-07** | `P0_qwen4_qsa_block_sparse_attention.md` | **QSA 多 Query 分块稀疏注意力（Paged KV 直读）** | **新增** | Phase 2 | **P0** | 64K 预填充占 **17.44 s（20.0%）**、2K TTFT 占 **3.16 s（23.1%）**、解码 `6.60 ms`；Paged 直读同时根治非共享 64K `14.4 ms` 收集 |
| **P1-03** | `P1_qwen4_kpool_sparse_attention.md` | KPool 共享前缀批量打分 + `bank+patch` + 稀疏管线 | **已修订** | Phase 2 | **P0/P1** | 共享前缀 4 请求合并读 1 次、`bank+patch` 零拷贝省 `1.20 ms`、预填充 `Tm=32` 压低 64K `2.65 s`；保留 A/B 渐进评估 |
| **P0-01** | `P0_qwen4_mtp_decode_metadata.md` | MTP decode metadata refresh | **已修订** | Phase 3 | **P1** | 统一设备侧刷新 Target/Draft 共享 metadata（建议合并 `P0-03`/`P2-01`），压低图外 Host `~28 ms` |
| **P0-02** | `P0_qwen4_kpool_commit.md` | KPool speculative commit | 既有（保持） | Phase 3 | **P1** | 消除 `DecodeBuffers.commit`（`3.00 ms`）逐层提交，保留全接受快路径（`accepted==W`） |
| **P0-03** | `P0_qwen4_gdn_state_metadata.md` | GDN state metadata pack | 既有（建议合并） | Phase 3 | **P1** | 建议并入 `P0-01` 统一 metadata 刷新核 |
| **P1-01** | `P1_qwen4_ple_ngram_index.md` | **PLE N-gram index preparation** | **已修订（关键）** | Phase 3 | **P1** | **消除 `execute_model` 中 `input_ids` D2H（`AsyncSegments`）的唯一解锁项**，打通零同步全异步解码 |
| **P0-05** | `P0_qwen4_ple_packed_lookup.md` | PLE packed table lookup | **已修订** | Phase 3 | **P1** | 与 `P1-01` 配套实现设备侧查表；框架无分支方案已消除 4.68 s `where_bf16` 与 OOM，剩余 64K `embedding_dense` `432 ms` |
| **P1-02** | `P1_qwen4_qsa_append_groups.md` | QSA compressed-group append & replay | **已修订** | Phase 2/3 | **P1** | 与 `P1-03` 敲定 `bank+patch` 零拷贝协议消减 `1.20 ms` `index_copy_bf16`，并合并每层 6–8 次小核 |
| **P1-05** | `P1_qwen4_mtp_readback.md` | MTP accepted-count readback | 既有（保持） | Phase 3 | **P1** | 剩余 `sampled_ids`/`stop_flags`/`draft_ids` 合并单次 pinned 异步 D2H |
| **P1-06** | `P1_qwen4_hc_fused.md` | **HyperConnection 上限放宽至 4096 + Col-major/融合** | **新增** | Phase 3 | **P1** | 81 处 HC 在解码占 **`~8.1 ms`**、64K 预填充占 **`~9.0 s`**（30,886 次调用），均已反超 40 层 MoE |
| **P1-07** | `P1_qwen4_fused_micro_ops.md` | **高频微算子融合（RMSNorm / QK-RoPE / Gated-Act）** | **新增** | Phase 3 | **P1** | 压减 Target 图 3,025 个 `<10 µs` 微核（`10.31 ms`）与 Proposal 图 623 个微核（`2.30 ms`） |
| **P2-01** | `P2_qwen4_step_metadata_pack.md` | Qwen4 step metadata pack | 既有（建议合并） | Phase 3 | **P2** | 建议与 `P0-01`/`P0-03` 统一版本化 ABI |
| **P0-04** | `P0_qwen4_qsa_page_gather.md` | QSA page gather and invalid-lane mask | **已修订（降级/过渡）** | Phase 2 过渡 | **P2（按需）** | 共享前缀已由 `SharedKVPool` 解决；若 `P0-07` 实现 Paged KV 直读则本项可退役，否则保留 `_replay` 兜底非共享 64K（`14.4 ms`） |

## 统一验证基线与 TYD/DLC 硬件红线

- 硬件：TYD 四卡（TP4+EP4），驱动 `Driver Version_v26.3.7`，API 26；实测单卡持续 HBM **`810.6 GB/s`**、BF16 MXU **`135.8 TFLOPS`**（双 XYS @ 1.50 GHz，16 MiB VMEM / 1 MiB SMEM / 32 MiB CMEM）。
- 模型：`/data/models/Qwen4-35B-A3B`，官方 BF16 权重。
- 基线版本：vLLM `main@d9af2e9ffaf306ccaeaa501430009634eeb9ed96`；vllm-cl `qingluo_feat_qwen4_261221@daa6867888044956d7b4ad4d4978324850042a5c`（含 Batch 2–6 改动）；DLC_Custom_Kernel `qingluo_feat_qwen4_261221@ee16bbdf15fa8cd61cef2ee2222dd4472b34ffed`。
- Runtime ABI：4.0.0，编译目标 `DLC_TPU_VERSION=2`。
- **必须遵守的 5 条 TYD/DLC 硬件红线**：
  1. **禁止并发 H2D 侧流**：实证独立 `torch.dlc.Stream` 与默认流 4 卡 RDMA 并发发 H2D DMA 会间歇锁死 4 张 TYD 卡；所有计算与 H2D 均保持默认流，仅允许先 `side.wait_stream(default)` 的 D2H 拷贝流。
  2. **兼容 `dim0_padded` 2×/4× 物理行填充**：DLC 上 `dim0=128` 实占 `dim0_padded=256`，核内快路径判定不得要求 `dim0_padded == dim0`，也不得仅凭 `data_ptr()` 判定切片唯一性。
  3. **禁止大视图非对齐 reshape**：避免触发 DLC 物理行对齐膨胀 OOM（如 PLE 曾触发 19.07 GiB OOM）。
  4. **禁止物理 page 0 兜底读取**：无效索引/页号须使用 `-1` 或 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX = 0x7fffffff` 安全屏蔽。
  5. **`--prefix-match-unit 64` 回归使用 512 对齐长度**；每次真机回归均须通过 3 轮 64K 4c A/B、M7 12 场景与显存归零检查。

## 接入约定

1. 新算子优先注册到 PyTorch DLC 或现有 `vllm_cl_C` 扩展，不能要求独立的 `qwen4_*.so`。
2. Python 绑定必须提供 `torch.ops` 或 `torch.dlc_*` 形式的稳定入口，参数顺序、dtype 和 stride 约束写入测试。
3. 所有动态输出由调用方预分配，kernel 不依赖隐式 host allocation。
4. 不支持的 shape、硬件或图模式必须返回明确错误并由 Qwen4 走 reference fallback。
5. 算子团队提交 kernel、绑定、最小单测和真机 `klog`/微基准 profile；Qwen4 侧再提交接入、回退和整模回归。
