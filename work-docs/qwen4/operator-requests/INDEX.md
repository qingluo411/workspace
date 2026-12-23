# Qwen4-35B-A3B 算子需求总览

更新时间 2026-12-23 UTC

这些文件是提交到 `DLC_Custom_Kernel` 算子需求模板的完整 Issue 正文。每个文件都包含模板要求的字段，需求方已确认 11 项均已在 GitHub 创建，后续只跟踪原 Issue。框架接入与验证范围见[性能优化计划](../Qwen4-35B-A3B_TYD性能优化计划_2026-12-23.md)。
每份 P0/P1/P2 Issue 正文还内嵌了一段 PyTorch native reference，作为逻辑语义和边界行为的唯一文字内参考。

## 目标和边界

Qwen4 在 TYD 上以四卡 TP4 为主线，后续在同一组四卡上评估 EP。算子团队负责 kernel、性能调优和算子级测试。Qwen4 适配侧负责 PyTorch/vllm-cl 绑定、设备与 CPU 回退、metadata 生命周期、图捕获和整模回归。HC 注册已经并入现有 `vllm_cl_C` 扩展，本批需求不再申请独立 HC 动态库或新的 HC 注册工作。

优化目标集中在每步解码会重复产生的小张量、KPool/QSA 索引搬运、GDN 状态页整理、PLE 查表和 MTP 回滚。所有需求必须保留清晰的 reference 路径，算子不可用时必须能回退到现有分段实现。

## GLM-5.3-Flash 可复用经验

- DLC_Custom_Kernel `ad227703f927950bf6aacce99d05bc027831614d` 新增 `custom_glm53_flash_mtp_decode_metadata` 和 `custom_kpool_commit`。
- DLC_Custom_Kernel `36d83272becc53d323810682a223da02c05c8938` 是同一组实现的对应提交。
- vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 接入了 fused decode metadata、GDN metadata、KPool commit 和一次性 readback。
- vllm-cl `8a668453` 融合了 uniform decode indexer metadata 和多请求 gseq。
- vllm-cl `8877152a` 删除了 speculative snapshot 中每步不必要的 D2H/H2D。
- vllm-cl `8b7cd6ce` 按 cache group 路由 MTP draft 并刷新 KPool metadata。

GLM metadata kernel 的核心做法是让设备一次读取 runner-owned 的 positions、lengths、slot mapping、pool table 和 state table，直接写入图拥有的输出缓冲区。Qwen4 应复用这个思路，但按 QSA、GDN 和 PLE 的布局重新定义 ABI，不能假设 GLM 的页尺寸和状态组完全相同。

## 需求优先级

| 编号 | 需求 | 优先级 | 预期收益 |
|---|---|---:|---|
| P0-01 | MTP decode metadata refresh | P0 | 合并多次 metadata kernel 和小 tensor 拷贝，降低每步固定开销 |
| P0-02 | KPool speculative commit | P0 | 减少拒绝回滚、尾页恢复和压缩池重算开销 |
| P0-03 | GDN state metadata pack | P0 | 消除 state index、query bounds 和 sequence length 的分散整理 |
| P0-04 | QSA page gather and invalid-lane mask | P0 | 合并 page validity、物理 offset、KV tile gather，输出 main sparse attention invalid-index。materialized fallback 继续清零 invalid payload |
| P0-05 | PLE packed table lookup | P0 | 合并 owner mask、奇偶行选择和 packed embedding |
| P1-01 | PLE n-gram index preparation | P1 | 合并 INT64 hash、owner/local row 和 parity metadata |
| P1-02 | QSA compressed-group append | P1 | 合并四 token 压缩、归一化、RoPE 和尾组处理 |
| P1-03 | KPool plus sparse attention | P1 | 评估从 top-k 到 sparse weighted V 的端到端融合 |
| P1-04 | GDN conv and recurrent update | P1 | 合并 causal conv、gate、delta recurrent update 和 state writeback |
| P1-05 | MTP accepted-count readback | P1 | 一次 D2H 读回 sampled ids、accepted counts 和停止 metadata |
| P2-01 | Qwen4 step metadata pack | P2 | 合并大量小 metadata tensor 的 reshape、copy 和 launch |

## 统一验证基线

- 硬件：TYD 四卡，驱动 `Driver Version_v26.3.7`，API 26。
- 模型：`/data/models/Qwen4-35B-A3B`，官方 BF16 权重。
- PyTorch：`feature/megakda@f84b648829e680928ca2b33a0ce3634030928b98`，运行时需记录实际加载的 PyTorch commit。
- vLLM：`d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。
- vllm-cl：`qingluo_feat_qwen4_261221@4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。
- DLC_Custom_Kernel：`qingluo_feat_qwen4_261221@c0be3b439cab6bea5c91d605d03459825445411f`。
- Runtime ABI：4.0.0。编译目标 `DLC_TPU_VERSION=2`。
- 默认 dtype 为 BF16。metadata、索引和计数使用 INT32，位置和槽位输入可以是 INT64，但 kernel 必须定义低 32 位读取和越界行为。
- 每个需求都要覆盖 eager 和 decode graph，单请求与批量 1–4，普通 decode 与 MTP1–3。长上下文至少包含 4K、32K 和 64K 的已分配页表。
- 发现 NaN、Inf、非法地址、越界写或请求间状态污染时立即判定失败。普通 BF16 舍入差异进入模块级 reference 对比，不以 CPU/TYD 整模逐元素一致作为发布条件。

## 接入约定

1. 新算子优先注册到 PyTorch DLC 或现有 vllm-cl C 扩展，不能要求独立的 `qwen4_*.so`。
2. Python 绑定必须提供 `torch.ops` 或 `torch.dlc_*` 形式的稳定入口，参数顺序、dtype 和 stride 约束写入测试。
3. 所有动态输出由调用方预分配，kernel 不依赖隐式 host allocation。
4. 不支持的 shape、硬件或图模式必须返回明确错误并由 Qwen4 走 reference fallback。
5. 算子团队提交 kernel、绑定、最小单测和性能日志。Qwen4 侧再提交接入、回退和整模验证。
