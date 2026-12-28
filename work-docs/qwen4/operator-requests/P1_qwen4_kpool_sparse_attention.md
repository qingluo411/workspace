# [Operator Request] Qwen4 KPool and sparse attention pipeline

## 需求类型

性能优化评估，先提供融合原型和 profile，再决定是否纳入默认路径。

## 优先级

P1。目标版本为 Qwen4 TYD QSA 性能里程碑，期望 2027-01-19 前完成可行性结论。

## 算子名称

建议原型名 `torch.ops._C_dlc.qwen4_kpool_sparse_attention`。

## 背景与功能说明

**2026-12-28 修订（对接 Phase 2 Task 2.2/2.3 与新建 `P0-07`，原 GitHub Issue 同步评论更新）**：  
真机 `klog`（`prof-final-261228-C7htBZ`）显示：
- `custom_vllm_kpool_select_topk` 在 64K 预热占 **`2.65 s`（3.0%）**、4c 2K 后缀占 **`0.56 s`（4.1%）**、4c 解码占 **`2.31 ms`（Roofline `0.21 ms`，慢 11×）** + Proposal 图 `0.57 ms`。
- 同时 `SparseReplay.complete` 为支持回滚而执行非原地 `custom_index_copy_bf16`，每步在 Target（`0.93 ms`）+ Proposal（`0.27 ms`）共额外耗费 **`1.20 ms` / `173 MB`** 复制整张 17.3 MB 压缩键池，仅为了更新 4 行。
- 预填充与解码的稀疏注意力分块 MXU 化与 Paged KV 直读已拆出为高优 **`P0-07`（`P0_qwen4_qsa_block_sparse_attention.md`）**；本需求聚焦 **KPool TopK 自身提速 + `bank + patch` 零拷贝读取 + 与 `P0-07` 的渐进管线融合**：
  1. **`bank + patch` 零拷贝压缩键读取（联动 `P1-02`）**：允许 KPool 接收只读压缩键池 `keys` + 本步新完成的 `[B, 128]` patch 行及槽位 `key_rows`/`key_valid` 直接打分，彻底消除每步 `1.20 ms` / `173 MB` 的 `index_copy_bf16` 同时 100% 保持 `keys` 只读回滚安全。
  2. **解码共享前缀 4 请求合并打分**：共享前 240 页（15,360 压缩键）只从 HBM 读 1 次供 4 请求（16 queries）共享打分，HBM 带宽降 4×、MXU `M` 扩 4×。
  3. **预填充 `Tm=32` 批打分与两级粗筛排序**：增大 `kpool_score_pools_batch` 批宽（`M=128` 喂满 MXU）并优化 16K 排序（64K KPool 由 `2.65 s` 降至 `≤ 0.8 s`）。

本需求继续保留渐进 A/B 评估法：方案 A 融合 group score（含 `bank+patch`）、top-k、paged/packed 索引转换；方案 B 在 A 与 `P0-07` 基础上评估是否继续融合 sparse softmax 与 weighted V。若融合损害图复用或数值稳定性，则保留分段实现。

## 期望 API 与函数签名

```python
def qwen4_kpool_sparse_attention(
    indexer_query: torch.Tensor,
    indexer_keys: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    tail_group: torch.Tensor,
    topk: int,
    scale: float,
    output: torch.Tensor,
    selected_pages: torch.Tensor,
) -> None:
    ...
```

## 参数与返回值

输入为 indexer Q/K、物理 KV cache、page table、序列长度和尾组。输出为 selected page ids 和 QSA attention output，均由调用方预分配。ABI 必须允许只启用 A 方案，以便和现有 sparse attention 分段路径比较。

## 功能语义

对每个 request 只在有效 group 上计算 score。选择 top-k 加尾组，构造 page gather，屏蔽无效 lane，再完成 sparse attention。top-k tie-break、尾组优先级和 page order 必须固定。无效页不得读取第 0 页。

## 支持范围与约束

BF16 Q/K/V，FP32 score/softmax 累加。B=1–4、top-k=512、上下文 4K/32K/64K。支持 eager 和 graph，首版 TP4。若使用固定 bucket，需要明确 bucket 形状和 fallback。

## 精度要求

selected page 集合在无并列时与现有 KPool reference 一致。attention output 与分段 reference 的余弦相似度建议不低于 0.999，FP32 softmax 误差单独报告。有效区不得出现 NaN/Inf，尾页和空页必须安全。

## 测试范围

- [x] top-k=512、尾页和不足 top-k
- [x] 4K、32K、64K
- [x] B=1/2/4
- [x] page 0、空页、重复页和 invalid lane
- [x] eager、graph、MTP verification
- [x] top-k tie-break
- [x] 端到端性能和 kernel profile

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。GLM 参考 KPool 优化提交包括 `83bdee8fe`、`aeb4e0f90` 和 `ee87f4309`。

## 验收标准

- [ ] A/B 方案都有可复现 profile
- [ ] selected pages 和 attention output 满足精度要求
- [ ] 解码 10 层 `vllm_kpool_select_topk` 由 **`2.31 ms` 降至 `≤ 0.8 ms`**，且配合 `bank + patch` 消除 Target+Proposal 共 **`1.20 ms`** `index_copy_bf16`
- [ ] 64K 预填充 KPool 由 **`2.65 s` 降至 `≤ 0.8 s`**（4c 2K 后缀 `0.56 s → ≤ 0.2 s`）
- [ ] graph replay 和 fallback 可用
- [ ] 任何融合方案都不改变 rejected suffix 和 prefix 语义

## PyTorch native reference

下面代码把 Qwen4 的 KPool 选组、页表 gather、masked softmax 和 weighted V 写成纯 PyTorch reference。它用于判断分段实现和候选端到端融合的逻辑等价性。

```python
import torch
import torch.nn.functional as F

def qwen4_kpool_sparse_attention_native(
    indexer_query, indexer_keys, kv_cache, page_table, seq_lens, topk=512,
):
    # indexer_query [B, Q, D], indexer_keys [B, G, D]
    scores = torch.matmul(indexer_query.float(), indexer_keys.float().transpose(-1, -2))
    scores = scores.relu().sum(dim=-2)
    group_ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    token_ids = group_ids[..., None] * 4 + torch.arange(4, device=scores.device)
    token_ids = token_ids.reshape(token_ids.size(0), -1)
    token_valid = (token_ids >= 0) & (token_ids < seq_lens[:, None])
    logical_page = token_ids.clamp_min(0) // page_table.size(-1)
    in_page = token_ids.clamp_min(0) % page_table.size(-1)
    physical = page_table.gather(1, logical_page.clamp_max(page_table.size(1) - 1))
    token_valid &= (physical > 0) & (physical < kv_cache.size(1))
    safe = torch.where(token_valid, physical, torch.zeros_like(physical))
    k = kv_cache[0, safe, in_page]
    v = kv_cache[1, safe, in_page]
    k = k.masked_fill(~token_valid[..., None], 0)
    v = v.masked_fill(~token_valid[..., None], 0)
    logits = torch.matmul(indexer_query.float(), k.transpose(-1, -2)) / 16.0
    logits = logits.masked_fill(~token_valid[:, None, :], -1.0e30)
    probs = logits.softmax(-1) * token_valid[:, None, :]
    return torch.matmul(probs.to(v.dtype), v), group_ids
```

## Reference、日志与附件

Reference 为 `qwen4/sparse.py` 的 `select`、`paged_gqa`、`packed_gqa`，以及 `sparse_replay.py` 的 `replay_gqa`。GLM 参考为 DLC_Custom_Kernel 的 KPool top-k 优化提交和 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf`。请附分阶段 trace、HBM/VMEM 使用、top-k 差集和端到端前后对照。
