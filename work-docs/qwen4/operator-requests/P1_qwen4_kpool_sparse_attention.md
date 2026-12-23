# [Operator Request] Qwen4 KPool and sparse attention pipeline

## 需求类型

性能优化评估，先提供融合原型和 profile，再决定是否纳入默认路径。

## 优先级

P1。目标版本为 Qwen4 TYD QSA 性能里程碑，期望 2027-01-19 前完成可行性结论。

## 算子名称

建议原型名 `torch.ops._C_dlc.qwen4_kpool_sparse_attention`。

## 背景与功能说明

Qwen4 QSA 先计算 indexer score，再调用 `torch.dlc_vllm_kpool_select_topk` 选 group，随后整理 tail/page table、gather KV tile，最后调用 `torch.dlc_sparse_attention_kv_cache` 做 sparse softmax 和 weighted V。GLM 的 KPool 64K 优化提交显示 top-k、page gather 和 sparse attention 是混合 profile 的热点。Qwen4 当前在 Python 层存在多个小 tensor 和中间 layout 转换，因此需要算子团队先评估端到端融合边界。

本需求不预设必须把所有阶段合并。算子团队应提交至少两种方案的 profile。方案 A 融合 group score、top-k、page gather。方案 B 在 A 的基础上继续融合 sparse softmax 和 weighted V。若融合会损害图复用或数值稳定性，应保留分段实现。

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
- [ ] 在至少一个 32K 或 64K 负载上端到端吞吐提升 10%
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
