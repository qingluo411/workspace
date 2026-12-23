# [Operator Request] Qwen4 speculative KPool commit

## 需求类型

新增算子并优化已有 KPool speculative commit 路径。

## 优先级

P0。目标版本为 Qwen4 TYD TP4 MTP3，期望 2026-12-30 前提供可接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_kpool_commit`。

## 背景与功能说明

Qwen4 QSA 使用四 token compressed group 和 KPool page。MTP target pass 会先写入 draft 相关的 tail 和 compressed pool 数据，采样后需要根据 accepted count 恢复 rejected tail、提交 accepted prefix、隔离 rejected compressed suffix，并更新下一步可见页表。当前逻辑在 Python 中保存 snapshot、做多次 index select、copy 和 append，部分 batch 会重复读写同一页。

GLM-5.3-Flash 的 DLC_Custom_Kernel `ad227703f927950bf6aacce99d05bc027831614d` 新增 `custom_kpool_commit`，能够直接从矩形 target rows 恢复 rejected tail 并重算 accepted prefix。vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 `kpool_speculative.py` 已有对应调用。Qwen4 需要使用相同的事务语义，适配自身四 token group、QSA compressed suffix 和 MTP1–3。

## 期望 API 与函数签名

```python
def qwen4_kpool_commit(
    keys: torch.Tensor,              # [B * W, D], BF16
    gate_scores: torch.Tensor,       # [B * W, G], BF16/FP32
    ape: torch.Tensor,               # [B * W, A], BF16
    query_start_loc: torch.Tensor,   # [B + 1], int32
    seq_lens: torch.Tensor,          # [B], int32
    tail_slots: torch.Tensor,        # [B, T], int32
    pool_slots: torch.Tensor,        # [B, P], int32
    tail_pages: torch.Tensor,        # [B, P], int32
    tail_cache: torch.Tensor,        # device cache
    pool_cache: torch.Tensor,        # device cache
    pool_size: int,
    accepted_counts: torch.Tensor,   # [B], int32, values 1..W
    old_tail_snapshot: torch.Tensor, # [B, T, D], same dtype as cache
) -> None:
    ...
```

## 参数与返回值

`keys`、`gate_scores` 和 `ape` 是 target pass 保留的矩形输入。`accepted_counts[b]` 包含 target token，范围为 1 到 W。tail/pool slot 和 page table 描述每个 request 的物理位置。snapshot 仅保存每个 request 的旧 tail page。函数原地修改 tail_cache、pool_cache 和必要的映射，不返回新 tensor。

## 功能语义

每个 request 的语义如下。

```python
if accepted_counts[b] == W:
    return  # all-accepted fast path
restore_old_tail(tail_cache, tail_pages[b], old_tail_snapshot[b])
accepted = keys[row_start:row_start + accepted_counts[b]]
recompute_compressed_prefix(accepted, gate_scores, ape, pool_cache, pool_slots[b])
hide_or_invalidate_rejected_suffix(pool_slots[b], accepted_counts[b])
```

重算时必须先读完与写入重叠的旧 prefix。rejected tail page 只恢复对应 request，不能覆盖其他 request。rejected compressed suffix 不得在下一步被 QSA 选中。全接受行跳过无效工作。连续拒绝、前缀恢复和抢占重用必须保持同样的可见 prefix。

## 支持范围与约束

- BF16 cache 和输入，累加可使用 FP32。索引和 accepted count 使用 INT32。
- B=1/2/4，W=1/2/3/4。QSA group size 为 4，D 以当前 Qwen4 cache 定义为 128 或 256，必须在 ABI 中声明。
- 支持 tail page 与 pool page 不连续、page 复用和物理页号为 0 的合法情况。负页号代表无效，不能读第 0 页替代。
- 支持 eager、decode graph 和 TP4。kernel 不负责 all-reduce、采样和 logits。

## 精度要求

Golden 是现有 Python commit reference 的逐页输出。accepted prefix 的 BF16 cache 允许正常舍入，索引、可见长度、无效 suffix 和 tail 恢复必须逐元素一致。全接受路径必须与未经过 commit 的 cache 一致。禁止有效区 NaN/Inf 和跨 request 写污染。

## 测试范围

- [x] 基本功能与 reference 对齐
- [x] 全接受、部分接受、全拒绝
- [x] 连续拒绝和 rejected suffix 隔离
- [x] prefix hit、preemption、page reuse
- [x] B=1/2/4 和 W=1/2/3/4
- [x] eager 与 graph replay
- [x] 长上下文 4K、32K、64K
- [x] 性能基准与性能回归

至少提供 1,000 个混合接受模式 step，覆盖同一 batch 中各类 accepted count。记录 tail 恢复、pool 写入、可见 prefix 和下一 step QSA 选组。

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。参考 GLM kernel commit `ad227703f927950bf6aacce99d05bc027831614d`。

## 验收标准

- [ ] API、边界检查和原地修改语义固定
- [ ] 以上接受模式逐页 reference 对齐
- [ ] 连续 1,000 step 无越界、NaN、状态污染或 graph 地址变化
- [ ] rejected suffix 永远不可见，下一步 QSA 输出与 reference 一致
- [ ] commit 阶段 kernel 时间降低 40% 或 MTP3 端到端吞吐提升 8%
- [ ] 全接受 fast path 相比普通行减少可观测设备工作
- [ ] Qwen4 算子不可用时自动回退

## PyTorch native reference

下面代码以纯 PyTorch 表达 KPool commit 的事务语义。`pool_reduce_native` 代表当前 Qwen4 KPool append 的数学 reference，实际项目中可替换为同一 reference 的具体 gate/APE 公式。重点是先恢复旧 tail，再只重算 accepted prefix，最后隔离 rejected suffix。

```python
import torch
import torch.nn.functional as F

def pool_reduce_native(keys, gate_scores, ape):
    # keys [R, D], gate_scores/ape [R] or broadcastable to [R]
    logits = (gate_scores.float() + ape.float()).reshape(-1)
    weights = F.softmax(logits, dim=0)
    return (weights[:, None] * keys.float()).sum(0).to(keys.dtype)

def qwen4_kpool_commit_native(
    keys, gate_scores, ape, accepted_counts,
    old_tail, tail_cache, pool_cache, tail_slots, pool_slots,
):
    # Every row owns one request. Cache tensors are cloned here only to make
    # the reference side effect explicit and easy to compare with the kernel.
    new_tail = tail_cache.clone()
    new_pool = pool_cache.clone()
    batch, width = accepted_counts.numel(), keys.shape[1]
    for b in range(batch):
        keep = int(accepted_counts[b].item())
        keep = max(0, min(keep, width))
        if keep == width:
            continue
        # Restore the complete old tail before any overlapping write.
        new_tail[tail_slots[b]] = old_tail[b]
        # Recompute only the visible accepted prefix. Rejected rows stay hidden.
        for row in range(keep):
            slot = int(pool_slots[b, row].item())
            if slot >= 0:
                new_pool[slot] = pool_reduce_native(
                    keys[b, row], gate_scores[b, row], ape[b, row]
                )
        rejected = pool_slots[b, keep:]
        valid = rejected >= 0
        new_pool[rejected[valid]] = 0
    return new_tail, new_pool
```

## Reference、日志与附件

现有 Qwen4 reference 为 `vllm_cl/qwen4/rollback.py`、QSA group state 和 MTP transaction 代码。GLM reference 为 DLC_Custom_Kernel `ad227703f927950bf6aacce99d05bc027831614d` 中的 `dlc_kernels/pooling/kpool_commit.c`，以及 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 `kpool_speculative.py`。请附 overlap case、page table、accepted counts、kernel trace 和端到端前后对照。
