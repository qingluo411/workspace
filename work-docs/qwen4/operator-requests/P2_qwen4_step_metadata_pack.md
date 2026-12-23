# [Operator Request] Qwen4 decode step metadata pack

## 需求类型

优化算子性能。

## 优先级

P2。目标版本为 Qwen4 TYD 长期性能优化里程碑，期望 2027-01-26 前完成评估。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_step_metadata_pack`。

## 背景与功能说明

Qwen4 decode step 还会产生许多小 metadata tensor，包括 `query_start_loc`、`seq_lens`、slot mapping、state indices、accepted counts、graph input offsets 和 sparse bucket offsets。即使 P0/P1 算子接入，这些 reshape、copy、dtype conversion 和 launch 仍可能成为小 batch 固定开销。GLM vllm-cl `8a668453` 已融合 uniform decode indexer metadata 和多请求 gseq，适合作为本需求的设计参考。

目标是将多个同生命周期的 metadata 从 runner-owned views pack 到 graph-owned contiguous buffers。该算子不改变任何模型数值和页表语义。

## 期望 API 与函数签名

```python
def qwen4_step_metadata_pack(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    state_indices: torch.Tensor,
    accepted_counts: torch.Tensor,
    graph_offsets: torch.Tensor,
    packed: torch.Tensor,
    batch: int,
    width: int,
) -> None:
    ...
```

## 参数与返回值

输入为当前 step 的 metadata views，`packed` 为固定布局的 INT32 buffer。函数返回 `None`，Qwen4 侧提供字段偏移常量或 ABI descriptor。禁止隐式创建输出。

## 功能语义

按固定 ABI 顺序写入所有 metadata，保证每个字段对齐。无效 lane 写 `-1` 或 0，具体由字段定义决定。pack 后的字段可被 QSA、GDN、MTP 和 graph replay 直接读取。输入 views 可以有 stride，输出必须 contiguous。

## 支持范围与约束

INT32 输出，输入允许 INT64 positions/slots。B=1–4，W=1–4，支持 eager、graph、MTP1–3、4K/32K/64K。首版仅支持已知字段集合，字段版本必须可查询，避免隐式 ABI 变更。

## 精度要求

所有离散 metadata 与 reference 逐元素一致，字段 offset 固定。无效 lane 不得泄漏上一请求数据。算子失败不能留下半更新 packed buffer，调用方应回退。

## 测试范围

- [x] B=1/2/4、W=1/2/3/4
- [x] stride、空行、无效 lane
- [x] MTP 接受和拒绝
- [x] prefix、preemption、graph replay
- [x] 4K、32K、64K
- [x] 长时间 buffer reuse
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。GLM 参考提交为 vllm-cl `8a668453`。

## 验收标准

- [ ] packed layout 和版本化 ABI 确认
- [ ] 所有字段逐元素通过
- [ ] 1,000 step buffer reuse 无残留数据
- [ ] 小 batch metadata launch 数量减少 50% 或 decode host overhead 降低 20%
- [ ] graph、MTP 和 fallback 通过
- [ ] 提供字段布局文档和 profile

## PyTorch native reference

下面代码把 decode step 的离散 metadata pack 成固定布局的 INT32 buffer。它用于冻结字段 offset 和无效 lane 的清零语义。

```python
import torch

def qwen4_step_metadata_pack_native(
    query_start_loc, seq_lens, slot_mapping, state_indices,
    accepted_counts, graph_offsets, packed,
):
    values = (
        query_start_loc, seq_lens, slot_mapping,
        state_indices, accepted_counts, graph_offsets,
    )
    offset = 0
    packed.zero_()
    for value in values:
        flat = value.to(dtype=torch.int32).reshape(-1)
        end = offset + flat.numel()
        if end > packed.numel():
            raise ValueError("packed metadata buffer is too small")
        packed[offset:end].copy_(flat)
        offset = end
    return packed[:offset]
```

## Reference、日志与附件

Reference 为 Qwen4 `metadata.py`、`sparse_replay.py`、`mtp.py` 和 runner 中的 metadata 生成逻辑。GLM 参考为 vllm-cl `8a668453` 的 uniform decode metadata 变更，以及 `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 fused metadata 接入。请附 packed 字段表、offset、host launch 统计和 kernel trace。
