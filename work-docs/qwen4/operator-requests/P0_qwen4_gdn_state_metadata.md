# [Operator Request] Qwen4 GDN state metadata pack

## 需求类型

新增算子并优化 GDN metadata 整理。

## 优先级

P0。目标版本为 Qwen4 TYD TP4 MTP3，期望 2026-12-30 前提供可接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_gdn_state_metadata`。

## 背景与功能说明

Qwen4 的 GDN 层按 state group 保存 recurrent state。当前 `vllm_cl/qwen4/metadata.py` 先在 CPU 构造 `split_layout`、query start loc 和 token indices，再把 state page index、sequence length、accepted count 分散复制到设备。`text.py` 的 packed prefill 还会为每个 request 构造临时 metadata。对小 batch decode 和 MTP verification，这些整理操作的 kernel launch 和 H2D 延迟接近甚至超过一次 GDN 更新。

目标是把 positions、sequence lengths、accepted counts、state page source 和 active mask 一次变成 GDN kernel 直接消费的紧凑 metadata。该算子只整理索引和边界，不执行 convolution 或 recurrent update。

GLM vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 增加了 `gdn_spec_metadata.py` 和 fused metadata refresh。Qwen4 需要使用同样的 group-local state 输出和 graph-owned buffer 设计。

## 期望 API 与函数签名

```python
def qwen4_gdn_state_metadata(
    positions: torch.Tensor,          # [N], int32/int64
    seq_lens: torch.Tensor,            # [B], int32
    accepted_counts: torch.Tensor,     # [B], int32
    state_page_source: torch.Tensor,   # [B, G], int32
    active_mask: torch.Tensor,         # [B], bool
    state_indices: torch.Tensor,       # [B, W, G], int32 output
    query_start_loc: torch.Tensor,     # [B + 1], int32 output
    token_indices: torch.Tensor,       # [N], int32 output
    state_lengths: torch.Tensor,       # [B], int32 output
    width: int,
    groups: int,
) -> None:
    ...
```

## 参数与返回值

输入描述 request、位置、状态页和 accepted count。输出为预分配的 state indices、query bounds、token indices 和有效长度。函数返回 `None` 并原地写输出。

## 功能语义

对每个 active request，输出状态页和当前验证窗口的逻辑索引。`query_start_loc[0]` 必须为 0，后续元素是每行有效 token 的前缀和。MTP 的有效宽度由 accepted count 和 draft width 决定，未接受的 lane 设为无效。非 active request 的输出置为安全的空行，不得沿用上一次请求的值。

```python
length = min(width, max(seq_lens[b] + accepted_counts[b], 0))
query_start_loc[b + 1] = query_start_loc[b] + length
state_indices[b, :length, :] = state_page_source[b, :]
token_indices[:length] = positions_for_request[b, :length]
```

## 支持范围与约束

支持 B=1–4、W=1–4、G 为模型实际 GDN group 数，INT32 输出，INT64 positions 输入。允许 CPU pinned 或设备 strided 输入，输出必须 contiguous。支持 prefill、decode、MTP1–3、prefix hit、preemption 和 graph replay。无效 state page 写 `-1`，不允许用 0 代替。

## 精度要求

索引、bounds、长度和 active mask 逐元素与 Python reference 一致。不得出现未初始化、越界或请求间复用。state page 为负时对应输出 lane 必须无效，GDN kernel 不得访问该页。

## 测试范围

- [x] B=1/2/4，W=1/2/3/4
- [x] prefill、decode 和 mixed batch
- [x] MTP 全接受、部分接受、全拒绝
- [x] prefix、preemption、空行、尾部页
- [x] 非 contiguous 输入
- [x] eager 和 graph replay
- [x] 4K、32K、64K 长上下文
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。Runtime ABI 4.0.0，`DLC_TPU_VERSION=2`。

## 验收标准

- [ ] 输出与 reference 逐元素一致
- [ ] 所有 MTP 和状态恢复场景通过
- [ ] 1,000 step mixed batch 无状态污染
- [ ] metadata host/device 时间降低 30% 或 GDN step 端到端时间降低 8%
- [ ] 不支持 shape 时明确报错并回退
- [ ] 提供 kernel 单测、绑定和 profile

## PyTorch native reference

下面代码直接用 PyTorch 构造 GDN 的 state indices、query bounds、token indices 和有效长度。它是 P0 metadata kernel 的逻辑 reference，state page 为负时对应 lane 必须保持无效。

```python
import torch

def qwen4_gdn_state_metadata_native(
    positions, seq_lens, accepted_counts, state_page_source,
    active_mask, width,
):
    batch = seq_lens.numel()
    pos = positions.reshape(batch, width).to(torch.int32)
    accepted = accepted_counts.to(torch.int32).clamp_min(0).clamp_max(width)
    lengths = torch.where(active_mask, accepted, torch.zeros_like(accepted))
    valid = torch.arange(width, device=pos.device)[None, :] < lengths[:, None]
    state = state_page_source[:, None, :].expand(batch, width, -1).clone()
    state = torch.where(valid[..., None], state, -1)
    token_indices = torch.where(valid, pos, -1).reshape(-1)
    query_start_loc = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=pos.device), lengths.cumsum(0)]
    )
    return state.to(torch.int32), query_start_loc, token_indices, lengths
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/metadata.py`、`text.py` 和 `rollback.py` 中的 state index 与 query bounds 构造。GLM 参考为 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 `gdn_spec_metadata.py` 与 `fused_decode_metadata.py`。请附每个 group 的页表、输出 hash、首个错误位置和设备 trace。
