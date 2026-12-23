# [Operator Request] Qwen4 QSA page gather and invalid-lane mask

## 需求类型

新增融合算子并优化 QSA KV cache 读取。

## 优先级

P0。目标版本为 Qwen4 TYD TP4 QSA 稳定优化里程碑，期望 2027-01-05 前提供可接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_qsa_page_gather`。

## 背景与功能说明

Qwen4 QSA 当前先生成 page validity，再把逻辑页号转为物理 offset，使用 `F.embedding` 分块读取 KV，最后用 `torch.where` 把无效 lane 置零，再调用 `torch.dlc_sparse_attention_kv_cache`。`qwen4/sparse.py` 和 `sparse_replay.py` 在 4、55、56、512 行等不同形状下有多套分支。无效页如果错误读取第 0 行，会把 NaN 或旧值污染有效输出。当前实现已在 Python 侧修正该问题，但每步仍有明显的 gather 和 mask 开销。

目标是将 page table validity、物理 offset 计算、K/V tile gather 和 invalid-lane zeroing 合并成一个设备算子，输出 sparse attention kernel 直接消费的 packed K/V 与 valid mask。

## 期望 API 与函数签名

```python
def qwen4_qsa_page_gather(
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,       # [B, P], int32
    selected_pages: torch.Tensor,   # [B, S], int32
    seq_lens: torch.Tensor,         # [B], int32
    query_rows: int,
    block_size: int,
    tile_width: int,
    packed_kv: torch.Tensor,        # output [B * query_rows, S * tile_width, 2, D]
    valid_mask: torch.Tensor,       # output bool/int32
) -> None:
    ...
```

## 参数与返回值

`kv_cache` 是物理页缓存，`page_table` 将逻辑页映射到物理页，`selected_pages` 是 QSA top-k 选择和尾页候选，`seq_lens` 决定最后一页的有效 lane。输出是 packed K/V tile 和每个 lane 的 valid mask，原地写入预分配 buffer。

## 功能语义

每个逻辑 token 先检查页号、页内 offset 和序列长度。有效 lane 读对应 K/V。无效 lane 必须写零并把 mask 置 false。禁止以任意合法页作为无效 lane 的替代读取。输出布局需与 `torch.dlc_sparse_attention_kv_cache` 的 512-wide path 一致。

```python
valid = (selected_pages >= 0) & (selected_pages < num_pages)
valid &= token_position < seq_lens[:, None]
physical = torch.where(valid, page_table.gather(1, selected_pages.clamp_min(0)), 0)
packed_kv[...] = gather(kv_cache, physical, token_position)
packed_kv[~valid] = 0
```

## 支持范围与约束

支持 BF16 KV、INT32 page table、B=1–4、query rows 1/2/4/55/56/512、上下文 4K/32K/64K。支持 block size 256 和实际 Qwen4 四 token group。首版支持 contiguous cache 和 graph fixed-address buffer。QSA top-k 计算、softmax 和 weighted V 不在本需求范围。

## 精度要求

有效 K/V tile 与 Python gather reference 逐元素比较。无效 lane 必须逐元素为零，不能出现 NaN/Inf。page 0、空页、越界页、尾页和重复页都要单独验证。packed layout 和 valid mask 必须保持确定性。

## 测试范围

- [x] 基本 gather 与 reference 对齐
- [x] query rows 4、55、56、512
- [x] page 0、空页、尾页、越界页
- [x] 4K、32K、64K
- [x] eager 与 graph replay
- [x] 单卡和 TP4
- [x] invalid-lane NaN poisoning
- [x] 性能基准与回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] 以上 shape 和边界与 reference 一致
- [ ] 无效 lane 永不访问第 0 行或产生 NaN
- [ ] graph 连续 1,000 step 无越界和地址变化
- [ ] gather 加 mask 的总时间降低 35% 或 QSA step 时间降低 10%
- [ ] 输出可直接接入现有 sparse attention kernel
- [ ] 不支持场景有明确回退

## PyTorch native reference

下面代码假定物理 KV cache 为 `[2, physical_pages, block_size, head_dim]`，其中第 0 维分别是 K 和 V。它明确实现 page validity、物理页映射、尾页有效性和无效 lane 清零。

```python
import torch
import torch.nn.functional as F

def qwen4_qsa_page_gather_native(
    kv_cache, page_table, selected_pages, seq_lens, block_size,
):
    batch, rows = selected_pages.shape
    head_dim = kv_cache.size(-1)
    token = selected_pages.to(torch.int64)
    valid = (token >= 0) & (token < seq_lens[:, None])
    logical_page = token.clamp_min(0) // block_size
    in_page = token.clamp_min(0) % block_size
    valid = valid & (logical_page < page_table.size(1))
    safe_page = logical_page.clamp_max(page_table.size(1) - 1)
    physical = page_table.gather(1, safe_page)
    valid = valid & (physical > 0) & (physical < kv_cache.size(1))
    safe_physical = torch.where(valid, physical, torch.zeros_like(physical))
    safe_page = safe_physical.reshape(-1)
    safe_in_page = in_page.reshape(-1)
    gathered_k = kv_cache[0, safe_page, safe_in_page].reshape(batch, rows, head_dim)
    gathered_v = kv_cache[1, safe_page, safe_in_page].reshape(batch, rows, head_dim)
    mask = valid[..., None]
    return gathered_k.masked_fill(~mask, 0), gathered_v.masked_fill(~mask, 0), valid
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/sparse.py` 的 `paged_gqa`、`packed_gqa`，以及 `sparse_replay.py` 的 `replay_gqa`。QSA 入口为 `qwen4/qsa.py`。请附 4/55/56/512 行 trace、page table、valid mask、设备错误日志和前后 kernel 时间。
