# [Operator Request] Qwen4 QSA page gather and invalid-lane mask

## 需求类型

新增融合算子并优化 QSA KV cache 读取。

## 优先级

P0。目标版本为 Qwen4 TYD TP4 QSA 稳定优化里程碑，期望 2027-01-05 前提供可接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_qsa_page_gather`。

## 背景与功能说明

Qwen4 QSA 当前先生成 page validity，再把逻辑页号转为物理 offset，使用 `F.embedding` 分块读取 KV，最后用 `torch.where` 把无效 lane 置零，再调用 `torch.dlc_sparse_attention_kv_cache`。`qwen4/sparse.py` 和 `sparse_replay.py` 在 4、55、56、512 行等不同形状下有多套分支。

最新 `DLC_Custom_Kernel` `main` 已经修复 sparse attention 内部将 invalid index 默认映射到物理 page 0 的问题。相关主线提交为 `e5747914c` 和 `8e456caa8`，当前主线为 `e78f0ca48`。主线现在会先限制有效索引范围，使用有限值完成 page range 计算，并把越过有效长度的 lane 标记为 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX`。因此，page 0 问题已经由 sparse attention kernel 本身处理，不再需要 Python 侧用安全物理页规避 kernel 的旧缺陷。

Python reference 仍保留安全物理页、valid mask 和无效 payload 清零，因为 reference gather 不能向底层非法地址发射读取。它们用于 fallback、边界验证和 packed layout 语义保持。当前 Issue 的主要目标转为减少 Python 侧多次 gather、offset 计算和 mask 开销，并保留 main kernel 的 invalid-index 协议。

目标是将 page table validity、物理 offset 计算和 K/V tile gather 合并成一个设备算子，输出 sparse attention kernel 可以直接消费的 packed K/V、invalid-index 标记和必要的 valid mask。算子不得重新引入物理 page 0 兜底读取。invalid-index 语义应与 `main@e78f0ca48` 的 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX` 保持一致。对于仍需要 materialized K/V 的 fallback，继续清零 invalid payload。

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

每个逻辑 token 先检查页号、页内 offset 和序列长度。有效 lane 读对应 K/V。无效 lane 必须不参与 sparse attention，并输出 main kernel 认可的 invalid-index 标记。若算子输出 materialized K/V，则 invalid payload 仍必须为零并把 mask 置 false。禁止把物理 page 0 作为 invalid lane 的语义兜底。输出布局需与 `torch.dlc_sparse_attention_kv_cache` 的 512-wide path 一致。

```python
valid = (selected_pages >= 0) & (selected_pages < num_pages)
valid &= token_position < seq_lens[:, None]
physical = torch.where(valid, page_table.gather(1, selected_pages.clamp_min(0)), 1)
packed_kv[...] = gather(kv_cache, physical, token_position)
packed_kv[~valid] = 0
# The sparse attention input uses its main-branch invalid-index sentinel.
INVALID_INDEX = 0x7fffffff
attention_indices = torch.where(valid, selected_pages, INVALID_INDEX)
```

## 支持范围与约束

支持 BF16 KV、INT32 page table、B=1–4、query rows 1/2/4/55/56/512、上下文 4K/32K/64K。支持 block size 256 和实际 Qwen4 四 token group。首版支持 contiguous cache 和 graph fixed-address buffer。QSA top-k 计算、softmax 和 weighted V 不在本需求范围。

## 精度要求

有效 K/V tile 与 Python gather reference 逐元素比较。无效 lane 必须逐元素为零，不能出现 NaN/Inf。page 0、空页、越界页、尾页和重复页都要单独验证。packed layout 和 valid mask 必须保持确定性。

## 测试范围

- [x] Python reference 的基本 gather、query rows 4/55/56/512 和 invalid-lane NaN poisoning
- [x] rebased main kernel 的 4/55/56/512 行、4K/64K/262K 容量 direct sparse attention 回归
- [x] 后四卡 4–7 真机测试，`DLC_VISIBLE_DEVICES=4,5,6,7`，结束后 HBM 使用归零
- [x] invalid index 不再默认读取物理 page 0，测试日志中 KV 第 0 行为 NaN 仍无 NaN 输出
- [ ] QSA Python page gather fused operator 的 eager 接入与 graph replay
- [ ] page table、尾页、重复页和跨请求 packed gather 的 kernel 逐元素 reference 对照
- [ ] 性能基准与回归

## 验证环境与依赖版本

TYD 后四卡 4–7。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `qingluo_feat_qwen4_261221`。PyTorch `08ae21d5abc2862e24a8881c47bdaf693b001634`。DLC_Custom_Kernel `main@e78f0ca48` rebase 后的 Qwen4 分支 `qingluo_feat_qwen4_261221@ee16bbdf1`。

2026-12-23 使用构建产物 `build/dlc_src/libcustom_dlc_perf_lib.so` 在后四卡运行 `tools/qwen4/check_sparse.py`。测试结果为 4/55/56/512 行和 4K/64K/262K 容量全部通过，invalid-lane poisoning 的 2/4/56 行全部通过。实际分发日志命中 `custom_sparse_attention_kv_cache_nope_bf16_h4_topk2176`，KV 第 0 行毒化为 NaN 后没有产生 NaN。结果日志为 `/tmp/qwen4-sparse-check-261223-4to7.log`，库 SHA-256 为 `fd4db4a0528e9a26bae1da3894751617a322467c340a01e63190d0cd25f37926`。该运行只验证 rebased kernel 的 direct sparse attention，尚未验证新的 QSA page-gather fused operator。

## 验收标准

- [x] main sparse attention 的 invalid-index 处理通过以上后四卡 poisoning 测试
- [ ] QSA page gather 所有 shape 和边界与 reference 一致
- [ ] page gather 输出的 invalid-index、valid mask 与 main kernel 协议一致
- [ ] graph 连续 1,000 step 无越界和地址变化
- [ ] gather、offset 和 mask 融合后有可复现的性能收益
- [ ] 输出可直接接入现有 sparse attention kernel
- [ ] 不支持场景有明确回退

## PyTorch native reference

下面代码假定物理 KV cache 为 `[2, physical_pages, block_size, head_dim]`，其中第 0 维分别是 K 和 V。这里的 `kv_cache[0]` 是 K 平面，属于合法访问。代码使用物理 page 1 作为 reference 的安全读取页，并通过 mask 清零 invalid payload。实际 sparse attention 输入应使用 main kernel 的 invalid-index sentinel，而不是把 page 0 当成 invalid 语义。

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
    if kv_cache.size(1) < 2:
        raise ValueError("reference requires a non-guard physical page")
    safe_physical = torch.where(valid, physical, torch.ones_like(physical))
    safe_page = safe_physical.reshape(-1)
    safe_in_page = in_page.reshape(-1)
    gathered_k = kv_cache[0, safe_page, safe_in_page].reshape(batch, rows, head_dim)
    gathered_v = kv_cache[1, safe_page, safe_in_page].reshape(batch, rows, head_dim)
    mask = valid[..., None]
    return gathered_k.masked_fill(~mask, 0), gathered_v.masked_fill(~mask, 0), valid
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/sparse.py` 的 `paged_gqa`、`packed_gqa`，以及 `sparse_replay.py` 的 `replay_gqa`。QSA 入口为 `qwen4/qsa.py`。请附 4/55/56/512 行 trace、page table、valid mask、设备错误日志和前后 kernel 时间。
