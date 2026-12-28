# [Operator Request] Qwen4 QSA page gather and invalid-lane mask

## 需求类型

新增融合算子并优化 QSA KV cache 读取。

## 优先级

**P2（按需过渡；2026-12-28 修订，原 GitHub Issue 同步评论更新）**。  
- **共享前缀解码已由框架侧解决**：Batch 5 引入双侧 `SharedKVPool` 持久打包池，已将 4c 共享前缀解码的 10 层 Target KV 收集从 `8.36 ms` 降至 **`0.25 ms`**（`index_put_`），Proposal 收集从 `6.01 ms` 降至 **`0.15 ms`**。
- **剩余适用范围（非共享 64K 盲区）**：对于**4 路互不共享的 64K 并发解码**或**共享+冷请求混批回退（如 M7 `5a`）**，`SharedKVPool` 不触发，仍存在 Target `8.36 ms` + Proposal `6.01 ms` = **`14.4 ms`** 收集开销。
- **与新建 `P0-07` 的衔接**：推荐在 Phase 2 `P0-07`（`P0_qwen4_qsa_block_sparse_attention.md`）中直接实现稀疏注意力核 **Paged KV 直读**，从而在共享、非共享及预填充三条路径上统一退役 materialized page gather；仅当 `P0-07` 短期沿用 packed KV 接口时，继续实施本需求的 `_replay` 入口兜底非共享 64K 场景。

## 算子名称

本需求对应三个独立的 DLC operator 注册名，分别覆盖 eager、packed 和 graph replay 路径。

| 路径 | 注册名 | 主要输出 |
|---|---|---|
| eager page gather | `torch.ops._C_dlc.qwen4_qsa_page_gather` | K、V、valid mask |
| packed 512-wide gather | `torch.ops._C_dlc.qwen4_qsa_page_gather_packed` | packed KV、attention indices、valid mask |
| captured graph replay | `torch.ops._C_dlc.qwen4_qsa_page_gather_replay` | packed KV、attention indices |

三个入口可以复用同一套底层实现，但 ABI、输入布局、输出布局和缓冲区生命周期分别定义。算子团队可以按同一 kernel family 实现，也可以先独立交付其中一个入口。

## 背景与功能说明

Qwen4 QSA 当前先生成 page validity，再把逻辑页号转为物理 offset，使用 `F.embedding` 分块读取 KV，最后用 `torch.where` 把无效 lane 置零，再调用 `torch.dlc_sparse_attention_kv_cache`。`qwen4/sparse.py` 和 `sparse_replay.py` 在 4、55、56、512 行等不同形状下有多套分支。

最新 `DLC_Custom_Kernel` `main` 已经修复 sparse attention 内部将 invalid index 默认映射到物理 page 0 的问题。相关主线提交为 `e5747914c` 和 `8e456caa8`，当前主线为 `e78f0ca48`。主线现在会先限制有效索引范围，使用有限值完成 page range 计算，并把越过有效长度的 lane 标记为 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX`。因此，page 0 问题已经由 sparse attention kernel 本身处理，不再需要 Python 侧用安全物理页规避 kernel 的旧缺陷。

Python reference 仍保留安全物理页、valid mask 和无效 payload 清零，因为 reference gather 不能向底层非法地址发射读取。它们用于 fallback、边界验证和 packed layout 语义保持。当前 Issue 的主要目标转为减少 Python 侧多次 gather、offset 计算和 mask 开销，并保留 main kernel 的 invalid-index 协议。

目标是将 page table validity、物理 offset 计算和 K/V tile gather 合并成一个设备算子，输出 sparse attention kernel 可以直接消费的 packed K/V、invalid-index 标记和必要的 valid mask。算子不得重新引入物理 page 0 兜底读取。invalid-index 语义应与 `main@e78f0ca48` 的 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX` 保持一致。对于仍需要 materialized K/V 的 fallback，继续清零 invalid payload。

## 期望 API 与函数签名

当前插件已经分成三个调用场景。需求文档不再把它们合并成一个九参数接口。三个入口共享 invalid-index 语义，但输入布局和输出布局不同。

### Eager page gather

对应 `sparse.qsa_page_gather`，用于普通 QSA gather。`pages` 已经是单请求的物理页表，`selected` 是逻辑 token 位置，不再传入二维 `page_table` 或 per-request `seq_lens`。

```python
import torch

def qwen4_qsa_page_gather(
    kv_cache: torch.Tensor,       # [2, P, 1, block_size, D], BF16
    pages: torch.Tensor,           # [P], INT32, physical page IDs
    selected: torch.Tensor,        # [Q, S], INT32, logical token positions
    length: int,                   # logical sequence length for this request
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # returns K [Q, S, D], V [Q, S, D], valid [Q, S] bool
    ...
```

`Q` 是 query rows，`S` 是当前选择长度。`block_size`、`tile_width` 和 `D` 从 `kv_cache` 布局及 Qwen4 QSA 固定配置推导。当前 Qwen4 路径要求 `D=256` 和独立 K/V 平面。

### Packed 512-wide gather

对应 `sparse.packed_gqa`，用于直接消费 `torch.dlc_sparse_attention_kv_cache` 的 512-wide packed KV。

```python
import torch

def qwen4_qsa_page_gather_packed(
    kv_cache: torch.Tensor,       # [2, P, 1, block_size, 256], BF16
    pages: torch.Tensor,           # [P], INT32
    selected: torch.Tensor,        # [Q, S], INT32, S <= 2051
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # packed_kv: [ceil(length / block_size) * block_size, 512]
    # attention_indices: [Q, 2176], INT32
    # valid: [Q, S], bool
    ...
```

`attention_indices` 的前 `S` 列对应 `selected`，剩余列补 invalid-index。invalid-index 使用 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX = 0x7fffffff`。当需要 materialized packed KV 时，invalid payload 仍然写零。

### Captured replay gather

对应 `sparse_replay.replay_gqa`。该路径已经在 Python 侧把 page table 转为固定地址的物理 offsets，所以输入不是逻辑 page table。

```python
import torch

def qwen4_qsa_page_gather_replay(
    kv_cache: torch.Tensor,       # Qwen4 captured KV layout, BF16
    offsets: torch.Tensor,         # precomputed physical offsets, INT32
    ids: torch.Tensor,             # [Q, S], INT32 logical/attention indices
) -> tuple[torch.Tensor, torch.Tensor]:
    # packed_kv: [N, 512], N determined by offsets layout
    # attention_indices: [Q, 2176], INT32, invalid lanes use main sentinel
    ...
```

Replay 入口不返回独立 valid mask。validity 必须已经编码到 `attention_indices` 的 invalid-index 中。`offsets` 支持当前 `replay_gqa` 的 32/64/128/256/512 tile 分支和 8192 flattened 分支，具体能力由算子实现声明。

### API 约定

- 三个入口都返回 tuple。当前调用方没有传入 `packed_kv`、`valid_mask` 等 output buffer 参数。
- 如果算子团队需要 out-buffer ABI，需额外提供薄适配层，适配层负责把 out-buffer 结果转换为上述 tuple，不能直接改变 Python 调用契约。
- `pages` 是物理页 ID，`offsets` 是已经计算好的物理地址。两者不能混用。
- eager 和 packed 路径返回 valid mask。replay 路径只返回 packed KV 和 invalid-index。
- `query_rows`、`tile_width` 和 `block_size` 当前不是独立 API 参数。它们分别从 `selected.shape[0]`、KV layout 和 `kv_cache.shape[3]` 推导，若算子需要显式 scalar，需在绑定适配器中补齐。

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

下面 reference 与当前三个 Python 调用入口一一对应。它们都保留 safe physical page 和 invalid payload 清零，因为 reference gather 不能向底层非法地址发射读取。只有 packed/replay 的 attention index 使用 main sparse attention 的 invalid-index sentinel。

```python
import torch
import torch.nn.functional as F

INVALID_INDEX = 0x7FFFFFFF


def qwen4_qsa_page_gather_native(kv_cache, pages, selected, length):
    # kv_cache [2, P, 1, block_size, D], pages [P], selected [Q, S]
    if kv_cache.ndim != 5 or kv_cache.size(0) != 2 or kv_cache.size(2) != 1:
        raise ValueError("invalid Qwen4 KV cache layout")
    if (
        pages.ndim != 1
        or selected.ndim != 2
        or kv_cache.size(1) < 2
        or kv_cache.size(-1) != 256
    ):
        raise ValueError("invalid Qwen4 page gather inputs")
    block_size = kv_cache.size(3)
    capacity = pages.numel() * block_size
    ids = selected.to(torch.int64)
    safe = ids.clamp(0, capacity - 1)
    logical_page = (safe.flatten() // block_size).long()
    physical = pages.index_select(0, logical_page).view_as(ids)
    valid = (ids >= 0) & (ids < min(length, capacity))
    valid &= (physical > 0) & (physical < kv_cache.size(1))
    safe_physical = torch.where(valid, physical, torch.ones_like(physical))
    in_page = safe % block_size
    slots = safe_physical.flatten() * block_size + in_page.flatten()

    def lookup(which):
        matrix = kv_cache[which].reshape(-1, kv_cache.size(-1))
        value = F.embedding(slots, matrix).view(*ids.shape, kv_cache.size(-1))
        return value.masked_fill(~valid.unsqueeze(-1), 0)

    return lookup(0), lookup(1), valid


def qwen4_qsa_page_gather_packed_native(kv_cache, pages, selected, length):
    # packed KV and attention indices for torch.dlc_sparse_attention_kv_cache
    if kv_cache.ndim != 5 or kv_cache.size(0) != 2 or kv_cache.size(-1) != 256:
        raise ValueError("invalid Qwen4 packed KV cache layout")
    block_size = kv_cache.size(3)
    count = (length + block_size - 1) // block_size
    if not 0 < count <= pages.numel() or selected.size(1) > 2051:
        raise ValueError("incomplete page table or unsupported selection")
    table = pages[:count]
    live = (table > 0) & (table < kv_cache.size(1))
    safe_pages = torch.where(live, table, torch.ones_like(table)).long()
    blocks = kv_cache.transpose(0, 1).index_select(0, safe_pages)
    packed_kv = blocks.transpose(1, 3).reshape(-1, 512)

    ids = selected.to(torch.int64)
    valid = (ids >= 0) & (ids < length)
    page = (ids.clamp(0, max(length - 1, 0)) // block_size).long()
    valid &= live.index_select(0, page.flatten()).view_as(ids)
    attention_indices = torch.full(
        (len(ids), 2176), INVALID_INDEX, dtype=torch.int32, device=ids.device
    )
    width = min(ids.size(1), attention_indices.size(1))
    attention_indices[:, :width] = torch.where(
        valid[:, :width], ids[:, :width], torch.tensor(INVALID_INDEX, device=ids.device)
    ).to(torch.int32)
    return packed_kv, attention_indices, valid


def qwen4_qsa_page_gather_replay_native(cache, offsets, ids):
    # `offsets` are already physical offsets. Keep the same layout branches
    # as sparse_replay.replay_gqa and return the main-kernel index sentinel.
    if offsets.shape[-1] in (32, 64, 128, 256, 512):
        span = (cache.size(1) - 1) * (cache.stride(1) // 256)
        span += cache.stride(0) // 256 + 256
        matrix = cache.as_strided((span // 256, 256, 256), (65536, 256, 1))
        data = matrix.index_select(0, offsets.reshape(-1))
    elif offsets.shape[-1] == 8192:
        span = (cache.size(1) - 1) * (cache.stride(1) // 256)
        span += cache.stride(0) // 256 + 256
        matrix = cache.as_strided((span, 256), (256, 1))
        data = F.embedding(offsets.reshape(-1), matrix)
    else:
        raise ValueError("unsupported replay offsets shape")
    packed_kv = data.view(-1, 2, 256, 256).transpose(1, 2).reshape(-1, 512)
    attention_indices = torch.full(
        (ids.size(0), 2176), INVALID_INDEX, dtype=torch.int32, device=ids.device
    )
    width = min(ids.size(1), attention_indices.size(1))
    attention_indices[:, :width] = ids[:, :width].to(torch.int32)
    return packed_kv, attention_indices
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/sparse.py` 的 `paged_gqa`、`packed_gqa`，以及 `sparse_replay.py` 的 `replay_gqa`。QSA 入口为 `qwen4/qsa.py`。请附 4/55/56/512 行 trace、page table、valid mask、设备错误日志和前后 kernel 时间。
