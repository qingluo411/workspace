# [Operator Request] Qwen4 PLE packed table lookup

## 需求类型

新增融合算子。

## 优先级

**P1（2026-12-28 修订，调整至 Phase 3 Task 3.1 与 `P1-01` 配套落地，原 GitHub Issue 同步评论更新）**。  
- **框架侧进展与 DLC 硬件坑点记录**：第三批曾尝试将 `[rows, 2, 128]` 重塑为 `[rows*2, 128]` 直接寻址，在 TYD 真机物理行填充下触发 **19.07 GiB 视图重排 OOM**；随后改为无分支加权 `first * w0 + second * w1`，已彻底消除 64K 预填充中 `4.68 s` 的 `where_bf16` 热点。
- **本算子剩余价值**：当前 64K 预热中 `custom_embedding_dense` 仍占 **`432 ms`**（2K 后缀 `56.8 ms`），解码中占 `0.19 ms`；在 Phase 3 与 `P1-01`（`qwen4_ple_ngram_index`）配套落地后，可直接消费设备端生成的 N-gram 索引，共同消除 `execute_model` 中读回 `input_ids` 的 D2H 同步并避免任何大视图 reshape。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_ple_packed_lookup`。

## 背景与功能说明

`vllm_cl/qwen4/ple.py` 的 `PairedTable.forward` 先根据 TP owner mask 生成 local row，再执行 `F.embedding` 读取 packed table，随后用奇偶 mask 从 256 维 pair 中选出 128 维结果，最后 `contiguous` 并参与 TP all-reduce。当前链路会产生 `torch.where`、临时 index、embedding 输出和 copy。PLE 每步 token 数较小时，这些小张量操作占据显著比例。

目标是融合 owner mask、local row、pair row、packed table load 和 odd/even select，直接输出 compact contiguous embedding。算子只负责查表，不负责 all-reduce、projection、gate 或 RMSNorm。

## 期望 API 与函数签名

```python
def qwen4_ple_packed_lookup(
    ids: torch.Tensor,              # [N], int32/int64
    owner_rank: torch.Tensor,       # [N], int32
    local_rows: torch.Tensor,       # [N], int32 output or input cache
    packed_table: torch.Tensor,     # [rows / 2, 256], BF16
    rank: int,
    world_size: int,
    output: torch.Tensor,           # [N, 128], BF16
) -> None:
    ...
```

## 参数与返回值

`ids` 是全局 n-gram row，`owner_rank` 是 TP owner，`packed_table` 每两行合并为 256 维。owner 不属于当前 rank 的 row 输出零。`local_rows` 可以由 kernel 写出供诊断，`output` 为 contiguous BF16。

## 功能语义

```python
owned = owner_rank == rank
safe = torch.where(owned, ids, 0)
pair = packed_table[(safe // 2)]
output[:] = torch.where((safe[:, None] % 2) == 1, pair[:, 128:], pair[:, :128])
output[~owned] = 0
```

负 id、超出 shard 的 id 和非 owner id 必须输出零。不得读取无效 row。当前 TP layout 的 shard rows 和 pair rows 要通过参数或固定 ABI 明确。

## 支持范围与约束

支持 BF16 table、INT32/INT64 id、N=1–4096、packed table row-major contiguous、TP4。首版支持 hidden 128 和 packed width 256。非 contiguous table、训练梯度和 all-reduce 不在范围内。

## 精度要求

有效 row 与 `F.embedding` reference 逐元素一致，奇偶选择严格一致。非 owner、负 id 和越界 id 输出全零。不得出现未初始化值或 NaN。

## 测试范围

- [x] owner 全命中、全未命中和混合
- [x] 偶数/奇数 row、负 id、最大合法 id
- [x] N=1/4/55/512/4096
- [x] TP4 每个 rank
- [x] eager 与 graph fixed-address
- [x] 非法参数和错误信息
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] reference 逐元素通过
- [ ] TP4 owner mask 与 all-reduce 前后结果一致
- [ ] 输出可直接替换 `PairedTable.forward`
- [ ] 查表路径 kernel 时间降低 40% 或 PLE step 时间降低 10%
- [ ] 提供 fallback、单测和 profile

## PyTorch native reference

下面代码等价于当前 `PairedTable.local_rows` 的 native reference，包含 owner mask、packed pair lookup、奇偶行选择和非 owner 清零。

```python
import torch
import torch.nn.functional as F

def qwen4_ple_packed_lookup_native(ids, rank, shard_start, shard_rows, packed_table):
    local = ids.to(torch.int64) - int(shard_start)
    owned = (local >= 0) & (local < int(shard_rows))
    safe = torch.where(owned, local, torch.zeros_like(local))
    pair = F.embedding((safe // 2).reshape(-1).to(torch.int64), packed_table)
    first, second = pair.chunk(2, dim=-1)
    odd = (safe.reshape(-1, 1) % 2).bool()
    out = torch.where(odd, second, first)
    return out * owned.reshape(-1, 1).to(out.dtype)
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/ple.py` 中 `PairedTable.forward`。请附每个 rank 的 owner mask、id、输出差异、kernel 时间以及 all-reduce 前后的端到端对照。
