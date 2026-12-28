# [Operator Request] Qwen4 PLE N-gram index preparation

## 需求类型

新增融合算子。

## 优先级

**P1（Phase 3 Task 3.1 关键解锁项；2026-12-28 修订，原 GitHub Issue 同步评论更新）**。  
- **核心战略价值更新**：截至 Batch 6，`SparseReplay.prepare` 已通过 `_dlc_num_computed_mirror` 与 `_qwen4_cpu_pages` 完全摆脱 GPU D2H；当前每步解码中**唯一迫使 `AsyncSegments` 对草稿 `input_ids` 做 D2H 读回的只剩 CPU 端 PLE N-gram hash（`decode_ngram_ids`）**。
- 本算子与 `P0-05` 配套将 N-gram 哈希与奇偶/分片路由下沉至设备端直接消费 GPU `input_ids` 与设备 `history` 后，可**彻底移除 `execute_model` 中最后一道 `input_ids` D2H 同步屏障**，解锁真正零气泡的全异步 Target/Proposal 流水线（目标输入应支持直接读取设备端 `input_ids` 与 `history`）。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_ple_ngram_index`。

## 背景与功能说明

`vllm_cl/qwen4/ple.py` 的 `ngram_ids` 对已提交 token 做 EOS 处理、bigram/trigram hash、offset 拼接、modulo、owner rank 和 local row 准备。当前实现包含 `torch.where`、`torch.cat`、`torch.arange` 和多个 host/device 转换。PLE 只在少数层启用，但每次 decode 都会执行，短请求的固定开销较高。

目标是把历史 token、EOS 边界、bigram/trigram hash、shard offset、owner rank、local row 和奇偶标志合并为一次 kernel。输出可以直接交给 P0 packed lookup。

## 期望 API 与函数签名

```python
def qwen4_ple_ngram_index(
    token_ids: torch.Tensor,       # [N], int64
    multipliers: torch.Tensor,     # [K], int64
    offsets: torch.Tensor,         # [K], int64
    shard_sizes: torch.Tensor,     # [K], int32
    eos_id: int,
    rank: int,
    owner: torch.Tensor,           # [N, K], int32 output
    local_row: torch.Tensor,       # [N, K], int32 output
    parity: torch.Tensor,          # [N, K], bool output
) -> None:
    ...
```

## 参数与返回值

输入为 token history、hash multiplier、offset 和各 shard size。K 首版为 2 和 3。输出每个 n-gram 类型的 owner、local row 和 parity，函数不返回新 tensor。

## 功能语义

token history 在 EOS 处重置为 EOS。每个 n-gram 使用固定乘法器和 offset 计算全局 row，再按 shard size 计算 owner 和 local row。偶数/奇数 parity 来自全局 row `% 2`。溢出使用 INT64 定义的 wrap 或显式拒绝，必须在 ABI 中固定。

## 支持范围与约束

INT64 token 与 hash 中间值，INT32 输出。N=1–4096，K=2/3，TP4，EOS 可配置。支持 decode、prefill 尾部和 prefix resume。kernel 不修改 token history，不负责 table lookup。

## 精度要求

owner、local row、parity 与 Python `ngram_ids` reference 逐元素一致。EOS 前后边界、空 history、最大 token id 和 hash 溢出必须有固定结果。禁止出现负 local row 或越界 shard。

## 测试范围

- [x] bigram/trigram
- [x] EOS 连续出现和 EOS 在首尾
- [x] N=1/4/55/512/4096
- [x] TP4 每个 rank
- [x] prefix resume 和 MTP accepted prefix
- [x] 长时间随机历史
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] reference 逐元素通过
- [ ] 结果可直接接 P0 packed lookup
- [ ] prefix、MTP 和 EOS 边界通过
- [ ] index preparation 时间降低 50% 或 PLE 总路径降低 8%
- [ ] 提供不支持输入的回退

## PyTorch native reference

下面代码直接对应 Qwen4 当前 `ngram_ids` 的 PyTorch 逻辑，保留 INT64 hash、EOS history、offset 和 modulo 语义。

```python
import torch
import torch.nn.functional as F

def qwen4_ple_ngram_index_native(tokens, multipliers, offsets, sizes, eos=248044):
    if tokens.dtype != torch.int64 or tokens.ndim != 1:
        raise ValueError("tokens must be a 1D INT64 tensor")
    padded = F.pad(tokens, (2, 0), value=eos)
    previous = padded[1:-1]
    older = torch.where(previous == eos, eos, padded[:-2])
    bigram = tokens * multipliers[0] ^ (previous * multipliers[1])
    trigram = bigram ^ (older * multipliers[2])
    values = (bigram, trigram)
    return torch.cat(
        [x[:, None] % size + offset
         for x, size, offset in zip(values, sizes.chunk(2), offsets.chunk(2))],
        dim=-1,
    )
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/ple.py` 的 `ngram_ids`。请附随机 seed、token history、每种 K 的输出和 kernel profile。
