# [Operator Request] Qwen4 MTP accepted-count readback

## 需求类型

新增融合算子并优化 D2H readback。

## 优先级

P1。目标版本为 Qwen4 TYD MTP3 性能里程碑，期望 2027-01-12 前提供可选接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_mtp_readback`。

## 背景与功能说明

MTP 每步需要从设备读回 sampled ids、draft ids、accepted counts、committed ids、stop flags 和长度 metadata。当前 Python 调度链可能分别调用 `.cpu()`、`.tolist()`、pinned copy 和 H2D，导致每步同步和 host launch。GLM vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 新增 `fused_decode_readback.py`，把相关 readback 统一到一次设备操作。Qwen4 应复用这一思路。

## 期望 API 与函数签名

```python
def qwen4_mtp_readback(
    sampled_ids: torch.Tensor,
    draft_ids: torch.Tensor,
    accepted_counts: torch.Tensor,
    committed_ids: torch.Tensor,
    stop_flags: torch.Tensor,
    seq_lens: torch.Tensor,
    host_pinned_output: torch.Tensor,
    batch: int,
    width: int,
) -> None:
    ...
```

## 参数与返回值

设备端输入包含当前 target/draft 采样结果和状态。`host_pinned_output` 是调用方提供的固定 pinned buffer，布局需包含 sampled ids、accepted counts、committed ids、stop flags 和 lengths。函数返回 `None`，必要的同步由 stream/event 语义明确。

## 功能语义

一次 kernel 或一次异步 DMA 将所有标量和短向量写入 pinned output。accepted count 必须在 `[0, W]`，committed ids 只包含 accepted prefix 加 target。stop flag 和 seq length 与采样器 reference 一致。禁止 host 端在 readback 前触发隐式同步。

## 支持范围与约束

INT32/INT64 ids 按 ABI 固定，B=1–4，W=1–4，支持 MTP1–3、greedy 和 top-k/top-p 采样。支持 eager 和 graph。输出 buffer 必须 64-byte 对齐，允许异步 stream 使用。

## 精度要求

ids、accepted counts、stop flags 和 lengths 与 Python reference 逐元素一致。随机采样的 RNG 状态不由本算子修改。设备和 host 输出不得被后续 step 覆盖，直到 event 完成。

## 测试范围

- [x] 全接受、部分接受、全拒绝
- [x] 连续拒绝和停止 token
- [x] B=1/2/4、W=1/2/3/4
- [x] greedy、top-k、top-p
- [x] eager、graph、异步 stream
- [x] 多次 readback 及 buffer reuse
- [x] 线程/进程退出清理
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。GLM 参考接入为 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 `fused_decode_readback.py`。

## 验收标准

- [ ] 一次 readback 覆盖全部字段
- [ ] 所有接受和停止场景逐元素通过
- [ ] 禁止额外 `.cpu()`、`.tolist()` 或隐式同步
- [ ] host readback 时间降低 50% 或 MTP3 step 时间降低 8%
- [ ] graph/async 下无 race、覆盖或死锁
- [ ] 提供 fallback 和异步使用说明

## PyTorch native reference

下面代码是一次性 readback 的 native reference。它把所有短向量按固定字段顺序写入同一个 pinned buffer，字段 offset 由调用方冻结。

```python
import torch

def qwen4_mtp_readback_native(
    sampled_ids, draft_ids, accepted_counts, committed_ids,
    stop_flags, seq_lens, host_output,
):
    fields = (sampled_ids, draft_ids, accepted_counts, committed_ids, stop_flags, seq_lens)
    offset = 0
    for value in fields:
        flat = value.reshape(-1).to(device="cpu", non_blocking=False)
        end = offset + flat.numel()
        host_output[offset:end].copy_(flat)
        offset = end
    return host_output[:offset]
```

生产实现可以把循环替换为一次异步 DMA，但字段顺序、元素数量和 event 完成前的 buffer 所有权必须保持一致。

## Reference、日志与附件

Reference 为 Qwen4 MTP runner、`mtp.py` 和 `rollback.py` 中现有的 sampled/accepted/commit 处理。请附 stream/event 时间线、host copy 次数、字段 diff 和端到端吞吐。
