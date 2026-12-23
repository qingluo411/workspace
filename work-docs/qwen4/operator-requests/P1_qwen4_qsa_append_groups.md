# [Operator Request] Qwen4 QSA compressed-group append

## 需求类型

新增融合算子。

## 优先级

P1。目标版本为 Qwen4 TYD QSA/MTP 优化里程碑，期望 2027-01-12 前提供可选接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_qsa_append_groups`。

## 背景与功能说明

Qwen4 QSA 将每四个 raw key 压缩为一个 group key。当前 `qwen4/sparse.py` 的 `append_groups` 需要拼接 pending raw/position、计算均值、RMSNorm、group-first RoPE，再把完整 group 追加到 Python state。尾部不满四行时还要保留 pending 状态，MTP rejection 需要回滚 pending group。多个 `cat`、clone 和小 kernel launch 影响 decode 吞吐。

目标是融合 raw K group reduction、BF16 writeback、RMSNorm、group-first RoPE 和 pending tail 管理。QSA projection、top-k、attention 和 rollback transaction 仍由上层负责。

## 期望 API 与函数签名

```python
def qwen4_qsa_append_groups(
    raw_keys: torch.Tensor,       # [N, 128], BF16
    cos_sin: torch.Tensor,        # [N, 64], BF16
    pending_keys: torch.Tensor,   # [B, <4, 128], BF16
    pending_pos: torch.Tensor,    # [B, <4], int32
    starts: torch.Tensor,         # [B], int32
    lengths: torch.Tensor,        # [B], int32
    rms_weight: torch.Tensor,     # [128], BF16
    completed_groups: torch.Tensor, # output
    next_pending_keys: torch.Tensor, # output
    next_pending_pos: torch.Tensor,  # output
) -> None:
    ...
```

## 参数与返回值

输入包含当前 raw keys、RoPE cos/sin、每 request pending tail、起始位置和长度。输出写入 completed group cache、下一步 pending keys 和 positions。输出地址由调用方固定。

## 功能语义

按 request 合并 pending 与当前 raw keys。每完整四行计算 group raw mean，做 RMSNorm 与 group-first RoPE，写入 completed output。余数保留在 pending output。空 request 清空 pending，不得复用旧数据。

## 支持范围与约束

BF16 输入输出，FP32 累加。hidden 128，group size 4，B=1–4，N=1–512。支持 eager、graph、MTP1–3、prefix resume 和 rejected tail。kernel 不负责 page allocation 和 KPool top-k。

## 精度要求

完整 group 与 Python reference 的 BF16 输出逐元素比较，允许仅有约定的 FP32→BF16 舍入差异。pending tail 逐元素一致。位置和 RoPE 边界不可错位，不得生成 NaN/Inf。

## 测试范围

- [x] 完整 4 行 group
- [x] 1/2/3 行尾组
- [x] 多请求混合尾组
- [x] MTP 全接受和拒绝后回滚
- [x] prefix resume、长度 255/256/257
- [x] eager 与 graph replay
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] group、pending 和 RoPE reference 对齐
- [ ] MTP rejection 不丢失或重复 raw key
- [ ] append 路径 kernel 时间降低 35% 或 QSA step 时间降低 8%
- [ ] 图重放 1,000 step 无地址变化
- [ ] 提供 fallback 和 profile

## PyTorch native reference

下面代码对应 Qwen4 当前 `append_groups` 和 `rotate` 的 native reference，显式保留未满四行的 pending tail。

```python
import torch

def qwen4_rotate_native(x, cos_sin):
    cos, sin = cos_sin.reshape(len(x), 1, 64).chunk(2, dim=-1)
    a, b = x[..., :64].chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), dim=-1)

def qwen4_qsa_append_groups_native(raw, cos_sin, state, rms_norm):
    if raw.numel() == 0:
        return state.get("keys")
    if state.get("raw") is not None:
        raw = torch.cat((state["raw"], raw))
        cos_sin = torch.cat((state["cs"], cos_sin))
    complete = (raw.size(0) // 4) * 4
    if complete:
        pooled = raw[:complete].float().reshape(-1, 4, 128).mean(1).to(raw.dtype)
        groups = qwen4_rotate_native(
            rms_norm(pooled).unsqueeze(1), cos_sin[:complete:4]
        ).squeeze(1)
        state["keys"] = groups if state.get("keys") is None else torch.cat((state["keys"], groups))
    if complete < raw.size(0):
        state["raw"] = raw[complete:].clone()
        state["cs"] = cos_sin[complete:].clone()
    else:
        state.pop("raw", None)
        state.pop("cs", None)
    return state.get("keys")
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/sparse.py` 的 `append_groups`、`rotate` 和 `qsa.py` 的 group state。请附完整/尾组输出、回滚前后 state 和 kernel trace。
