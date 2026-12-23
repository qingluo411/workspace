# [Operator Request] Qwen4 GDN causal conv and recurrent update

## 需求类型

新增融合算子。

## 优先级

P1。目标版本为 Qwen4 TYD GDN 性能里程碑，期望 2027-01-19 前提供可选接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_gdn_conv_recurrent`。

## 背景与功能说明

Qwen4 GDN 路径先对 mixed QKV 做 split，再执行 causal Conv1D，准备 gate 和 delta 参数，调用 gated delta recurrent update，最后写回 state page。当前 `text.py`、vLLM fused recurrent op 和 Qwen4 metadata 之间存在多次 view、copy、metadata launch 和 state writeback。MTP verification、packed prefill 和 mixed batch 还会走不同的 Python 编排。

目标是提供一个可选的 end-to-end GDN kernel，减少中间 tensor 和 state page 往返。算子团队需要保留分段 conv/recurrent 路径作为 reference 和 fallback。该需求不包含 state metadata pack，后者由 P0-03 负责。

## 期望 API 与函数签名

```python
def qwen4_gdn_conv_recurrent(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted_counts: torch.Tensor,
    conv_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    delta_weight: torch.Tensor,
    output: torch.Tensor,
    next_conv_state: torch.Tensor,
    next_recurrent_state: torch.Tensor,
) -> None:
    ...
```

## 参数与返回值

输入为 mixed QKV、旧 conv/recurrent state、P0 metadata 和层权重。输出写入 hidden output、下一步 conv state 和 recurrent state。所有输出由调用方分配，kernel 不进行隐式 host allocation。

## 功能语义

按 request 的 query bounds 解包 mixed QKV。执行 causal conv，计算 gate/delta，按 GDN 定义更新 recurrent state，并只写入当前 request 的 state page。MTP 未接受的 token 不得提交到状态。prefill、decode 和 MTP verification 的状态推进必须与分段 reference 相同。

## 支持范围与约束

BF16 输入/输出，FP32 累加。hidden、head 和 conv width 使用 Qwen4 当前配置，首版 B=1–4、W=1–4。支持 TP4、prefill、decode、MTP1–3、prefix、preemption、eager 和 graph。状态页不连续时按 state_indices 访问。

## 精度要求

对固定随机输入与真实权重，输出、conv state、recurrent state 与分段 reference 比较。BF16 允许常规舍入，状态页索引和有效 token 必须完全一致。禁止对 rejected token 写状态，禁止 NaN/Inf 和跨 request 污染。

## 测试范围

- [x] prefill、decode、mixed batch
- [x] MTP 全接受、部分接受、全拒绝
- [x] prefix hit、preemption、state page reuse
- [x] B=1/2/4、W=1/2/3/4
- [x] eager 与 graph replay
- [x] 4K、32K、64K
- [x] 长时间状态稳定性
- [x] 性能回归

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] 输出和两类 state 与 reference 对齐
- [ ] rejection、prefix、preemption 场景通过
- [ ] 1,000 step 状态回放无污染
- [ ] GDN layer 时间降低 15% 或端到端 decode 吞吐提升 8%
- [ ] 失败时自动走分段 fallback
- [ ] 提供 ABI、测试、profile 和接入示例

## PyTorch native reference

下面代码把 packed decode 的 GDN 递推核心写成 PyTorch native reference。它使用 FP32 中间值、显式 state gather/writeback，并保留 Q/K head 扩展和 gated delta update 的顺序。

```python
import torch
import torch.nn.functional as F

def qwen4_gdn_conv_recurrent_native(
    mixed_qkv, a, b, A_log, dt_bias, scale, state, state_indices,
):
    batch, qkv_dim = mixed_qkv.shape
    hv, value_dim, key_dim = state.shape[-3:]
    qk_dim = qkv_dim - hv * value_dim
    heads = (qk_dim // 2) // key_dim
    hk = heads * key_dim
    h = state[state_indices.to(torch.long)].float()
    x = mixed_qkv.float()
    q = x[:, :hk].reshape(batch, heads, key_dim)
    k = x[:, hk:2 * hk].reshape(batch, heads, key_dim)
    v = x[:, 2 * hk:].reshape(batch, hv, value_dim)
    q = F.normalize(q, dim=-1, eps=1e-6) * scale
    k = F.normalize(k, dim=-1, eps=1e-6)
    expand = hv // heads
    q = q[:, :, None, :].expand(batch, heads, expand, key_dim).reshape(batch, hv, key_dim)
    k = k[:, :, None, :].expand(batch, heads, expand, key_dim).reshape(batch, hv, key_dim)
    gate = torch.exp(-torch.exp(A_log.float())[None, :] * F.softplus(a.float() + dt_bias.float()[None, :]))
    beta = torch.sigmoid(b.float())
    h = h * gate[..., None, None]
    hk = torch.matmul(h, k[..., None]).squeeze(-1)
    delta = (v - hk) * beta[..., None]
    h = h + delta[..., None] * k[..., None, :]
    out = torch.matmul(h, q[..., None]).squeeze(-1)
    state = state.clone()
    state[state_indices.to(torch.long)] = h.to(state.dtype)
    return out.to(mixed_qkv.dtype), state
```

## Reference、日志与附件

Reference 为 Qwen4 `text.py` 的 `gdn_single_rows`、vLLM fused recurrent op 和 `metadata.py`。请附 prefill/decode/MTP 三类 trace、state page diff、首个分歧 token 和 kernel 时间。
