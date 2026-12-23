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
    a: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    recurrent_state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    accepted_counts: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    output: torch.Tensor,
    *,
    max_query_len: int,
) -> None:
    ...
```

## 参数与返回值

输入为投影后的 `mixed_qkv`、已经由 `in_proj_ba` 产生的逐 token `a`/`b`、旧 conv/recurrent state、状态页索引、`query_start_loc`、卷积权重和 bias、`A_log`、`dt_bias` 以及 MTP 接受数。`gate_weight` 和 `delta_weight` 不属于该接口，Qwen4 当前路径在进入 GDN core 前已经完成 B/A 投影，`a`/`b` 是投影结果。`seq_lens` 也不作为独立输入，序列边界由 `query_start_loc` 表示，状态页由两个 `*_state_indices` 表示。

`output`、`conv_state` 和 `recurrent_state` 由调用方提供并由 kernel 原地写回。`conv_state_indices` 为 `[B]`，`recurrent_state_indices` 为普通 decode 的 `[B]` 或 MTP verification 的 `[B, W]`。`accepted_counts` 为 `[B]`，普通 decode 可传 `None`，MTP 时用于选择每个请求的初始候选页。`max_query_len` 是捕获图的最大行宽。接口不返回 Python 对象，也不隐式分配 host tensor。

## 功能语义

按 request 的 query bounds 解包 mixed QKV。执行 causal conv，计算 gate/delta，按 GDN 定义更新 recurrent state，并只写入当前 request 的 state page。MTP 未接受的 token 不得提交到状态。prefill、decode 和 MTP verification 的状态推进必须与分段 reference 相同。

## 支持范围与约束

BF16 输入/输出，FP32 累加。hidden、head 和 conv width 使用 Qwen4 当前配置，首版 B=1–4、W=1–4。支持 TP4、prefill、decode、MTP1–3、prefix、preemption、eager 和 graph。普通 decode 的 `recurrent_state_indices` 可为 `[B]`，MTP verification 使用 `[B,W]`。`query_start_loc` 必须覆盖有效 token，`max_query_len` 只用于固定图容量。状态页不连续时按 state_indices 访问。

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

下面代码把 packed GDN 的 causal convolution 和 gated-delta recurrent update 写成 PyTorch native reference。它使用 FP32 中间值、显式 state gather/writeback，并保留 Q/K head 扩展和 gated delta update 的顺序。

```python
import torch
import torch.nn.functional as F


def qwen4_gdn_conv_recurrent_native(
    mixed_qkv, a, b, conv_state, recurrent_state,
    conv_state_indices, recurrent_state_indices, query_start_loc,
    conv_weight, conv_bias, A_log, dt_bias, accepted_counts,
    output, *, max_query_len, use_qk_l2norm_in_kernel=True,
):
    """Logical reference for the fused causal-conv plus recurrent entry.

    mixed_qkv/a/b are token-major. recurrent_state is [P, HV, K, V].
    The serving path uses device kernels for the loops below. This reference
    makes state ownership and parameter order explicit.
    """
    T, qkv_dim = mixed_qkv.shape
    _, hv, key_dim, value_dim = recurrent_state.shape
    conv_width = conv_weight.shape[-1]
    qk_dim = qkv_dim - hv * value_dim
    heads = (qk_dim // 2) // key_dim
    hk = heads * key_dim
    assert qk_dim == 2 * hk and a.shape == b.shape == (T, hv)

    x = mixed_qkv.float()
    conv_out = torch.empty_like(x)
    for row in range(query_start_loc.numel() - 1):
        begin, end = map(int, query_start_loc[row:row + 2])
        page = int(conv_state_indices[row])
        history = conv_state[page].float()
        if accepted_counts is not None:
            history = history[max(int(accepted_counts[row]) - 1, 0):]
        stream = torch.cat((history, x[begin:end]), dim=0)
        y = F.conv1d(
            stream.transpose(0, 1)[None], conv_weight.float()[:, None],
            None if conv_bias is None else conv_bias.float(), groups=qkv_dim,
        )[0].transpose(0, 1)[-(end - begin):]
        conv_out[begin:end] = F.silu(y)
        if conv_width > 1:
            conv_state[page, :, -conv_width + 1:] = stream[-conv_width + 1:].T.to(conv_state.dtype)

    q, k, v = conv_out[:, :hk], conv_out[:, hk:2 * hk], conv_out[:, 2 * hk:]
    q = q.reshape(T, heads, key_dim)
    k = k.reshape(T, heads, key_dim)
    v = v.reshape(T, hv, value_dim)
    if use_qk_l2norm_in_kernel:
        q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
    expand = hv // heads
    q = q[:, :, None, :].expand(T, heads, expand, key_dim).reshape(T, hv, key_dim)
    k = k[:, :, None, :].expand(T, heads, expand, key_dim).reshape(T, hv, key_dim)
    q = q * (key_dim ** -0.5)

    for row in range(query_start_loc.numel() - 1):
        begin, end = map(int, query_start_loc[row:row + 2])
        page = int(recurrent_state_indices[row, 0] if recurrent_state_indices.ndim == 2 else recurrent_state_indices[row])
        h = recurrent_state[page].float()
        for token in range(begin, end):
            gate = torch.exp(-torch.exp(A_log.float()) * F.softplus(a[token].float() + dt_bias.float()))
            beta = torch.sigmoid(b[token].float())
            h = h * gate[:, None, None]
            hk = torch.matmul(h, k[token, :, :, None]).squeeze(-1)
            delta = (v[token] - hk) * beta[:, None]
            h = h + k[token, :, :, None] * delta[:, :, None, :]
            output[token].copy_(torch.matmul(h.transpose(-1, -2), q[token, :, :, None]).squeeze(-1).to(output.dtype))
        recurrent_state[page].copy_(h.to(recurrent_state.dtype))
```


## Reference、日志与附件

Reference 为 Qwen4 `text.py` 的 `gdn_single_rows`、vLLM fused recurrent op 和 `metadata.py`。请附 prefill/decode/MTP 三类 trace、state page diff、首个分歧 token 和 kernel 时间。
