# [Operator Request] Qwen4 GDN Chunkwise WY 预填充与双核 `causal_conv1d`

## 需求类型

核心算子重写与性能修复（新建 Issue，编号 `P0-06`，对应 `2026-12-28` 分阶段优化计划 Phase 1 Task 1.2 & Task 1.3）。

## 优先级

P0（最高）。64K 预填充中 `custom_chunk_gated_delta_rule` 单项占设备耗时 **44.1%（38.50 s）**，`custom_causal_conv1d` + `custom_fused_post_conv_prep_bf16` 占 **6.5%（5.68 s）**；4c 2K 后缀 TTFT 中合计占 **44.3%（6.08 s / 13.70 s）**。

## 算子名称

1. 原位重写既有算子：`custom_chunk_gated_delta_rule`（`torch.chunk_gated_delta_rule`，源码位于 `DLC_Custom_Kernel/dlc_kernels/attention/gdn/chunk_gated_delta_rule.cpp`）。
2. 修复既有算子：`custom_causal_conv1d`（源码位于 `DLC_Custom_Kernel/dlc_kernels/conv/causal_conv1d.c`），可选提供融合入口 `torch.ops._C_dlc.qwen4_causal_conv1d_post_prep`。

## 背景与功能说明

2026-12-28 真机 `klog`（`prof-final-261228-C7htBZ`）与源码审计发现两处严重性能缺陷：

1. **`chunk_gated_delta_rule.cpp` 实为“伪 chunk”逐 token 标量递推**：
   - `chunk_gated_delta_rule_head128_fast`（第 148–274 行）未实现 FlashLinearAttention 的 Chunkwise WY 并行矩阵化，而是对 `token ∈ [start, end)` 逐 token 串行循环。
   - 每次 `(token, head)` 迭代发起 **6 次阻塞同步 HBM DMA**（`q`/`k`/`g`/`beta`/`v`/`o` 逐行 `dlc_sync_new`），64K 预热（30 层 × 4 heads/XYS × 63,570 tok）共触发约 **4,580 万次**串行 DMA 往返；内循环 `v_f32_ld_tnsr_st_msk(kk*4, vmem_state, 1, 1)` 仅用 **`mask=1`（1/8 VPU subcore = 12.5% 利用率）且零 MXU**。
   - 实测有效带宽仅 **`0.3 GB/s`**（单卡实测持续 HBM 带宽 `810.6 GB/s`、MXU `135.8 TFLOPS`），单次 4,096 token 调用耗时 **`79.5 ms`**。
2. **`causal_conv1d.c` 单序列预填充 XYS1 100% 空闲**：
   - 第 103–105 行按 `batch` 切分双核（`batch_mid = (batch + 1) / 2`）；在 64K 预热或单请求预填充（`batch=1`）时 XYS0 承担 100% 工作、XYS1 零负载，64K 预热消耗 **`4.54 s`**，后续 `fused_post_conv_prep_bf16` 再多一次完整张量 HBM 读写（`1.14 s`）。

目标：
- 用真正的 **Chunkwise WY 算法（`chunk_size = 64` 或 `128`）** 重写 `chunk_gated_delta_rule`，整块 DMA 加载 `Q/K/V/g/beta` 到 VMEM，将块内 `K@K^T`、WY 求解、`Q@K^T` 块内注意力及跨块状态更新全部落到 **MXU `128×128` + 满 8-subcore VPU（`mask=255`）**。
- 修改 `causal_conv1d.c`：当 `batch < 2` 时改为按 channel `dim`（`2048 = 16 × 128`，双核各 8 块）或 `seqlen` 切分，激活双 XYS 核；并评估融合 `fused_post_conv_prep_bf16`。

## 期望 API 与函数签名

主算子保持与现有 `torch.chunk_gated_delta_rule` 完全兼容的 ABI，不破坏上层调用：

```python
def chunk_gated_delta_rule(
    q: torch.Tensor,              # [1, T_total, H, K], BF16 (TP4: H=4, K=128)
    k: torch.Tensor,              # [1, T_total, H, K], BF16
    v: torch.Tensor,              # [1, T_total, HV, V], BF16 (TP4: HV=8, V=128)
    g: torch.Tensor,              # [1, T_total, HV], BF16 or FP32 (log-decay, <= 0)
    beta: torch.Tensor,           # [1, T_total, HV], BF16 or FP32 (in (0, 1))
    initial_state: torch.Tensor,  # [num_seqs, HV, K, V] or [num_seqs, HV, V, K] per existing contract, BF16
    output_final_state: bool,
    cu_seqlens: torch.Tensor,     # [num_seqs + 1], int32
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

可选融合入口（Phase 1.3）：

```python
def qwen4_causal_conv1d_post_prep(
    mixed_qkv: torch.Tensor,      # [T, 2048], BF16 (TP4)
    a: torch.Tensor,              # [T, 8], BF16
    b: torch.Tensor,              # [T, 8], BF16
    conv_weight: torch.Tensor,    # [2048, 4], BF16
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,          # [8], FP32
    dt_bias: torch.Tensor,        # [8], BF16
    conv_state: torch.Tensor,     # paged conv state
    conv_state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_initial_state: torch.Tensor,
    q_out: torch.Tensor,          # [T, 4, 128], BF16
    k_out: torch.Tensor,          # [T, 4, 128], BF16
    v_out: torch.Tensor,          # [T, 8, 128], BF16
    g_out: torch.Tensor,          # [T, 8], BF16/FP32
    beta_out: torch.Tensor,       # [T, 8], BF16/FP32
) -> None:
    ...
```

## 参数与返回值

- `chunk_gated_delta_rule` 保持现有输入输出布局、`head_first=False`、`output_final_state=True` 契约不变，并正确支持多序列不等长 `cu_seqlens`（消除 `gdn_linear_attn.py` 外层按序列拆分调多次 kernel 的额外开销）。
- `causal_conv1d` 保持原签名不变，仅修复双 XYS 任务切分策略。

## 功能语义

按每个序列 `seq ∈ [0, num_seqs)`、每个值头 `hv ∈ [0, HV)`（对应 `h = hv // (HV // H)`），将序列切分为长度为 `C`（推荐 `C = 64`）的连续 chunk（末尾不足 `C` 的 chunk 做 mask/截断）：

1. 块内累积 log-decay：`G[t] = sum_{j=0..t} g[j]`（FP32，防止长序列下溢/上溢，块内差值 `G[i] - G[j]` 非正）。
2. 构造下三角 WY 转移矩阵 `A = I + strictly_lower(beta[:, None] * exp(G[:, None] - G[None, :]) * (K @ K^T))`，前代求逆得到 `A^{-1}`（`C=64` 在 VMEM 中可全向量化/迭代求解）。
3. 计算 `W = A^{-1} @ (beta[:, None] * exp(G[:, None]) * K)`、`U = A^{-1} @ (beta[:, None] * V)`。
4. 状态相关项：`V_new = U - W @ S`（MXU GEMM），块内输出 `O = (Q * exp(G)[:, None]) @ S + lower(exp(G[:, None] - G[None, :]) * (Q @ K^T)) @ V_new`（MXU GEMM）。
5. 跨块状态更新：`S_next = exp(G[C-1]) * S + (K * exp(G[C-1] - G)[:, None])^T @ V_new`（MXU GEMM），全部状态累加保持 FP32，仅在写回 `final_state` 时转 BF16。

## 支持范围与约束

- **硬件目标**：TYD（`DLC_TPU_VERSION=2`），每核 16 MiB VMEM / 1 MiB SMEM，8×128 VPU，128×128 MXU。
- **核心形状**：TP4 下 `H=4, HV=8, K=128, V=128`；`T_total ∈ [1, 4096]`（覆盖 `64, 448, 512, 1536, 2048, 3584, 4096` 等 chunked prefill 常见长度）；`num_seqs ∈ [1, 4]`（含等长与不等长混合）。
- **DLC 硬件约束**：
  - 兼容 `dim0=128, dim0_padded=256`（`padding_bytes=256`）与 `dim0=8, dim0_padded=256` 物理行填充布局，不得退化到逐元素 SMEM `StridedTensor`。
  - 双 XYS 均衡分配：`chunk_gated_delta_rule` 按 `num_seqs * HV` 均分（`batch=1, HV=8` 时每 XYS 4 heads）；`causal_conv1d` 在 `batch < 2` 时按 `dim / 128` 均分（每 XYS 8 块）。
  - 全部执行保持在默认流上，不引入并发 H2D 侧流。

## 精度要求

- 与现有逐 token FP32 累加 reference 对比：4K / 32K / 64K 连续分块预填充后，输出 `o` 与 `final_state` 无 NaN/Inf，输出相对 L2 误差 `≤ 5e-3`，64K 预热首 token 与基线 `[62]` 保持一致（或整模贪心检查通过）。
- `g` 为极大负值（如 `-100`）或全零序列、长度为 1 或非 `C` 整倍数（如 `82, 448, 594`）均无数值溢出或越界写。

## 测试范围

- [x] 单序列 `T ∈ {1, 64, 82, 448, 512, 1536, 2048, 4096}` 与 64K 连续 16-chunk 状态传递
- [x] 多序列等长与不等长 `cu_seqlens`（如 `[0, 448, 896, 1344]`、`[0, 64, 512, 2048]`）
- [x] `has_initial_state` 为全真、全假及混合
- [x] `use_qk_l2norm_in_kernel=False/True`
- [x] `causal_conv1d` 在 `batch=1` 下的 `xys0_cycle / xys1_cycle` 均衡性

## 验证环境与依赖版本

- 硬件：TYD 四卡（TP4+EP4），单卡持续 HBM `810.6 GB/s`、MXU `135.8 TFLOPS`。
- 模型：`/data/models/Qwen4-35B-A3B`（BF16）。
- vLLM：`main@d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。
- vllm-cl：`qingluo_feat_qwen4_261221@daa6867888044956d7b4ad4d4978324850042a5c`（含 Batch 2–6 改动）。
- DLC_Custom_Kernel：`qingluo_feat_qwen4_261221@ee16bbdf15fa8cd61cef2ee2222dd4472b34ffed`。

## 验收标准

- [ ] 4,096 token 单层 `custom_chunk_gated_delta_rule` 耗时由 **`79.5 ms` 降至 `≤ 4.0 ms`**（提速 ≥ 20×）
- [ ] 64K 预热中 GDN 预填充总耗时由 **`38.50 s` 降至 `≤ 2.5 s`**；4c 2K 后缀 TTFT 中 GDN 由 **`5.47 s` 降至 `≤ 0.4 s`**
- [ ] `custom_causal_conv1d` 在 `batch=1, T=4096` 下双 XYS 均衡度 `min/max ≥ 0.90`，单次耗时由 **`9.36 ms` 降至 `≤ 4.8 ms`**（融合 `post_conv_prep` 后合计 `≤ 4.5 ms`）
- [ ] 4K/32K/64K 与不等长多序列精度对齐 reference，无 NaN/Inf、无跨序列状态污染
- [ ] 通过 3 轮 64K 4c 真机 A/B 与 M7 12 场景全量回归

## PyTorch native reference

```python
import torch


def chunk_gated_delta_rule_wy_reference(
    q: torch.Tensor,              # [1, T, H, K]
    k: torch.Tensor,              # [1, T, H, K]
    v: torch.Tensor,              # [1, T, HV, V]
    g: torch.Tensor,              # [1, T, HV]
    beta: torch.Tensor,           # [1, T, HV]
    initial_state: torch.Tensor,  # [N, HV, K, V]
    cu_seqlens: torch.Tensor,     # [N + 1]
    chunk_size: int = 64,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise WY-representation reference for GDN prefill (FP32 internal)."""
    _, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    expand = HV // H
    if scale is None:
        scale = K ** -0.5

    q_f = q[0].float().repeat_interleave(expand, dim=1) * scale  # [T, HV, K]
    k_f = k[0].float().repeat_interleave(expand, dim=1)          # [T, HV, K]
    v_f = v[0].float()                                           # [T, HV, V]
    g_f = g[0].float()                                           # [T, HV]
    b_f = beta[0].float()                                        # [T, HV]

    out = torch.empty((1, T, HV, V), dtype=q.dtype, device=q.device)
    final_state = initial_state.float().clone()
    num_seqs = cu_seqlens.numel() - 1

    for s in range(num_seqs):
        start, end = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        S = final_state[s]  # [HV, K, V]
        for c0 in range(start, end, chunk_size):
            c1 = min(c0 + chunk_size, end)
            L = c1 - c0
            qc = q_f[c0:c1].transpose(0, 1)      # [HV, L, K]
            kc = k_f[c0:c1].transpose(0, 1)      # [HV, L, K]
            vc = v_f[c0:c1].transpose(0, 1)      # [HV, L, V]
            gc = g_f[c0:c1].transpose(0, 1).cumsum(dim=-1)  # [HV, L]
            bc = b_f[c0:c1].transpose(0, 1)      # [HV, L]

            mask_strict = torch.tril(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=-1)
            mask_causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=0)
            decay = torch.exp((gc[:, :, None] - gc[:, None, :]).clamp(max=0.0))

            # A = I + strictly_lower(beta * decay * (K @ K^T))
            kk = torch.matmul(kc, kc.transpose(-1, -2)) * decay * bc[:, :, None]
            A = torch.eye(L, device=q.device, dtype=torch.float32)[None] + kk.masked_fill(~mask_strict, 0.0)
            A_inv = torch.linalg.solve_triangular(A, torch.eye(L, device=q.device).expand(HV, L, L), upper=False)

            W = torch.matmul(A_inv, kc * (bc * torch.exp(gc))[:, :, None])  # [HV, L, K]
            U = torch.matmul(A_inv, vc * bc[:, :, None])                    # [HV, L, V]

            v_new = U - torch.matmul(W, S)                                  # [HV, L, V]
            attn = (torch.matmul(qc, kc.transpose(-1, -2)) * decay).masked_fill(~mask_causal, 0.0)
            oc = torch.matmul(qc * torch.exp(gc)[:, :, None], S) + torch.matmul(attn, v_new)
            out[0, c0:c1] = oc.transpose(0, 1).to(q.dtype)

            g_last = gc[:, -1:]                                             # [HV, 1]
            k_scaled = kc * torch.exp((g_last - gc).clamp(max=0.0))[:, :, None]
            S = S * torch.exp(g_last)[:, :, None] + torch.matmul(k_scaled.transpose(-1, -2), v_new)
        final_state[s] = S

    return out, final_state.to(initial_state.dtype)
```

## Reference、日志与附件

基线周期画像：`data/qwen4-integration/prof-final-261228-C7htBZ/klog/syn_3431617.ansi`；现有源码：`DLC_Custom_Kernel/dlc_kernels/attention/gdn/chunk_gated_delta_rule.cpp`、`DLC_Custom_Kernel/dlc_kernels/conv/causal_conv1d.c`。请附单卡微测周期表、64K 连续分块误差统计及整模 A/B 结果。
