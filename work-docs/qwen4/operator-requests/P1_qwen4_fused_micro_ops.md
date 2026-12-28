# [Operator Request] Qwen4 高频微算子融合（RMSNorm / QK-Norm+Partial-RoPE / Gated-Act）

## 需求类型

高频碎算子融合优化（新建 Issue，编号 `P1-07`，对应 `2026-12-28` 分阶段优化计划 Phase 3 Task 3.3 & Task 3.4）。

## 优先级

P1。2026-12-28 真机 `klog`（`bid=35581`）显示：
- 4c MTP3 Target Graph 单步包含 **3,708 次 kernel launch**（每层 92 次），其中 **3,025 次（81.6%）单次耗时 `< 10 µs`**（均值 `3.41 µs`），累计消耗 **`10.31 ms`（8.5% Target Graph）**；
- Proposal Graph 单步 742 次 launch 中有 **623 次微算子**，消耗 **`2.30 ms`（26.1% Proposal Graph）**；
- 64K 预填充中碎算子累计 **68,978 次调用 / `4.51 s`**。
当 Phase 1+2 把 GDN 与 QSA 压缩至 ~7 ms 后，这批微算子将立刻跃升为前三大设备瓶颈。

## 算子名称

按投入产出比分为三个可独立交付的融合入口（优先复用已有 `DLC_Custom_Kernel` 算子族）：

1. **融合 RMSNorm（最高优先）**：`torch.ops._C_dlc.qwen4_rmsnorm`（含带残差或 gated 变体 `rmsnorm_gated`）
2. **融合 QK-Norm + Partial Interleaved mRoPE**：`torch.ops._C_dlc.qwen4_qk_norm_partial_rope`
3. **融合门控激活**：`torch.ops._C_dlc.qwen4_silu_mul` / `qwen4_sigmoid_mul`

## 背景与功能说明

从 `prof-final-261228-C7htBZ` 稳态 4c Target Graph 拆解可见，当前模型大量基础算子处于未融合的 ATen 分段状态：
- **RMSNorm 未融合**：全模 73+ 处（GDN 30 层输出 norm + QSA 10 层 Q/K norm + indexer norm + final norm 等）拆为 `pow_tensor_scalar`（73 次）+ `mean_dim_reduce`（73 次）+ `foreach_add_scalar`（116 次）+ `rsqrt`（73 次）+ `convert_element_type`（230 次）+ `foreach_mul`（395 次），仅此一类就产生 **500+ 次**微核调用与多次 BF16↔FP32 往返。
- **Partial RoPE + Slice/Cat 碎片**：Qwen4 采用 `partial_rotary_factor = 0.25`（256 维中仅前 64 维做 interleaved mRoPE，后 192 维直通），当前拆成大量 `custom_slice_16bit`（**596 次**、`1.32 ms`）、`custom_reshape_offset_bf16`（151 次）、`custom_cat_tensorlist_bf16_pingpong`（72 次）。
- **门控输出与激活**：`silu`（82 次）+ `foreach_mul` + `sigmoid` 拆成独立 kernel。

## 期望 API 与函数签名

```python
# 1. 融合 RMSNorm（支持 2D [T, D] 及 3D [T, H, D]，D ∈ {128, 256, 2048}）
def qwen4_rmsnorm(
    x: torch.Tensor,              # [..., D], BF16
    weight: torch.Tensor,         # [D], BF16 (支持 1+weight 零中心变体 via weight_offset)
    eps: float,
    output: torch.Tensor,         # [..., D], BF16
    *,
    weight_offset: float = 0.0,   # Qwen4 Q/K norm 使用 (1 + w) 时传 1.0
) -> None:
    ...

# 2. 融合 QK-Norm + Partial Interleaved RoPE（单核原地/输出写回，消除 slice + cat）
def qwen4_qk_norm_partial_rope(
    q: torch.Tensor,              # [T, H_q, 256], BF16 (TP4: H_q=4)
    k: torch.Tensor,              # [T, H_kv, 256], BF16 (TP4: H_kv=1)
    q_norm_w: torch.Tensor,       # [256], BF16
    k_norm_w: torch.Tensor,       # [256], BF16
    cos_sin: torch.Tensor,        # [T, 64], BF16/FP32 (32 cos + 32 sin, rotary_dim=64)
    eps: float,
    q_out: torch.Tensor,          # [T, H_q, 256], BF16
    k_out: torch.Tensor,          # [T, H_kv, 256], BF16
    *,
    rotary_dim: int = 64,
    interleaved: bool = True,
) -> None:
    ...

# 3. 融合门控乘法（用于 GDN/QSA sigmoid output gate 与 shared expert silu*up）
def qwen4_gated_mul(
    gate: torch.Tensor,           # [T, D], BF16
    value: torch.Tensor,          # [T, D], BF16
    output: torch.Tensor,         # [T, D], BF16
    *,
    act: str = "sigmoid",         # "sigmoid" | "silu"
) -> None:
    ...
```

## 参数与返回值

所有输出由调用方预分配（或支持原地更新 `q`/`k`），支持 `T ∈ [1, 4096]`，函数返回 `None`。

## 功能语义

1. `qwen4_rmsnorm`：FP32 计算 `rms = rsqrt(mean(x^2, dim=-1) + eps)`，输出 `to_bf16(x_f32 * rms * (weight_f32 + weight_offset))`。
2. `qwen4_qk_norm_partial_rope`：对 `q`/`k` 全 256 维做 RMSNorm 后，仅对前 `rotary_dim=64` 维应用 interleaved（偶数/奇数配对）RoPE 旋转，后 `192` 维直接写出，单核完成避免 `slice`/`cat`。
3. `qwen4_gated_mul`：FP32 计算 `act(gate) * value` 后转 BF16 写出。

## 支持范围与约束

- BF16 输入输出，FP32 中间累加；`D ∈ {128, 256, 512, 1024, 2048}`；`T ∈ [1, 4096]`。
- 兼容 DLC 2×/4× 物理行填充（如 `D=128, dim0_padded=256`）；支持 eager 与 DLCGraph 重放；双 XYS 按 token 行切分。
- 全部保持 reference fallback，支持 `QWEN4_FUSION_MODE` 开关逐项独立控制。

## 精度要求

- 单算子输出与 FP32 reference 对比：逐元素 BF16 误差 `≤ 1 ULP`（RoPE 允许常规三角/BF16 舍入），零 NaN/Inf。

## 测试范围

- [x] `T ∈ {1, 4, 8, 12, 16, 64, 448, 2048, 4096}` × `D ∈ {128, 256, 512, 1024, 2048}`
- [x] `weight_offset ∈ {0.0, 1.0}`、interleaved vs half-split RoPE
- [x] Target Graph（16 tokens）与 Proposal Graph（4..15 tokens）捕获与 1,000 step 重放

## 验证环境与依赖版本

- 硬件：TYD 四卡（TP4+EP4）。模型：`/data/models/Qwen4-35B-A3B`（BF16）。
- vLLM：`main@d9af2e9ff...`；vllm-cl：`qingluo_feat_qwen4_261221@daa6867...`；DLC_Custom_Kernel：`qingluo_feat_qwen4_261221@ee16bbdf...`。

## 验收标准

- [ ] Target Graph 总 kernel launch 数由 **`3,708` 降至 `≤ 1,500`**（理想 `< 1,200`）
- [ ] Target Graph 中 `< 10 µs` 微算子累计耗时由 **`10.31 ms` 降至 `≤ 3.5 ms`**；Proposal Graph 微算子由 **`2.30 ms` 降至 `≤ 0.8 ms`**
- [ ] 64K 预填充杂项碎算子由 **`4.51 s` 降至 `≤ 2.0 s`**
- [ ] 单算子与整模 3 轮 A/B、M7 12 场景全部通过

## PyTorch native reference

```python
import torch
import torch.nn.functional as F


def qwen4_qk_norm_partial_rope_reference(
    q: torch.Tensor,          # [T, H_q, 256], BF16
    k: torch.Tensor,          # [T, H_kv, 256], BF16
    q_norm_w: torch.Tensor,   # [256], BF16
    k_norm_w: torch.Tensor,   # [256], BF16
    cos: torch.Tensor,        # [T, 32], FP32
    sin: torch.Tensor,        # [T, 32], FP32
    eps: float = 1e-6,
    rotary_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _apply(x, w):
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xn = xf * rms * w.float()
        rot, pass_through = xn[..., :rotary_dim], xn[..., rotary_dim:]
        even, odd = rot[..., 0::2], rot[..., 1::2]
        c, s = cos[:, None, :], sin[:, None, :]
        out_rot = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
        return torch.cat((out_rot, pass_through), dim=-1).to(x.dtype)

    return _apply(q, q_norm_w), _apply(k, k_norm_w)
```

## Reference、日志与附件

基线周期画像：`data/qwen4-integration/prof-final-261228-C7htBZ/klog/syn_3431617.ansi`（`bid=35581` 4c Target Graph 与 `bid=35602` Proposal Graph）。请附 launch 数量与 `<10 µs` 耗时前后对照表。
