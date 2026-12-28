# [Operator Request] Qwen4 HyperConnection 大块上限放宽、Col-major 投影与融合算子

## 需求类型

既有算子扩展与融合优化（新建 Issue，编号 `P1-06`，对应 `2026-12-28` 分阶段优化计划 Phase 3 Task 3.2）。

## 优先级

P1。2026-12-28 真机 `klog` 显示 HyperConnection（81 处/步）的综合开销已经**反超全部 40 层 MoE FFN**：
- **4c MTP3 解码**：`hc_norm/mix/inject`（`2.16 ms`）+ 3 组非 Col-major `F.linear`（`~6.0 ms`）合计 **`~8.1 ms`**（40 层 MoE 仅 `7.3 ms`）。
- **64K 预热预填充**：因 `HC_INJECT_LIMIT=256` / `HC_MIX_LIMIT=1024` 强制切块，产生 **30,886 次** HC 算子调用 + 2 万余次小矩阵乘与 `cat`，仅 `hc_*` 算子就占 **`6.97 s`（8.0%）**，连同投影合计 **`~9.0 s`**（40 层 MoE 仅 `3.50 s`）。
- **4c 2K 后缀 TTFT**：`hc_*` 占 **`0.97 s`（7.1%）**，含投影合计 **`~1.2 s`**。

## 算子名称

1. 放宽现有算子行数上限：`qwen4_hc::norm`、`qwen4_hc::mix`、`qwen4_hc::inject`（扩展至 `M ≤ 4096`）。
2. 新增融合算子（Phase 3.2 进阶）：
   - `torch.ops._C_dlc.qwen4_hc_mix_fused`（融合 `hc_norm` + `down_proj` + `silu/hc_count` + `up_proj` + `hc_mix`）
   - `torch.ops._C_dlc.qwen4_hc_inject_fused`（融合 `inject_proj` + `hc_inject`）

## 背景与功能说明

当前 `vllm_cl/qwen4/hyperconnection.py` 与 `csrc/qwen4_hc.cpp` 存在两大瓶颈：

1. **硬编码切块上限过小（预填充主瓶颈）**：
   - `HC_MIX_LIMIT = 1024`、`HC_INJECT_LIMIT = 256` 导致一个 4,096 token 的 prefill chunk 在每处 HC（全模 81 处）被切为 4 次 `mix`/`norm` 和 **16 次 `inject`**，不仅引发 **30,886 次**小核启动与 `torch.cat`，还把 `F.linear` 切碎为 256 行小矩阵乘。
2. **81 处 HC 的 3 个投影未走 Col-major 且未融合（解码主瓶颈）**：
   - 4c 解码（`T=16`）下：`input_mix_weight_down` (`[16, 8192]×[8192, 256]`) 81 次 `custom_matmul_bf16_rhsT_bw` 耗时 **`3.56 ms`**（`44 µs/次`）；`input_mix_weight_up` (`[16, 256]×[256, 20]`) 81 次 `custom_matmul_bf16_st_1_rhsT_bw` 耗时 **`1.72 ms`**（`21.3 µs/次`）；`block_inject_weight` (`[16, 8192]×[8192, 4]`) 80 次约 `0.7 ms`。
   - 对比模型内已走 Col-major 的 `custom_mm_ah_16_rhsT_bf16_col_major`（均值仅 **`10.5 µs/次`**），HC 投影存在 3×–4× 优化空间。
   - 注：第三批实验中曾尝试把预填充逐块 `F.linear` 合并为整批投影，模拟器观察到不同 `M` 的矩阵核存在数值差异；因此放宽上限后需在真机对 `M=1..4096` 做严格精度回归。

## 期望 API 与函数签名

```python
# 1. 现有 qwen4_hc::{norm, mix, inject} 保持签名不变，将 max_rows 从 256/1024 放宽至 4096。

# 2. 融合版（可选开启，不可用时回退现有分段路径）
def qwen4_hc_mix_fused(
    hyper_input: torch.Tensor,        # [T, 8192], BF16 (hc_count=4, hidden=2048)
    rms_weight: torch.Tensor,         # [2048] or [8192], BF16
    w_down: torch.Tensor,             # [256, 8192] (支持 Col-major 打包权重), BF16
    w_up: torch.Tensor,               # [20, 256], BF16
    rms_eps: float,
    hc_count: int,                    # 4
    output: torch.Tensor,             # [T, 2048], BF16
    normalized_out: torch.Tensor,     # [T, 8192], BF16 (供后续 inject 复用)
) -> None:
    ...

def qwen4_hc_inject_fused(
    hyper_input: torch.Tensor,        # [T, 8192], BF16
    normalized: torch.Tensor,         # [T, 8192], BF16
    block_output: torch.Tensor,       # [T, 2048], BF16
    w_inject: torch.Tensor,           # [4, 8192], BF16
    output: torch.Tensor,             # [T, 8192], BF16
) -> None:
    ...
```

## 参数与返回值

所有输入输出均为 128 字节对齐的连续 BF16 行切片（支持非零 `storage_offset`）。`w_down`/`w_up`/`w_inject` 在加载阶段可离线转为 Col-major 布局以适配高速小-M GEMM。

## 功能语义

与 `vllm.models.qwen4_exp.common.hyperconnection.GatedResidual` 及当前 `vllm_cl/qwen4/hyperconnection.py` 语义完全一致：
- `mix`：按每 `2048` 维分组 RMSNorm 得到 `normalized`，计算 `down = silu(normalized @ w_down^T / 4)`、`logits = down @ w_up^T`，再执行 `hc_mix(normalized, logits)` 输出 `[T, 2048]`。
- `inject`：计算 `logits = normalized @ w_inject^T`，执行 `hc_inject(hyper_input, block_output, logits)` 输出更新后的 `[T, 8192]`。

## 支持范围与约束

- `T ∈ [1, 4096]`（覆盖 decode `1..16` 与 prefill `64..4096`），`hc_count=4, hidden_size=2048, hc_lowrank=256`，BF16 输入输出，FP32 归约与激活。
- 支持 eager 与 DLCGraph 捕获重放；双 XYS 按 token 行均分（内部按 VMEM 容量自动 tiling，不把分块暴露给 Python 层）。
- 兼容既有 `vllm_cl_C` 扩展注册方式，不要求新建独立 `.so`。

## 精度要求

- `T ∈ {1, 4, 8, 12, 16, 256, 1024, 2048, 4096}` 输出与 `GatedResidual` reference 逐行对比，BF16 相对 L2 误差 `≤ 3e-3`，无 NaN/Inf；跨 `T` 值整模长上下文输出稳定无异常退化。

## 测试范围

- [x] `T ∈ {1, 4, 12, 16, 256, 1024, 2048, 4096}` 单算子对齐与双 XYS 均衡测试
- [x] 非零 `storage_offset`（128B 对齐行切片）测试
- [x] DLCGraph 4c MTP3 捕获与重放
- [x] 64K 预热与 3 轮 4c 共享前缀端到端真机回归

## 验证环境与依赖版本

- 硬件：TYD 四卡（TP4+EP4）。模型：`/data/models/Qwen4-35B-A3B`（BF16）。
- vLLM：`main@d9af2e9ff...`；vllm-cl：`qingluo_feat_qwen4_261221@daa6867...`；DLC_Custom_Kernel：`qingluo_feat_qwen4_261221@ee16bbdf...`。

## 验收标准

- [ ] `qwen4_hc::{norm, mix, inject}` 支持 `T ≤ 4096` 无外层 Python 切分，64K 预填充 HC 总耗时由 **`~9.0 s` 降至 `≤ 2.0 s`**（2K TTFT 由 `~1.2 s` 降至 `≤ 0.25 s`）
- [ ] 4c MTP3 解码中 81 处 HC（含 3 组投影）总耗时由 **`~8.1 ms` 降至 `≤ 3.0 ms`**
- [ ] 融合不可用时自动回退至现有分段路径，通过 3 轮真机 A/B 与 M7 12 场景回归

## PyTorch native reference

```python
import torch
import torch.nn.functional as F


def qwen4_hc_mix_fused_reference(
    hyper_input: torch.Tensor,  # [T, 8192], BF16
    rms_weight: torch.Tensor,   # [2048], BF16
    w_down: torch.Tensor,       # [256, 8192], BF16
    w_up: torch.Tensor,         # [20, 256], BF16
    rms_eps: float = 1e-6,
    hc_count: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = hyper_input.shape[0]
    x4 = hyper_input.view(T, hc_count, 2048).float()
    rms = torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    norm = (x4 * rms * rms_weight.float()).to(hyper_input.dtype).reshape(T, 8192)
    down = F.silu(F.linear(norm, w_down) / hc_count)
    logits = F.linear(down, w_up)  # [T, 20] -> mix weights per Qwen4 GatedResidual
    return logits, norm
```

## Reference、日志与附件

基线周期画像：`data/qwen4-integration/prof-final-261228-C7htBZ/klog/syn_3431617.ansi`；现有实现：`vllm-cl/vllm_cl/qwen4/hyperconnection.py`、`vllm-cl/csrc/qwen4_hc.cpp`。请附 `T=16` 与 `T=4096` 对比 profile 与精度误差报告。
