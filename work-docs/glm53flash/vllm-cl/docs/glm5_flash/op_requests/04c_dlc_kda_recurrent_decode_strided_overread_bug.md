<!-- 目标仓库 Issue Form：op_bug.yml（算子缺陷） -->
<!-- 生成日期：2026-11-30；来源：vllm-cl GLM-5.3-Flash MTP 并发损坏排查 -->
<!-- 关联：#04 04_dlc_kda_recurrent_decode.md（功能/精度已修复）、
     #04b 04b_dlc_kda_recurrent_decode_abi.md（允许父张量 view + (offset,pitch)）、
     work-docs/glm53flash/GLM-5.3-Flash_MTP_并发损坏_问题清单与复现指南_2026-11-28.md §7 -->
<!-- 需求类型：修复已有算子在 strided 操作数下的越界读取（不改计算语义、不改 ABI） -->

# [Operator Bug] dlc_kda_recurrent_decode：strided 操作数导致个别 head 输出 NaN（预取/物理地址折算路径）

## 一句话

04b 允许 q/k/v/raw_g 传父张量的 view（按 `(offset, pitch)` 寻址）。实测：q/k/v 为
非连续 view（token pitch ≠ `H*D`）时，本算子会在个别 head 输出 NaN，并把 NaN 写回
recurrent state；**同样的数据换成 contiguous 后完全正常**。

NaN 经输出与 state 扩散，最终表现为 MTP 并发输出损坏（HTTP 400 / acceptance 4.00）。
问题定位在 `plan_bf16_head_cache()` / `preload_qkv()` 的 strided 预取路径（256 元素块
取整 + `physical_bf16_index` 折算），具体是越界多读被误用还是 padding 折算错误，
需算子组用下面的 op 级复现确认。

## 影响

| 场景 | 结果 |
|---|---|
| GLM-5.3-Flash、MTP=3、单请求（C1） | 输出正常，**但传入的是同一类 strided view**；触发与父张量分配形态相关，属潜在风险 |
| MTP=3、C2 / C4 / C8（混批：spec 行 + prefill 行） | 2/2、1/4、2/8 请求返回 400（`Out of range float values`），其余输出乱码 |
| MTP=3、纯 spec 多请求（无混批） | 未单独验证；走同一 strided 路径，需补测 |
| no-MTP（plain decode 也走同一 strided view） | 实测正常 —— 说明触发依具体 storage 几何，而非“只要 strided 就坏” |

严重性：**静默数值错误**（NaN → 请求失败或乱码）；C1 目前正常不代表安全，
同一 strided 布局在混批下必现，任何 allocator/形状变化都可能让 C1 也暴露。

## 环境

- 硬件：TYD ×8，TP=8，驱动 `Driver Version_v26.0.1` / `Api_Version_26`
- 栈：release-glm53flash 系列（vllm `584465e709` 之前、vllm-cl `d0d5a4e` 前后均可复现）
- kernel：`DLC_Custom_Kernel` 当前 release 分支（`custom_dlc_kda_recurrent_decode`）
- 模式：eager / graph 均可复现；`--no-enable-prefix-caching` 不影响

## 最小复现（op 级，无需起服务）

```python
import math, torch
dev = torch.device("dlc:0"); torch.manual_seed(0)
H, D, S = 8, 128, 8

# 关键：q/k/v 是同一 parent 的 strided view，且 view 末尾贴住 storage 末尾
parent = (torch.randn(4, 3 * H * D).to(torch.bfloat16) * 0.1).to(dev)
q = parent[:, :H * D].reshape(1, 4, H, D)          # stride (12288, 3072, 128, 1)
k = parent[:, H * D:2 * H * D].reshape(1, 4, H, D)
v = parent[:, 2 * H * D:].reshape(1, 4, H, D)
print("q.stride", q.stride(), "contig", q.is_contiguous())   # 非连续

g     = (torch.randn(1, 4, H, D).to(torch.bfloat16) * 0.1).to(dev)
beta  = torch.randn(1, 4, H).to(torch.bfloat16).to(dev)
a_log = (torch.randn(H) * -0.05).float().to(dev)
g_bias= (torch.randn(H, D) * 0.1).float().to(dev)
state = (torch.randn(S, H, D, D) * 0.01).float().to(dev)
idx   = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev)
qsl   = torch.tensor([0, 4], dtype=torch.int32, device=dev)
acc   = torch.tensor([1], dtype=torch.int32, device=dev)

out = torch.dlc_kda_recurrent_decode(
    q, k, v, g, beta, a_log, g_bias, state, idx, qsl, acc,
    lower_bound=-5.0, scale=1 / math.sqrt(D))

print("nan:", int((~torch.isfinite(out)).sum()),          # 复现时 ≈ 1408~1920
      "state_nan:", int((~torch.isfinite(state)).sum()))  # 复现时 ≈ 18~25 万
```

把 q/k/v 换成 `.contiguous()`（同数据）后：`nan=0`、`state_nan=0`，
用 sentinel 预填 out 也确认所有元素都被写满。

### 复现矩阵（本机实测）

| q/k/v 布局 | pitch | out NaN | state NaN |
|---|---:|---:|---:|
| 同一 parent 的 view | 3072 | 1920 | 245760 |
| 同一 parent 的 view | 3336 | 1920 | 245760 |
| 同一 parent 的 view | 4096 | 1664 | 212992 |
| 独立 contiguous 张量 | — | **0** | **0** |

## 证据链（线上模型侧）

1. 在 `kda.py` 混批分支加一次性 dump（layer 0，TP0）：
   `qkv_spec`（conv 后）/`g1_spec`/`beta_spec`/`state pages` 全部有限；
   `state_pre_forward`（进入该层前 pages 0..8）有限；
   `core_attn_out_spec`（本算子返回）**bad=1024**，`core_attn_out_non_spec` 有限。
2. kernel 入参 stride dump：
   `conv_stride=(3072,1) view_stride=(12288,3072,128,1) contig=False`
   —— `_rearr()` 对 `qkv_spec.split(...)` 做 `reshape(1,-1,H,D)` 返回的是 view。
3. 修复前后（eager、无 prefix cache、MTP=3）：
   C2 `2/2 400 → 2/2 OK`，C4 `1/4 → 4/4`，C8 `2/8 → 8/8`，
   6,785-token prompt 输出正常，日志 `Out of range float values` 归零。

## 根因（定位到函数，具体分支待算子组确认）

`DLC_Custom_Kernel/dlc_kernels/attention/kda/dlc_kda_recurrent_decode.cpp`
（`plan_bf16_head_cache` / `preload_qkv`）：

```cpp
uint first = input->storage_offset + (uint)start * input->stride[2];
uint last  = input->storage_offset + (uint)(end - 1) * input->stride[2]
           + (uint)(H - 1) * input->stride[1] + width - 1;
uint first_block = physical_bf16_index(input, first) / 256;
uint end_block   = physical_bf16_index(input, last) / 256 + 1;
// HBM2VMem 按 256 元素块整块搬运：[first_block, end_block)
```

- view 合法（`check_operand` 通过），但最后一个元素落在 256 元素块的中间，
  `end_block` 取整后整块搬入 VMEM，**块尾越过 parent storage 末尾**；
- 结合 `physical_bf16_index()` 的 `dlc_dim0_padded` 折算，strided view（token
  pitch ≠ H*width）下 `first_block/words` 与 VMEM 内偏移可能不再对应，
  使实际使用的 lane 读到错误内容（而不只是多读几块）。

**实测边界**：同样数据换成 contiguous 后 0 NaN；因此问题在“strided 操作数 +
块取整/物理地址折算”这条路径上。具体是越界多读被误用、还是 padded 折算错误，
请算子组按上面的 op 级复现确认（两种修法都需要：clamp 跨度 + 校验折算）。

C1（纯 spec）传的也是同样的 strided view，但实测正常——说明触发与父张量的
分配形态有关（C1 的 conv 输出与混批的 parent 不同）。该“正常”并不可靠，
一旦分配形态变化就会暴露，建议按缺陷修复而不是依赖规避。

## 修复建议

1. **（必须）clamp 预取跨度到 storage 边界**：
   ```cpp
   const int64_t cap = storage->dlc_dim0_ * storage->dlc_dim1_;  // 元素数
   uint end_phys = min(physical_last + 1, (uint)cap);
   uint end_block = (end_phys + 255) / 256;
   ```
   或按“实际字节数”而不用 256 块取整搬运；最后一块可用 mask 写/读。
2. 增加断言：`first_block + words <= storage_elements`，越界直接报错而不是静默读。
3. 建议补一个 op 级回归（见下）。

## 临时规避（已在本机 vllm 工作区应用，尚未提交；kernel 修复后可删除）

`vllm/vllm/models/glm5next/common/kda.py::_rearr()`：

```python
def _rearr(x):
    view = x.reshape(1, -1, self.local_num_heads, self.head_dim)
    if not view.is_contiguous():
        view = view.contiguous()
    return view
```

代价：每层每 spec step 一次 `[1,4,8,128]` bf16 拷贝（≈8 KB），34 层 ≈272 KB/step。

## 验收标准

1. 上面的 op 级复现（pitch 3072 / 3336 / 4096 三种 view）输出与 state 全部有限，
   且与 contiguous 版本逐元素一致（bf16 容差内）。
2. GLM-5.3-Flash、MTP=3、C2/C4/C8 并发请求全部 200，输出无乱码；
   服务日志无 `Out of range float values`。
3. 建议同时覆盖：`num_accepted_tokens` ∈ {1, 4}、`state_indices` 为 `[B,4]`
   与 `[B*(4)]` 两种形态。

## 附件

- 复现脚本：本文件“最小复现”段（自包含）
- 现场 dump/对照：`work-docs/glm53flash/GLM-5.3-Flash_MTP_并发损坏_问题清单与复现指南_2026-11-28.md` §7
- 相关源码：
  - `DLC_Custom_Kernel/dlc_kernels/attention/kda/dlc_kda_recurrent_decode.cpp`（`plan_bf16_head_cache` / `preload_qkv` / `main`）
  - `vllm/vllm/models/glm5next/common/kda.py`（`_rearr`、混批 spec 分支）
  - `vllm-cl/vllm_cl/patch/patch_kda.py`（`_recurrent_decode_op` 参数检查）
