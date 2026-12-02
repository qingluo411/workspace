# GLM-5.3-Flash MTP vs no-MTP Kernel-log 对比

日期：2026-11-23  
范围：`vllm-cl`、`DLC_Custom_Kernel`、GLM-5.3-Flash  
负载：单请求 239 prompt / 128 output，C1，greedy，短上下文  
关联：`GLM-5.3-Flash_代表性负载Profile与Host优化_2026-11-22.md`  
当日总结：`GLM-5.3-Flash_2026-11-23工作总结与后续优化计划.md`

## 0. 结论先行

同一负载、同一服务配置下，只切换 `num_speculative_tokens=2` 与关闭 MTP：

| 指标 | MTP=2 | no-MTP | 变化 |
|---|---:|---:|---:|
| decode target step 数 | 49 | 126 | — |
| 每个 target step 的 forward 数 | 3 | 1 | +2 |
| device kernel 时间 | **68.32 ms/step** | **37.74 ms/step** | **+30.58 ms（1.81×）** |
| 每 step 产出 token | 2.61 | 1.00 | — |
| 每产出 token 的 device 时间 | **26.15 ms/token** | **37.74 ms/token** | **−30.7%** |
| host 侧 step 墙钟 | 92.61 ms | 42.45 ms | +50.16 ms |
| host 侧非 kernel 空隙 | 24.29 ms | 4.71 ms | +19.58 ms |

结论：

1. MTP 的 device 总工作量并没有“白做”：以实际接受长度 2.61 计，**每 token 的
   device 时间反而低 30.7%**；问题在于每个 target step 的延迟从 37.7 ms 涨到 68.3 ms，
   首 token 的 ITL 变差。
2. step 增量主要来自两块：
   - target verify 一次验 3 个 token，部分算子随 token 数**超线性**变慢；
   - MTP head/draft 侧固定增加约 **14.5 ms/step**（draft head 6.58 + staging 7.91）。
3. 算子增量排序：`mhc_pre` +7.17、W4A16 MoE +4.58、drafter BF16 MoE +4.16、
   `kda_recurrent_decode` +3.86、`reshape_offset*` +3.65、allreduce +2.31 ms/step。
4. host profile 里 49.4 ms/step 的 `aten::argmax` **不是 argmax 算得慢**：
   kernel-log 中 argmax kernel 只有 0.08 ms/step。这 49 ms 是 int32 输入走 CPU
   fallback 时的 D2H + 等 target verify 队列排空的等待，详见第 7 节。

## 1. 采集方法与口径

### 1.1 服务配置

两轮完全一致：

```text
model              = /data/models/GLM-5.3-Flash-Mix
TP                 = 8
max_model_len      = 1048576
max_num_seqs       = 1
max_num_batched_tokens = 4096
gpu_memory_utilization = 0.95
block_size         = 256
mamba_cache_mode   = align
prefix-cache       = on
async-scheduling   = off
cudagraph_mode     = FULL_DECODE_ONLY
kernel-log         = on（8 rank，分析 rank0/TP0）
```

- MTP：`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`
- no-MTP：不传 `--speculative-config`

请求：prompt 239 token，output 128 token，`temperature=0`。

### 1.2 Kernel-log 拆分

```bash
python /root/workspace/helper/tool.py \
  <rank0.ansi> --split-forward --summary-top 10
```

拆分边界为 `custom_embedding_dense`。MTP 的一个 target step 被拆成 3 个 forward：

```text
A: 1888 events    target verify（3 token）
B:  148 events    MTP head / draft 采样（BF16 MoE，M=3）
C:  883 events    draft 状态、slot/index staging（BF16 MoE，M=1）
```

因此 MTP 的 `round` 不等于 target step。本文按“事件数 ≥ 1200 的 forward 作为
target step 起点”归并，并丢弃最后一个被日志窗口截断的 step，得到 49 个完整
target step（`round_0015..0161`）；no-MTP 取 `round_0006..0131` 共 126 个
decode step（`round_0132` 只有 1566 events，截断丢弃）。

### 1.3 口径注意事项

- Kernel-log 只统计 **device kernel cycles**，不含 host 发射间隙、D2H 等待和 Python 时间。
- 开启 kernel-log 后绝对耗时被显著放大（MTP 请求 10.52 s、no-MTP 12.53 s），
  **只用于相对比较，不作为发布性能**。
- 本轮是短上下文（239 + 128）。KPool、sparse MLA 的绝对值很小；长上下文下
  MTP 的 3-token verify 会把这些算子放大，结论需按第 8 节的方式外推。
- MTP 平均接受长度来自服务日志：2.47–2.71；49 step / 128 token 折算为 **2.61 token/step**。
- 本轮 `async-scheduling=off`。此前开启 async-scheduling 的 MTP 轮次观测到
  ITL 123.62 ms，与本轮 92.6 ms/step 不是同一指标/配置，本文只用本轮数据做
  算子增量定位。

## 2. 总量对比

| 指标 | MTP=2 | no-MTP | 变化 |
|---|---:|---:|---:|
| decode step 数 | 49 | 126 | — |
| forward/step | 3 | 1 | +2 |
| kernel events/step | 2,922 | 2,080 | +842（+40%） |
| device kernel ms/step | 68.32 | 37.74 | +30.58（1.81×） |
| 产出 token/step | 2.61 | 1.00 | — |
| device ms/token | 26.15 | 37.74 | −11.59（−30.7%） |
| host step 墙钟 | 92.61 | 42.45 | +50.16 |
| host 空隙/step | 24.29 | 4.71 | +19.58 |

“host 空隙”= host step 墙钟 − device kernel 时间，包含 kernel 发射、Python
bookkeeping、D2H 等待中无法与 device 重叠的部分。

注意：host 墙钟（92.61 / 42.45 ms）来自 host profile 轮次，device kernel 时间
（68.32 / 37.74 ms）来自 kernel-log 轮次；两轮负载和服务配置相同，但不是同一次
采集，因此 host 空隙是量级估算，不是严格配对差值。

## 3. MTP step 的三段结构

| 段 | 内容 | events | kernels/step | ms/step | 前三大算子 |
|---|---|---:|---:|---:|---|
| A | target verify（3 token） | 1,888 | 1,889 | **53.83** | allreduce 12.23、W4A16 MoE 10.08、`mhc_pre` 9.79 |
| B | MTP head / draft 采样 | 148 | 148 | **6.58** | allreduce 2.83、BF16 MoE 2.17、`matmul_bf16_rhsT` 0.42 |
| C | draft 状态与 slot/index staging | 883 | 884 | **7.91** | `reshape_offset` 2.68、BF16 MoE 1.99、`reshape_offset_f32` 0.65 |

要点：

- A 段占 step 的 79%，是 target 主干；B+C 合计 14.49 ms/step，占 21%。
- C 段只有约 1 层 drafter，却产生 884 次 kernel 发射；其中 **layout（3.33 ms）
  + index/slot（约 1.3 ms）** 占了 58%，BF16 MoE 只有 1.99 ms。
- B/C 两段都是 `custom_embedding_dense` 边界切出来的；B 的 MoE 输入是
  `[4096, 3]`，C 的 MoE 输入是 `[4096, 1]`，分别对应 3 个 verify 位置和单 token
  draft 推进。

## 4. 算子族增量表

按 kernel 家族合并（`reshape_offset*`、`sparse_attention*` 等均合并），
单位为 **ms/target-step**：

| 算子族 | MTP | no-MTP | 增量 | 占总增量 | MTP 次数/step | no-MTP 次数/step |
|---|---:|---:|---:|---:|---:|---:|
| `mhc_pre` | 9.789 | 2.619 | **+7.170** | 23.4% | 90 | 90 |
| `fused_moe_w4a16` | 10.083 | 5.502 | **+4.582** | 15.0% | 42 | 42 |
| `fused_moe_bf16`（drafter） | 4.155 | 0 | **+4.155** | 13.6% | 2 | 0 |
| `kda_recurrent_decode` | 4.912 | 1.053 | **+3.859** | 12.6% | 34 | 34 |
| `reshape_offset*` | 5.629 | 1.979 | **+3.650** | 11.9% | 808.0 | 424.0 |
| allreduce | 15.180 | 12.868 | +2.311 | 7.6% | 97 | 91 |
| `matmul_bf16_rhsT_bw` | 1.102 | 0.275 | +0.827 | 2.7% | 5 | 1 |
| `index_tensor_out*` | 0.641 | 0.005 | +0.637 | 2.1% | 84 | 1 |
| `sparse_attention*` | 1.181 | 0.623 | +0.557 | 1.8% | 13 | 11 |
| `kpool_select_topk` | 1.060 | 0.507 | +0.552 | 1.8% | 12 | 11 |
| `mm_ah_8_rhsT` | 5.782 | 5.451 | +0.332 | 1.1% | 293 | 281 |
| `mhc_post` | 2.050 | 1.742 | +0.308 | 1.0% | 90 | 90 |
| `slice_16bit` | 0.297 | 0 | +0.297 | 1.0% | 126 | 0 |
| `foreach_add*` | 0.569 | 0.347 | +0.222 | 0.7% | 205 | 115 |
| `permute*` | 0.190 | 0 | +0.190 | 0.6% | 49 | 0 |
| `kda_causal_conv*` | 0.378 | 0.204 | +0.174 | 0.6% | 34 | 34 |
| `convert_element_type*` | 0.804 | 0.646 | +0.158 | 0.5% | 238 | 198 |
| `argmax*` | 0.123 | 0.034 | +0.089 | 0.3% | 4 | 1 |
| 其余 | — | — | +0.51 | 1.7% | — | — |
| **合计** | **68.32** | **37.74** | **+30.58** | 100% | — | — |

完整表可由 `work-docs/glm53flash/tools/compare_mtp_klog.py` 重算。

## 5. 为什么 target verify 会变慢：按单次 launch 看

A 段每个算子只比 no-MTP 多处理 2 个 token（3 vs 1），但部分算子明显超线性：

| Kernel | MTP µs/launch | no-MTP µs/launch | 倍率 | 次数/step |
|---|---:|---:|---:|---:|
| `custom_mhc_pre` | 108.8 | 29.1 | **3.74×** | 90 |
| `custom_dlc_kda_recurrent_decode` | 144.5 | 31.0 | **4.67×** | 34 |
| `custom_vllm_kpool_select_topk` | 88.3 | 46.1 | **1.91×** | 11 |
| W4A16 MoE decode | 240.1 | 131.0 | 1.83× | 42 |
| sparse attention（target） | 93.7 | 56.6 | 1.66× | 11 |
| `mhc_post` | 22.8 | 19.4 | 1.18× | 90 |
| `mm_ah_8_rhsT` | 19.7 | 19.4 | 1.01× | 281 |
| `matmul_t_pingpong` | 34.0 | 33.6 | 1.01× | 42 |
| `concat_and_cache_mla` | 8.5 | 8.4 | 1.02× | 11 |
| allreduce | 134.4 | 141.4 | 0.95× | 91 |

解读：

- `kda_recurrent_decode` 每层 3 个 token 必须顺序推进状态，实测 4.67× 而不是 3×，
  说明每个 token 都重复做了状态 load/store 或固定开销，是最值得做的算子优化。
- `mhc_pre` 输入从 `[4096,4,1]` 变成 `[4096,4,3]`（M=4→12），时间 3.74×，
  同样是固定循环/向量化不足导致的超线性。
- `kpool_select_topk` 在 239 token 上下文就有 1.91×；长上下文下 KPool 本身是
  主热点，这个倍率会直接放大到几十毫秒级，必须和长上下文优化一起看。
- MoE 和 sparse attention 的倍率低于 3×，属于正常的 M=3 扩展；allreduce 几乎不变，
  增量主要来自次数（+6 次/step）。

## 6. MTP head / draft 侧的固定成本

B+C 合计 14.49 ms/step，拆开看：

| 段 | 主要成本 | ms/step |
|---|---|---:|
| B | allreduce（3 次） | 2.83 |
| B | BF16 MoE（M=3） | 2.17 |
| B | 其他 matmul/reshape | 1.58 |
| C | `reshape_offset*`（323 次 launch） | 3.33 |
| C | BF16 MoE（M=1） | 1.99 |
| C | `index_tensor_out`（73 次） | 0.57 |
| C | `compute_slot_mapping`（36 次） | 0.26 |
| C | `foreach_add*`（145 次） | 0.34 |
| C | gather / 其他 | 0.42 |

结论：drafter 的算力成本只有约 2 ms，**主要成本是 layout 物化和 index/slot
bookkeeping**。这和 `reshape_offset*` 全 step 增量 3.65 ms 对得上：其中约 3.33 ms
来自 C 段。

## 7. 与 host profile 的对照：49 ms 的 argmax 到底是什么

Host profile（同样 20 个 step）关键数字：

| Host op | MTP ms/step | no-MTP ms/step | 差值 |
|---|---:|---:|---:|
| `aten::copy_` | 91.86 | 39.75 | +52.11 |
| `aten::to` | 76.15 | 3.37 | +72.78 |
| `dlcStreamSynchronize` | 72.41 | 33.64 | +38.77 |
| `aten::argmax` | **49.44** | 0.029 | +49.41 |
| `aten::index` | 26.58 | 0.063 | +26.52 |
| `aten::item` | 8.95 | 0.24 | +8.71 |
| `aten::custom_index_tensor_out` | 9.64 | 0.026 | +9.61 |
| `aten::custom_reshape_offset` | 4.18 | 0.90 | +3.28 |
| `aten::custom_copy_stride_general` | 8.29 | 4.02 | +4.27 |
| `aten::sum` | 3.94 | 0.76 | +3.18 |

注意这些 host op 大量嵌套（`copy_` 在 `to` 内，`to` 在 `argmax` 内），不能相加。

### 7.1 argmax 的调用链

MTP 每 step 有 4 次 `aten::argmax`，其中 1 次持续 40–68 ms，另外 3 次只有 10–20 µs。
大 argmax 的调用树是：

```text
aten::argmax                              54.2 ms
  aten::to                                54.0 ms
    aten::_to_copy                        54.0 ms
      aten::copy_                         54.0 ms   ← 同步 D2H，等待 target verify 排空
  aten::argmax                             0.01 ms  ← 真正的 argmax kernel
```

对应代码：

- `vllm-cl/vllm_cl/worker/dlc_model_runner.py:1674`
  `(...).int().argmax(-1)`，输入是 **int32**；
- `pytorch/aten/src/ATen/native/dlc/Ops.cpp:424-443`
  的 `custom_argmax_fp32_int64` 只支持 fp32/bf16；int32 会走
  `custom_argmax_fp32_int64_cpu()`，即 `self.to(kCPU)` + CPU argmax；
- `DLC_CHECK_RESULT` 的 profiler Guard 名字仍是
  `aten::custom_argmax_fp32_int64`，所以这段 D2H/等待被记到了“argmax”头上。

Kernel-log 侧：

- `custom_argmax_fp32_int64`：0.080 ms/step（2 次）
- `custom_argmax_bf16_int64`：0.043 ms/step（2 次）
- 没有 int32 kernel —— 因为 int32 根本不 launch kernel，直接走 CPU fallback。

### 7.2 正确的解读

- 49 ms 不是 argmax 计算，而是**第一次 host 读取 device 结果时，等待 target verify
  队列排空**的时间；它和 A 段的 53.83 ms 基本重合。
- no-MTP 同样需要等 target 前向完成，只是它的第一个 D2H 在 sampler 路径上，
  `dlcStreamSynchronize` 33.6 ms/step 已经包含这笔等待，所以 argmax 本身只有 0.03 ms。
- 因此不能把 host profile 的 argmax 49 ms 和 kernel-log 的 argmax 0.08 ms 相加，
  也不能据此认为“argmax kernel 很慢”。两者是同一笔 device 等待的不同记账位置。
- 可做的小优化：把 `int32` 改成 fp32/bf16 再 argmax，避免整张量 CPU fallback；
  但真正的墙钟等待仍然存在，收益主要是去掉误导性的 profile 记账和一次多余 D2H。

## 8. 如何外推到长上下文

本轮上下文只有 239 token，KPool/sparse MLA 的绝对值很小。外推时按以下原则：

1. **target verify 的 3-token 放大是乘性的**：长上下文下 KPool 88 µs/launch
   会随上下文增长，3-token verify 的 1.91× 会直接叠在长上下文 KPool 成本上。
2. **drafter 也会走 KPool/sparse MLA**：B/C 段现在是 14.5 ms/step 的固定成本；
   长上下文下 drafter 的 attention/index 部分会上升，需要用长上下文 kernel-log
   重新采一轮，不能直接复用本轮的 14.5 ms。
3. **per-token 优势取决于接受长度**：按本轮 37.74 ms/no-MTP step 计算，
   MTP 的盈亏平衡点是 **68.32 / 37.74 = 1.81 token/step**。当前 2.61，
   余量约 0.80 token；如果长上下文使接受长度掉到 1.8 以下，MTP 的每 token
   device 成本就会超过 no-MTP。

## 9. 优化优先级

### P0：target verify 的超线性算子

1. **KDA recurrent decode 多 token 融合**
   - 现状：3 token 4.67×，单次 144.5 µs；
   - 方向：一次 kernel 内顺序推进 3 个 token，状态常驻寄存器/SMEM，
     避免每 token 重复 gather/scatter state；
   - 预期：倍率从 4.67× 降到 1.3–1.6×，节省约 2.5–3.5 ms/step。

2. **`mhc_pre` M=12  specialization**
   - 现状：3.74×，单次 108.8 µs；
   - 方向：按 M=4/8/12 分桶，或把 24 expert 的固定循环改为向量化；
   - 预期：节省 4–5 ms/step。

3. **KPool select_topk 多 token 路径**
   - 现状：1.91×，短上下文 88.3 µs/launch；
   - 方向：与长上下文 KPool 优化合并做，一次处理 3 个 query 的 top-k；
   - 预期：短上下文节省 0.5 ms/step，长上下文收益按上下文长度放大。

### P1：drafter 的 layout / index 固定成本

4. **消除 C 段 `reshape_offset*`**
   - 现状：323 次 launch、3.33 ms/step；
   - 方向：drafter 输入/输出统一 `[tokens, hidden]` 布局，持久 buffer，
     避免每层转置/stride 物化；这是当前 drafter 最大单项。

5. **合并 C 段 index/slot bookkeeping**
   - 现状：`index_tensor_out` 73 次、`compute_slot_mapping` 36 次、
     `foreach_add` 145 次，合计约 1.3 ms/step；
   - 方向：复用 `_dlc_*_buffer`，把逐 token Python 索引改为一次批量 index。

### P1：host 侧 metadata 与验收路径

6. **减少 `aten::index` / `aten::item`**
   - 现状：146 次 index、431 次 item/step，host 时间 26.6 + 8.9 ms/step；
     相邻序列是逐层 slice/copy + 36 次 `dlc_compute_slot_mapping_`，与 12.5 节
     已定位的 `gdn_attn.build()` block-table gather 一致；
   - 方向：减少逐层重复构建（按 KV group 预构建一次并共享，注意生命周期），
     或把 metadata 构建移到调度侧；此前的 block-table cache 无明显收益，
     下一步需要 `with_stack` profile 确认 146 次 index 的精确调用点；
   - 预期：host 空隙从 24.3 ms/step 降到 10 ms 量级。

7. **int32 argmax fallback**
   - 现状：每 step 一次 40–68 ms 的 D2H 等待被记到 argmax；
   - 方向：`_update_states_after_model_execute` 改用 fp32/bf16 argmax，
     或扩展 argmax kernel 支持 int32；
   - 预期：去掉多余 fallback D2H，profile 记账归位；墙钟收益取决于能否把
     这次同步延后到真正需要 accepted count 的位置。

### P2：其他

8. **allreduce 次数**：MTP 97 次/step vs no-MTP 91 次，单次时间几乎相同；
   评估 draft/verify 能否共享一次 allreduce。
9. **sparse attention 模板选择**：MTP target 走
   `..._n1048576`（93.7 µs），no-MTP 走 `..._n1048576_s4096`（56.6 µs）。
   需要确认 `_s4096` 是否只是模板名差异，能否让 M=3 verify 也走更快的模板。

## 10. 证据文件

Kernel-log：

```text
/root/workspace/log/klog_mtp_compare_20261123/mtp/
  mtp_3773417.ansi
  mtp_3773417_kernels.txt
  mtp_3773417_forwards/
    summary.txt
    comparison.csv
    round_0001_kernels.txt ... round_0164_kernels.txt

/root/workspace/log/klog_mtp_compare_20261123/nomtp/
  nomtp_3783961.ansi
  nomtp_3783961_kernels.txt
  nomtp_3783961_forwards/
    summary.txt
    comparison.csv
    round_0001_kernels.txt ... round_0132_kernels.txt
```

Host profile：

```text
/root/workspace/log/mtp_profile_compare_20261123/mtp/
/root/workspace/log/mtp_profile_compare_20261123/nomtp/
```

服务日志：

```text
/root/workspace/log/klog_mtp_compare_20261123/mtp_service.log
/root/workspace/log/klog_mtp_compare_20261123/nomtp_service.log
/root/workspace/log/mtp_profile_compare_20261123/mtp_service.log
/root/workspace/log/mtp_profile_compare_20261123/nomtp_service.log
```

复算脚本：

```bash
python /root/workspace/work-docs/glm53flash/tools/compare_mtp_klog.py \
  --mtp-dir /root/workspace/log/klog_mtp_compare_20261123/mtp/mtp_3773417_forwards \
  --nomtp-dir /root/workspace/log/klog_mtp_compare_20261123/nomtp/nomtp_3783961_forwards
```

脚本输出包含：总量、三段结构、算子族增量表。

## 11. 附：关键数字速查

```text
MTP 三步结构：      53.83 + 6.58 + 7.91 = 68.32 ms/step
no-MTP 单步：       37.74 ms/step
step 增量：         +30.58 ms（1.81×）
token 增量：        2.61 token/step → 26.15 ms/token（−30.7%）
盈亏平衡：          68.32 / 37.74 = 1.81 token/step
drafter 固定成本：  14.49 ms/step（B+C），其中 layout+index 约 4.6 ms
host 空隙：         24.35 ms/step（no-MTP 4.69）
argmax：            host 49.44 ms/step vs kernel 0.08 ms/step（int32 fallback D2H）
```
