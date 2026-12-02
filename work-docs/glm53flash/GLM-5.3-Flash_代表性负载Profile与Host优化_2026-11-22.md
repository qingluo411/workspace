# GLM-5.3-Flash 代表性负载 Profile 与 Host 优化

日期：2026-11-22  
范围：`vllm`、`pytorch`、`DLC_Custom_Kernel`、GLM-5.3-Flash  
目标负载：A 冷 64K prefill、B 90% prefix 命中 64K

## 1. 代表性负载

| 负载 | Prefix | Suffix | 总输入 | Output | 请求/并发 |
|---|---:|---:|---:|---:|---:|
| A 冷 prefill | 0 | 64K | 64K | 32 | 1 / C1 |
| B 热 prefix | 57.6K（90%） | 6.4K | 64K | 32 | 1 / C1 |

配置：`MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3`。

## 2. 基线结果

| 负载 | TTFT | TPOT | E2E |
|---|---:|---:|---:|
| A 冷 64K | 190.47 s | 78.89 ms | 192.91 s |
| B 90% 命中 | 22.53 s | 80.04 ms | 25.01 s |

## 3. Kernel-log 热点

### 3.1 A 冷 64K prefill

| Kernel | cycles 占比 | 次数 | 累计时间 |
|---|---:|---:|---:|
| `custom_vllm_kpool_select_topk` | 29.06% | 192 | 55.07 s |
| `custom_dlc_kda_chunk_prefill` | 25.79% | 544 | 48.87 s |
| `custom_mhc_pre` | 14.75% | 1440 | 27.95 s |
| sparse attention `h8/topk2176/n1048576` | 9.54% | 192 | 18.09 s |
| W4A16 MoE prefill | 7.17% | 672 | 13.58 s |
| `custom_sync_all_machine` | 4.41% | 1600 | 8.36 s |
| `custom_mhc_post` | 3.39% | 1440 | 6.42 s |

### 3.2 B 90% prefix 命中 prefill

| Kernel | cycles 占比 | 次数 | 累计时间 |
|---|---:|---:|---:|
| `custom_vllm_kpool_select_topk` | 34.56% | 24 | 7.80 s |
| `custom_dlc_kda_chunk_prefill` | 22.54% | 68 | 5.09 s |
| `custom_mhc_pre` | 12.92% | 180 | 2.92 s |
| sparse attention | 10.72% | 24 | 2.42 s |
| W4A16 MoE prefill | 6.49% | 84 | 1.47 s |
| `custom_mhc_post` | 2.97% | 180 | 0.67 s |

结论：

- prefix cache 已将 KDA chunk prefill 从 A 的 48.87 s 降到 B 的 5.09 s，接近
  suffix token 比例；
- KPool 从 55.07 s 降到 7.80 s，但占比反而升到 34.56%，说明每次 top-k 仍受到
  完整上下文长度影响；
- 长上下文 prefill 的首要算子优化对象是 KPool，其次是 KDA chunk prefill。

### 3.3 Decode

A/B decode 热点基本一致：

| Kernel | A decode | B decode |
|---|---:|---:|
| ordered allreduce | 17.67% | 18.29% |
| W4A16 MoE decode | 13.24% | 13.15% |
| `custom_mhc_pre` | 13.15% | 13.08% |
| `custom_vllm_kpool_select_topk` | 10.49% | 10.44% |
| grouped-matmul | 7.76% | 7.71% |
| `custom_dlc_kda_recurrent_decode` | 6.61% | 6.57% |
| `reshape_offset*` 合计 | 8.94% | 8.85% |

Decode 的 reshape/staging 类 kernel 约占 **8.9%**，主要来自 KDA gate/mHC 路径的
layout 物化，后续应继续消除。

## 4. Host profile

优化前 rank0 主要 host 操作：

| Host op | A | B |
|---|---:|---:|
| `aten::copy_` | 183.66 s | 23.00 s |
| `aten::to` / `_to_copy` | 178.80 s | 22.42 s |
| `aten::index` | 156.52 s | 18.94 s |
| `aten::item` / `_local_scalar_dense` | 155.88 s | 18.73 s |
| `aten::nonzero` | 155.77 s | 18.51 s |

栈追踪定位到 KDA prefill checkpoint：

- `kda.py::_forward` 对 `checkpoint_indices` / checkpoint staging 使用布尔 mask；
- 布尔索引触发 `nonzero -> index -> item -> to -> copy_` 同步链；
- 34 个 KDA 层在同一 step 重复构造完全相同的 checkpoint metadata 和 valid 索引。

## 5. 已实施 Host 优化

### 5.1 Checkpoint metadata 按 step 共享

- `MambaPrefillCheckpointBuilder` 在 `CommonAttentionMetadata` 上缓存 prefill
  checkpoint metadata；
- 所有 KDA 层复用同一份 checkpoint offsets/state indices。

### 5.2 GDN prefill metadata 按 step 共享

- `GDNAttentionMetadataBuilder.build()` 在 prefill step 上缓存完整 GDN metadata；
- decode/graph 路径不缓存，避免影响 builder 私有的 persistent graph buffer。

### 5.3 checkpoint valid 索引预计算

- checkpoint builder 在 CPU 侧直接计算有效 checkpoint 行；
- 通过一次 H2D 传入 `valid_indices`；
- KDA 不再每层执行 `checkpoint_indices[bool_mask]`；
- staging 选择改为整数 `index_select`。

### 5.4 KPool speculative mapping 按 step 缓存

- `KPoolSpeculativeStep.record()` 原先每个 KPool 层都执行
  `pool_slot_mapping.detach().cpu().tolist()` 和 `tail_block_table[:,0]...tolist()`；
- 这些映射在同一 step 内跨层共享，现按 tensor identity 在 step 内缓存；
- 避免重复 D2H 同步，不改变 snapshot/replay 语义。

### 5.5 KPool replay CPU metadata 惰性读取

- `query_start_loc/seq_lens` 的精确 D2H 从 `record()` forward 热路径移到
  `finish() -> _requires_rollback()`；
- 只有发生 rejection、确实需要 KPool replay 时才同步读取；
- 所有 draft 全接受时不再产生该 D2H。

### 5.6 Prefill step 跳过 KPool speculative transaction

- `capture_kpool_speculative_step()` 先判断本 step 是否存在 spec-decode row；
- 如果全是普通 prefill row，`KPoolSpeculativeStep.has_spec_decode_rows=False`；
- `record()` 直接返回，不再做 snapshot/mapping D2H；
- `finish_kpool_speculative_v1()` 因 `calls` 为空，也不执行 accepted-token `.tolist()`。

## 6. 优化结果

| 负载 | TTFT before | TTFT after | 变化 | TPOT before | TPOT after |
|---|---:|---:|---:|---:|---:|
| A 冷 64K | 190.47 s | **184.32 s** | -3.23% | 78.89 ms | **64.22 ms** |
| B 90% 命中 | 22.53 s | **20.96 s** | -6.97% | 80.04 ms | **64.81 ms** |

Host trace 对比（B）：

| Host op | before | after | 变化 |
|---|---:|---:|---:|
| `aten::index` | 18.94 s | **0.43 s** | -97.7% |
| `aten::item` | 18.73 s | **0.23 s** | -98.8% |
| `aten::nonzero` | 18.51 s | **0.018 s** | -99.9% |

结论：checkpoint 路径的布尔 mask/同步链已经基本消除。A/B 墙钟收益约 2.6%–3.2%，
说明当前长 prefill 的主体仍是设备算子而非 host metadata。

第二轮 KPool mapping 缓存后，B TTFT 从 `21.94 s` 进一步降到 `21.73 s`，
E2E 从 `23.88 s` 降到 `23.70 s`。

第三轮 replay CPU metadata 惰性读取后，B TTFT 进一步降到 `21.66 s`，
E2E 降到 `23.63 s`，且 rejection 回滚路径正常。

第四轮 prefill 跳过 KPool speculative transaction 后，B TTFT 进一步降到
`20.96 s`，E2E 降到 `22.97 s`。prefill 阶段不再进入 KPool snapshot/replay。

## 7. 剩余问题

1. KPool 仍是 A/B prefill 的第一热点，且占比随上下文增长；应作为 P0 算子优化。
2. KDA chunk prefill 是第二热点，建议作为 P1 与算子组评估分块 recurrence、DMA 和
   checkpoint 写回的融合。
3. decode 仍有约 8.9% 的 `reshape_offset*`，需要继续定位并消除 layout 物化。
4. host trace 中仍有约 22 s 的 `to/copy_` 累计时间。带栈 trace 已定位到
   `kpool_speculative.py::record()`；单次精确 D2H 约 1.1 s。
   `pool_slot_mapping` / `tail_block_table` 的重复 D2H 已通过 step 缓存消除，
   `query_start_loc/seq_lens` D2H 已从 forward 热路径移到 rejection replay 路径。
   后续仍可把 scheduler 侧精确 CPU seq_lens 直接传入 KPool replay，彻底消除回滚时
   的 D2H。

### 7.1 Decode reshape-offset 形状分布

对 A decode 的 `reshape_offset*` 做 shape 聚合后，头部主要是小 metadata，而不是大张量：

| 形状 / dtype / offset | 次数 | 占比 |
|---|---:|---:|
| `[7] INT32 offset=0` | 3386 | 4.51% |
| `[1] INT32 offset=1` | 1051 | 1.81% |
| `[1] BOOL offset=0` | 510 | 0.80% |
| `[3] INT64 offset=0` | 709 | 0.50% |
| `[1] INT32 offset=0` | 1207 | 0.42% |
| 其余 1–8 元素 metadata | — | 约 1% |

因此这部分主要不是带宽成本，而是小 tensor launch + 通用 strided copy 的固定开销。
后续优化方向应优先把 step 级 metadata 一次性整理成 contiguous、offset=0 的缓冲区，
避免每个小 metadata 单独触发 `reshape_offset`。

## 8. 证据文件

- A host trace：`/root/workspace/log/host_profile_20261122/`
- B host trace：`/root/workspace/log/host_profile_20261122/`
- B 带栈 trace：`/root/workspace/log/host_profile_B_stack_20261122/`
- Kernel log：`/root/workspace/log/klog_representative_20261122/`
- Kernel log 解析：`results/A_cold64k/*_kernels.txt`、`results/B_hot64k_c90/*_kernels.txt`
- 优化后 trace：`/root/workspace/log/host_profile_B_opt_20261122/`
- 优化后 A/B benchmark：`/root/workspace/log/opt_after_20261122/`
- 第二轮 KPool 优化验证：`/root/workspace/log/opt2_retry_20261122/`
- 第三轮 KPool replay 优化验证：`/root/workspace/log/opt3_after_20261122/`
- 第四轮 prefill speculative 跳过验证：`/root/workspace/log/opt4_prefill_skip_20261123/`

## 9. MTP 接受率对照

固定 prompt：1640 token，greedy，output=256，单请求。  
服务配置与发布基线一致，仅改变 `num_speculative_tokens`。

| num_spec | 接受率 | 接受长度 | 每次 verify 接受 token 数 | E2E | 输出 256 token 用时 |
|---:|---:|---:|---:|---:|---:|
| 2 | 71.43% | 2.43 | 1.43 | 13.35 s | 13.35 s |
| 3 | 69.48% | 3.08 | 2.08 | 11.25 s | 11.25 s |
| 5 | 54.20% | 3.71 | 2.71 | 10.62 s | 10.62 s |

分位置接受率：

| num_spec | pos0 | pos1 | pos2 | pos3 | pos4 |
|---:|---:|---:|---:|---:|---:|
| 2 | 83.8% | 59.0% | — | — | — |
| 3 | 89.2% | 69.9% | 49.4% | — | — |
| 5 | 88.4% | 71.0% | 47.8% | 34.8% | 29.0% |

结论：

- draft 越深，整体接受率越低，但每次 verify 接受的有效 token 数增加；
- 在这个单请求 decode 负载上，`num_spec=5` 的端到端时延比 `num_spec=2` 低约 20%；
- `num_spec=3` 是更保守的中间点，接受率仍约 69.5%；
- 该结论只覆盖单请求短上下文；高并发、64K/128K 和 prefix-cache 冷/热组合仍需单独验证，
  不能直接把默认发布值从 2 改成 5。

注意：`num_spec=3` 在 `max-model-len=160000` 下 KV 检查失败，接受率测试使用
`max-model-len=131072`；`num_spec=5` 使用 `65536`。三组测试 prompt 和 output 相同，
因此接受率具有可比性，但时延不作为跨上下文长度 SLA。

### 9.1 8 并发补充

固定 8 个约 0.6K-token prompt、每个 output=128、greedy：

| num_spec | 接受率 | 接受长度 | 8 请求 wall time |
|---:|---:|---:|---:|
| 2 | **70.97%** | 2.42 | 21.97 s |
| 3 | 58.49% | 2.75 | **21.33 s** |
| 5 | 40.77% | 3.04 | 29.27 s |

结论：

- `num_spec=3` 在 8 并发下略快于 2，但优势只有约 3%；
- `num_spec=5` 虽然接受长度更高，但接受率下降明显，8 并发 wall time 反而变差约 33%；
- 当前建议保持默认 `num_spec=2`，把 `num_spec=3` 作为后续调优候选；`num_spec=5`
  暂不适合高并发默认发布。

## 10. 回归验证

- `vllm-cl/tests/test_kda_state_indices_pack.py`：**12/12 passed**。
- no-MTP + `FULL_DECODE_ONLY` graph + prefix cache 实际服务 smoke：
  - 两个相同短请求均成功；
  - 输出文本完全一致；
  - `prompt_tokens=32`、`completion_tokens=16`；
  - 服务无异常。
- `vllm` 仓库 pytest 受当前 PyTorch 缺少
  `torch._inductor.utils.fresh_cache` 阻塞，属于既有环境/版本问题；本次改动已通过
  A/B 实际模型路径和上述 no-MTP smoke 覆盖。

## 11. 2026-11-23 优化后复采

使用相同 A/B 负载重新采集 kernel-log 和 host profile。

### 11.1 结果

| 负载 | TTFT | TPOT | E2E |
|---|---:|---:|---:|
| A 冷 64K | 177.45 s | 93.66 ms | 180.35 s |
| B 90% 命中 | 21.28 s | 91.33 ms | 24.11 s |

host profiler 开启时 B TTFT 为 21.24 s。接受率仍为 `56.67%`。

### 11.2 本轮 host 热点

A：

| Host op | 累计时间 | 次数 |
|---|---:|---:|
| `aten::copy_` | 174.97 s | 35,126 |
| `aten::to` | 174.70 s | 29,123 |
| `aten::_to_copy` | 174.68 s | 19,168 |
| `aten::argmax` | 167.12 s | 144 |
| `aten::index` | 0.60 s | 3,088 |
| `aten::item` | 0.24 s | 11,088 |

B：

| Host op | 累计时间 | 次数 |
|---|---:|---:|
| `aten::copy_` | 22.20 s | 17,935 |
| `aten::to` | 22.05 s | 10,946 |
| `aten::_to_copy` | 22.04 s | 8,974 |
| `aten::argmax` | 20.51 s | 70 |
| `aten::index` | 0.43 s | 2,349 |
| `aten::item` | 0.24 s | 6,989 |

说明：这些 `argmax/to/copy_` 时长包含 device wait，不能直接等同于 host 计算量。
A 中单次最大 `argmax` 约 11.9 s，B 中有 12.0 s 和 7.68 s 两个长等待。
可能的调用点包括 rejection sampler 的 `score.argmax().item()` 和
`_update_states_after_model_execute()`；下一次应采集带栈 trace 精确确认。

### 11.3 原始数据

- Kernel log 根目录：`/root/workspace/log/klog_ab_after_20261123/`
- Kernel log 文件清单：`RESULTS_MANIFEST.tsv`
- Host profile 根目录：`/root/workspace/log/host_profile_ab_after_20261123/`
- Host profile 文件清单：`RESULTS_MANIFEST.tsv`

保留内容：

- 8 个 rank 的原始 `syn_*.ansi`；
- A/B `raw_window.ansi`、`prefill.ansi`、`decode.ansi`；
- 4 份 `prefill_kernels.txt` / `decode_kernels.txt`；
- A/B 全部 rank 的 `*.pt.trace.json.gz`；
- benchmark `result.json`、warmup JSON 和日志。


## 12. 2026-11-23 P0-A 到 P2-A 的继续优化

### 12.1 P0-A：py-spy 定位

对无 profiler 的 `MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async + O3`
服务采样 `VLLM::Worker_TP0`：

- 总样本：32,999；
- `_update_states_after_model_execute()` 的 `argmax(-1)` 行：4,523 samples
  （13.7%，约 45 s 采样时间）；
- 未发现 `finish_kpool_speculative_v1()` 的 `valid.tolist()` 形成同级等待。

结论：长 prefill 的 `argmax` 是 device 完成点，host 在这里等待上游前向完成；
移除该同步不会直接消灭 device 计算时间。

### 12.2 代码改动

- 纯 prefill step：
  - 直接设置 `num_accepted_tokens=1`；
  - 跳过 `argmax(-1)` 和 `.cpu()`；
  - 仍执行 mamba postprocess，保持 align 语义。
- 中间 prefill chunk：
  - 跳过 `_copy_valid_sampled_token_count()` 的 accepted-count D2H；
  - 仅在 prefill 结束、即将进入 decode 时保留一次。
- P0-B：
  - KPool `finish()` 返回已经算出的 accepted list；
  - mamba state 更新复用该 list，不再重复 argmax + D2H。
- P1：
  - checkpoint rows/cols/valid 三次 int64 H2D 合并为一次；
  - FLA chunk indices/offsets 两次 H2D 合并为一次。
- P2：
  - KPool pool/tail snapshot 改为 `index_select` 批量复制；
  - 回滚改为 `index_copy_` 批量恢复；
  - 不再逐 slot / 逐 page 在 Python 中 clone。

### 12.3 验证

| 场景 | 结果 |
|---|---|
| 64/32 decode smoke | 成功，acceptance 76.92%，TPOT 52.34 ms |
| 64/256 decode | 成功，acceptance 67.43%，TPOT 54.01 ms |
| no-MTP 64/32 smoke | 成功，TTFT 434.88 ms，TPOT 50.87 ms |
| 16K cold prefill | TTFT 38.55 s（改造前 38.96 s） |
| B 90% hit | TTFT 21.07 s，TPOT 62.28 ms，E2E 23.00 s |
| 单测 | 19 passed |

服务日志无 ERROR、Traceback、synError 或 `bad_vld_base`。

### 12.4 解释

16K cold prefill 仅从 `38.96 s` 降到 `38.55 s`，说明该负载已经主要是
device-bound。P0-A/P0-B 的价值是减少关键路径同步点和重复 D2H；P1 的价值是减少
每 step 的小 H2D launch；P2 的价值是降低 KPool rejection 回滚时的 host 操作量。
进一步的端到端收益仍需要 KPool `select_topk` 和 KDA chunk prefill 算子优化。

### 12.5 P1-B 追加定位：block-table gather

使用 `with_stack=true` 的 PyTorch profiler（rank0，64/32 decode）后，最大
`aten::copy_` 来源是：

- `vllm/v1/attention/backends/gdn_attn.py` 的 `build()`；
- 叶子调用：`vllm/v1/attention/backends/utils.py::mamba_get_block_table_tensor()`；
- 单次请求中约 4,930 次 `aten::copy_`、2,720 次 `aten::to`。

尝试把 gather 结果缓存在 step 级共享对象上：

1. naive cache：相同 greedy 请求出现输出分叉，说明缓存键或生命周期不安全；
2. 加入源 tensor 引用保持、identity 校验，并在返回 drafter 前清空 cache：
   相同请求输出恢复一致；
3. 但安全版本在 MTP 64/256 上 TPOT 为 `54.79 ms`，基线为 `54.01 ms`，
   没有可证明收益。

随后又尝试在 runner 端按 KV group 每步只 precompute 一次 block-table，通过
`cm` 的局部属性传给 GDN builder，不保留跨 step 缓存。该版本在 no-MTP 下相同
请求三次输出一致，但 MTP 64/256 TPOT 为 `54.39 ms`，仍没有收益。

最终决定撤掉 block-table cache 和 precompute 两条路线，只保留
checkpoint/FLA metadata H2D 合批。
后续若要继续消除 `custom_reshape_offset*`，需要从 DLC launcher 的通用
stride/offset copy 路径入手，而不是在模型层重复缓存 block table。

## 13. 2026-11-23 MTP vs no-MTP kernel-log 对照

同一负载（239 prompt / 128 output、C1、greedy、短上下文）下，MTP=2 与 no-MTP
各采一轮 rank0 kernel-log。MTP 一个 target step 被 `custom_embedding_dense`
拆成 3 段（target verify 1888 events、draft head 148、draft staging 883），
按 target step 归并后：

| 指标 | MTP=2 | no-MTP |
|---|---:|---:|
| target step 数 | 49 | 126 |
| device kernel 时间 | 68.32 ms/step | 37.74 ms/step |
| 产出 token/step | 2.61 | 1.00 |
| device 时间/token | 26.15 ms | 37.74 ms |
| host step 墙钟 | 92.61 ms | 42.45 ms |
| host 空隙/step | 24.29 ms | 4.71 ms |

host 墙钟与 device kernel 时间来自不同采集轮次（host profile / kernel-log），
空隙为量级估算。

step 增量 +30.58 ms（1.81×），主要来自 `mhc_pre` +7.17、W4A16 MoE +4.58、
drafter BF16 MoE +4.16、`kda_recurrent_decode` +3.86、`reshape_offset*` +3.65、
allreduce +2.31 ms/step。以实际接受长度 2.61 计，MTP 每 token 的 device 时间
反而低 30.7%；问题是 step 延迟变高、首 token ITL 变差。盈亏平衡点为
68.32 / 37.74 = 1.81 token/step。

Host profile 中 49.4 ms/step 的 `aten::argmax` 已确认不是 device kernel 慢：
kernel-log 中 argmax 只有 0.08 ms/step；大 argmax 窗口里是 int32 输入走
`custom_argmax_fp32_int64_cpu()` 的 `self.to(kCPU)`，即等待 target verify
队列排空的 D2H 同步，与 A 段 53.83 ms 重合。

详细分段、单 launch 倍率、drafter 固定成本和优化优先级见：
`work-docs/glm53flash/GLM-5.3-Flash_MTP_kernel-log对比_2026-11-23.md`。
