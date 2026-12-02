# GLM-5.3-Flash 代表性负载目标执行汇总

日期：2026-11-23  
范围：GLM-5.3-Flash A/B 代表性负载、kernel-log、host profile、host 优化、MTP 接受率

## 1. 总体结论

三个目标均已执行到可验证阶段：

| 目标 | 完成度 | 结论 |
|---|---|---|
| A/B kernel-log 与 host profile | **完成** | 已定位主要算子与 host 同步热点 |
| A/B 优化 | **完成 host 侧第一轮；算子侧已提 issue** | host 路径有明确收益；KPool、KDA 等设备热点交由算子同事继续优化 |
| MTP `num_spec=3/5` | **完成短上下文单请求与 8 并发验证** | `num_spec=2` 仍适合作为默认值，3 可作候选，5 不适合高并发默认配置 |

当前服务已停止，8 卡均为 `Halted/PASS`。代码改动尚未提交。

## 2. 目标一：A/B kernel-log 与 host profile

### 2.1 代表性负载

| 负载 | Prefix | Suffix | 总输入 | Output | 请求/并发 |
|---|---:|---:|---:|---:|---:|
| A 冷 prefill | 0 | 64K | 64K | 32 | 1 / C1 |
| B 热 prefix | 57.6K（90%） | 6.4K | 64K | 32 | 1 / C1 |

### 2.2 Kernel-log 结果

A 冷 64K prefill：

| Kernel | cycles 占比 | 累计时间 |
|---|---:|---:|
| `custom_vllm_kpool_select_topk` | 29.06% | 55.07 s |
| `custom_dlc_kda_chunk_prefill` | 25.79% | 48.87 s |
| `custom_mhc_pre` | 14.75% | 27.95 s |
| sparse attention `h8/topk2176/n1048576` | 9.54% | 18.09 s |
| W4A16 MoE prefill | 7.17% | 13.58 s |
| `custom_sync_all_machine` | 4.41% | 8.36 s |
| `custom_mhc_post` | 3.39% | 6.42 s |

B 90% prefix 命中 prefill：

| Kernel | cycles 占比 | 累计时间 |
|---|---:|---:|
| `custom_vllm_kpool_select_topk` | 34.56% | 7.80 s |
| `custom_dlc_kda_chunk_prefill` | 22.54% | 5.09 s |
| `custom_mhc_pre` | 12.92% | 2.92 s |
| sparse attention | 10.72% | 2.42 s |
| W4A16 MoE prefill | 6.49% | 1.47 s |

Decode 热点：

- ordered allreduce：约 18%；
- W4A16 MoE decode：约 13%；
- `mhc_pre`：约 13%；
- KPool select_topk：约 10.5%；
- KDA recurrent decode：约 6.6%；
- `reshape_offset*` 合计约 8.9%。

### 2.3 Host profile 结果

优化前 B 的主要 host 操作：

| Host op | 累计时间 |
|---|---:|
| `aten::copy_` | 23.00 s |
| `aten::to / _to_copy` | 22.42 s |
| `aten::index` | 18.94 s |
| `aten::item` | 18.73 s |
| `aten::nonzero` | 18.51 s |

带栈 trace 定位到两类问题：

1. KDA prefill checkpoint 对 staging 使用布尔 mask，触发 `nonzero -> index -> item -> to -> copy_`，且 34 个 KDA 层重复构造相同 metadata；
2. KPool speculative 在每个 step 做重复 mapping D2H，并在 forward 热路径同步读取 `query_start_loc/seq_lens`。

## 3. 目标二：优化执行情况

### 3.1 Host 优化

已完成三轮：

1. **KDA checkpoint metadata 按 step 共享**
   - `MambaPrefillCheckpointBuilder` 在 `CommonAttentionMetadata` 上缓存 checkpoint metadata；
   - 预计算有效 checkpoint 行，避免每层布尔 mask 索引；
   - staging 选择改为整数 `index_select`。

2. **GDN prefill metadata 按 step 共享**
   - `GDNAttentionMetadataBuilder.build()` 在 prefill step 缓存完整 GDN metadata；
   - 34 个 KDA 层复用一次构建结果；
   - decode/graph 路径不缓存，避免影响 builder 私有 graph buffer。

3. **KPool speculative 路径优化**
   - `pool_slot_mapping` / `tail_block_table` 的 D2H 结果在 step 内跨层缓存；
   - 精确 `query_start_loc/seq_lens` D2H 从 forward 热路径移到 rejection replay 路径；
   - 全接受时不再产生该 D2H。

### 3.2 Host 优化收益

| 负载/指标 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| A 冷 64K TTFT | 190.47 s | **184.32 s** | -3.23% |
| B 90% 命中 TTFT | 22.53 s | **21.66 s** | -3.86% |
| B E2E | 25.01 s | **23.63 s** | -5.52% |
| B TPOT | 80.04 ms | **63.59 ms** | -20.55% |

B host trace：

| Host op | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| `aten::index` | 18.94 s | 0.43 s | -97.7% |
| `aten::item` | 18.73 s | 0.23 s | -98.8% |
| `aten::nonzero` | 18.51 s | 0.018 s | -99.9% |

### 3.3 Reshape / layout 分析

Decode 中 `reshape_offset*` 约占 8.9%。shape 聚合显示其主体是微小 metadata：

| 形状 / dtype / offset | 次数 | 占比 |
|---|---:|---:|
| `[7] INT32 offset=0` | 3386 | 4.51% |
| `[1] INT32 offset=1` | 1051 | 1.81% |
| `[1] BOOL offset=0` | 510 | 0.80% |
| `[3] INT64 offset=0` | 709 | 0.50% |

结论：这不是大张量带宽问题，而是大量小 metadata 触发通用 strided-copy/launch 的固定开销。后续应把 step 级 metadata 一次性整理成 contiguous、offset=0 的持久缓冲区。

### 3.4 算子侧

已生成两份自包含 issue：

- KPool `select_topk`：P0，附 64K 冷/热性能、shape、验收标准；
- KDA chunk prefill：P1，附 64K 冷/热性能、建议优化方向和验收标准。

算子优化尚未由算子同事落地，因此当前设备主流热点仍然存在。

## 4. 目标三：更高 MTP 接受率

### 4.1 单请求

固定 1640-token prompt、output=256、greedy：

| num_spec | 接受率 | 接受长度 | 256 token E2E |
|---:|---:|---:|---:|
| 2 | 71.43% | 2.43 | 13.35 s |
| 3 | 69.48% | 3.08 | 11.25 s |
| 5 | 54.20% | 3.71 | 10.62 s |

### 4.2 8 并发

固定 8 个约 0.6K-token prompt、每请求 output=128：

| num_spec | 接受率 | 接受长度 | 8 请求 wall time |
|---:|---:|---:|---:|
| 2 | 70.97% | 2.42 | 21.97 s |
| 3 | 58.49% | 2.75 | 21.33 s |
| 5 | 40.77% | 3.04 | 29.27 s |

### 4.3 结论

- `num_spec=3` 在单请求下略快，8 并发仅比 2 快约 3%；
- `num_spec=5` 单请求最快，但 8 并发接受率下降到 40.77%，wall time 反而退化约 33%；
- 当前建议继续使用默认 `num_spec=2`，`num_spec=3` 作为候选，`num_spec=5` 不进入高并发默认配置。

## 5. 回归与测试

- A/B 优化后实际模型请求成功，接受率与选择结果保持一致；
- no-MTP + `FULL_DECODE_ONLY` graph + prefix cache smoke 通过；
- 两次相同请求输出完全一致；
- `vllm-cl/tests/test_kda_state_indices_pack.py`：**12/12 passed**；
- 所有改动通过 `py_compile` 与 `git diff --check`；
- `vllm` 仓库 pytest 受当前 PyTorch 缺少
  `torch._inductor.utils.fresh_cache` 阻塞，属于既有环境问题。

## 6. 当前剩余项

1. KPool `select_topk` 仍是长上下文 prefill 第一热点，等待算子侧 P0 优化；
2. KDA chunk prefill 是第二热点，等待算子侧 P1 优化；
3. decode `reshape_offset*` 仍约 8.9%，下一步做 metadata 持久 contiguous 化；
4. KPool replay rejection 路径仍有精确 `query_start_loc/seq_lens` D2H，可进一步接入 scheduler CPU 精确值；
5. 高 `num_spec` 的 64K/128K、prefix-cache 冷热和更高并发矩阵尚未覆盖。

## 7. 产物

- 今日工作总结与后续优化计划：
  `work-docs/glm53flash/GLM-5.3-Flash_2026-11-23工作总结与后续优化计划.md`
- Profile 与 host 优化详情：
  `work-docs/glm53flash/GLM-5.3-Flash_代表性负载Profile与Host优化_2026-11-22.md`
- MTP vs no-MTP kernel-log 对照：
  `work-docs/glm53flash/GLM-5.3-Flash_MTP_kernel-log对比_2026-11-23.md`
- KPool issue：
  `work-docs/glm53flash/vllm-cl/docs/glm5_flash/op_requests/GLM5_KPool_select_topk_long_context_operator_issue_2026-11-22.md`
- KDA chunk issue：
  `work-docs/glm53flash/vllm-cl/docs/glm5_flash/op_requests/GLM5_KDA_chunk_prefill_long_context_operator_issue_2026-11-22.md`
- 计划文档：
  `work-docs/glm53flash/GLM-5.3-Flash_后续优化工作计划_2026-11-21.md`

## 8. 代码改动状态

`vllm`：

- `vllm/model_executor/layers/mamba/checkpoint.py`
- `vllm/models/glm5next/common/kda.py`
- `vllm/v1/attention/backends/gdn_attn.py`

`vllm-cl`：

- `vllm_cl/kpool_speculative.py`

以上改动尚未提交。`vllm_cl/_version.py` 是既有生成式改动，不属于本轮优化。

