# GLM-5.3-Flash 2026-11-23 工作总结与后续优化计划

日期：2026-11-23  
范围：GLM-5.3-Flash-Mix、`vllm`、`vllm-cl`、`pytorch`、`DLC_Custom_Kernel`  
基线：MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3

## 1. 今日工作总览

| 工作流 | 完成内容 | 关键结果 |
|---|---|---|
| 缓存容量诊断与解耦 | 定位 KDA state pool 被全局 block 数放大；完成 KDA、sparse MLA、KPool pool、KPool tail 两级解耦 | `gpu_memory_utilization=0.95`、`N=820`、C1 下 1M 上下文启动成功：`1,048,576 tokens`、`29.25 GiB` |
| A/B 代表性负载 profile | 64K 冷 prefill / 90% prefix 命中两轮 kernel-log + host profile；完成多轮 host 优化 | B 90% 命中 TTFT `22.53→21.66 s`、TPOT `80.04→63.59 ms`、E2E `25.01→23.63 s` |
| MTP 接受率 | `num_spec=2/3/5` 单请求与 8 并发对照 | 默认继续用 2；3 可作候选；5 高并发接受率跌到 40.77%，不进入默认配置 |
| MTP host profile | 同负载对比 MTP=2 与 no-MTP 的 host 时间 | `92.61 ms/step` vs `42.45 ms/step`；`argmax` 的 49.4 ms 是 device 等待，不是 kernel 计算 |
| MTP kernel-log | 同负载按 target step 归并 MTP 三段 forward 与 no-MTP 单 forward | `68.32 ms/step` vs `37.74 ms/step`；但每 token `26.15` vs `37.74 ms`，MTP 反而低 30.7% |
| 代码与归档 | 项目档案更新；vLLM/vllm-cl 缓存与 host 优化提交；kernel 测试提交 | 四个仓库工作区干净，具体 HEAD 见第 5 节 |

今天的结论可以概括为一句话：

> **长上下文仍由 prefill 的 KPool / KDA chunk 算子支配；MTP 的瓶颈从“host 同步”转向“3-token verify 的超线性算子 + drafter 固定开销”；缓存容量已经不再是 1M/C1 的阻断项，但 C8 和 KDA BF16 仍需验证。**

## 2. 缓存容量：从约 160K 到 1M/C1

### 2.1 问题与根因

解耦前启动日志：

```text
Available KV cache memory: 29.93 GiB
GPU KV cache size: 161,013 tokens, 1,430 blocks
Maximum concurrency for 160,000 tokens per request: 1.01x
```

29.93 GiB KV 预算的拆分为：

| 缓存 | 层数 | 单 block/层 | 1,430 blocks 总量 | 占 KV 预算 |
|---|---:|---:|---:|---:|
| KDA state pool | 34 | 555,008 B ≈ 0.529 MiB | **25.13 GiB** | **84.7%** |
| KPool pool | 11 | 32,768 B = 32 KiB | 0.48 GiB | 1.6% |
| KPool tail | 11 | 4,096 B = 4 KiB | 0.06 GiB | 0.2% |
| sparse MLA | 11 | 262,144 B = 256 KiB | 3.84 GiB | 13.0% |
| 合计 | — | — | ≈29.51 GiB | 100% |

根因：

1. KDA state pool 按全局 `kv_cache_config.num_blocks=1430` 分配；
   单请求 align 模式实际只需要约 5 个物理页，冗余约 35.8 倍。
2. 缓存预算又把 34 层 KDA 页计入每个 token block 的成本，`num_blocks` 被压到
   1430，形成闭环。
3. 第一阶段只解耦 KDA 后，sparse MLA、KPool pool、KPool tail 仍共享同一个
   `BlockPool` 和同一个 `num_blocks`；1M 请求下旧记账需要约 9000 个全局 block，
   容量估算被推到 43+ GiB，0.95 的 36.32 GiB 预算无法启动。
4. `--mamba-ssm-cache-dtype bfloat16` 当前对 KDA 无效：GLM5 KDA override 没有把
   `mamba_ssm_cache_dtype` 传进 dtype 计算，recurrent state 仍是 FP32。

### 2.2 两级解耦

**第一阶段：KDA/Mamba state pool 独立**

- KDA 不再跟着 token block 数线性膨胀；
- 160K/N=4 下 KDA 从 `13.50 GiB` 降到 `2.25 GiB`。

**第二阶段：sparse MLA / KPool pool / KPool tail 独立**

- `KVCacheConfig.group_num_blocks` 记录每个 group 的独立 block 数；
- 每个 group 独立 `BlockPool`，admission 逐 group 检查；
- worker 按 group 独立 block 数分配 cache 形状；
- 修复 KPool tail 池 null-block bug：tail 池至少需要 `max_num_seqs + 1` 个 block。

关键位置：

- `vllm/vllm/v1/kv_cache_interface.py`
- `vllm/vllm/v1/core/kv_cache_coordinator.py`
- `vllm/vllm/v1/core/kv_cache_manager.py`
- `vllm/vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py`
- `vllm-cl/vllm_cl/worker/dlc_model_runner.py`

### 2.3 N=820 与 1M 结果

1M 输入、80% prefix-cache 命中时，需要覆盖最近 20%：

```text
tail = 1,048,576 × 20% = 209,715.2 tokens
N = ceil(tail / 256) = 820
```

最终配置：

```text
gpu_memory_utilization = 0.95
max_num_seqs           = 1
mamba-prefix-checkpoint-max-per-request = 820
prefix-cache-retention-interval          = 256
```

启动结果：

```text
group_blocks=[4096, 4096, 2, 896, 896, ...]
total KV = 29.25 GiB
KDA = 15.75 GiB
GPU KV cache size = 1,048,576 tokens
Maximum concurrency = 1.00x
```

其中 `4096` 个 sparse MLA block 正好对应 sparse MLA kernel 的
`4096 × 256 = 1M token` 上限；KPool 和 KDA 不再共享/放大这个上限。

功能与性能：

| 场景 | 结果 |
|---|---:|
| 短请求 1+1 | 1.09 s 返回 |
| 32K cold | TTFT 79.77 s，TPOT 55.16 ms，acceptance 68.52% |
| 32K hot | TTFT 1.109 s，TPOT 64.41 ms，acceptance 48.44% |
| random 1K / 128 out | TTFT 854.71 ms，TPOT 51.12 ms，acceptance 74.04%，length 2.48，输出 17.42 tok/s |

按 `target_step ≈ TPOT × acceptance_length` 折算：

| 场景 | acceptance length | TPOT | target step |
|---|---:|---:|---:|
| 160K 32K hot（历史 100% acceptance） | 3.00 | 41.06 ms | ≈123.2 ms |
| 1M random 1K | 2.48 | 51.12 ms | ≈126.8 ms |
| 1M 32K hot | 1.97 | 64.41 ms | ≈126.9 ms |

1M/N=820 的 target step 只比 160K 慢约 3%；输出吞吐差异主要来自 acceptance
length 从 3.0 降到 2.0–2.5，不是 decode kernel 本身变慢。

### 2.4 当前限制

- 1M 仅支持 `max_num_seqs=1`；
- KDA 仍占 `15.75 GiB`，C8 会按并发成倍放大；
- sparse MLA kernel 仍限制单个 sparse MLA tensor 不超过 1M token；
- 完整 1M 生成、C8 长上下文、AIME26 MTP 口径、KDA recurrent BF16 尚未执行；
- 512K/768K 在最终解耦版本下未单独复测（容量估算已满足）。

## 3. A/B 代表性负载：Profile 与 Host 优化

### 3.1 负载

| 负载 | Prefix | Suffix | 总输入 | Output | 请求/并发 |
|---|---:|---:|---:|---:|---:|
| A 冷 prefill | 0 | 64K | 64K | 32 | 1 / C1 |
| B 热 prefix | 57.6K（90%） | 6.4K | 64K | 32 | 1 / C1 |

配置：`MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3`。

### 3.2 Kernel-log 热点

**A 冷 64K prefill**

| Kernel | cycles 占比 | 累计时间 |
|---|---:|---:|
| `custom_vllm_kpool_select_topk` | 29.06% | 55.07 s |
| `custom_dlc_kda_chunk_prefill` | 25.79% | 48.87 s |
| `custom_mhc_pre` | 14.75% | 27.95 s |
| sparse attention `h8/topk2176/n1048576` | 9.54% | 18.09 s |
| W4A16 MoE prefill | 7.17% | 13.58 s |
| `custom_sync_all_machine` | 4.41% | 8.36 s |
| `custom_mhc_post` | 3.39% | 6.42 s |

**B 90% prefix 命中 prefill**

| Kernel | cycles 占比 | 累计时间 |
|---|---:|---:|
| `custom_vllm_kpool_select_topk` | 34.56% | 7.80 s |
| `custom_dlc_kda_chunk_prefill` | 22.54% | 5.09 s |
| `custom_mhc_pre` | 12.92% | 2.92 s |
| sparse attention | 10.72% | 2.42 s |
| W4A16 MoE prefill | 6.49% | 1.47 s |

A 中 KPool + KDA chunk 合计 103.94 s，占 190.47 s 基线 TTFT 的 **54.6%**；
B 中两者合计 12.89 s，占 22.53 s 的 **57.2%**。长 prefill 仍然是 device-bound。

**Decode 热点**

| Kernel | 占比 |
|---|---:|
| ordered allreduce | 约 18% |
| W4A16 MoE decode | 约 13% |
| `custom_mhc_pre` | 约 13% |
| `custom_vllm_kpool_select_topk` | 约 10.5% |
| grouped matmul | 约 7.8% |
| `custom_dlc_kda_recurrent_decode` | 约 6.6% |
| `reshape_offset*` 合计 | 约 8.9% |

### 3.3 Host 热点与根因

优化前 B 的主要 host 操作：

| Host op | 累计时间 |
|---|---:|
| `aten::copy_` | 23.00 s |
| `aten::to / _to_copy` | 22.42 s |
| `aten::index` | 18.94 s |
| `aten::item` | 18.73 s |
| `aten::nonzero` | 18.51 s |

带栈 trace 定位到两类问题：

1. KDA prefill checkpoint 对 staging 使用布尔 mask，触发
   `nonzero -> index -> item -> to -> copy_`，且 34 个 KDA 层重复构造相同 metadata；
2. KPool speculative 每个 step 做重复 mapping D2H，并在 forward 热路径同步读取
   `query_start_loc/seq_lens`。

### 3.4 已完成优化

| 轮次 | 改动 | 说明 |
|---|---|---|
| 1 | KDA checkpoint metadata 按 step 共享 | `MambaPrefillCheckpointBuilder` 在 `CommonAttentionMetadata` 上缓存；预计算有效 checkpoint 行；staging 改整数 `index_select` |
| 2 | GDN prefill metadata 按 step 共享 | `GDNAttentionMetadataBuilder.build()` 在 prefill step 缓存；34 层复用；decode/graph 不缓存 |
| 3 | KPool speculative 路径 | `pool_slot_mapping`/`tail_block_table` D2H 跨层缓存；精确 `query_start_loc/seq_lens` D2H 移到 rejection replay；全接受时不做该 D2H |
| 4 | accepted-token fast path | 纯 prefill 直接 accepted=1，跳过 argmax + `.cpu()`；中间 chunk 跳过 accepted-count D2H |
| 5 | accepted-count 复用 | `finish_kpool_speculative_v1()` 返回 accepted list，`_update_states_after_model_execute()` 复用 |
| 6 | metadata H2D 合批 | KDA checkpoint 三次 int64 H2D 合一；GDN FLA 两次 H2D 合一 |
| 7 | KPool snapshot/restore 批量化 | `index_select` 一次快照多个 slot/page；`index_copy_` 批量恢复 |

### 3.5 优化收益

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

### 3.6 已尝试但撤回的方向

1. **gdn_attn block-table gather 的 step 级缓存**
   - naive cache 会造成相同 greedy 请求输出分叉；
   - 加入源 tensor 引用保持和 drafter 返回前清空后输出恢复一致；
   - 但 MTP 64/256 TPOT `54.79 ms`，基线 `54.01 ms`，没有可证明收益，撤回。
2. **runner 端每 KV group 预构建一次 block-table**
   - no-MTP 三次输出一致；
   - MTP 64/256 TPOT `54.39 ms`，仍无收益，撤回。
3. **event wait 方案**
   - 当前 DLC graph capture 下外部 copy-stream event 无法形成可靠 graph 内依赖；
   - 最终采用 caller-stream 方案，保留异步 H2D。

### 3.7 仍未闭环

- KPool `select_topk` 仍是长上下文 prefill 第一热点，等待算子侧 P0；
- KDA chunk prefill 是第二热点，等待算子侧 P1；
- decode `reshape_offset*` 仍约 8.9%，主体是 `[7] INT32`、`[1] INT32`、`[1] BOOL`
  等微小 metadata，不是大张量带宽；
- KPool replay rejection 路径仍有精确 `query_start_loc/seq_lens` D2H；
- `vllm` 仓库 pytest 受当前 PyTorch 缺少 `torch._inductor.utils.fresh_cache`
  阻塞，属于既有环境问题。

## 4. MTP：接受率、Host Profile 与 Kernel-log

### 4.1 `num_spec=2/3/5`

单请求（固定 1640-token prompt、output=256、greedy）：

| num_spec | 接受率 | 接受长度 | 256 token E2E |
|---:|---:|---:|---:|
| 2 | 71.43% | 2.43 | 13.35 s |
| 3 | 69.48% | 3.08 | 11.25 s |
| 5 | 54.20% | 3.71 | 10.62 s |

8 并发（8 个约 0.6K-token prompt、每请求 output=128）：

| num_spec | 接受率 | 接受长度 | 8 请求 wall time |
|---:|---:|---:|---:|
| 2 | 70.97% | 2.42 | 21.97 s |
| 3 | 58.49% | 2.75 | 21.33 s |
| 5 | 40.77% | 3.04 | 29.27 s |

结论：

- 单请求 `num_spec=5` 最快，但 8 并发接受率跌到 40.77%，wall time 反而退化约 33%；
- `num_spec=3` 单请求略快，8 并发仅比 2 快约 3%；
- 当前默认继续用 `num_spec=2`，3 作为候选，5 不进入高并发默认配置。

### 4.2 Host profile：MTP=2 vs no-MTP

同负载（239 prompt / 128 output、C1、greedy、短上下文），20 个 decode step：

| 指标 | MTP=2 | no-MTP | 变化 |
|---|---:|---:|---:|
| host step 墙钟 | **92.61 ms** | **42.45 ms** | +50.16 ms |
| `aten::copy_` | 91.86 ms/step | 39.75 ms/step | +52.11 |
| `aten::to` | 76.15 ms/step | 3.37 ms/step | +72.78 |
| `dlcStreamSynchronize` | 72.41 ms/step | 33.64 ms/step | +38.77 |
| `aten::argmax` | **49.44 ms/step** | 0.029 ms/step | +49.41 |
| `aten::index` | 26.58 ms/step | 0.063 ms/step | +26.52 |
| `aten::item` | 8.95 ms/step | 0.24 ms/step | +8.71 |
| `aten::custom_index_tensor_out` | 9.64 ms/step | 0.026 ms/step | +9.61 |
| `aten::custom_reshape_offset` | 4.18 ms/step | 0.90 ms/step | +3.28 |

这些 host op 大量嵌套（`copy_` 在 `to` 内，`to` 在 `argmax` 内），不能相加。

### 4.3 `argmax` 49 ms 的真相

MTP 每 step 有 4 次 `aten::argmax`，其中 1 次持续 40–68 ms，另外 3 次只有 10–20 µs。
大 argmax 的调用树：

```text
aten::argmax                              54.2 ms
  aten::to                                54.0 ms
    aten::_to_copy                        54.0 ms
      aten::copy_                         54.0 ms   ← 同步 D2H，等待 target verify 排空
  aten::argmax                             0.01 ms  ← 真正的 argmax kernel
```

对应代码：

- `vllm-cl/vllm_cl/worker/dlc_model_runner.py` 的
  `(...).int().argmax(-1)`，输入是 **int32**；
- `pytorch/aten/src/ATen/native/dlc/Ops.cpp` 的
  `custom_argmax_fp32_int64` 只支持 fp32/bf16；int32 会走
  `custom_argmax_fp32_int64_cpu()`，即 `self.to(kCPU)` + CPU argmax；
- `DLC_CHECK_RESULT` 的 profiler Guard 名字仍是
  `aten::custom_argmax_fp32_int64`，所以这段 D2H/等待被记到了“argmax”头上。

Kernel-log 侧：`custom_argmax_fp32_int64` 0.080 ms/step、`custom_argmax_bf16_int64`
0.043 ms/step，没有 int32 kernel。

结论：49 ms 不是 argmax 计算，而是**第一次 host 读取 device 结果时，等待 target
verify 队列排空**的时间，与 target verify 段基本重合。no-MTP 的同类等待在 sampler
路径上，`dlcStreamSynchronize` 33.6 ms/step 已经包含。

### 4.4 Kernel-log：MTP=2 vs no-MTP

MTP 一个 target step 被 `custom_embedding_dense` 拆成 3 段：

```text
A: 1888 events    target verify（3 token）
B:  148 events    MTP head / draft 采样（BF16 MoE，M=3）
C:  883 events    draft 状态、slot/index staging（BF16 MoE，M=1）
```

按 target step 归并，丢弃截断尾部：

| 指标 | MTP=2 | no-MTP | 变化 |
|---|---:|---:|---:|
| decode step 数 | 49 | 126 | — |
| forward/step | 3 | 1 | +2 |
| kernel events/step | 2,922 | 2,080 | +842（+40%） |
| device kernel ms/step | **68.32** | **37.74** | +30.58（1.81×） |
| 产出 token/step | 2.61 | 1.00 | — |
| device ms/token | **26.15** | **37.74** | −30.7% |
| host step 墙钟 | 92.61 | 42.45 | +50.16 |

MTP 三段：

| 段 | 内容 | ms/step | 前三大算子 |
|---|---|---:|---|
| A | target verify（3 token） | **53.83** | allreduce 12.23、W4A16 MoE 10.08、`mhc_pre` 9.79 |
| B | MTP head / draft 采样 | **6.58** | allreduce 2.83、BF16 MoE 2.17、`matmul_bf16_rhsT` 0.42 |
| C | draft 状态与 slot/index staging | **7.91** | `reshape_offset` 2.68、BF16 MoE 1.99、`reshape_offset_f32` 0.65 |

算子族增量（ms/target-step）：

| 算子族 | MTP | no-MTP | 增量 | 占总增量 |
|---|---:|---:|---:|---:|
| `mhc_pre` | 9.789 | 2.619 | **+7.170** | 23.4% |
| `fused_moe_w4a16` | 10.083 | 5.502 | **+4.582** | 15.0% |
| `fused_moe_bf16`（drafter） | 4.155 | 0 | **+4.155** | 13.6% |
| `kda_recurrent_decode` | 4.912 | 1.053 | **+3.859** | 12.6% |
| `reshape_offset*` | 5.629 | 1.979 | **+3.650** | 11.9% |
| allreduce | 15.180 | 12.868 | +2.311 | 7.6% |
| `matmul_bf16_rhsT_bw` | 1.102 | 0.275 | +0.827 | 2.7% |
| `index_tensor_out*` | 0.641 | 0.005 | +0.637 | 2.1% |
| `sparse_attention*` | 1.181 | 0.623 | +0.557 | 1.8% |
| `kpool_select_topk` | 1.060 | 0.507 | +0.552 | 1.8% |

按单次 launch 看 target verify 的超线性：

| Kernel | MTP µs/launch | no-MTP µs/launch | 倍率 |
|---|---:|---:|---:|
| `custom_dlc_kda_recurrent_decode` | 144.5 | 31.0 | **4.67×** |
| `custom_mhc_pre` | 108.8 | 29.1 | **3.74×** |
| `custom_vllm_kpool_select_topk` | 88.3 | 46.1 | **1.91×** |
| W4A16 MoE decode | 240.1 | 131.0 | 1.83× |
| sparse attention（target） | 93.7 | 56.6 | 1.66× |
| `mhc_post` | 22.8 | 19.4 | 1.18× |
| `mm_ah_8_rhsT` | 19.7 | 19.4 | 1.01× |

结论：

- MTP 的 device 总工作量没有“白做”：按实际接受长度 2.61 计，每 token 的 device
  时间反而低 30.7%；问题是每个 target step 的延迟从 37.7 ms 涨到 68.3 ms，
  首 token ITL 变差。
- step 增量约 30.58 ms，其中 target verify 三段中的 A 段贡献约 16 ms，
  B+C 的 drafter/采样固定成本约 14.5 ms。
- 盈亏平衡点：`68.32 / 37.74 = 1.81 token/step`。当前 2.61，余量约 0.80；
  如果长上下文使接受长度掉到 1.8 以下，MTP 每 token 的 device 成本就会超过 no-MTP。
- host 侧额外成本主要是 `aten::index`/`aten::item` 和 metadata 构建；`argmax`
  的 49 ms 是 device 等待，不是 host 计算。

## 5. 当前发布状态

### 5.1 代码状态

截至 2026-11-23：

| 仓库 | 分支 | HEAD | 状态 |
|---|---|---|---|
| `DLC_Custom_Kernel` | `release-glm53flash-3` | `8c9be4415` | 干净；今日提交 KDA recurrent decode token state pages 测试 |
| `pytorch` | `release-glm53-flash` | `d1633bd36f` | 干净；caller-stream / KPool check 默认关闭已在分支 |
| `vllm` | `release-glm53flash` | `2450561268` | 干净；per-group pools、bounded Mamba checkpoints、KDA/GDN metadata H2D |
| `vllm-cl` | `release-glm53flash` | `ce7a57e` | 干净；token group 解耦、KPool snapshot 批量恢复、生成版本元数据 |

### 5.2 常规发布配置

用于 131K/8 并发常规发布：

```bash
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_COPY_ASYNC=O3
export DLC_MTP_DRAFTER_CUDAGRAPH=1
export DLC_MTP_PROPOSER_CUDAGRAPH=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export DLCCL_ORDERED_BF16_ALLREDUCE=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export VLLM_LOGGING_LEVEL=INFO
```

```bash
vllm serve /data/models/GLM-5.3-Flash-Mix \
  --served-model-name GLM-5.3-Flash-Mix \
  --language-model-only \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 8 \
  --block-size 256 \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --port 18005 \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kernel-config '{"enable_jit_warmup": false}'
```

### 5.3 1M/C1 容量配置

在常规配置上改为：

```text
--max-model-len 1048576
--max-num-seqs 1
--gpu-memory-utilization 0.95
--mamba-prefix-checkpoint-max-per-request 820
--prefix-cache-retention-interval 256
```

当前 1M/C1 未加 `--async-scheduling`，与 160K/async 结果分开统计。

### 5.4 验证状态

| 项目 | 结果 |
|---|---|
| vLLM 定向测试 | `55 passed` |
| vllm-cl 定向测试 | `11 passed, 10 subtests passed` |
| `test_kda_state_indices_pack.py` | `12/12 passed` |
| KPool/mamba 相关单测 | `19 passed` |
| 64/32 decode smoke | acceptance 76.92%，TPOT 52.34 ms |
| 64/256 decode | acceptance 67.43%，TPOT 54.01 ms |
| no-MTP 64/32 | TTFT 434.88 ms，TPOT 50.87 ms |
| 两次相同请求输出 | 完全一致 |
| 服务日志 | 无 ERROR/Traceback/synError/bad_vld_base |
| 1M/C1 容量 | 启动成功，短请求/32K cold/hot 正常 |
| AIME26 | 历史 30/30，与 8 卡 H100 对照一致；MTP 口径未重跑 |

## 6. 性能瓶颈总图

| 场景 | 主要瓶颈 | 证据 |
|---|---|---|
| 64K 冷 prefill | KPool select_topk 29.06% + KDA chunk 25.79%，合计 54.6% | A kernel-log：55.07 s + 48.87 s |
| 64K 90% 命中 prefill | KPool 34.56% + KDA chunk 22.54%，合计 57.2% | B kernel-log：7.80 s + 5.09 s |
| Decode | allreduce 约 18%、W4A16 MoE 约 13%、mhc 约 13%、KPool 约 10.5%、KDA recurrent 约 6.6%、reshape 约 8.9% | A/B decode kernel-log |
| MTP target verify | KDA recurrent 4.67×、mhc_pre 3.74×、KPool 1.91×、MoE 1.83× | MTP vs no-MTP kernel-log |
| MTP drafter | 14.49 ms/step，其中 layout 3.33 ms + index/slot 约 1.3 ms + BF16 MoE 1.99 ms | 三段结构 B+C |
| Host | MTP 每 step 146 次 `index`、431 次 `item`，26.6 + 8.9 ms | host profile |
| Device 等待 | `argmax/copy/to` 的 40–68 ms 是 target verify 排空，不是 host 计算 | host trace + kernel-log |
| 容量 | KDA 15.75 GiB，C1 1M 可用，C8 会成倍放大 | 1M 启动日志 |

## 7. 后续优化计划

### 7.1 优先级总表

| 优先级 | 轨道 | 工作项 | 证据 | 目标 / 验收 |
|---|---|---|---|---|
| **P0-1** | 长 prefill | KPool `select_topk` 长上下文算子落地 | A 55.07 s / 29.06%；B 7.80 s / 34.56% | 64K A/B TTFT 明显下降；128K/1M 不退化；精度/输出一致 |
| **P0-2** | 长 prefill | KDA chunk prefill 算子落地 | A 48.87 s / 25.79%；B 5.09 s / 22.54% | 同上；优先看 64K cold 与 90% hot |
| **P0-3** | MTP verify | KDA recurrent decode 多 token 融合 | 3 token 4.67×，4.91 ms/step | 倍率降到 1.3–1.6×，节省 2.5–3.5 ms/step |
| **P0-4** | MTP verify | `mhc_pre` M=12 specialization | 3.74×，9.79 ms/step | 倍率 ≤2×，节省 4–5 ms/step |
| **P1-1** | MTP verify | KPool `select_topk` M=3 路径 | 1.91×，88.3 µs/launch | 与 P0-1 合并做；目标 ≤1.2× |
| **P1-2** | MTP verify | W4A16 MoE M=3 路径 | 1.83×，10.08 ms/step | 目标 1.3×，节省 2–3 ms/step |
| **P1-3** | Drafter | 消除 C 段 `reshape_offset*` | 323 次 launch，3.33 ms/step | 统一 `[tokens, hidden]` 布局/持久 buffer；节省 2–3 ms/step |
| **P1-4** | Drafter/Host | 合并 C 段 index/slot bookkeeping | 73 次 index、36 次 slot、145 次 foreach，约 1.3 ms/step | 批量 index/一次 slot mapping；避免逐 token Python |
| **P1-5** | Host | MTP metadata/acceptance 路径归因 | 146 次 index、431 次 item，26.6 + 8.9 ms/step | `with_stack` 定位；host 空隙 24.3→12–15 ms |
| **P1-6** | Decode | `reshape_offset*` 持久 contiguous 化 | 约 8.9% decode cycles；主体是 `[7]`/`[1]` 微 metadata | 只处理有栈证据的路径；目标减半 |
| **P1-7** | Decode/通信 | allreduce 优化 | 约 18% decode；MTP 97 次/step vs 91 | 评估分组/融合/ordered 变体；目标 5–10% |
| **P2-1** | 容量 | KDA recurrent BF16 验证 | KDA 15.75 GiB，FP32 page 555,008 B | 理论 15.75→约 8.3 GiB；AIME/长上下文/冷热回归 |
| **P2-2** | 容量 | C8 长上下文与 N 调优 | 当前 1M 仅 C1 | C8 32K/128K 可用；给出 N/并发预算 |
| **P2-3** | 发布 | 完整 1M 生成、512K/768K、AIME26 MTP | 1M 只做启动和 32K cold/hot | 端到端任务正确率与时延表 |
| **P2-4** | 发布 | `num_spec=3` 长上下文/C8；默认 2 | 单请求 3 略快，8 并发仅快 3% | 默认保持 2；3 作为候选；5 不用于高并发 |
| **P2-5** | Host | int32 argmax fallback 清理 | host 49.4 ms/step，kernel 0.08 ms/step | 改 fp32/bf16 或扩 kernel；profile 归位，墙钟收益有限 |
| **P2-6** | Host | KPool replay 精确 D2H | rejection 路径仍有精确 qsl/seq_len D2H | 接入 scheduler CPU authoritative 值；全接受路径 0 D2H |

责任分工：

- P0-1/P0-2/P0-3/P0-4/P1-1/P1-2 主要依赖算子同事，框架侧负责 issue、shape 对齐、
  接入和回归；
- P1-3/P1-4/P1-5/P1-6/P1-7/P2-5/P2-6 由框架/运行时侧推进；
- P2-1/P2-2/P2-3/P2-4 由框架 + 验证共同完成；
- 算子分支未到位时，框架侧先做 drafter/host 优化，不空等。

### 7.2 Track A：长上下文 prefill

**目标**：先把 64K/128K/1M prefill 从“分钟级”降到可接受范围。

执行顺序：

1. 接入 KPool `select_topk` 长上下文优化分支，先做算子级 64K shape 验证；
2. 接入 KDA chunk prefill 优化分支；
3. 跑 A 冷 64K、B 90% 命中、128K cold/hot、1M/C1；
4. 每轮保留 kernel-log，确认 KPool/KDA chunk 占比和绝对时间同步下降；
5. 只有 A/B 都通过，才进入 C8 长上下文。

**理论上限估算**（按当前占比，假设两个算子各 2×）：

- A 64K TTFT：`184.32 s` 中 KPool+KDA chunk 约 `104 s`，2× 后可省约 `52 s`，
  理论降到约 `132 s`；
- B 90% 命中 TTFT：`21.66 s` 中约 `12.9 s`，2× 后可省约 `6.5 s`，
  理论降到约 `15.2 s`。

这是上限估算，实际取决于算子加速比和 host/通信重叠。

### 7.3 Track B：MTP 多 token verify

**目标**：把 MTP step 从 `68.3 ms`（device）/`92.6 ms`（host）压下来，同时保持
接受长度 2.4–2.6。

优先级：

1. **KDA recurrent decode M=3**：3 token 顺序推进状态时，状态常驻寄存器/SMEM，
   避免每 token 重复 gather/scatter；目标 4.67×→1.3–1.6×。
2. **`mhc_pre` M=12**：按 M=4/8/12 分桶，或把 24 expert 固定循环向量化；
   目标 3.74×→≤2×。
3. **KPool select_topk M=3**：与长上下文 KPool 一起做，3 个 query 一次 top-k；
   目标 1.91×→≤1.2×。
4. **W4A16 MoE M=3**：评估 M=3 专用 tile/分桶；目标 1.83×→1.3×。
5. 更新 `op_requests/04_dlc_kda_recurrent_decode.md`、
   `13_dlc_mhc_pre.md`、`09_dlc_kpool_mqa_logits.md`，补充 M=3/M=12 的
   shape、layout、验收标准。

**预期**：KDA + mhc 合计可省 `7–8.5 ms/step`；KPool/MoE 再省 `1–2 ms/step`。

### 7.4 Track C：Drafter、Host 与 Decode

**目标**：把 MTP 的 host 空隙从 `24.3 ms/step` 降到 `12–15 ms`，drafter 固定成本
从 `14.5 ms` 降到 `10–11 ms`。

工作项：

1. **C 段 layout**：drafter 输入/输出统一 `[tokens, hidden]`，持久 buffer，
   消除 323 次 `reshape_offset*`；这是当前 drafter 最大单项（3.33 ms/step）。
2. **C 段 index/slot**：批量 index、一次 slot mapping，合并 145 次 `foreach_add`。
3. **Host metadata**：用 `with_stack=true` 定位 146 次 `aten::index` 和 431 次
   `aten::item`；按 KV group 预构建一次并共享；不要再引入已证明无收益的
   block-table step cache。
4. **Decode reshape-offset**：把 `[7] INT32`、`[1] INT32`、`[1] BOOL` 等
   step 级 metadata 整理成 contiguous、offset=0 的持久缓冲区；只处理有栈证据的路径。
5. **allreduce**：评估分组/融合/ordered 变体；注意硬件不支持计算/通信重叠，
   root-critical 等待仍是 decode 主要成本之一。
6. **int32 argmax**：改 fp32/bf16 或扩 kernel，主要是清理 profile 记账和一次多余
   D2H，不作为大墙钟收益项。

### 7.5 Track D：容量与发布验证

**目标**：把 1M/C1 能力扩展到可交付的 C8/长上下文矩阵，并完成 MTP 口径回归。

1. **KDA recurrent BF16**
   - 修正 GLM5 KDA `get_state_dtype()`，把 `mamba_ssm_cache_dtype` 传进去；
   - 理论 KDA 15.75→约 8.3 GiB，释放约 7.4 GiB；
   - 必须跑 AIME26、1M/512K cold/hot、MTP 接受率、greedy 输出一致性。
2. **C8 长上下文**
   - 当前 1M 仅 C1；KDA 15.75 GiB 会按并发放大；
   - 先做 C2/C4，再做 C8；给出 `N`、`max_num_seqs`、`gpu_memory_utilization`
     的容量表。
3. **发布回归**
   - 完整 1M 生成；
   - 512K/768K 在最终解耦版本下复测；
   - AIME26 MTP 口径；
   - prefix-cache cold/hot 一致性；
   - async-scheduling 的 ITL/TPOT 复测（当前曾观测 123.62 ms ITL）。
4. **num_spec**
   - 默认保持 2；
   - 3 在长上下文/C8 下复测，只有稳定收益才升级；
   - 5 不进入高并发默认配置。

### 7.6 收益估算（理论上限，非承诺）

| 优化组合 | 当前 | 估算后 | 说明 |
|---|---:|---:|---|
| 64K A TTFT | 184.32 s | 约 132 s | KPool + KDA chunk 各 2× |
| 64K B TTFT | 21.66 s | 约 15.2 s | 同上 |
| MTP step（device） | 68.32 ms | 约 59–61 ms | KDA+mhc 省 7–8.5 ms，KPool/MoE 省 1–2 ms |
| MTP step（host） | 92.61 ms | 约 72–78 ms | 再叠加 drafter 2–3 ms、host 10 ms |
| MTP 每 token（device） | 26.15 ms | 约 22–24 ms | 以接受长度 2.6 计 |
| KDA 容量 | 15.75 GiB | 约 8.3 GiB | BF16，需精度验收 |

这些是“所有优化都成功”的上限估算，实际收益取决于算子加速比、graph 稳定性、
host 改动是否引入新同步，以及接受长度是否保持。

## 8. 里程碑与验收

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M1 长 prefill 算子 | KPool select_topk + KDA chunk 接入 | A/B 64K TTFT 下降；128K/1M 不退化；kernel-log 占比下降 |
| M2 MTP verify 算子 | KDA recurrent M=3、mhc_pre M=12、KPool/MoE M=3 | MTP step 降低；接受长度不掉；输出与 no-MTP 确定性基线一致 |
| M3 Drafter/Host | layout/index、metadata、allreduce | host 空隙 <15 ms；MTP step <80 ms；无 graph capture 回归 |
| M4 容量与发布 | KDA BF16、C8、1M 全量、AIME26 MTP、cold/hot | 1M/C8 容量表；AIME 通过；冷热输出一致；无 NaN/卡死 |

## 9. 风险与依赖

1. **算子加速比不确定**：KPool/KDA chunk 的 2× 是上限估算，需要算子同事给出
   实测；如果只提升 1.3–1.5×，长 prefill 仍是主要成本。
2. **MTP 多 token 语义**：KDA recurrent 3 token 必须保持状态顺序和
   gather/scatter 正确性；任何 layout 改动都要跑 prefix-cache、rejection、preempt。
3. **Drafter layout 改动**：可能影响 graph capture 和 bucket padding；必须做
   eager/graph 双路径和相同请求输出一致性。
4. **Host metadata 改动**：此前的 block-table cache 曾造成 greedy 输出分叉；
   任何缓存/预构建都要保持源 tensor 生命周期和 step 边界。
5. **KDA BF16**：可能影响长上下文精度和 greedy 稳定性；AIME、cold/hot、
   1M 必须全跑。
6. **C8 容量**：KDA 仍按并发放大；N=820/FP32 只适合 C1，C8 需要重新做预算。
7. **async scheduling**：曾观测 MTP ITL 123.62 ms；优化后需要重新测，
   不能直接用当前 92.6 ms/step 外推。
8. **测试环境**：`vllm` pytest 受 `torch._inductor.utils.fresh_cache` 缺失阻塞，
   属于既有环境问题，不作为本轮回归失败。
9. **文档一致性**：服务使用指南的部分示例仍写 `num_speculative_tokens=5` 或 `1`，
   且常规发布段未显式列出 `DLC_SKIP_VERSION_CHECK=0`；交付前需要与第 5.2 节
   发布配置统一，避免误用。

## 10. 今日产出与证据索引

### 10.1 文档

- 工作总结与计划（本文）：
  `work-docs/glm53flash/GLM-5.3-Flash_2026-11-23工作总结与后续优化计划.md`
- 缓存容量研究：
  `work-docs/glm53flash/GLM-5.3-Flash_缓存容量问题研究_2026-11-23.md`
- 缓存池解耦与 1M 进展：
  `work-docs/glm53flash/GLM-5.3-Flash_缓存池解耦与1M上下文进展_2026-11-23.md`
- A/B Profile 与 Host 优化：
  `work-docs/glm53flash/GLM-5.3-Flash_代表性负载Profile与Host优化_2026-11-22.md`
- MTP kernel-log 对比：
  `work-docs/glm53flash/GLM-5.3-Flash_MTP_kernel-log对比_2026-11-23.md`
- 目标执行汇总：
  `work-docs/glm53flash/GLM-5.3-Flash_目标执行汇总_2026-11-23.md`
- 后续优化工作计划（历史版本）：
  `work-docs/glm53flash/GLM-5.3-Flash_后续优化工作计划_2026-11-21.md`
- 项目档案：
  `work-docs/glm53flash/GLM-5.3-flash-project.md`
- 模型服务使用指南：
  `work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_模型服务使用指南_2026-10-23.md`

### 10.2 原始数据

```text
log/klog_ab_after_20261123/
log/host_profile_ab_after_20261123/
log/mtp_profile_compare_20261123/
log/klog_mtp_compare_20261123/
log/glm53_p1b_final_mtp_service_20261123.log
log/cache_bf16_probe_20261123/service.log
```

### 10.3 复算脚本

```bash
python work-docs/glm53flash/tools/compare_mtp_klog.py \
  --mtp-dir log/klog_mtp_compare_20261123/mtp/mtp_3773417_forwards \
  --nomtp-dir log/klog_mtp_compare_20261123/nomtp/nomtp_3783961_forwards
```

脚本输出：MTP/no-MTP 总量、三段结构、算子族增量表。
