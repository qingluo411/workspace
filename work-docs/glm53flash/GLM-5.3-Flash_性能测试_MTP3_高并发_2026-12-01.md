# GLM-5.3-Flash 最终性能结果

> 测试时间：2026-12-01T02:30:24+00:00（UTC）  
> 状态：测试完成  
> 数据口径：`vllm bench serve` 客户端实测；当前发布路径；**不包含 KPool 优化后的理想值，也未替换生产路径中的该算子**。

## 1. 结论摘要

- 计划场景 `3` 个：通过 `3`、失败/部分失败 `0`、跳过 `0`。
- 短上下文 32 并发：TTFT P50 `1,750.90 ms`，TPOT P50 `98.47 ms`，输出吞吐 `235.06 tok/s`。
- 短上下文 64 并发：TTFT P50 `3,381.01 ms`，TPOT P50 `146.46 ms`，输出吞吐 `301.10 tok/s`。
- 所有时延和吞吐均为客户端侧统计，不含服务端 profiler 插桩。

## 2. 服务与测试口径

### 2.1 服务配置

| 项目 | 值 |
|---|---|
| API | `http://127.0.0.1:18005` |
| Model | `GLM-5.3-Flash-Mix` |
| 模型路径 | `/data/models/GLM-5.3-Flash-Mix` |
| Tokenizer | `/data/models/GLM-5.3-Flash-Mix` |
| `max_model_len` | `4,096` |
| `max_num_batched_tokens` | `4,096` |
| `max_num_seqs` | `64` |
| TP | `8` |
| `block_size` | `256` |
| `gpu_memory_utilization` | `0.80` |
| Graph | `开启` |
| Graph mode | `FULL_DECODE_ONLY` |
| `DLC_SYN_GRAPH_CACHE` | `1` |

### 2.2 压测方法

- 客户端：`vllm bench serve --backend openai-chat`。
- 数据集：`random`，固定 `--seed`；`--temperature 0`、`--ignore-eos`，使输出长度可重复。
- 每个场景首轮先做 `1` 个不计时 warmup，随后正式重复 `3` 次；表中数值为正式运行的跨 run 中位数。
- 时延指标来自客户端请求时间戳：TTFT 为首 token 时延，TPOT 排除首 token，ITL 为 token 间隔，E2EL 为请求端到端时延。
- 未启用服务端 profiler / kernel log；未在测试期间运行其他压测。

### 2.3 构建标记

- Kernel 仓库 revision：`ca5a8a285`；工作区是否 dirty：`关闭`。
- 已安装算子库：`/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`，大小 `1,605,361,168` B，mtime `2026-12-01T01:49:02`。

## 3. 吞吐结果

| 场景 | 名义输入/输出 token | 请求数 | 并发 | 有效/计划 run | 实际平均输入/输出 token | 输出 tok/s | 请求/s | 完成/失败 | 峰值并发 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 短上下文 decode / 16 并发 (`short_decode_c16`) | 49/64 | 16 | 16 | 3/3 | 61.0/64.0 | 173.83 | 2.72 | 16/0 | 16 |
| 短上下文 decode / 32 并发 (`short_decode_c32`) | 49/64 | 32 | 32 | 3/3 | 61.0/64.0 | 235.06 | 3.67 | 32/0 | 32 |
| 短上下文 decode / 64 并发 (`short_decode_c64`) | 49/64 | 64 | 64 | 3/3 | 61.0/64.0 | 301.10 | 4.70 | 64/0 | 64 |

## 4. 时延结果

| 场景 | TTFT mean | TTFT P50 | TTFT P90 | TPOT mean | TPOT P50 | ITL P50 | E2EL mean | E2EL P50 | E2EL P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 短上下文 decode / 16 并发 (`short_decode_c16`) | 1,082.03 | 1,139.11 | 1,139.82 | 69.90 | 70.44 | 199.78 | 5,479.03 | 5,524.90 | 5,794.85 |
| 短上下文 decode / 32 并发 (`short_decode_c32`) | 1,694.56 | 1,750.90 | 1,751.54 | 96.16 | 98.47 | 275.34 | 7,760.55 | 7,924.81 | 8,452.31 |
| 短上下文 decode / 64 并发 (`short_decode_c64`) | 2,880.24 | 3,381.01 | 3,383.28 | 147.20 | 146.46 | 399.06 | 12,153.74 | 12,355.96 | 13,129.54 |

> 时延单位均为 ms。TTFT/P90 仅反映对应请求形状的观测值；不同输入和输出长度不应直接混作同一 SLA。

## 5. 重复性

| 场景 | 有效 run | 输出 tok/s (min / median / max) | TTFT P50 ms (min / median / max) | TPOT P50 ms (min / median / max) |
|---|---:|---:|---:|---:|
| 短上下文 decode / 16 并发 (`short_decode_c16`) | 3 | 168.39 / 173.83 / 176.97 | 808.81 / 1,139.11 / 1,164.84 | 69.61 / 70.44 / 71.48 |
| 短上下文 decode / 32 并发 (`short_decode_c32`) | 3 | 232.60 / 235.06 / 236.20 | 1,742.30 / 1,750.90 / 1,828.88 | 97.16 / 98.47 / 100.34 |
| 短上下文 decode / 64 并发 (`short_decode_c64`) | 3 | 297.70 / 301.10 / 307.38 | 3,294.83 / 3,381.01 / 3,441.38 | 145.37 / 146.46 / 149.91 |

## 6. 状态与限制

- 完成时间：2026-12-01T02:33:59+00:00（UTC）。
- 本次表格对应 Graph `开启`、`DLC_SYN_GRAPH_CACHE=1` 的服务路径。
- 4K 及更长 prompt 的 E2EL 主要受 prefill 支配；decode 吞吐应以对应输出长度的结果解读。
- 64 并发可能落入非整除 graph bucket；该成本已包含在实测值中，不另行剔除。
- **本表没有采用 KPool 优化后的性能模型或估算数据**。如需评估优化收益，应另列对照表。

### 失败项

- 无。

## 7. 原始数据

- 结果目录：`log/perf_suite_20261201/final_mtp3_c64/mtp3_c64`
- 汇总 JSON：`log/perf_suite_20261201/final_mtp3_c64/mtp3_c64/summary.json`
- 每个场景的 JSON 和日志位于 `log/perf_suite_20261201/final_mtp3_c64/mtp3_c64/<case_key>/`。

