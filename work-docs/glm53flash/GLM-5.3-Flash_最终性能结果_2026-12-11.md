# GLM-5.3-Flash 最终性能结果

> 测试时间：2026-12-11T08:39:14+00:00（UTC）  
> 状态：测试完成  
> 数据口径：`vllm bench serve` 客户端实测；当前发布路径；**不包含 KPool 优化后的理想值，也未替换生产路径中的该算子**。

## 1. 结论摘要

- 计划场景 `2` 个：通过 `2`、失败/部分失败 `0`、跳过 `0`。
- 短上下文单请求：TTFT P50 `198.32 ms`，TPOT P50 `15.40 ms`，输出吞吐 `57.76 tok/s`。
- 短上下文 8 并发：TTFT P50 `988.85 ms`，TPOT P50 `38.55 ms`，输出吞吐 `154.60 tok/s`。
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
- 每个场景首轮先做 `0` 个不计时 warmup，随后正式重复 `1` 次；表中数值为正式运行的跨 run 中位数。
- 时延指标来自客户端请求时间戳：TTFT 为首 token 时延，TPOT 排除首 token，ITL 为 token 间隔，E2EL 为请求端到端时延。
- 未启用服务端 profiler / kernel log；未在测试期间运行其他压测。

### 2.3 构建标记

- Kernel 仓库 revision：`e810ad0bd`；工作区是否 dirty：`关闭`。
- 已安装算子库：`/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`，大小 `1,427,545,480` B，mtime `2026-12-11T07:29:20`。

## 3. 吞吐结果

| 场景 | 名义输入/输出 token | 请求数 | 并发 | 有效/计划 run | 实际平均输入/输出 token | 输出 tok/s | 请求/s | 完成/失败 | 峰值并发 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 短上下文 decode / 单请求 (`short_decode_c1`) | 49/96 | 1 | 1 | 1/1 | 61.0/96.0 | 57.76 | 0.60 | 1/0 | 1 |
| 短上下文 decode / 8 并发 (`short_decode_c8`) | 49/96 | 8 | 8 | 1/1 | 61.0/96.0 | 154.60 | 1.61 | 8/0 | 8 |

## 4. 时延结果

| 场景 | TTFT mean | TTFT P50 | TTFT P90 | TPOT mean | TPOT P50 | ITL P50 | E2EL mean | E2EL P50 | E2EL P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 短上下文 decode / 单请求 (`short_decode_c1`) | 198.32 | 198.32 | 198.32 | 15.40 | 15.40 | 55.85 | 1,661.25 | 1,661.25 | 1,661.25 |
| 短上下文 decode / 8 并发 (`short_decode_c8`) | 775.93 | 988.85 | 989.28 | 39.08 | 38.55 | 121.13 | 4,488.31 | 4,455.35 | 4,921.87 |

> 时延单位均为 ms。TTFT/P90 仅反映对应请求形状的观测值；不同输入和输出长度不应直接混作同一 SLA。

## 5. 重复性

| 场景 | 有效 run | 输出 tok/s (min / median / max) | TTFT P50 ms (min / median / max) | TPOT P50 ms (min / median / max) |
|---|---:|---:|---:|---:|
| 短上下文 decode / 单请求 (`short_decode_c1`) | 1 | 57.76 / 57.76 / 57.76 | 198.32 / 198.32 / 198.32 | 15.40 / 15.40 / 15.40 |
| 短上下文 decode / 8 并发 (`short_decode_c8`) | 1 | 154.60 / 154.60 / 154.60 | 988.85 / 988.85 / 988.85 | 38.55 / 38.55 / 38.55 |

## 6. 状态与限制

- 完成时间：2026-12-11T08:39:48+00:00（UTC）。
- 本次表格对应 Graph `开启`、`DLC_SYN_GRAPH_CACHE=1` 的服务路径。
- 4K 及更长 prompt 的 E2EL 主要受 prefill 支配；decode 吞吐应以对应输出长度的结果解读。
- 64 并发可能落入非整除 graph bucket；该成本已包含在实测值中，不另行剔除。
- **本表没有采用 KPool 优化后的性能模型或估算数据**。如需评估优化收益，应另列对照表。

### 失败项

- 无。

## 7. 原始数据

- 结果目录：`/root/workspace/work-tests/glm53-flash/results/20261211-083914`
- 汇总 JSON：`/root/workspace/work-tests/glm53-flash/results/20261211-083914/summary.json`
- 每个场景的 JSON 和日志位于 `/root/workspace/work-tests/glm53-flash/results/20261211-083914/<case_key>/`。

