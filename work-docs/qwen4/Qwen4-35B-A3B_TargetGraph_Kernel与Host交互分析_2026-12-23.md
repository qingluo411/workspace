# Qwen4-35B-A3B Target Graph Kernel 与 Host 交互分析

2026-12-23 UTC 更新。本文回答两个问题。

1. 主模型 Graph 的耗时随 M 行数增加时，哪些 kernel 类别最可能成为增长来源。
2. Qwen4 执行路径中是否存在 D2H、H2D 或 Host 等待影响 Graph 性能。

模型使用 `/data/models/Qwen4-35B-A3B`。本轮设备数据来自四张 TYD、TP4、BF16、插件 `cd7e8d178ccfb24c66faf892d0593dc301fd98be`，其余组件版本见对应实验目录的 `manifest.json`。

## 1. 结论摘要

- 关闭 MTP 的四并发 fast Target Graph 约 **49.4 ms**，对应 4 行。
- MTP1、MTP2、MTP3 的四并发 Target Graph 分别约 **83.3、106.5、131.3 ms**，对应 8、12、16 行。
- 普通解码扩展到同样的行数后，M=4、8、12、16 的 Target Graph 分别约 **49.9、72.3、94.0、112.4 ms**。行数增加解释了主要的耗时增长。
- 同一 M 下，MTP 验证路径仍比普通解码多出额外成本。M=12 时 MTP2 比普通解码多约 12.7 ms，M=16 时 MTP3 比普通解码多约 19.2 ms。这部分包含 GDN 验证、候选状态和验证元数据路径，不能归因给单个 kernel。
- fast C4 旧版完整 Synapse kernel 日志显示，MoE、MatMul、GDN recurrent 三类合计约占设备周期 **64.6%**。它们是下一步按 M 分解的优先对象。
- Target Graph Replay 本身只调用设备 Graph，不重复执行 Python 模型路径，也没有直接的 Host D2H/H2D。
- Graph 前存在大量小型 H2D 元数据提交。`QWEN4_SYNC_METADATA` 已将主机输入准备从约 4.8–6.1 ms 降到约 0.96–1.05 ms，Target Graph 设备耗时基本不变。
- MTP 的 `ids.cpu()` 位于 Target Graph 之后。原始 profile 中主机 `readback()` 约 104–107 ms，而对应设备流区间仅约 0.21–0.24 ms。这个大区间主要是等待 Target Graph 完成，实际 D2H 搬运约 0.2 ms。
- 长上下文稀疏路径另有真实的页表 D2H/H2D。短上下文 M≤2051 的本轮 Target Graph 数据没有进入该路径。

## 2. M 行数与 Target Graph 设备耗时

M 定义为一次 Target 前向实际处理的行数。普通解码每个请求 1 行，MTP 深度为 d 时每个请求验证 d+1 行。令 B 为活跃请求数，W 为验证宽度，则 M=B×W。

数据来自 `data/qwen4-integration/graph-rows-261223-HpugFh/`。每个模式使用相同 128 token 合成提示，每个形状跑两轮，每步通过 `torch.dlc.Event(enable_timing=True)` 记录 Target Graph Replay。只统计稠密解码的稳定步骤，四卡使用同一批次，表中一次步骤不会把四卡计数相加。

| 模式 | W | B=1 | B=2 | B=3 | B=4 |
|---|---:|---:|---:|---:|---:|
| fast，关闭 MTP | 1 | 33.67 | 38.22 | 47.11 | **49.42** |
| MTP1 | 2 | 41.83 | 55.80 | 69.97 | **83.38** |
| MTP2 | 3 | 48.68 | 68.52 | 88.92 | **106.61** |
| MTP3 | 4 | 55.34 | 80.95 | 106.44 | **131.59** |

单位为 ms。表格中 MTP 的四并发目标图分别处理 8、12、16 行。由此可见，约 106 ms 是 MTP2 四并发一次验证 12 行的结果。普通 fast 四并发一次只处理 4 行，约 49 ms。

为了固定 M 行数，另建普通解码 16 槽服务并捕获 1–16 行图。相同服务中的对照如下。

| M | 普通解码 | MTP1 | MTP2 | MTP3 |
|---:|---:|---:|---:|---:|
| 4 | 49.92 | 55.80，B=2 | — | 55.34，B=1 |
| 8 | 72.34 | 83.38，B=4 | — | 80.95，B=2 |
| 12 | 93.95 | — | 106.61，B=4 | 106.44，B=3 |
| 16 | 112.42 | — | — | 131.59，B=4 |

同 M 比较仍显示验证路径有额外成本，但行数是主导因素。以 M=12 为例，MTP2 比普通解码多约 12.7 ms。MTP1、MTP2、MTP3 分别对四个 B 点做线性拟合，仅用于量级判断。

| 模式 | 每增加一行的拟合耗时 | 固定项 |
|---|---:|---:|
| fast | 约 5.61 ms | 约 28.07 ms |
| MTP1 | 约 6.93 ms | 约 28.07 ms |
| MTP2 | 约 6.47 ms | 约 29.57 ms |
| MTP3 | 约 6.34 ms | 约 29.97 ms |

拟合点只有四个，且 MTP 与 fast 走的 GDN、验证元数据和状态路径不同。该表用于判断趋势，不是逐 kernel 的因果分解。

## 3. fast C4 的 kernel 周期基线

现有完整 Synapse kernel cycle 日志只覆盖 fast C4，路径为

`data/qwen4-integration/hc-wheel-261222-ZYlHDz/final/profile-klog-c4-090349-kernel-log/`

每个 worker 解析出 2,774 次 kernel launch，完整图设备周期中位数约 75.98–78.93 M cycles。按 TYD 1.5 GHz 换算，四卡平均约 51.95 ms，与 graph-rows 的 fast C4 Target Replay 49.4 ms 同量级。以下为四卡平均类别数据。

| Kernel 类别 | launches / graph | 平均 cycles / graph | 周期占比 | 约耗时 |
|---|---:|---:|---:|---:|
| MoE | 40 | 18.80 M | 24.13% | 12.54 ms |
| MatMul | 525 | 16.16 M | 20.70% | 10.78 ms |
| GDN recurrent | 30 | 15.39 M | 19.75% | 10.26 ms |
| reshape_offset | 70 | 5.46 M | 7.01% | 3.64 ms |
| strided_get | 30 | 4.67 M | 5.99% | 3.11 ms |
| TP 通信 | 83 | 4.15 M | 5.32% | 2.77 ms |
| slice | 349 | 3.48 M | 4.46% | 2.32 ms |
| conv1d | 30 | 2.39 M | 3.07% | 1.59 ms |
| HC | 242 | 1.62 M | 2.08% | 1.08 ms |
| other | 1,375 | 5.80 M | 7.45% | 3.86 ms |

MoE、MatMul 和 GDN recurrent 合计约 64.6%。它们应优先进行 M=4、8、12、16 的逐 kernel cycle 对照。布局类 kernel 的单项占比较小，但 reshape、strided_get、slice 合计约 17.5%，可能会随 M 线性累积。

当前没有 MTP1/2/3 的同格式 kernel cycle 日志。因此不能把上表的 fast 类别周期直接外推到 MTP，也不能声称某个 kernel 已经是 MTP2 的唯一根因。MTP 的 106.6 ms 目前只有 Target Graph 总设备跨度和主机时间线证据。

生成 fast 类别摘要的命令如下。

```bash
python work-tests/qwen4/framework_cycles.py \
  data/qwen4-integration/hc-wheel-261222-ZYlHDz/final/profile-klog-c4-090349-kernel-log/syn_3074414.ansi \
  --offset 8000000000 --mib 96 --min-launches 1000
```

## 4. 执行路径中的 H2D、D2H 与 Host 等待

### 4.1 Graph 前的 H2D

`DLCModelRunner._prepare_inputs()` 在每次 Target Graph 前提交多项 Host 到 DLC 的小型复制。底层 `CpuGpuBuffer.copy_to_gpu()` 使用 pinned CPU memory 与 `non_blocking=True`，复制本身是异步提交，但每步会产生多次小传输和队列依赖。

常见项目包括

- block table
- input_ids
- query_start_loc
- discard mask
- accepted token counts
- request indices
- query positions
- scheduled token counts
- positions 和 seq_lens
- slot mapping
- draft metadata

原始 MTP2 profile 的 `_prepare_inputs` 为每卡约 4.8–6.1 ms。开启 `QWEN4_SYNC_METADATA` 后降至约 0.96–1.05 ms，而 Target Replay 仍约 107 ms。这说明该优化降低的是 Graph 前的主机准备和 H2D 提交开销，没有减少 Graph 内主体计算。

`DecodeBuffers.prepare()` 和 `ProposalBuffers.stage()` 主要是 DLC 设备到 DLC 设备的缓冲复制，不能归类为 Host H2D。它们在 Graph 外，但不涉及 CPU。

### 4.2 Target Graph 后的 D2H

同步 MTP2 的 `readback.py` 在采样后执行

```python
host = ids.cpu()
```

随后 CPU 侧用 NumPy 计算第一个拒绝位置。已有事件对照为

| 区间 | 原始 MTP2 |
|---|---:|
| 主机 `readback()` 调用 | 104.4–107.2 ms |
| 对应设备 readback 流区间 | 0.214–0.241 ms |

因此不能把主机 `readback()` 区间当作 D2H 带宽成本。它主要在等待之前尚未完成的 Target Graph。实际 D2H 复制约 0.2 ms。

### 4.3 accepted count 和 draft ID

`_update_states_after_model_execute()` 会把 accepted counts 异步复制到 pinned CPU Tensor 并记录 Event。下一步 `_prepare_inputs()` 在未命中 `_qwen4_host_counts_ready` 时调用 Event synchronize 和 `_sync_dlc_async_host_copies()`，形成窄范围 Host wait。

Draft ID 使用独立 copy stream。流程包含 `wait_stream(default_stream)`、non-blocking D2H、Event record，以及首次消费时的 Event synchronize 和 `.tolist()`。候选 profile 中 draft copy 总跨度约 4.07–4.29 ms，其中等待生产流约 3.86–4.08 ms。该区间的主要成本是等待草稿 Graph 完成，而非 CPU 复制带宽。

异步路径还有以下 Host 交互

- `AsyncSegments` 通过 `torch.cat(...).cpu()` 回读纠正后的起点和真实 ID。
- valid sampled token count 使用独立 D2H stream 和 Event。
- `AsyncGPUModelRunnerOutput` 延迟复制 sampled IDs 和 logprobs，`get_output()` 时等待。
- 通用 `_to_list()` 使用 pinned CPU copy 和 Event synchronize。

常规稳态 Target Graph 路径没有无条件的全局 `torch.dlc.synchronize()`。代码中的全局同步主要出现在初始化、dummy/profiling、图捕获内存估算和明确的 encoder 计时分支。稳态解码主要是上面的窄范围 Event wait。

### 4.4 长上下文稀疏路径

当上下文超过 2,051 并进入 SparseReplay 时，存在真实的页表 D2H/H2D。

- `sparse_replay.py:_stage_offsets()` 和 `sparse.py:page_offsets()` 读取 `source[:len(ends), :pages].cpu().int()`。
- CPU 侧建立物理 offsets 后，再通过 `self.offsets[layer].copy_(offsets)` 写回 DLC。
- SparseReplay 还会更新 `ready`、`group_rows`、`limits`、`live_pages`、`lengths` 等设备元数据。
- QSA 稀疏选择路径会构造 CPU `arange`、page table、bounds 和 lengths，再 `.to(device)`。

本轮 M≤2051 的 Target Graph 数据没有执行 SparseReplay，因此 100 ms 级 MTP Target Graph 数字不包含这些长上下文 D2H/H2D。`QWEN4_REUSE_PAGE_OFFSETS` 只在页表签名不变时复用，发生页重映射、请求重排或有效页数变化时仍需刷新。

## 5. 下一步测量方案

### 5.1 逐 kernel M 扫描

使用 `DLC_SYN_PROF_DIR`、`DLC_SYN_PROF_CYCLE=1` 和运行时 per-kernel trace，对 fast、MTP1、MTP2、MTP3 分别采集 M=4、8、12、16。每档至少保留稳定步骤两次，按 Target Graph 事件窗口切分 runtime trace。目标表字段如下。

| 字段 | 说明 |
|---|---|
| kernel name | 运行时 kernel 名称 |
| launch count | 每个 Graph 的 launch 次数 |
| cycles median | 四卡每卡周期及跨卡最大值 |
| cycles / M | 行均摊周期 |
| M slope | 相邻 M 的增量 |
| bytes / M | 若 runtime trace 有访存字段则记录 |
| overlap | 与 TP 通信或其他 stream 的重叠 |

优先观察 MoE、MatMul、GDN recurrent、allreduce、reshape_offset、strided_get、slice 和 conv1d。需要把 `custom_*` 设备布局 kernel 与真正 Host D2H/H2D 分开统计。

### 5.2 Host 交互单项计时

在 profiling 副本中给以下位置包 DLC Event 和单调 Host 时间，不进入正式性能包。

- `CpuGpuBuffer.copy_to_gpu()`，按 buffer 名称记录 H2D 提交和设备完成跨度。
- `readback.py:ids.cpu()`，分开记录 Host 调用、设备复制和等待前序 Graph 的时间。
- accepted count Event record、Event synchronize 和 `_sync_dlc_async_host_copies()`。
- draft copy stream 的 `wait_stream`、D2H copy、Event synchronize。
- `SparseReplay._stage_offsets()`、`page_offsets()` 和每个 `.to(device)`。

每项需要同时保存 Host submit、设备完成、Event wait 三个时间，避免把等待前序 Graph 误算成传输时间。

### 5.3 近期优化方向

1. 继续减少 MTP 验证路径中的小 M kernel 低效，优先 MoE、GDN recurrent、MatMul。
2. 让 accepted count 和 draft ID 的消费尽量延后到真正需要 Host 数据的位置，保持事件所有权。
3. 对长上下文复用页表 offsets，减少不必要的 page-table D2H/H2D。
4. 评估将验证回读、accepted count 和草稿元数据做成算子团队负责的设备侧融合算子。
5. 保留纯 Host 元数据处理和设备 Graph 的独立回退路径，避免把诊断计时逻辑带入正式部署。
