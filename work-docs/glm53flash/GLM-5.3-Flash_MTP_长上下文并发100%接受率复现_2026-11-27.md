> **更正（2026-11-28）**：本文原结论「100% 是 random 数据集诱导」不完整。
> 后续排查确认，并发 batch 下 MTP 的 spec-decode 行会损坏（layer0 输出 NaN），
> 输出退化后才出现 100% 接受率。详见
> `GLM-5.3-Flash_MTP_100%接受率_服务侧根因排查_2026-11-27.md`。

# GLM-5.3-Flash MTP 长上下文 + 并发 100% 接受率复现

日期：2026-11-27  
范围：GLM-5.3-Flash-Mix、TP=8、MTP=3、`random` benchmark 数据集、32K/256K/512K 上下文

## 1. 结论

1. **已复现**：32K/C4 与 256K/C2 在 `random` 数据集上都能出现
   `acceptance length = 4.00`、`acceptance rate = 100%`，三个 draft 位置的
   per-position acceptance 全为 `1.000`。
2. **不是 MTP verify 或并发 batch 的 bug**：同一 256K 输入、同一 seed 下，
   C1 也是 `4.00 / 100%`。并发只改变调度重叠，不改变接受率。
3. **根因是 benchmark 数据**：vLLM 的 `random` 数据集按
   `(offset + index + arange(input_len)) % vocab_size` 生成 token，prompt 主体是
   连续递增 token。长上下文里模型学会“下一个 token = 上一个 + 1”，MTP draft
   自然全部命中。100% 是数据诱导出的局部吸引子，不是模型真实投机能力。
4. **是否触发 100% 依赖 seed/prompt**：32K C1 seed 20261110 为 `2.49`，
   32K C4 seed 20261114 为 `2.60`；32K C4 seed 20261112 才是 `4.00`。
   因此不能把“32K”或“C4”本身当成触发条件。
5. **长上下文启动有独立问题**：256K/512K + graph 初始化会在 DLC
   `timed out waiting for CQE` 处卡死（默认 600 s），并把部分卡留在
   `torch.dlc.empty_cache()`。需要先 `cltechpd_clnt -s --full` 软复位；
   本次 256K/C2 最终用 eager 模式启动成功。512K/C2 的 eager 容量启动也已
   验证成功（4,096 blocks、1,048,576 tokens、2.00x、29.42 GiB），但未跑完整
   512K 生成。

## 2. 复现配置

### 2.1 32K graph 基线

```text
max-model-len=131072, max-num-batched-tokens=4096, max-num-seqs=8
gpu-memory-utilization=0.85, FULL_DECODE_ONLY, async scheduling
mamba-cache-mode=align, prefix-cache-retention-interval=256
mamba-prefix-checkpoint-max-per-request=64
speculative-config: method=mtp, num_speculative_tokens=3
```

### 2.2 256K eager 配置

```text
max-model-len=262144, max-num-batched-tokens=4096, max-num-seqs=2
gpu-memory-utilization=0.95, --eager, --no-async-scheduling
mamba-cache-mode=align, prefix-cache-retention-interval=256
mamba-prefix-checkpoint-max-per-request=205
speculative-config: method=mtp, num_speculative_tokens=3
```

启动结果：

```text
DLC cache budget: total=15.85 GiB
mamba_blocks=512, mamba_reserved=9.10 GiB
token_blocks=2048, token_per_block=3.422 MiB
GPU KV cache size: 524,288 tokens, 2,048 blocks
Maximum concurrency for 262,144 tokens per request: 2.00x
```

## 3. 复现结果

| 场景 | 数据 | 输入 | 并发 | 输出 | Acc. length | Acc. rate | TTFT | TPOT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32K C1 seed 20261110 | random | 32,768 | 1 | 512 | 2.49 | 49.5% | 43.30 s | 26.68 ms |
| 32K C4 seed 20261114 | random | 32,768 | 4 | 512 | 2.60 | 53.3% | 122.01 s | 173.71 ms |
| 32K C1 真实文本 | 仓库文档 | 32,768 | 1 | 512 | 2.70 | 56.7% | 43.57 s | 24.48 ms |
| **32K C4 seed 20261112** | random | 32,768 | 4 | 128 | **4.00** | **100%** | 66.21 s | 211.32 ms |
| **256K C2 seed 20261112** | random | 261,568 | 2 | 512 | **4.00** | **100%** | 790.85 s | 559.29 ms |
| **256K C1 seed 20261112** | random | 261,568 | 1 | 64 | **4.00** | **100%** | 2.22 s* | 32.17 ms |

`*` 256K C1 命中了上一轮 C2 请求 0 的 prefix cache，TTFT 不代表冷 prefill；
本轮只用于 acceptance 对照。

256K/C2 的 bench 汇总还显示：

```text
Mean TTFT 790.85 s, P90 TTFT 1009.55 s, P99 TTFT 1058.76 s
Mean E2E 1076.65 s
Output throughput 0.947 tok/s
Total token throughput 484.79 tok/s
Acceptance length 4.00, rate 100%, per-position 1.000/1.000/1.000
```

## 4. 数据根因

### 4.1 生成逻辑

`vllm/vllm/benchmarks/datasets/datasets.py` 的 `RandomDataset` 明确写着：

```text
(offset + index + arange(input_len)) % vocab_size
```

实际代码：

```python
inner_seq = allowed_tokens[
    (offset + index + np.arange(input_len)) % len(allowed_tokens)
].tolist()
```

于是 prompt 主体基本是连续递增的 token id。用模型 tokenizer 重放生成逻辑后：

| 输入长度 | `next == prev + 1` 比例 | 最长连续 `+1` run |
|---:|---:|---:|
| 2K | 84.4% | 118 |
| 10K | 84.6% | 154 |
| 32K | 80.9%–85.0% | 162–2835 |

32K 上下文包含了大量“整数递增”样本，模型可以稳定归纳出该规则。一旦生成
进入 `+1` 轨迹，后续 draft 也继续 `+1`，MTP 的 3 个 draft token 全部命中，
形成 100% 接受。

### 4.2 为什么不是并发

- 256K C2 的 decode 请求在 `Running: 2 reqs` 时就是 `4.00 / 100%`；
- 同一 seed 的 256K C1 也是 `4.00 / 100%`；
- 32K C4 换 seed 20261114 后降到 `2.60 / 53.3%`；
- 真实仓库文本 32K C1 为 `2.70 / 56.7%`。

因此并发只是让“一个请求 decode、另一个请求 prefill”的混合 batch 出现，
并没有改变模型对算术序列的接受行为。此前并发矩阵里 32K C4/C8 的 TPOT
不能用于扩展性判断，原因就在这里。

## 5. 长上下文启动与 prefill 观察

### 5.1 graph 启动卡死

- 512K/C2、256K/C2、256K/C1 在 `FULL_DECODE_ONLY` 下都停在
  `Wrapping MTP drafter model with DLC full CUDA graph wrapper` 之后；
- 约 600 s 后出现
  `Fatal error in asynchronous completion progress: timed out waiting for CQE`；
- 之后 5 张卡卡在 `torch.dlc.empty_cache()`，后续启动会在
  `init_device` 处空转；
- 执行 `cltechpd_clnt -s --full` 对 8 卡软复位后，256K/C2 **eager** 首次启动成功。

当前可用结论：长上下文（>128K）+ graph + MTP 的初始化路径仍有问题；
eager 是可工作的规避路径，但不是性能路径。

环境备注：本机当前 `cltech0/version` 上报 `Driver Version_v26.2.10`，
与 AGENTS 基线记录的 `v26.0.1` 不一致。CQE 超时是否与驱动版本相关尚未隔离；
同一个 32K graph 服务可以正常启动，说明不是全链路不可用。

### 5.2 容量

256K×C2 共 524,288 token，占用：

```text
KDA state    9.098 GiB
sparse MLA   6.000 GiB
KPool pool   0.750 GiB
合计        15.85 GiB
```

512K×C2 的 eager 容量启动也已验证：

```text
DLC cache budget: total=29.42 GiB
mamba_blocks=896, mamba_reserved=15.92 GiB
token_blocks=4096, token_per_block=3.422 MiB
GPU KV cache size: 1,048,576 tokens, 4,096 blocks
Maximum concurrency for 524,288 tokens per request: 2.00x
```

因此 512K/C2 的容量本身可行；graph 模式失败发生在进入 KV 分配之前，
不是 cache 不够。本次 512K 只做启动检查，未跑完整生成。

### 5.3 prefill 与 decode

- `max-num-batched-tokens=4096` 下，chunked prefill 一次只推进一个请求；
  两个请求的 prefill 基本串行，C2 的重叠主要发生在“一个 decode、一个 prefill”。
- 256K prefill 的 chunk 时间从约 6 s 涨到约 11 s，单请求 TTFT 约 13 min。
- 纯 decode 阶段（service log）：

| 同时 decode 请求数 | iteration | tokens/step | 折算 |
|---:|---:|---:|---:|
| 1 | 135.3 ms | 4 | 33.83 ms/token |
| 2 | 132.4 ms | 8 | 16.55 ms/token |

也就是说，256K 下 C2 的 decode 批处理几乎线性翻倍；bench 的
`TPOT 559 ms` 主要被 prefill/decode 重叠和排队拉高，不是 decode kernel 变慢。

## 6. 建议

1. **MTP acceptance 评测禁用 `random` 数据集做长上下文基线**。至少使用固定
   真实 prompt 集；`prefix_repetition` 的 100% acceptance 也不能作为吞吐基线。
2. 长上下文并发测试先区分 prefill 和 decode：TTFT、纯 decode iteration、
   `target_step = TPOT × acceptance_length` 分开报。
3. 长上下文 graph 启动失败后，先确认没有残留进程，再
   `cltechpd_clnt -s --full`；否则后续尝试会卡在 `empty_cache()`，看起来像配置问题。
4. 在 graph 初始化问题修复前，256K/512K 验证用 `--eager` 先拿到数值与
   acceptance 结论，性能结论另算。

## 7. 产物

- 32K graph 对照：
  `log/mtp_accept_repro_20261127/{rand32k_c1,rand32k_c4,real32k_c1}/result.json`
- 32K 精确复现：
  `log/mtp_accept_repro_256k_c2_eager_reset_20261127/rand32k_c4_seed20261112/result.json`
- 256K/C2：
  `log/mtp_accept_repro_256k_c2_eager_reset_20261127/rand256k_c2_v2/result.json`
- 256K/C1：
  `log/mtp_accept_repro_256k_c2_eager_reset_20261127/rand256k_c1_v2/result.json`
- 256K 服务日志：
  `log/mtp_accept_repro_256k_c2_eager_reset_20261127/service.log`
- 512K/C2 eager 启动检查：
  `log/mtp_accept_512k_c2_eager_startcheck_20261127/service.log`
- 数据集重放脚本：
  `work-tests/glm53-flash/make_real_long_prompts_20261127.py`
- 32K 对照脚本：
  `work-tests/glm53-flash/run_mtp_accept_repro_20261127.py`
- 长上下文复现脚本：
  `work-tests/glm53-flash/run_mtp_accept_longctx_20261127.py`
