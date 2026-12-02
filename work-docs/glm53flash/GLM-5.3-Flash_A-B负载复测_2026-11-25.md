# GLM-5.3-Flash A/B 负载复测（2026-11-25）

## 1. 测试口径

| 负载 | Prefix | Suffix | 总输入 | Output | 请求/并发 |
|---|---:|---:|---:|---:|---:|
| A 冷 prefill | 0 | 64,000 | 64,000 | 32 | 1 / C1 |
| B 90% 命中 | 57,600（90%） | 6,400 | 64,000 | 32 | 1 / C1 |

- 数据：`vllm bench serve --dataset-name prefix_repetition`，seed `20261102`，greedy。
- 服务：`max_model_len=131072`、`max_num_seqs=8`、`gpu_memory_utilization=0.85`、
  `block_size=256`、MTP=2、`FULL_DECODE_ONLY` graph、prefix-cache、async-scheduling、
  `DLC_SYN_COPY_ASYNC=O3`。
- 缓存：`mamba-prefix-checkpoint-max-per-request=64`、
  `prefix-cache-retention-interval=256`；启动日志 KV budget 24.75 GiB，
  KDA 11.25 GiB、sparse MLA 12.0 GiB、KPool 1.5 GiB。
- B 先发 57,600-token prefix（output=1）预热，再发 64,000-token 正式请求。
- `VLLM_SERVER_DEV_MODE=1` 仅用于 `/reset_prefix_cache`，不影响性能。

## 2. 结果

对照基线：`GLM-5.3-Flash_代表性负载Profile与Host优化_2026-11-22.md`
第 11 节（2026-11-23 复采，A `177.45 s` / B `21.28 s`）。

| 指标 | 旧基线 | 本次 | 变化 |
|---|---:|---:|---:|
| A 冷 64K TTFT | 177.45 s | **112.15 s** | **−36.80%** |
| A TPOT | 93.66 ms | **34.78 ms** | **−62.86%** |
| A E2E | 180.35 s | **113.23 s** | **−37.22%** |
| B 90% TTFT | 21.28 s | **13.78 s** | **−35.22%** |
| B TPOT | 91.33 ms | **36.00 ms** | **−60.58%** |
| B E2E | 24.11 s | **14.90 s** | **−38.20%** |

补充：

- A 输出吞吐 `0.283 tok/s`，总 token 吞吐 `565.6 tok/s`。
- B 输出吞吐 `2.147 tok/s`，总 token 吞吐 `4,297.9 tok/s`。
- B 同请求再发一次（64K 全命中）：TTFT `1.036 s`、TPOT `36.97 ms`、
  E2E `2.18 s`，服务端测得命中 `99.58%`（`63,744 / 64,012`）。
  这是“B 的 suffix 也已缓存”的 hot-hot 参考，不计入 B 90% 口径。

## 3. 解读

- A/B 的 TTFT 下降约 35–37%，与 KPool 64K 优化的 replay 结果
  （prefill T=4096 `3.35×`、T=2560 `3.30×`）以及 KDA chunk 32 的
  `2.05×` 一致；64K 冷 prefill 仍由 KPool + KDA chunk 主导。
- TPOT 从约 92 ms 降到约 35–36 ms，说明 decode 路径也明显受益：
  除 KPool decode `2.53×` 外，本次基线还包含远端 GDN metadata
  复用/批量化优化（`a54d087`、`51bc3e4`、`a8049e9`）。
- B 的 TTFT 13.78 s 对应 6.4K suffix prefill；再次请求全命中后降到 1.036 s，
  符合 prefix-cache 预期。
- 服务日志无 ERROR/Traceback/synError/bad_vld_base/NaN；测试后 8 卡均
  `Halted/PASS`。

## 4. 口径说明

- 本次结果包含三层变化：KPool 64K 优化、KDA chunk32、GDN metadata 优化；
  不是只切换单一 kernel 的严格 A/B。
- 旧基线来自 2026-11-23，缓存参数与当前 `N=64` 不完全相同；TTFT/E2E 的
  量级对比可用，但不能把全部差异归因到某一个算子。
- 老 baseline 的 B 是 57.6K warm + 6.4K suffix 的同一口径；本次 B 使用相同
  构造，未把 hot-hot 的 1.036 s 混入。

## 5. 产物

```text
/root/workspace/log/ab_rerun_20261125/
  A/result.json
  A/bench.log
  B/result.json
  B/bench.log
  B_warm/result.json
  B_metrics/result.json
  summary.json
  service2.log
```

服务启动脚本：`work-tests/glm53-flash/start_ab_load_20261125.sh`  
测试驱动：`work-tests/glm53-flash/run_ab_load_20261125.py`  
B 命中率复核：`work-tests/glm53-flash/run_b_hit_metrics_20261125.py`
