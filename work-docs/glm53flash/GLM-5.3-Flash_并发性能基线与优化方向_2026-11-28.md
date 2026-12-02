# GLM-5.3-Flash 并发性能基线（2026-11-28）

范围：最新 release 栈（RT ABI 4.0.0、kernel 40e321847 / pytorch a50881d06b /
vllm 169b91900c / vllm-cl 0b79cb5），生产 graph 配置，2K 输入 / 256 输出。
关联：`GLM5.3 GDN metadata cache与per-group SlotMappingMode优化.md`

---

## 1. 口径与前提（重要）

1. **MTP + 并发 >1 目前输出损坏**（spec 行 NaN，见
   `GLM-5.3-Flash_MTP_并发损坏_问题清单与复现指南_2026-11-28.md`）。
   因此：
   - **并发扩展性只用 no-MTP 数据**；
   - **MTP 只用 C1 的 TPOT/step 数据**；
   - MTP C>1 的吞吐/接受率不可用于结论（本次仅记录时序）。
2. `vllm bench` 的 TPOT 含排队/prefill 交错影响；本文同时给出服务日志里
   **每个 iteration 的 elapsed time 中位数**，作为“单步时间”口径。
3. 配置：`max_model_len=131072`、`max_num_batched_tokens=4096`、
   `max_num_seqs=8`、`gpu_memory_utilization=0.85`、`FULL_DECODE_ONLY` graph、
   prefix cache 开、async scheduling 默认、`temperature=0 --ignore-eos`。

---

## 2. 基线数据

### 2.1 no-MTP（有效数据）

| 并发 | TTFT | TPOT(bench) | 单步中位数 | 输出吞吐 |
|---:|---:|---:|---:|---:|
| 1 | 2.62 s | 36.00 ms | **34.9 ms** | 21.69 tok/s |
| 2 | 2.68 s | 43.04 ms | **41.0 ms** | 37.37 tok/s |
| 4 | 3.68 s | 57.41 ms | **49.1 ms** | 55.72 tok/s |
| 8 | 5.94 s | 83.10 ms | **63.2 ms** | 75.22 tok/s |

- 吞吐 C8/C1 = **3.47x**；单步时间 C8/C1 = **1.81x**。
- 线性拟合 `step = fixed + n × per_token`（n 为 batch 内 token 数）：
  **fixed ≈ 30.9 ms，per_token ≈ 4.0 ms**。
  → C8 时固定开销仍占 49%。

### 2.2 MTP=3（C1 有效；C>1 输出损坏，仅时序）

| 并发 | TPOT(bench) | 单步中位数(gen_tokens) | acc_len | 备注 |
|---:|---:|---:|---:|---|
| 1 | 22.84 ms | **59.8 ms**（4 token） | 2.74 | 有效 |
| 2 | 21.64 ms | 56.9 ms（8 token） | 3.94 | 接受率虚高（损坏） |
| 4 | 43.19 ms | 88.9 ms（16 token） | 2.80 | 仅时序 |
| 8 | 75.20 ms | 138.2 ms（32 token） | 2.79 | 仅时序 |

- MTP C1：一步 59.8 ms 产出 4 个 draft/verify token，实际提交约 2.74 个，
  折算 TPOT ≈ 21.8 ms（与 bench 22.84 一致）。
- 拟合（MTP）：**fixed ≈ 48.6 ms，per_token ≈ 2.8 ms**。

### 2.3 关键对比

| 指标 | no-MTP | MTP=3 | 差异 |
|---|---:|---:|---|
| 固定开销/步 | 30.9 ms | **48.6 ms** | **+17.7 ms** |
| 每 token 设备成本 | 4.0 ms | 2.8 ms | −1.2 ms（4 token 摊薄） |
| C1 有效 TPOT | 36.0 ms | 22.8 ms | 1.58x 更快 |

结论：**MTP 的收益来自每 token 成本降低，但代价是每步多 17.7 ms 固定开销**。
这才是 spec decode 在低并发下最值得优化的部分，也正是 GDN metadata /
proposer 路径所在。

---

## 3. GDN metadata cache + per-group SlotMappingMode 的定位

该优化（vllm-cl `6617b62`，已在当前树中）做两件事：

1. 复用 spec decode 的静态 metadata（`spec_sequence_masks`、
   `spec_query_start_loc`、`spec_token_indx`），只每步刷新
   state page / accepted count；
2. 让 Mamba/GDN group 使用 `SlotMappingMode.NONE`，避免生成无意义的
   token→KV-slot 映射；mode 变化时重建 InputBatch。

它直接作用于上表里的 **MTP 固定开销**（host staging、metadata build、
InputBatch 重建、无效 slot buffer）。文档自述“只有 CPU contract 验证，
没有真实设备/端到端数据”，因此下一步就是补齐这部分测量。

---

## 4. 优化方向（按优先级）

### P0：把 MTP 固定开销 48.6 ms 拆开测

1. host gap：`step_time − device_kernel_time`（用 `--kernel-log` 的
   cycles 或 torch profiler）。历史数据（2026-11-25）显示 MTP host gap
   约 24 ms/step，no-MTP 约 4.7 ms。
2. metadata 次数/耗时：`try_build_spec_metadata` 调用次数、
   static cache hit/miss、H2D/D2D copy 次数。
3. proposer 侧：`propose` 的 Python 时间、draft step 次数、额外 kernel 数。

判据：如果 host gap 仍 >20 ms，说明静态缓存收益有限，需要继续减少
每步 Python/kernel launch 次数；如果 host gap 已降到 <10 ms，
则固定开销主要来自 device 侧（allreduce / 小 kernel）。

### P1：减少 MTP 每步固定成本

- 扩大 graph 覆盖面：目前只覆盖 decode verify；proposer 的 metadata
  staging / drafter 若仍在 graph 外，会贡献固定 host 时间。
- 减少每步 kernel 数：drafter MoE（bf16，288 expert）与 target W4A16 MoE
  各自一次；可评估 drafter 与 target 的 kernel 融合/并发提交。
- 静态 metadata 缓存命中率：non-uniform query、padding bucket 变化会
  invalidate；可统计实际 hit rate（多请求 2K 场景应接近 100%）。
- InputBatch 重建：per-group slot mode 已避免无意义 mapping；确认
  geometry 不变时不再重建（日志/计数）。

### P2：降低 no-MTP 每 token 成本（4.0 ms/token）

按 2026-11-25 decode 热点：allreduce ~17%、W4A16 MoE ~15%、
mhc_pre ~15%、mm_ah_8_rhsT ~9%、KDA recurrent ~7.4%、reshape ~7%。
- allreduce：TP8 下每步一次，检查是否可与下一层计算重叠（硬件不支持
  计算/通信重叠，只能减少等待，如 root-critical 优化）。
- mhc_pre/post：新 kernel 已有两-token 优化路径（注意 1K 精度回退）。
- reshape_offset 系列：host/launch 开销，可考虑合并。

### P3：评测与门禁

- 将 2K/256、C1/2/4/8 的 no-MTP 矩阵 + MTP C1 纳入每次发布对比；
- MTP 并发在正确性修复前只记录时序，不进吞吐结论；
- 修复 spec 混批 NaN 后，重跑同一矩阵，给出 MTP C1..C8 的有效数据。

---

## 5. 复现

```bash
# no-MTP 基线
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 > log/perf_baseline/service.log 2>&1 &

python3 work-tests/glm53-flash/run_concurrency_perf_20261128.py \
  --input-len 2048 --output-len 256 --concurrency 1,2,4,8 \
  --out log/perf_baseline/nomtp_2k --label "no-MTP 2K/256"
```

MTP 基线：启动时加
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`，
只取 C1 的 TPOT 与单步时间；C>1 仅做时序参考。

单步时间口径（服务日志）：

```bash
rg -o "([0-9]+) generation tokens, iteration elapsed time: ([0-9.]+) ms" \
  log/perf_baseline/service.log | awk '{print $1, $NF}' | sort -n | uniq -c
```

原始结果：`log/perf_baseline_20261128/{nomtp_2k,mtp3_2k}/`。
