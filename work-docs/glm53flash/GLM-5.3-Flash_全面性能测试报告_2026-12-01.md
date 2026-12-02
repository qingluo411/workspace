# GLM-5.3-Flash 全面性能测试报告（2026-12-01）

> 环境：TYD ×8 / TP=8 / 驱动 `v26.0.1`；Graph `FULL_DECODE_ONLY`；MTP=3（另有 no-MTP 对照）；
> kernel `ca5a8a285`（含 kpool64K、KDA c32、MoE prefill、sparse-attn KV、mhc_pre prefill 优化）、
> vllm `6500b5d91d`、vllm-cl `71443f2`。
> 口径：`vllm bench serve` 客户端实测；每 case 1 次 warmup + 3 次重复取中位数；
> 本轮矩阵默认 **关闭 prefix cache**（冷 prefill），cache 专项单独一节。

---

## 1. 正确性（P0）

| 项 | 结果 |
|---|---|
| MTP C2 / C4 / C8 探针（24 token + logprobs） | 2/2、4/4、8/8 全 200 |
| 6,785-token prompt | 正常，无 NaN/`!` |
| 服务日志 `Out of range float values` | 0 |
| Op 级：sparse MLA 8、KDA c32 17、MoE 2、fused ops 20、mhc_pre 8（kernel 自测） | 全 PASS |

> 注：prefix cache 命中会改变首个输出的数值路径（11-30 实测：冷跑 md5 与缓存命中不同，
> 但命中后的多次运行彼此一致）；对正确性无影响，但严格逐 token 对比时需固定 cache 状态。

## 2. MTP=3 冷 prefill 矩阵（cache off）

| 场景 | 输出 tok/s | TTFT P50 (ms) | TPOT P50 (ms) |
|---|---:|---:|---:|
| short C1 (49/96) | 38.62 | 199.01 | 24.09 |
| short C2 | 62.03 | 364.37 | 26.00 |
| short C8 | 126.39 | 1,045.23 | 47.91 |
| medium C1 (860/64) | 28.31 | 699.25 | 24.78 |
| medium C8 | 58.20 | 3,725.98 | 72.94 |
| 1K TTFT | 7.22 | 915.84 | 26.46 |
| 4K prefill (3610/8) | 3.00 | 2,477.62 | 26.82 |
| 8K TTFT | 1.46 | 5,350.37 | 17.24 |
| 16K TTFT | 0.72 | 11,024.82 | 15.52 |
| 32K TTFT | 0.33 | 23,928.92 | 23.28 |
| 64K TTFT | 0.15 | 53,826.34 | 20.62 |
| guide baseline C8 (512/64) | 72.78 | 2,434.26 | 69.78 |

**高并发（4K 服务，max-num-seqs 64）**

| 并发 | 输出 tok/s | TTFT P50 (ms) | TPOT P50 (ms) |
|---:|---:|---:|---:|
| C16 | 173.83 | 1,139.11 | 70.44 |
| C32 | 235.06 | 1,750.90 | 98.47 |
| C64 | 301.10 | 3,381.01 | 146.46 |

## 3. no-MTP 对照（cache off）

| 场景 | 输出 tok/s | TTFT P50 (ms) | TPOT P50 (ms) |
|---|---:|---:|---:|
| short C1 | 27.86 | 183.14 | 34.35 |
| short C8 | 107.12 | 761.97 | 67.43 |
| medium C1 | 22.56 | 666.50 | 34.45 |
| medium C8 | 58.39 | 3,295.20 | 85.91 |
| 4K prefill | 3.08 | 2,360.39 | 33.75 |
| 8K TTFT | 1.50 | 5,106.16 | 33.57 |
| 32K TTFT | 0.35 | 22,830.41 | 31.79 |
| 64K TTFT | 0.16 | 51,306.43 | 29.01 |

**MTP vs no-MTP**
- short C1：吞吐 38.6 vs 27.9（**+38%**），TPOT 24.1 vs 34.4 ms（**−30%**）
- short C8：126.4 vs 107.1（**+18%**），TPOT 47.9 vs 67.4 ms
- 冷 prefill TTFT 基本持平（4K：2.48 s vs 2.36 s，MTP 略慢 ~5%）
- 结论：MTP 主要收益在 decode；prefill 阶段无收益（draft 仅在 decode 介入）。

## 4. 长上下文 × prefix cache（MTP=3）

| Case | 输入 | 命中 | TTFT P50 (ms) | TPOT P50 (ms) | 输出 tok/s |
|---|---:|---:|---:|---:|---:|
| 32K c0 | 32,000 | 0.0% | 24,349.72 | 26.76 | 13.47 |
| 32K c90 | 32,000 | 88.8% | **3,175.51** | 24.15 | 32.99 |
| 32K c0 ×4 @C2 | 32,000 | 0.0% | 26,889.19 | 80.67 | 15.26 |
| 64K c0 | 64,000 | 0.0% | 55,332.18 | 24.41 | 7.55 |
| 64K c90 | 64,000 | 89.6% | **7,313.96** | 22.88 | 26.94 |
| 128K c0 | 128,000 | 0.0% | 140,296.62 | 29.37 | 3.30 |
| 128K c90 | 128,000 | 89.8% | **19,963.22** | 29.67 | 14.58 |

**结论**
- cache 命中 90% 时 TTFT 降低：32K **7.7×**、64K **7.6×**、128K **7.0×**；
- TPOT 基本不受 cache 影响（24–30 ms）；
- 冷 128K prefill 仍是最大单点成本（140 s），长上下文服务必须依赖 prefix cache。

## 5. Kernel 占比（kernel-log，C8 + 4K / 32K，最终 kernel 复测）

> 12-01 复测（kernel `ca5a8a285`，含 mhc_pre prefill / sparse-attn KV / c32 优化）；
> 括号内为 11-30（优化前）占比。

**C8 + 4K（MTP=3）**

| prefill | 占比 (旧) | mixed | 占比 (旧) | decode | 占比 (旧) |
|---|---:|---|---:|---|---:|---|
| MoE w4a16 | 27.5% (25.2) | MoE w4a16 | 25.7% (23.7) | MoE w4a16 | 26.4% (25.2) |
| sparse attention | 21.3% (19.5) | sparse attention | 20.0% (18.4) | mhc_pre_decode | 14.3% (14.1) |
| mhc_post | 11.8% (10.8) | mhc_post | 11.1% (10.2) | allreduce | 12.2% (14.1) |
| KDA chunk c32 | 10.1% (9.2) | KDA chunk c32 | 9.5% (8.7) | KDA recurrent | 9.9% (9.4) |
| convert_req_idx | 4.0% (3.6) | index_copy | 3.9% (3.6) | sparse attention | 4.5% (4.4) |
| **mhc_pre_prefill** | **3.9% (11.9)** | **mhc_pre_prefill** | **3.7% (11.5)** | mhc_post | 3.4% (3.3) |
| allreduce | 3.9% (3.5) | convert_req_idx | 3.8% (3.5) | mm_ah_32 | 3.3% (3.2) |
| kpool select_topk | 3.7% (3.4) | allreduce | 3.7% (3.4) | index_copy | 3.1% (2.9) |

**C8 + 32K（MTP=3）**

| prefill | 占比 (旧) | mixed | 占比 (旧) |
|---|---:|---|---:|
| MoE w4a16 | 24.7% (22.6) | MoE w4a16 | 23.1% (21.4) |
| sparse attention | 23.7% (22.3) | sparse attention | 22.9% (21.1) |
| mhc_post | 10.7% (9.9) | mhc_post | 9.9% (9.2) |
| KDA chunk c32 | 9.2% (8.4) | kpool select_topk | 8.8% (8.2) |
| kpool select_topk | 8.5% (7.8) | KDA chunk c32 | 8.5% (7.9) |
| **mhc_pre_prefill** | **3.6% (10.9)** | **mhc_pre_prefill** | **3.3% (10.4)** |
| allreduce | 3.5% (3.2) | convert_req_idx | 3.4% (3.2) |
| convert_req_idx | 3.5% (3.2) | allreduce | 3.3% (3.1) |

**结论**
- mhc_pre_prefill 优化直接生效：占比 11.9%→3.9%（4K prefill）、10.9%→3.6%（32K prefill），
  绝对时间 1,352→403 ms（−70%）、6,461→1,943 ms（−70%）；
- 总 cycles：4K prefill −8.8%、mixed −8.0%；32K prefill −8.0%、mixed −7.2%；
- 剩余热点排序：MoE ≈23–27% > sparse attention ≈20–24% > mhc_post ≈10–12% >
  KDA c32 ≈8.5–10% > kpool select_topk ≈4–9%（32K 时更高）；
- 明细：`log/klog_20261201/phase_reports/`。

## 6. 与优化前的对比（同一套冷 prefill 口径）

| 指标 | 优化前（11-28 kernel，C8 2048/256 冷） | 本次（12-01） |
|---|---:|---:|
| C8 冷 TTFT | 11.77 s | 9.36 s（kpool+c32+MoE）→ 后续矩阵同量级 |
| C8 热 TPOT | 55.1 ms | 55.9 ms（decode 未变，符合预期） |
| MTP C8 吞吐 | 114.5 tok/s（热） | 126.4 tok/s（cold-matrix，短序列）/ 118+（2048/256 热） |

## 7. 注意事项

1. 本轮 kernel-log 复测显示 c32/sparse/kpool 新算子均已生效；
2. kernel-log 需要 `VLLM_DLC_KERNEL_LOG_DIR` 透传（vllm-cl 本地未提交的测试辅助改动）；
3. 长上下文并发受 KV 容量限制：`max-num-seqs 64 + max-model-len 131072` 无法启动
   （需要 39.9 GiB > 29.8 GiB），高并发短上下文与长上下文需分组测；
4. MTP + C>1 的输出损坏已修复（kda recurrent strided + kernel #8652），本报告所有并发数据
   均基于正确输出。
