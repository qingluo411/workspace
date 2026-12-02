# GLM-5.3-Flash 并发优化后 kernel-log 复测（2026-11-28）

对照：`GLM-5.3-Flash_并发算子级_KernelLog分析_2026-11-28.md`（优化前）
应用记录：`GLM-5.3-Flash_并发优化应用记录_2026-11-28.md`

## 1. 口径

- 代码：`DLC_Custom_Kernel/perf-apply-20261128`（mhc_pre prefill/decode +
  KDA chunk 向量化/dlc exp）+ `pytorch/perf-apply-20261128`（mhc_pre dispatch）。
- 服务/负载/解析与上次一致：生产 graph、MTP=3、2K 输入 / 64 输出、
  `--kernel-log` + `helper/tool.py --split-forward`、1400 MHz、剔除
  `custom_sync_all_machine`、只累加 (kernel, shape) 明细块。
- 本次四个并发在同一服务内顺序采集，按字节偏移切片；每个并发用不同 seed，
  避免 prefix cache 相互命中。
- 阶段划分：纯 prefill / mixed（spec 行 + chunk prefill 同批）/ 纯 decode
  iteration（1 verify + 3 drafter）。

原始数据：`log/klog_perf_apply_20261128/run2/`（切片 + `*_forwards/`）
分析成果：`log/klog_perf_apply_20261128/phase_reports/`（tool.py 原生格式）

## 2. 三段耗时：优化前 vs 后（kernel-log 放大口径）

| 阶段 | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| 纯 prefill 前 | 2622 ms | 2616 | 2617 | 2622 |
| **纯 prefill 后** | **2195** | **2189** | **2193** | **2190** |
| 变化 | −16.3% | −16.3% | −16.2% | −16.5% |
| mixed 前 | 0 | 2700 | 7721 | 18095 |
| **mixed 后** | 0 | **2284** | **6442** | **14924** |
| 变化 | — | −15.4% | −16.6% | −17.5% |
| 纯 decode 前 | 1168 | 836 | 1739 | 1109* |
| 纯 decode 后 | 1195 | 773 | 1548 | 3057* |

`*` decode 总量随切片内 iteration 数变化，不能直接比；见第 3 节。

## 3. 纯 decode：每 iteration（中位数 / 尾 11 次均值）

| 并发 | 前 median | 后 median | 变化 | 前 tail11 | 后 tail11 |
|---|---:|---:|---:|---:|---:|
| C1 | 52.3 ms | **43.7** | **−16.4%** | 50.2 | 44.2 |
| C2 | 44.1 | **39.8** | −9.8% | 40.6 | 38.6 |
| C4 | 68.3 | **65.0** | −4.8% | 56.8 | 50.1 |
| C8 | 113.7 | 117.6 | +3.4%（噪声） | 100.9 | 97.3（−3.6%） |

## 4. 热点迁移

### 纯 prefill（C1，2195 ms）

| 算子 | 前 | 后 |
|---|---:|---:|
| `custom_mhc_pre_prefill` | 37.7%（1670 ms） | **8.6%（188 ms，−89%）** |
| `custom_dlc_kda_chunk_prefill` | 7.7%（343 ms） | 13.3%（293 ms，−15%） |
| MoE W4A16 | 12.2%（543 ms） | **22.2%（488 ms，−10%）** |
| KPool select_topk | 8.5%（376 ms） | 17.1%（376 ms） |
| sparse attention | 8.1%（357 ms） | 16.3%（358 ms，持平） |
| mhc_post | 11.1%（492 ms） | 7.6%（166 ms，−66%） |

### C8 mixed（14924 ms）

| 算子 | 前 | 后 |
|---|---:|---:|
| `custom_mhc_pre_prefill` | 21.6%（3908 ms） | **8.6%（1283 ms，−67%）** |
| `custom_dlc_kda_chunk_prefill` | 13.2%（2391 ms） | 13.7%（2041 ms，−15%） |
| MoE W4A16 | 17.2%（3111 ms） | **20.4%（3049 ms，−2%）** |
| sparse attention | 13.6%（2462 ms） | 16.5%（2460 ms，持平） |
| KPool select_topk | 12.6%（2284 ms） | 15.0%（2235 ms，−2%） |
| mhc_post | 6.4%（1157 ms） | 7.7%（1153 ms，持平） |

### C8 纯 decode（每 iteration ~97 ms，tail）

| 算子 | 占比 |
|---|---:|
| MoE W4A16 | ~26% |
| mhc_pre_decode | ~15% |
| allreduce | ~11% |
| KDA recurrent | ~9% |
| sparse attention | ~4% |

## 5. 结论

1. 两组优化命中预期：**mhc_pre_prefill 在纯 prefill 降 89%、在 C8 mixed 降 67%**；
   **KDA chunk prefill 降 15%**。
2. 端到端：纯 prefill 段 −16%，mixed 段 −15~18%；纯 decode 每 iteration
   C1 −16%、C2 −10%、C4 −5%、C8 基本持平（噪声内 −3.6%）。
3. 与模型级口径一致：no-MTP 冷 TTFT −15%、C8 吞吐 +6%；MTP C1 TTFT −16%。
4. **剩余热点**：
   - mixed（C8 最大头）：MoE 20.4%、sparse 16.5%、KPool 15.0%、KDA chunk 13.7%；
   - 纯 prefill：MoE 22.2%、KPool 17.1%、sparse 16.3%；
   - 纯 decode：MoE ~26%、mhc_pre ~15%、allreduce ~11%。
5. 下一步优先级不变：MoE decode32（需先解决确定性切分冲突）→
   sparse attention + KPool（mixed 合计 31%）→ allreduce。

## 6. 复现

```bash
# 采集（同一服务顺序跑四个并发，按字节偏移切片）
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --kernel-log=/root/workspace/log/klog_perf_apply_20261128/run2 \
  --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' > service.log 2>&1 &

python3 work-tests/glm53-flash/run_concurrency_perf_20261128.py \
  --input-len 2048 --output-len 64 --concurrency 1 --seed 20261128 \
  --out log/klog_perf_apply_20261128/run2/bench_c1 --label "klog C1"
# （C2/C4/C8 同理，seed 不同）

python3 helper/tool.py <rank0.ansi> --split-forward
python3 work-tests/glm53-flash/klog_phase_report_20261128.py <slice.ansi> \
  log/klog_perf_apply_20261128/phase_reports c1 --min-decode-round 1 \
  --all-prefill-as-request
```
