# GLM-5.3-Flash 并发 1/2/4/8 的算子级 kernel-log 分析（2026-11-28）

目标：**最大化总吞吐**。因此同时看 prefill、prefill+decode 混批、纯 decode
三段，按 1/2/4/8 并发对比算子构成。接受率不作为指标（MTP+C>1 输出仍损坏）。

---

## 1. 采集与统计口径

- 服务：生产 graph 配置（`max_model_len=131072`、`max_num_batched_tokens=4096`、
  `max_num_seqs=8`、TP=8、MTP=3、prefix cache 开）。
- 负载：`vllm bench serve`，2048 输入 / 64 输出，C1/C2/C4/C8。
- 采集：`--kernel-log=<dir>`（隐含 `DLC_SYN_DEBUG=1`、`DLC_SYN_PROF_CYCLE=1`、
  `DLCCL_SYNC_ALL_MACHINE=1`）。
- 解析：`helper/tool.py <rank0.ansi> --split-forward`（boundary =
  `custom_embedding_dense`）。
- **阶段划分**（按 forward round）：
  - `warmup_prefill`：首个 verify 之前、且只含 prefill 标记的 round（服务冷启动
    的 dummy prefill；C2/C4 切片里没有它）；
  - `prefill`：首次 verify 之后的纯 prefill round（请求自身的 chunk prefill）；
  - `mixed`：同一 forward 里既有 spec-decode 行（`custom_dlc_kda_recurrent_decode`）
    又有 prefill 标记（`custom_mhc_pre_prefill` / `custom_dlc_kda_chunk_prefill`）；
  - `decode`：1 个 target verify + 其后 3 个 drafter forward，且无 prefill 行；
  - `other`：capture/其他。
- 统计修正：**只累加 tool.py 输出中“按 (kernel, shape) 的明细块”**，
  不再把同文件的“按名字汇总”和 `Total` 行也加进去（旧版会虚高约 2 倍）。
- 折算 1400 MHz；**剔除 `custom_sync_all_machine`**（profiling 专用同步 kernel）。
- kernel-log 会放大绝对时间（同步 + DEBUG），**只看占比、调用次数和相对量级**。

---

## 2. 三段的时间分布（kernel-log 放大口径，sync 已剔除）

| 阶段 | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| warmup prefill | 1821 ms | 2616 ms* | 2617 ms* | 1812 ms |
| 请求 prefill（纯） | 2622 ms | — | — | 2622 ms |
| **mixed（prefill+decode 同批）** | 0 | **2700 ms** | **7721 ms** | **18095 ms** |
| 纯 decode（steady） | 1168 ms | 836 ms | 1739 ms | 1110 ms |
| other（capture 等） | 959 ms | 206 ms | 395 ms | 3240 ms |

`*` C2/C4 是同一服务内切片，没有冷启动 warmup，该行实际是“首个请求的 prefill”。

**核心事实**：
- C1 没有 mixed，prefill 与 decode 分开；
- **C≥2 后，prefill 基本都发生在 mixed round 里**（C8 甚至没有“请求纯 prefill”
  之外的纯 prefill 轮；18914 次 launch、18095 ms 全在 mixed）；
- C8 的 mixed 占非 preamble 工作量的 **76%**，是总吞吐的真正瓶颈。

---

## 3. mixed 段热点（C8，18095 ms）

| 算子 | 占比 | 时间 | 调用 |
|---|---:|---:|---:|
| `custom_mhc_pre_prefill` | 21.6% | 3908 ms | 450 |
| `custom_vllm_fused_moe_w4a16_col_major_g128_align` | 17.2% | 3111 ms | 210 |
| `custom_sparse_attention_kv_cache_nope_bf16_h8_topk2176_n1048576` | 13.6% | 2462 ms | 55 |
| `custom_dlc_kda_chunk_prefill` | 13.2% | 2391 ms | 170 |
| `custom_vllm_kpool_select_topk` | 12.6% | 2284 ms | 55 |
| `custom_mhc_post` | 6.4% | 1157 ms | 450 |
| `custom_index_copy_bf16` | 2.2% | 406 ms | 620 |

C4/C2 的 mixed 结构相同（mhc_pre ~21%、MoE ~17%、sparse ~13%、KDA chunk ~13%、
KPool ~13%）。

## 4. 纯 prefill 段热点（C1/C8，2048-token 单请求，2622 ms）

| 算子 | 占比 | 时间 |
|---|---:|---:|
| `custom_mhc_pre_prefill` | 37.7% | 1670 ms |
| `custom_vllm_fused_moe_w4a16_col_major_g128_align` | 12.2% | 543 ms |
| `custom_mhc_post` | 11.1% | 492 ms |
| `custom_vllm_kpool_select_topk` | 8.5% | 376 ms |
| `custom_sparse_attention_...` | 8.1% | 357 ms |
| `custom_dlc_kda_chunk_prefill` | 7.7% | 343 ms |
| `custom_allreduce_..._blockcyclic_...` | 3.9% | 171 ms |

## 5. 纯 decode 段（每 decode iteration）

| 算子族 | C1 (50.8 ms/iter) | C2 (42.7) | C4 (64.7) | C8 (100.9) |
|---|---:|---:|---:|---:|
| MoE target W4A16 | 17.5% | 4.6% | 17.2% | **25.6%** |
| allreduce | **28.7%** | 21.1% | 16.6% | 14.6% |
| mhc_pre | 6.1% | 12.2% | 12.7% | 12.4% |
| KDA recurrent | 3.3% | 7.0% | 7.9% | 7.9% |
| sparse attention | 2.6% | 5.0% | 4.6% | 4.1% |
| mm_ah_* | 10.7% | 12.8% | 5.4% | 3.9% |
| reshape_offset* | 4.3% | 4.9% | 3.3% | ~2% |

每 iteration 约 **2600–2750 次 kernel launch**（4 个 forward 合计）；
C1 每 iteration 50.8 ms、C8 100.9 ms（2.0x / 8x token）。

---

## 6. 对“最大化总吞吐”的结论

1. **并发下先优化 mixed 段**：C8 时 mixed 18.1 s，占 76%；纯 decode 只有 1.1 s。
   mixed 的 5 个热点（mhc_pre_prefill 21.6%、MoE 17.2%、sparse 13.6%、
   KDA chunk 13.2%、KPool topk 12.6%）合计 78%。
2. **mhc_pre 是 prefill 侧第一热点**（纯 prefill 37.7%、mixed 21.6%），且
   mixed 里调用 450 次/8 并发——优先看它的 tile/split 与两-token 路径。
3. **KPool select_topk + sparse attention 在 mixed 里合计 26%**，长上下文时
   会进一步放大；这两者与 chunk size、prefix 命中强相关。
4. **纯 decode 在 C8 的第一热点是 MoE（25.6%）**，allreduce 已降到 14.6%
   （绝对值 ~14.8 ms/iter 不随 batch 变）；低并发时 allreduce 才是第一（28.7%）。
5. **launch 数量**：每 iteration ~2700 次，reshape(~560)/mm_ah(~300) 仍是大头，
   host 开销与 2026-11-25 的 host gap 结论一致。

### 建议的优化顺序

1. mixed 段的 prefill 侧：mhc_pre_prefill、KDA chunk prefill、KPool select_topk、
   sparse attention（合计 ~61%）——先做 chunk/并行度与 kernel 合并；
2. MoE（mixed 17%、decode 26%）——expert 分组、权重预取；
3. allreduce（每 iteration 100 次、~15 ms 不随 batch 变）——减少次数；
4. reshape/mm_ah 小算子合并，降低 launch 数。

---

## 7. 产物

目录 `log/klog_20261128/`：

| 文件 | 内容 |
|---|---|
| `phase_reports/c{1,2,4,8}_{prefill,mixed,decode,all_no_preamble}_agg.txt` | **分阶段聚合，tool.py 原生格式**：每个 (kernel, shape) 一条 `n/cycles(share%)/ops/GFLOPS/BAND/t_avg/t/crt` + 完整 `DLCTensor` shape/stride/offset/dtype 描述 |
| `share_txt/cN_decode_iter_share.txt` | 纯 decode iteration 的 share/ms/calls 排行（已修正重复计数） |
| `share_txt/cN_kernels.txt` / `cN_share.txt` | tool.py 整文件聚合与占比排行（含权重转换/prefill） |
| `share_txt/cN_forwards_summary.txt` | 每 forward 的 top 算子占比 |
| `c{1,8}/syn_*.ansi`、`c2_slice.ansi`、`c4_slice.ansi`、`c8_slice.ansi` | 原始日志与切片 |

脚本：

- `work-tests/glm53-flash/klog_phase_report_20261128.py`（阶段聚合，输出 tool.py 格式）
- `work-tests/glm53-flash/klog_decode_iter_share_20261128.py`（decode iteration 排行）
- `helper/tool.py --split-forward`（原始解析）

复现：

```bash
python3 helper/tool.py <rank0.ansi> --split-forward
python3 work-tests/glm53-flash/klog_phase_report_20261128.py <rank0.ansi> \
  log/klog_20261128/phase_reports c8 --min-decode-round 100
python3 work-tests/glm53-flash/klog_decode_iter_share_20261128.py
```
