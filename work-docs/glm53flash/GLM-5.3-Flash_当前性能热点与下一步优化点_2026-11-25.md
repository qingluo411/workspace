# GLM-5.3-Flash 当前性能热点与下一步优化点

日期：2026-11-25  
范围：KPool 64K、KDA chunk32、GDN metadata 优化后的 A/B 64K 负载

## 1. 采样口径

- 服务：`max_model_len=131072`、`max_num_seqs=8`、`gpu_memory_utilization=0.85`、
  MTP=2、`FULL_DECODE_ONLY` graph、prefix-cache、async-scheduling、O3。
- 缓存：`mamba-prefix-checkpoint-max-per-request=64`、
  `prefix-cache-retention-interval=256`。
- 负载：A 冷 64K（64,000 input / 32 output / C1），B 90% 命中
  （57,600 prefix + 6,400 suffix / 32 output / C1）。
- Kernel-log：`start_glm5_flash_vllm_cl.sh --kernel-log=...`，rank0/TP0
  `syn_197287.ansi`，`helper/tool.py --split-forward`。
- 注意：`custom_sync_all_machine` 是 profiling 时打开的 DLCCL 同步 kernel，
  不参与生产性能判断；下表的 share 均按“扣除 sync 后的 device kernel 总时间”计算。
  绝对时间受 kernel-log 放大，只看占比和相对量级。

## 2. 当前 A/B 结果

| 指标 | 旧基线 | 本次 | 变化 |
|---|---:|---:|---:|
| A 冷 64K TTFT | 177.45 s | 112.15 s | −36.80% |
| A TPOT | 93.66 ms | 34.78 ms | −62.86% |
| B 90% TTFT | 21.28 s | 13.78 s | −35.22% |
| B TPOT | 91.33 ms | 36.00 ms | −60.58% |

详细结果见 `GLM-5.3-Flash_A-B负载复测_2026-11-25.md`。

## 3. A 冷 64K prefill 热点

设备 kernel 总时间约 115.37 s（已扣 sync）。前五名占 83.8%：

| 算子 | 时间 | 占比 |
|---|---:|---:|
| `custom_mhc_pre` | 28.04 s | **24.30%** |
| `custom_dlc_kda_chunk_prefill` | 23.74 s | **20.58%** |
| `custom_vllm_fused_moe_w4a16` | 15.28 s | **13.24%** |
| `custom_vllm_kpool_select_topk` | 14.88 s | **12.90%** |
| `custom_sparse_attention` | 14.76 s | **12.79%** |
| `custom_mhc_post` | 6.49 s | 5.63% |
| `custom_allreduce` | 2.72 s | 2.36% |
| `custom_convert_req_index_to_global_index` | 1.82 s | 1.58% |
| `custom_kda_causal_conv_prefill` | 1.55 s | 1.34% |

结论：KPool 已从原来的 ~29% 降到 12.9%，**当前第一热点变成 `mhc_pre`**，
其次是 KDA chunk、MoE、KPool、sparse attention。

## 4. B 90% 命中 prefill 热点

设备 kernel 总时间约 13.14 s（已扣 sync）：

| 算子 | 时间 | 占比 |
|---|---:|---:|
| `custom_mhc_pre` | 2.93 s | **22.26%** |
| `custom_dlc_kda_chunk_prefill` | 2.47 s | **18.81%** |
| `custom_vllm_kpool_select_topk` | 2.32 s | **17.64%** |
| `custom_sparse_attention` | 1.73 s | **13.18%** |
| `custom_vllm_fused_moe_w4a16` | 1.71 s | **13.02%** |
| `custom_mhc_post` | 0.68 s | 5.15% |
| `custom_allreduce` | 0.31 s | 2.36% |

B 的 suffix 只有 6.4K，KPool 占比反而升高到 17.6%，说明 KPool 仍随上下文长度
增长；mhc/KDA chunk 仍是前二。

## 5. Decode 热点

A decode（扣 sync）约 0.99 s，B decode 约 1.23 s。占比：

| 算子 | A decode | B decode |
|---|---:|---:|
| `custom_allreduce` | 16.6% | **18.9%** |
| `custom_vllm_fused_moe_w4a16` | 14.6% | **15.2%** |
| `custom_mhc_pre` | 14.8% | **15.1%** |
| `custom_mm_ah_8_rhsT` | 8.7% | 8.9% |
| `custom_dlc_kda_recurrent_decode` | 7.4% | 7.6% |
| `custom_reshape_offset*` | 7.2% | 7.1% |
| `custom_vllm_fused_moe_bf16`（drafter） | 6.8% | 6.4% |
| `custom_vllm_kpool_select_topk` | 5.2% | 3.6% |
| `custom_matmul*` | 4.7% | 4.6% |
| `custom_sparse_attention` | 3.6% | 2.4% |
| `custom_mhc_post` | 3.1% | 3.2% |

Decode 的前三项是 allreduce、W4A16 MoE、mhc_pre，合计约 49%；KDA recurrent、
reshape、drafter MoE 各占 6–8%。

## 6. Host profile 观察（2026-11-25 修正归因）

对 B 90% 命中 prefill 窗口采了 rank0 host trace。profiler 会放大绝对时间，
但调用次数和调用路径可信。窗口内共 **935 次 `handle_h2d_copy`**，按调用栈归因：

| 次数 | 触发路径 | 说明 |
|---:|---|---|
| 272 | `gdn_attn.py:220 build` → `compute_causal_conv1d_metadata` | GDN causal-conv metadata `copy_` |
| 272 | `gdn_attn.py:220 build` → `checkpoint.py:75 build` → `async_tensor_h2d` | KDA checkpoint metadata `.to` |
| 185 | `_prepare_inputs` → `block_table.py:385/231 commit_block_table` → `copy_to_gpu` | block table H2D |
| 136 | `gdn_attn.py:220 build` → `_build_chunk_metadata` → `async_tensor_h2d` | GDN chunk metadata `.to` |
| **13** | `compute_kpool_slot_mappings_dlc` → `starts.new_tensor(num_tokens)` → `.to` | KPool #19 的 padding scalar H2D（8 次 drafter + 5 次 target） |
| 4 | `patch_eagle.py:876 prepare_next_token_ids_padded` → `copy_to_gpu` | MTP next-token metadata |
| 4 | `_update_states` → `_zero_block_ids` → `.tensor` | block zero ids |
| 22 | metadata_packer / copy_to_gpu 等 | 零散 metadata |
| 2 | `gdn_spec_metadata._request_plan` → `.to` | GDN plan 的 2 次显式 H2D |
| 25 | 其他 | 零散路径 |

**关键修正**：875/935 次 H2D 不是 KPool #19 自己发出的；KPool #19 只触发
**13 次** H2D，来源是：

```python
starts = query_start_loc[: num_reqs + 1].to(torch.int32).clone().contiguous()
padding = starts.new_tensor(num_tokens) - starts[-1]
starts[-1].add_(padding)
```

`starts.new_tensor(num_tokens)` 在当前 DLC 实现下会产生一次 scalar H2D。
`compute_kpool_slot_mappings_dlc` 的 3.7 s 长等待，是这次 scalar H2D 排在
target prefill + GDN metadata + block-table H2D 之后，等整个队列排空，不是
873 次 KPool H2D 的传输时间。

因此 host 侧优化顺序应改为：

1. ✅ 扩展 GDN metadata 复用到 prefill/drafter 路径（GDN H2D 680→3）；
2. ✅ block table 无变化时跳过 H2D（稳态 decode 37 次/step→0）；
3. ✅ KPool #19 去掉 `new_tensor` scalar H2D（13→0）；
4. ✅ 再做一次 decode-only host trace 定量（decode H2D 62→23 次/step）。

block table 的“37 组合并进同一 packed bucket”方案已评估并撤回：H2D 次数能降到
1 次/step，但大 storage 改变了所有 block-table 消费 kernel 的参数描述符，模型级
没有稳定收益且有 step-time 回退风险。最终采用 dirty-skip，不改变 storage 布局。

## 7. 下一步优化点

### P0：prefill 设备侧

1. **`mhc_pre` prefill（24.3%）**
   - 现状：N=2048，形状 `[4096,4,2048]`，90 次/ chunk；
   - 方向：先把 `mhc_pre` 内部 RMS/Sinkhorn/collapse 分阶段 profile，确认是
     计算、HBM 还是 launch 固定开销；再评估 N=2048 专用 tile/split；
   - 并行项：`15_dlc_mhc_fused_post_pre` 已完成评估，**暂不建议实现**：
     `mhc_post` 仅占 A prefill 5.63%，即使整个 post 成本消失也低于 15% 门槛；
     残差流一次读回按 1.6 TB/s 估算仅约 0.12 s（0.1%）；且 `mhc_pre` 是
     计算主导，融合不能减少其 GEMM/RMS/Sinkhorn/collapse；
     结论与数据见 `op_requests/15_dlc_mhc_fused_post_pre.md`；
   - 预期：mhc 总成本降 10–20%，对应 A prefill 约 3–6 s。

2. **KDA chunk prefill（20.6%）**
   - 现状：chunk32 已把 T=4096 从 86 ms 降到 41.8 ms；当前仍是第二大热点；
   - 方向：profile `build_matrices` / `solve_unit_lower` / `compute_output` /
     `update_state` 各段；重点看 C=32 下的 dual-NWS、gate exp 复用后的剩余瓶颈；
   - 预期：再降 10–20%，对应 A prefill 约 2.5–5 s。

3. **W4A16 MoE prefill（13.2%）**
   - 现状：权重带宽/专家调度可能占主导；
   - 方向：先做 roofline（权重读取 vs 计算），再决定是否值得做 prefill 专用
     tile/专家合并；
   - 预期：若权重 bound，收益有限；若调度 bound，可争取 5–10%。

4. **sparse attention prefill（12.8%）**
   - 现状：topk2176、11 层、每 chunk 约 0.48 s；
   - 方向：比较 `_n1048576` 与 `_s4096`/stage-GEMM 模板在 prefill T=2048/4096
     下的实际耗时；评估 prefill 专用 tile 或批量 11 层复用；
   - 预期：10–20%。

5. **KPool residual（A 12.9% / B 17.6%）**
   - 现状：新 kernel 已 3.3×，但 B 的 suffix prefill 仍占 17.6%；
   - 方向：继续调 M-batch/Tm、topk_512 阈值、pool DMA 合并；重点看 64K 上下文
     下 pool_cache 读取和 top-k 候选裁剪；
   - 预期：10–20%。

### P1：decode 设备侧

6. **allreduce（17–19%）**
   - 方向：评估 `fuse_allreduce_rms` 等融合 pass，把 allreduce 与后续 RMSNorm/
     residual 合并；对比 `DLCCL_ORDERED_BF16_ALLREDUCE=1` 与其他确定性算法的
     性能差；减少 root-critical 等待。
   - 预期：10–20% allreduce 成本，对应 TPOT 约 1 ms。

7. **W4A16 MoE decode（15%）**
   - 方向：M=3/tile 专用路径、专家分组；先做 roofline，避免无效改 kernel。
   - 预期：5–10%。

8. **`mhc_pre` decode（15%）**
   - 方向：M=3 专用 tile；结合 post+pre 融合；避免每 token 重复 residual 往返。
   - 预期：10–15%。

9. **KDA recurrent decode（7.5%）**
   - 方向：M=3 状态 load/store 常驻，减少每 token 重复 gather/scatter；
     之前 MTP profile 显示 3-token 4.67×，#8553 后仍有空间。
   - 预期：10–15%。

10. **`reshape_offset*`（7.1%）**
    - 方向：把 `[7] int32`、`[1] int32/bool` 等 step 级 metadata 整理成
      contiguous、offset=0 的持久 buffer；只处理有栈证据的路径。
    - 预期：reshape 成本降 30–50%，对应 TPOT 约 0.5–1 ms。

11. **drafter BF16 MoE（6.4%）**
    - 方向：MTP drafter 的单层 MoE 目前是 BF16；评估专用 M=3 tile、与 target
      MoE 共享调度，或在精度允许时量化；先做接受率/精度评估。
    - 预期：10–20%。

### P2：host 与 metadata

12. **KPool #19 / GDN / block-table H2D（已完成）**
    - 证据：B prefill 窗口 935 次 H2D 中，KPool #19 仅 **13 次**，来自
      `starts.new_tensor(num_tokens)`；3.7 s 等待是排在 GDN metadata/block-table/
      target prefill 之后等队列排空；
    - 真正的大头是 GDN metadata（约 680 次）和 block-table commit（185 次）；
    - 已做：KPool `starts.new_tensor`→`fill_`；GDN request-level metadata
      cache；block-table dirty-skip；
    - 结果：decode H2D 62→23 次/step，H2D 约 5–8 ms→0.5–0.6 ms/step；但 TPOT
      无可观测改善，说明这些 H2D 与 device 计算重叠，后续不再为 H2D 次数做高
      风险重构。

13. **`convert_req_index_to_global_index`（1.6% prefill）**
    - 方向：与 slot mapping/block table 合并，或一次性 device 化；优先级低于
      mhc/KDA chunk。

14. **`mhc_post`（5.6% prefill / 3.2% decode）**
    - 方向：如果 #15 fused post+pre 落地，优先走融合；否则单独优化 post 的
      residual 写回。

## 8. 建议的下一步实验

1. `mhc_pre` 内部阶段 profile（RMS/Sinkhorn/collapse）+ 残差流 HBM 流量测量；
2. KDA chunk32 内部阶段 profile（build_matrices / solve / output / state）；
3. sparse attention prefill 模板对比（`_n1048576` / `_s4096` / stage-GEMM）；
4. KPool 新 kernel 的 M-batch/Tm 扫参；
5. allreduce 融合/确定性算法对比（保持输出一致性）；
6. 做一次 **decode-only host profile**（预热命中后 start_profile，只跑 decode），
   定量 KPool slot-mapping H2D 与 reshape/argmax 的 host 占比。

## 9. 产物

```text
/root/workspace/log/klog_ab_new_20261125/
  syn_197287.ansi
  syn_197287_kernels.txt
  syn_197287_forwards/
  results/A/result.json
  results/B/result.json

/root/workspace/log/host_profile_ab_new_20261125/
  dp0_pp0_tp0_dcp0_ep0_rank0.*.pt.trace.json.gz
  B/result.json
  B_warm/result.json
```
