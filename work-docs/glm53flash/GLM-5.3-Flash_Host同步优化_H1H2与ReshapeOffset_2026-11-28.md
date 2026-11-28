# GLM-5.3-Flash Host 同步优化：H1 / H2 落地与 reshape_offset 机制

日期：2026-11-28  
依据：`log/hostprof_20261128/trace/`（rank0 torch profiler）、
`log/klog_perf_apply_20261128/syn_907475.ansi`（264k 次 launch / 110 个 decode
iteration）、`work-tests/glm53-flash/hostprof_analyze_20261128.py`、
`work-tests/glm53-flash/klog_copy_sites_20261128.py`

> 口径：profiler 与 `DLC_SYN_PROF_CYCLE=1` 会放大绝对时间，本文结论以次数、占比、
> 形状分桶为准。MTP + C>1 输出仍损坏（另线处理），MTP 数据只用于时序。

---

## 1. H1：KDA checkpoint 每层同步

### 现象

prefill 窗口 2188.6 ms 中 `aten::item` 阻塞 1927.6 ms（34 次长阻塞，8–118 ms/次），
调用序列固定为：

```
aten::gt → aten::index → aten::nonzero → count_nonzero ×2 → zeros → fill_ → item
```

34 = KDA 层数；`nonzero=68`（2/层）、`gt=102`、`where=68` 与之吻合。

### 根因

`vllm/vllm/models/glm5next/common/kda.py:581-602` 每层做两次布尔掩码索引：

```python
checkpoint_keep = checkpoint_dest_indices > 0
checkpoint_valid_indices = checkpoint_valid_indices[checkpoint_keep]  # → nonzero
checkpoint_dest_indices  = checkpoint_dest_indices[checkpoint_keep]   # → nonzero
```

DLC 上 `t[bool_mask]` 走 `aten::index → nonzero`，动态 shape 必须回 host 拿 count，
于是每次都是一次全队列排空。

而 `MambaPrefillCheckpointBuilder.build`（
`vllm/vllm/model_executor/layers/mamba/checkpoint.py:113-146`）已经在 CPU 上算过
`valid_rows`（`offset>0 and col>=0`），KDA 层又用设备侧 `dest>0` 重新过滤一遍。

### 改法（生产侧一次算清楚）

1. `checkpoint.py`
   - `MambaPrefillCheckpointMetadata` 新增 `dest_indices: Tensor | None`
   - build 里用 host block table（runner 挂到 `cm._dlc_block_table_np`）解析每个
     `(row, col)` 的物理页 id，得到 `valid_rows = {off>0, col>=0, bid>0}` 与
     `dest_rows = [bid]`；
   - 上传 **compact** 的 `valid_indices` / `dest_indices`（独立 tensor，不是 slice），
     `state_indices` 保持逐行（兼容 `kda_checkpoint.py` 等旧消费者）。
2. `kda.py`
   - `valid_indices`/`dest_indices` 都非空时直接使用，删除两次掩码索引；
   - 保留旧 fallback（metadata 来自旧构造器时）。
3. `vllm-cl/.../worker/dlc_model_runner.py`
   - `_build_attn_group_metadata()` 里挂
     `common_attn_metadata._dlc_block_table_np = input_batch.block_table[gid].block_table.np`；
   - 没挂到时 checkpoint builder 走"每 step 一次 D2H"的兜底（仍比每层便宜 34 倍）。

### 预期

每 forward 去掉 68 次 `nonzero`、68 次掩码索引、34 次队列排空；prefill TTFT
−5%~12%（待实测）。

---

## 2. H2：KPool 推测快照的 D2H/H2D

### 三个同步点

| # | 位置 | 现状 | 频次 |
|---|---|---|---|
| 1 | `kpool_speculative.py:159-163` `pool_slot_mapping...tolist()` | D2H（O0 同步） | 1/step（11 层共享） |
| 2 | `kpool_speculative.py:192-198` `tail_block_table[:,0]...tolist()` | D2H | 1/step |
| 3 | `kpool_speculative.py:273-281` `torch.tensor(rows, device=dlc)` | H2D | **22/step**（11 层 × 2 cache，rows 相同却各建一份） |

### H2-A：index tensor 复用

- `KPoolSpeculativeStep` 增加 `index_cache: dict[tuple[int,...], Tensor]`；
- `_snapshot()` 通过 `_device_index()` 复用同一 rows 的 device 索引；
- `finish()` 清理。

效果：22 次 H2D/step → 2 次（pool 一份、tail 一份）。

### H2-B：rows 在 host 侧生成（producer 复用，而非 launcher 缓存）

- `kpool_worker_slots.compute_slots_cpu_rows()`：按 `#19` 的公式在 host 上算
  `pool_slots`/`tail_slots`（`DLC_Custom_Kernel/dlc_kernels/fused_op/kpool_slot_mapping.cpp`）：

  ```text
  cpos = pos // pool_size; blk = cpos // pools_per_block; in_blk = cpos % pools_per_block
  pool_slot  = pool_block_table[req, blk] * pools_per_block + in_blk   # 仅 pos+1 % pool_size == 0
  tail_slot  = tail_block_table[req_indices[req]] * pool_size + (pos % pool_size)
  ```

- 在 `patch_mla_indexer._fused_mapping()`（pool 角色、非 drafter）与
  `_patched_kpool_tail_build()`（非 drafter）里，映射生成后顺手把 host rows
  注册到 `store_fused_slot_i32(..., cpu_rows=...)`；
- `record()` 优先 `lookup_slots_cpu()`，未命中则回退 `tolist()`；
- 一致性开关 `DLC_KPOOL_SLOTS_CPU_CHECK=1`：首次比对 host rows 与设备结果。
- **只覆盖 target 路径**：drafter 的 serial draft positions 与 target 不同
  （`draft_tail`/`_dlc_recompute_kpool_slots`），这些调用自动走 fallback。

### 预期

约 20 次同步 H2D/step 消失（O0 下 ~1 ms/step，C1 TPOT ~2%），mixed 场景下
T 很长时 numpy 计算比 torch `tolist()` 再省 ~1 ms/step。

---

## 3. reshape_offset：触发机制与代码位置（本轮只记录，不改）

### 3.1 触发机制

1. **launcher 侧 materialize**（主因）
   `KernelDesc::input()/output()` 默认 `dlc_dlc_contiguous`：
   `_set_dlc_tensor_maybe_copy()` → `is_contiguous_dlc()` 为假 → `to_contiguous_dlc()`
   新建 tensor + `copy_`，**每次 launch 重做、无缓存**
   - `pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:1090-1110`
   - `pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:521`（`to_contiguous_dlc`）
2. **对齐规则导致"小张量永远不合格"**
   `is_contiguous_dlc` 要求 `torch.is_contiguous()` 且最后一维元素数对齐 512B：
   int8=512、bf16=256、int32/int64/fp32=128
   - `pytorch/aten/src/ATen/dlc/DLCTensorImpl.h:56-91`
   - `pytorch/c10/dlc/kernel_arg_types_copy.h:64`
   → `qsl[2]`、`seq_lens[1]`、`gate[1,T,4]`、`bf16[1024,4]` 等即使 torch 连续，
     每次被 kernel 消费都会 materialize 一次。
3. **显式 copy 路径**
   `.contiguous()` / `.to()` / `copy_` 到非连续目标 → `copy_by_reshape`
   （`pytorch/aten/src/ATen/dlc/DLCKernelLaunch.cpp:250-365`），
   真·transpose/slice/expand 视图走这里。

### 3.2 实测分布（rank0，c1 log：264k launch / 110 iter）

copy 型 launch 52,245 次 = **19.8%**；C1 decode 每 iteration 约 450–760 次。

| copies | 独立 buffer | 每 buf | dtype [shape] | 主要消费 kernel |
|---:|---:|---:|---|---|
| 10537 | 327 | 32 | int32 `[1]` | `kda_causal_conv_update`、`foreach_add_tensor_int32` |
| 8135 | 136 | 60 | int32 `[2]` | `kda_causal_conv_update`、`dlc_kda_recurrent_decode` |
| 4537 | 168 | 27 | int32 `[4]` | `gather_tensor`、`kpool_append_compress` |
| 2834 | 181 | 16 | int32 `[8]` | `slice_tensor`、`foreach_add_tensor_int32` |
| 2790 | 63 | 44 | fp32 `[1,4,4]` | `mhc_post` |
| 1972 | 34 | 58 | fp32 `[8]` | `dlc_kda_recurrent_decode` |
| 1915 | 40 | 48 | int32 `[3]` | `kda_causal_conv_update` |
| 1054 | 33 | 32 | bf16 `[128,8,4]` | `kda_rmsnorm_sigmoid_gate_bf16` |
| 1054 | 36 | 29 | bf16 `[1024,4]` | `mm_ah_8_rhsT` |

关键统计：47,694 次 strided copy 只来自 **2,747 个源地址**；top4 buffer 分别被复制
**1370 / 1110 / 1084 / 995** 次（≈每 iteration 10–12 次）。**98%+ 是同一批
metadata 被每层重复 materialize**。

### 3.3 代码位置归类

- KDA 每层：`kda.py:555-557` 切片（`qkv_proj_states[:T]`、`g1[:, :T]`、`beta`）、
  `_rearr()` / `core_attn_out.reshape`（bf16 `[1024,T]` 进 `mm_ah_8`）；
  qsl/seq_lens/state indices（int32 `[1]/[2]/[8]`）。
- GDN metadata 设备侧加工：`foreach_add_tensor_int32`、`foreach_add_scalar_i32`、
  `gather_tensor`、`clamp_out_scalar_long`、`slice_tensor` —— 这些 kernel 的
  int32 输入每层再 materialize。
- `mhc_pre/post`：fp32 `[1,T,4]`/`[1,T,8]`（`vllm_cl/patch/patch_mhc.py`）。
- KPool/sampling：bf16 `[128,32,T]`、int64 `[T]`、fp32 `[1,8]`（`expand` stride=0）。
- prefill：`vllm_cl/patch/patch_kda.py:113` 的 `x.transpose(0,1).contiguous()`；
  checkpoint staging bf16 `[128,B,T]`。

### 3.4 为什么不直接在 launcher 加缓存

- 这些 buffer 的**内容每 step 都在变**（qsl/slot mapping/索引由本 step 元数据写入）；
  launcher 看不到写入者，缓存跨 step 会读到旧值，静默错误，不可接受。
- graph replay 不经过 launcher，缓存失效点难以覆盖。
- 因此方向应与 GDN metadata 优化一致：**"提前处理 + 每 step 复用"**，而不是
  在提交路径上兜缓存。

### 3.5 后续方案（待分析后再做）

1. **确认 step 内是否改变**：对每个热点 buffer 标记 writer（`foreach_add` /
   `gather` / H2D）与 readers；用 `klog_copy_sites` 的 per-buffer 次数确认
   "同一 step 内被多个 layer 重复消费、且 step 内只写一次"。只有满足这条的
   buffer 才能安全地"materialize 一次、全层复用"。
2. **producer 侧对齐 buffer**：metadata builder 把 qsl/seq_lens/state_indices 等
   写进 512B 对齐的持久 buffer，consumer kernel 增加显式长度标量（少量 ABI 改动）。
3. **device 侧 metadata 合并**：把 `foreach_add/gather/slice` 这套逐层小算子合并成
   一个 metadata kernel，直接写对齐 slot（类似 GDN metadata cache 的跨层复用）。
4. 以上完成后若仍有余量，再评估 launcher 级缓存（带 write-tracking + replay 失效）。

---

## 4. 实施与验证记录

### 4.1 代码改动

| 文件 | 改动 |
|---|---|
| `vllm/.../layers/mamba/checkpoint.py` | metadata 增 `dest_indices`；build 在 host 解析 block id、一次完成 `dest>0` 过滤；`valid/dest` 用 compact 独立 tensor 上传（不再是 packed slice） |
| `vllm/.../glm5next/common/kda.py` | 优先使用 prefiltered `valid_indices`/`dest_indices`，删除每层两次布尔掩码；保留旧 fallback |
| `vllm-cl/.../worker/dlc_model_runner.py` | `_build_attn_group_metadata()` 挂 `cm._dlc_block_table_np`（该 group 的 host block table 镜像） |
| `vllm-cl/.../kpool_speculative.py` | `index_cache` 按 rows 复用 device index（22→2 次 H2D/step）；`record` 优先 host rows、未命中回退；`DLC_KPOOL_SLOTS_CPU_CHECK` 一致性断言 |
| `vllm-cl/.../kpool_worker_slots.py` | `compute_slots_cpu_rows()`（#19 host 镜像，含 graph padding 行）、`store/lookup_slots_cpu`、tail pages 注册、随 `clear_fused_pool_slots()` 每 step 清理 |
| `vllm-cl/.../patch/patch_mla_indexer.py` | `_fused_mapping`（pool）与 `_patched_kpool_tail_build`（tail）生成映射后注册 host rows / pages |

### 4.2 单测与 host/device 对照

- `work-tests/glm53-flash/check_kpool_slots_cpu_20261128.py`：40 组随机 batch
  （R=1..8、block/page 含负值）+ padding case，host 结果与
  `torch.dlc_kpool_slot_mapping` **逐元素一致**。
- `work-tests/glm53-flash/check_kda_checkpoint_filter_20261128.py`：host-table 与
  D2H 兜底两条路径各 6 组，`valid_indices`/`dest_indices` 与旧设备 mask 结果完全一致。
- `pytest vllm-cl/tests/test_kpool_worker_slots.py` → 8 passed；
  `test_gdn_spec_metadata.py + test_gdn_decode_reuse.py` → 27 passed / 71 subtests；
  `test_mtp_kpool_metadata.py` → 3 passed / 5 skipped。

### 4.3 端到端（MTP=3，C8，`DLC_KPOOL_SLOTS_CPU_CHECK=1`）

| 场景 | TTFT | TPOT | 吞吐 |
|---|---:|---:|---:|
| 冷启动 2048/128 | 12.90 s | 101.2 ms | 38.4 tok/s |
| 热态 2048/128 | 2.72 s | 58.2 ms | 91.8 tok/s |
| 改动前热态对照 | 2.67 s | 56.3 ms | 95.9 tok/s |

- 冷/热差异由权重加载与 allocator 主导，跨会话只能同态对比；热态差异在噪声内。
- **6,785-token prompt**（>4096 触发 chunked prefill，第二次命中 prefix cache）
  两次输出均正常、无 NaN/`!`，验证 checkpoint 写入/恢复正确。
- 服务端未出现 `KPool host slot rows disagree`，证明命中的 host rows 与 #19 一致。

### 4.4 trace 对比（prefill 窗口，rank0）

| 指标 | 改动前 | 改动后 |
|---|---:|---:|
| `aten::item` 次数 | 450 | 178 |
| item 阻塞 | **1927.6 ms** | **0.2 ms** |
| `aten::nonzero` | 68 | **0** |
| `aten::copy_` 阻塞 | 1966.3 ms | 17.8–18.5 ms |

窗口 token 数不同（2060 vs 268），但 item/nonzero 的差异是结构性的：KDA checkpoint
的每层同步已经消失。

### 4.5 两个残留的定位与处理

用 `torch_profiler_record_shapes=true` 抓了带形状的 trace，并用"事件时间落在哪个
Python 帧区间"（比 `External id` 可靠）重新归因：

**（1）`nonzero=306`：不是设备同步，是 CPU 掩码索引**

- 形状全部是 `bool[3] / bool[5] / bool[7]`，位置在 `gdn_attn.build`
  （`query_lens_cpu[non_spec_sequence_masks_cpu]`、`block_table_tensor[mask]`）；
- 掩码和 qsl 都是 **CPU tensor**，`aten::nonzero` 在 CPU 上执行（~7 µs/次），
  没有 D2H 排空，不是性能问题，无需修改。

**（2）真正的残留：`gdn_attn.build` 里的 `repeat_interleave`（已修）**

```python
spec_token_masks = torch.repeat_interleave(
    spec_sequence_masks,      # device bool
    query_lens,               # CPU int
    output_size=query_lens_cpu[-1].item(),
)
```

DLC 的 `repeat_interleave`（tensor repeats）内部**逐元素回读 host**（每次一个 D2H），
一个 mixed step 就是几十 ms。修复：DLC 分支改为在 CPU 上
`torch.repeat_interleave(spec_sequence_masks_cpu, query_lens_cpu)`，再一次
`async_tensor_h2d` 上传。

实测（同一 C8 bench + 18 s profile 窗口）：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| trace 内 `aten::item` | 2595 | 1473 |
| item 总阻塞 | 111.8 ms | **2.5 ms** |
| mixed 每步 item 阻塞 | 15.0 / 54.6 / 41.7 ms | **0.6 / 0.7 / 0.6 ms** |
| `repeat_interleave` 内 item | 1224 | 204（0.3 ms） |

随后又把"每 step 34 个 KDA group 各上传一份相同 mask"合并为 1 次：
`gdn_attn.build` 用内容 key（`device + query_start_loc_cpu + spec mask` 的字节）
在 `cm_base._dlc_spec_mask_cache`（runner 每 step 新建、各 group 浅拷贝共享）里缓存
上传结果。实测每个 mixed 窗口的 `aten::repeat_interleave` 事件
**68 → 2**（即 34 次调用只剩 1 次真正计算+上传），item 阻塞维持 0.4–0.6 ms/步。

**（3）1876-token chunked prefill 的 `tolist()`（已降级）**

- 该步 pool mapping 由 `MultiGroupBlockTable.compute_slot_mapping` 直接走 #19
  （不经 `_fused_mapping`），host 侧暂无 positions，仍会回退一次 D2H；
- 回退路径已改为 `tensor.cpu().numpy().tolist()`（C 速度），trace 中
  `kpool_speculative` 的 `<genexpr>` 帧 1994 → **31**；
- 彻底去掉这一次 D2H 需要把 host rows 生成下移到 `compute_slot_mapping` 入口
  （需要把 `seq_lens_cpu/positions` host 数组传进去），列为后续可选项。

**（4）仍未处理**

- decode 每步 275 次同步 `aten::copy_`（约 12 ms）：每层 metadata H2D，
  属 reshape_offset/H4 方向，按计划暂不动。
