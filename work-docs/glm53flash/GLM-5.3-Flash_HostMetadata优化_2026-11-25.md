# GLM-5.3-Flash Host Metadata H2D 优化（2026-11-25）

## 1. 优化前现场

B 90% 命中 prefill 的 rank0 host trace：

- 窗口内 `handle_h2d_copy` **935 次**，累计约 **11.55 s**；
- `compute_kpool_slot_mappings_dlc` 13 次调用，累计约 11.55 s；
- 其中 3 次约 3.7 s，host 等的是 target prefill + 前面 metadata H2D 的队列排空。

H2D 归因（调用栈）：

| 次数 | 路径 | 说明 |
|---:|---|---|
| 272 | `gdn_attn.build` → `compute_causal_conv1d_metadata` | GDN causal-conv metadata |
| 272 | `gdn_attn.build` → `checkpoint.build` → `async_tensor_h2d` | KDA checkpoint metadata |
| 185 | `_prepare_inputs` → `block_table.commit_block_table` → `copy_to_gpu` | block table |
| 136 | `gdn_attn.build` → `_build_chunk_metadata` → `async_tensor_h2d` | GDN chunk metadata |
| 13 | `compute_kpool_slot_mappings_dlc` → `starts.new_tensor` | KPool #19 padding scalar |
| 4 | `_update_states` → `_zero_block_ids` | KV block zero ids |
| 其余 | metadata_packer / next-token / spec metadata 等 | 零散 |

其中 **KV zero 的 4 次 H2D 占了约 421.7 ms**，GDN/KPool 的 H2D 单次很小；KPool #19 只有 13 次，不是 873 次。

## 2. 本轮修正

### 2.1 GDN prefill request-level metadata cache

新增 `vllm_cl/patch/patch_gdn_prefill_metadata.py`：

- 缓存 `compute_causal_conv1d_metadata` 的 request-level 结果（`batch_ptr` / `token_chunk_offset_ptr` / `nums_dict`）；
- 缓存 `_build_chunk_metadata` 的 `chunk_indices` / `chunk_offsets`；
- key 为 `query_start_loc_cpu` 字节 + device + backend，最多保留 8 个 step；
- 只复用 request-level 张量，per-group state pages / block table 仍由各层 GDN build 自己处理；
- 可用 `DLC_GDN_PREFILL_META_CACHE=0` 关闭。

效果：GDN causal-conv H2D 272→2，GDN chunk H2D 136→1；GDN 相关 H2D 从 680 降到 3。

commit：`3b1f5af perf(gdn): cache request-level prefill metadata across KDA groups`

### 2.2 KPool #19 scalar H2D

`kpool_worker_slots.py`：

```python
# before
padding = starts.new_tensor(num_tokens) - starts[-1]
starts[-1].add_(padding)

# after
starts[-1].fill_(num_tokens)
```

语义等价，但不再创建 host scalar；KPool #19 的 13 次 scalar H2D 全部消失。

commit：`c13be2a perf(kpool): avoid scalar h2d in slot mapping`

### 2.3 KV block zero ids 异步 staging

`patch_kv_block_zeroer.py`：

- 不再每次 `torch.tensor(block_ids, device=...)` 同步 H2D；
- 使用 persistent pinned CPU buffer + persistent device buffer；
- `cpu[:n].copy_(block_ids)` 后 `gpu[:n].copy_(cpu[:n], non_blocking=True)`；
- zero kernel 仍在同一 stream 上保序，但 host 不再等前一步队列排空。

效果：KV zero 的 4 次 H2D 从 **421.7 ms 降到 0.03 ms**。

commit：`a2ab95d perf(kv): stage zero block ids through pinned buffers`

### 2.4 block table 无变化时跳过 H2D

新增 `vllm_cl/patch/patch_block_table_commit.py`：

- 在每个 `BlockTable` 上维护 `_dlc_block_table_dirty` 和已提交行数；
- `append_row` / `add_row` / `clear_row` / `move_row` / `swap_row` / `clear` 写 CPU 表时置脏；
- `commit_block_table(num_reqs)` 只在表脏了，或本次 batch 比上次已提交的行数更大时，才发 H2D；
- 不改变 block table 的 storage 布局、stride 或 kernel 参数描述符；
- 可用 `DLC_BLOCK_TABLE_DIRTY_SKIP=0` 关闭。

效果（decode-only trace，B 64K 全命中，输出 32）：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| decode 每 step H2D 次数 | 62 | **23** |
| 其中 block table | 37 | **0（稳态 decode）** |
| decode 每 step H2D 总时长 | 约 5–8 ms | **约 0.5–0.6 ms** |
| 首个 decode step H2D | 62 | 48（block table 有新块） |

说明：block table 只有在请求跨过 256-token block 边界、增删/移动请求时才会变化；稳态 decode 的 23 次 H2D 已全部是 checkpoint/其他 metadata，block table 不再每步上传。

### 2.5 已评估但撤回：37 组 block table 合并进同一 bucket

曾实现一版 `block_table_packer.py`，把 37 组 block table 放进同一个 pinned/device bucket，每步只发 1 次 H2D。microbenchmark 中 37 次 `[1,640]` H2D 约 **2.39 ms**，合并成一次约 **0.15 ms**，看起来收益明显。

但模型级 A/B 没有稳定收益，且一次同 acceptance（1.94）的 32-token 对照中 TPOT 为 **42.83 ms vs 36.74 ms**，存在约 6 ms/step 的回退风险。原因是把多组 block table 放进同一个大 storage 后，kernel 参数描述符中的 `dlc_dim0_` 变成整个 bucket 的大小，虽然 2-D view 仍是 contiguous，但对所有消费 block table 的 kernel 都可能改变寻址/缓存行为；这属于高风险的布局级改动，收益又不足以覆盖风险，因此撤回，改为 2.4 的 dirty-skip。

对应测试：`tests/test_block_table_commit_dirty.py`（2 个）。

## 3. 优化后 trace

同一 B 90% 命中窗口：

```text
H2D 次数：935 -> 517
H2D 总时长：11.55 s -> 2.54 ms
```

剩余 H2D：

| 路径 | 次数 | 时间 |
|---|---:|---:|
| checkpoint.build | 272 | 1.26 ms |
| block_table.commit | 185 | 0.62 ms |
| GDN causal conv | 2 | 0.01 ms |
| GDN chunk | 1 | 0.01 ms |
| KPool #19 | 0 | 0 |
| KV zero | 4 | 0.03 ms |

checkpoint/block-table 虽然次数还多，但总时长已经只有约 1.9 ms，不再是 host 关键路径。

### 3.1 decode-only trace（dirty-skip 后）

在 B 64K 全命中、输出 32 的 decode 窗口：

```text
handle_h2d_copy：486 次（22 个 decode step）
稳态 decode：23 次/step，约 0.5–0.6 ms/step
首个 decode step：48 次（block table 有新块）
```

与优化前的 62 次/step 相比，block table 的 37 次/step 已在稳态 decode 全部消失。H2D 次数下降没有带来可观测的 TPOT 改善，说明这部分 H2D 本来就和 device 计算重叠，不在关键路径上；但 host/device 的无效搬运行已被去掉，且没有改变 block table 布局。

## 4. 性能与正确性

非 profiler B 90%：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| TTFT | 13.78 s | **12.92 s** |
| TPOT | 36.00 ms | 36.74 ms（噪声范围内） |
| E2E | 14.90 s | **14.06 s** |

- TTFT −6.2%，E2E −5.6%；
- profiler 同 prompt 轮次的 acceptance 完全一致（79.17%，length 2.583，accepted/drafted 19/24），说明 cache/staging 改动没有改变模型输出；
- 非 profiler 不同 bench 轮次的 acceptance length 会因 `prefix_repetition` prompt 生成差异而波动，不能直接跨轮比较。

测试：

```text
59 passed, 10 subtests passed
ruff check（新增 patch/test 文件）通过
```

## 5. 结论与后续

- 这轮已经把 **B prefill 的 host H2D 等待从 11.55 s 压到 2.54 ms**；最大的 KV zero 等待和 GDN metadata 重复 H2D 都已消除。
- dirty-skip 把稳态 decode 的 block table H2D 从 37 次/step 降到 0，decode 每 step H2D 从 62 降到 23；但 TPOT 无可观测改善，说明 H2D 与 device 计算重叠，后续不应继续为 H2D 次数做高风险重构。
- 已做过 decode-only host trace；下一步 host 优化重点转为 `reshape_offset*`、argmax/copy、KPool slot mapping 等 **发生在 device 执行路径上的 host/device 转换**，而不是继续追 H2D 次数。
