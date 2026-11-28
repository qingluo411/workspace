# GLM-5.3-Flash Host Profiler 分析与“砍 launch”P0 复审

日期：2026-11-28  
数据：`log/hostprof_20261128/trace/`（rank0 TP0，`torch_profiler_with_stack=true`）  
分析脚本：`work-tests/glm53-flash/hostprof_analyze_20261128.py`  
对照数据：`log/klog_perf_apply_20261128/phase_reports/`（MTP=3，2K 输入，C1/C8）

> 口径提醒：profiler 与 `DLC_SYN_PROF_CYCLE=1` 都会放大绝对时间，本文只用**次数、
> 占比、形状分桶**下结论；MTP + C>1 输出仍损坏（已交接），MTP 数据只用于时序分析。

---

## 0. 结论速览

1. **prefill 的 wall time 有大半不是算子在算，而是 host 在等**：2060-token
   prefill 窗口 2188.6 ms，其中 `aten::item` 阻塞 1927.6 ms（88%）。根因是
   **KDA checkpoint 每层一次 `nonzero` + 布尔掩码索引**，34 层共 34 次深队列排空。
   这与算子侧“sparse attention/topk 占 60%”并不矛盾：算子时间是真的，但被 34 个
   同步点切成了 34 段，host 与 device 无法流水。
2. **MTP decode 每次迭代约 720 次设备拷贝任务**（其中 488 次 H2D），host 侧
   `aten::copy_` 阻塞 13.1 ms / 44.7 ms（29%）。`DLC_SYN_COPY_ASYNC=O0` 下每次
   H2D/D2H 都是 `dlcMemCopySync`，单次平均 48 µs，属于“千刀万剐”式串行化。
3. **P0 复审结论**：
   - `reshape_offset` 合并进生产者**成立且应升为 P0**，但重点不是把 copy kernel 变快，
     而是**把 launch 数从每 forward/iter 数百次降到个位数**；
   - `mm_ah` 小 T 批量化**收益远小于预期，建议降为 P2**：这些 GEMM 是权重带宽受限，
     合并只省 launch（C1 约 0.6 ms / 44 ms），不省权重搬运。
4. 本轮新发现的最大单点是 **KDA checkpoint 的 host 同步**，二是 **KPool 推测快照的
   D2H/H2D**，两者都不在算子优化清单里，属于纯 host/元数据问题。

---

## 1. Host trace 总览（rank0）

四个 `execute_context` 窗口（同一 trace，10 个请求）：

| 窗口 | 时长 | 设备任务 | 其中拷贝 | H2D | `aten::item` 次数/阻塞 | `aten::copy_` 阻塞 |
|---|---:|---:|---:|---:|---:|---:|
| prefill 2060 | 2188.6 ms | 3056 | 543 | 238 | 450 / **1927.6 ms** | 1966.3 ms |
| decode（C1, 4 tok） | 44.7 ms | 3770 | 720 | 488 | 13 / 0 ms | **13.1 ms** |
| mixed 3852 | 4357.7 ms | 34269 | 4802 | 2434 | 870 / 3138.6 ms | 3943.5 ms |
| mixed 3864（C8） | 4374.9 ms | 35471 | 5042 | 2774 | 1008 / 3112.5 ms | 3912.2 ms |

- 注意 `item ⊂ copy_`（item 内部就是一次 D2H `copy_`），两列不能相加。
- 全 trace：`aten::copy_` 10910 次 / 14.39 s，其中 **2108 次是 `.item()` 的 D2H
  标量读（11.24 s，其中 186 次单次 >10 ms，即深队列排空）**，其余 8802 次
  （3.15 s）是 H2D / D2D 同步拷贝。
- 单次 prefill forward ≈ **68 个设备任务/层**（3056/45），其中约 1/5 是拷贝。
- MTP C8 decode 一次迭代 ≈ **3770 个设备任务**，与 kernel-log 的 2761 次
  自定义 kernel 调用 + ~1000 次拷贝一致。

非阻塞的 host 计算本身很小：`aten::as_strided` 38220 次、`aten::view` 11550 次、
`aten::empty` 17953 次，合计只有几十 ms 量级；`aten::repeat_interleave` 0.39 s
已是最大项之一。**host 的问题不是“算得慢”，而是“等得多 + 提交得碎”。**

---

## 2. 根因 1（P0）：KDA checkpoint 每层一次 `nonzero` 同步

### 现象

prefill 窗口里 450 次 `item` 中有 **34 次是长阻塞**（8–118 ms，合计 1901.7 ms），
其前后调用序列固定为：

```
aten::gt → aten::index → aten::nonzero → count_nonzero ×2
        → zeros → zero_ → fill_ → aten::item
```

34 = KDA 层数。每个 KDA 层各来一次；counts 也吻合：prefill 窗口
`nonzero=68`（2/层）、`gt=102`、`where=68`。

### 代码位置与成因

`vllm/vllm/models/glm5next/common/kda.py:581-602`：

```python
checkpoint_valid_indices = getattr(checkpoint, "valid_indices", None)
...
checkpoint_keep = checkpoint_dest_indices > 0
checkpoint_valid_indices = checkpoint_valid_indices[checkpoint_keep]  # 布尔掩码 → nonzero
checkpoint_dest_indices = checkpoint_dest_indices[checkpoint_keep]    # 同上
```

DLC 上布尔掩码索引 `t[bool_mask]` 走 `aten::index` → `nonzero`，而 `nonzero`
返回动态 shape，**必须回 host 拿 count**，于是每次都是一次全队列排空。
`checkpoint_prefill` 在 GLM5 里是硬编码开启的（`kda.py:218`
`num_prefill_checkpoint_blocks=1`），所以**每个 prefill forward 都有 34 次同步**。

更糟的是：`MambaPrefillCheckpointBuilder.build`（
`vllm/vllm/model_executor/layers/mamba/checkpoint.py:113-146`）**早就在 CPU 上
算好了 `valid_rows` 并放进 `valid_indices`**，KDA 层却又用设备侧 `dest>0` 重新
过滤一遍，等于把已经知道的答案丢弃后重新用 GPU 求。

> 待现场确认：prefill 窗口 `gt=102`（≈3/层）、`where=68`，说明
> `(indices>0)&(offsets>0)` 的 fallback 至少部分时候也在跑（即 `valid_indices`
> 可能为 None）。下一轮在 `kda.py:581` 打一行一次性日志确认即可，两种情况的
> 修法都在下面的方案里。

### 修复方案（低风险，建议先做）

1. **把 `dest>0` 过滤挪回生产者（CPU）**：builder 里用 CPU block table
   （`input_batch.block_table[gid].block_table.np`，按 `request_rows/checkpoint_cols`
   查表）得到 `keep`，直接产出**已过滤**的 `valid_indices`/`state_indices`/
   `offsets`，并打 `prefiltered=True`；
2. `kda.py` 侧 `if checkpoint.prefiltered: 直接用`，删掉两处布尔掩码索引；
3. 若某些路径拿不到 CPU block table，退而求其次：在 builder 末尾做**一次**
   `keep.cpu()`（每 step 一次，发生在 45 层 forward 之前、队列几乎为空，代价 ~µs），
   也比每层一次便宜 34 倍；
4. 附带开关 `DLC_KDA_PREFILL_CHECKPOINT=0`：无跨请求前缀复用诉求时彻底关闭
   checkpoint（连带省掉每层 staging 写入 + index_select/index_copy）。

预期：prefill/mixed 每个 forward 去掉 68 次 `nonzero`、68 次掩码索引、34 次队列
排空；prefill TTFT 预估 −5%~12%（需实测），mixed 的 prefill 段同量级。

---

## 3. 根因 2：KPool 推测快照（MTP 专用）的 D2H/H2D

### 现象

- MTP decode 迭代（44.7 ms）里 `aten::copy_` 阻塞 13.1 ms，275 次，全部 <0.4 ms，
  单次平均 48 µs —— 典型的 O0 同步拷贝叠加。其中约 24 次来自 KPool（22 次 index
  H2D + 2 次 rows D2H），其余主要是每层 metadata 的 `async_tensor_h2d`（归 H4）；
- mixed 窗口里 `kpool_speculative._snapshot` 是 `aten::item` 第一大来源
  （117 次 / 1.34 s；另一窗口 327 次 / 0.22 s），`record` 的 `<genexpr>` 又是
  531 ms。

### 代码位置与成因

`vllm-cl/vllm_cl/kpool_speculative.py`：

- `record()` L159-163：`pool_slot_mapping.detach().cpu().tolist()`。同一 step 内
  11 层共用同一份 mapping（genexpr 计数 3857≈T 证实每 step 只 tolist 一次），
  但 mixed 下 T 很长，这次 D2H + 逐元素 `int()` 仍是同步点；
- `record()` L192-198：`tail_block_table[:, 0]...tolist()`；
- `_snapshot()` L273-281：`torch.tensor(new_indices, device=tensor.device)` 每次
  新建 index tensor（O0 下同步 H2D）+ `index_select`；
- 每个 sparse-MLA 层各调用一次 `record`，11 层 × 2 个 cache = 22 次快照/step；
  而 11 层用的 rows 完全相同，`torch.tensor(rows)` 却各建一份 → 20 次重复 H2D。

### 修复方案

1. **快照索引改由 CPU 元数据直接给出**：`pool_slot_mapping` 的上游（scheduler 的
   block ids / slot 计算）本来就在 CPU 上，让 `compute_kpool_slot_mappings_dlc`
   的调用方顺带产出 touched rows（`slot >> page_shift`），随 metadata 缓存；
   `record` 不再 `tolist()`；
2. **index tensor 预分配**：每 (layer, cache) 复用固定的 int64 device buffer，
   只 `idx[:n].copy_(cpu_list)`；更激进的做法是把 22 个索引向量打包进一个
   pinned staging buffer，一次 H2D；
3. `_snapshot_device_indices`（graph replay 路径）已经是设备索引、无 D2H，保持。

预期：约 20 次同步 H2D/step 消失。O0 下每次 ~40–50 µs → **~1 ms/step**（C1 TPOT
44 ms 的 ~2%），mixed 队列更深时略高；更重要的意义是清掉 O3 化前的 sync 点。
真正的 decode 大头是每层 metadata H2D（275 次/step，见 H4）。no-MTP 无影响。

---

## 4. 根因 3：`KernelDesc::input()` 对非连续 view 的逐次 materialize

`pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:1090-1110`：任何声明为
`dlc_dlc_contiguous` 的输入，若 `is_contiguous_dlc()` 为假（典型原因：slice 后
`storage_offset` 不是 512B 对齐、或最后一维不是对齐倍数），就
`to_contiguous_dlc()` 新建 tensor + `copy_`，**每次 launch 都重新做一遍，没有缓存**。

对应到 trace：

- `_patched_apply`（`patch_linear.py:41`）名下 528 次 `copy_`：都是非连续激活
  （split/transpose 视图）进 GEMM 时被 materialize；
- `kda.py _forward` 283 次：`qkv_proj_states[:num_actual_tokens]`、
  `g1[:, :num_actual_tokens]` 这类切片 + `split` 视图；
- `patch_kda._conv_prefill_op`（`patch_kda.py:113-115`）显式
  `x.transpose(0,1).contiguous()`：每层一次全量激活拷贝（[D,T] bf16）。

修复优先级：
1. **同一 step 内对同一 view 的 materialize 结果做缓存**（key = data_ptr + sizes +
   strides + offset，step 结束时清理）——改一处、收益面最大；
2. **让生产者直接产出消费者要的布局**：`_conv_prefill_op` 改收 token-major
   `[T, D]`（in_proj GEMM 本来就输出 token-major），删掉 transpose+contiguous；
3. split/slice 场景改为“多输出 GEMM”（一次 launch 写多个连续 buffer），
   避免 split 视图产生。

预期：C1 decode 762 次 strided copy（`f32_off0` 562 + `reshape_offset` 114 +
`bf16` 85）→ 目标 <100，省 2~3 ms/iter（5~7%）和 ~600 次 launch。

---

## 5. 根因 4：`DLC_SYN_COPY_ASYNC=O0` 的放大器效应

launcher 默认 `O0`（`dlcMemCopySync`，见 `start_glm5_flash_vllm_cl.sh` 注释：
为规避 graph capture 期间的 H2D 竞争）。在 O0 下**每次 H2D/D2H 都阻塞到队列排空**：
decode 一次迭代 488 次 H2D → 13.1 ms 阻塞。

- 短期：先靠第 2/3/4 节减次数（安全，不动语义）；
- 中期：把 `O3` + caller-stream 修复（`pytorch 97c0f6f1f1`）重新拉出来做
  **capture 稳定性回归**（num_spec=1/2/3、prefix-cache、C1/C8 各 3 次冷启动）；
  通过后仅对 `mixed/decode-eager` 段开异步，capture 段保持同步；
- 注意 `async_copy_level()` 是进程级 static，若要按阶段切换需新增运行时接口，
  不建议用环境变量做 per-phase 控制。

---

## 6. P0 复审 A：`reshape_offset` / copy 合并进生产者

### 现状分桶（kernel-log，C8/C1 decode）

| 形状（src=dst） | C8 次数/iter | C1 次数/iter | 推断来源 |
|---|---:|---:|---|
| int32 `[1..32]`，format=2 | ~430 | ~470 | 每层 GDN/KDA 元数据（qsl/seq_lens/state idx…） |
| int64 `[2/4/8/16/24]` | ~120 | ~90 | qsl / 索引切片 |
| int64 `[3852]/[3864]/[2060]` | ~20 | — | 全量 token 级索引（30KB，便宜） |
| fp32 `[1,4,32]` / `[1,4,24]` | ~27 | ~90 | gate/beta 等 fp32 中间量 |
| bf16 `[128,8/24,T]` | ~85 | ~85 | KDA conv/recurrent checkpoint staging |
| bf16 `[1024,32]`、`[128,8,32]` | ~20 | ~20 | state 拷入/拷出 |

### 判定

- **数量成立**：C8 mixed 窗口共 4802 次拷贝任务（copy_stride 2076 +
  reshape_offset 1509 + H2D 2434 中的一部分），decode 每 iter 约 760 次 strided copy；
- **绝对时间不成立**：单次只有 0.3~4.5 µs（总计 3~8%），所以“优化 copy kernel 本身”
  没意义；
- **真正的成本是 launch/dispatch**：760 次 ×（~3 µs host + ~0.8 µs CRT）≈ 3 ms/iter，
  且 O0 下其中同步的那些还要排队（第 5 节）。

### 合并方案（按收益排序）

1. **元数据大包（blob）**：把每 step 所有小元数据按 512B 对齐打包进一个 pinned
   staging buffer，一次 H2D 到一块 device blob，kernel 用 view/stride 读；
   430+120 次 → 1~2 次/step。这是“合并进生产者”的主战场，需要
   `GDN/KDA/KPool` 三处 metadata builder 配合（`gdn_attn.build` 已有跨层缓存，
   可复用同一 key）。
2. **checkpoint staging 直写**：`chunk_kda_with_fused_gate` 目前先写 staging，再
   `index_select` + `index_copy_` 到真实 state page。把 `checkpoint_dest_indices`
   传进 kernel 直接写目标页，省 2 次 copy + 2 次 index/层（也省掉第 2 节的 68 次
   掩码索引）。
3. **conv prefill 布局**：见第 4 节第 2 条。
4. **`convert_req_index_to_global_index`**：decode 14 次/iter、1.58 ms（C8），
   属于“元数据生产者顺手算掉”的典型，可在 blob 里直接给全局 index。

预期合计：prefill/mixed 每 forward 拷贝任务 5000 → <1500；decode 每 iter
760 → <200，host 侧 −2~4 ms/iter。

---

## 7. P0 复审 B：`mm_ah` 小 T matmul 批量化（建议降级）

### 现状（decode，每 iteration = 1 verify + 3 drafter）

| 派发 | C1 | C8 |
|---|---:|---:|
| `mm_ah_8` | 298 次，5.44 ms（12.3%） | 42 次，0.78 ms |
| `mm_ah_24` | — | 85 次，1.61 ms |
| `mm_ah_32` | — | 160 次，3.04 ms |
| `mm_ah_16` | — | 10.7 次，0.20 ms |

### 判定：只省 launch，不省权重流量

以 C8 主模型 `mm_ah_32` 的典型形状 `[4096,32] × [4096,3336] → [3336,32]` 为例：

- 单次 49 µs，权重 4096×3336×2B = 27.3 MB → 等效带宽 ≈ 560 GB/s，已接近
  实测 HBM 带宽上沿；
- 计算量 4096×32×3336×2 = 0.87 GFLOP → 等效 18 TFLOPS，远低于峰值。

即这些 GEMM 是**权重带宽受限**：把 3 个 draft step 的 T=8 合到一起（若语义允许）
只会减少 launch 次数，不会减少权重搬运；把 T 从 8 pad 到 32 也不会显著变慢。
`mm_ah` 总量只占 C1 迭代 12%、C8 迭代 5%，其中 ~90% 是权重时间。

结论：
- 交叉步批量化**不可行**（draft 是自回归串行，step k+1 依赖 step k 的采样）；
- 跨请求已经批过（T 里已含 8 个请求）；
- 真正可做的只有：同输入多权重融合（qkv / gate-up 已融合）、以及 draft 阶段
  复用 verify 中间结果（算法改动，另议）。

→ **从 P0 降为 P2**，资源继续投在 sparse attention + KPool select_topk（算子侧
31.5% / 33%）与本文第 2/3 节的 host 同步。

---

## 8. 优化清单（按收益/风险）

| # | 项 | 改动点 | 预期 | 风险 |
|---|---|---|---|---|
| H1 | KDA checkpoint CPU 侧过滤 | `vllm/.../mamba/checkpoint.py:113-146`、`kda.py:581-602` | prefill TTFT −5~12%；去 34 次排空/forward | 低 |
| H2 | KPool 快照去 D2H/H2D | `vllm-cl/.../kpool_speculative.py:140-230` | MTP decode −3~10 ms/iter | 低 |
| H3 | materialize 缓存 + conv 布局 | `pytorch/.../DLCKernelLaunch.h:1090`、`patch_kda.py:113` | decode −2~3 ms/iter，少 ~600 launch | 中 |
| H4 | 元数据 blob 合并 | `gdn_attn.build`、KDA/KPool builder | 拷贝任务 −70%，decode −2~4 ms/iter | 中 |
| H5 | checkpoint staging 直写 | `chunk_kda_with_fused_gate` + kernel | 省 2 copy + 2 index/层 | 中 |
| H6 | O0→O2/O3 回归 | launcher + `Copy_cpu.h` | 同步拷贝 275→0/iter | 高（须重跑 capture 回归） |
| O1 | sparse attention + kpool topk | 算子侧，见另文档 | mixed 60%+ | — |

建议顺序：**H1 → H2 → H3 → H4 → H5**（都可独立验证），H6 单独立项。

---

## 9. 复现方法

```bash
# 1) 启动（MTP=3，profiler 打开）
cd /root/workspace
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 \
GLM5_PROFILER_DIR=log/hostprof_20261128/trace \
  bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
    --profile --max-num-batched-tokens 4096 --max-num-seqs 8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}'

# 2) 起 C8 负载（2K in / 256 out），等 prefill 结束进入 decode 后再开窗
python work-tests/glm53-flash/run_concurrency_perf_20261128.py --conc 8 \
  --input-len 2048 --output-len 256 --base-url http://127.0.0.1:18005 \
  --out log/hostprof_20261128/bench_c8 > log/hostprof_20261128/bench.log 2>&1 &
sleep 12
curl -sS -X POST http://127.0.0.1:18005/start_profile
sleep 10
curl -sS -X POST http://127.0.0.1:18005/stop_profile

# 3) 分析
python work-tests/glm53-flash/hostprof_analyze_20261128.py \
  log/hostprof_20261128/trace/dp0_pp0_tp0_dcp0_ep0_rank0.*.pt.trace.json.gz
```

注意：第一次在 prefill 期间 stop 会导致 worker trace 不落盘，必须等 decode 开始
后再 `start_profile`。

---

## 10. 待确认 / 下一步

1. **H1 落地前确认**：GLM5 的 `valid_rows` 与 CPU block table 是否严格一一对应；
   若有 dummy/暖机行需要保留 `dest>0` 语义，则用 CPU 查表实现同样过滤。
2. **H2 落地前确认**：`pool_slot_mapping` 的 CPU 上游是否已包含 page 粒度信息
   （`compute_kpool_slot_mappings_dlc` 的 host 侧入参）。
3. **H6 前置**：先用 `DLC_SYN_COPY_ASYNC=O3` 跑 3 次冷启动 + MTP 1/2/3 + C1/C8，
   确认 `bad_vld_base` 与 qsl 竞争不再出现。
4. 本 trace 中 `aten::sort` 34 次/mixed、`cumsum` 136 次/mixed 尚未归因，
   下轮补（疑似 MTP top-k/采样路径）。
