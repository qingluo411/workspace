# GLM-5.3-Flash 算子真实运行时数据导出

日期：2026-11-25  
范围：`custom_dlc_kda_recurrent_decode`、`custom_dlc_kda_chunk_prefill`、
`custom_vllm_kpool_select_topk`  
数据根目录：`/root/workspace/log/op_capture_20261125/`

## 1. 目标

算子优化不能只看 shape：KDA recurrent decode 的行为与 `num_accepted_tokens`
有关，KPool top-k 与数值分布、pool 内容、context 长度有关。因此从真实
GLM-5.3-Flash 服务的 A/B 64K 负载中导出有代表性的运行时输入/输出，供算子同事
直接 replay、profile 和对比修改前后结果。

不逐次 dump，只保留：

- 长上下文 prefill 的**最后两个 chunk**（4096 和最后一个 2560）；
- decode 的**最后几个 target step**（MTP=2，T=3）；
- KPool 的**最后一个 full chunk + 最后一个 partial chunk + 最后几个 decode step**。

## 2. 采集方法

- 模型：`/data/models/GLM-5.3-Flash-Mix`，TP8，只抓 rank0/TP0。
- 服务：`max_model_len=65536`、`max_num_seqs=1`、`gpu_memory_utilization=0.95`、
  `block_size=256`、`mamba_cache_mode=align`、`mamba-prefix-checkpoint-max-per-request=64`、
  `prefix-cache-retention-interval=256`、MTP=2、`--enforce-eager`。
- eager 只用于让 Python 调用点可见；graph replay 下算子输入形状/数值一致。
- KDA 只抓 layer 0（34 层中的第一层），避免每层重复 dump；KPool 只抓 indexer
  layer 0（11 层中的第一层）。
- KDA decode 的 state pool 很大，只保存 `state_indices` 命中的 slots，
  `metadata.json` 记录 `state_pool_shape`；replay 时用零池 + `index_copy_` 重建。
- 为绕过 eager+MTP 下 drafter KV cache 的 #18 zero 布局限制，采集轮设置
  `DLC_KV_ZERO_SKIP_NONCONTIG=1`。该 cache 在读取前会被覆盖，生产不要设置。

## 3. 数据组织

每个 case 一个目录：

```text
metadata.json   形状、dtype、step/layer、query_start_loc、state_slots、accepted 等
tensors.pt      CPU contiguous 输入/输出
```

A：冷 64K，单请求 64000 input / 64 output。  
B：先 warm 57600 token，再发 64000 input / 64 output，实测 90% 左右命中。

每个 phase 的 `manifest.json` 列出选中的代表性 case。

## 4. 代表性 case 与 replay 耗时

### 4.1 KDA chunk prefill

| phase | case | T | 耗时/layer |
|---|---|---:|---:|
| A | `capture_0477_A_chunk_t4096_pid4679` | 4096 | 86.04 ms |
| A | `capture_0511_A_chunk_t2560_pid4679` | 2560（最后 chunk） | 53.83 ms |
| B | `capture_0511/0545_B_chunk_*` | 4096 / 2560 | 86.03 / 53.85 ms |
| B | `capture_1667/1701_B_chunk_*`（自然文本） | 4096 / 2560 | 86.03 / 53.85 ms |

### 4.2 KDA recurrent decode

| phase | case | T | accepted | 耗时/layer |
|---|---|---:|---:|---:|
| A | `capture_1871/1905/1939/1973_A_decode_t3` | 3 | 1 | 0.61–0.62 ms |
| B | `capture_1837/1871/1905/1939_B_decode_t3` | 3 | 1 | 0.62 ms |
| B | `capture_2755/2789/2823/2857_B_decode_t3` | 3 | 1,1,1,**2** | 0.62 ms |

64K 随机/自然 prompt 的 MTP 接受率很低（0–12.5%），所以多数 decode case 的
`num_accepted_tokens=1`；B 自然文本的最后一个 step 是 2。若需要更多 accepted=2/3，
提高 `DLC_KDA_CAPTURE_DECODE_LIMIT` 或换更自然的 prompt 重采。

### 4.3 KPool select_topk

| phase | case | query T | context | 耗时/layer |
|---|---|---:|---:|---:|
| A | `kpool/capture_0017_A_t4096_seq61440` | 4096 | 61440 | 369.81 ms |
| A | `kpool/capture_0018_A_t2560_seq64000` | 2560 | 64000 | 235.92 ms |
| A | `kpool/capture_0079..0082_A_t3_seq64062..64065` | 3 | ≈64K | 0.70–0.71 ms |
| B | `kpool/capture_0001_B_t2560_seq64000` | 2560 | 64000 | 235.93 ms |
| B | `kpool/capture_0061..0064_B_t3_seq64062..64065` | 3 | ≈64K | 0.70–0.71 ms |

这些都是**单层**耗时；整模 KPool 有 11 个 indexer 层，KDA chunk 有 34 层。

## 5. 打包

按 `manifest.json` 选出的代表性 case 已打包：

```text
/root/workspace/log/op_capture_20261125/glm53-flash-opdata-A-selected-20261125.tar.gz
/root/workspace/log/op_capture_20261125/glm53-flash-opdata-B-selected-20261125.tar.gz
/root/workspace/log/op_capture_20261125/SHA256SUMS
```

A 包约 143 MiB，B 包约 209 MiB；完整数据仍在 A/B 根目录。

## 6. Replay

```bash
# KDA decode + chunk（A/B）
python /root/workspace/work-tests/glm53-flash/replay_kda_captures.py \
  --capture-root /root/workspace/log/op_capture_20261125/A --op both
python /root/workspace/work-tests/glm53-flash/replay_kda_captures.py \
  --capture-root /root/workspace/log/op_capture_20261125/B --op both

# KPool（示例，完整 bundle 列表见 README）
python /root/workspace/work-tests/glm53-flash/replay_kpool_select_topk.py \
  --capture-root /root/workspace/log/op_capture_20261125/A/kpool \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0017_A_t4096_seq61440 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0018_A_t2560_seq64000 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0079_A_t3_seq64062 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0080_A_t3_seq64063
```

所有 replay 均通过逐位/逐元素对比：

- KDA decode：`out` + 被索引 state 全部 `mismatch=0`；
- KDA chunk：`out` + `final_state` + `checkpoint_state` 全部 `mismatch=0`；
- KPool：输出 `mismatch=0`。

## 7. 代码改动（采集时临时改动，导出后已移除）

> 2026-11-25 数据导出完成后，已按项目要求从 `vllm-cl` 移除所有中间张量捕获
> 代码；当前 `vllm-cl` 只保留 `_CHUNK_SIZE=32` 这一项算子优化改动。
> 下面列表仅用于说明这批数据是如何产生的，相关文件已不在工作区。

- 新增 `vllm-cl/vllm_cl/kda_capture.py`（已删除）：
  - opt-in KDA decode/chunk 抓取；
  - 按 34 层 stride 只抓指定 layer；
  - decode state pool 只抓命中的 slots；
  - 环形保留最后 N 个 step/chunk，`FLUSH` 文件触发写盘。
- `vllm-cl/vllm_cl/patch/patch_kda.py`（capture hook 已删除，保留 `_CHUNK_SIZE=32`）：
  - `_recurrent_decode_op` / `_chunk_prefill_op` 曾调用 capture hook。
- `vllm-cl/vllm_cl/kpool_capture.py`（已删除）：
  - 曾增加 `DLC_KPOOL_CAPTURE_LAYERS/LAYER_INDEX`，只抓 indexer layer 0。
- `work-tests/glm53-flash/capture_ab_runtime.py`：
  - A/B 请求驱动，写 `/tmp/dlc_kda_capture.json` 作为 worker env 的 fallback。
- `work-tests/glm53-flash/replay_kda_captures.py`：
  - KDA decode/chunk replay + 逐位对比 + 计时。
- `vllm-cl/vllm_cl/patch/patch_kv_block_zeroer.py`（已恢复原状）：
  - 采集时曾新增 `DLC_KV_ZERO_SKIP_NONCONTIG=1` 调试开关。

## 8. 证据与入口

- 数据 README（目录、case、复现命令）：
  `/root/workspace/log/op_capture_20261125/README.md`
- A manifest：
  `/root/workspace/log/op_capture_20261125/A/manifest.json`
- B manifest：
  `/root/workspace/log/op_capture_20261125/B/manifest.json`
- replay 结果：
  `A/replay_both_results.json`、`A/kpool/replay_results.json`
  `B/replay_both_results.json`、`B/kpool/replay_results.json`
- 服务日志：
  `A/service_run3.log`、`B/service.log`
- 请求结果：
  `A/request.json`、`B/request1.json`、`B/natural_request.json`
