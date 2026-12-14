# GLM-5.3-Flash 算子真实运行时数据（A/B 64K）

日期：2026-11-25  
来源：真实 GLM-5.3-Flash-Mix 服务，TP8，rank0/TP0，KDA layer 0，KPool indexer layer 0。  
用途：给算子同事做针对性优化，尤其是随数值/接受 token 数变化的分支。

## 1. 采集口径

- 模型：`/data/models/GLM-5.3-Flash-Mix`
- 服务：`max_model_len=65536`、`max_num_seqs=1`、`gpu_memory_utilization=0.95`、
  `block_size=256`、`mamba_cache_mode=align`、`mamba-prefix-checkpoint-max-per-request=64`、
  `prefix-cache-retention-interval=256`、MTP=2、`--enforce-eager`。
- **eager 仅用于让 Python 调用点可见**；算子输入与 graph replay 时一致。
- 只抓 TP0；其他 rank 数据形状相同、数值不同。
- KDA 每次只抓 layer 0，避免每层重复 dump；如需其他层，改
  `DLC_KDA_CAPTURE_LAYER_INDEX` 后重跑。
- KPool 每次只抓 indexer layer 0（`DLC_KPOOL_CAPTURE_LAYERS=11`、
  `DLC_KPOOL_CAPTURE_LAYER_INDEX=0`）。

> `DLC_KV_ZERO_SKIP_NONCONTIG=1` 是本次 eager+MTP 采集的调试开关：drafter KV
> cache 的 block stride 有 padding，#18 zero 算子无法按页 zero；该 cache 在读取前
> 会被覆盖，因此采集轮跳过。生产不要设置。

## 2. 目录

```text
A/                         冷 64K，单请求 64000 input / 64 output
  capture_*_chunk_*        KDA chunk prefill（layer 0）
  capture_*_decode_*       KDA recurrent decode（layer 0）
  kpool/capture_*          KPool select_topk（indexer layer 0）
  manifest.json            选中的代表性 case
B/                         90% prefix 命中 64K；先 warm 57600，再发 64000
  capture_*_chunk_*        KDA chunk prefill（随机 prompt + 自然文本 prompt）
  capture_*_decode_*       KDA recurrent decode（随机 prompt + 自然文本 prompt）
  kpool/capture_*          KPool select_topk
  manifest.json            选中的代表性 case
```

每个 case 目录：

```text
metadata.json   形状、dtype、step/layer、query_start_loc、state_slots、accepted 等
tensors.pt      CPU contiguous 输入/输出（KDA decode 只存被索引的 state slots）
```

## 3. 代表性 case

### A 冷 64K

| 算子 | case | 形状/数值 | replay 中位耗时 |
|---|---|---|---|
| KDA chunk | `capture_0477_A_chunk_t4096_pid4679` | T=4096, H=8, Dk=Dv=128 | 86.04 ms |
| KDA chunk | `capture_0511_A_chunk_t2560_pid4679` | T=2560（最后一个 chunk） | 53.83 ms |
| KDA decode | `capture_1871/1905/1939/1973_A_decode_t3` | T=3, accepted=1 | 0.61–0.62 ms |
| KPool prefill | `kpool/capture_0017_A_t4096_seq61440` | T=4096, context=61440 | 369.81 ms |
| KPool prefill | `kpool/capture_0018_A_t2560_seq64000` | T=2560, context=64000 | 235.92 ms |
| KPool decode | `kpool/capture_0079..0082_A_t3_seq64062..64065` | T=3, context≈64K | 0.70–0.71 ms |

### B 90% prefix 命中

| 算子 | case | 形状/数值 | replay 中位耗时 |
|---|---|---|---|
| KDA chunk | `capture_0511/0545_B_chunk_*` | T=4096 / T=2560（随机 prompt） | 86.03 / 53.85 ms |
| KDA chunk | `capture_1667/1701_B_chunk_*` | T=4096 / T=2560（自然文本） | 86.03 / 53.85 ms |
| KDA decode | `capture_1837/1871/1905/1939_B_decode_t3` | T=3, accepted=1 | 0.62 ms |
| KDA decode | `capture_2755/2789/2823/2857_B_decode_t3` | T=3；最后一步 **accepted=2** | 0.62 ms |
| KPool prefill | `kpool/capture_0001_B_t2560_seq64000` | T=2560, context=64000（随机） | 235.93 ms |
| KPool prefill | `kpool/capture_0082_B_t2560_seq64000` | T=2560, context=64000（自然文本） | 235.93 ms |
| KPool decode | `kpool/capture_0061..0064_B_t3_seq64062..64065` | T=3 | 0.70–0.71 ms |

注意：64K 随机/自然 prompt 的 MTP 接受率很低（0–12.5%），因此 decode 的
`num_accepted_tokens` 主要是 1；B 自然文本的最后一个 step 是 2。若要更多
accepted=2/3 的样本，可提高 `DLC_KDA_CAPTURE_DECODE_LIMIT` 或换更自然的 prompt。

## 4. 打包下载

已按 `manifest.json` 选出代表性 case，打包为：

```text
/root/workspace/log/op_capture_20261125/glm53-flash-opdata-A-selected-20261125.tar.gz
/root/workspace/log/op_capture_20261125/glm53-flash-opdata-B-selected-20261125.tar.gz
/root/workspace/log/op_capture_20261125/glm53-flash-opdata-tools-20261125.tar.gz
/root/workspace/log/op_capture_20261125/SHA256SUMS
```

`selected/A`、`selected/B` 是符号链接目录；tar 使用了 `-h` 解引用，包内是真实文件。
完整数据仍在 `A/`、`B/`，包只保留代表性 case 以控制体积。A 包约 143 MiB，
B 包约 209 MiB，tools 包约 6 KiB；tools 内含 README、两个 replay 脚本和
`run_replay_examples.sh`。

## 5. 解包后使用

```bash
mkdir -p glm53-opdata && cd glm53-opdata
tar xzf /path/to/glm53-flash-opdata-A-selected-20261125.tar.gz
tar xzf /path/to/glm53-flash-opdata-B-selected-20261125.tar.gz
tar xzf /path/to/glm53-flash-opdata-tools-20261125.tar.gz

# KDA
python tools/replay_kda_captures.py --capture-root A --op both
python tools/replay_kda_captures.py --capture-root B --op both

# KPool（完整示例见 tools/run_replay_examples.sh）
bash tools/run_replay_examples.sh .
```

包内路径是相对路径：`A/`、`B/`、`tools/`；`A/kpool/` 下是 KPool case。
`tools/README.md` 与本文相同。

## 6. Replay

KDA（decode + chunk）：

```bash
python /root/workspace/work-tests/glm53-flash/replay_kda_captures.py \
  --capture-root /root/workspace/log/op_capture_20261125/A --op both
python /root/workspace/work-tests/glm53-flash/replay_kda_captures.py \
  --capture-root /root/workspace/log/op_capture_20261125/B --op both
```

KPool：

```bash
python /root/workspace/work-tests/glm53-flash/replay_kpool_select_topk.py \
  --capture-root /root/workspace/log/op_capture_20261125/A/kpool \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0017_A_t4096_seq61440 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0018_A_t2560_seq64000 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0079_A_t3_seq64062 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0080_A_t3_seq64063 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0081_A_t3_seq64064 \
  --bundle /root/workspace/log/op_capture_20261125/A/kpool/capture_0082_A_t3_seq64065
```

Replay 脚本默认 1 次 warmup + 3 次计时，并做逐位/逐元素对比；输出
`replay_*_results.json`。

## 7. 复现

启动脚本：

```text
/root/workspace/log/op_capture_20261125/start_A.sh
/root/workspace/log/op_capture_20261125/start_B.sh
```

请求驱动：

```bash
python /root/workspace/work-tests/glm53-flash/capture_ab_runtime.py \
  --phase A --capture-root /root/workspace/log/op_capture_20261125/A
python /root/workspace/work-tests/glm53-flash/capture_ab_runtime.py \
  --phase B --capture-root /root/workspace/log/op_capture_20261125/B
```

环境变量：

| 变量 | 说明 |
|---|---|
| `DLC_KDA_CAPTURE_DIR` | KDA 输出根目录 |
| `DLC_KDA_CAPTURE_OPS` | `decode,chunk` |
| `DLC_KDA_CAPTURE_DECODE_LIMIT` / `CHUNK_LIMIT` | 保留最后 N 个 step/chunk |
| `DLC_KDA_CAPTURE_LAYERS` / `LAYER_INDEX` | 34 层 KDA 中抓哪一层 |
| `DLC_KPOOL_CAPTURE_DIR` | KPool 输出根目录 |
| `DLC_KPOOL_CAPTURE_LAYERS` / `LAYER_INDEX` | 11 个 indexer 层中抓哪一层 |
| `DLC_KPOOL_CAPTURE_MIN_SEQ_LEN` | 过滤 warm 请求（B 用 63000） |

如果 worker 没有继承 `DLC_KDA_*` 环境变量，`capture_ab_runtime.py` 会写
`/tmp/dlc_kda_capture.json`，`kda_capture.py` 会自动回退读取该文件。
