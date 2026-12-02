# GLM-5.3-Flash 长上下文 + 并发 MTP 100% 接受率：服务侧根因排查

日期：2026-11-27 起，最后更新：2026-11-28
关联文档：`GLM-5.3-Flash_MTP_长上下文并发100%接受率复现_2026-11-27.md`（该文把
100% 归因为 `random` 数据集诱导）。本文按“模型服务本身可能有问题”的假设重新
设计实验，并确认：**并发 batch 下 MTP 投机路径会产生错误输出/非有限 logits**，
100% 接受率只是退化输出的伴随现象之一，不是数据集独有的。

## 1. 结论摘要（截至 2026-11-28）

1. **服务确实有问题**：**MTP + 并发 ≥2** 时，普通短请求也会输出乱码，
   且部分请求 logprobs 为非有限值（API 返回
   `Out of range float values are not JSON compliant`）。
2. **no-MTP + 任意并发完全正常**；MTP + 单请求（C1）正常。
   问题在 MTP 的“多 token verify + batch>1”路径，不在数据、不在调度本身。
3. 损坏从**一帧 verify 的第 2~3 个 token** 开始：第 1 个 token 与 C1 一致
   （`1`，logprob ≈ -0.635），之后出现 `logprob=-5` 量级的乱码 token。
4. 用逐层 forward hook 已确认：**spec 行与 chunk-prefill 行同批**时，
   `layers.0`（KDA 层）输出在 spec 行上直接是 **NaN**；纯 spec 的 batch 正常。
   该步的 spec 元数据（qsl / token_indx / state pages / accepted）经 dump 校验全部正确。
5. 100% 接受率是上述退化的**伴随现象**：输出退化成重复/乱码后，3 个 draft 全部命中。
6. **“版本落后”已被排除**：全量重建到同事 rebase 好的最新 release 分支
   （RT ABI 4.0.0），并包含《精度问题修复》里的全部 5 个修复后，
   MTP C2 仍 2/2 返回 400；no-MTP 同一构建完全正确。
7. 已排除的触发因素（实测）：prefix cache / mamba align 迁移、CUDA graph、
   async scheduling、block-table H2D 跳过、GDN 元数据缓存、KPool 投机事务、
   MTP topk index 共享、vllm-cl 11-25 perf 批次、拒绝采样器、MHC pre/post、
   KDA conv/recurrent/chunk-prefill 单算子（生产形状 syntest 全部通过）。
8. **修复前建议**：并发服务关闭 MTP（`--speculative-config` 留空）；
   单请求可继续 MTP=3。长上下文验收不要用 `random` 数据集。

## 2. 复现方法

### 2.1 环境变量

```bash
export PATH=/root/workspace/.venv/bin:$PATH
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_LOGGING_LEVEL=INFO
```

设备节点（容器内 `/dev/cltech*` 可能缺失，按 sysfs 主设备号补）：

```bash
for i in $(seq 0 7); do
  test -e /dev/cltech$i || mknod /dev/cltech$i c \
    $(cut -d: -f1 /sys/devices/virtual/chipltech/cltech$i/dev) \
    $(cut -d: -f2 /sys/devices/virtual/chipltech/cltech$i/dev)
done
```

### 2.2 最短复现服务（eager + 无 prefix cache，便于定位）

```bash
cd /root/workspace
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 VLLM_LOGGING_LEVEL=INFO \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --eager --no-enable-prefix-caching \
  --max-num-batched-tokens 32768 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > log/mtp_service_rootcause_20261127/service.log 2>&1 &
```

生产等价的 graph 配置同样复现：

```bash
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > log/mtp_service_rootcause_20261127/service_graph.log 2>&1 &
```

去掉 `--speculative-config` 即为 no-MTP 对照。

### 2.3 请求方法

**A. 最小复现（2 条相同短请求并发）**

```bash
python3 /tmp/probe_rows.py    # 见第 2.4 节脚本
```

**B. 原 100% 接受率复现（32K/C4 random，chat 端点）**

```bash
vllm bench serve \
  --backend openai-chat --base-url http://127.0.0.1:18005 \
  --endpoint /v1/chat/completions --model GLM-5.3-Flash-Mix \
  --tokenizer /data/models/GLM-5.3-Flash-Mix --trust-remote-code \
  --dataset-name random --random-input-len 32768 --random-output-len 128 \
  --num-prompts 4 --max-concurrency 4 --ignore-eos --temperature 0 \
  --seed 20261112 --ready-check-timeout-sec 0 --disable-tqdm --save-result \
  --result-dir log/mtp_service_rootcause_20261127/rand32k_c4 \
  --result-filename result.json
```

**C. 普通请求探针（长请求前后各一次，逐字对比）**

```bash
python3 work-tests/glm53-flash/probe_service_health_20261127.py \
  --out log/mtp_service_rootcause_20261127/probe_before.json
# 发送长上下文请求
python3 work-tests/glm53-flash/probe_service_health_20261127.py \
  --out log/mtp_service_rootcause_20261127/probe_after.json
```

### 2.4 判据

- 同一 prompt、temperature=0，C1 与 C2 的第 1 个 token 应一致；
- 出现 `HTTP 400 Out of range float values are not JSON compliant` 即说明该请求
  至少一个位置的 logprob 为 nan/-inf；
- 普通请求输出出现 `alisving`、`oser`、`Loch Loch` 之类跨语言乱码即判定损坏。

## 3. 复现结果

### 3.1 批量 × 上下文矩阵（MTP=3，logprobs 探测）

| 输入长度 | 并发 | 结果 |
|---:|---:|---|
| 2K / 8K / 32K | 1 | 全部正常，logprobs 有限 |
| 2K / 8K / 32K | 2 | **至少 1 条 400，另一条乱码** |
| 2K / 8K / 32K | 4 | **1~2 条 400，其余乱码** |

**与上下文长度无关，只与 batch>1 有关。**

### 3.2 MTP vs no-MTP（相同普通请求并发）

| 配置 | 并发 | 结果 |
|---|---:|---|
| MTP=3 | 4~8 | 多条乱码 / HTTP 400 |
| MTP=3（生产 graph 配置） | 2~4 | 同上，稳定复现 |
| MTP=1 | 2 | 损坏 |
| no-MTP | 8 | 8/8 正常（算术、事实、指令跟随全部正确） |

生产等价配置（`FULL_DECODE_ONLY` graph、`max-num-batched-tokens=4096`）实测：

```text
== C2 ==  row0 OK, row1 400
== C4 ==  1 条 400，其余乱码
```

### 3.3 逐 token 对照（同一 prompt，greedy）

C1：
```
('1', -0.635) ('.', 0.0) (' ', 0.0) (' **', 0.0) ('拆', -0.16) ...
```
C2 请求 1：
```
('1', -0.537) ('ató', -4.98) ('oser', -4.43) ('ving', -5.34) ...
```
第 1 个 token 相同，第 2 个 token 的 logprob 变成 -5 量级 → **target verify 的
logits 在第 2 个位置已经错误**。

### 3.4 长上下文原现象

32K/C4 random（seed 20261112）与 256K/C2 的 `acceptance length=4.00`、
`per-position 1.000/1.000/1.000` 均为退化输出导致：模型进入重复循环，
MTP 的 draft 只是复读，必然全部命中。no-MTP 在相同 32K random 输入下同样
退化成 `//...` 重复，说明退化不是 MTP 引入的；但 **普通请求在 MTP+C2 下的
乱码是 MTP 路径独有**，是服务缺陷。

## 4. 长请求后的普通请求检查

- 32K random 请求完成后，7 个短探针仍全部正确（算术 907、人数 6 等），
  说明没有跨请求的持久污染；
- 但 256K/并发场景下的 100% 本身仍不可信：它不是“模型学会了 +1”，而是
  输出退化后的自洽。

## 5. 已排除项（均为实测）

| 假设 | 关闭方式 | 结果 |
|---|---|---|
| prefix cache / mamba align / state migration | `--no-enable-prefix-caching` | 仍损坏 |
| CUDA graph | `--eager` | 仍损坏 |
| async scheduling / async spec decode | `--no-async-scheduling` | 仍损坏 |
| padded drafter batch | `disable_padded_drafter_batch=true` | 该配置在 GLM KPool indexer 上直接报错，不可用 |
| block-table H2D 跳过 | `DLC_BLOCK_TABLE_DIRTY_SKIP=0` | 仍损坏 |
| GDN 元数据持久/预填充缓存 | `DLC_GDN_META_PERSIST=0 DLC_GDN_PREFILL_META_CACHE=0` | 仍损坏 |
| MTP 专用 GDN spec 快路径 | `DLC_GDN_SPEC_META_FAST=0` | 仍损坏（eager 本来不走） |
| KPool 投机回滚事务 | `DLC_KPOOL_SPECULATIVE_TRANSACTION=0` | 仍损坏 |
| MTP topk index 共享 | `DLC_MTP_INDEX_SHARE=0` | 仍损坏 |
| vllm-cl 11-25 perf 批次 | worktree 退到 `a8049e9`(11-24) | 仍损坏 |
| MHC 多 token 合批 | no-MTP C8（同样 8 token） | 正常，排除 |

结论：嫌疑收敛到 **MTP verify 的 target 前向本身**（多 token + batch>1），
即 KDA spec conv/recurrent、KPool append/select 或 sparse MLA 在
`spec_state_indices_tensor` 为 2-D 且 B>1 时的行为。

## 6. 根因定位进展（2026-11-28 续查）

### 6.1 已确认的事实链

1. 触发条件：**同一个 decode step 里同时存在 spec-decode 行和非 spec 行**
   （另一个请求在 chunk prefill）。C1 从不混批所以正常；C2/C4、256K/C2 都会
   长时间处于混批状态。第二个请求只有 1 个 token（"hi"）也足以触发。
2. 损坏位置：**第 0 层的输出已经在 spec 行上是 NaN**。用 forward hook dump
   `language_model.model.layers.N` 的输出，tokens=24（4 spec + 20 prefill）
   的那一步，layer 0 两行输出全为 `nan`；同一次运行里 tokens=4（纯 spec）
   的每一步都是有限值。
3. layer 0 是 KDA 层（`layers.0.self_attn` 的 metadata 是
   GDNAttentionMetadata），其输入 positions 正确。
4. 该步的 spec 元数据经 dump 校验**完全正确**：

```text
spec_query_start_loc    [0, 4]
non_spec_query_start_loc[0, 20]
spec_token_indx         [0, 1, 2, 3]
non_spec_token_indx     [4, 5, ..., 23]
spec_state_indices      [1, 2, 3, 4]
num_accepted_tokens     [1]
num_actual_tokens       24
```

5. block table 没有串行/重叠：gid 0-2（KDA）两请求分别是 `[1,2,3,4]` 与
   `[5,6,7,8]`（首列 `[1,5]`），KDA 组首列 `[1,2]`。
6. 单算子层面（全部通过，含生产形状）：
   - `dlc_kda_recurrent_decode`：B=2、4 token/请求、accepted {2,2}/{3,1}、
     token_state_pages → PASS（补了 B≠TC 的用例，注意索引张量必须是
     kernel 期望的 `[TC, B]` 布局，否则会误报失败）；
   - `kda_causal_conv_update`：state_len=6、lengths {4,4}、accepted 2/3、
     1/4、4/4 → PASS；
   - `kpool_append_compress`：B=2 lengths {4,4}/{4,1} → PASS；
   - sparse MLA、indexer、KPool 事务、MHC pre/post（含带 offset 的视图）、
     rejection sampler（B=2/4、3 个 draft）→ 全部通过。

### 6.2 结论

NaN 不是由 spec 元数据、block 分配或已测算子产生的，而是由 **KDA layer 的
spec 分支在混批时** 产生：spec 子批（4 token）与非 spec 子批（20 token）
各自调用 `causal_conv1d_update` / `fused_recurrent_kda`，其输出再通过
`merged.index_copy_` 回填 `core_attn_out`。在纯 spec 时这几个缓冲是连续的、
零初始化的；混批时走 `index_select` + 合并路径，spec 行拿到 NaN。

下一步定位（按优先级）：

1. 在 `kimi_gdn_linear_attn.py` 里对混批分支逐段 dump：
   `mixed_qkv_spec`、`spec_conv_out`、`core_attn_out_spec`、
   `core_attn_out_non_spec`、`merged`，确认 NaN 首次出现的位置；
   重点看 `torch.empty` 缓冲是否被 kernel 完整写入（null slot 时不写）。
2. 若 NaN 出现在 `spec_conv_out`，则是 `causal_conv1d_update` 在
   `index_select` 视图上的问题，可用真实混批输入加一个 op 级用例。
3. 若 NaN 出现在 `core_attn_out_spec`，检查 `fused_recurrent_kda` 在
   `out=None`（混批）时分配的缓冲与 `num_accepted_tokens` 的配合。

### 6.3 附带发现（独立问题，需单独提 issue）

`custom_dlc_kda_chunk_prefill` 在 **chunk=128、T=512、H=8** 时会把设备打挂：

```bash
cd /root/workspace/vllm-cl
DLC_SKIP_VERSION_CHECK=1 python3 -m pytest tests/test_glm5_kda_chunk_prefill_op.py -k chunk
# 卡住；peek_stuck -t 0 显示 pc=4803, Halted, trf0_uf/trf1_uf
```

现象：cltech0 两个 XYS 都停在 PC=4803，报 `trf0_uf / trf1_uf`（TRF
underflow），进程挂死；需 `cltechpd_clnt -s --full` 复位。生产用
`_CHUNK_SIZE=32` 不触发，但 kernel 对 chunk=128 的越界仍需修。

### 6.4 当前建议（修复前）

1. 生产并发场景先关闭 MTP（`--speculative-config` 留空）。
2. 单请求 C1 可以继续用 MTP=3。
3. 长上下文验收不要用 `random` 数据集判断模型是否「学会 +1」。

## 7. 排查用的临时开关（已全部回滚）

排查期间加过以下开关，逐一验证后**都已回滚**，当前 `vllm/`、`vllm-cl/`
工作区是干净的：

| 变量 | 作用 | 结果 |
|---|---|---|
| `DLC_GDN_SPEC_META_FAST=0` | 关闭 GDN spec 元数据快路径 | 仍损坏 |
| `DLC_MTP_INDEX_SHARE=0` | 关闭 topk 复用 | 仍损坏 |
| `DLC_KPOOL_SPECULATIVE_TRANSACTION=0` | 关闭 KPool 回滚事务 | 仍损坏 |
| `DLC_BLOCK_TABLE_DIRTY_SKIP=0` | 关闭 block-table H2D 跳过 | 仍损坏 |
| `DLC_GDN_META_PERSIST=0` / `DLC_GDN_PREFILL_META_CACHE=0` | 关闭 GDN 元数据缓存 | 仍损坏 |

保留的资产：`DLC_Custom_Kernel/syntests` 里新增的 B≠tokens 用例（全部通过），
以及 `work-tests/glm53-flash/` 下的探针脚本。

## 8. 产物

> 面向他人的问题清单/复现指南见
> `GLM-5.3-Flash_MTP_并发损坏_问题清单与复现指南_2026-11-28.md`。


- 服务日志：`log/mtp_service_rootcause_20261127/service_*.log`
- 探针脚本：`work-tests/glm53-flash/probe_service_health_20261127.py`
- 长请求抓取：`work-tests/glm53-flash/run_longctx_capture_20261127.py`
- needle 生成：`work-tests/glm53-flash/make_needle_prompts_20261127.py`
- 批量矩阵：`work-tests/glm53-flash/probe_nan_matrix_20261127.py`

## 9. 版本快照与更新记录（2026-11-28）

同事怀疑「版本落后」也可能是该问题的来源。更新前的各仓库状态：

| 仓库 | 分支 | HEAD | 日期 |
|---|---|---|---|
| LLVM | main | 5365a2947db6 | 2026-11-25 |
| CLsim | main | 59a6ea7 | 2026-11-25 |
| DLCSynapse | main | 0dd51cda | 2026-11-27 |
| DLC_Custom_Kernel | release-glm53flash-3 | 6e6b0cbda | 2026-11-24 |
| DLC_CL | main | 7842307 | 2026-11-19 |
| pytorch | release-glm53-flash | 93aa52cb8d | 2026-11-24 |
| vllm | release-glm53flash | 2450561268 | 2026-11-23 |
| vllm-cl | release-glm53flash | 1ea99d0 | 2026-11-25 |

更新方式：`git fetch --all --prune` 后把 kernel / pytorch / vllm / vllm-cl
rebase 到 `origin/main`；更新前为每个仓库打 `backup-20261128` 标签，回滚
方式为 `git checkout <branch> && git reset --hard backup-20261128`。

注意：`DLC_Custom_Kernel` 新增的 B≠tokens syntest 已备份为
`/tmp/dlc_kernel_syntests_20261128.patch`，更新后可重新应用。

## 10. 仓库更新结果（2026-11-28 执行）

> 说明：10.1–10.4 是**早期尝试**（自己 rebase 到 main）。后来确认远端
> release 分支已由同事 rebase 好，最终做法是直接拉取同名分支，见 10.5；
> 10.1–10.4 仅作过程记录保留。

按同事「版本落后」的怀疑，参考 `helper/update.sh` / `helper/compile.sh`
对全部仓库做了 fetch 与差异评估：

| 仓库 | 分支 | 更新前 HEAD | 与 origin/main | 处理 |
|---|---|---|---|---|
| LLVM | main | 5365a29 | 同步 | 无需更新 |
| CLsim | main | 59a6ea7 | 同步 | 无需更新 |
| DLCSynapse | main | 0dd51cda | 同步 | 无需更新 |
| DLC_CL | main | 7842307 | behind 15 | **已 fast-forward 到 5eaad72** |
| DLC_Custom_Kernel | release-glm53flash-3 | 6e6b0cbda | ahead 25 / behind 51 | 已 rebase 到 `main-rebase-20261128` = 33a9321e0 |
| pytorch | release-glm53-flash | 93aa52cb8d | ahead 10 / behind 28 | 已 rebase 到 `main-rebase-20261128` = df27dbc126 |
| vllm | release-glm53flash | 2450561268 | ahead 33 / behind 31 | 已 rebase 到 `main-rebase-20261128` = 3635ac8bb9 |
| vllm-cl | release-glm53flash | 1ea99d0 | ahead 25 / behind 72 | **无法机械 rebase，已中止** |

### 10.1 为什么 vllm-cl 不能直接 rebase

`vllm-cl origin/main` **不包含 GLM-5.3-Flash 插件**：全仓库只有 1 个文档提到
glm5，`vllm_cl/patch/models/` 下只有 `patch_glm4_1v.py` / `patch_glm4_moe.py`，
没有 `patch_glm5next.py`。release 分支上的 GLM5 代码（MTP、KDA、KPool）
只存在于 release 线。

把 release 线 rebase 到 main 时，7 个共享文件（`sparse_mla.py`、
`awq_marlin.py`、`patch/__init__.py`、`patch_kv_cache_utils.py`、
`patch_linear.py`、`patch_import_manifest.yaml`、`dlc_model_runner_v2.py`）
需要把 GLM5 语义合并进 v0.30.1rc0 的新 API，属于**移植工作**而不是机械 rebase，
强行合并会得到不可运行的插件。

### 10.2 回滚方式

```bash
# 四个仓库都已保留两端：
git -C <repo> checkout <release-branch>      # 当前工作区（可运行）
git -C <repo> checkout main-rebase-20261128  # rebase 结果（供评估）
git -C <repo> reset --hard backup-20261128   # 回到更新前
```

当前工作区已全部切回 release 分支（`DLC_Custom_Kernel/release-glm53flash-3`、
`pytorch/release-glm53-flash`、`vllm/release-glm53flash`、
`vllm-cl/release-glm53flash`），DLC_CL 为 main。

### 10.3 main 上与本案相关、release 线没有的提交（候选 cherry-pick）

- `DLC_Custom_Kernel`: `4cd78dfa2 perf: #8560 optimize mhc_pre ...`、
  `582822797 fix(kda): align speculative conv and recurrent state handling`
  （后者是 token_state_pages 的上游版本，release 已有等价实现）。
- `vllm-cl`: `1fcd55a feat(kv-staging,batching): stage mixed prefill and decode
  batches`、`c76f88b feat(kv-staging,pd): handoff the first token and MTP
  verification window` —— **与本次「spec 行 + prefill 行混批」的触发条件高度相关**，
  值得优先评估。
- `pytorch`: `4e47795c32` / `de28f54aea`（KDA chunk prefill checkpoint API）。

### 10.4 下一步建议

1. 先用 `main-rebase-20261128` 的 **kernel + pytorch** 重建并跑本案的 C2/mixed
   batch 复现；这两个库向后兼容，风险最低，可直接验证「新 kernel 是否修复」。
2. 若确认修复来自 kernel/pytorch，则把对应提交 cherry-pick 回 release 线，
   不需要动 vllm-cl。
3. vllm/vllm-cl 若确需升到 v0.30.1rc0，应作为独立的「GLM5 插件移植」任务评估，
   不能与本次问题修复混在一起。

### 10.5 远端同名分支更新（2026-11-28 最终）

按同事说明，直接拉取远端**同名 release 分支**（远端已 rebase 好），本地不做
rebase：

| 仓库 | 分支 | 更新前 | 更新后 | 新增提交 |
|---|---|---|---|---|
| DLC_Custom_Kernel | release-glm53flash-3 | 6e6b0cbda | **40e321847** | 69 |
| pytorch | release-glm53-flash | 93aa52cb8d | **a50881d06b** | 34 |
| vllm | release-glm53flash | 2450561268 | **169b91900c** | 42 |
| vllm-cl | release-glm53flash | 1ea99d0 | **6617b62** | 102 |

其中与本案直接相关的提交：

- kernel `40e321847 revert: c13a91839 (mhc_pre #8560 perf opt) — local workaround
  for 1K precision regression`
- vllm `169b91900c fix(glm5): preserve physical checkpoint pages and KV group ownership`
- vllm-cl `be32f20 fix(glm5): isolate grouped KV zeroing and MTP cache metadata`
- vllm-cl `9fdc948 fix(mtp): refresh proposer metadata across graph replays`
- vllm-cl `027461a fix(mtp): refresh proposer CUDA-graph inputs before capture and replay`

回滚：`git -C <repo> reset --hard backup-20261128`（四个仓库均已打该标签）。
注意源码已新于安装产物，需要重建 kernel / DLC_CL / pytorch / vllm / vllm-cl。

## 11. 全量重建与版本更新后的复测（2026-11-28）

按 `helper/compile.sh` 从头全量编译（含 RT ABI 4.0 升级）：

- clang：`DLC RT ABI version: 4.0.0`
- CRT：`/usr/local/chipltech/simulator/lib/dlc_crt.rtabi` = `4.0.0`，
  4 个 hex 头为 `0TYD`
- `libcustom_dlc_perf_lib.so` 03:30、`libsynapse_core.so` 03:15、
  `libsimulator.so` 03:14，均为本次构建产物
- 版本：vllm `0.2.8.dev21268+g169b91900`、vllm-cl
  `0.1.dev270+g6617b628a`、torch 2.5.0

构建中唯一的问题：`uv pip install -e vllm` 因 venv 内 setuptools 75.8
不支持 PEP 639 的 `license = "Apache-2.0"` 失败；把 setuptools 升到
`80.10.2`（满足 vllm 的 `>=77,<81`）后重装成功。

### 11.1 复测结果（生产 graph 配置，MTP=3）

| 场景 | 结果 |
|---|---|
| MTP C2（同 prompt，连跑 3 轮） | **每轮两条都 HTTP 400**（non-finite logprob） |
| MTP C4 | 1/4 HTTP 400 |
| no-MTP C2 | 2/2 正确 |
| no-MTP C4 | 4/4 正确 |

结论：**「版本落后」不是本问题的根因**。在同事 rebase 好的最新 release
分支（kernel 40e321847 / pytorch a50881d06b / vllm 169b91900c /
vllm-cl 6617b62）+ RT ABI 4.0 上，MTP 并发仍然稳定损坏，no-MTP 并发正常。
此前定位的「spec 行 + prefill 行混批导致 layer0 输出 NaN」仍然成立。

下一步仍是第 6.2 节的层内 dump（`kimi_gdn_linear_attn.py` 混批分支），
或在 vllm-cl 中把 spec/non-spec 子批改为不共享 `core_attn_out`/临时缓冲。

## 12. 精度修复文档评审与最新一次拉取复测（2026-11-28 04:0x）

### 12.1 `GLM-5.3-Flash_精度问题修复.md` 记录的 5 个问题

| # | 问题 | 修复提交 | 本环境是否已含 |
|---|---|---|---|
| 1 | KDA checkpoint：staging 行号被当成物理 page ID | vllm `169b91900c` | 是 |
| 2 | KV block 清零丢失 group owner（同号 block 清错 pool） | vllm `169b91900c` + vllm-cl `be32f20` | 是 |
| 3 | MTP KPool 错用 token group 页表（长请求 pool 写入被跳过） | vllm `169b91900c` + vllm-cl `be32f20` | 是 |
| 4 | MTP graph staging 污染 proposer 的 `arange`（非均匀 query 边界错） | vllm-cl `be32f20` | 是 |
| 5 | MHC pre 两-token 优化 1K 精度回归（workaround 回退） | kernel `40e321847` | 是 |

### 12.2 又拉到的新提交

- `DLC_Custom_Kernel` `116ba6227`、`pytorch` `e01dfd80df`：
  `spasre_attention_kv_cache add specialized KV cache kernels for 2097152 tokens`
  （2M 上下文专用 kernel；本次未重建，131K 配置不触发）
- `vllm-cl` 3 个：`0b79cb5 fix(kpool): roll back rejected target rows during
  FULL graph replay`、`0aa40d0 fix(mtp): refresh proposer metadata across graph
  replays`、`6ae4844 feat(glm53): restore opt-in TP4 KDA offload`（纯 Python，
  editable 立即生效）

### 12.3 最新版本上的复测（MTP=3，生产 graph）

| 场景 | 结果 |
|---|---|
| C2（prefix cache 开） | **2/2 HTTP 400** |
| C4（prefix cache 开） | 1/4 HTTP 400 |
| C8（prefix cache 开） | 2/8 HTTP 400 |
| C2（`--no-enable-prefix-caching`） | **2/2 HTTP 400** |
| C4（`--no-enable-prefix-caching`） | 1/4 HTTP 400 |
| no-MTP C2/C4（同一构建） | 全部正确 |

结论：上述 5 个精度修复 + 最新 vllm-cl 3 个提交都**没有**消除本问题；
关掉 prefix cache 也复现，说明与 checkpoint 路径无关。问题仍是第 6 节定位的
「spec 行与 prefill 行同批 → layer0 输出 NaN」。

### 12.4 注意

kernel / pytorch 源码已包含 2M token 专用 kernel，但当前安装的
`libcustom_dlc_perf_lib.so` / torch 尚未重建这两处；131K 与本次复现不受影响，
若要跑 2M 上下文需先重建两者。

## 13. 当前状态一览（2026-11-28）

### 13.1 代码与环境

| 项 | 值 |
|---|---|
| DLC_Custom_Kernel | `release-glm53flash-3` @ `116ba6227`（含 2M-token 专用 kernel，**未重建**） |
| pytorch | `release-glm53-flash` @ `e01dfd80df`（同上，**未重建**） |
| vllm | `release-glm53flash` @ `169b91900c` |
| vllm-cl | `release-glm53flash` @ `0b79cb5` |
| DLC_CL | `main` @ `5eaad72` |
| LLVM / CLsim / DLCSynapse | main，已随全量构建安装 |
| RT ABI | **4.0.0**（clang / CRT / hex 头 `0TYD` 一致） |
| 已安装 | `libcustom_dlc_perf_lib.so`(03:30)、`libsynapse_core.so`、`libsimulator.so`、torch 2.5.0、vllm `0.2.8.dev21268+g169b91900`、vllm-cl `0.1.dev270+g6617b628a`（vllm-cl 之后又更新到 0b79cb5，纯 Python） |

### 13.2 复现矩阵（最新栈，生产 graph，MTP=3）

| 场景 | 结果 |
|---|---|
| MTP C2（prefix cache 开） | 2/2 HTTP 400 |
| MTP C2（`--no-enable-prefix-caching`） | 2/2 HTTP 400 |
| MTP C4 | 1/4 HTTP 400 |
| MTP C8 | 2/8 HTTP 400 |
| no-MTP C2 / C4 | 全部正确 |

### 13.3 结论与下一步

- 根因范围：**KDA layer 的混批 spec 分支**（`kimi_gdn_linear_attn.py` 的
  `mixed_qkv_spec` / `spec_conv_out` / `core_attn_out_spec` / `merged` 路径），
  NaN 在 layer0 已产生；不是元数据、不是 block 分配、不是已测算子。
- 下一步：在该分支逐段 dump 中间张量，确认 NaN 首次出现点（可能是
  `torch.empty` 缓冲未被 kernel 完整写入，或 `index_copy_` 未覆盖全部行）。
- 需要时再重建 kernel/pytorch 以启用 2M-token 专用 kernel（当前 131K 配置不需要）。
