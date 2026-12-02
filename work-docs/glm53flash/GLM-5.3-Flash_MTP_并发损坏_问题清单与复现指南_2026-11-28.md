# GLM-5.3-Flash MTP 并发损坏：问题清单、复现指南与研究方向

日期：2026-11-28
适用：GLM-5.3-Flash-Mix、TP=8、TYD、RT ABI 4.0.0、最新 release-glm53flash 系列分支
前置文档：
- `GLM-5.3-Flash_MTP_100%接受率_服务侧根因排查_2026-11-27.md`（排查全过程）
- `GLM-5.3-Flash_MTP_长上下文并发100%接受率复现_2026-11-27.md`（早期 100% 复现，结论已更正）

---

## 1. 一句话结论

**只要一个 decode step 里同时存在 MTP 的 spec-decode 行和非 spec 行
（另一个请求正在 chunk prefill），spec 行的 hidden state 就会变成 NaN，
输出随之乱码、logprobs 非有限；退化后 MTP draft 必然全中，表现为
`acceptance length 4.00 / 100%`。**

这不是数据问题、不是版本问题，也不是已测算子的问题。

---

## 2. 哪些 case 有问题（已验证）

### 2.1 受影响

| 条件 | 说明 |
|---|---|
| 开启 MTP（`num_speculative_tokens >= 1`） | num_spec=3 已在新栈复现；num_spec=1 在 2026-11-27 旧栈上复现（新栈待补测） |
| 同一个 forward 里 ≥1 个 spec 请求 + ≥1 个非 spec 行 | 另一起请求正在 prefill/chunk-prefill 即可 |
| 或同一 forward 里 ≥2 个 spec 请求 | 也会损坏（混批是充分条件之一） |
| 任意上下文长度 | 2K / 8K / 32K / 256K 都可触发；长上下文只是后果更明显 |
| 任意调度/缓存配置 | graph / eager、prefix cache 开 / 关、async scheduling 开 / 关都复现 |

最小触发例子（2K 以内、两条普通短请求同时发）：

```text
C2 + MTP=3  → 2/2 请求返回 HTTP 400（logprob 非有限）
```

只发一条、等它结束再发第二条（无重叠）不触发。

### 2.2 不受影响

| 条件 | 结果 |
|---|---|
| 关闭 MTP（`--speculative-config` 留空） | C2/C4/C8 全部正确 |
| MTP + 单请求（C1，无混批） | 正确 |
| 纯 prefill / 长上下文 prefill 本身 | 正确（no-MTP 与 C1 都验证过） |

> 注：**纯 spec 批（多请求同时 decode、无 prefill）是否 100% 安全尚未证实**。
> 现有复现里第一次损坏都发生在混批的首个 verify 步，之后即使进入纯 spec 批
> 也已被污染，无法单独判定。

### 2.3 现象分级

| 级别 | 现象 |
|---|---|
| L1 | 请求返回 `HTTP 400 {"message":"Out of range float values are not JSON compliant"}` |
| L2 | 文本从第 2~3 个 token 起出现跨语言乱码（`alisving...`、`!!!`、`Loch Loch`、`oser` 等） |
| L3 | 输出退化为重复（`//...`、`.`、`!`），MTP 全中，日志出现 `Mean acceptance length: 4.00 / 100%` |
| L4 | 长上下文并发下吞吐看似「正常」，实际输出不可用 |

判定要点：**先看日志里的 400，再看 acceptance**。acceptance 4.00 只说明
draft 复读成功，不说明输出正确。

---

## 3. 如何复现

### 3.1 环境

```bash
export PATH=/root/workspace/.venv/bin:$PATH
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_LOGGING_LEVEL=INFO
```

设备节点（容器内可能缺失；主设备号取自 sysfs）：

```bash
for i in $(seq 0 7); do
  test -e /dev/cltech$i || mknod /dev/cltech$i c \
    $(cut -d: -f1 /sys/devices/virtual/chipltech/cltech$i/dev) \
    $(cut -d: -f2 /sys/devices/virtual/chipltech/cltech$i/dev)
done
```

### 3.2 启动（生产 graph 配置）

```bash
cd /root/workspace
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 VLLM_LOGGING_LEVEL=INFO \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > log/mtp_repro/service.log 2>&1 &
```

最短复现（eager、无 prefix cache，便于加日志）：

```bash
PORT=18005 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 \
nohup setsid bash work-docs/glm53flash/vllm-cl/docs/glm5_flash/start_glm5_flash_vllm_cl.sh \
  --eager --no-enable-prefix-caching --max-num-batched-tokens 32768 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > log/mtp_repro/service_eager.log 2>&1 &
```

对照组：去掉 `--speculative-config` 即为 no-MTP。

判据：日志出现 `Application startup complete`，`curl /health` 返回 200。

### 3.3 发请求

仓库内探针（推荐）：

```bash
python3 work-tests/glm53-flash/probe_mtp_batch_regression_20261128.py --n 2
python3 work-tests/glm53-flash/probe_mtp_batch_regression_20261128.py --n 4
python3 work-tests/glm53-flash/probe_mtp_batch_regression_20261128.py --n 8
```

等价的最小 curl（两条并发即可）：

```bash
P='你好，请用一句话介绍你自己。'
for i in 1 2; do
  curl -s http://127.0.0.1:18005/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"GLM-5.3-Flash-Mix\",\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}],\"max_tokens\":24,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":1}" &
done; wait
```

### 3.4 预期结果（2026-11-28 最新栈实测）

| 场景 | 期望（有 bug） |
|---|---|
| MTP C2 | 2/2 返回 400 |
| MTP C2 + `--no-enable-prefix-caching` | 2/2 返回 400 |
| MTP C4 | 1/4 返回 400，其余可能正常或乱码 |
| MTP C8 | 2/8 返回 400 |
| no-MTP C2 / C4 | 全部正常（算术、事实、指令跟随都对） |

如果 no-MTP 也开始失败，先怀疑环境/驱动，而不是本问题：
`lsmod | grep chipltech`、`peek.sh -s status`、`cltechpd_clnt -s --full`。

### 3.5 日志侧证据

```bash
# 非有限 logprob
grep -c "Out of range float values" log/mtp_repro/service.log

# 退化后的虚假 100%
grep "SpecDecoding metrics" log/mtp_repro/service.log | tail -3
# 期望看到 Mean acceptance length: 4.00 ... Per-position 1.000, 1.000, 1.000
```

### 3.6 逐层定位 NaN（进阶）

在 `vllm_cl/worker/dlc_model_runner.py::execute_model` 里给
`self.model.<...>.layers` 注册 forward hook，把每层输出的前 2 行写到
`/tmp/dlc_layers.log`（仅 TP0，限制前若干 step）。观察：

- `tokens=4`（纯 spec）：数值有限；
- `tokens=24`（4 spec + 20 prefill）：`layers.0` 输出即为 `nan`。

注意：hook 引入的 D2H 同步会改变时序，可能降低复现率，需多跑几次。

---

## 4. 目前掌握的事实（用于后续分析）

1. **损坏点**：`layers.0`（KDA 层）输出的 spec 行已经是 NaN；输入 positions 正确。
2. **元数据正确**（dump 校验）：
   `spec_query_start_loc=[0,4]`、`non_spec=[0,20]`、
   `spec_token_indx=[0,1,2,3]`、`non_spec_token_indx=[4..23]`、
   `spec_state_indices=[1,2,3,4]`、`num_accepted_tokens=[1]`。
3. **block 无冲突**：KDA 组两请求首列 `[1,2]`，KPool 组 `[1..4]` / `[5..8]`。
4. **单算子正常**（生产形状 syntest 全通过）：KDA conv update、recurrent decode
   （含 token_state_pages、accepted 不同）、chunk prefill（chunk=32）、
   kpool append/compress、#19 slot mapping（已有 B=2 多请求用例）、sparse MLA、
   indexer、MHC pre/post、rejection sampler。
5. **混批分支是当前最主要的未覆盖路径**：
   `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py`
   在 `num_prefills>0` 时走
   `mixed_qkv.index_select(0, spec_token_indx)` +
   `spec_conv_out=torch.empty(...)` +
   `merged=torch.empty(...); index_copy_(spec/non_spec)`。
   纯 spec 分支直接复用连续 buffer，不需要这些步骤。

---

## 5. 已排除项（不要重复踩）

- random 数据集：只是让退化更容易被看见，不是触发条件（真实文本同样复现）。
- 版本落后：全量重建到最新 release + RT ABI 4.0 + 《精度问题修复》全部 5 个修复后仍复现。
- prefix cache / KDA checkpoint 路径：`--no-enable-prefix-caching` 仍复现。
- CUDA graph / eager、async scheduling：两种都复现。
- KPool 投机事务、block-table H2D 跳过、GDN 元数据缓存、MTP topk 共享：
  逐个关闭仍复现。
- 拒绝采样器、MHC pre/post、KDA 三个算子：op 级单测全部通过。

---

## 6. 后续研究方向（按优先级）

### P0：把 NaN 定位到具体张量

在 `kimi_gdn_linear_attn.py` 的混批分支加一次性 dump（仅首个混批 step、仅 TP0）：

1. 输入：`mixed_qkv`（spec 行）、`g1_spec`、`beta_spec` 是否有限；
2. `spec_conv_out`（conv 输出）是否有限；
3. `core_attn_out_spec`（recurrent 输出）是否有限；
4. `core_attn_out_non_spec` 是否有限；
5. `merged` 在 `index_copy_` 之前/之后是否覆盖了全部 24 行。

判据：
- 若 `spec_conv_out` 已 NaN → 查 `causal_conv1d_update` 在 `index_select` 视图上的调用
  （`out=torch.empty` + null slot 不写 → 未初始化内存）。
- 若 `core_attn_out_spec` 已 NaN → 查 `fused_recurrent_kda` 在 `out=None` 时
  分配的缓冲是否被完整写入。
- 若两者都有限、`merged` NaN → 是 `torch.empty` 未覆盖行或 index 覆盖不全。

### P0：把“混批 + spec”做成 op 级用例

用真实调用形态构造：
`qkv=[1,24,3HD]` → `index_select(0,[0,1,2,3])` → `split` → `reshape(1,4,H,D)`，
`raw_g/beta` 用 dim=1 的 `index_select`，`cu_seqlens=[0,4]`，
`state_indices=[[1,2,3,4]]`，`num_accepted_tokens=[1]`。
与 CPU 参考对比，看 conv / recurrent 是否复现 NaN。
（现有 `test_op_accepts_model_split_views` 覆盖了 split 视图，但没有
`index_select` + 非连续父 buffer 的组合。）

### P1：审计 `torch.empty` 缓冲的写满假设

- `spec_conv_out`、`merged`、`spec_out`（out=None 时算子内部分配）；
- 当 slot=0（NULL page）时 kernel 约定“输出由调用方预清零”，
  若调用方给的是 `torch.empty` 就会读出垃圾。
- 建议先统一改为 `torch.zeros` 做 A/B：若 NaN 消失，说明是未初始化内存，
  再决定是补零成本更低还是修 kernel 写满。

### P1：核对 compacted 元数据与 kernel 的 batch 假设

- `num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]`、
  `spec_query_start_loc` 是压缩后的；
- 但 `q/k/v` 是 `index_select` 出来的子批；
- 需要确认两者行序严格一致（尤其 padded graph bucket 下，
  `num_spec_decodes` 与真实请求数不同时）。可在 dump 中同时打印
  `num_spec_decodes`、`draft_cpu`、`spec_query_start_loc`、`state_indices` 行数。

### P2：结构性规避（可作为修复前的稳定方案）

- 在 DLC runner 中，当 `num_prefills > 0` 且存在 spec 请求时，
  把 spec 子批与 prefill 子批拆成两次 forward（各自独立的 metadata/graph）；
- 或者对混批 step 禁用 spec（退化为普通 decode），只在纯 spec step 投机。
- 代价是混批期间吞吐下降，但可以先把“静默错误输出”变成“性能回退”。

### P2：回归门禁

把“MTP + C2 短请求”加入发布前必测项：

```bash
# 期望：20 次里 0 次 HTTP 400，且输出与 no-MTP 一致
for i in $(seq 20); do
  python3 work-tests/glm53-flash/probe_mtp_batch_regression_20261128.py --n 2
done
```

目前该门禁在最新栈上 100% 失败，修复后应转为全绿。

### P3：其他与本案相邻但独立的问题

- `custom_dlc_kda_chunk_prefill` 在 chunk=128、T=512、H=8 时把设备打挂
  （PC=4803、`trf0_uf/trf1_uf`）；生产用 chunk=32 不触发，需要单独修。
- 2M-token 专用 KV cache kernel 已入源码但未重建；
  跑 2M 上下文前要先重建 kernel/pytorch。

---

## 7. 相关文件

| 用途 | 路径 |
|---|---|
| 并发复现探针 | `work-tests/glm53-flash/probe_mtp_batch_regression_20261128.py` |
| 长请求抓取 | `work-tests/glm53-flash/run_longctx_capture_20261127.py` |
| 服务探针（7 条短请求） | `work-tests/glm53-flash/probe_service_health_20261127.py` |
| needle 长文本构造 | `work-tests/glm53-flash/make_needle_prompts_20261127.py` |
| 排查全过程 | `work-docs/glm53flash/GLM-5.3-Flash_MTP_100%接受率_服务侧根因排查_2026-11-27.md` |
| 精度问题清单 | `work-docs/glm53flash/GLM-5.3-Flash_精度问题修复.md` |
| 混批代码位置 | `vllm/vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` |

---

## 7. 根因与修复（2026-11-30）

### 7.1 定位过程

1. 在 `kda.py` 的混批分支加一次性 dump（`DLC_MTP_MIXED_DUMP=1`，仅 layer 0）：
   - 输入 `qkv_spec`（conv 后）、`g1_spec`、`beta_spec`、`spec_state_indices` 全部有限；
   - `state_pre_forward`（进入该层前的 recurrent state pages 0..8）有限；
   - `core_attn_out_spec`（`fused_recurrent_kda(out=None)` 的返回）**NaN**（每层 1024 个元素，
     集中在个别 head），merge 之后把 NaN 带进 `core_attn_out`。
   - 即：**NaN 是该次 recurrent decode 调用自己产生的**，不是上游 state 污染。
2. 把该次调用的真实输入存盘后离线重放：**同样的数据、contiguous 布局 → 无 NaN**。
3. 打印 kernel 入参 stride：
   ```
   conv_stride=(3072, 1)  view_stride=(12288, 3072, 128, 1)  contig=False
   ```
   `_rearr()` 对 `qkv_spec.split(...)` 的结果做 `reshape(1,-1,H,D)` 时返回的是
   **非连续 view（token pitch=3072）**，不是拷贝。
4. op 级最小复现（`torch.dlc_kda_recurrent_decode`）：
   - q/k/v 为同一 parent 的 strided view（pitch 3072 / 3336 / 4096）→ **NaN**，
     且 state 被写坏；
   - 同样的数据 `.contiguous()` 后 → **0 NaN**，输出与 sentinel 全写满。

### 7.2 根因

`DLC_Custom_Kernel/dlc_kernels/attention/kda/dlc_kda_recurrent_decode.cpp` 的
`plan_bf16_head_cache()` / `preload_qkv()`：

```cpp
uint last = offset + (end-1)*stride[2] + (H-1)*stride[1] + width - 1;
uint end_block = physical_bf16_index(input, last) / 256 + 1;
// HBM2VMem 按 256 元素块整块搬
```

DMA 跨度按 **256 元素块向上取整**。当 strided view 的最后一个元素**正好落在
parent storage 末尾**时（混批路径的 conv 输出恰好是 `[T, 3*1024]`，view 覆盖到
storage 末端），取整后的块会**越过分配边界多读**，读到未分配/残留数据 →
部分 head 出现 NaN。

C1（纯 spec）也传同样的 strided view，但其 parent 是 in_proj 的 `[T, 3336]`
（有 264 列 slack），多读的块仍在 allocation 内，所以不触发——这解释了
"只有混批出现、C1 正常"。

### 7.3 修复（workaround，已合入工作区）

`vllm/vllm/models/glm5next/common/kda.py` 的 `_rearr()` 对非连续 view 强制
`contiguous()`：

```python
def _rearr(x):
    view = x.reshape(1, -1, self.local_num_heads, self.head_dim)
    if not view.is_contiguous():
        view = view.contiguous()
    return view
```

### 7.4 验证

**A. eager、无 prefix cache、MTP=3**

| 场景 | 修复前 | 修复后 |
|---|---|---|
| C2 并发 | 2/2 HTTP 400 | **2/2 OK** |
| C4 并发 | 1/4 HTTP 400 | **4/4 OK** |
| C8 并发 | 2/8 HTTP 400 | **8/8 OK** |
| 6,785-token prompt ×2 | 可能损坏 | 输出正常，无 NaN/`!` |
| 日志 `Out of range float values` | 有 | 0 |

**B. 生产 graph 配置（FULL_DECODE_ONLY + prefix cache，MTP=3）**

| 场景 | 结果 |
|---|---|
| C2 / C4 / C8（24 token + logprobs） | 2/2、4/4、8/8 全 OK |
| C8 2048/256 冷 | TTFT 11.77 s，TPOT 77.96 ms，63.2 tok/s |
| C8 2048/256 热 | TTFT 2.30 s，TPOT **55.14 ms**，**114.5 tok/s** |
| C2 2048/256 | TTFT 0.72 s，TPOT 30.65 ms，57.8 tok/s |
| 6,785-token prompt ×2 | 输出正常 |
| `Mean acceptance length` | 2.14 / 2.63 / 2.70 / 3.00（不再出现 4.00） |
| Per-position acceptance | ≈0.80 / 0.50–0.63 / 0.33–0.56 |
| 日志 `Out of range float values` | 0 |

### 7.5 后续（建议）

1. **kernel 正式修复**：`plan_bf16_head_cache` 的跨度要 clamp 到
   `storage->dlc_dim0_ * dlc_dim1_` 边界（或按实际元素数而不是 256 块取整搬运），
   之后可以去掉 `_rearr` 的 contiguous 拷贝（目前每层每 spec step 多约 8KB 拷贝，
   34 层 ≈ 272KB/step，可接受但不是最优）。
2. 增加一个 op 级回归用例：strided q/k/v（view 末尾贴住 storage 末尾）→ 输出必须有限。
3. 该修复与并发吞吐无关（eager 验证），graph 模式下的 C8 吞吐需要单独复测。
