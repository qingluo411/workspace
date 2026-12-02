# GLM-5.3-Flash：开启 EP（专家并行）验证与性能对比

日期：2026-12-01
栈：kernel `perf-apply-20261128`（含 #8535 应用 + `db1da46a6` 回退 HBM reduce）、
pytorch `perf-apply-20261128`（`a3757450d8` staging 复用）、vllm/vllm-cl `release-glm53flash`

## 1. 结论

1. **EP 可以开**：288 experts 按 ep_size 均分，MTP 草稿模型、prefix cache、
   C1/C2/C4/C8 全部正常，**未复现 W4A16 HBM reduce 挂死**。
2. **`--moe-ep-size 4`（ep=4 + 组内 TP=2，72 experts/rank）综合最好**：
   短上下文 C16 吞吐 `+11.4%`、C32 `+10.8%`；2K 输入 C8 冷 TTFT `-10.5%`，
   热吞吐与 TP 基本持平（`+1.9%`）。
3. 纯 EP8（ep=8、MoE 内 tp=1，36 experts/rank）：短上下文 C16/C32 提升
   `+7.8% / +11.7%`、冷 TTFT `-10.8%`，但 **2K 输入 C8 的 decode 热吞吐
   `-7.6%`**（TPOT `51.0 → 56.2 ms`），MTP 接受率也略低。
4. 权重切分轴变了但**总显存几乎不变**：TP8 是「288 experts × intermediate/8」，
   EP8 是「36 experts × intermediate」。实测可用 KV：TP `29.9 GiB` /
   EP8 `31.4 GiB`。

## 2. 启动方式

```bash
cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT=18005 MAX_MODEL_LEN=4096 GPU_MEMORY_UTILIZATION=0.85

# 纯 EP：ep_size=8，MoE 内 tp=1，36 experts/rank
setsid bash start_glm5_flash_vllm_cl.sh --max-num-batched-tokens 4096 --max-num-seqs 32 \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'

# 混合（推荐）：ep_size=4 + 组内 TP=2，72 experts/rank
... --enable-expert-parallel --moe-ep-size 4 ...
```

`--moe-ep-size` 是 vllm-cl 的兼容开关
（`vllm_cl/patch/patch_legacy_adaptation.py`）：必须同时给
`--enable-expert-parallel`，且 `tp_size % moe_ep_size == 0`；
它把上游"整组 TP 拉平成 EP"改成"DLC 旧布局：EP 子组内保留 TP"。

启动日志确认：

```
[EP Rank 0/8] Expert parallelism is enabled. ... Local/global number of experts: 36/288.
[EP Rank 0/4] Expert parallelism is enabled. ... Local/global number of experts: 72/288.
```

EP 链路：kernel 侧 `moe_router_apply_expert_map()` 把 global topk id 映射成
local id（非本 rank 置 -1），MoE 输出在各 rank 只算自己的专家，
最后由 `moe_runner._maybe_reduce_final_output()` 在同一 TP 组上做一次 allreduce；
shared expert 的 `reduce_results=False`，与路由输出合并后只 reduce 一次。

## 3. 并行切分示意（TP8 / EP4 / EP8）

三种配置下，**attention（MLA/KDA）、dense 层、shared expert 都是 TP=8**，
差别只在 routed experts 这一段的切分轴。GLM-5.3-Flash：hidden 4096、
moe_intermediate 2048、288 routed experts、topk 8。

### 3.1 TP8（当前生产）：专家全量，切 intermediate

```
 MoE 层：288 experts × inter 2048
 ┌──────────────┬──────────────┬──────────────┬─────┬──────────────┐
 │    rank0     │    rank1     │    rank2     │ ... │    rank7     │
 │  E0  .. E287 │  E0  .. E287 │  E0  .. E287 │     │  E0  .. E287 │  ← 每 rank 都装 288 个专家
 │ inter[0:256] │ inter[256:512]│ inter[512:768]│    │inter[1792:2048]│ ← 每个专家的 inter 切 8 份
 └──────────────┴──────────────┴──────────────┴─────┴──────────────┘
   token t 的 topk=8 个专家：8 个 rank 上各算 1/8 的中间维 → allreduce 求和
   （每个 expert 的 8 份 partial 都来自 8 个不同 rank）
```

### 3.2 EP8（纯 EP，`--enable-expert-parallel`）：专家切 8 份，inter 全量

```
 MoE 层：288 experts × inter 2048
 ┌──────────────┬──────────────┬─────┬──────────────┐
 │    rank0     │    rank1     │ ... │    rank7     │
 │ E0   .. E35  │ E36  .. E71  │     │ E252 .. E287 │  ← 每 rank 36 个专家（288/8）
 │ inter 全量    │ inter 全量    │     │ inter 全量    │  ← inter 不再切
 └──────────────┴──────────────┴─────┴──────────────┘
   token t 的 8 个专家分散在约 8 个 rank 上（期望每个 rank ~1 个），
   每个 rank 只算自己拥有的那个专家的完整 MLP → allreduce 求和
```

### 3.3 EP4（`--enable-expert-parallel --moe-ep-size 4`）：4 个 EP 组，组内 TP2

```
 MoE 层：288 experts × inter 2048
 ┌───────────────────────────┬───────────────────────────┬─────┬───────────────────────────┐
 │      ep_group0            │      ep_group1            │ ... │      ep_group3            │
 │   rank0        rank1      │   rank2        rank3      │     │   rank6        rank7      │
 │  E0 .. E71    E0 .. E71   │  E72..E143    E72..E143   │     │  E216..E287   E216..E287  │ ← 每组 72 个专家
 │inter[0:1024] inter[1024:] │inter[0:1024] inter[1024:] │     │inter[0:1024] inter[1024:] │ ← 组内 inter 切 2 份
 └───────────────────────────┴───────────────────────────┴─────┴───────────────────────────┘
   token t 的 8 个专家按 4 个组摊开（期望每组 ~2 个），
   组内 2 个 rank 各算这两个专家一半的 inter → 仍然只有一次 8 rank allreduce
```

### 3.4 三者对照

| 项 | TP8 | EP4（ep=4 + 组内 TP2） | EP8（纯 EP） |
|---|---|---|---|
| `ep_size` / MoE 内 `tp_size` | 1 / 8 | 4 / 2 | 8 / 1 |
| 每 rank 专家数 | 288（全量） | 72 | 36 |
| 每专家 inter 切片 | 2048 / 8 = 256 | 2048 / 2 = 1024 | 2048（全量） |
| MoE 权重 / rank | 288 × inter/8 | 72 × inter/2 | 36 × inter（三者相等） |
| 每 token 本 rank 命中专家数（期望） | 8 | ~2 | ~1 |
| collective 次数 | 1 次 8-rank allreduce | 同左 | 同左 |
| kernel 归约路径 | ≤1024 token：CMEM scatter；>1024：HBM + `scatter_add_local` 快路径 | ≤1024：CMEM；>1024：HBM + **hybrid**（`refs<topk`） | 同 EP4 |
| 实测 MTP3 表现 | 基线 | 短上下文 +11%，2K decode +2% | 短上下文 +8~12%，2K decode -8% |

要点：
- EP **不增加** collective 次数，也不改变 attention/dense 的切分，只改变
  "哪个 rank 算哪些专家、按什么维度切"，所以权重总量与 KV 容量基本不变。
- EP 把"每 rank 算所有专家的一小片"换成"每 rank 算少数专家的整片"：
  GEMM 形状更饱满（prefill 收益），但单步 token 少时每专家 token 数也少
  （2K 输入 C8 的 decode 变慢就是这条）。
- EP4 在两者之间取折中：专家数少 4 倍、inter 只切 2 份。

## 4. 正确性与稳定性

| 检查 | EP8 | EP4 |
|---|---|---|
| 启动 / 权重加载 | OK（36/288） | OK（72/288） |
| 17 只羊谜题（C1） | 答 9，正常 | — |
| C8 同 prompt（25*4） | 8 条中 7 条完全一致，答案均 100 | — |
| 28K 上下文 needle（C2） | 2/2 取回 `4815162342`，后续普通请求正常 | — |
| C1→C2→C4（seed 11）×2 轮 | 9/9 bench 完成，**无挂死** | — |
| C16/C32/C8 各 bench | 0 失败 | 0 失败 |

> 注：这里的路径差异是 **kernel 内部的两级分叉**，与 vLLM 侧无关：
> 1) `vllm_fused_moe_w4a16_col_major_g_impl.hpp` 里的 `scatter_on_cmem`
>    决定「CMEM scatter + `sum_final_hidden_states_cmem_row_major`」还是
>    「HBM `scatter_add_mainLoopTokens`」；
> 2) 只有在 HBM 分支里才进 `scatter_add_mainLoopTokens()`，它先试
>    `scatter_add_local()`（要求每个 token 的 `token_ref_counts == topk`），
>    不命中再走 hybrid DMA 归约。
>
> EP 下 `expert_map` 把非本 rank 专家置 `-1`，`token_ref_counts` 只统计本地专家，
> 因此 **≤1024 token 的批次仍然走 CMEM scatter（与 EP 无关）**，
> 只有 **>1024 token 的 prefill** 才走 HBM，并在那里必然退到 hybrid。

## 5. 性能对比（MTP3、4K 上下文、max_num_seqs 32、同一构建）

短上下文 decode（名义 49/64 token）：

| 并发 | TP8 tok/s | EP4 tok/s | EP8 tok/s | TPOT (TP / EP4 / EP8) | TTFT (TP / EP4 / EP8) |
|---:|---:|---:|---:|---|---|
| 16 | 154.0 | **171.6 (+11.4%)** | 166.0 (+7.8%) | 73.3 / 68.1 / 70.3 ms | 1225 / 1108 / 1113 ms |
| 32 | 226.3 | 250.7 (+10.8%) | **252.7 (+11.7%)** | 98.4 / 90.1 / 89.2 ms | 1755 / 1615 / 1616 ms |
| MTP 接受率 | 61.0 / 62.4% | 61.3 / 63.5% | 53.5 / 56.5% | | |

2K 输入 / 256 输出、C8：

| 指标 | TP8 | EP4 | EP8 |
|---|---:|---:|---:|
| 冷 TTFT | 7.69 s | **6.88 s (-10.5%)** | **6.86 s (-10.8%)** |
| 热 TTFT | 1.67 s | 1.53 s | 1.53 s |
| 热吞吐 | 132.5 tok/s | **135.0 (+1.9%)** | 122.5 (-7.6%) |
| 热 TPOT | 51.0 ms | 51.3 ms | 56.2 ms |

> 口径说明：单次运行（未做 3 次中位数），同 seed、`temperature 0`、`--ignore-eos`；
> 与 `GLM-5.3-Flash_性能测试_MTP3_高并发_2026-12-01.md` 的绝对值差异主要来自
> 单次 vs 3 次中位数、以及该报告使用 `max_num_seqs 64`。

## 6. 解读与后续

- **EP 的收益主要来自 prefill**：每 rank 只算 1/ep 的专家，prefill 的 GEMM
  形状更饱满，冷 TTFT 稳定下降约 10%。
- **纯 EP8 的 decode 变慢**：2K 输入的 C8 每步只有 32 个 token（8 请求 × MTP 4），
  摊到 36 个专家上每专家 token 数太少，且 allreduce 占比不变；接受率也略降。
- **EP4 是折中**：prefill 保持 EP 的收益，decode 靠 ep 组内 TP=2 保住形状。
- 建议下一步：
  1. `--moe-ep-size 4` + 更高并发（C64）与长上下文（32K/64K）矩阵；
  2. 试试 EPLB / 冗余专家（`--enable-eplb` 需 `enable_expert_parallel`）解决
     expert 负载不均，尤其是 hot expert 导致的 allreduce 等待；
  3. kernel 侧：EP 只影响 **>1024 token 的 HBM 分支**（`scatter_add_local` 因
     `counts < topk` 不命中而退到 hybrid）；≤1024 token 走 CMEM scatter 不受影响。
     建议算子组在「EP + hybrid」这个组合上单独调优（本次 2K prefill 未见挂死）。
