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

### 6.2 要不要上 EPLB（+ `--moe-ep-size 4`）？

**结论：先别把 EPLB 当作下一步；它解决的是"专家热度偏斜"，而我们还没有偏斜的证据。**

理由：

1. **前提不成立**：本次用的是 random 合成 prompt，288 experts 命中接近均匀，抖动量级
   与二项分布吻合（见 6.1）。均匀分布下无论怎么摆专家，各 rank 的期望负载都一样，
   `rearrange` 拿不到收益，却要付每步统计 + 周期性权重搬移的开销。
2. **与 EP4 的语义不匹配**：EPLB 的模型是"每个 ep_rank 独占一批专家槽位"
   （`physical_to_logical_map[ep_rank][slot]`），`rearrange` 按该表在不同 ep_rank 间
   搬专家权重。`--moe-ep-size 4` 让同组两个 rank 持有**同一批专家、只切 inter**，
   虽然我们的 patch 让两者的 `ep_rank` 相同、映射一致，理论上能对上，
   但这条组合**从未验证过**，风险高于收益。
3. **kernel 侧没有冗余专家支持**：`dlc_kernels/moe/` 里没有 `redundant`/`eplb` 相关代码，
   `moe_router_apply_expert_map()` 只做"global id → 单个 local id"的重映射，
   表达不了"一个逻辑专家有多个副本、按副本数分权重"。所以
   `num_redundant_experts > 0` 在本栈上要么无效（副本闲置）要么算错。
   （`num_redundant_experts=0` 的纯重排不涉及这条，但也回到第 1 点。）

**建议的决策顺序（先量，再花钱）**：

```bash
# 只统计、不重排：step_interval 设到远大于压测步数，开 balancedness 日志
--enable-eplb --eplb-config '{"num_redundant_experts":0,"step_interval":1000000,"log_balancedness":true}'
```

看日志里的 balancedness（各 rank 最大/平均负载比）：

- 接近 1.0（例如 <1.1）→ **不需要 EPLB**，继续用 EP4，转向 `--moe-ep-size 2` /
  更大 batch / 长上下文矩阵；
- 明显 >1.2 → 再用**真实业务流量**复测一次，确认偏斜稳定存在后，才考虑
  （a）纯 EP8 + EPLB（语义最干净，先 `num_redundant_experts=0` 验证重排能跑通，
  再逐步加冗余），或（b）按 topk 频率做非均匀放置。

注意：EPLB 必须与 `--enable-expert-parallel` 同时开启，`--eplb-config` 默认
`window_size=1000, step_interval=3000, num_redundant_experts=0`；
`log_balancedness=true` 会带来每步集合通信开销，测完记得关掉。

### 6.3 EPLB 现状实测（2026-12-02）

**EPLB 在本栈不可用（两道门）**：

1. `ParallelConfig` 校验直接拒绝（device 为 `dlc`）：
   `Expert parallelism load balancing is only supported on CUDA devices or ROCm
   devices or XPU devices now.`
2. 即使绕过，`RoutedExperts.__init__` 会 raise
   `NotImplementedError: EPLB is not supported DLCAWQMarlinMoEMethod.`
   —— `DLCAWQMarlinMoEMethod` 未实现 `supports_eplb`（基类默认 False），
   且 kernel 侧（`dlc_kernels/moe/`）没有 redundant/eplb 代码，无法表达"逻辑专家多副本"。

**替代测量**：在 W4A16 MoE op 里加了环境变量开关的临时探针
（`DLC_MOE_ROUTING_DUMP_DIR` / `..._TOKENS` / `..._MAX`，走
`VLLM_DLC_MOE_ROUTING_DUMP_*` 透传到 worker），把 `selected_experts`
（TP8 下是全局 expert id）按层 dump 出来，离线算 balancedness：

- 采集口径：TP8 + MTP3 + `--eager`，8 并发，`num_tokens=32` 的 decode 步，
  每进程 400 层 dump（=102,400 个指派）；
- 指标：`balancedness = mean_rank_load / max_rank_load`，
  **按层/按步计算**（每层一次 allreduce，这是真正决定等待的量），
  另给 400 层聚合值。

| 工作负载 | 全局 max/mean | Gini | EP2 聚合 | EP4 聚合 | EP8 聚合 | EP4 每层 mean / p5 / min | EP8 每层 mean / p5 / min | 理想重排(聚合) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| random 合成（2K 上下文） | 2.32 | 0.213 | 0.979 | 0.965 | 0.936 | 0.748 / 0.577 / 0.520 | 0.600 / 0.438 / 0.360 | 0.9988 |
| 仓库文档真实文本（~1.8K） | 2.50 | 0.201 | 0.988 | 0.954 | 0.913 | 0.773 / 0.615 / 0.533 | 0.617 / 0.463 / 0.356 | 0.9991 |
| 竞赛题推理文本（硬币/骰子，长 CoT） | 2.59 | 0.188 | 0.974 | 0.958 | 0.924 | 0.717 / 0.516 / 0.413 | 0.553 / 0.385 / 0.288 | 0.9996 |

结论：

1. **专家热度不均是结构性的**：三组负载差 2.3–2.6 倍，与文本内容几乎无关
   （真实文本只比 random 略差），所以 random 压测足以暴露这个问题。
2. **逐层失衡远大于聚合值**：EP8 每层最慢 rank 要做 `1/0.553 ≈ 1.8×` 平均工作量，
   EP4 是 `1/0.717 ≈ 1.4×`——这正好对应实测 TPOT 差距（EP8 在 2K C8 落后 7.6%，
   EP4 持平）。
3. **EPLB 的理论上限有限**：即使按测量分布做一次理想重排（无副本），
   聚合 balancedness 也只能从 0.92 提到 0.9996，而**逐层抖动不会消失**
   （32 token 时每 rank 只有 ~32 个指派，噪声本身就把逐层 balancedness 压到 ~0.8）。
   要真正压平逐层峰值需要**冗余专家**，而 kernel 目前不支持。
4. 因此当前推荐仍是 **EP4**（把 shard 变粗 + 组内均分）；EPLB 在 kernel 补齐
   redundant 支持前不具备上线条件。

### 6.4 竞赛题推理文本的顺带验证

固定题：`work-tests/glm53-flash/prompts/dice_probability_754.txt`
（硬币/骰子题，正确答案 `7/54 → 100m+n = 754`），脚本
`run_dice_reasoning_probe_20261202.py`。

- **答案正确**：8 并发中的一条完整推到 `P = 7/54`、`m=7, n=54`、
  `100m+n = 754`，与手算一致；
- **但 `\boxed{}` 拿不到**：temperature 0 下模型到 754 后仍反复自我复核，
  1200 / 1500 / 3000 token 三种上限全部 `finish_reason=length`，8/8 未输出
  `\boxed{}`。这是模型行为（长 CoT 不收尾），不是服务缺陷；
  部署侧需要 reasoning parser / 明确的停止条件，或接受"答案在正文里"。
- 同一 prompt 在 C1 与 C8 下给出不同推导过程（数值路径不同），
  属于 #8535 那类 batch 相关数值差异，不是这次的新问题。

### 6.5 EPLB 重排收益的离线模拟（用 dump 数据，无需实现 EPLB）

问题："既然专家热度不均，是否必须上 EPLB？" 用 6.3 的 dump 直接模拟：
按聚合热度做 **LPT 最优重排**（= EPLB 无冗余 `rearrange` 的等价效果），
再看**逐层** balancedness 能提升多少（逐层才是 allreduce 等待的量）。

| 负载 | EP | 逐层 linear | 逐层 理想重排 | 逐层噪声地板 | 聚合 linear → 理想 |
|---|---|---:|---:|---:|---|
| random | EP8 | 0.600 | 0.607 (+0.7pp) | ≈0.797 | 0.936 → 0.999 |
| random | EP4 | 0.748 | 0.761 (+1.2pp) | ≈0.888 | 0.965 → 1.000 |
| random | EP2 | 0.896 | 0.906 (+1.0pp) | ≈0.953 | 0.979 → 1.000 |
| 文档文本 | EP8 | 0.617 | 0.624 (+0.7pp) | ≈0.800 | 0.913 → 0.999 |
| 文档文本 | EP4 | 0.773 | 0.756 (-1.7pp) | ≈0.889 | 0.954 → 1.000 |
| 文档文本 | EP2 | 0.900 | 0.902 (+0.2pp) | ≈0.954 | 0.988 → 1.000 |
| 竞赛题 CoT | EP8 | 0.553 | 0.556 (+0.3pp) | ≈0.800 | 0.924 → 1.000 |
| 竞赛题 CoT | EP4 | 0.717 | 0.727 (+1.0pp) | ≈0.887 | 0.958 → 1.000 |
| 竞赛题 CoT | EP2 | 0.866 | 0.872 (+0.6pp) | ≈0.954 | 0.974 → 1.000 |

（"噪声地板"= 假定每 rank 期望负载完全相等时，仅由每层 256 个指派带来的
多项式抽样噪声所决定的上限；用 2000 次 multinomial 模拟得到。）

**结论（重要）**：

1. EPLB 的 `rearrange` 能把**聚合** balancedness 拉到 0.999，但对**逐层**
   balancedness 只有 0.2–1.2pp 的提升——因为逐层方差来自
   ①每步只有 256 个指派（32 token × topk 8）②**层与层之间路由不同**
   （一个全局放置无法同时适配 42 层各自的 hot expert），而不是"专家放错了位置"。
2. 逐层实测值离噪声地板还有很大距离（EP8 0.55 vs 0.80），这段差距**只有冗余专家**
   能压平——而 kernel 目前不支持冗余专家；也就是说，**EPLB 缺了 redundancy
   这一半能力，对本问题的帮助很小**。
3. 真正有效的杠杆按性价比排序：
   - **粗化 EP 切分**：EP2 逐层 0.87–0.90（EP4 0.72–0.77、EP8 0.55–0.62）
     → 小 batch/decode 场景优先试 `--moe-ep-size 2`；
   - **增大每步 token 数**（并发/batch）：C32 时 EP8 已与 EP4 持平（6.3 数据）；
   - **冗余专家**（kernel 工作量）：唯一能接近噪声地板的机制，需 EPLB 支持。

因此准确的结论是：**不均衡确实存在（结构性，2.3–2.6×），但"必须上 EPLB"不成立**；
当前应先用 `--moe-ep-size 2/4` + 合适 batch 把逐层峰值压下去，等 kernel 具备
冗余专家能力后，EPLB 才值得投入。

### 6.6 EPLB 的 `rearrange` 到底救什么：偏斜敏感性扫描

为回答"既然不均衡，重排到底有多大用"，做了两组模拟：

**(a) 偏斜敏感性（stationary Zipf 热度，每层 256 指派、8 rank）**

| 热度 max/mean | 线性放置 | EPLB 重排后 | 收益 |
|---:|---:|---:|---:|
| 1.0（均匀） | 0.798 | 0.798 | 0 |
| 3.9 | 0.559 | 0.800 | +24.0pp |
| 8.9 | 0.386 | 0.797 | +41.1pp |
| 18.6 | 0.276 | 0.799 | +52.2pp |

**(b) 用实测 dump 做重排（见 6.5）**：我们三组负载 max/mean 只有 2.3–2.6，
重排对**逐层** balancedness 只有 **+0.2~1.2pp**（聚合能从 0.92 到 1.00）。

两组数据合起来的结论：

- **重排的价值随偏斜单调增长**：只有当专家热度 max/mean ≳ 4（例如固定的代码/数学
  流量、或 router 训练不良）时，线性放置才会把几个 hot expert 挤在同一个 rank 上、
  形成"固定的慢 rank"，此时重排能把逐层 balancedness 从 0.39–0.56 拉回 ~0.80。
- 我们当前这条链路偏斜温和（2.3–2.6），**重排的收益落在噪声里**。
- 另外 EPLB 用的是**一张全局映射（42 层共享）**，而各层的 hot set 不同；
  实测"聚合 0.9996 / 逐层 0.556"的落差正说明这一点——单张映射无法逐层适配。

所以 EPLB 的 `rearrange` 本质是**保险 + 基础设施**：

| 它能救 | 它救不了 |
|---|---|
| 极端/长期专家偏斜导致的固定慢 rank | 小 batch 下每层每 rank 只有二三十指派的抽样噪声 |
| 流量分布漂移（换业务、换语种）后的重新放置 | 42 层各不相同的 hot set（单张全局映射） |
| 为**冗余专家**提供统计/映射/跨 rank 搬权重的底座 | 温和偏斜（max/mean<3）场景，收益 <2pp |

> 若要逐层适配，我们的 kernel 天然支持（`expert_map` 是每次 launch 的输入，
> 可给每层传不同的映射 + 加载时做一次性权重重排）。但目前的 dump 只有每层
> 4–5 步样本，按层拟合会过拟合（交叉验证后反而更差），**需要每层 ~50 步的长
> 采集**才能判定这条路是否值得做。

### 6.7 "逐层 EPLB" 与"初始化时重排"能不能救？

用一次**长采集**回答（TP8 + eager + 真实文档 prompt，`MAX=3000` dump/进程 =
每层约 70 步，共 24,000 个 dump；按层用偶数步拟合、奇数步评估，避免过拟合）：

| EP | 逐层 linear | 全局重排（= 离线 LPT，等价 EPLB rearrange） | 按层重排 | 噪声地板 |
|---|---:|---:|---:|---:|
| EP8 | 0.668（max/mean 1.50） | 0.671（+0.3pp） | 0.675（+0.7pp） | 0.798（1.25） |
| EP4 | 0.802（1.25） | 0.812（+1.0pp） | 0.810（+0.8pp） | 0.889（1.12） |
| EP2 | 0.915（1.09） | 0.921（+0.6pp） | 0.919（+0.4pp） | 0.954（1.05） |

**为什么按层放置也没用**：直接量了"每层每 rank 每步负载"的离散度——
**Fano factor = 3.19**（泊松=1.0，中位数 3.15）。也就是说步与步之间的负载波动
是抽样噪声的 3 倍多，来源是**每一步的 batch 内容不同**（8 个不同 prompt 激活的专家
不同）。这是内容驱动的随机性，任何**静态**放置（全局或逐层）都无法消除，
只有"把当下这个热点专家的工作拆给多个 rank"才行——也就是**冗余专家**。

技术可行性（供后续参考，但按当前数据不值得做）：

- 我们的 W4A16 MoE op **每次 launch 接收 `expert_map`**，权重按层 stack，
  因此"每层不同映射"在 kernel 侧天然支持；只需（a）加载期按层做一次权重置换、
  （b）weight loader 支持 per-layer 的 expert→rank 分配；
- "初始化时一次性重排"更简单：等价于离线做一次全局 LPT 并把它烘进权重顺序，
  零运行开销，但实测只有 +0.3pp（EP8）。
- 两者都要注意：会改变每层的累加分组 → 与 #8535 的确定性口径一起评估
  （静态置换本身是确定的，但要重新基线化输出）。

结论：**要压平逐层峰值，唯一有效的机制是冗余专家**（这也是生产级 MoE 部署
把 redundancy 与 EPLB 配套使用的原因）；静态重排（无论全局还是逐层）在当前
内容驱动的波动下收益 <1pp。成本最低的仍然是粗化 shard（EP2 1.09× / EP4 1.25×）
与增大每步 token 数。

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
- **纯 EP8 的 decode 变慢**，两个机制（基于现有数据推断，可用 klog/EPLB 复核）：
  1. **hot expert / 负载方差被逐层 allreduce 放大**。每步每 rank 的
     (token, expert) 指派数 ≈ `tokens×topk/ep_size`：
     C16（64 指派）→ EP8 每 rank 8 个（σ≈2.6，±33%），EP4 每组 16 个（σ≈3.7，±23%，
     且组内两 rank 按 expert 集合均分、天然不抖）；
     C32（128 指派）→ EP8 每 rank 16 个（±23%），抖动被摊薄 —— 所以 C32 上
     EP8 与 EP4 基本打平（252.7 vs 250.7）；而 2K 输入 C8 只有 32 指派 →
     EP8 每 rank 4 个（±47%），最慢的 rank 决定 42 层 MoE 每层的 allreduce，
     这就是 2K decode -7.6% 的主因。EP4 把同一个 hot expert 的工作摊到组内
     两个 rank（inter 各一半），straggler 直接减半。
  2. **bf16 partial 的粒度变细**。`final_hidden_states` 是 bf16，allreduce 之前
     每个 rank 先把自己的 partial 舍入成 bf16：TP8 一个 rank 内含该 token 的 8 个
     expert（1 次舍入），EP4 约 2 个（4 次），EP8 约 1 个（8 次）。这既影响
     数值一致性（#8535 那类），也解释实测 2K C8 的 MTP 接受率
     55.3/53.5/56.5%（EP8） vs 57.6/58.3%（TP）、61.3/63.5%（EP4）。
- **EP4 是折中**：专家数少 4 倍、inter 只切 2 份，prefill 保留 EP 的收益，
  decode 的 straggler 与 bf16 partial 粒度都接近 TP。
- 若要进一步压 EP8 的 straggler：上 EPLB / 冗余专家（`--enable-eplb` 需要
  `--enable-expert-parallel`），或按 topk 频率做非均匀 expert 放置
  （当前是 `Expert placement strategy: linear`）。

### 5.1 EP2（ep=2 + 组内 TP4）实测（2026-12-02）

启动：`--enable-expert-parallel --moe-ep-size 2`（`[EP Rank 0/2] ... 144/288`，
可用 KV 29.63 GiB），其余口径与 §5 完全一致（MTP3、4K、`max_num_seqs 32`、单次运行）。

| 场景 | TP8 | **EP2** | EP4 | EP8 |
|---|---:|---:|---:|---:|
| 短上下文 C16 吞吐 | 154.0 | **166.7 (+8.2%)** | **171.6 (+11.4%)** | 166.0 (+7.8%) |
| 短上下文 C16 TPOT | 73.3 | 69.8 | **68.1** | 70.3 |
| 短上下文 C32 吞吐 | 226.3 | **240.6 (+6.3%)** | 250.7 (+10.8%) | **252.7 (+11.7%)** |
| 短上下文 C32 TPOT | 98.4 | 93.3 | **90.1** | **89.2** |
| 2K 输入 C8 冷 TTFT | 7.69 s | 7.12 s | 6.88 s | **6.86 s** |
| 2K 输入 C8 热吞吐 | 132.5 | 134.2 (+1.3%) | **135.0 (+1.9%)** | 122.5 (-7.6%) |
| 2K 输入 C8 热 TPOT | 51.0 | 51.6 | 51.3 | 56.2 |
| MTP 接受率（C16/C32/2K） | 61.0/62.4/57.6 | 61.6/62.4/59.7 | 61.3/63.5/— | 62.0/63.7/53.5–56.5 |

正确性：17 只羊 → 9、25*4 → 100；所有 bench 0 失败。

**结论：EP2 没有把"逐层 1.09× 的均衡优势"换成吞吐。**

- 短上下文 C16/C32 比 EP4 低 3–4%，2K C8 与 EP4 基本持平；
- 原因：EP2 虽然把每层 max/mean 从 1.25 压到 1.09，但代价是
  **每 rank 的专家数翻倍（144）而 inter 切片减半（512）**，
  专家迭代更多、每次 GEMM 更窄，算力利用率下降——均衡收益被算力损失吃掉。
- 因此推荐仍是 **EP4**：`--moe-ep-size 4` 在 prefill TTFT（-10%）与 decode 吞吐
  （短 C16 +11%、2K C8 +2%）上都接近最优，且接受率不低于 TP8。

### 6.1 `--moe-ep-size 4` 是不是"负载均衡"？

**不是 EPLB 那种"把专家挪一挪/复制一份"的均衡，而是把同一份工作切得更"碎而均匀"。**
它有两处结构性差别，只影响负载的**统计分布**，不改专家放置（仍是 linear）：

1. **每 rank 的指派数翻倍、每片宽度减半**：同一 token 在 EP4 下命中本组的专家数
   期望是 2（EP8 是 1），单次 GEMM 宽度 1024（EP8 是 2048）。指派数越多，
   二项噪声的相对 σ 越小（≈ ÷√2），所以相对抖动从 ±33% 降到 ±23%。
2. **组内两 rank 的负载完全相关**：同组两 rank 持有**同一组专家**、只按 inter 各分
   一半，因此它们的指派集合逐 token 完全相同、工作量严格相等。
   结果是"8 个独立负载取 max"退化成"4 对负载取 max"，max 的期望更小；
   同时单个 hot expert 的墙钟时间被两人平摊。

两点合起来就是实测的 +3.4%（C16）/ ±0（C32）/ +10%（2K C8）。
但要强调：本次用的是 **random 合成 prompt**，288 experts 的命中率接近均匀，
观测到的抖动主要是**二项抽样噪声**而不是真正的 hot-expert 偏斜。真实业务文本的
专家分布可能更偏，那时 EP4 只能缓解、不能根治，仍需要 EPLB/冗余专家。
- 建议下一步：
  1. `--moe-ep-size 4` + 更高并发（C64）与长上下文（32K/64K）矩阵；
  2. 试试 EPLB / 冗余专家（`--enable-eplb` 需 `enable_expert_parallel`）解决
     expert 负载不均，尤其是 hot expert 导致的 allreduce 等待；
  3. kernel 侧：EP 只影响 **>1024 token 的 HBM 分支**（`scatter_add_local` 因
     `counts < topk` 不命中而退到 hybrid）；≤1024 token 走 CMEM scatter 不受影响。
     建议算子组在「EP + hybrid」这个组合上单独调优（本次 2K prefill 未见挂死）。
