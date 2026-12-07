<!-- 目标仓库 Issue Form：op_bug.yml（算子缺陷） -->
<!-- 生成日期：2026-12-02；来源：MegaKDA 接入验证（heilong-megakda） -->
<!-- 关联：#04/04b KDA recurrent decode、doc/glm53_kda_megakernel_sim.md、
     work-docs/glm53flash/GLM-5.3-Flash_MegaKDA融合算子_评估与接入方案_20261202.md -->

# [Operator Bug] custom_kda_fused_chain：部分接受（accepted < tokens）时接受行与 split 链不一致

## 一句话

满接受时 megakernel 与 conv→recurrent→gate 三段链**逐值一致**（含 B=8/T=4 线上形状）；
但把 `num_accepted_tokens` 设为 **tokens/2** 后，**连"接受前缀"的行也不一致**
（98% 元素超出 rtol=2e-2/atol=3e-4）。生产 MTP 的接受率约 55%，因此这条路径不能上线。

## 影响

| 场景 | 结果 |
|---|---|
| 满接受（accept == tokens） | 与 split 链一致；op 级 11/11 通过（H=8/16/4，B=1/3/8，T=1/4/5/8/12/16/32） |
| **部分接受（accept < tokens）** | 8/11 用例失败；conv 池、输出、state 全部不一致 |
| 模型级（EP4 + MTP3，4K，C8） | 服务可启动、融合路径生效，但**输出为词序错乱**（答案语义对、句子被打散） |

## 环境

- 硬件 TYD ×8、TP=8；kernel `perf-apply-20261128` + `custom_kda_fused_chain`
  （来源 `origin/heilong-megakda`，`57d5939c2`）
- pytorch `torch.dlc_kda_fused_chain`（本地 `d3e8b8b24b`）
- 测试：`DLC_Custom_Kernel/pytorch_test/test_kernel/attention/kda/test_kda_fused_chain.py`

## 复现（op 级，30 秒）

```bash
cd /root/workspace/DLC_Custom_Kernel
DLC_FUSED_CHAIN_TEST=1 DLC_FUSED_CHAIN_ACCEPT_DIV=2 \
DLC_FUSED_CHAIN_ACCEPTED_ONLY=1 PYTHONPATH=$PWD \
/root/workspace/.venv/bin/python -m pytest \
  pytorch_test/test_kernel/attention/kda/test_kda_fused_chain.py -q
# 期望：全部通过；实际：8 failed（accept=tokens//2）
```

`ACCEPT_DIV=1`（满接受）时同一条命令 11/11 通过；`ACCEPTED_ONLY=1` 只比较接受行，
仍然失败 —— 说明不是"被拒绝 token 的垃圾值"问题。

## 我们这一侧的调用约定（与 split 链完全一致）

```
slots    = spec_state_indices_tensor[:, 0][:B]        # 每请求一个正 slot
qsl      = spec_query_start_loc[:B+1]                 # 每请求 4 token（1+num_spec）
accepted = num_accepted_tokens                        # 与传给 dlc_kda_recurrent_decode 的同一个张量
raw_g    = g1   (f_b_proj 输出, [N,H,128] bf16, 含 dt_bias 由 kernel 加)
raw_beta = beta (raw bf16, kernel 内 sigmoid)
state    = 同一 [pages,H,128,128] fp32 池；conv 池 = [pages,3,3H*128]（融合模式已收窄到 3）
```

split 链的对照调用（本树 ABI）：

```python
torch.dlc_kda_causal_conv_update(qkv, w4d, conv_pool, slots,
        query_start_loc=qsl, num_accepted_tokens=accept, max_query_len=num_spec+1)
torch.dlc_kda_recurrent_decode(q4, k4, v4, g4, beta3, A_log, dt_bias, state,
        slots, qsl, accept, lower_bound=-5.0, scale=128**-0.5)
```

## 想请算子组确认/修复的点

1. **`accepted` 的精确语义**：是"提交前缀长度（1..T）"还是"接受的 draft 数（0..T-1）"？
   分核/conv 窗口是否按 accepted 截断？我们两处都试过一致地传同一张量，
   但部分接受下仍然不一致。
2. **接受行也不一致**，请确认 megakernel 在处理 `accept < T` 时：
   - conv 的 3-tap 窗口是否使用**步进前**的历史（split 链的 conv update 会按 accepted 回滚后再算）；
   - recurrent 的初始 state 是否使用**提交前**的 state；
   - 是否存在"先按 accepted 写回池、再继续用 VMEM 计算"导致输出行与 split 不同的顺序依赖。
3. 若这是**设计上允许的差异**（例如只保证跨步最终 state 一致、不保证逐步输出逐值一致），
   也请明确 —— 那我们需要改为"每步只用融合输出做采样、但以 split 结果做校验"的方案，
   而不是直接替换。

## 附：我们已排除的可能

- 满接受时 conv 池逐位一致（`rtol=0, atol=0`）、state 误差 5e-3/2e-6 → 布局/ABI 正确；
- conv 池宽度已按 kernel 要求收窄为 `conv_kernel-1 = 3`（原为 3+num_spec=6）；
- 所有操作数已按 kernel 的 `check()` 条件在 Python 侧校验并 contiguous 化；
- 生产 warmup 的单页池已用 `S>1` 门槛排除（否则 kernel 会断言 `invalid geometry`）。

## 附二：accept 扫描（2026-12-02，H=8 / B=1 / T=4，单步）

把融合的 `accepted=a`（a=1..4）与 split 链的 `accepted=j`（j=1..4）做**交叉矩阵**，
比较 conv 池 / state / 输出：

| fused\split | j=1 | j=2 | j=3 | j=4 |
|---|---|---|---|---|
| **a=1** | **conv 0.00 / state 0.0000** | 2.19 / 0.083 | 2.03 / 0.112 | 2.14 / 0.467 |
| a=2 | 2.38 / 0.126 | 2.38 / 0.109 | 2.38 / 0.120 | 2.38 / 0.455 |
| a=3 | 2.16 / 0.083 | 2.38 / 0.080 | 2.16 / 0.097 | 2.38 / 0.464 |
| a=4 | 2.14 / 0.091 | 2.16 / 0.109 | 2.38 / 0.137 | **1.89 / 0.524** |

读法：

1. **`accepted=1` 时逐位一致**（conv 池 0.00、state 0.0000）→ 只有在"没有回滚"的
   单 token 路径上一致；
2. `accepted>=2` 时**找不到任何 j 能对上**（不是 off-by-one 能解释的），
   且 conv 池的最大差恒为 ~2.38（与 j 无关）→ 融合写回的池既不是"提交 accepted 前缀"
   也不是"提交全部"，更像是**历史重排（reorder）路径写错了**；
3. 满接受时（pytest `ACCEPT_DIV=1`）conv/state 又完全一致 → 说明问题集中在
   **部分接受时的历史重排 + 池写回**这条分支。

因此请算子组重点看：`accepted < tokens` 时，conv 3-tap 环的**顺序**与**写回位置**
（文档所述 "At a partial accept, the state and reordered history are written
immediately at the prefix boundary"）。

> 注：本节表格里的"输出"列未采信（诊断脚本忘了取融合 op 的返回值，比较的是空 buffer）；
> conv 池与 state 两列是有效比较。pytest 的 `ACCEPTED_ONLY=1` 模式已修正为取融合返回值
> 与 gated 输出比较，仍失败。

## 附三：最省事的三个判别实验（建议算子组先做）

1. **两步收敛实验**：第 1 步 `accepted=2`、第 2 步 `accepted=T`（满接受），
   看第 2 步的输出/state 是否与 split 链收敛一致 —— 若一致，说明只影响
   "部分接受当步"，问题收敛到池写回顺序；
2. **池行序对比**：把融合写回的 conv 池三行与 split 的三行做逐行匹配
   （打印 3×W 的实际值），确认是"整体轮转 1 行"还是"只写了前 accepted 行"；
3. **`accepted=2` 且 T=2**（即满接受）是否一致 —— 用于区分"T 影响"与"accepted 影响"。

## 更新（2026-12-03）：算子侧已修复，我们侧验证通过

`origin/heilong-megakda` 新增 `35dfca23f "fix: align fused KDA chain with serving
partial-accept ABI"`（+ `9fe4ab114`、`0e1a81121` 两个测试提交），修复内容与本文第 3 节
提的三点一一对应：

1. **conv 池可为宽窗口**：`conv_rows >= 3`，按 `3 + num_spec` 行校验 → 我们线上
   6 宽池不需要再收窄（此前为适配 3 宽池做的 `get_state_shape(num_spec=0)` 改动应撤销）；
2. **`use_accepted=0` 覆盖非空 accepted 描述符**（与 `custom_dlc_kda_recurrent_decode` 对齐）；
3. **token-page 槽选择**：conv 取 `spec_state_indices[:,0]`，recurrent 初值取 `accepted-1`；
   宽 ABI 下 conv 提交**完整候选窗口**，由下一次 launch 的 accepted 数选择读偏移。

### 我们侧的复核矩阵（TYD，aten op 直调，H=8）

| B | T | conv 行数 | accept | out(全行) | out(接受行) | conv 池 | state |
|---|---|---|---|---|---|---|---|
| 1 | 4 | **6** | 1..4 | ≤0.0001 | ≤0.0001 | **0.0000** | **0.000000** |
| 8 | 4 | **6** | 1..4 | ≤0.0010 | ≤0.0010 | **0.0000** | ≤3e-5 |
| 8 | 1 | 6 | 1 | 0.0000 | 0.0000 | **1.8125** ⚠️ | 0.000000 |
| 1 / 8 | 4 | 3（legacy） | 2..4 | 差异 | 差异 | 差异 | 差异 |

结论：

- **线上 ABI（6 宽池、T=4、B≤8）部分接受全部一致** → 本 issue 的阻塞已解除；
- 3 宽池 + 部分接受仍不一致，属 kernel 文档保留的 legacy 窄 ABI 语义（非线上用法）；
- **待算子组确认**：`B=8, T=1` 配 6 宽池时 conv 池写回仍与 split 链差 1.81；
  T=1 不是 MTP verify 形状（恒为 1+num_spec），优先级低，但建议顺手看一眼。

> 2026-12-07：`B=8,T=1,R=6` 的尾部行差异已单独提单，见 `04e_dlc_kda_wide_conv_pool_tail.md`。
