<!-- 目标仓库 Issue Form：op_bug.yml（算子缺陷 / ABI 澄清） -->
<!-- 生成日期：2026-12-07；来源：MegaKDA 复核（megakda-20261203） -->
<!-- 关联：04d_dlc_kda_fused_chain_partial_accept.md（部分接受已修复）、
     work-tests/glm53-flash/check_kda_fused_chain_20261203.py、
     work-docs/glm53flash/GLM-5.3-Flash_MegaKDA分支说明_20261203.md -->
<!-- 需求类型：明确 wide conv pool 的 ABI 约束；若该形状需支持，修正尾部行写回 -->

# [Operator Clarification] KDA wide conv pool：`T < 1+num_spec` 时尾部行未定义，fused 与 split 链写回不一致

## 一句话

6 宽 conv 池在 `T=1`（无 draft）且仍传 accepted 描述符时，融合 kernel 保留尾部
旧值、split 参考 kernel 写回 VMEM 残值，整池最大差 `1.8125`；但**输出（全行/接受行）
与 recurrent state 完全一致**。请算子组确认该形状是否属于合法 ABI，或补断言 /
定义尾部写回语义。

## 1. 影响

| 场景 | conv 池行数 | 实际结果 |
|---|---|---|
| 纯 decode（不传 accepted） | 任意 | 两链都整窗滑动，正确 |
| MTP verify `T=1+num_spec` | `3+num_spec` | `2+T == conv_rows`，六行写满，逐值一致 |
| **诊断脚本 `T=1` + accepted + 6 宽池** | 6 | 只写 `[0,1,2]`，`[3,4,5]` 未定义 → 整池 diff 1.81 |

结论：**线上路径不受影响**（纯 decode 无 accepted；MTP3 为 T=4、六行写满），
但该组合暴露了 wide conv pool 的尾部行契约不明确。若将来允许“保持宽池但某一步无
draft”的形状切换，下一拍会按 `window=accepted-1` 读到脏尾行，变成真实错误。

## 2. 环境

- 硬件：TYD ×8，TP=8，H=8，D=128；
- kernel：`DLC_Custom_Kernel` 分支 `megakda-20261203`（`e0b115aae`，
  `custom_kda_fused_chain` serving partial-accept ABI）；
- pytorch：分支 `megakda-20261203`（`bd79861077`，`torch.dlc_kda_fused_chain`）；
- 对照：同分支 `custom_kda_causal_conv_update` + `dlc_kda_recurrent_decode` 三段链。

## 3. 复现

需安装上述 megakda 版本的 kernel + pytorch（当前工作区在 release 线上，未装 megakda）：

```bash
cd /root/workspace
PYTHONPATH=/root/workspace/DLC_Custom_Kernel \
  /root/workspace/.venv/bin/python \
  work-tests/glm53-flash/check_kda_fused_chain_20261203.py
```

关注最后一行 `B=8,T=1,R=6,acc=1`：

```
B  T  R  acc | out(all)  out(acc)  conv      state
8  1  6  1   | 0.0000    0.0000    1.8125    0.000000
```

同脚本 `B=8,T=4,R=6,acc=1..4` 的 conv 池均为 `0.0000`，说明布局与 ABI 本身正确。

## 4. 代码分析（待算子组用逐行 dump 复核）

wide 池的提交布局是 `[old1, old2, token0 .. token_{T-1}]`：

- `kda_fused_chain.cpp`（`megakda-20261203`）在 `wide_conv && has_accepted` 时：
  - 从 `conv_commit[window .. window+2]`（`window = accepted-1`）取出三行历史，
    写回第 0、1 行；
  - 第 `2 + rel` 行写第 `rel` 个 token；
  - **`2+T < conv_rows` 时尾部行不写**，写回时保留 HBM 池里的旧值。
- `kda_causal_conv_update.c`（release/split 链）在 `spec_mode` 时：
  - `vmem_commit` 未从 HBM 预载；只写第 0、1 行和 `2+chunk_start+t` 行；
  - 最后把**整个 `state_len` 行**写回 HBM，尾部行是 VMEM 里上一请求的残值。

因此两者在第 3–5 行必然不同：fused 保留旧池值（`N(0,0.4)` 量级，最大约 1.8），
split 写回残值。第 0–2 行（实际会被下一次 launch 读取的 live 行）两边一致，
这也解释了 out/state 全对。

> 注：1.81 的数值与随机历史的最大幅值吻合；“差异只在 3–5 行”目前由代码阅读推断，
> 建议算子组在复现脚本里打印 6 行实际值确认。

## 5. 想请算子组确认 / 修复的点

1. **ABI 约束**：是否要求 `T == 1 + num_spec` 且 `conv_rows == 3 + num_spec`？
   若是，建议在两个 kernel 里加断言（如 `Assert(2 + len == conv_rows)`），
   让不合规形状直接报错，而不是静默留下未定义尾行。
2. **尾部行语义**：若允许 `2+T < conv_rows`，尾部应写什么？
   - 方案 A：按 plain decode 的 `keep` 逻辑整体滑动（尾行是有效历史）；
   - 方案 B：显式清零（保证可复现，但丢失旧历史）；
   - 方案 C：明确“未定义、不得读取”，并在文档/ABI 里写死。
3. **两链一致性**：无论选哪种，`custom_kda_fused_chain` 与
   `custom_kda_causal_conv_update` 应对同一形状给出相同写回，方便做逐值回归。
4. **形状切换**：同一请求先 `T=1` 再 `T=4`（宽池不变）是否属于支持范围？
   若支持，尾部必须有效；若不支持，请在 wrapper 层给出可检测的错误。

## 6. 我们侧现状与计划

- 该组合不在 serving 路径：纯 decode 不传 accepted；MTP3 的 `T=4`、6 宽池六行写满；
- 不阻塞 MegaKDA 试验分支的现网验证，但属于**潜在隐患**；
- 若算子组确认“不支持该形状”，我们会在 `vllm-cl` wrapper 加
  `has_accepted && 2+num_tokens < conv_rows` 的显式拒绝，并补一条负向单测；
- 若确认“需要支持”，我们按选定方案补两步收敛实验（`T=1 → T=4`，
  比较输出/state/conv 池）后再决定是否开启。

## 7. 附

- 复现脚本：`work-tests/glm53-flash/check_kda_fused_chain_20261203.py`
- 相关文档：`04d_dlc_kda_fused_chain_partial_accept.md`（部分接受修复与复核矩阵）
- 分支说明：`work-docs/glm53flash/GLM-5.3-Flash_MegaKDA分支说明_20261203.md`
