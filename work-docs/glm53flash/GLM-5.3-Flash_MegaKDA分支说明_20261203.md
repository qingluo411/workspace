# MegaKDA 试验分支说明（megakda-20261203）

日期：2026-12-03
用途：把 KDA 的 conv+recurrent+epilogue 融合成单 kernel（`custom_kda_fused_chain`）的**试验栈**。
**不在 release 线上**；四个仓库各有一条同名远程分支，均以各自 release 为基底。

## 1. 分支与提交

| 仓库 | 分支 | HEAD | 基于 release | 提交（相对 release） |
|---|---|---|---|---|
| `DLC_Custom_Kernel` | `megakda-20261203` | `e0b115aae` | `6dc3faf38`（release-glm53flash-3） | `9762f56f5` kernel（serving partial-accept ABI）+ `e0b115aae` 设计文档 |
| `pytorch` | `megakda-20261203` | `bd79861077` | `563d776895`（release-glm53-flash） | `bd79861077` `torch.dlc_kda_fused_chain` aten op |
| `vllm` | `megakda-20261203` | `390c8b2677` | `b7b7a5990d`（release-glm53flash） | `44ea3b4f8a` spec-verify 接线（+ 跳过 `o_norm`）、`390c8b2677` 保持 serving conv 池宽度 |
| `vllm-cl` | `megakda-20261203` | `5950bcf` | `c3be0f8`（release-glm53flash） | wrapper/guard（`9e0b091`）、operand 契约（`12b1668`）、宽 conv 窗口（`6c18ce0`）、去掉 per-layer D2H（`5950bcf`） |

> `vllm-cl` 分支里还带一笔 `9727347 chore(worker): forward VLLM_DLC_MOE_ROUTING_DUMP_*`
> （MoE 排查用的环境透传，默认不生效），与 megakda 无关，保留以便对照。

## 2. 启用方式

```bash
# 必须用 megakda 构建：kernel + pytorch 都要在各自 megakda-20261203 上编译安装
export VLLM_DLC_KDA_FUSED_CHAIN=1        # 总开关（默认 0 = 走原三段路径）
# export VLLM_DLC_KDA_FUSED_CHAIN_DEBUG=1  # 只排查用：打印形状，且会加回 per-layer D2H，拖慢
```

生效条件（任一不满足该步自动回退）：纯 spec-verify 步（无 non-spec token）、每请求 ≤32 token、
H ∈ {2,4,8,16,32,64}、conv 池 ≥3 行、state 池 >1 页（profile 的单页池会被拒绝）。

## 3. 实测（H=8、B=8、T=4、6 宽 conv 池）

| 项目 | 三段链 | fused | 结论 |
|---|---:|---:|---|
| op 级 amortized（100 次调用/1 次同步），accept=4 | 514.5 µs | **226.2 µs** | **2.27×** |
| 同上，accept=2 | 513.3 µs | **233.9 µs** | **2.19×** |
| 整模 32×4K/512/C8 warm TPOT | 48.7 ms | **45.1–45.5 ms** | **−6.6%~−7.4%** |
| 整模吞吐 | 155.3 tok/s | 159.6–163.8 tok/s | +2.8%~+5.5%（受接受率影响） |

正确性：`check_kda_fused_chain_20261203.py` 在 6 宽池 + T=4 + B=8、accepted=1..4 下与
split 链一致（out ≤1e-3、conv 池 0.0000、state ≤3e-5）；模型级 17 只羊 / 25×4 / C8 12×12 /
needle 全部正常。

## 4. 注意

1. **不要把这个分支合进 release**；release 不含 megakda（也不含 MoE #8535）。
2. 旧的 `op_requests/04d` part-accept 分歧已由 `35dfca23f` 修复，复核记录见该文档"更新"节。
3. `B=8, T=1` 配 6 宽池时 conv 池仍差 1.81（非 MTP 形状），已记在 04d 待算子组确认。
4. 关键坑：**任何 per-layer 主机同步（`.item()`/`.to("cpu")`/`tolist()`）都会吃掉这 2.2× 的收益**；
   `5950bcf` 就是修这个（之前整模只有 1–3%）。

## 5. 2026-12-07 合入 release

| 仓库 | release 分支 | 合入方式 | HEAD |
|---|---|---|---|
| `DLC_Custom_Kernel` | `release-glm53flash-3` | merge `origin/megakda-20261203`（无冲突） | `807f62fa4` |
| `pytorch` | `release-glm53-flash` | merge（无冲突） | `29c7a36bde` |
| `vllm` | `release-glm53flash` | merge（无冲突） | `9e69f9e2be` |
| `vllm-cl` | `release-glm53flash` | release 已 rebase，改为 cherry-pick 4 笔 | `952a2ec..8d355b4` + `5af7d4d` |

说明：

- vllm-cl 的 release 在 12-03 后被重写，`megakda-20261203` 与它只共享 `e3975f2`；
  直接 merge 会重放 `71443f2/3538055/c3be0f8` 三笔旧提交（4 处冲突），因此只
  cherry-pick 4 笔 megakda 提交；无关的 `9727347`（MoE routing dump 环境透传）未带入。
- 追加 `5af7d4d`：`kda_fused_chain_supported` 拒绝 `T+2 > conv_rows` 或非等宽批次，
  避免 3 宽 legacy/warmup 池触发 device assert。
- 仍为 opt-in：`VLLM_DLC_KDA_FUSED_CHAIN=0` 默认关闭。
- 2026-12-07 已把 state page 改为 2-D 传入并验证：kernel 接受紧凑 `[B,1+num_spec]`
  页表（列 0 = conv slot，列 `accepted-1` = recurrent state slot），aten op / wrapper /
  vllm 调用同步放宽；op 级 B=2/8、accept=1..4 与 split 链逐值一致（out ≤2e-4、
  conv 0、state 0），旧的 1-D 列 0 写法在 accept>1 时 out 差 0.28–0.33，已废弃。

## 6. 2026-12-07 同步 heilong-megakda 新提交

`origin/heilong-megakda` 已到 `02da8db08`（chore: release megakda v1），比
12-03 快照多出两笔 perf、两笔测试和一笔 MHC 探针（后者随后被 release commit 撤销）：

| 上游提交 | 处理 | 本地落点 |
|---|---|---|
| `02a931190` perf: batch KDA norms and transients | cherry-pick | `c4356bb05` |
| `328de5ddf` perf: fold beta into K in KDA recurrence | cherry-pick | `d426592e5` |
| `9fe4ab114` / `0e1a81121` test + doc | 取文件与文档 | `40c3e2149` |
| `9895626fb` + `02da8db08` MHC probe + 撤销 | 跳过（净零） | — |

- 冲突：仅 `AGENT.md`（我们缺少其 NWS/transient 两条经验，直接取其内容）；
  `kda_fused_chain.cpp` 与设计文档自动合并，2-D page-table 改动未受影响。
- 上游收益（其文档）：KDA 子链 6.7%–12.5%；输出门/RMS 改为 output-only 快速数学，
  recurrent state、decay、Q/K norm 仍走精确路径。
- 本地复核：kernel 重建通过；2-D op 级测试 conv/state 仍逐值一致，输出差
  `0.0039`（约 1 个 bf16 ulp，来自 output-only fast math）；新 syntest 目标
  `kda_fused_chain_test.cpp.o` 编译通过。
- 仍为 `VLLM_DLC_KDA_FUSED_CHAIN=0` 默认关闭；开启前仍需整模 A/B。
