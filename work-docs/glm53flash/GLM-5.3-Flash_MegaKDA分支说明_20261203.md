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
