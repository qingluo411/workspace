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

### 3.1 构建 megakda 版本（kernel + pytorch 两仓必需）

vllm / vllm-cl 不参与该 op 级用例，无需切换；但 kernel 与 pytorch 必须都是
`megakda-20261203` 的构建，否则 `torch.dlc_kda_fused_chain` 不存在。

```bash
# 1) kernel：增量编译并 install 到 CUSTOM_KERNEL_PATH
cd /root/workspace/DLC_Custom_Kernel
git fetch origin && git checkout megakda-20261203      # e0b115aae
./build.sh

# 2) pytorch：重建 develop 安装
cd /root/workspace/pytorch
git checkout megakda-20261203                          # bd79861077
rm -rf build/* dist/*
USE_CUDA=0 python3 setup.py clean
PYTORCH_BUILD_VERSION=2.5.0 PYTORCH_BUILD_NUMBER=0 \
  USE_CUDA=0 DEBUG=0 python3 setup.py develop
```

验证 op 已注册：

```bash
/root/workspace/.venv/bin/python -c \
  "import torch; print(hasattr(torch, 'dlc_kda_fused_chain'))"   # True
```

> 注意：kernel install 会覆盖 `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`；
> 复现完请切回 release 分支重新 `./build.sh` 恢复。

### 3.2 运行

```bash
cd /root/workspace
PYTHONPATH=/root/workspace/DLC_Custom_Kernel \
  /root/workspace/.venv/bin/python \
  work-tests/glm53-flash/check_kda_fused_chain_20261203.py
```

### 3.3 预期输出（关键行）

具体打印值随随机种子略有浮动，判定看量级：

```
B  T  R  acc | out(all)  out(acc)  conv      state
8  4  6  1   | ≤0.0010   ≤0.0010   0.0000    ≤0.000030
8  4  6  2   | ≤0.0010   ≤0.0010   0.0000    ≤0.000030
8  4  6  3   | ≤0.0010   ≤0.0010   0.0000    ≤0.000030
8  4  6  4   | ≤0.0010   ≤0.0010   0.0000    ≤0.000030
8  1  6  1   | 0.0000    0.0000    1.8125    0.000000   # ← 本 issue
```

判定：

- `out(all)` / `out(acc)` ≤ `1e-3`、`state` ≤ `3e-5` → 有效输出与 recurrent state 正确；
- `T=4` 的 `conv` 必须是 `0.0000` → 说明 6 宽池布局与 ABI 正确；
- `T=1` 的 `conv` 若仍为 `1.8` 量级 → 尾部行未定义的问题仍存在；
  若变为 `0.0000` → 算子侧已定义尾部写回，本 issue 可关闭。

### 3.4 逐行定位（可选）

在脚本末尾 `print(...)` 之前插入，确认差异是否只在第 3–5 行：

```python
if (B, T, R, a) == (8, 1, 6, 1):
    per_row = (cf - cb).abs().amax(dim=(0, 2))
    print("per-row conv diff:", [round(float(x), 4) for x in per_row.tolist()])
```

预期形如 `[0.0, 0.0, 0.0, ~1.8, ~1.8, ~1.8]`。若第 0–2 行也非零，则问题不止尾部行，
请直接升级为功能 bug。

### 3.5 脚本全文

```python
"""Fused KDA chain vs the split conv+recurrent+gate chain (TYD).

Covers the serving ABI: conv pool with 3+num_spec rows, accepted=1..T, B=1/8,
T=1/4. Prints max-abs differences for output (all rows and accepted rows), the
conv pool and the recurrent state.

Run with the megakda builds installed:
  PYTHONPATH=/root/workspace/DLC_Custom_Kernel python <this file>
"""
import itertools, os, torch
from pytorch_test.binding.kernel_launch import KernelDesc
dev = torch.device("dlc:0"); torch.dlc.set_device(0)
H, D = 8, 128; SCALE = D ** -0.5

def build(B, T, R, seed=11):
    N = B*T; W = 3*H*D
    g = torch.Generator().manual_seed(seed)
    def rnd(s, dt, sc): return (torch.randn(s, generator=g)*sc).to(dt).to(dev)
    d = dict(
        x=rnd((N,W), torch.bfloat16,.4), w=rnd((4,W), torch.float32,.2),
        g1=rnd((N,H,D), torch.bfloat16,.5), z=rnd((N,H,D), torch.bfloat16,.5),
        beta=rnd((N,H), torch.bfloat16,.5), rate=rnd((H,), torch.float32,.2),
        bias=rnd((H,D), torch.float32,.2), nw=torch.linspace(.5,1.5,D).to(torch.bfloat16).to(dev),
        conv0=rnd((B+1,R,W), torch.bfloat16,.4), state0=rnd((B+1,H,D,D), torch.float32,.02),
        slots=torch.arange(1,B+1,dtype=torch.int32,device=dev),
        qsl=torch.arange(0,N+1,T,dtype=torch.int32,device=dev),
    )
    d["conv0"][0].zero_(); d["state0"][0].zero_()
    d["conv_b"]=torch.empty_like(d["conv0"]); d["state_b"]=torch.empty_like(d["state0"])
    d["filt"]=torch.empty_like(d["x"]); d["core"]=torch.empty_like(d["z"]); d["gated"]=torch.empty_like(d["z"])
    return d

def split(d, acc, B, T, R):
    N=B*T
    d["conv_b"].copy_(d["conv0"]); d["state_b"].copy_(d["state0"])
    kd = KernelDesc("custom_kda_causal_conv_update")
    kd.input(d["x"]).input(d["w"]).output(d["conv_b"]).input(d["slots"]).input(d["qsl"]).input(acc).output(d["filt"])
    kd.launch(stream=torch.dlc.current_stream().dlc_stream)
    q=d["filt"][:,:H*D].reshape(1,N,H,D).contiguous(); k=d["filt"][:,H*D:2*H*D].reshape(1,N,H,D).contiguous()
    v=d["filt"][:,2*H*D:].reshape(1,N,H,D).contiguous()
    torch.dlc_kda_recurrent_decode(q,k,v,d["g1"].reshape(1,N,H,D),d["beta"].reshape(1,N,H),
        d["rate"],d["bias"],d["state_b"],d["slots"],d["qsl"],acc,lower_bound=-5.0,scale=SCALE,
        out=d["core"].reshape(1,N,H,D))
    torch.dlc_kda_rmsnorm_sigmoid_gate(d["core"],d["z"],d["nw"],eps=1e-5,out=d["gated"])
    torch.dlc.synchronize()
    return d["conv_b"].clone(), d["state_b"].clone(), d["gated"].clone()

def fused(d, acc, B, T, R):
    N=B*T
    d["conv_b"].copy_(d["conv0"]); d["state_b"].copy_(d["state0"]); torch.dlc.synchronize()
    out = torch.dlc_kda_fused_chain(d["x"], d["w"], d["conv_b"], d["slots"], d["qsl"], acc,
        d["g1"], d["beta"], d["rate"], d["bias"], d["state_b"], d["z"], d["nw"],
        torch.empty_like(d["x"]), torch.empty_like(d["z"]), lower_bound=-5.0, scale=SCALE, eps=1e-5)
    torch.dlc.synchronize()
    return d["conv_b"].clone(), d["state_b"].clone(), out.clone()

print("B  T  R  acc | out(all)  out(acc)  conv      state")
for B, T, R in ((1,4,3),(1,4,6),(8,4,6),(8,1,6),(8,4,3)):
    for a in range(1, T+1):
        d = build(B, T, R)
        acc = torch.full((B,), a, dtype=torch.int32, device=dev)
        cb, sb, gb = split(d, acc, B, T, R)
        cf, sf, gf = fused(d, acc, B, T, R)
        rows = torch.cat([torch.arange(b*T, b*T+a, device=dev) for b in range(B)])
        out_all = (gf - gb).abs().max().item()
        out_acc = (gf.reshape(-1,H,D)[rows] - gb.reshape(-1,H,D)[rows]).abs().max().item()
        print(f"{B}  {T}  {R}  {a}   | {out_all:.4f}   {out_acc:.4f}   {(cf-cb).abs().max():.4f}  {(sf-sb).abs().max():.6f}")
```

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
