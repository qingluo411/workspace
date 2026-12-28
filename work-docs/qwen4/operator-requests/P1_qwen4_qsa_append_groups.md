# [Operator Request] Qwen4 QSA compressed-group append

## 需求类型

新增融合算子，含 graph replay 变体。2026-12-25 修订：replay 按行写回并入本需求，不另建 Issue。

## 优先级

P1。目标版本为 Qwen4 TYD QSA/MTP 优化里程碑，期望 2027-01-12 前提供可选接入版本。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_qsa_append_groups`（eager/packed）和已预留的 `torch.ops._C_dlc.qwen4_qsa_append_groups_replay`（graph replay，接入位在 `vllm_cl/qwen4/sparse_replay.py` 的 `SparseReplay.complete`）。

## 背景与功能说明

Qwen4 QSA 将每四个 raw key 压缩为一个 group key。当前 `qwen4/sparse.py` 的 `append_groups` 需要拼接 pending raw/position、计算均值、RMSNorm、group-first RoPE，再把完整 group 追加到 Python state。尾部不满四行时还要保留 pending 状态，MTP rejection 需要回滚 pending group。多个 `cat`、clone 和小 kernel launch 影响 decode 吞吐。

目标是融合 raw K group reduction、BF16 writeback、RMSNorm、group-first RoPE 和 pending tail 管理。QSA projection、top-k、attention 和 rollback transaction 仍由上层负责。

2026-12-25 的 64K 共享前缀定位还发现，graph replay 侧的按行写回原实现用 `torch.where(self.ready, rotated, self.keys[layer])` 做覆盖全历史的广播：四请求、67,584 容量下单卡微测每层约 84.8 ms。改用已有的 `index_select`、局部 `where` 和非原地 `index_copy` 后约 0.18 ms，其中整池非原地复制占 0.128 ms。该改动已在插件 `daa6867` 落地，不依赖新算子。

replay 变体应把每层剩余的 6–8 次小 launch（拼接、均值、归一化、旋转、索引选择、掩码、写回）合并为一次调用，并与当前参考路径逐元素一致：只改写 `key_rows`/`key_valid` 指定的行，其余行原样输出；输入键池 `keys` 本身保持不变（out-of-place），以保留拒绝与回滚语义。

## 期望 API 与函数签名

```python
def qwen4_qsa_append_groups(
    raw_keys: torch.Tensor,       # [N, 128], BF16
    cos_sin: torch.Tensor,        # [N, 64], BF16
    pending_keys: torch.Tensor,   # [B, <4, 128], BF16
    pending_pos: torch.Tensor,    # [B, <4], int32
    starts: torch.Tensor,         # [B], int32
    lengths: torch.Tensor,        # [B], int32
    rms_weight: torch.Tensor,     # [128], BF16
    completed_groups: torch.Tensor, # output
    next_pending_keys: torch.Tensor, # output
    next_pending_pos: torch.Tensor,  # output
) -> None:
    ...
```

graph replay 变体（预留符号，实参按当前 `SparseReplay.complete` 的接入位；`key_rows`/`key_valid` 为本次建议替换 `ready` 掩码后的形式）：

```python
def qwen4_qsa_append_groups_replay(
    raw_keys: torch.Tensor,          # [T, 128], BF16，本步新 raw K
    cos_sin: torch.Tensor,           # [T, 64], BF16，逐 token 旋转表
    pending_keys: torch.Tensor,      # [B, 3, 128], BF16
    rotation: torch.Tensor,          # [B, 64], BF16，逐请求默认旋转
    group_rows: torch.Tensor,        # [B, 4], int32，参与一组四行的行号
    first_in_group: torch.Tensor,    # [B, 1], bool，是否组首
    rotations: torch.Tensor | None,  # [B], int32，compact 路径的旋转行号
    key_rows: torch.Tensor,          # [B], int64，键池内的绝对行号
    key_valid: torch.Tensor,         # [B, 1], bool，是否写回该行
    keys: torch.Tensor,              # [B, groups, 128], BF16，只读键池
    rms_weight: torch.Tensor,        # [128], BF16
    rms_epsilon: float,
    width: int,                      # 1..4
    output: torch.Tensor,            # [B, groups, 128], BF16，更新后的键池
    completed: torch.Tensor | None,  # [B, 128], BF16，新完成组（可选输出）
) -> None:
    ...
```

## 参数与返回值

输入包含当前 raw keys、RoPE cos/sin、每 request pending tail、起始位置和长度。输出写入 completed group cache、下一步 pending keys 和 positions。输出地址由调用方固定。

replay 变体不接收 `starts`/`lengths`，改用每请求最多一行的 `key_rows`/`key_valid`（由 `SparseReplay.stage_key_update` 生成）。当前预留接入位传的是 `ready`（`[B, groups, 1]` bool，每请求至多一个 True），接入时应改传这两个张量，避免扫描整张掩码；两者等价：`ready[b, slot] == key_valid[b] and key_rows[b] == b * groups + slot`。`output` 必须与 `keys` 分离（不得别名），调用方用其作为本步键池视图；`completed` 为 None 时不写。

## 功能语义

按 request 合并 pending 与当前 raw keys。每完整四行计算 group raw mean，做 RMSNorm 与 group-first RoPE，写入 completed output。余数保留在 pending output。空 request 清空 pending，不得复用旧数据。

replay 变体在同一语义上增加按行写回：`output` 先复制输入 `keys`，再对 `key_valid` 为真的请求把 `key_rows[b]` 行替换为 `rotated[b]`，其余行（含 `key_valid` 为假的未完成组）保持原值。compact 与非 compact（`width` 1–4 取 `group_rows`）路径的选行规则与 `SparseReplay.complete` 的参考实现一致：

```python
# 参考实现（daa6867 之后，ATen 路径）
bank = keys.view(-1, 128)
previous = bank.index_select(0, key_rows)
updates = torch.where(key_valid, rotated[:, 0], previous)
output = bank.index_copy(0, key_rows, updates).view_as(keys)
```

## 支持范围与约束

BF16 输入输出，FP32 累加。hidden 128，group size 4，B=1–4，N=1–512。支持 eager、graph、MTP1–3、prefix resume 和 rejected tail。kernel 不负责 page allocation 和 KPool top-k。

replay 变体另需：键池 `groups` 覆盖到容量 67,584（`groups=16,896`，4 请求时单层约 17.3 MB）；`width`=1–4、compact 与非 compact 两种分组模式；`key_rows` 越界或 `key_valid` 全假时可安全重放。**不得原地改写 `keys`**：当前图内事务依赖输入键池保持不变以支持拒绝和回滚，回滚与提交由 `commit_group`/`rollback` 在图外处理。**2026-12-28 修订（`bank + patch` 零拷贝联动约定）**：`final` 真机 `klog`（`prof-final-261228-C7htBZ`）证实当前整池非原地 `index_copy_bf16` 在 Target 10 层占 **`0.93 ms`**、Proposal 3 步占 **`0.27 ms`**（每步合计 **`1.20 ms` / `173 MB`**）。与 `P1-03` 联动的 Phase 2 Task 2.3 中，当 `output` 参数传 `None`（启用 `bank + patch` 模式）时，replay 变体**跳过整池复制**，仅计算并写出新完成组 `completed`（`[B, 128]`）与 `key_rows`/`key_valid` 供 `P1-03` 直接按 `bank + patch` 打分，同时严格保持输入 `keys` 只读不变；未启用 `bank + patch` 时继续保留原 `output` 写回契约。

## 精度要求

完整 group 与 Python reference 的 BF16 输出逐元素比较，允许仅有约定的 FP32→BF16 舍入差异。pending tail 逐元素一致。位置和 RoPE 边界不可错位，不得生成 NaN/Inf。

replay 变体另需：`output` 中未被 `key_rows` 命中的行与输入 `keys` 逐元素相等；调用前后 `keys` 逐元素不变；`completed` 与参考一致。

## 测试范围

- [x] 完整 4 行 group
- [x] 1/2/3 行尾组
- [x] 多请求混合尾组
- [x] MTP 全接受和拒绝后回滚
- [x] prefix resume、长度 255/256/257
- [x] eager 与 graph replay
- [x] 性能回归
- [ ] replay 按行写回与 reference 一致（含 `key_valid` 全假、单行、四行）
- [ ] 输入 `keys` 调用前后不变（out-of-place）
- [ ] 67,584 容量键池单层耗时与 launch 数对照（目标 ≤ 当前 ATen 0.18 ms/层）

## 验证环境与依赖版本

TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。

## 验收标准

- [ ] group、pending 和 RoPE reference 对齐
- [ ] MTP rejection 不丢失或重复 raw key
- [ ] append 路径 kernel 时间降低 35% 或 QSA step 时间降低 8%
- [ ] 图重放 1,000 step 无地址变化
- [ ] 提供 fallback 和 profile
- [ ] replay 变体覆盖 `key_rows`/`key_valid` 按行写回，未命中行与输入键池逐元素一致
- [ ] replay 变体保持输入 `keys` 不变，拒绝与回滚路径不污染其他请求

## PyTorch native reference

下面代码对应 Qwen4 当前 `append_groups` 和 `rotate` 的 native reference，显式保留未满四行的 pending tail。

```python
import torch

def qwen4_rotate_native(x, cos_sin):
    cos, sin = cos_sin.reshape(len(x), 1, 64).chunk(2, dim=-1)
    a, b = x[..., :64].chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), dim=-1)

def qwen4_qsa_append_groups_native(raw, cos_sin, state, rms_norm):
    if raw.numel() == 0:
        return state.get("keys")
    if state.get("raw") is not None:
        raw = torch.cat((state["raw"], raw))
        cos_sin = torch.cat((state["cs"], cos_sin))
    complete = (raw.size(0) // 4) * 4
    if complete:
        pooled = raw[:complete].float().reshape(-1, 4, 128).mean(1).to(raw.dtype)
        groups = qwen4_rotate_native(
            rms_norm(pooled).unsqueeze(1), cos_sin[:complete:4]
        ).squeeze(1)
        state["keys"] = groups if state.get("keys") is None else torch.cat((state["keys"], groups))
    if complete < raw.size(0):
        state["raw"] = raw[complete:].clone()
        state["cs"] = cos_sin[complete:].clone()
    else:
        state.pop("raw", None)
        state.pop("cs", None)
    return state.get("keys")
```

## Reference、日志与附件

Reference 为 `vllm_cl/qwen4/sparse.py` 的 `append_groups`、`rotate`、`qsa.py` 的 group state，以及 `vllm_cl/qwen4/sparse_replay.py` 的 `SparseReplay.stage_key_update`/`complete`。请附完整/尾组输出、回滚前后 state 和 kernel trace；replay 变体附 64K 键池下的逐层耗时与输入键池未变的核对记录。
