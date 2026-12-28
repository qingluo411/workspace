# [Operator Request] Qwen4 MTP decode metadata refresh

## 需求类型

优化算子性能，并扩展已有 metadata 能力。

## 优先级

**P1（2026-12-28 修订，调整至 Phase 3 Task 3.1，建议与 `P0-03`、`P2-01` 合并实现，原 GitHub Issue 同步评论更新）**。  
- **阶段定位与当前实测 Host 占比**：在 Phase 1+2 解决 GDN（`77.0 ms`）与 QSA（`6.6 ms`）设备大头前，本项对端到端加速比有限；待 Phase 1+2 完成后，图外 Host 准备（当前约 **`27–29 ms`**：其中 `dec_sparse_prepare 2.93 ms`、`dec_buf_commit 3.00 ms`、`prop_stage_sparse 2.36 ms`、`prepare_inputs + build_attn_meta 3.02 ms`、图提交与同步 `~6 ms`）将跃升为第一瓶颈，需通过本算子 + `P0-02` + `P1-01` + `P1-05` 一并压至 **`4–7 ms`**。
- **TYD/DLC 硬件红线补充**：所有 metadata 刷新与 H2D 均必须在**默认流**完成，禁止创建独立 H2D 侧流与默认流上的 4 卡 RDMA 图并发（已实证会触发 4 卡硬件锁死），亦不要在 host 侧拼装非零偏移 `uint8` 缓冲做设备内 D2D 分发（慢 ~2×）。

## 算子名称

建议使用 `torch.ops._C_dlc.qwen4_mtp_decode_metadata`，最终名称由算子团队确认。

## 背景与功能说明

Qwen4 每个 MTP decode step 会分别整理 GDN state page、QSA/KPool page table、slot mapping、query bounds、sequence lengths、draft lengths 和 accepted counts。当前实现分散在 Python metadata builder、Qwen4 `metadata.py`、`sparse_replay.py` 和 MTP runner 中，包含多个 `torch.arange`、`torch.where`、`clone`、`contiguous`、小 tensor H2D/D2H 和逐 group 更新。固定开销在单请求和高接受率 MTP3 下尤其明显。

目标是一次设备侧刷新所有图重放所需的紧凑 metadata。输出缓冲区由调用方预分配并保持地址稳定，适合 decode graph capture。该需求覆盖 target pass 和 draft first pass 共享的 metadata，不负责模型主计算。

GLM-5.3-Flash 的参考提交是 DLC_Custom_Kernel `ad227703f927950bf6aacce99d05bc027831614d`，配套 Python 接入位于 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf` 的 `fused_decode_metadata.py`。Qwen4 需要复用其一次刷新和 descriptor-owned output 的设计。

## 期望 API 与函数签名

```python
def qwen4_mtp_decode_metadata(
    positions: torch.Tensor,          # [B * W], int64 or int32
    seq_lens: torch.Tensor,            # [B], int32
    slot_mapping: torch.Tensor,        # [B * W], int64 or int32
    gdn_state_tables: list[torch.Tensor],
    gdn_state_outputs: list[torch.Tensor],
    qsa_page_table: torch.Tensor,      # [B, P], int32
    qsa_slot_mapping: torch.Tensor,    # [B * W], int32
    tail_page_table: torch.Tensor,     # [B, P], int32
    tail_slot_mapping: torch.Tensor,   # [B * W], int32
    draft_lengths: torch.Tensor,       # [B], int32
    accepted_counts: torch.Tensor,     # [B], int32
    batch: int,
    width: int,
    qsa_block_size: int,
    pool_factor: int,
) -> None:
    ...
```

允许将 `accepted_counts` 作为输入或由同一 kernel 写入独立输出，但必须在 ABI 中明确。禁止返回 Python list 或隐式新建 tensor。

## 参数与返回值

输入包括当前 step 的 positions、真实序列长度、活动 slot、每个 GDN group 的源状态页、QSA/KPool 和 tail 页表、MTP draft width 以及已接受 token 数。输出包括每个 GDN group 的紧凑 state indices、QSA 和 tail 的 slot mapping、归一化 page table、draft lengths 和可选的 graph offsets。函数返回 `None`，通过预分配 tensor 写回。

## 功能语义

设备端等价于以下 reference，具体页布局由 Qwen4 接入方提供。

```python
for group in gdn_groups:
    out[group][:B, :W] = gather_state_pages(group.table, positions, seq_lens)
qsa_page_table_out[:] = normalize_qsa_pages(qsa_page_table, pool_factor)
qsa_slot_mapping_out[:] = make_qsa_slots(positions, slot_mapping, qsa_page_table_out)
tail_slot_mapping_out[:] = make_tail_slots(positions, slot_mapping, tail_page_table)
draft_lengths_out[:] = seq_lens + accepted_counts
```

负 slot 或负 position 必须写成 `-1` 并且不能读取第 0 页。越过有效长度的 lane 必须保持无效。MTP 全接受、部分接受、全拒绝、连续拒绝和前缀恢复都要产生相同的 metadata。图重放期间输出地址不变，下一 step 允许覆盖。

## 支持范围与约束

- dtype 方面，计数、索引和 page table 使用 INT32。positions 与 slot_mapping 支持 INT32/INT64，INT64 必须按定义读取低位并拒绝溢出值。
- shape 方面，首版支持 `1 <= B <= 4`、`1 <= W <= 4`，页数覆盖 4K、32K、64K 上下文。后续可扩展 W=8。
- layout 方面，输入允许 runner 的 strided view。输出必须 contiguous、row-major、设备端可直接被 graph 使用。
- device 方面，TYD 真机 TP4。模拟器只用于功能 smoke test。
- 不负责 QSA top-k、GDN 递推和 logits 计算。

## 精度要求

Golden 是 Python reference 和固定随机 metadata。索引、有效 mask、长度和 page table 要逐元素一致。输出不得出现未初始化值、NaN 或 Inf。非法 page、负 slot 和空请求必须保持无效标记。不同 lane 的写入顺序不得改变离散结果。

## 测试范围

- [x] 基本功能与 reference 对齐
- [x] 静态 shape 与动态 shape
- [x] 最小值、最大值、空有效 lane
- [x] 非 contiguous 输入
- [x] 单卡与四卡 TP4
- [x] MTP1、MTP2、MTP3
- [x] 全接受、部分接受、全拒绝、连续拒绝
- [x] 前缀命中、抢占恢复和页表重用
- [x] decode eager 与 decode graph
- [x] 性能基准与性能回归

具体 case 至少包含 B=1/2/4、W=1/2/3/4、长度 4,096/32,768/65,536、page 0、空页、尾页和无效 slot。性能以每 step kernel 时间、host metadata 时间、D2H/H2D 次数和端到端 tokens/s 记录。

## 验证环境与依赖版本

硬件 TYD 四卡。vLLM `d9af2e9ffaf306ccaeaa501430009634eeb9ed96`。vllm-cl `4b9c98bd93b1b9cbfb15befbaeed63a5179b673c`。PyTorch `f84b648829e680928ca2b33a0ce3634030928b98`。DLC_Custom_Kernel `c0be3b439cab6bea5c91d605d03459825445411f`。Runtime ABI 4.0.0。`DLC_TPU_VERSION=2`。测试时显式记录 `DLC_SYN_USE_SIM`、graph 开关、MTP 开关和实际加载库。

## 验收标准

- [ ] API、参数检查和错误行为确定并有单测
- [ ] reference 对齐测试全部通过
- [ ] MTP 四种接受场景和前缀/抢占组合通过
- [ ] graph replay 连续 1,000 step 无地址变化、设备断言或状态污染
- [ ] 相对现有 Qwen4 metadata 路径，host metadata 时间降低 30% 或端到端 decode 吞吐提升 8%，并提供原始 profile
- [ ] 不可用时 Qwen4 自动回退到现有实现
- [ ] kernel、绑定、文档和最小复现已提交

## PyTorch native reference

下面代码是独立的 PyTorch eager 参考。它采用逻辑页表 `[B, P]` 和位置 `[B, W]`，用于冻结索引语义。设备 kernel 必须与这段代码的有效 lane、负页和长度规则一致。

```python
import torch

def qwen4_mtp_decode_metadata_native(
    positions, seq_lens, slot_mapping, state_tables,
    pool_source, tail_source, accepted_counts,
    block_size, pool_factor, width,
):
    bsz = seq_lens.numel()
    pos = positions.reshape(bsz, width).to(torch.int64)
    live = slot_mapping.reshape(bsz, width).to(torch.int64)
    valid = (pos >= 0) & (live >= 0)

    state_outputs = []
    page = torch.div(pos.clamp_min(0), block_size, rounding_mode="floor")
    for table in state_tables:
        safe = page.clamp_max(table.size(1) - 1)
        out = table[:bsz].gather(1, safe)
        state_outputs.append(torch.where(valid, out, -1).to(torch.int32))

    normalized_pool = pool_source[:bsz].to(torch.int64)
    normalized_pool = torch.where(
        normalized_pool >= 0, normalized_pool // pool_factor, -1
    ).to(torch.int32)
    qsa_slots = torch.where(valid, live, -1).to(torch.int32)
    tail_slots = torch.where(valid, live, -1).to(torch.int32)
    draft_lengths = (seq_lens + accepted_counts).to(torch.int32)
    return state_outputs, normalized_pool, qsa_slots, tail_slots, draft_lengths
```

## Reference、日志与附件

Reference 为 Qwen4 `vllm_cl/qwen4/metadata.py`、`sparse_replay.py` 和 MTP runner 的现有 metadata 逻辑。GLM 参考提交 `ad227703f927950bf6aacce99d05bc027831614d`、`36d83272becc53d323810682a223da02c05c8938` 和 vllm-cl `af4232ca0a72d21f53bf89a0ddf6335b9afac0cf`。算子团队需附 kernel ABI、设备 profile、失败 case 和每种 B/W 的时间表。
