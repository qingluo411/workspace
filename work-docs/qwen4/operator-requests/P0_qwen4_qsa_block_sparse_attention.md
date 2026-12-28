# [Operator Request] Qwen4 QSA 多 Query 分块稀疏注意力（支持 Paged KV 直读）

## 需求类型

新增核心算子（新建 Issue，编号 `P0-07`，对应 `2026-12-28` 分阶段优化计划 Phase 2 Task 2.1 & Task 2.2）。

## 优先级

P0（极高）。当前 `custom_sparse_attention_kv_cache_nope_bf16_h4_topk2176` 在 64K 预热预填充占设备耗时 **20.0%（17.44 s）**、4c 2K 后缀 TTFT 占 **23.1%（3.16 s）**、4c MTP3 解码占 **5.4%（6.60 ms，距 Roofline 16×）**；同时非共享 4c 64K 解码因无法启用 `SharedKVPool`，额外承担 **`~14.4 ms`** 的 `index_select + permute` KV 整池收集开销。

## 算子名称

1. 预填充/多 Query 分块稀疏注意力（Paged KV 直读主推版）：`torch.ops._C_dlc.qwen4_qsa_block_sparse_attn_paged`
2. 兼容现有打包 KV 缓冲的过渡版（可选）：`torch.ops._C_dlc.qwen4_qsa_block_sparse_attn_packed`

## 背景与功能说明

2026-12-28 真机 `klog`（`prof-final-261228-C7htBZ`）与 `sparse_attention_kv_cache_bf16_specialized.hpp` / `sparse_attention_kv_cache_bf16.cpp:1649` 审计显示：

1. **预填充误用单 Query 解码核，MXU 利用率仅 3.1%**：
   - Qwen4 TP4 下每卡 QSA 仅有 `num_heads = 4`（1 个 KV head），`head_dim = 256`（打包 K+V 宽 512）。
   - 现有 `sparse_attention_kv_cache_nope` 每 `gather_token_max = SortN / TopkTokens = 3` 个 query 做一次排序 + 整页 HBM→VMEM→CMEM 收集，再逐 token 把 `2,176 × 512 BF16 = 2.23 MB` 搬进 VMEM，以 **`M = 4`** 调用 `128×128` MXU（利用率 **3.1%**）。
   - 64K 预热（4,096 query/chunk × 16 chunk × 10 层）等价重复搬运约 **1.46 TB KV**，实测仅 **`1.6 GB/s` / `0.09 GFLOPS`**，耗时 **`17.44 s`**。
2. **解码端 4 个 MTP 候选 token 独立重复收集**：
   - 同一请求的 4 个连续候选 token（`t..t+3`）选中约 **98% 重叠**的 Top-2048 KV 行，当前仍以 `M=4` 独立收集计算 16 次（`6.60 ms`，Roofline 仅 `0.41 ms`）。
3. **非共享 64K 场景存在 `P0-04` 遗留盲区**：
   - `SharedKVPool` 仅覆盖存在 60K 共享前缀的批次；对 4 路互不共享 64K 请求或混批回退（`5a`），仍须整池 `index_select + permute`（Target `8.36 ms` + Proposal `6.01 ms` = **`14.4 ms`**）。
   - 若本算子直接支持 **Paged KV 直读（`kv_cache + block_table`）**，则预填充、共享解码、非共享解码三条路径统一免去整池物化搬运，并可进一步释放 `SharedKVPool` 占用的 `924 MiB` HBM。

## 期望 API 与函数签名

### 主推版：Paged KV 直读多 Query 分块稀疏注意力

```python
def qwen4_qsa_block_sparse_attn_paged(
    q: torch.Tensor,              # [T_q, 4, 256], BF16 (TP4: H_q=4, D=256)
    kv_cache: torch.Tensor,       # [2, num_blocks, 1, 256, 256], BF16 (独立 K/V 平面, block_size=256)
    block_table: torch.Tensor,    # [B, max_blocks], int32 (物理页号, 0 为保留页不可读取)
    query_req_ids: torch.Tensor,  # [T_q], int32 (每条 query 归属请求 0..B-1)
    topk_indices: torch.Tensor,   # [T_q, S], int32 (逻辑 token 位置; 无效位为 -1 或 0x7fffffff, S=2051/2176)
    scale: float,                 # 1 / sqrt(256) = 0.0625
    output: torch.Tensor,         # [T_q, 4, 256], BF16 (预分配输出)
    *,
    block_q: int = 32,            # 预填充默认 32/64 (M=128/256); 解码 MTP4 默认 4 (M=16)
) -> None:
    ...
```

### 过渡版（可选）：兼容 Packed 512-wide KV 缓冲

```python
def qwen4_qsa_block_sparse_attn_packed(
    q: torch.Tensor,              # [T_q, 4, 256], BF16
    packed_kv: torch.Tensor,      # [N_kv, 512], BF16 (前 256 为 K, 后 256 为 V)
    topk_indices: torch.Tensor,   # [T_q, S], int32 (packed_kv 行号; 无效位为 -1 或 0x7fffffff)
    scale: float,
    output: torch.Tensor,         # [T_q, 4, 256], BF16
    *,
    block_q: int = 32,
) -> None:
    ...
```

## 参数与返回值

- `q` 与 `output` 均为 `D=256`（无需再拼 256 维全零占位到 512 维，直接省一半 Q/O 搬运与 `torch.cat`）。
- `kv_cache` 为 vLLM DLC 标准分页布局 `[2, num_blocks, 1, 256, 256]`，由核内根据 `page = block_table[req, pos >> 8]`、`off = pos & 255` 直接寻址读取物理 K/V。
- 无效索引约定兼容 `-1` 及主线 `SPARSE_ATTENTION_KV_CACHE_INVALID_INDEX = 0x7fffffff`，严禁访问物理 page 0 或越界内存。

## 功能语义

1. **按请求与 Query 块分治**：
   - 将同属一个请求的相邻 `B_q` 条 query 编组（预填充 `B_q = 32` 或 `64` → MXU `M = 128/256`；解码 MTP3 `B_q = 4` → `M = 16`，或在共享前缀下将 4 请求合并为 `B_q = 16` → `M = 64`）。
2. **块内稀疏索引去重与页块共享**：
   - 在块内对 `B_q` 条 query 的 `topk_indices` 按逻辑页/4-token 压缩组取并集并去重（保留每条 query 各自的精确掩码 `valid_mask[q_i, k_j]`），每个去重后的 KV 块只从 HBM 读取 **1 次**，加载到 VMEM/CMEM 后供整块 `B_q` 条 query 共享做 MXU `Q @ K^T` 与 `P @ V`。
3. **在线 Softmax 与安全掩码**：
   - FP32 累加打分与在线 Softmax；不在某条 query 自身 `topk_indices` 集合内或为 invalid-index 的位置打分置 `-inf`；全无效行输出全零（禁止 `0 * NaN`）。
4. **稠密短上下文直通**：
   - 当序列长度 `≤ 2048`（全稠密）时，框架侧可直接走标准 FlashAttention，不经过稀疏索引去重。

## 支持范围与约束

- BF16 Q/K/V/O，FP32 Softmax/累加；TP4 `H_q = 4, H_kv = 1, D = 256, block_size = 256`。
- `T_q ∈ [1, 4096]`（预填充）与 `T_q ∈ [1, 16]`（解码/提案含紧凑批 `tokens=5..15`）；上下文覆盖 4K / 32K / 64K（至 `max_model_len = 67584`）。
- 支持 eager 与 DLCGraph 固定地址重放；`block_table` 允许非连续、共享前缀、抢占复用页，负页号或越界索引必须安全屏蔽。
- 与 `P1-03`（`P1_qwen4_kpool_sparse_attention.md`）关系：本需求聚焦稀疏注意力本身的分块 MXU 化与 Paged KV 直读；`P1-03` 在此基础上评估与 KPool TopK 的进一步管线融合。

## 精度要求

- 与现有逐 query FP32 Softmax reference 对比：BF16 输出余弦相似度 `≥ 0.9999`，最大绝对误差符合 BF16 舍入范围；全无效行严格输出零，零 NaN/Inf。
- 必须通过后四卡 page-0 poisoning 测试（验证绝不读取物理 page 0）。

## 测试范围

- [x] 预填充 `T_q ∈ {64, 448, 1536, 2048, 4096}` × 上下文 `{4K, 16K, 32K, 64K}`
- [x] 解码 `B ∈ {1, 2, 3, 4}` × `W ∈ {1, 2, 3, 4}` 及提案紧凑批 `T_q ∈ [5, 15]`
- [x] 共享前缀、完全非共享 64K、混批回退（`5a`）、不等长 4c（`4e2`）
- [x] 全 `-1` / 部分无效 / 重复索引 / 物理 page 0 poisoning 边界
- [x] DLCGraph 连续 1,000 step 重放无地址变化与状态污染

## 验证环境与依赖版本

- 硬件：TYD 四卡（TP4+EP4），单卡持续 HBM `810.6 GB/s`、MXU `135.8 TFLOPS`。
- 模型：`/data/models/Qwen4-35B-A3B`（BF16）。
- vLLM：`main@d9af2e9ffaf306ccaeaa501430009634eeb9ed96`；vllm-cl：`qingluo_feat_qwen4_261221@daa6867...`；DLC_Custom_Kernel：`qingluo_feat_qwen4_261221@ee16bbdf...`。

## 验收标准

- [ ] 64K 预热中 10 层 QSA 稀疏注意力总耗时由 **`17.44 s` 降至 `≤ 3.0 s`**；4c 2K 后缀 TTFT 中由 **`3.16 s` 降至 `≤ 0.6 s`**
- [ ] 4c MTP3 解码中 10 层 QSA 稀疏注意力由 **`6.60 ms` 降至 `≤ 2.0 ms`**（Proposal Graph 由 `0.87 ms → ≤ 0.35 ms`）
- [ ] Paged KV 直读版在非共享 4c 64K 解码下免除 `14.4 ms` `index_select + permute` 收集开销，且与 reference 精度对齐
- [ ] 通过 page-0 poisoning、3 轮 64K 4c 真机 A/B 与 M7 12 场景全量回归

## PyTorch native reference

```python
import torch


def qwen4_qsa_block_sparse_attn_paged_reference(
    q: torch.Tensor,              # [T_q, 4, 256], BF16
    kv_cache: torch.Tensor,       # [2, num_blocks, 1, 256, 256], BF16
    block_table: torch.Tensor,    # [B, max_blocks], int32
    query_req_ids: torch.Tensor,  # [T_q], int32
    topk_indices: torch.Tensor,   # [T_q, S], int32
    scale: float,
    output: torch.Tensor,         # [T_q, 4, 256], BF16
) -> None:
    """Exact paged sparse-attention reference (no page-0 read on invalid indices)."""
    T_q, H, D = q.shape
    num_blocks = kv_cache.shape[1]
    k_cache = kv_cache[0, :, 0]   # [num_blocks, 256, 256]
    v_cache = kv_cache[1, :, 0]   # [num_blocks, 256, 256]
    max_pos = block_table.shape[1] * 256

    for t in range(T_q):
        req = int(query_req_ids[t])
        idx = topk_indices[t].to(torch.int64)
        valid = (idx >= 0) & (idx < max_pos) & (idx != 0x7FFFFFFF)
        if not bool(valid.any()):
            output[t].zero_()
            continue
        pos = idx[valid]
        blk_slot = pos >> 8
        blk_off = pos & 255
        phys = block_table[req, blk_slot].to(torch.int64)
        p_valid = (phys > 0) & (phys < num_blocks)
        if not bool(p_valid.any()):
            output[t].zero_()
            continue
        phys = phys[p_valid]
        blk_off = blk_off[p_valid]
        k = k_cache[phys, blk_off].float()  # [M, 256]
        v = v_cache[phys, blk_off].float()  # [M, 256]
        qt = q[t].float()                   # [4, 256]
        scores = torch.matmul(qt, k.T) * scale
        probs = torch.softmax(scores, dim=-1)
        out_t = torch.matmul(probs, v)      # [4, 256]
        output[t].copy_(out_t.to(output.dtype))
```

## Reference、日志与附件

基线周期画像：`data/qwen4-integration/prof-final-261228-C7htBZ/klog/syn_3431617.ansi`；现有内核：`DLC_Custom_Kernel/dlc_kernels/attention/sparse_attention/sparse_attention_kv_cache/sparse_attention_kv_cache_bf16_specialized.hpp`。请附预填充 `B_q=32/64`、解码 `B_q=4/16` 的周期对比与去重命中率统计。
