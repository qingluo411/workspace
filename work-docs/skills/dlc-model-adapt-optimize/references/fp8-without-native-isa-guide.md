# 无硬件原生 FP8 指令芯片（TYD v2）上的 FP8 工程实践指南

本指南提炼自 `Hy4-flash-Mix` 在 **Chipltech TYD v2**（无硬件 `cvt.f8.f32`、无 FP8 MXU、FP32 VPU 默认开启 FTZ、HBM 内层 512B 对齐）上的四支柱 FP8 深度探索（Pillar A / B / C / D），系统回答**“在没有原生 FP8 硬件指令的加速器上，FP8 到底该用在哪、不该用在哪、怎么写内核、如何零侵入接入 vLLM”**。

---

## 1. 立项决策第一法则：先测软件反量化带宽屋顶，再定 FP8 落点

在无原生 FP8 指令的加速器上，**绝对不能照搬 GPU 经验直接把稠密线性层全转 W8A16-FP8**。

1. **先做单卡全图带宽屋顶标定**：
   - 在 TYD v2 上，我们实现了极限压榨的零 qzero 4-op FTZ `push_gsnf` W8A16-FP8 GEMM（Pillar D），在 `dlc:0` FULL DLCGraph 对决中全面胜过厂商 W8A16-INT8（`342 vs 333 GB/s`），但也精准暴露了软件反量化的带宽天花板：**`~340 GB/s`**，显著低于硬件原生单指令 `unpack_16b` 的 BF16 Col-Major 路径（**`706 GB/s`**），导致全模型稠密线性层 Decode 反慢 `~7%`（`0.93×`）。
2. **由此确立的 FP8 落点黄金划分**：

| 模块特征 | TYD v2 上是否适合 FP8 | 典型收益与根因 |
|---|---|---|
| **小 HBM 占比、每步全量高频乘加的稠密线性层**（Pillar D） | **否（研究沉淀，不上线）** | 仅省 ~1–2 GiB/卡，但受制于 VPU 反量化屋顶导致端到端负收益（`-7%`） |
| **超大显存占用的稀疏查表嵌入表**（如 Engram，Pillar A） | **强烈推荐** | 单卡直省 **7.73 GiB**（整机 61.8 GiB），按需查表访存极小，Prefill 零降速、C=4 反超 BF16 |
| **高并发/长上下文主导显存的 KV Cache**（如 MLA KV，Pillar B） | **高并发/长文强烈推荐** | **2.341×** KV 压缩（RoPE 100% 无损 BF16），以 ~10% 同并发延迟换 **3.12× 总容量** 与 **1.69× 峰值吞吐** |
| **低占比高冗余的压缩索引池**（如 IndexPool，Pillar C） | **强烈推荐** | **15.06×** 压缩 + 严格 1:1 对齐 256-token 前缀缓存块，32K Prefill **1.01× 反超 BF16** |

---

## 2. 三大硬件级实现方法论

### 2.1 512B 零 Padding 打包铁律（`int32[*, 128]` / `int32[*, 384]`）
- TYD 硬件 HBM 最内层维度强制对齐 **512 B**（128 个 `int32` / 256 个 `bf16`），`KVBlockZeroer` 也要求 `physical_page_bytes % 512 == 0`。
- **反面陷阱**：若存裸 `uint8[B, 256, 576]`，576 B 被 pad 到 1,024 B，浪费 43.8%；若存 96 维四行打包 `int32[N/4, 96]`，384 B 被 pad 到 512 B，浪费 25%。
- **标准解**：一切 FP8 存储一律按 **4 字节打入 `int32`**，并使最内层宽度严格等于 `128`（512 B）或其整数倍（如 96 维 Engram 用 16-Row Super-Row = 4 quads × 96w = `384 = 3 × 128` words = `1,536 B`，**0% padding**），保证源/目标/长度全链路 512B 对齐且天然匹配 128-lane VPU。

### 2.2 无原生指令的 VPU FP8 E4M3FN 三套原语设计（`hy4_fp8_e4m3_utils.hpp`）
TYD v2 的 FP32 VPU 启用了 Flush-to-Zero（FTZ，指数为 0 的输入被静默清零）。针对不同精度/吞吐需求，提供三套无分支原语：
1. **100% 比特精确反量化（`hy4_fp8_e4m3_dequant_exact`，用于敏感嵌入表）**：
   - 将 E4M3FN 7-bit `(E:4|M:3)` 左移 20 位对齐到 FP32 `bit[26:20]`；
   - 规格数（`E>=1`）加指数偏移 `+64`（`0x20000000`），非规格数（`E=0`）用 `(mag | 0x20800000) - 2^-62`，使二者指数均落在 `[62..79]` **永不触发硬件 FTZ**；
   - 最后乘预乘好的 `scale * 2^56`，对全部 254 个有限码字 100% 比特精确。
2. **极速 2-常量 4/5-指令 FTZ 字节提取（`hy4_fp8_deqt_byte_ftz<byte_idx>`，用于 KV / IndexPool / GEMM）**：
   - 循环外仅常驻 2 个掩码寄存器（`c_sign = 0x80000000`, `c_em = 0x07F00000`），直接从打包的 `int32` 中移位提取 `byte 0..3` 并拼入 FP32，乘以预乘好的 `scale * 2^120`；
   - `byte_idx=3` 仅需 **4 条 VPU 指令**，`byte_idx=0..2` 仅需 **5 条指令**；14 个极小非规格数由硬件 FTZ 自动归零，最大误差 `< 3.05e-5 × amax`（远低于 3-bit 尾数 6.25% 步长）。
3. **无分支 IEEE-754 RTNE 在线量化（`hy4_f32_to_fp8_e4m3fn`）**：
   - 饱和段钳位 `±448.0`（`0x7e/0xfe`，**永不生成 NaN `0x7f/0xff`**）；
   - 非规格段加魔数 `2^14`（`141 << 23`，其 FP32 ULP 恰好等于 `2^-9`）借硬件加法器完成精确 RTNE 舍入再减去 `141 << 23`；
   - 规格段用 `((7 - 127) << 23) + 0x7ffff + mant_odd` 一步完成偏置转换与偶舍入。
4. **Scale 比特一致原则**：若 scale 以 BF16 存储（如 Engram），量化端必须先将 scale 按 RTNE 舍入到 BF16，再用该舍入后的 `scale_bf16` 计算 `1/scale` 量化，确保量化与反量化零偏差。

### 2.3 Hybrid 单张量布局与高吞吐解包/写入技巧
- **RoPE 100% 无损保护**：在 MLA KV Cache 中，将 512 维 NoPE（FP8）+ 64 维 RoPE（无损 BF16）+ 4 个 FP32 scales 打包在同一 `int32[B, 328, 128]` 张量内（`167,936 B/block`，`2.341×`），`max_rope_err = 0.0`，64K 三针召回率 100%，且零改动兼容 vLLM 块表与 `KVBlockZeroer`。
- **8-Sublane 满载配对解包**：`m_f32_perm` 跑在 XLU（16–32 周期），在稀疏注意力中务必将两个任意活跃 4-token 组配对送入 `hy4_unpack_fp8_kv_group8` 占满全部 8 个 sublane，均摊 XLU 延迟并零 bank conflict 写出。
- **VPU 二叉树打包 + 合并 DMA**：Prefill 写入连续块时，用 `v_row_rotate(x, 0)` + 二叉树 `v_f32_sel` 在纯 VPU 内把 8 tokens 的 Scale/RoPE 直接拼成 512B 完整行，配合批量非阻塞 DMA（256 tokens 从 136 次阻塞 DMA 压至 **2 次同步**，提速 **3.64×**）。
- **IndexPool 内联 Scale 预乘 + VMEM 别名复用**：解包 IndexPool 时直接把 `scale * 2^120` 乘入 BF16 pool 消除全部 GEMM 后缩放；利用生命周期互斥，直接复用 `vmem_dots + vmem_rowdots` 作 FP8 Ping-Pong 双缓冲（零额外 VMEM）。
- **在线量化即插即用**：对于超大静态表（如 Engram），在模型加载期用设备端 VPU 核在线完成量化打包并释放原 BF16 表，无需离线维护多份权重。

---

## 3. `vllm-cl` 零侵入接入与五大必查隐蔽坑

1. **逻辑 `bf16` / 物理 `int32` 双轨分配**：保持 `kv_cache_spec.dtype = torch.bfloat16`，仅在 Worker 分配物理张量时通过 `group.backend.get_kv_cache_alloc_dtype(...)` 返回 `torch.int32`，100% 兼容上游 KV 分组与 `KVBlockZeroer`。
2. **扩容后必审核内硬编码上限（`MAX_PAGES`）**：KV 压缩 3× 后物理块数暴增（如 `1,513 → 4,721+` blocks = `>1.21M` slots），**必须立即审计所有稀疏核的 SMEM 页表上限**（将 `MAX_PAGES` 从 `512` 扩至 `1024` 覆盖 `2.09M` slots），否则高并发下静默越界崩溃！
3. **AST 纯 CPU 单测隔离与 `SlidingWindowMLASpec` 继承陷阱**：
   - `tests/test_kv_cache_capacity.py` 会直接 AST-exec `_dlc_physical_page_size_bytes`（不导入 `vllm_cl`），因此物理页估算函数必须保持内联零额外导入；
   - **`SlidingWindowMLASpec` 不继承 `MLAAttentionSpec`**，所有 `isinstance` 判断（`patch_kv_cache_utils.py` 与 `glm53_layout.py`）必须同时写 `(MLAAttentionSpec, SlidingWindowMLASpec)`！
4. **放行下游融合快速路径 & 缓存单步类型转换**：
   - 检查依赖 `kv_cache.dtype == bfloat16` 的融合路径（如 `patch_mla_attention.py` 中的 `hy4_mla_q_absorb_cat_576`），显式识别 `[B, 328, 128]` `int32` 张量，避免 42 层静默回退；
   - 在 `ForwardContext` 缓存单步 `slot_mapping.to(torch.int32)`，避免 45 层每步重复发射 `int64→int32` cast 核（省 `~3 ms/step`）。
5. **VL 3D MRoPE 路径 `int64` 位移缺失陷阱**：DLC 缺少 `custom_right_shift_tensor_int64_int64_out_int64` 核，在 PyTorch 设备端打包 FP8 索引（如 `_write_pool_fp8_rows`）做 `>> 2` / `& 3` 前**必须先 `.to(torch.int32)`**。
6. **跨模型零侵入隔离**：FP8 布局判定必须严格绑定模型几何特征（如 `head_size==576, block_size==256, tokens_per_state==1, not is_kpool_spec(spec)`），并跑通 GLM5/GLM5.3/KPool 全套纯 CPU 隔离单测（`442 passed`）。

> 完整推导、单算子微基准与 8×TYD 实测数据见：[`work-docs/hy4-flash/Hy4-flash-Mix_TYD_FP8优化专题技术报告_2026-12-29.md`](../../../hy4-flash/Hy4-flash-Mix_TYD_FP8优化专题技术报告_2026-12-29.md)。
