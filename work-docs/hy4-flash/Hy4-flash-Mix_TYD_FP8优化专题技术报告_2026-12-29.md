# Hy4-flash-Mix × Chipltech TYD v2：FP8 深度探索与生产落地技术报告

> **版本日期**：2026-12-29  
> **硬件环境**：8× Chipltech TYD v2（`DLC_TPU_VERSION=2`，64 GiB HBM/卡，双 XYS，128×128 MXU，16 MB VMEM/XYS，1 MB SMEM，32 MB CMEM）  
> **目标模型**：`/data/models/Hy4-flash-Mix`（AWQ 4-bit MoE + 42 层混合 MLA [30 SWA-512 + 12 DSA] + 12 层 IndexPool + 2 层超大 Engram 表 + 5 层 DFly-5 投机草稿）  
> **核心目标场景**：64K 输入 + 512 输出 + 95% 共享前缀缓存命中（并发 C=1–8）  
> **相关仓库与分支**：`DLC_Custom_Kernel` / `vllm-cl` / `work-docs`（`hy4-flash-release`，均基于最新 `origin/main` rebase）

---

## 1. 专题总览与 8×TYD 核心成果

在 TYD v2（无硬件原生 `cvt.f8.f32` 与 FP8 MXU 指令）上，本专题从芯片 ISA 与内存对齐约束的第一性原理出发，不受既有 FP8 路线限制，系统探索并构建了 **四条 FP8 优化支柱（Pillar A / B / C / D）**，共新写并验证 **13 个 TYD 原生 FP8 算子**（3 个共享头文件 + 13 个 `.cpp` 内核，10 个 C++ `torch.ops._C_dlc` 注册算子）。

其中 **Pillar A（FP8 Engram）、Pillar B（Hybrid FP8 MLA KV Cache）、Pillar C（Packed 4-Pool FP8 IndexPool）** 三大支柱已全部打通 8×TYD 全链路（含 FULL DLCGraph、DFly-5 投机、Prefix Cache、VL 3D MRoPE 多模态与概率采样），并通过独立环境变量按需组合开启（默认全为 `0`，零风险回退）；**Pillar D（W8A16-FP8 Dense Linear GEMM）** 在实机图捕获对决中全面超越厂商 W8A16-INT8，同时精准刻画了 TYD v2 软件反量化的 `~340 GB/s` 硬件带宽天花板（略慢于原生 BF16 `706 GB/s`），因此按工程最优决策不接入在线稠密线性层，以算子库与技术基线沉淀供下一代硬件参考。

### 1.1 8×TYD 64K + 95% 共享前缀 + 512 输出全口径实测总表

> 统一生产环境：`TP=8 EP=8`，DFly-5 同步调度 `O2`（`--no-async-scheduling`），`chunk=4096`，`gpu_memory_utilization=0.90`，`VLLM_USE_DLC_COL_MAJOR_MATMUL=1 DLC_SYN_GRAPH_CACHE=1 DLC_SYN_URING=0 DLCCL_ORDERED_BF16_ALLREDUCE=1 VLLM_DLC_MODE=legacy DLC_SYN_COPY_ASYNC=O2`。

| 配置方案（`ENGRAM / KV / INDEXPOOL`） | 模型显存 /卡 | 可用 KV 显存 /卡 | GPU KV 容量（Tokens / Blocks） | 64K 最大并发 | COLD 64K（16 out） | WARM C=1（512 out） | WARM C=2（1024 out） | WARM C=4（2048 out） | WARM C=6（3072 out） | WARM C=8（4096 out） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 P4 基线 (`0/0/0`)** | ~30.20 GiB | 26.04 GiB | 174,230 / 1,513 | **2.62×** | 27.37 s | 9.60 s (53.3 tok/s) | 11.08 s (92.4 tok/s) | 19.90 s (102.9 tok/s) | 无法同批 | 无法同批 |
| **Pillar A (`1/0/0`)** | **22.47 GiB** | **33.20 GiB** | 222,020 / 1,928 | **3.34×** (+27.5%) | **27.27 s** | 10.41 s (49.2 tok/s) | 12.80 s (80.0 tok/s) | **19.51 s (105.0 tok/s)** | — | — |
| **Pillar A+C (`1/0/1`)** | **22.47 GiB** | **33.20 GiB** | 241,251 / 2,095 | **3.62×** (+38.5%) | **27.32 s** | **10.26 s (49.9 tok/s)** | **12.55 s (81.6 tok/s)** | 20.72 s (98.8 tok/s) | — | — |
| **Pillar A+B (`1/1/0`)** | **22.46 GiB** | **33.31 GiB** | 456,592 / 3,965 | **6.86×** (2.62×) | — | — | — | — | — | — |
| **Pillar A+B+C (`1/1/1`)** | **22.47 GiB** | **33.20 GiB** | **543,650 / 4,721** | **8.17× (3.12×!)** | 32.04 s | 10.82 s (47.3 tok/s) | 12.82 s (79.9 tok/s) | 22.25 s (92.0 tok/s) | **21.48 s (143.0 tok/s)** | **23.54 s (174.0 tok/s)** |

> **关键结论一目了然**：
> 1. **容量与并发突破（3.12×）**：Pillar A+B+C 将单卡模型权重降低 **7.73 GiB（整机省 61.8 GiB）**，并将每逻辑块 KV 占用从 **17.625 MiB 压缩至 7.201 MiB**，GPU KV Cache 容量从 `174K` 暴增至 **`543,650 tokens`（64K 并发 `2.62× → 8.17×`）**，首次实现 8 卡同批运行 **8 路 64K 并发零排队（`174.02 tok/s`，较 BF16 C=4 峰值提升 1.69×）**！
> 2. **极致性价比甜点（Pillar A / A+C）**：开启 `DLC_HY4_FP8_ENGRAM=1` 即白赚 `+7.16 GiB/卡` KV 显存且 C=4 反超 BF16（`105.0 tok/s`）；叠加 `DLC_HY4_FP8_INDEXPOOL=1` 进一步将 IndexPool 压缩 **15.06×**（并发升至 `3.62×`），消除 BF16 256-row IndexPool 在非 1024-token 边界下的跨请求前缀块覆盖隐患，且 `WARM C=1/C=2` 均快于单独 Pillar A！
> 3. **精度零掉点**：Pillar A+B+C 在 61K 上下文 10%/50%/90% 三深度插针评测中实现 **3/3（100% 逐字召回）**，4 路多样化生成前 120 字符与 BF16 **100% 逐字一致**，DFly-5 投机接受率维持基线水平（`0.33–0.39`）。

---

## 2. TYD v2 硬件特征与 FP8 第一性原理设计

### 2.1 TYD v2 上做 FP8 的三大硬件铁律

1. **512B 内层维度对齐陷阱（零 Padding 打包铁律）**  
   TYD 硬件 DMA / 内存分配器强制将张量最内层维度向上对齐至 **512 字节**（BF16 对齐 256 元素，FP32/INT32 对齐 128 元素，UINT8 对齐 512 元素）。  
   - 若直接存储裸 FP8 张量（如 `[B, 256, 576]` uint8），内层 576 会被 pad 到 1024 字节，反而失去压缩比！  
   - **正确做法**：所有 FP8 存储一律按 **4 字节打成 `int32`、内层固定 `128` 个 `int32`（严格 512 字节，0% padding）**，彻底消除对齐浪费，同时天然兼容 TYD 的 128-lane VPU 向量读写和 `KVBlockZeroer`（要求 `physical_page_bytes % 512 == 0`）。

2. **无原生 FP8 指令下的 5-op FTZ 软件反量化原语（`hy4_fp8_e4m3_utils.hpp`）**  
   TYD v2 没有硬件 `cvt.f8.f32`，常规按 IEEE E4M3FN 分支处理 subnormal 的软件反量化需要 14–18 条 VPU 指令，代价过高。我们构造了 **2 常量 5 指令 Flush-to-Zero（FTZ）原语** `hy4_fp8_deqt_byte_ftz<BYTE_IDX>`：
   - 利用 E4M3FN（bias=7, 4 指数位 + 3 尾数位）与 FP32（bias=127, 8 指数位 + 23 尾数位）的位布局同构性：将 8-bit 字节 `b` 的符号位直接移到 bit 31，将低 7 位 `exp|mant` 左移 20 位拼出未加偏置的 FP32 位模式（指数落在 `[0..15]`，对应真实值缩小了 $2^{120}$ 倍；subnormal 字节 `exp=0` 在 FP32 中为非规格数被硬件 FTZ 清零，绝对误差 $< 2^{-6} \times \text{scale} \approx 3.5 \times 10^{-5} \cdot \max|x|$，远小于 3-bit 尾数 6.25% 的步长！）。
   - 随后只需在 `scale` 上**预乘一次常量 `HY4_FP8_SCALE_FTZ_MUL = 2^120`（`0x7B800000`）**，再用单条 `v_f32_mul_b(raw_fp32, pre_scaled_sc)` 一次完成去偏置 + 缩放！
   - 对于连续 4 字节打包在 `int32` 里的 4 个元素（或 4 个通道组），每个元素仅需 `shift + and(sign) + and(em) + or + f32_mul` 共 **5 条纯 VPU 指令**（`BYTE_IDX=3` 更仅需 **4 条指令**），1024 个 lane（8 sublane × 128 lane）全满载并行！

3. **实测 TYD v2 硬件瓶颈天花板与编译器陷阱**  
   - **W8A16-FP8 `push_gsnf` 反量化屋顶**：无零分支 4-op FTZ 反量化在 TYD v2 上的实测有效读取带宽上限约为 **`~340 GB/s`**，虽然已超越厂商 W8A16-INT8（`~333 GB/s`），但仍低于硬件原生单指令 `unpack_16b` BF16 路径（**`706 GB/s`**）。因此，**凡是 HBM 体积占比极小但每步高频全量乘加的稠密线性层（Pillar D），在 TYD v2 上不宜做 W8A16-FP8；凡是 HBM 占用极大（多 GiB 级）或稀疏/按需访存的嵌入表与 KV/IndexPool 缓存（Pillar A/B/C），FP8 带来巨大显存与并发红利！**
   - **`m_f32_perm` XLU 延迟**：`m_f32_perm` 运行在 XLU 单元（约 16–32 周期），因此 FP8 KV 注意力必须通过 **8-sublane 批量解包**（一次处理 8 token）均摊 scale 查表与 RoPE 解包开销。
   - **ISA / LLVM 踩坑记录**：
     - `v_row_rotate(x, 0)` 方向为 `sublane s+1 → s`（`dst[0] = src[1]`），`v_row_rotate(x, 1)` 相反（`dst[0] = src[7]`）；
     - 避免在核函数内使用 64-bit 位移掩码（会触发未定义符号 `__ashldi3`/`__lshrdi3`），改用双 `uint32`（`lo/hi`）；
     - 避免在核函数内声明栈数组或捕获型 lambda 访问局部数组（会触发 LLVM 后端 `eliminateFrameIndex` 断言），改用 SMEM 缓冲区与 `static inline` 辅助函数。

---

## 3. 四大 FP8 优化支柱架构与 V1→V2 演进

### 3.1 Pillar A：Quad-Packed FP8 E4M3FN Engram 嵌入表（`DLC_HY4_FP8_ENGRAM=1`）

- **问题**：Hy4-flash-Mix 含有 2 层超大 Engram 表（每层每卡约 2062 万行 × 256 BF16），BF16 加载后单卡独占 **15.5 GiB**（整机 124 GiB），严重挤压 KV Cache 显存。
- **零 Padding 四行打包布局**：
  - 将每 4 行 Engram 向量（每行 128 维，分 2 个 128-dim head）按字节打入同一 `int32[ceil(N/4), 128]` 表 + `fp32[ceil(N/4), 4]` per-row scales；
  - 单卡每表从 `~3.88 GiB` 降至 **`1.84 GiB table + 0.038 GiB scales`**（含 2 层多头分片总计从 **~30.2 GiB 降至 22.47 GiB/卡，直省 7.75 GiB/卡 / 62 GiB 整机**！）。
- **算子实现与工程要点**：
  - `dlc_kernels/vllm/hy4_engram_quant_pack_fp8.cpp`：模型加载期设备端 VPU 在线量化打包（无需离线重新转换权重文件，原 BF16 safetensors 即插即用！），加载耗时几乎无增加（`~129s`）；
  - `dlc_kernels/vllm/hy4_engram_lookup_norm_fp8.cpp`：融合查表 + 5-op FTZ 反量化 + RMSNorm，彻底替代原 BF16 查表核；
  - `vllm_cl/patch/models/patch_hy_v4_flash.py`：运行时量化后的 `FlashEmbedding` 保持 `self.fp8 = False` 以通过模型自身 `verify_loaded_parts` 校验，改用 `_dlc_fp8_packed = True` + `_dlc_fp8_scales` buffer + `tables()` 覆写驱动运行时分发。

### 3.2 Pillar B：单张量 Hybrid FP8 MLA KV Cache（`DLC_HY4_FP8_KV=1`）

- **单张量 Hybrid 零 Padding 物理布局（`int32[num_blocks, 328, 128]`）**：
  - `block_size = 256 tokens`，每行严格 `128 int32 = 512 B`（0% padding），**单块仅占 `167,936 B`（`656 B/token`）**，对比 BF16 实际物理对齐块 `256 × 768 × 2 = 393,216 B`（`1,536 B/token`）压缩 **`2.341×`**！
  - **Rows `0..255`**：256 个 token 的 512 维 NoPE 潜向量 → 每 token 4 组 × 128 维 FP8 E4M3FN，4 组字节打包进 `128` 个 `int32`（1 行 = 1 token）；
  - **Rows `256..319`（64 行）**：256 个 token 的 **64 维无损 BF16 RoPE**（4 token 拼成 1 行 `128 int32`），彻底杜绝 RoPE 位置编码量化误差（实测 `max_rope_err = 0.000000`！）；
  - **Rows `320..327`（8 行）**：256 个 token × 4 组 FP32 sub-block scales（32 token 拼成 1 行 `128 int32`）。
- **全套 5 个原生 FP8 KV 算子与 V1→V2 优化**：
  1. `kvcache/hy4_concat_and_cache_mla_fp8.cpp`：V2 新增连续块 VPU 批量 RoPE/Scale 打包 + 合并 DMA 快速路径（SIM 周期 `339K → 72K`，`dlc:0` T=4092 Prefill 写入从 `78.06 ms → 21.46 ms` 提速 **3.64×**；Decode `T=6/24` 反超 BF16 **1.12×–1.31×**！）。同时在 `sparse_mla.py` 中增加了单步 `slot_mapping_i32` 复用缓存，每步省去 45 次冗余 `int64→int32` cast 核调用（`~3 ms/step`）。
  2. `attention/hy4_fp8_kv_block_utils.hpp`：提供 8-sublane 满载 `hy4_unpack_fp8_kv_group8`、`hy4_unpack_fp8_kv_group4`、`hy4_unpack_fp8_kv_block_to_bf16` 与单 token 解包原语。
  3. `attention/swa_attntion/hy4_swa_prefill_fp8_576.cpp`：30 层 SWA 统一覆盖 Decode / Prefill / Mixed 批与 FULL DLCGraph（绝不回退 BF16）。
  4. `attention/sparse_attention/hy4_dsa_verify_splitkv_fp8_576.cpp` & `hy4_dsa_bitmap_union_fp8_576.cpp`：12 层 DSA Verify（双 XYS Split-KV，C=1 达 **1.19×** 反超 BF16！）与多查询位图去重 Prefill/Verify；将 `MAX_PAGES` 从 `512` 扩展至 **`1024`**（覆盖至 **2,097,152 物理 KV slots**，适配 Pillar A+B+C 超 120 万槽位的高容量！）。
  5. `attention/sparse_attention/hy4_dsa_shared_kv_q6_fp8_576.cpp`：DFly 5 层草稿 `W=6` 共享 KV 注意力，V2 引入 RoPE/Scale 连续行合并 DMA + 8-token 批量 FTZ 解包。
- **`vllm-cl` 无侵入接入要点**：
  - 保持 `kv_cache_spec.dtype = torch.bfloat16`，通过 `group.backend.get_kv_cache_alloc_dtype(...)` 返回 `torch.int32`，100% 兼容上游 KV 分组和 `KVBlockZeroer`；
  - 同步放行 `patch_mla_attention.py` 中的 `hy4_mla_q_absorb_cat_576` 快速路径（识别 `[B, 328, 128]` int32 张量），避免 42 层融合 Q-absorb 静默回退；
  - 统一通过 `vllm_cl/hy4_fp8_cache_layout.py` 与零额外导入的 `_dlc_physical_page_size_bytes` 保证 EngineCore / Worker / 纯 CPU AST 单测 100% 一致，且 **对 GLM5 / GLM5.3（`head_size=512` / `glm5_kpool`）完全隔离**。

### 3.3 Pillar C：Packed 4-Pool FP8 IndexPool（`DLC_HY4_FP8_INDEXPOOL=1`）

- **关键几何发现（15.06× HBM 压缩 + 修复前缀缓存对齐隐患！）**：
  - 审查 `DLCIndexPoolCache.get_kv_cache_spec` 时发现：vLLM 块管理器按 `block_size = 256 tokens`（`tokens_per_state = 4`，即 **每块仅需 64 个 pool**）为 IndexPool 分配 `block_table`；但原 BF16 路径继承了 `DeepseekV32IndexerBackend.get_kv_cache_shape` 返回 `(num_blocks, 256, 128)`（物理对齐 `256 × 256 × 2 = 131,072 B/block`），不仅浪费 75% 的块行，且当多个请求在非 1024-token 边界分叉共享前缀块时存在写回覆盖同一物理块的风险！
  - **Pillar C 布局 `int32[num_blocks, 17, 128]`（严格 1:1 对齐 `PPB = 64 pools = 256 tokens/block`）**：
    - **Rows `0..15`（16 行）**：64 个 pool 按 4 pool/行打入 `128` 个 `int32`（每行 512 B，0% padding）；
    - **Row `16`（1 行）**：64 个 FP32 per-pool scale（前 64 words）+ 64 个零填充 word；
    - 单块占用从 **`131,072 B` 骤降至 `8,704 B`**（**15.06× 压缩！**12 层 IndexPool 每块从 `1.50 MiB` 降至 `0.10 MiB`），且与 vLLM Prefix Cache 256-token 哈希块严格 1:1 隔离！
- **算子实现与 V1→V2 调优**：
  - `dlc_kernels/vllm/hy4_indexpool_update_fp8.cpp`：V2 采用 VPU 向量化 FP8 量化（较 V1 标量循环提速 **1.85×**，`dlc:0` Prefill `82.57 ms → 45.72 ms`，逼近 BF16 `41.83 ms`）；
  - `dlc_kernels/vllm/hy4_indexpool_select_topk_v2_fp8.cpp`：V2 引入 **scale 内联预乘（零 GEMM 后缩放）+ 乒乓双缓冲 DMA/解包重叠**（复用 `vmem_dots`，Prefill 零额外 VMEM），在 **32K Prefill 上实现 `15.52 ms vs BF16 15.67 ms`（1.01× 反超 BF16！）**，64K Top-512 召回率相对 unpacked FP8 达 **100.00%**、相对 BF16 达 **99.22% avg**；
  - `compressed_indexer.py`：为 VL 多模态 3D MRoPE 路径（`is_3d == True`）实现比特对齐的设备端向量化写入 `_write_pool_fp8_rows`，确保图片/视频推理同样无缝支持 FP8 IndexPool。

### 3.4 Pillar D：W8A16-FP8 Dense Linear GEMM 硬件屋顶实证（研究沉淀，不上线）

我们实现了零分支 4-op FTZ `push_gsnf` W8A16-FP8 矩阵乘模板（`dlc_kernels/quantization/hy4_mm_w8a16_fp8.hpp` + `hy4_w8a16_fp8_gemm_ah{8,16,24,32}.cpp`，注册为 `torch.ops._C_dlc.hy4_w8a16_fp8_gemm`，SIM 全档位 `rel_l2 = 0.000000–0.000058`），并在 `dlc:0` 上与 **原生 BF16 Col-Major** 及 **厂商 W8A16-INT8** 进行了 `DLCGraph` 内 50 次迭代全形状实机对决：

| 场景 / 算子（Hy4-flash TP=8 实测权重） | 原生 BF16 Col-Major | **自研 W8A16-FP8（4-op FTZ）** | 厂商 W8A16-INT8 | 对比结论 |
|---|---:|---:|---:|---|
| 全模型稠密线性层加权（Decode `M=6`） | **5.42 ms** | 5.89 ms（`0.92×` vs BF16） | 5.93 ms | **自研 FP8 胜过厂商 INT8**，受限于软件反量化 |
| 全模型稠密线性层加权（Decode `M=12`） | **5.43 ms** | 5.84 ms（`0.93×` vs BF16） | 6.02 ms | **自研 FP8 胜过厂商 INT8** |
| 全模型稠密线性层加权（Decode `M=24`） | **5.48 ms** | 5.91 ms（`0.93×` vs BF16） | 6.00 ms | **自研 FP8 胜过厂商 INT8** |
| `lm_head (3072 → 16512)` | **143.8 us（706 GB/s）** | 148.1 us（**342 GB/s**） | 152.2 us（333 GB/s） | 精准定位 TYD v2 软件反量化屋顶 **`~340 GB/s`** |

- **工程决策**：由于 Hy4-flash-Mix 主体权重已是 W4A16 AWQ，剩余 BF16 稠密线性层单卡仅占 ~2.5 GiB（转 FP8 仅省 `~1.25 GiB/卡`），但在 TYD v2 上因缺少硬件 FP8 解包指令反而带来 `-7%` 负收益。因此 **明确不将 Pillar D 接入在线推理**，保留算子实现与实测屋顶结论作为后续支持硬件 FP8 的 TYD 下一代芯片参考。

---

## 4. 精度红线与全量回归门禁验收

### 4.1 8×TYD 实机精度红线验证（BF16 基线 vs Pillar A+B+C 全开）

| 评测维度 | BF16 基线 (`0/0/0`) | Pillar A+B+C (`1/1/1`) | 验收结论 |
|---|---|---|---|
| **64K 三针大海捞针（61,094 tok，10% / 50% / 90% 深度）** | `3/3`（`KESTREL-4829-ZULU` / `COBALT-7391-OMEGA` / `SAPPHIRE-6154-DELTA`） | **`3/3`（100% 精确逐字召回）** | **PASS** |
| **4 路多样化生成（数学/代码/架构/JSON，greedy）** | 4/4 基线输出 | **前 120 字符 4/4 100% 逐字一致** | **PASS** |
| **DFly-5 投机接受率（64K / 多样化生成）** | `0.3395`（`mean=1.70`，`pos0=0.6513`） | `0.3299`（多样性，`pos0=0.6606`）/ `0.3511`（64K C=1–4）/ `0.3898`（64K C=6–8） | **PASS** |
| **全套 13 个 FP8 算子 SIM 校验（`DLC_SYN_USE_SIM=1`）** | — | 0 Warning / 0 Error；`max_rope_err=0.0`，注意力 `rel_l2 ≤ 1.6e-4`，IndexPool 召回 `100.0%` | **PASS** |

### 4.2 全量功能回归门禁

- **Gate 1 — VL 多模态（图+视频 3D MRoPE）+ 概率采样 + DFly FULL 图**（`smoke_dfly_vl_prob.py`，`1/1/1`）：**PASS**（`SMOKE_DFLY_VL_PROB_PASSED`，图像 + 6 帧视频 3D MRoPE + 概率采样 + DFly FULL 图全量通过）。
- **Gate 2 — 非投机 FULL 图 + 前缀命中 + 混合长短批**（`smoke_graph.py`，`1/1/1`）：**PASS**（非投机 FULL 图、前缀复用与混合长短批校验全部通过）。
- **Gate 3 — 长上下文分块 Prefill（4K/8K/16K/32K，非 256 对齐 chunk）**（`smoke_longctx.py`，`1/1/1`）：**PASS**（`4096/8192/16384/32768`、`--max-num-batched-tokens 1024` 分块 Prefill 全量通过）。
- **Gate 4 — 默认关闭回退（`0/0/0` BF16 零回归）**（`smoke_graph.py`，`0/0/0`）：**PASS**（默认 3 个开关全关，原 BF16 路径零回归）。
- **Gate 5 — 跨模型隔离与纯 CPU 单元测试**（`test_hy4_fp8_cache_layout.py` + `test_glm5_*` / `test_kpool_*` / `test_group_owned_zeroing.py` / `test_mla_indexer_graph_buffer.py`）：**PASS（442 passed, 0 failed）**，GLM5/GLM5.3 完全零侵入。

---

## 5. 生产部署推荐档位与回退开关

所有 FP8 优化均通过独立环境变量控制（**默认全部为 `0`**，未显式开启时行为与原 BF16 完全一致）：

| 环境变量 | 默认值 | 作用与收益 |
|---|---:|---|
| `DLC_HY4_FP8_ENGRAM` | `0` | **[Pillar A]** 开启 Quad-Packed FP8 Engram 表（`-7.73 GiB/卡` 模型显存，`+27.5%` KV 显存，C=4 吞吐反超 BF16） |
| `DLC_HY4_FP8_INDEXPOOL` | `0` | **[Pillar C]** 开启 Packed 4-Pool FP8 IndexPool（15.06× 索引压缩，1:1 对齐 256-token 前缀块，消除前缀覆盖隐患） |
| `DLC_HY4_FP8_KV` | `0` | **[Pillar B]** 开启单张量 Hybrid FP8 MLA KV Cache（2.341× KV 压缩，RoPE 100% 无损；叠加 A+C 达 3.12× 总容量） |

### 推荐生产组合选型

1. **低延迟 / 中小并发首选（`C=1–4`）**：`DLC_HY4_FP8_ENGRAM=1 DLC_HY4_FP8_INDEXPOOL=1`（Pillar A+C）  
   - 零 KV 解压开销（COLD 64K `27.32s`，WARM C=1 `49.9 tok/s`，C=4 `98.8 tok/s`），KV 容量提升 **+38.5%**（64K 并发 `3.62×`），且 IndexPool 严格 256-token 前缀安全。
2. **极限吞吐 / 超长上下文高并发首选（`C=4–8` 或 128K+ 长文）**：`DLC_HY4_FP8_ENGRAM=1 DLC_HY4_FP8_KV=1 DLC_HY4_FP8_INDEXPOOL=1`（Pillar A+B+C）  
   - GPU KV 容量暴增 **3.12×**（**`543,650 tokens / 4,721 blocks`**，64K 并发 **`8.17×`**），8 路 64K 同批零排队达 **`174.02 tok/s`**，64K 三针召回 100%。
3. **极简保守档（仅省模型显存）**：`DLC_HY4_FP8_ENGRAM=1`（Pillar A）  
   - 仅量化 Engram 嵌入表，KV 与 IndexPool 保持原 BF16，C=4 达 **`105.0 tok/s`**（快于全 BF16）。

---

## 7. 交付分支与提交记录

- **`DLC_Custom_Kernel`**（`hy4-flash-release`）：`545b339ec`（已 rebase 至 `origin/main` `c708d2477`，新增 16 个 Hy4 FP8 核与公共头文件，共 13 个设备端 FP8 算子）
- **`vllm-cl`**（`hy4-flash-release`）：`8b08e454`（已 rebase 至 `origin/main` `c3964dbd`，完成 C++ 算子注册、Pillar A/B/C 运行时接入、单张量布局与单元测试）
