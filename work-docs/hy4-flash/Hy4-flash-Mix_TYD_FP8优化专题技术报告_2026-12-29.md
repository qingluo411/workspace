# Hy4-flash-Mix × Chipltech TYD v2：FP8 深度探索、算子实现与生产落地技术报告

> **版本日期**：2026-12-29  
> **硬件环境**：8× Chipltech TYD v2（`DLC_TPU_VERSION=2`，64 GiB HBM/卡，双 XYS，128×128 MXU，16 MB VMEM/XYS，1 MB SMEM，32 MB CMEM，512B 内层内存对齐）  
> **目标模型**：`/data/models/Hy4-flash-Mix`（42 层混合 MLA [30 SWA-512 + 12 DSA] + 12 层 IndexPool + 512 专家 W4A16 AWQ MoE + 2 层超大 Engram 表 + 5 层 DFly-5 投机草稿）  
> **核心目标场景**：64K 输入 + 512 输出 + 95% 共享前缀缓存命中（并发 C=1–8）  
> **交付仓库与分支**：`DLC_Custom_Kernel`（`hy4-flash-release` @ `e3d200705`）、`vllm-cl`（`hy4-flash-release` @ `8b08e454`）、`work-docs`（`main`）

---

## 1. 专题总览、8×TYD 核心成果与速度/容量权衡全景

### 1.1 为什么在 TYD v2 上开展非对称 FP8 探索？

在 `Hy4-flash-Mix` 的 8×TYD P0–P4 优化完成后，BF16 路径的推理性能已经逼近芯片算力与通信带宽边界（COLD 64K `27.37s`、WARM C=1 `53.3 tok/s`、C=4 `102.9 tok/s`），但单机 64K 并发容量被两大显存大户牢牢锁死在 **`2.62×`（174,230 KV tokens）**：

1. **超大 Engram 嵌入表**：2 层 Engram 表单卡独占 `~15.5 GiB`（整机 124 GiB），使总模型显存高达 `~30.20 GiB/卡`，挤占了近一半可用 KV 空间；
2. **高对齐开销的 MLA KV Cache 与 IndexPool**：
   - 42 层 MLA KV Cache 逻辑头维 `576`，在 TYD 512B 物理对齐约束下被 pad 至 `768`（BF16 每块 `256 × 768 × 2 = 393,216 B`，`1,536 B/token`），42 层每逻辑块耗费 `15.75 MiB`；
   - 12 层 IndexPool 继承了 `256`-row 历史布局（`256 × 256 × 2 = 131,072 B/block`），实际上每 256-token 逻辑块（`ratio=4`）仅需 `64` 个 pool，浪费 75% 空间且在非 1024-token 前缀分叉边界存在跨请求覆盖隐患。

针对 TYD v2 **没有硬件原生 FP8 转换指令（`cvt.f8.f32`）和 FP8 MXU** 的芯片现状，本专题不受常规 FP8 路线限制，从芯片 ISA 与内存对齐第一性原理出发，系统设计并落地了 **四条 FP8 优化支柱（Pillar A / B / C / D）**，共新增 **16 个设备端源码文件（3 个共享头文件 + 13 个 FP8 算子核，对应 10 个 C++ `torch.ops._C_dlc` 注册算子）**：

- **Pillar A（`DLC_HY4_FP8_ENGRAM=1`）**：16-Row Super-Row 零 Padding FP8 Engram 嵌入表 + 加载期在线量化 + 100% 比特精确 VPU 查表融合 RMSNorm（**生产上线**）；
- **Pillar B（`DLC_HY4_FP8_KV=1`）**：单张量 Hybrid FP8 MLA KV Cache（512 维 NoPE FP8 + 64 维无损 BF16 RoPE + 4 FP32 scales，`2.341×` 压缩）及全套写入/SWA/DSA/DFly 5 核（**生产上线**）；
- **Pillar C（`DLC_HY4_FP8_INDEXPOOL=1`）**：Packed 4-Pool FP8 IndexPool（`15.06×` 压缩 + 1:1 对齐 256-token 前缀缓存块，消除前缀覆盖隐患，兼容 VL 3D MRoPE）（**生产上线**）；
- **Pillar D（W8A16-FP8 Dense Linear GEMM）**：零 qzero 4-op FTZ `push_gsnf` 融合 GEMM（`ah=8/16/24/32`），全面胜过厂商 W8A16-INT8 但精准定位了 TYD v2 软件反量化的 `~340 GB/s` 屋顶（低于 BF16 `706 GB/s`），因此**按工程最优决策不上线**，完整沉淀为下一代带硬件 FP8 芯片的参考基线。

### 1.2 8×TYD 64K + 95% 共享前缀 + 512 输出全口径实测总表

> 统一生产环境：`TP=8 EP=8`，DFly-5 同步调度 `O2`（`--no-async-scheduling`），`chunk=4096`，`gpu_memory_utilization=0.90`，`VLLM_USE_DLC_COL_MAJOR_MATMUL=1 DLC_SYN_GRAPH_CACHE=1 DLC_SYN_URING=0 DLCCL_ORDERED_BF16_ALLREDUCE=1 VLLM_DLC_MODE=legacy DLC_SYN_COPY_ASYNC=O2`。

| 配置方案（`ENGRAM / KV / INDEXPOOL`） | 模型显存 /卡 | 可用 KV 显存 /卡 | GPU KV 容量（Tokens / Blocks） | 64K 最大并发 | COLD 64K（16 out） | WARM C=1（512 out） | WARM C=2（1024 out） | WARM C=4（2048 out） | WARM C=6（3072 out） | WARM C=8（4096 out） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 P4 基线 (`0/0/0`)** | ~30.20 GiB | 26.04 GiB | 174,230 / 1,513 | **2.62×** | 27.37 s | **9.60 s (53.3)** | **11.08 s (92.4)** | 19.90 s (102.9) | 无法同批 | 无法同批 |
| **Pillar A (`1/0/0`)** | **22.47 GiB** | **33.20 GiB** | 222,020 / 1,928 | **3.34×** (+27.5%) | **27.27 s** | 10.41 s (49.2) | 12.80 s (80.0) | **19.51 s (105.0)** | — | — |
| **Pillar A+C (`1/0/1`)** | **22.47 GiB** | **33.20 GiB** | 241,251 / 2,095 | **3.62×** (+38.5%) | **27.32 s** | 10.26 s (49.9) | 12.55 s (81.6) | 20.72 s (98.8) | — | — |
| **Pillar A+B (`1/1/0`)** | **22.46 GiB** | **33.31 GiB** | 456,592 / 3,965 | **6.86×** (2.62×) | — | — | — | — | — | — |
| **Pillar A+B+C (`1/1/1`)** | **22.47 GiB** | **33.20 GiB** | **543,650 / 4,721** | **8.17× (3.12×!)** | 32.04 s | 10.82 s (47.3) | 12.82 s (79.9) | 22.25 s (92.0) | **21.48 s (143.0)** | **23.54 s (174.0)** |

### 1.3 每逻辑块显存账本（BF16 vs FP8 A+B+C）

| 缓存组成（每逻辑块 = 256 tokens） | BF16 物理占用 | FP8 A+B+C 物理占用 | 压缩比 |
|---|---:|---:|---:|
| 30 层 SWA MLA KV Cache | `30 × 393,216 B = 11.250 MiB` | `30 × 167,936 B = 4.805 MiB` | **2.341×** |
| 12 层 DSA MLA KV Cache | `12 × 393,216 B = 4.500 MiB` | `12 × 167,936 B = 1.922 MiB` | **2.341×** |
| 12 层 IndexPool Cache | `12 × 131,072 B = 1.500 MiB` | `12 × 8,704 B = 0.100 MiB` | **15.059×** |
| 12 层 Tail Ring Cache（BF16 保留） | `12 × 32,768 B = 0.375 MiB` | `12 × 32,768 B = 0.375 MiB` | `1.000×` |
| **单逻辑块合计** | **17.625 MiB** | **7.201 MiB** | **2.448×** |
| **叠加 Pillar A 释放 +7.16 GiB KV 预算** | `26.04 GiB → 1,513 blk` | `33.20 GiB → 4,721 blk` | **3.120× 总容量** |

### 1.4 速度与容量权衡的诚实结论（供生产选型）

- **同并发低批量（C=1–2）**：由于 TYD v2 无原生硬件 FP8 指令，软件 VPU 反量化带来约 `-6% ~ -13%` 延迟开销，**纯 BF16 仍是同并发单速最快方案**（C=1 `53.3 tok/s`、C=2 `92.4 tok/s`）。
- **中等并发与前缀安全甜点（C=1–4）**：**Pillar A / A+C** 在 COLD Prefill 上实现**零降速（`27.3s`）**，白赚 `+27.5% ~ +38.5%` KV 显存；其中 `Pillar A` 在 C=4 达 **`105.0 tok/s`（反超 BF16 +2.0%）**，`Pillar A+C` 进一步彻底修复 IndexPool 前缀块覆盖隐患。
- **高并发与超长上下文峰值吞吐（C=4–8+ / 128K）**：**Pillar A+B+C 全开**以约 `10%` 单路延迟换取 **`3.12×` 总 KV 容量**，首次解锁 8 路 64K 并发零排队运行，整机峰值吞吐从 BF16 C=4 的 `102.9 tok/s` 飙升至 **`174.02 tok/s（+69.1%，1.69×）`**！

---

## 2. TYD v2 硬件特征与 FP8 第一性原理（位级推导与数学证明）

### 2.1 512B 内层对齐陷阱与「零 Padding `int32[*, 128]` 打包」铁律

TYD 硬件的 HBM 张量最内层维度受 512B（`128` 个 `int32` / `256` 个 `bf16`）对齐约束，且 VPU 天然是 **8 sublane × 128 lane = 1,024-wide** 架构，vLLM 的 `KVBlockZeroer` 也要求每个物理页字节数为 `512 B` 整数倍。

如果按常规 GPU 思路直接存储裸 `uint8/fp8` 张量：
- MLA KV `[B, 256, 576]` `uint8`：每行 576 B 被 pad 到 1,024 B，浪费 43.8%，实际压缩比退化到不足 `1.5×`；
- Engram 表 `[N_rows/4, 96]` `int32`：每行 384 B 被 pad 到 512 B，浪费 25%。

**我们的第一性原理设计铁律**：**一切 FP8 物理存储一律以 `int32` 为载体、按 4 字节打包、且最内层维度严格固定为 `128` 个 `int32`（512 B）或 `384 = 3 × 128` 个 `int32`（1,536 B），实现 0.0% 内部 padding**。这样不仅拿满理论压缩比，而且让每一次 HBM↔VMEM DMA 的源地址、目标地址与长度都天然 512B 对齐，同时直接匹配 128-lane VPU 单周期满载读写。

### 2.2 FP8 E4M3FN 格式与三套无原生指令 VPU 原语（`hy4_fp8_e4m3_utils.hpp`）

**FP8 E4M3FN 位格式**（1 符号位 `S` | 4 指数位 `E`, `bias=7` | 3 尾数位 `M`，无 ±Inf）：
- **规格数**（`E ∈ [1..15]`，排除 `0x7f/0xff`）：$(-1)^S \cdot (1 + M/8) \cdot 2^{E - 7}$，范围 $\pm[2^{-6}, 448.0]$（最大值码字 `0x7e` / `0xfe`）；
- **非规格数**（`E = 0, M ∈ [1..7]`）：$(-1)^S \cdot M \cdot 2^{-9}$，范围 $\pm[2^{-9}, 7 \cdot 2^{-9}]$；
- **零值**：`+0.0 (0x00)` / `-0.0 (0x80)`；**NaN**：`0x7f / 0xff`（本库量化永不输出 NaN）。

TYD v2 既没有 `cvt.f8.f32` 指令，又在 FP32 VPU 上开启了 **Flush-to-Zero（FTZ）**（凡 FP32 指数为 0 的输入都会在浮点算术前静默归零）。为此，我们在 `dlc_kernels/vllm/hy4_fp8_e4m3_utils.hpp` 中构建了三套针对不同场景的纯 VPU 位运算原语：

#### 原语 1：100% 比特精确反量化 `hy4_fp8_e4m3_dequant_exact`（用于 Pillar A Engram）

- **问题**：若直接把 7-bit `(E|M)` 左移 20 位拼成 FP32，非规格数 `E=0` 的 FP32 指数也是 0，会被 TYD 硬件 FTZ 清零。
- **核心解法（指数 `+64` 平移避开 FTZ）**：
  1. 提取符号位 `sign32 = (raw_u8 & 0x80) << 24`，提取幅度位 `mag = (raw_u8 & 0x7f) << 20`（此时 `E:4|M:3` 精确对齐 FP32 的 `bit[26:20]`）；
  2. **规格数路径**（`E >= 1`，即 `mag >= 0x00800000`）：执行整数加 `mag + 0x20000000`（指数 `+64`），构造出 FP32 指数为 `E + 64 ∈ [65..79]` 的正常浮点数：
     $$(1 + M/8) \cdot 2^{(E + 64) - 127} = 2^{-56} \cdot \left[(1 + M/8) \cdot 2^{E - 7}\right]$$
  3. **非规格数/零路径**（`E = 0`，即 `mag < 0x00800000`）：利用 `mag | 0x20800000` 构造指数为 `65` 的正常 FP32 数 $(1 + M/8) \cdot 2^{-62}$，减去常量 `f_bias65 = 2^-62`（`0x20800000`）得：
     $$(M/8) \cdot 2^{-62} = M \cdot 2^{-65} = 2^{-56} \cdot (M \cdot 2^{-9})$$
     由于 `exp = 65` 远离 0，**全程绝不触发 FTZ**！
  4. 无分支选择 `v_f32_sel(mag < 0x00800000, f_norm, f_sub)` 并拼回 `sign32`，最后乘以调用方预乘好的 `scale_x2p56 = true_scale * 2^56`（`HY4_FP8_SCALE_EXACT_MUL`），**对全部 254 个有限 FP8 码字 100% 比特精确**，合法 `true_scale` 范围覆盖 $[2^{-182}, 2^{71}]$。

#### 原语 2：极速 2-常量 4/5-指令 FTZ 反量化 `hy4_fp8_deqt_byte_ftz<byte_idx>`（用于 Pillar B / C / D）

在 KV Cache、IndexPool 与 GEMM 中，组内最大非规格数仅 $7 \cdot 2^{-9} / 448 \approx 3.05 \times 10^{-5}$ 倍于组最大值（远低于 3-bit 尾数 `6.25%` 步长），因此直接拥抱硬件 FTZ 可把反量化指令数压至极限：

```cpp
// 循环外仅常驻 2 个掩码常量：c_sign = 0x80000000, c_em = 0x07F00000
// 调用方仅在 scale 标量/行级别预乘一次 2^120 (0x7B800000)：sc_2p120 = true_scale * 2^120
// 位移映射表（直接从打包的 int32 字提取第 byte_idx 字节并一步对齐到 FP32）：
//   byte_idx == 3 (bit 31:24): s = w & c_sign;            em = (w >> 4)  & c_em;  // 仅 4 条 VPU 指令！
//   byte_idx == 2 (bit 23:16): s = (w << 8)  & c_sign;    em = (w << 4)  & c_em;  // 5 条 VPU 指令
//   byte_idx == 1 (bit 15:8) : s = (w << 16) & c_sign;    em = (w << 12) & c_em;  // 5 条 VPU 指令
//   byte_idx == 0 (bit 7:0)  : s = (w << 24) & c_sign;    em = (w << 20) & c_em;  // 5 条 VPU 指令
//   return as_float(s | em) * sc_2p120;
```

- 对所有规格数与 `±0.0`：`as_float(s | em)` 指数为 `E`（等价真实值缩小 $2^{127-7} = 2^{120}$ 倍），乘 `sc_2p120` 一步完成去偏置 + 缩放；
- 对 14 个极小非规格数（`E=0`）：硬件 FTZ 自动归零，无需任何比较与选择指令；
- 仅占用 2 个掩码向量寄存器，彻底杜绝复杂循环内的寄存器溢出！

#### 原语 3：IEEE-754 偶舍入（RTNE）无分支量化 `hy4_f32_to_fp8_e4m3fn`（用于 Pillar A / B / C 写入）

全程无控制流分叉，分为三段：
1. **饱和段**（`|x| >= 448.0f`，即 `abs_bits >= 0x43e00000`）：强制钳位为 `0x7e`，**永不生成 NaN（`0x7f/0xff`）**；
2. **非规格化段**（`|x| < 2^-6`，即 `abs_bits < (121 << 23)`）：借用硬件 FP32 加法器自带的 RTNE 舍入——加上魔数 `denorm_mask_f = 2^14`（`141 << 23`，其最低有效位 ULP 恰好为 $2^{14-23} = 2^{-9}$，完美匹配 FP8 E4M3FN 非规格步长！），再减去整型 `141 << 23`，直接得出精确 RTNE 舍入后的非规格码字 `0x00..0x07`（甚至自动进位到最小规格数 `0x08`）；
3. **规格化段**（$2^{-6} \le |x| < 448.0$）：用 `abs_bits + ((7 - 127) << 23) + 0x7ffff + ((abs_bits >> 20) & 1)` 一步完成指数偏置转换与 RTNE 偶舍入，右移 20 位拼回符号位 `(sign >> 24)`。

### 2.3 TYD v2 实测硬件边界与 ISA / LLVM 避坑清单

1. **软件反量化带宽屋顶（`~340 GB/s` vs BF16 `706 GB/s`）**：在 `dlc:0` 图捕获下，零分支 4-op FTZ `push_gsnf` 反量化有效带宽屋顶为 `~340 GB/s`（优于厂商 W8A16-INT8 `~333 GB/s`，但低于原生单指令 `unpack_16b` BF16 `706 GB/s`）。由此得出黄金法则：**稠密小体积高频全量读线性层（Pillar D）在 TYD v2 不适合转 FP8；大显存占用或稀疏/按需访问的嵌入表、MLA KV Cache、IndexPool（Pillar A/B/C）是 FP8 的绝对主场。**
2. **`m_f32_perm` XLU 延迟与 8-Sublane 满载法则**：`m_f32_perm` 在 XLU 单元执行（~16–32 周期），因此 FP8 KV 注意力与 IndexPool 解包必须将两个 4-token 组配对成 **8-sublane 满载**（`hy4_unpack_fp8_kv_group8`）以均摊 XLU 延迟。
3. **`v_row_rotate` 方向陷阱**：`v_row_rotate(x, 0)` 的旋转方向是 `sublane (s+1) mod 8 → sublane s`（即 `dst[0] = src[1]`），`v_row_rotate(x, 1)` 方向相反（`dst[0] = src[7]`）。
4. **禁止核内 64-bit 移位**：64-bit 脏掩码（如 IndexPool 64 个 scale 的位图）若直接用 `uint64_t << k`，TYD LLVM 会生成未定义链接符号 `__ashldi3`/`__lshrdi3`；必须拆成两个 32-bit 掩码（`cur_s_mask_lo` / `cur_s_mask_hi`）。
5. **禁止核内栈数组与捕获局部数组的 lambda**：会触发 LLVM 后端 `eliminateFrameIndex` 断言，必须使用 SMEM 缓冲区与 `static inline` 辅助函数。

---

## 3. 四大 FP8 优化支柱：数据结构、内核实现与 V1→V2 调优全解

### 3.1 Pillar A：16-Row Super-Row 零 Padding FP8 Engram 表（`DLC_HY4_FP8_ENGRAM=1`）

#### 痛点与零 Padding 内存布局
Hy4-flash-Mix 含有 2 层超大 Engram 表（逻辑维度 `ENGRAM_DIM = 96`），原 BF16 表 `[N_rows, 96]` 每行逻辑仅 192 B，但在 TYD 512B 对齐下每行物理占 `512 B`（16 行占 `8,192 B`），单卡独占 ~15.5 GiB（整机 124 GiB）。

若简单把 4 行打成 `[N_rows/4, 96]` int32，每行 384 B 仍会被 pad 到 512 B（浪费 25%）。我们设计了 **16-Row Super-Row 紧排布局**——将 **16 行（4 个 quad × 96 int32 = 384 words）** 首尾相接跨 **3 个严格 512B 对齐的 128-word 物理行** 存储：

```text
dst_packed: [N_rows / 16, 384] int32   （每 super-row = 3 × 128 int32 = 1,536 B，严格 0% padding！）
  Row 0 (+0, 512 B): [ quad0[0..95]  (96w) | quad1[0..31] (32w) ]
  Row 1 (+4, 512 B): [ quad1[32..95] (64w) | quad2[0..63] (64w) ]
  Row 2 (+8, 512 B): [ quad2[64..95] (32w) | quad3[0..95] (96w) ]

其中每个 quad qk[d] (d ∈ 0..95) 的 4 个字节依次存储 4 个连续行的第 d 维 FP8 E4M3FN 码字：
  byte 0 = row(4k+0)[d],  byte 1 = row(4k+1)[d],  byte 2 = row(4k+2)[d],  byte 3 = row(4k+3)[d]

scales_bf16: [ceil(N_rows / 256), 128] int32（每 128-word tile 存 256 个 BF16 per-row scales = 512 B）
```

结果：单卡总模型显存从 **`~30.20 GiB` 直降至 `22.47 GiB`（每卡省 `7.73 GiB`，8 卡整机省 `61.8 GiB`！）**。

#### 两颗核心算子实现细节
1. **加载期在线量化打包 `dlc_kernels/vllm/hy4_engram_quant_pack_fp8.cpp`**：
   - 无需离线重转模型权重，模型启动加载原 BF16 safetensors 后在设备端按 `256 rows/tile` 双 XYS 并行完成量化打包（加载总耗时几乎不变，~129s）；
   - **Scale 比特对齐关键细节**：每行求 `amax / 448` 后，先在 VPU 内按 RTNE 舍入到 **BF16 精度**（`su_r = (su + 0x7fff + lsb) & 0xffff0000`），再用这个舍入后的 `scale_bf16` 计算 `1/scale` 执行 `hy4_f32_to_fp8_e4m3fn`——保证量化端与运行时 lookup 反量化端使用的 scale **零舍入偏差**；
   - 通过 3 次 `m_f32_perm` + `v_f32_sel`（`p_sub96` / `p_add32` / `p_sub64` / `p_add64` / `p_sub32`）把 4 个 96-word quad 直接拼成 3 个 512B 对齐行写回 HBM。
2. **运行时融合查表 + RMSNorm `dlc_kernels/vllm/hy4_engram_lookup_norm_fp8.cpp`**：
   - **全链路 512B 对齐双缓冲 Wave 流水**：任意 quad (0..3) 最多横跨 2 个 512B 行 `(rowA, rowB)`（偏移 `rot ∈ {0, 96, 64, 32}`）；连同 128-word BF16 scale tile 一并在单通道双缓冲 HBM→VMEM Wave 中批量异步拉取（SMEM < 20 KB）；
   - **统一 3 指令无分支跨行解包**：`idx = lane_id + rot_vec`，`pcr_q = idx & 127`，`v_f32_sel(idx < 128, fb, fa)` —— 8 个 sublane 即使分属不同 quad 也能同步一次解出；
   - **OOB 零掩码技巧 + 100% 精确反量化**：越界 token 直接令 `fmul_vec = 0.0`（合法 token 令 `fmul_vec = 2^56`），经 `hy4_fp8_e4m3_dequant_exact` 自然输出精确零向量；随后直接融合 96-lane `m_sum_single` RMSNorm + `gamma` + 跨 256-dim block BF16 打包输出。

---

### 3.2 Pillar B：单张量 Hybrid FP8 MLA KV Cache（`DLC_HY4_FP8_KV=1`）

#### 单物理张量 Hybrid 零 Padding 布局（`hy4_fp8_kv_block_utils.hpp`）

每层 KV Cache 仍是**单一连续张量 `int32[num_blocks, 328, 128]`**（每块 `328 × 512 = 167,936 B`，`656 B/token`，相比 BF16 实际对齐块 `256 × 768 × 2 = 393,216 B` 压缩 **`2.341×`**，且 100% 兼容 vLLM 块表与 `KVBlockZeroer`）：

```text
Single-Tensor Hybrid FP8 MLA KV Block: int32[num_blocks, 328, 128]  (167,936 B / 256 tokens)
+-------------------+-------------------------------------------------------------------+
| Rows   0 .. 255   | 256 tokens × 512-dim FP8 E4M3FN NoPE（1 行 = 1 token = 512 B）     |
| (256 行 = 128 KB) | lane d (0..127) 的 4 字节依次存该 token 的 4 个 128 维子组：       |
|                   |   byte 0 = dim[d],     byte 1 = dim[d+128],                       |
|                   |   byte 2 = dim[d+256], byte 3 = dim[d+384]                        |
+-------------------+-------------------------------------------------------------------+
| Rows 256 .. 319   | 256 tokens × 64-dim 无损 BF16 RoPE（1 行 = 4 个连续 token）        |
| (64 行  =  32 KB) | 行 256+(t>>2) 内，token k=(t&3) 占 32 int32 [32k..32k+31]：       |
|                   |   lo16 = k_pe[j] (j=0..31)，hi16 = k_pe[j+32] (j=32..63)          |
+-------------------+-------------------------------------------------------------------+
| Rows 320 .. 327   | 256 tokens × 4 FP32 group-128 scales（1 行 = 32 个连续 token）     |
| (8 行   =   4 KB) | 行 320+(t>>5) 内，token k=(t&31) 占 4 个 FP32 [4k..4k+3]           |
+-------------------+-------------------------------------------------------------------+
```

> **为何 64 维 RoPE 坚持 100% 无损 BF16？** MLA 的 `k_pe` 承担旋转位置编码，量化噪声会直接破坏长上下文相对位置内积；将其以无损 BF16 存放在块尾仅占 `32 KB/block`（占块体积 19%），换来全链路 **`max_rope_err = 0.000000`** 与 64K 三针召回率 **100%**！

#### 全套 5 个原生 FP8 KV 算子与 V1→V2 关键优化

1. **写入核 `dlc_kernels/kvcache/hy4_concat_and_cache_mla_fp8.cpp`（V1→V2 提速 3.64×！）**：
   - **双 XYS 零锁分工**：按 `(blk & 1) == dev` 静态划分物理块，两核绝不同写同一块的共享 RoPE/Scale 行；
   - **极速连续块路径（Prefill 主力）**：当 `<=256` token 连续落在同一自有块且 4 对齐时：
     - 8-token 满载 VPU 量化 4×128 维 NoPE；
     - **亮点 1（VPU 二叉树打包 Scale）**：每 sublane 把自身 4 个 scale 铺到 `p_mod4`，经 7 次 `v_row_rotate(x, 0)` + 3 层二叉树 `v_f32_sel`（`lt4/12/20/28 → lt8/24 → lt16`），零标量循环直接在 sublane 0 `lanes[0..31]` 拼出 8 tokens × 4 scales = 32 float；
     - **亮点 2（VPU 二叉树打包 RoPE）**：`p_add32` 拼 32 words/tok + 3 次 `v_row_rotate` + 2 层 `v_f32_sel` 同步在 sublane 0 拼出前 4 token (`r03`)、sublane 4 拼出后 4 token，再旋 4 次直接写出 2 行 512B 对齐 RoPE；
     - **合并 DMA**：每 256 tokens 从 V1 的 136 次阻塞 DMA 压至 **仅 2 次同步**（SIM 周期 `339K → 72K`，`dlc:0` T=4092 Prefill 从 `78.06 ms → 21.46 ms` 提速 **3.64×**，Decode `T=6/24` 反超 BF16 **1.12×–1.31×**！）。
   - **通用离散路径（Decode / 前缀分叉）**：NoPE 按连续 run 合并发 VMEM→HBM DMA；RoPE（4-bit mask）与 Scale（32-bit mask）在 SMEM 缓冲合并，满行免读 HBM 直接覆盖写，半满行做安全 RMW。
2. **8-Sublane 满载解包原语 `hy4_unpack_fp8_kv_group8`（`hy4_fp8_kv_block_utils.hpp`）**：
   - 将任意两个活跃的 4-token 组 `(blk_a, grp_a)` 与 `(blk_b, grp_b)` 分别装入 sublanes `0..3` 与 `4..7`（连续组单次 8 行读，非连续组用 4 次 `v_row_rotate` 拼装），6 次 `m_f32_perm` + 4 次 `hy4_fp8_deqt_byte_ftz` + `stride=3` 零 bank conflict 写出 8 行标准 BF16 `[576]`，把 XLU 延迟均摊减半！
3. **30 层 SWA 统一核 `dlc_kernels/attention/swa_attntion/hy4_swa_prefill_fp8_576.cpp`**：
   - 双缓冲异步拉取 FP8 块（`k_vmem_curr/next`）→ 实时调 `hy4_unpack_fp8_kv_block_to_bf16` 解包到 `k_bf16_vmem` → 复用 128-token 半块裁剪 + MXU QK/PV + attention sink，统一覆盖 Decode / Prefill / Mixed 与 FULL DLCGraph。
4. **12 层 DSA Verify & Prefill 双核（`hy4_dsa_verify_splitkv_fp8_576.cpp` & `hy4_dsa_bitmap_union_fp8_576.cpp`）**：
   - 双缓冲页流中每页 8 个 FP8 块仅 **`1.31 MB`**（对比 BF16 `3.0 MB` 仅 42.7% 带宽！），其中 `verify_splitkv_fp8` 双 XYS 分页并行 + CMEM log-sum-exp 合并在 **64K C=1 实测 `1.19×` 反超 BF16**；
   - **关键大容量适配**：将 `MAX_PAGES` 从 `512` 扩至 **`1024`**（覆盖至 **2,097,152 物理 KV slots**），彻底消除 Pillar A+B+C 分配 `4,721+` 块（> 120 万槽位）时的 SMEM 页表越界风险；
   - 页内相邻活跃 4-token 组配对走 `group8`，奇数尾组走 `group4`，非 4 对齐尾部槽位经 `flush_tail_slots` 拉取 3 行走 `one_from_rows`。
5. **DFly 5 层共享 KV 核 `dlc_kernels/attention/sparse_attention/hy4_dsa_shared_kv_q6_fp8_576.cpp`**：
   - V2 新增 `Fp8GatherBuf` 双缓冲：对同一 tile 的 `<=256` 历史槽位，NoPE 按连续 run 合并发 DMA，共享的 RoPE 行与 Scale 行先**去重再按块内连续行合并发 DMA**，末尾单条 0 字节 fence 同步；解包时检测相邻两个 4 对齐组（`is_aligned_grp4`）走 8-sublane 满载 FTZ 解包。

---

### 3.3 Pillar C：Packed 4-Pool FP8 IndexPool（`DLC_HY4_FP8_INDEXPOOL=1`）

#### 关键几何发现（15.06× 压缩 + 修复前缀缓存覆盖隐患）
vLLM `FullAttentionManager` 为 `tokens_per_state=4, block_size=256` 的 IndexPool 按 **每块 `64` 个 pool（= 256 tokens）** 分配物理块表；但原 BF16 路径沿用了 `[num_blocks, 256, 128]`（物理对齐 `256 × 256 × 2 = 131,072 B/block`），不仅白白浪费 75% 的块行，而且当多请求在非 1024-token 边界分叉共享前缀块时，存在覆盖同一物理块历史数据的风险！

Pillar C 采用严格 1:1 对齐 `PPB = 64 pools = 256 tokens/block` 的零 Padding 单张量布局：

```text
Packed 4-Pool FP8 IndexPool Block: int32[num_blocks, 17, 128]  (8,704 B / 64 pools = 256 tokens)
+-------------------+-----------------------------------------------------------------+
| Rows  0 .. 15     | 64 pools × 128-dim FP8 E4M3FN（每 4 个连续 pool 打包为 1 行）   |
| (16 行 = 8,192 B) | 行 (prow >> 2) 的 lane d：byte (prow & 3) = pool[prow][d]       |
+-------------------+-----------------------------------------------------------------+
| Row  16           | 64 个 FP32 per-pool scales（words 0..63）+ 64 words 零填充      |
| (1 行  =   512 B) |                                                                 |
+-------------------+-----------------------------------------------------------------+
单块体积：131,072 B -> 8,704 B（15.06x 压缩！12 层每块从 1.50 MiB 降至 0.10 MiB）
```

#### 两颗核心算子实现与 V1→V2 提速细节
1. **写入核 `dlc_kernels/vllm/hy4_indexpool_update_fp8.cpp`**：
   - 完成 `tail_cache` 滑动环读 → MXU `key_proj`（128×128 value/gate 融合）→ 组内 APE + RMSNorm + RoPE；
   - **V2 VPU 向量化量化**：将 128 维池化向量整体搬入 VMEM，单次 128-lane VPU 并行完成 `amax + 1/scale + hy4_f32_to_fp8_e4m3fn`（替换 V1 的 128 次标量调用，`dlc:0` Prefill 从 `82.57 ms → 45.72 ms` 提速 **1.85×**，逼近 BF16 `41.83 ms`）；
   - 双 32-bit 脏掩码（`cur_s_mask_lo` / `cur_s_mask_hi`）规避 64-bit 移位 libcall，SMEM 缓冲合并 4-pool 字节行与 64-scale 行；双 XYS 在 `R==1` 长 Prefill 时按 `bcol & 1` 分摊、无锁写回。
2. **检索 Top-K 核 `dlc_kernels/vllm/hy4_indexpool_select_topk_v2_fp8.cpp`（32K Prefill `1.01×` 反超 BF16！）**：
   - **Head-Collapsed FP32 `Q_merged` GEMM**：利用 Hy4 IndexPool 无 ReLU 的线性特性，预先将 16 头权重合并到 `Q_merged`，GEMM 计算量直降 16×；
   - **Scale 内联预乘（零 GEMM 后缩放）**：在 `kpool_unpack_fp8_blocks_scaled` 的 5-op FTZ 解包阶段直接乘入 `scale * 2^120` 再打包 BF16 写入 `vmem_pool`，彻底省去独立 `vmem_pool_scales` 缓冲与 GEMM 后的全部二次乘法；
   - **Ping-Pong 双缓冲 Wave DMA 重叠**：每波拉取 `KPOOL_FP8_WAVE_BLKS = 8` 块（`69.6 KB`），解包当前 Wave 与后台预取下一 Wave 100% 重叠；
   - **零额外 VMEM 别名复用（`reuse_dots_for_fp8`）**：Prefill 下 FP8 双缓冲（`139 KB`）与 `vmem_dots + vmem_rowdots` 生命周期完全互斥，直接复用不压缩任何 pool 批大小！
   - 实测 **32K Prefill 耗时 `15.52 ms vs BF16 15.67 ms`（`1.01×` 反超 BF16）**，64K Top-512 召回率相对 unpacked FP8 达 **100.00%**、相对 BF16 达 **99.22% avg**。

---

### 3.4 Pillar D：W8A16-FP8 Dense Linear GEMM 硬件屋顶实证（研究沉淀，不上线）

我们在 `dlc_kernels/quantization/hy4_mm_w8a16_fp8.hpp` 与 4 个分桶入口 `hy4_w8a16_fp8_gemm_ah{8,16,24,32}.cpp` 中实现了零 qzero 对称 FP8 `rowpack_i8` batch-col-major 融合 GEMM：
- **双 MXU 交错装填**：`push_gain_aw128_bw256_deqt_fp8` 对 128-K × 256-N 面板，同时将 `pgx0`（列 0..127）与 `pgx1`（列 128..255）的 4 个打包字按逆序（`blk3..0`, `byte 3..0`）经 4-op FTZ 解包后交替送入 `push_gsnf(..., 0/1)`；
- **LHS 驻留双缓冲**：当 `aligned_ah <= 256` 且 VMEM/CMEM 充裕时自动切换 `lhs_persis` 路径，激活常驻 CMEM/VMEM、权重与 BF16 scale 双缓冲异步预取；
- SIM 全形状校验 `rel_l2 = 0.000000–0.000058`。

**`dlc:0` FULL DLCGraph（50 次迭代）全形状实机对决结果**：

| 场景 / 算子（Hy4-flash TP=8 真实权重） | 原生 BF16 Col-Major | **自研 W8A16-FP8（4-op FTZ）** | 厂商 W8A16-INT8 | 对比结论 |
|---|---:|---:|---:|---|
| 全模型稠密线性层加权（Decode `M=6`） | **5.42 ms** | 5.89 ms（`0.92×` vs BF16） | 5.93 ms | **自研 FP8 胜过厂商 INT8** |
| 全模型稠密线性层加权（Decode `M=12`） | **5.43 ms** | 5.84 ms（`0.93×` vs BF16） | 6.02 ms | **自研 FP8 胜过厂商 INT8** |
| 全模型稠密线性层加权（Decode `M=24`） | **5.48 ms** | 5.91 ms（`0.93×` vs BF16） | 6.00 ms | **自研 FP8 胜过厂商 INT8** |
| `lm_head (3072 → 16512)` | **143.8 us（706 GB/s）** | 148.1 us（**342 GB/s**） | 152.2 us（333 GB/s） | 精准刻画软件反量化屋顶 **`~340 GB/s`** |

**工程决策**：Hy4-flash-Mix 主体 MoE 已是 W4A16 AWQ，剩余 BF16 稠密线性层单卡仅占 ~2.5 GiB（转 FP8 最多省 ~1.25 GiB），但会引入 `-7%` 负收益；因此**明确不在 TYD v2 上线 Pillar D**，保留实现作为下一代支持硬件 FP8 的 TYD 芯片基线。

---

## 4. `vllm-cl` 运行时无侵入集成架构与关键工程细节

为确保三大 FP8 支柱**默认全关（`0`）零风险回退、对 GLM5/GLM5.3 完全零侵入、且 100% 兼容 FULL DLCGraph / Prefix Cache / VL 多模态**，`vllm-cl` 侧采用了以下四项关键架构设计：

### 4.1 单一真源布局与纯 CPU AST 单测隔离
- 新增 [hy4_fp8_cache_layout.py](file:///root/workspace/vllm-cl/vllm_cl/hy4_fp8_cache_layout.py) 统一定义 Pillar B（`328 × 128 × 4 = 167,936 B`）与 Pillar C（`17 × 128 × 4 = 8,704 B`，`PPB=64`）几何与判定函数；
- **跨模型严格隔离**：仅同时满足 `head_size==576 / block_size==256 / tokens_per_state==1`（MLA KV）或 `cache_role==INDEXER / tokens_per_state==4 / head_size==128`（IndexPool），且 `not is_kpool_spec(spec)` 时生效，对 GLM5 / GLM5.3（`head_size=512` 或 `glm5_kpool`）完全零侵入；
- **AST 纯 CPU 单测隔离与 `SlidingWindowMLASpec` 修复**：`tests/test_kv_cache_capacity.py` 通过 AST 直接 `exec` `_dlc_physical_page_size_bytes`（避免导入 `vllm_cl` 初始化 DLC 设备），因此在 `patch_kv_cache_utils.py` 与 `glm53_layout.py` 中保持内联零额外导入判断，并同时覆盖 `(MLAAttentionSpec, SlidingWindowMLASpec)`（修复 `SlidingWindowMLASpec` 不继承 `MLAAttentionSpec` 导致的 SWA 物理页估算回落问题）。

### 4.2 逻辑 `bf16` / 物理 `int32` 双轨分配与运行期提速
- **`get_kv_cache_alloc_dtype` 钩子**（`dlc_model_runner.py` / `dlc_model_runner_v2.py`）：保持上游 `kv_cache_spec.dtype = torch.bfloat16`，仅在 Worker 实际分配物理 KV 张量时向 `group.backend.get_kv_cache_alloc_dtype(...)` 查询物理 dtype（开启 FP8 时返回 `torch.int32`），零改动兼容上游 KV 分组器、PagedAttention 块表与 `KVBlockZeroer`；
- **放行 `hy4_mla_q_absorb_cat_576`**（`patch_mla_attention.py`）：识别 `[B, 328, 128]` `int32` KV 张量，防止 42 层融合 Q-absorb 静默回退到慢速路径；
- **单步 `slot_mapping_i32` 缓存**（`sparse_mla.py`）：在 `ForwardContext` 上每步仅将 `slot_mapping`（`int64`）转一次 `int32` 并跨 42+3 层共享复用，消除每步 45 次冗余 cast 核调用（`~3 ms/step`，100% DLCGraph 安全）；
- **Engram 运行时无缝接管**（`patch_hy_v4_flash.py`）：加载后在 `FlashEmbedding` 上原地执行 `hy4_engram_quant_pack_fp8` 释放 BF16 原表，保持 `self.fp8 = False` 通过模型自身 `verify_loaded_parts` 校验，改由 `_dlc_fp8_packed = True` + `_dlc_fp8_scales` + `tables()` 覆写驱动运行时分发；
- **顺带修复上游 `gather_logprobs` 5 字段解包缺陷**（`dlc_model_runner.py:6980`）：改为按属性名读取 `gathered.logprob_token_ids / logprobs / selected_token_ranks`，打通 `prompt_logprobs` 评测链路。

### 4.3 VL 多模态 3D MRoPE 兼容路径（`compressed_indexer.py`）
- 图片与 6 帧视频推理走 3D MRoPE 分支（`is_3d == True`），绕过常规 1D `hy4_indexpool_update_fp8` 核；我们在 `compressed_indexer.py` 中实现了比特精确的设备端向量化写入 `_write_pool_fp8_rows`，并显式将 `rows` 转为 `torch.int32`（规避 DLC 缺少 `custom_right_shift_tensor_int64_int64_out_int64` 核的陷阱），实机 `dlc:0` 验证 `rel_l2 = 0.025203`，顺利通过 `smoke_dfly_vl_prob.py`。

### 4.4 C++ 算子注册清单与全套 16 个设备端源码文件索引

| 支柱 | 设备端源码文件（`DLC_Custom_Kernel/dlc_kernels/`） | C++ 注册算子名（`torch.ops._C_dlc.*`） | 核心职责 |
|---|---|---|---|
| **公共库** | `vllm/hy4_fp8_e4m3_utils.hpp` | —（头文件） | 100% 精确反量化 / 4-5 op FTZ 字节提取 / IEEE-754 RTNE 量化 |
| **Pillar A** | `vllm/hy4_engram_quant_pack_fp8.cpp` | `hy4_engram_quant_pack_fp8` | 加载期在线 16-row super-row (3×128w) 量化打包 + BF16 scale |
| **Pillar A** | `vllm/hy4_engram_lookup_norm_fp8.cpp` | `hy4_engram_lookup_norm_fp8` | 512B 对齐双缓冲 Wave 查表 + 精确反量化 + 96-lane RMSNorm |
| **Pillar B** | `attention/hy4_fp8_kv_block_utils.hpp` | —（头文件） | `[B, 328, 128]` 布局常量与 `group8/group4/block/one` 四套解包原语 |
| **Pillar B** | `kvcache/hy4_concat_and_cache_mla_fp8.cpp` | `hy4_concat_and_cache_mla_fp8` | V2 VPU 二叉树打包 + 合并 DMA 写入（连续快路径 + 离散 RMW） |
| **Pillar B** | `attention/swa_attntion/hy4_swa_prefill_fp8_576.cpp` | `hy4_swa_prefill_fp8_576` | 30 层 SWA 统一 Decode/Prefill/Mixed + FULL 图注意核 |
| **Pillar B** | `attention/sparse_attention/hy4_dsa_verify_splitkv_fp8_576.cpp` | `hy4_dsa_verify_splitkv_fp8_576` | 12 层 DSA Verify 双 XYS Split-KV + 1.31MB 页流（`MAX_PAGES=1024`） |
| **Pillar B** | `attention/sparse_attention/hy4_dsa_bitmap_union_fp8_576.cpp` | `hy4_dsa_bitmap_union_fp8_576` | 12 层 DSA Prefill/中高并发位图去重 + 8-tok 配对解包（`MAX_PAGES=1024`） |
| **Pillar B** | `attention/sparse_attention/hy4_dsa_shared_kv_q6_fp8_576.cpp` | `hy4_dsa_shared_kv_q6_fp8_576` | DFly 5 层共享 KV `W=6` 去重合并采集 + 8-tok 批量解包 |
| **Pillar C** | `vllm/hy4_indexpool_update_fp8.cpp` | `hy4_indexpool_update_fp8` | V2 VPU 向量化量化 + `[B, 17, 128]` 4-pool 紧排写入（双 32b 掩码） |
| **Pillar C** | `vllm/hy4_indexpool_select_topk_v2_fp8.cpp` | `hy4_indexpool_select_topk_v2_fp8` | Head-Collapsed `Q_merged` + 内联 scale + Ping-Pong Wave + VMEM 复用 |
| **Pillar D** | `quantization/hy4_mm_w8a16_fp8.hpp` + `ah{8,16,24,32}.cpp` | `hy4_w8a16_fp8_gemm` | 零 qzero 4-op FTZ `push_gsnf` W8A16-FP8 GEMM（研究基线，未上线） |

---

## 5. 精度红线、SIM 校验与五道全量回归门禁验收

### 5.1 8×TYD 实机精度红线验证（BF16 基线 vs Pillar A+B+C 全开）

| 评测维度 | BF16 基线 (`0/0/0`) | Pillar A+B+C (`1/1/1`) | 验收结论 |
|---|---|---|---|
| **64K 三针大海捞针（61,094 tok，10% / 50% / 90% 深度）** | `3/3`（`KESTREL-4829-ZULU` / `COBALT-7391-OMEGA` / `SAPPHIRE-6154-DELTA`） | **`3/3`（100% 精确逐字召回）** | **PASS** |
| **4 路多样化生成（数学/代码/架构/JSON，greedy）** | 4/4 基线输出 | **前 120 字符 4/4 100% 逐字一致** | **PASS** |
| **DFly-5 投机接受率（64K / 多样化生成）** | `0.3395`（`mean=1.70`，`pos0=0.6513`） | `0.3299`（多样性，`pos0=0.6606`）/ `0.3511`（64K C=1–4）/ `0.3898`（64K C=6–8） | **PASS** |
| **全套 13 个 FP8 算子 SIM 校验（`DLC_SYN_USE_SIM=1`）** | — | 0 Warning / 0 Error；`max_rope_err=0.0`，注意力 `rel_l2 ≤ 1.6e-4`，IndexPool 召回 `100.0%` | **PASS** |

### 5.2 五道全量功能回归门禁

- **Gate 1 — VL 多模态（图+视频 3D MRoPE）+ 概率采样 + DFly FULL 图**（`smoke_dfly_vl_prob.py`，`1/1/1`）：**PASS**（`SMOKE_DFLY_VL_PROB_PASSED`，图像 + 6 帧视频 3D MRoPE + 概率采样 + DFly FULL 图全量通过）。
- **Gate 2 — 非投机 FULL 图 + 前缀命中 + 混合长短批**（`smoke_graph.py`，`1/1/1`）：**PASS**（非投机 FULL 图、前缀复用与混合长短批校验全部通过）。
- **Gate 3 — 长上下文分块 Prefill（4K/8K/16K/32K，非 256 对齐 chunk）**（`smoke_longctx.py`，`1/1/1`）：**PASS**（`4096/8192/16384/32768`、`--max-num-batched-tokens 1024` 分块 Prefill 全量通过）。
- **Gate 4 — 默认关闭回退（`0/0/0` BF16 零回归）**（`smoke_graph.py`，`0/0/0`）：**PASS**（默认 3 个开关全关，原 BF16 路径零回归）。
- **Gate 5 — 跨模型隔离与纯 CPU 单元测试**（`test_hy4_fp8_cache_layout.py` + `test_glm5_*` / `test_kpool_*` / `test_group_owned_zeroing.py` / `test_mla_indexer_graph_buffer.py`）：**PASS（442 passed, 0 failed）**，GLM5/GLM5.3 完全零侵入。

---

## 6. 生产部署分场景选型、环境变量与回退开关

所有 FP8 开关**默认全为 `0`**，未显式设置时 100% 走原 BF16 路径；完整可复制的 `vllm serve` 命令见《[Hy4-flash-Mix_DLC部署与测试指南_2026-12-27.md](Hy4-flash-Mix_DLC部署与测试指南_2026-12-27.md)》第 4 节：

| 业务需求 | 推荐方案（部署指南） | FP8 开关（`ENGRAM/KV/INDEXPOOL`） | 核心特点 |
|---|---|---|---|
| **低并发极速单路延迟（C=1–2，显存充裕）** | 方案 A / 方案 C1 | `0/0/0`（纯 BF16） | 同并发单速最快（64K C=1 `53.3` / C=2 `92.4 tok/s`，COLD `27.37s`） |
| **中小并发扩容 + 前缀安全（C=1–4）** | 方案 C2 | `1/0/1`（Pillar A+C）或 `1/0/0`（仅 A） | 单卡省 `7.73 GiB`，Prefill 零降速（`27.3s`），KV `+27.5%~+38.5%`，A+C 严格 256-tok 前缀隔离，A 档 C=4 `105.0 tok/s` 反超 BF16 |
| **高并发 / 64K–128K 长上下文峰值吞吐（C=4–8+）** | 方案 D（投机）/ 方案 E（C≥16 非投机） | `1/1/1`（Pillar A+B+C 全开） | KV 容量暴增 **3.12×（`543,650 tok` / `8.17×` 64K）**，8 路 64K 零排队 **`174.02 tok/s`（+69.1%）**，64K 三针召回 100% |

---

## 7. 面向下一代 TYD 芯片的 FP8 硬件演进建议

本次 TYD v2 实证为下一代自研芯片的微架构演进提供了极高价值的量化参考：

1. **增加硬件单指令 FP8 E4M3FN↔BF16/FP32 解包/量化指令（如 `unpack_fp8_e4m3` / `pack_fp8_e4m3`）**：
   - 将 Pillar D 的反量化带宽屋顶从软件 `~340 GB/s` 释放至 `~700–1,400 GB/s`，使 W8A16-FP8 稠密线性层由 `0.93×` 变为 **`1.5×–1.8×` 净加速**；
   - 将 Pillar B（FP8 KV）的 64K COLD Prefill 量化耗时与 SWA/DSA 解包耗时压缩至接近零开销，使 **A+B+C 在 C=1–4 同并发下也能直接反超 BF16**！
2. **原生 FP8 MXU（W8A8-FP8）**：在具备硬件 FP8 MXU 后，结合本专题已验证的 `int32[*, 128]` 零 padding 对齐排布与 Hybrid 无损 BF16 RoPE 布局，可进一步把长上下文 Prefill 算力密度提升至 **2×**。

---

## 8. 交付分支与提交记录

- **`DLC_Custom_Kernel`**（`hy4-flash-release`）：`e3d200705`（已 rebase 至 `origin/main` `c708d2477`；含 16 个 Hy4 FP8 设备端源码与头文件、13 个 FP8 算子及全量详细架构/位运算/DMA 注释）
- **`vllm-cl`**（`hy4-flash-release`）：`8b08e454`（已 rebase 至 `origin/main` `c3964dbd`；含 10 个 C++ FP8 算子注册、Pillar A/B/C 运行时无侵入接入、VL 3D MRoPE 路径与纯 CPU 单元测试）
- **`work-docs`**（`main`）：同步更新本专题深度技术报告与分场景部署指南
