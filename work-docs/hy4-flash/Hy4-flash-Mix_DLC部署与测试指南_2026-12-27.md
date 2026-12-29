# Hy4-flash-Mix 在 Chipltech TYD（8×DLC）上的部署与测试指南

> **适用对象**：需要将 `Hy4-flash-Mix` 模型部署到 8×TYD 加速器并提供生产级 OpenAI 兼容服务（支持文本、多模态图片/视频、Prefix Cache、DFly-5 投机解码及概率采样）的研发与测试同事。  
> **版本日期**：2026-12-29（P0–P4 Wave 1+2B + FP8 专题 Pillar A/B/C 全量合入，已 rebase 同步上游 `main` 并适配 `torch-cl` `f9a6e4dad8`）

---

## 1. 模型与软硬件环境概览

### 1.1 模型架构特点

- **模型路径**：`/data/models/Hy4-flash-Mix`（`HYV4FlashVLForConditionalGeneration` / `HYV4FlashForCausalLM`，43 个 safetensors 分片）
- **核心结构**：
  - 42 层文本主干（`hidden_size=3072`）+ 27 层 ViT 视觉编码器
  - 混合注意力：12 层压缩索引稀疏 MLA（DSA，32 heads，`compress_ratio=4`，`group_topk=512`）+ 30 层滑窗 MLA（SWA-512，64 heads）
  - MoE + iHC + Engram：512 路由专家（Top-16，AWQ 4-bit g128）+ 1 共享专家（BF16）+ 4 通道 iHC + 4 层 Engram（`[2, 12, 22, 32]`）+ FP32 `lm_head`（`vocab_size=120832`）
  - 内置 5 层 **DFly 并行投机解码器**（AWQ 4-bit MLP，共享目标层 `[25, 29, 33, 37, 41]` 的 KV Cache 与索引快照，`index_topk=2176`）

### 1.2 硬件与基础软件要求

| 项目 | 要求 / 已验证版本 |
|---|---|
| 加速卡 | 8× Chipltech TYD（`/dev/cltech0..7`，64 GiB HBM/卡，`DLC_TPU_VERSION=2`） |
| 驱动 / 运行时 | `Driver Version_v26.4.11`（Api 26）、`libsynapse_core.so`、`libdlccl.so` |
| 开发镜像 | `fast-cr.infraai.top/chipltech/qingluo-tyd-dev:v1` |
| Python / PyTorch | Python 3.10（`/root/workspace/.venv/bin/python`）、PyTorch 2.5.0（`torch-cl` **`origin/main` `>= f9a6e4dad8`**；Hy4 本身无需单独分支，但需跟随上游 `main` 以匹配 `#2346`/`#2403` ABI） |
| 并行策略 | `TP=8 + EP=8`（`--tensor-parallel-size 8 --enable-expert-parallel`） |

### 1.3 必须使用的代码仓库与分支（共 3 个）

所有源码改动均已推送至远端 **`hy4-flash-release`** 分支：

| 仓库 | Git 远端地址 | 分支名 | 已验证 Commit | 说明 |
|---|---|---|---|---|
| **`vllm`** | `git@github.com:ChipLTech/vllm.git` | `hy4-flash-release` | `791bad23bc`（基线 `main` `d9af2e9ffa`） | Hy4-flash / VL / Engram / DFly 模型与处理器支持、`dfly` 异步调度放行 |
| **`vllm-cl`** | `git@github.com:ChipLTech/vllm-cl.git` | `hy4-flash-release` | `8b08e454`（已 rebase 至 `main` `c3964dbd` + P4 + FP8 Pillar A/B/C） | DLC 平台适配、35 个自研算子 C++ 注册（25 个 P0–P4 + 10 个 FP8 算子，`csrc/hy4_flash_ops.cpp` -> `torch.ops._C_dlc.*`）、FULL DLC 图捕获、P0–P4 全套 64K 优化 + FP8 专题三支柱（`DLC_HY4_FP8_ENGRAM` / `DLC_HY4_FP8_KV` / `DLC_HY4_FP8_INDEXPOOL`，默认关闭 `0`，`3.12×` 总 KV 容量 / 8 路 64K 并发 `174 tok/s`），完整 DFly（VL/概率采样/图融合/单核异步纠偏），并合入上游 `#268` MLA / `#313` LoRA 改进 |
| **`DLC_Custom_Kernel`** | `git@github.com:ChipLTech/DLC_Custom_Kernel.git` | `hy4-flash-release` | `545b339ec`（已 rebase 至 `main` `c708d2477` + P4 + FP8 13 核） | 累计新增 67 个 Hy4 专属设备端算子（含 P0–P4 54 核 + FP8 专题 13 核：Engram FP8 量化打包与融合查找 2 核、Hybrid FP8 MLA KV 写入/SWA/DSA 5 核、Packed FP8 IndexPool 2 核、W8A16-FP8 GEMM 4 核），并合入上游 `#9086` / `#9055` / `#6208` / `#8986` / `#8799` |
| **`pytorch`（`torch-cl`）** | `git@github.com:ChipLTech/pytorch.git` | **`main`**（上游主干） | `f9a6e4dad8` | **无 Hy4 专属改动**，但因 `vllm-cl` / `DLC_Custom_Kernel` 已同步上游 `main`，`pytorch` 需同步至 `origin/main`（`>= f9a6e4dad8`）以提供 `#2346`（5 参 `convert_req_index_to_global_index` / `BMTRANS` bmm / strided RMSNorm）与 `#2403`（padded W4A16 MoE）ABI |

> **说明**：Hy4 新算子采用「`DLC_Custom_Kernel` 编译为设备端 `.so` + `vllm-cl/csrc/hy4_flash_ops.cpp` 通过 `TORCH_LIBRARY_FRAGMENT(_C_dlc, ...)` 注册为 PyTorch op」的分层方式，无需在 `pytorch` 仓维护 Hy4 私有分支；仅需确保 `pytorch` 处于配套的 `origin/main`（`>= f9a6e4dad8`）。

---

## 2. 从零部署与编译步骤

### 2.1 拉取代码仓库并切换分支

假设工作目录为 `/root/workspace`（如本地已有仓库，直接 `fetch && checkout`）：

```bash
cd /root/workspace

# 1) vllm
git -C vllm fetch origin hy4-flash-release
git -C vllm checkout -B hy4-flash-release origin/hy4-flash-release

# 2) vllm-cl
git -C vllm-cl fetch origin hy4-flash-release
git -C vllm-cl checkout -B hy4-flash-release origin/hy4-flash-release

# 3) DLC_Custom_Kernel
git -C DLC_Custom_Kernel fetch origin hy4-flash-release
git -C DLC_Custom_Kernel checkout -B hy4-flash-release origin/hy4-flash-release

# 4) pytorch (torch-cl，需同步至 origin/main >= f9a6e4dad8 以匹配上游 ABI)
git -C pytorch fetch origin main
git -C pytorch checkout main && git -C pytorch merge --ff-only origin/main
# 若容器内原有 pytorch 旧于 f9a6e4dad8，执行 Release 增量重编安装（切勿直接跑 build.sh，避免触发 DEBUG=1 全量重编）：
cd /root/workspace/pytorch/build && ninja -j $(nproc) install
```

全新机器克隆：

```bash
cd /root/workspace
git clone -b hy4-flash-release git@github.com:ChipLTech/vllm.git
git clone -b hy4-flash-release git@github.com:ChipLTech/vllm-cl.git
git clone -b hy4-flash-release git@github.com:ChipLTech/DLC_Custom_Kernel.git
```

### 2.2 编译并安装 `DLC_Custom_Kernel` 算子库

> **操作前务必先备份当前系统算子库**，以便随时一键回退：

```bash
cp -f /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so \
      /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so.bak.$(date +%Y%m%d)
```

全量编译并安装至 `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`：

```bash
cd /root/workspace/DLC_Custom_Kernel
# 方式 1：使用仓库自带构建脚本（只编库并安装，不编 syntests）
./build.sh -j $(nproc)

# 方式 2：手动 CMake + Ninja（仅构建并安装 libcustom_dlc_perf_lib.so）
mkdir -p build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TARGET=LIB ..
ninja -j $(nproc) install
```

验证新算子已编译进系统共享库：

```bash
strings /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so | grep -E "^custom_(ihc_|hy4_)" | sort -u
```

应能看到全部 **39 个** `custom_hy4_*` / `custom_ihc_*` 设备端符号（含 P0–P4 24 个 Hy4 融合核 + FP8 专题 13 个核 + 2 个既有基础 iHC 符号），以及 30 个 `sparse_attention_kv_cache_bf16_h*_topk2176*` 稀疏注意力核（Hy4 累计新增 67 核）。

### 2.3 编译安装 `vllm` 与 `vllm-cl`（含 `vllm_cl_C` C++ 扩展）

`vllm-cl/CMakeLists.txt` 会自动 glob 编译 `csrc/*.cpp`（含 `csrc/hy4_flash_ops.cpp`）生成 `vllm_cl_C*.so`。提供两种推荐部署方式：

#### 方式 A：源码目录直接编译扩展（开发 / 验证环境推荐，不污染 `.venv`）

```bash
# 在 /root/workspace/vllm-cl 原地构建 vllm_cl_C*.so
cd /root/workspace/vllm-cl
CMAKE_BUILD_TYPE=Release \
COMPILE_CUSTOM_KERNELS=1 \
VLLM_DLC_MODE=legacy \
/root/workspace/.venv/bin/python setup.py build_ext --inplace
```

运行时通过环境变量挂载源码路径（务必从 `/tmp` 启动，避免导入当前目录同名包冲突）：

```bash
export PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl
export VLLM_PLUGINS=dlc,dlc_patches
```

#### 方式 B：打包隔离 Wheel 并安装（多机分发 / 生产环境推荐）

```bash
mkdir -p /tmp/hy4-wheel-build/dist

# 1) 构建 vllm wheel
cd /root/workspace/vllm
VLLM_TARGET_DEVICE=empty \
VLLM_VERSION_OVERRIDE=0.30.1rc0+dlc \
VLLM_SKIP_VERSION_SUFFIX=1 \
/root/workspace/.venv/bin/python -m pip wheel . --no-build-isolation --no-deps \
    --wheel-dir /tmp/hy4-wheel-build/dist

# 2) 构建 vllm-cl wheel（内置 vllm_cl_C*.so）
cd /root/workspace/vllm-cl
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev280+hy4release \
CMAKE_BUILD_TYPE=Release \
COMPILE_CUSTOM_KERNELS=1 \
VLLM_DLC_MODE=legacy \
/root/workspace/.venv/bin/python -m pip wheel . --no-build-isolation --no-deps \
    --wheel-dir /tmp/hy4-wheel-build/dist

# 3) 安装到独立目标目录（避免覆盖容器内其它项目的 .venv）
/root/workspace/.venv/bin/python -m pip install --no-deps --target /opt/hy4-flash-site \
    /tmp/hy4-wheel-build/dist/vllm-*.whl \
    /tmp/hy4-wheel-build/dist/vllm_cl-*.whl
```

使用时将 `PYTHONPATH=/opt/hy4-flash-site` 即可（或在全新专用 venv 中直接 `pip install --no-deps`）。

### 2.4 安装后环境自检（5 秒完成）

```bash
cd /tmp
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/python -B -c '
import torch, vllm_cl, vllm_cl.vllm_cl_C
from vllm.model_executor.models.registry import ModelRegistry
assert torch.dlc.is_available(), "DLC unavailable"
print("DLC devices:", torch.dlc.device_count())
for i in range(torch.dlc.device_count()):
    free, total = torch.dlc.mem_get_info(i)
    print(f"  dlc:{i} free={free/1024**3:.2f}/{total/1024**3:.2f} GiB")
ops = [
    # 基础 8 核
    "ihc_pre_rmsnorm_3072", "ihc_head_3072", "hy4_window_indices",
    "hy4_indexpool_select_topk", "hy4_indexpool_update",
    "hy4_engram_ngram_hashes_cpu", "hy4_engram_ngram_hashes_dlc",
    "hy4_engram_gated_update",
    # P1 新增 4 核
    "hy4_indexpool_select_topk_global", "ihc_boundary_3072",
    "hy4_dfly_prepare", "hy4_swa_prefill_576",
    # P2 新增 4 核
    "hy4_dsa_shared_kv_q6_576", "hy4_dsa_prefill_group_union_576",
    "hy4_indexpool_select_topk_v2", "hy4_async_spec_prepare",
    # P3 新增 5 核
    "ihc_sandwich_boundary_3072", "hy4_engram_ngram_hashes_dlc_v2",
    "hy4_dsa_bitmap_union_576", "hy4_mla_qkv_split_norm",
    "hy4_sigmoid_gate_mul_inplace",
    # P4 新增 4 核
    "hy4_dsa_verify_splitkv_576", "hy4_mla_q_absorb_cat_576",
    "hy4_sync_spec_prepare", "hy4_allreduce_ihc_sandwich_3072",
    # FP8 专题新增 10 算子（对应 13 个设备端 FP8 核）
    "hy4_engram_quant_pack_fp8", "hy4_engram_lookup_norm_fp8",
    "hy4_concat_and_cache_mla_fp8", "hy4_swa_prefill_fp8_576",
    "hy4_dsa_shared_kv_q6_fp8_576", "hy4_dsa_bitmap_union_fp8_576",
    "hy4_dsa_verify_splitkv_fp8_576", "hy4_indexpool_update_fp8",
    "hy4_indexpool_select_topk_v2_fp8", "hy4_w8a16_fp8_gemm",
]
missing = [o for o in ops if not hasattr(torch.ops._C_dlc, o)]
assert not missing, f"Missing custom ops: {missing}"
print(f"All {len(ops)} Hy4 custom ops registered OK!")
print("HYV4FlashVL registered:", "HYV4FlashVLForConditionalGeneration" in ModelRegistry.get_supported_archs())
'
```

确认输出：8 张卡均空闲（`~63.87 GiB free`）、`All 35 Hy4 custom ops registered OK!`、`HYV4FlashVL registered: True`。

---

## 3. 核心环境变量说明

### 3.1 生产必选性能环境变量（强烈建议全部开启）

| 环境变量 | 推荐值 | 作用 |
|---|---|---|
| `VLLM_USE_DLC_COL_MAJOR_MATMUL` | `1` | 启用 DLC 列主序 BF16/FP32 GEMM，显著降低线性层与 LM Head 耗时 |
| `DLC_SYN_GRAPH_CACHE` | `1` | 启用 Synapse 运行时图缓存，消除 Host 构图瓶颈 |
| `DLC_SYN_COPY_ASYNC` | 投机同步用 `O2`；非投机异步必用 `O3` | H2D/D2H 异步拷贝等级：`O2`=多线程 H2D+同步 D2H；`O3`=`O2`+pinned/512B 对齐真异步 D2H。P4 之后 **DFly 同步模式统一推荐 `O2`**（全并发优于异步 `O3`）；**非投机异步模式必用 `O3`** |
| `DLC_SYN_URING` | `0` | 关闭 io_uring 以稳定多卡并发延迟 |
| `DLCCL_ORDERED_BF16_ALLREDUCE` | `1` | 保证 8 卡 TP/EP BF16 AllReduce 确定性归约顺序 |
| `VLLM_DLC_MODE` | `legacy` | 保持 legacy 执行模式以完整启用 P0–P4 + FP8 FULL DLC 图与 DFly 融合路径（未显式设置时默认即 `legacy`） |
| `VLLM_PLUGINS` | `dlc,dlc_patches` | 显式启用 DLC 平台与模型补丁插件 |
| `DLC_TPU_VERSION` | `2` | 指定 TYD 芯片版本（容器默认已设为 2） |

### 3.2 Hy4 融合算子与 DFly 功能/诊断开关

以下优化开关**默认均为开启（`1`）**，仅在排查定位问题时设为 `0` 单独回退：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `DLC_HY4_FUSED_IHC` | `1` | iHC pre+RMSNorm / post / head 融合算子 |
| `DLC_HY4_FUSED_INDEXER` | `1` | DSA 压缩索引融合更新与 top-k 筛选 |
| `DLC_HY4_FUSED_WINDOW` | `1` | SWA-512 滑窗索引设备端融合生成 |
| `DLC_HY4_FUSED_ENGRAM` | `1` | Engram 门控更新融合算子 |
| `DLC_HY4_DLC_ENGRAM_HASH` | `1` | 设备端 Engram n-gram 哈希（图捕获与异步调度必需） |
| `DLC_HY4_FAST_LM_HEAD` | `1` | FP32 列主序 `lm_head` 懒缓存加速（8.2×） |
| `DLC_DFLY_GRAPH` | `1` | DFly 5 层草稿模型 FULL DLC 图捕获与回放 |
| `DLC_DFLY_LOCAL_ARGMAX` | `1` | DFly 贪心采样使用局部 argmax 归约（降低词表通信） |
| `DLC_HY4_SWA_GLOBAL_CACHE` | `1` | **[P0]** 30 层 SWA 全局物理索引跨层复用（仅首层转换 1 次） |
| `DLC_HY4_FAST_ROUTER` | `1` | **[P0]** 41 层 MoE `router_gate` BF16 列主序权重缓存 |
| `DLC_HY4_FUSED_DFLY_EH` | `1` | **[P0]** DFly Fusion / HiddenCorrection 接入 `dlc_fused_eh_norm_bf16` |
| `DLC_HY4_GLOBAL_INDEXPOOL` | `1` | **[P1]** `hy4_indexpool_select_topk_global`：VPU 查表直出全局物理槽位并双写快照 |
| `DLC_HY4_FUSED_IHC_BOUNDARY` | `1` | **[P1]** `ihc_boundary_3072`：79 处非 Engram 边界 `post+pre+RMSNorm` 三合一融合 |
| `DLC_HY4_FUSED_DFLY_PREP` | `1` | **[P1]** `hy4_dfly_prepare`：单核合并 DFly 20+ 个准备算子与 5 层 `topk` 组装 |
| `DLC_HY4_FLASH_SWA_PREFILL` | `1` | **[P1]** `hy4_swa_prefill_576`：30 层 SWA Prefill（含混合批）专用 Flash 核（5.37× 加速） |
| `DLC_HY4_FAST_SPEC_PREP` | `1` | **[P2]** `_prepare_inputs` / `_calc_spec_decode_metadata` H2D 去重与索引缓存 |
| `DLC_HY4_DFLY_GRAPH_PREP` | `1` | **[P2]** 将 `hy4_dfly_prepare` 与 5 层 DFly 主体合并捕获进单一 FULL DLC 图（独立非默认流） |
| `DLC_HY4_DFLY_SHARED_KV` | `1` | **[P2]** `hy4_dsa_shared_kv_q6_576`：DFly 5 层 `W=6` 共享 KV 一次加载（1.86× 提速） |
| `DLC_HY4_DSA_MULTI_QUERY` | `1` | **[P2]** `hy4_dsa_prefill_group_union_576`：VPU 排序 + 3MB 页流式多查询合并 DSA 核（融合 FP32 sink，64K 2.37× / Verify T=24 1.62×） |
| `DLC_HY4_DSA_BQ` | `32` | **[P2]** `hy4_dsa_prefill_group_union_576` Prefill 查询分组大小（`32` 满载 128×128 MXU） |
| `DLC_HY4_DSA_MIN_SEQLEN` | `20480` | **[P2]** Prefill 启用多查询合并 DSA 核的最小上下文长度门限（短上下文 4K–16K 自动走原核，Decode Verify 不受此门限限制） |
| `DLC_HY4_INDEXPOOL_V2` | `1` | **[P2]** `hy4_indexpool_select_topk_v2`：线性头权预合并（GEMM 计算量降 16×，64K 1.48× 提速） |
| `DLC_HY4_MOE_PREFILL_PERMUTE` | `1` | **[P2]** W4A16 MoE 长 Prefill（`T≥2048`）复用 `moe_permute_workspace`（T=3328 1.21×，比特一致） |
| `DLC_HY4_FUSED_ASYNC_SPEC` | `1` | **[P2]** `hy4_async_spec_prepare`：异步投机 35+ 图外纠偏/漂移/scatter 算子融合单核（单卡 7.6×，解锁 DFly + `--async-scheduling` + `O3`） |
| `DLC_HY4_FUSED_SANDWICH_IHC` | `1` | **[P3]** `ihc_sandwich_boundary_3072`：将 79/84 处层间 Sandwich RMSNorm 就地并入 iHC 边界 VMEM（零 HBM 往返） |
| `DLC_HY4_ENGRAM_HASH_V2` | `1` | **[P3]** `hy4_engram_ngram_hashes_v2`：有符号安全 Barrett + 批量 DMA + 8 行 SMEM→HBM 写回（100% 比特一致） |
| `DLC_HY4_ASYNC_PREFILL_CPU_ENGRAM` | `1` | **[P3]** 异步调度下对纯 Prefill 步启用 CPU Engram Hash 预计算（补平异步 COLD 64K 缺口） |
| `DLC_HY4_MERGE_ASYNC_D2H` | `1` | **[P3]** 异步调度下合并采样/投机输出 D2H 流与 pinned `O3` 回传 |
| `DLC_HY4_DSA_BITMAP_UNION` | `1` | **[P3]** `hy4_dsa_bitmap_union_576`：1024-wide VPU 7 轮 Segmented-OR + Run-End 位图去重 DSA 核（`t_q≥32` Prefill 4K–64K 全面 1.82×–2.63× 加速；仅限 Hy4 pool-4 模型，不触发 GLM5） |
| `DLC_HY4_DSA_BITMAP_MIN_SEQLEN` | `0` | **[P3]** `hy4_dsa_bitmap_union_576` Prefill 启用的最小上下文长度门限（默认 `0` 覆盖 4K–64K 全程） |
| `DLC_HY4_FUSED_MLA_QKV_NORM` | `1` | **[P3]** `hy4_mla_qkv_split_norm`：47 层融合 `qkv.split + q/kv 双 RMSNorm + contiguous k_pe`（支持 `q=1024/1536`，2.93×–6.40×） |
| `DLC_HY4_FUSED_SIGMOID_GATE_MUL` | `1` | **[P3]** `hy4_sigmoid_gate_mul_inplace`：47 层 4 路交错 V0/V1 快速 Sigmoid 就地门控乘（零中间张量分配，64K C=1 净提速 +10.8%） |
| `DLC_HY4_CACHE_POS_I32` | `1` | **[P3]** `HYV4FlashModel` / `HYV4DFlyModel` 单步 `pos_i32` 单次转换缓存（47+12 层 59 次 cast 压至 2 次，FULL 图安全） |
| `DLC_HY4_DSA_VERIFY_SPLITKV` | `1` | **[P4]** `hy4_dsa_verify_splitkv_576`：64K DSA Verify 双 XYS Split-KV + CMEM 合并（`4≤t_q≤12` 1.14×–1.50×，`12<t_q<32` 自动切 `bitmap_union bq=12`） |
| `DLC_HY4_FLASH_SWA_DECODE` | `1` | **[P4]** 统一 30 层 SWA Decode/Verify 走升级版 `hy4_swa_prefill_576`（含图捕获与零长保护）并跳过 SWA 层无效 `indexer`（1.43×–1.70×） |
| `DLC_HY4_MLA_Q_ABSORB_CAT` | `1` | **[P4]** `hy4_mla_q_absorb_cat_576`：47 层融合 `q.split + bmm(q_nope, W_UK_T) + cat(ql_nope, q_pe)`（`T≤256` 1.57×–2.45×） |
| `DLC_HY4_SYNC_SPEC_PREPARE` | `1` | **[P4]** `hy4_sync_spec_prepare`：同步 `O2` 下 5 次小张量 H2D 合并为 1 次打包 H2D + 单核解包（`-2.3 to -2.8 ms/step`） |
| `DLC_HY4_GREEDY_LOCAL_ARGMAX` | `1` | **[P4]** Target Greedy 局部 Argmax（用 48B 跨卡同步替代全词表 FP32 Logits AllGather，精确 FP32 逐字一致） |
| `DLC_HY4_DFLY_BF16_LM_HEAD` | `1` | **[P4]** DFly 5 层草稿 `lm_head` 使用 BF16 列主序缓存权重（Target 保持 FP32，1.87×） |
| `DLC_HY4_AR_IHC_FUSE` | `1` | **[P4]** `hy4_allreduce_ihc_sandwich_3072`：79 处 TP 边界融合 2-hop CMEM AllReduce + Sandwich RMSNorm + 向量 FMA iHC（`1≤T≤32`, 1.23×–1.60×，跨 8 卡 0 比特差） |
| `DLC_HY4_FUSED_GATED_MLA` | `0` | 默认关闭（该核采用行主序+固定 `ah=16` 分块，实测慢于列主序 GEMM + `fused_sigmoid_gate_mul`） |
| `DLC_DFLY_STATS` | `0` | 设为 `1` 时在进程退出打印 DFly 真实接受率与逐位置接受率（**注意：开启会引入每步 D2H 同步，正式压测请保持 `0`**） |
| `DLC_PROFILE_DECODE` | `0` | 设为 `1` 时开启单步模块级耗时统计（仅调试用） |

### 3.3 FP8 显存压缩与高并发扩展开关（默认关闭 `0`，按需组合启用）

FP8 专题新增三项**彼此独立、即插即用（无需离线重转模型权重）**的开关，详见《[Hy4-flash-Mix_TYD_FP8优化专题技术报告_2026-12-29.md](Hy4-flash-Mix_TYD_FP8优化专题技术报告_2026-12-29.md)》：

| 环境变量 | 默认值 | 说明与 8×TYD 实测收益 |
|---|---|---|
| `DLC_HY4_FP8_ENGRAM` | `0` | **[FP8 Pillar A]** 在线将 2 层超大 Engram 表量化打包为四行零 padding FP8 E4M3FN：单卡模型显存 **`30.2 → 22.47 GiB`（省 7.73 GiB/卡、整机省 61.8 GiB）**，KV 容量 `+27.5%`（64K 并发 `3.34×`），C=4 吞吐反超 BF16（`105.0 tok/s`） |
| `DLC_HY4_FP8_INDEXPOOL` | `0` | **[FP8 Pillar C]** 将 12 层 IndexPool 压缩为 `int32[B, 17, 128]`（`8,704 B/块`，**15.06× 压缩**），且与 256-token 前缀缓存块严格 1:1 对齐（修复 BF16 256-row 潜在前缀块覆盖问题），兼容 VL 3D MRoPE；叠加 Pillar A 达 `3.62×` 64K 并发且 C=1/C=2 更优 |
| `DLC_HY4_FP8_KV` | `0` | **[FP8 Pillar B]** 开启单张量 Hybrid FP8 MLA KV Cache（`int32[B, 328, 128]`，`167,936 B/块`，**2.341× 压缩**，512 维 NoPE FP8 + 64 维 RoPE 100% 无损 BF16）；叠加 Pillar A+C 实现 **`3.12×` 总 KV 容量（543,650 tokens / 4,721 blocks，64K 并发 `8.17×`）**，解锁 8 路 64K 并发 **`174.02 tok/s`**！ |

> **选型速览（详见第 4.0 节决策矩阵与完整启动命令）**：
> - **极速单路低延迟（C=1–2，显存充裕）** → 全关 `0/0/0`（纯 BF16，**方案 A / C1**），同并发单速最快。
> - **C=1–4 省显存 + 零 Prefill 降速 + 严格前缀安全** → `DLC_HY4_FP8_ENGRAM=1 DLC_HY4_FP8_INDEXPOOL=1`（或单开 `ENGRAM=1`，**方案 C2**），KV +28%~38%，A 档 C=4 `105.0 tok/s` 反超 BF16。
> - **C=4–8+ 高并发 / 64K–128K 超长上下文峰值吞吐** → 三开 `1/1/1`（**方案 D / E**），KV 容量暴增 **3.12×（`8.17×` 64K）**，C=8 达 **`174.0 tok/s`（1.69× BF16 峰值）**。

---

## 4. `vllm serve` 分场景生产部署方式

> **重要**：请始终先 `cd /tmp`（或任意非源码根目录）再启动服务，避免 Python 误导入未编译的源码目录。

### 4.0 场景选型总决策矩阵（按延迟 / 并发 / 上下文长度 / 显存需求一眼选型）

Hy4-flash-Mix 在 8×TYD 上提供两个正交选型维度：**① 调度与投机模式（DFly-5 同步 `O2` vs 非投机异步 `O3`）**、**② 精度与显存压缩档位（纯 BF16 vs FP8 Pillar A / A+C / A+B+C）**。不同业务场景请按以下矩阵选择对应部署方案：

| 场景方案 | 典型业务需求 | 投机与调度 | FP8 开关（`ENGRAM/KV/INDEXPOOL`） | 64K KV 容量（单机） | 速度 / 吞吐定位（8×TYD 实测） | 对应命令 |
|---|---|---|---|---|---|---|
| **方案 A** | 短/中上下文（≤8K）交互对话、Agent、VL 多模态，**C=1–8 极致单路低延迟** | DFly-5 + 同步 `O2` | 全关 `0/0/0`（BF16） | — | 单路最快（较非投机 C=1 +75%，C=4 +43%），支持图片/视频与概率采样 | [4.1 节](#41-方案-a短中上下文交互对话agentvl-多模态c18-低延迟) |
| **方案 B** | 短/中上下文 **高并发（C≥16）**、离线批量推理、极高温度随机采样 | 非投机 + 异步 `O3` | 默认 `0/0/0`（显存紧可开 `1/0/0`） | — | 无投机纠偏开销，短/中上下文峰值吞吐 `256–287 tok/s` | [4.2 节](#42-方案-b短中上下文高并发-c16离线批量吞吐) |
| **方案 C1** | **64K 长上下文极速低延迟档**（C=1–2 或 95% 共享前缀 C=1–4，显存充裕） | DFly-5 + 同步 `O2` | 全关 `0/0/0`（BF16） | `174,230 tok` (`2.62×`) | **同并发单速最快**：COLD `27.37s`、C=1 `53.3 tok/s`、C=2 `92.4 tok/s`、C=4 `102.9 tok/s` | [4.3 节](#43-方案-c164k-超长上下文极速低延迟档bf16c14) |
| **方案 C2** | **64K 长上下文均衡扩展 + 前缀安全档**（C=1–4，需更大 KV 缓存且零 Prefill 降速） | DFly-5 + 同步 `O2` | **`1/0/1`（Pillar A+C）**<br>或 `1/0/0`（仅 Pillar A） | `241,251 tok` (`3.62×`, +38.5%)<br>`222,020 tok` (`3.34×`, +27.5%) | COLD 零降速（`27.3s`）；`1/0/1` 严格 256-tok 前缀安全（C=1 `49.9` / C=2 `81.6`）；`1/0/0` 在 C=4 达 **`105.0 tok/s` 反超 BF16** | [4.4 节](#44-方案-c264k-超长上下文均衡省显存--前缀安全档fp8-ac-或-ac14) |
| **方案 D** | **64K–128K 超长上下文高并发 / 系统峰值吞吐首选**（C=4–8+、多路独立长文） | DFly-5 + 同步 `O2` | **`1/1/1`（Pillar A+B+C 全开）** | **`543,650 tok` (`8.17×`, 3.12× BF16!)** | 单卡模型直省 `7.73 GiB`，解锁 **C=6 `143.0 tok/s` / C=8 `174.0 tok/s`（1.69× BF16 峰值，零排队）**；64K 三针召回 100% | [4.5 节](#45-方案-d64k128k-超长上下文高并发峰值吞吐首选fp8-abcc48) |
| **方案 E** | **64K–128K 超长上下文超高并发批处理**（C≥16，追求离线总吞吐而非单路延迟） | 非投机 + 异步 `O3` | **`1/1/1`（Pillar A+B+C 全开）** | **`543,650 tok` (`8.17×`+)** | 兼顾 3.12× 极大 KV 容量与无投机开销的高并发吞吐（省去 ~1 GiB DFly 权重） | [4.6 节](#46-方案-e64k128k-超长上下文超高并发批处理非投机--fp8-abcc16) |

> **两大核心选型原理解析**：
> 1. **为何投机服务用 `--no-async-scheduling + O2`，而非投机服务用 `--async-scheduling + O3`？**
>    - **投机服务（DFly-5）**：P4 落地 `hy4_sync_spec_prepare`（打包消除同步 `O2` 5 次小 H2D 往返）、Target Greedy Local Argmax 与 79 处 `AR + iHC` 融合后，**`--no-async-scheduling` + `DLC_SYN_COPY_ASYNC=O2`** 已在 64K + 95% 命中场景下全面快于异步 `O3`（COLD `27.37s`、C=1 `53.34` / C=2 `92.42` / C=4 `102.91 tok/s` vs 异步 `O3` `27.29s` / `52.24` / `87.76` / `99.57 tok/s`），且 `N=5` 在全并发档位均优于 `N=3`，因此投机服务统一推荐 **同步 `O2` + `N=5`**。
>    - **非投机服务**：无 `use_async_spec_decode` 纠偏开销，每步仅产出 1 token，CPU 调度与输出回传占比更高；搭配 `--async-scheduling` + `DLC_SYN_COPY_ASYNC=O3`（pinned + 512B 对齐真异步 D2H）可将回传/调度与下一步 DLC 图完全重叠，最大化高并发吞吐。
> 2. **为何 TYD v2 上 BF16 与 FP8 需按并发场景分档？**
>    - TYD v2 芯片缺少硬件原生 `cvt.f8.f32` / FP8 MXU 指令，FP8 需经 4–5 条 VPU 位运算指令做 FTZ 软件反量化。
>    - 因此在 **低并发（C=1–2）且 KV 显存不吃紧** 时，纯 **BF16（方案 A / C1）** 单路速度最快（约快 6%–13%）；
>    - 在 **C=1–4 希望多出 +28%–38% KV 显存、零 Prefill 降速且杜绝 IndexPool 前缀块覆盖风险** 时，选 **FP8 A+C 或 A（方案 C2）**；
>    - 在 **高并发（C=4–8+）或 64K–128K 超长上下文受限于 KV 容量** 时，全开 **FP8 A+B+C（方案 D / E）** 仅以 ~10% 同并发延迟代价换取 **3.12× 总 KV 容量（543K tokens）**，把整机 64K 峰值吞吐从 `102.9 tok/s` 拉升至 **`174.0 tok/s（+69.1%）`**，且无需离线重转模型权重、精度零掉点。

---

### 4.1 方案 A（短/中上下文交互对话、Agent、VL 多模态，C=1–8 低延迟）

**适用场景**：交互式对话、Agent、图文/视频多模态推理及中小并发（C=1–8），追求极致单路低延迟。相比非投机模式，C=1 提速 **+75%**，C=4 提速 **+43%**，C=8 提速 **+34%**；同时完整支持贪心与概率采样混合批。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_DFLY_GRAPH=1 \
DLC_DFLY_STATS=0 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 8192 \
    --max-num-seqs 16 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

> **参数说明**：
> - `draft_sample_method="probabilistic"` 会自动兼容两类请求：批次全为 `temperature=0` 时自动走 **DFly FULL DLC 图回放**；批次含 `temperature > 0` 请求时自动走精确概率草稿采样 + 拒绝采样。若业务全为贪心解码，也可设为 `"greedy"`。
> - 若短/中上下文场景下希望释放 7.73 GiB/卡显存以容纳更多前缀缓存或更大 `--max-num-seqs`，可直接在上方环境变量中追加 `DLC_HY4_FP8_ENGRAM=1`（如需严格 256-token IndexPool 前缀隔离可再加 `DLC_HY4_FP8_INDEXPOOL=1`）。

---

### 4.2 方案 B（短/中上下文高并发 C≥16、离线批量吞吐）

**适用场景**：高并发在线流量（C≥16）、离线批量吞吐任务，以及极高温度/高随机熵生成场景（投机接受率偏低时），峰值吞吐可达 **256–287 tok/s**。该模式无投机纠偏开销，推荐开启 `--async-scheduling` 并搭配 `DLC_SYN_COPY_ASYNC=O3` 启用真正异步 D2H。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O3 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 8192 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

> 若短/中上下文并发需进一步拉高（例如 `--max-num-seqs 64+`）或需扩大前缀缓存池，可叠加 `DLC_HY4_FP8_ENGRAM=1 DLC_HY4_FP8_KV=1 DLC_HY4_FP8_INDEXPOOL=1` 将 KV 容量扩大至 3.12×。

---

### 4.3 方案 C1（64K 超长上下文极速低延迟档：BF16，C=1–4）

**适用场景**：64K 输入 + 512 输出 + 高比例共享前缀（如 95% 缓存命中），并发集中在 **C=1–2（最高 C=4）** 且对单路延迟与首字耗时（TTFT）要求最严苛的场景。纯 BF16 零反量化开销，实测 **COLD 64K `27.37s`、WARM C=1 `9.60s（53.3 tok/s）`、C=2 `11.08s（92.4 tok/s）`、C=4 `19.90s（102.9 tok/s）`**；单机 GPU KV 容量 `174,230 tokens`（`2.62×` 64K）。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_DFLY_GRAPH=1 \
DLC_DFLY_STATS=0 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 66560 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --no-async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

---

### 4.4 方案 C2（64K 超长上下文均衡省显存 + 前缀安全档：FP8 A+C 或 A，C=1–4）

**适用场景**：64K 并发 C=1–4，既希望 **零 Prefill 降速（COLD 64K `27.3s`）**、又希望额外释放 **`7.73 GiB/卡` 模型显存** 以扩容 KV 缓存（`+27.5% ~ +38.5%`，64K 并发 `3.34× ~ 3.62×`），同时在多请求分叉共享前缀时**彻底消除 BF16 IndexPool 非 1024-token 边界覆盖隐患**（`DLC_HY4_FP8_INDEXPOOL=1` 实现 1:1 256-token 块隔离）。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_DFLY_GRAPH=1 \
DLC_DFLY_STATS=0 \
DLC_HY4_FP8_ENGRAM=1 \
DLC_HY4_FP8_INDEXPOOL=1 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 66560 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --no-async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

> **微调选项**：
> - 上述 **Pillar A+C (`1/0/1`)** 实测 KV 容量 `241,251 tokens`（`3.62×` 64K），COLD `27.32s`，WARM C=1 `49.9 tok/s` / C=2 `81.6 tok/s` / C=4 `98.8 tok/s`，且前缀隔离最严格；
> - 若业务固定在 C=4 且追求该档最高吞吐，可去掉 `DLC_HY4_FP8_INDEXPOOL=1` 仅留 `DLC_HY4_FP8_ENGRAM=1`（**Pillar A `1/0/0`**），KV 容量 `222,020 tokens`（`3.34×` 64K），WARM C=4 达 **`105.0 tok/s`（反超全 BF16）**。

---

### 4.5 方案 D（64K–128K 超长上下文高并发 / 峰值吞吐首选：FP8 A+B+C，C=4–8+）

**适用场景**：**多路独立 64K 长文本并发（C=4–8）**、**128K 超长上下文**，或希望最大化单机总吞吐的生产集群。三支柱全开（`1/1/1`）无需离线重转模型权重，单卡模型显存降至 `22.47 GiB`，GPU KV 容量暴增 **3.12× 至 `543,650 tokens / 4,721 blocks`（`8.17×` 64K 并发）**；实测 8 路 64K 同批零排队达 **`174.02 tok/s`（C=6 `143.01 tok/s`）**，64K 三针召回率 100%。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_DFLY_GRAPH=1 \
DLC_DFLY_STATS=0 \
DLC_HY4_FP8_ENGRAM=1 \
DLC_HY4_FP8_KV=1 \
DLC_HY4_FP8_INDEXPOOL=1 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 66560 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 8 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --no-async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

> **扩展说明**：
> - **128K 超长上下文**：只需将 `--max-model-len` 调至 `131072`（仍可轻松容纳 `4×` 128K 并发）；
> - **开启 VL 图片/视频多模态**：去掉 `--limit-mm-per-prompt '{"image":0,"video":0}'` 即可（Pillar A+B+C 已完整通过图片 + 6 帧视频 3D MRoPE + 概率采样 + DFly FULL 图门禁验证）；
> - **为什么单卡显存可放心用到 0.90**：FP8 Pillar A 释放 `7.73 GiB` 模型显存后，KV 池在 `0.90` 利用率下即可达 `33.20 GiB/卡`（543K tokens）。

---

### 4.6 方案 E（64K–128K 超长上下文超高并发批处理：非投机 + FP8 A+B+C，C≥16）

**适用场景**：长上下文离线批量抽取/摘要/评测等 **C≥16 超高并发** 吞吐优先场景（不强依赖单路低延迟，且无需 DFly 草稿权重）。

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O3 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
DLC_HY4_FP8_ENGRAM=1 \
DLC_HY4_FP8_KV=1 \
DLC_HY4_FP8_INDEXPOOL=1 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm serve /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 66560 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 16 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-log-requests
```

---

### 4.7 服务启动验证与 API 冒烟测试

启动约需 ~2.5 分钟（权重加载 ~110s + DLC 图捕获 ~2–4s；启用 FP8 Engram 时加载期自动完成设备端在线量化打包，无需离线权重转换）。启动日志可核对关键显存指标：
- **BF16（`0/0/0`）**：单卡模型约 `30.2 GiB`，64K 下 GPU KV 约 `174,230 tokens`（`2.62×`）；
- **FP8 A+B+C（`1/1/1`）**：单卡模型降至 **`22.47 GiB`**，GPU KV 增至 **`543,650 tokens`（`4,721 blocks`，`8.17×` 64K）**。

出现 `Application startup complete` 后执行：

```bash
# 1) 健康检查 & 模型列表
curl -sf http://127.0.0.1:8000/health && echo "HEALTH OK"
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool

# 2) 文本对话（贪心）
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4-flash-Mix",
    "messages": [{"role": "user", "content": "用两句话介绍什么是投机解码。"}],
    "max_tokens": 128,
    "temperature": 0.0
  }' | python3 -m json.tool

# 3) 文本对话（概率采样）
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4-flash-Mix",
    "messages": [{"role": "user", "content": "Write a concise Python quicksort function."}],
    "max_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.9,
    "seed": 42
  }' | python3 -m json.tool

# 4) VL 多模态图片 API 验证
/root/workspace/.venv/bin/python -B - <<'PY'
import base64, io, json, urllib.request
import numpy as np
from PIL import Image

img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()

payload = {
    "model": "Hy4-flash-Mix",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Describe this image briefly."},
        ],
    }],
    "max_tokens": 64,
    "temperature": 0.0,
}
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=120) as r:
    resp = json.loads(r.read().decode())
print(resp["choices"][0]["message"])
PY
```

---

## 5. 功能 Smoke 回归测试指南

测试脚本位于本机 `/root/workspace/work-tests/hy4-flash/`（执行前请确保 8 卡空闲、无正在运行的 `vllm serve`）。

### 5.1 公共运行环境变量

```bash
cd /tmp
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_COPY_ASYNC=O2
export DLC_SYN_URING=0
export DLCCL_ORDERED_BF16_ALLREDUCE=1
export DLC_DFLY_GRAPH=1
export DLC_DFLY_STATS=1
export PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl
export VLLM_PLUGINS=dlc,dlc_patches
PY=/root/workspace/.venv/bin/python
```

### 5.2 逐项 Smoke 测试命令与验收标准

| 测试脚本 | 覆盖范围 | 运行命令 | 已验证验收标准 |
|---|---|---|---|
| `smoke_graph.py` | `FULL_DECODE_ONLY` 图捕获、Prefix Cache 命中、Chunked Prefill、Batch=4 | `$PY -B /root/workspace/work-tests/hy4-flash/smoke_graph.py` | 图捕获 ~1s / 0.02 GiB；`PREFIX2 cached 256`；`SHORT ~0.21s`、`CHUNKED ~0.55s`、`BATCH4 ~0.48s`；末尾打印 `DONE` |
| `smoke_dfly.py` | DFly-5 文本短/中/4K 长上下文（`HELLO32` / `P64_32` / `LONG4K`） | `$PY -B /root/workspace/work-tests/hy4-flash/smoke_dfly.py` | `HELLO32 ~1.23s`、`P64_32 ~0.82s`、`LONG4K ~2.78s`；末尾打印 `DONE` |
| `smoke_dfly_batch.py` | DFly-5 Batch=4 并发 + Prefix Cache 重复命中 | `$PY -B /root/workspace/work-tests/hy4-flash/smoke_dfly_batch.py` | `REPEAT cached 512 ~0.46s`；`accept_rate ~0.59`；末尾打印 `DONE` |
| `smoke_vl.py` | VL 图片、图片 Prefix Cache（同图 512 命中、换图 0 命中）、文本、视频 | `$PY -B /root/workspace/work-tests/hy4-flash/smoke_vl.py` | `IMG2 cached 512`、`IMGB cached 0`、`TXT2 cached 512`、`VIDEO_SQ` 正常输出；末尾打印 `DONE` |
| `smoke_dfly_vl_prob.py` | **综合验收**：DFly-5 + FULL 图 + VL 图片/前缀缓存/对话/视频 + 概率采样（`T=0.7, top_p=0.9`）+ 贪心/随机混合批 + VL 概率采样 | 同步：`$PY -B /root/workspace/work-tests/hy4-flash/smoke_dfly_vl_prob.py`<br>融合异步：`DLC_SYN_COPY_ASYNC=O3 DFLY_ASYNC=1 $PY -B /root/workspace/work-tests/hy4-flash/smoke_dfly_vl_prob.py` | 同步与融合异步 `O3` 均须全部断言通过并打印 `SMOKE_DFLY_VL_PROB_PASSED`（含 3D M-RoPE 零竞态核验） |
| `smoke_longctx.py` | 长上下文稀疏 DSA（4K / 8K / 16K / 32K，覆盖 P3 位图去重与 P4 稀疏路径） | `$PY -B /root/workspace/work-tests/hy4-flash/smoke_longctx.py --lengths 4096,8192,16384,32768 --max-model-len 36864 --max-num-batched-tokens 4096 --max-tokens 4` | 4K `~1.83s` / 8K `~3.21s` / 16K `~6.17s` / 32K `~12.53s`（最高 `~2,655 prefill tok/s`）；末尾打印 `DONE` |

### 5.3 FP8 专题门禁与跨模型零回归检查

如启用了 FP8 组合（方案 C2 / D / E）或修改了 KV 布局与共享算子库，建议执行以下两项验收：

1. **FP8 全功能 Smoke 验收**（在 5.1 节公共环境变量基础上追加 `export DLC_HY4_FP8_ENGRAM=1 DLC_HY4_FP8_KV=1 DLC_HY4_FP8_INDEXPOOL=1`）：
   - `$PY -B /root/workspace/work-tests/hy4-flash/smoke_dfly_vl_prob.py` → 须打印 `SMOKE_DFLY_VL_PROB_PASSED`（含 VL 图片 + 6 帧视频 3D MRoPE + 概率采样 + DFly FULL 图）；
   - `$PY -B /root/workspace/work-tests/hy4-flash/smoke_graph.py` → 非投机 FULL 图 + Prefix Cache + 混合批通过；
   - `$PY -B /root/workspace/work-tests/hy4-flash/smoke_longctx.py --lengths 4096,8192,16384,32768 --max-model-len 36864 --max-num-batched-tokens 1024 --max-tokens 4` → 4K–32K 分块 Prefill 全通过。
2. **纯 CPU 布局与跨模型隔离单测（无需占卡，耗时 ~50 秒）**：
   ```bash
   cd /root/workspace/vllm-cl
   PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
   VLLM_PLUGINS=dlc,dlc_patches \
   /root/workspace/.venv/bin/pytest -q \
     tests/test_hy4_fp8_cache_layout.py \
     tests/test_group_owned_zeroing.py \
     tests/test_kpool_*.py \
     tests/test_glm5_kv_grouping_dlc.py \
     tests/test_glm5_kpool_*.py \
     tests/test_glm53_*.py \
     tests/test_mla_indexer_graph_buffer.py
   ```
   预期基线：**442 passed, 0 failed**（Hy4 FP8 布局、GLM5/GLM5.3 分组与 KPool 隔离全部零回归）。

---

## 6. `vllm bench` 性能压测命令大全

> **压测前重要提醒（关于 DFly 投机解码的数据集选择）**：  
> - `vllm bench serve --dataset-name random` 生成的是完全均匀随机的乱码 token，**任何投机解码模型在纯随机乱码上都无法预测下一个 token**，因此 `random` 数据集测 DFly 时接受率会跌至接近 0%，**不代表真实业务性能**。  
> - 评估 **DFly-5 真实在线吞吐与加速比**，请务必使用自然语言数据集（`sharegpt` / `custom` JSONL / `speed_bench` / 真实业务对话样本）；  
> - `random` 数据集仅适合评估 **非投机模式** 或 **长上下文 Prefill TTFT**。

以下所有命令均默认已按第 4 节启动 `vllm serve` 于 `127.0.0.1:8000`（且 `DLC_DFLY_STATS=0`）。

### 6.1 准备自定义自然语言压测集（零外部依赖，推荐测 DFly-5）

先一键生成一个 64 条涵盖中英文问答、代码生成、数学推理的 JSONL 文件 `/tmp/hy4_nl_bench.jsonl`：

```bash
/root/workspace/.venv/bin/python -B - <<'PY'
import json
base = [
    "Explain how speculative decoding accelerates large language model inference and why it preserves exact output distribution.",
    "Write a clean Python implementation of quicksort and mergesort with type annotations, docstrings, and time complexity analysis.",
    "请详细解释大语言模型中的 KV Cache、PagedAttention 以及 Multi-Head Latent Attention (MLA) 的原理与显存收益。",
    "Solve step by step: A train leaves station A at 60 km/h. Another train leaves station B 300 km away at 90 km/h heading toward A. At the same time a bird flies back and forth at 120 km/h until they meet. How far does the bird fly?",
    "Design a high-concurrency rate limiter in Go using the token bucket algorithm and explain thread safety.",
    "对比稀疏注意力（DSA）与滑动窗口注意力（SWA）在 64K 长上下文推理中的计算复杂度与召回权衡。",
    "Implement an LRU Cache in C++17 with O(1) get and put operations using std::list and std::unordered_map.",
    "总结 Transformer 模型中 RoPE 旋转位置编码与 M-RoPE 在多模态视频理解中的作用机制。",
]
with open("/tmp/hy4_nl_bench.jsonl", "w", encoding="utf-8") as f:
    for i in range(64):
        f.write(json.dumps({"prompt": f"[Case #{i}] {base[i % len(base)]}"}, ensure_ascii=False) + "\n")
print("Generated /tmp/hy4_nl_bench.jsonl (64 prompts)")
PY
```

### 6.2 在线服务并发梯度压测（自然语言 — 适用于 DFly-5 与非投机对比）

分别在并发 `1 / 4 / 8 / 16` 下测量 TTFT、TPOT、ITL、E2EL（P50/P90/P99）及系统总吞吐：

```bash
export PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl
export VLLM_PLUGINS=dlc,dlc_patches
mkdir -p /tmp/bench_results

for CONC in 1 4 8 16; do
    NP=$((CONC * 4))
    [ "$NP" -lt 8 ] && NP=8
    /root/workspace/.venv/bin/vllm bench serve \
        --backend openai-chat \
        --endpoint /v1/chat/completions \
        --host 127.0.0.1 \
        --port 8000 \
        --model /data/models/Hy4-flash-Mix \
        --served-model-name Hy4-flash-Mix \
        --trust-remote-code \
        --dataset-name custom \
        --dataset-path /tmp/hy4_nl_bench.jsonl \
        --custom-output-len 256 \
        --num-prompts "$NP" \
        --num-warmups 2 \
        --max-concurrency "$CONC" \
        --request-rate inf \
        --temperature 0.0 \
        --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,90,99 \
        --save-result \
        --result-dir /tmp/bench_results \
        --result-filename "nl_c${CONC}.json"
done
```

> 若本地有 ShareGPT 数据集（如 `ShareGPT_V3_unfiltered_cleaned_split.json`），可将 `--dataset-name custom --dataset-path ... --custom-output-len 256` 替换为：
> `--dataset-name sharegpt --dataset-path /path/to/ShareGPT.json --sharegpt-output-len 256`。

### 6.3 概率采样在线压测（`temperature=0.7, top_p=0.9`）

```bash
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench serve \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --host 127.0.0.1 \
    --port 8000 \
    --model /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dataset-name custom \
    --dataset-path /tmp/hy4_nl_bench.jsonl \
    --custom-output-len 256 \
    --num-prompts 16 \
    --num-warmups 2 \
    --max-concurrency 4 \
    --request-rate inf \
    --temperature 0.7 \
    --top-p 0.9 \
    --seed 42 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,99
```

### 6.4 定长输入/输出与长上下文 Prefill 压测（`random` 数据集 — 适合测非投机吞吐与长上下文 TTFT）

```bash
# 短/中上下文并发吞吐（1024 in / 256 out，C=16，推荐在方案 B 非投机异步服务上运行）
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench serve \
    --backend openai \
    --endpoint /v1/completions \
    --host 127.0.0.1 \
    --port 8000 \
    --model /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 256 \
    --random-range-ratio 1.0 \
    --num-prompts 32 \
    --num-warmups 2 \
    --max-concurrency 16 \
    --request-rate inf \
    --temperature 0.0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,99

# 长上下文 Prefill TTFT（4096 in / 32 out，C=1）
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench serve \
    --backend openai \
    --endpoint /v1/completions \
    --host 127.0.0.1 \
    --port 8000 \
    --model /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dataset-name random \
    --random-input-len 4096 \
    --random-output-len 32 \
    --random-range-ratio 1.0 \
    --num-prompts 5 \
    --num-warmups 1 \
    --max-concurrency 1 \
    --request-rate inf \
    --temperature 0.0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,e2el
```

### 6.5 Prefix Cache 命中压测（`prefix_repetition`）

```bash
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench serve \
    --backend openai \
    --endpoint /v1/completions \
    --host 127.0.0.1 \
    --port 8000 \
    --model /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dataset-name prefix_repetition \
    --prefix-repetition-prefix-len 1024 \
    --prefix-repetition-suffix-len 128 \
    --prefix-repetition-num-prefixes 2 \
    --prefix-repetition-output-len 128 \
    --num-prompts 16 \
    --max-concurrency 4 \
    --temperature 0.0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,e2el
```

### 6.6 VL 多模态在线服务压测（`random-mm`）

```bash
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench serve \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --host 127.0.0.1 \
    --port 8000 \
    --model /data/models/Hy4-flash-Mix \
    --served-model-name Hy4-flash-Mix \
    --trust-remote-code \
    --dataset-name random-mm \
    --random-input-len 128 \
    --random-output-len 64 \
    --random-mm-base-items-per-request 1 \
    --random-mm-limit-mm-per-prompt '{"image":1,"video":0}' \
    --random-mm-bucket-config '{(256,256,1):1.0}' \
    --num-prompts 12 \
    --num-warmups 2 \
    --max-concurrency 4 \
    --temperature 0.0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,e2el
```

### 6.7 离线批量吞吐压测（`vllm bench throughput`）

不启动 HTTP 服务，直接测量引擎纯离线吞吐：

```bash
cd /tmp
VLLM_USE_DLC_COL_MAJOR_MATMUL=1 \
DLC_SYN_GRAPH_CACHE=1 \
DLC_SYN_COPY_ASYNC=O2 \
DLC_SYN_URING=0 \
DLCCL_ORDERED_BF16_ALLREDUCE=1 \
PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/vllm bench throughput \
    --model /data/models/Hy4-flash-Mix \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --max-model-len 4096 \
    --max-num-seqs 16 \
    --gpu-memory-utilization 0.85 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --dataset-name random \
    --input-len 512 \
    --output-len 128 \
    --num-prompts 32
```

### 6.8 64K 共享前缀高并发压测（对标方案 C1 / C2 / D）

在已按 **方案 C1 / C2（C=1–4）** 或 **方案 D（C=1–8）** 启动 64K 服务后，可用以下 `prefix_repetition` 压测命令复现 64K 输入（~95% 共享前缀 `62,208 tok` + 独立后缀 `3,306 tok`）+ `512` 输出的并发梯度：

```bash
export PYTHONPATH=/root/workspace/vllm:/root/workspace/vllm-cl
export VLLM_PLUGINS=dlc,dlc_patches

# 方案 C1 / C2 测 CONC="1 2 4"；方案 D (FP8 A+B+C) 可直接扩测 CONC="1 2 4 6 8"
for CONC in 1 2 4 6 8; do
    /root/workspace/.venv/bin/vllm bench serve \
        --backend openai \
        --endpoint /v1/completions \
        --host 127.0.0.1 \
        --port 8000 \
        --model /data/models/Hy4-flash-Mix \
        --served-model-name Hy4-flash-Mix \
        --trust-remote-code \
        --dataset-name prefix_repetition \
        --prefix-repetition-prefix-len 62208 \
        --prefix-repetition-suffix-len 3306 \
        --prefix-repetition-num-prefixes 1 \
        --prefix-repetition-output-len 512 \
        --num-prompts "$CONC" \
        --num-warmups 1 \
        --max-concurrency "$CONC" \
        --request-rate inf \
        --temperature 0.0 \
        --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el
done
```

> **提示**：`prefix_repetition` 为合成重复序列，如需评估自然语言 64K 真实 DFly-5 接受率与三针大海捞针召回，请使用包含真实自然语言 64K 文档前缀的自定义 JSONL（与第 7.2 / 7.3 节口径一致）。

---

## 7. 8×TYD 实测参考性能基线（供部署验收对标）

### 7.1 短/中上下文与 VL 实测基线（方案 A vs 方案 B）

部署完成后，如实测指标接近以下数值即表示全部融合算子、列主序 GEMM、Synapse 图缓存及 DFly 全图均已正确生效：

| 测试项 | 非投机异步全图（方案 B） | **DFly-5 满血全图（方案 A）** |
|---|---:|---:|
| **`vllm serve` Greedy C=1**（128 tok） | 26.79 tok/s（TPOT 36.2 ms, TTFT 179 ms） | **46.85 tok/s**（TPOT **20.6 ms**, TTFT **109 ms**） |
| **`vllm serve` Greedy C=4**（128 tok） | 80.00 tok/s（20.00/req, TPOT 47.9 ms） | **114.19 tok/s**（28.55/req, TPOT **30.1 ms**） |
| **`vllm serve` Greedy C=8**（128 tok） | 129.10 tok/s（16.14/req, TPOT 59.2 ms） | **172.62 tok/s**（21.58/req, TPOT **37.4 ms**） |
| **`vllm serve` Greedy C=16**（128 tok） | **256.61 tok/s**（16.04/req, TPOT 57.8 ms） | 226.38 tok/s（14.15/req, TPOT 60.1 ms） |
| **`vllm serve` 概率采样 C=1 / C=4**（`T=0.7, top_p=0.9`） | 26.01 / 77.48 tok/s | **30.96 / 82.90 tok/s** |
| **`vllm serve` 3K 长提示 TTFT**（3,233 tok） | — | **1.55 s**（2,089 prefill tok/s） |
| **`vllm serve` VL 图片 API** | TTFT 343.0 ms, TPOT 39.8 ms | TTFT **340.5 ms**, TPOT **34.2 ms** |
| **离线 Decode B=1 / B=8 / B=16** | 30.38 / **177.80** / **287.29** tok/s | **47.79**（最高 60.05）/ 168.22 / 228.79 tok/s |
| **离线长上下文 Prefill（4K / 8K / 16K / 32K，P3 后）** | **1.83 s / 3.21 s / 6.17 s / 12.53 s**（最高 **2,655 tok/s**，较 P2 +15.7% / 较 M10 +52%） | 4K DFly **2.78 s** |
| **DFly 真实接受率（自然语言 / VL+概率）** | — | **35.41%**（64K `mean=1.77`）/ **42.61%**（VL+概率 `mean=2.13`） |

### 7.2 64K 输入 + 95% 共享前缀命中 + 512 输出（M10 → P0+P1 → P2 → P3 → P4 BF16 演进基线）

所有请求共享同一份 ~62,208 tokens 前缀 KV（独立后缀 ~3,306 tokens），`chunk=4096`，零 Profiler 开销（`BENCH_PROF=0`），均在 DFly-5 下实测：

| 压测项 | M10 基线 | P0+P1 同步 | P2+main 同步 `O2` | P3 同步 `O2` | **P4 融合异步 `O3`** | **P4 同步 `O2`（方案 C1，当前 BF16 最优）** | P4 相对 M10 累计提升 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **COLD 64K Prefill**（65,515 in + 16 out） | `44.46 s` | `34.41 s` | `31.33 s` | `27.40 s` | `27.29 s` | **`27.37 s`** | **-17.09 s（-38.4%）** |
| **WARM C=1**（95% 命中 + 512 out） | `17.48 s`（`29.3`） | `12.88 s`（`39.7`） | `11.33 s`（`45.2`） | `11.09 s`（`46.2`） | `9.80 s`（`52.2`） | **`9.60 s`（`53.3 tok/s`）** | **+82.1%** |
| **WARM C=2**（95% 命中 + 1024 out） | `19.84 s`（`51.6`） | `15.76 s`（`65.0`） | `12.88 s`（`79.5`） | `14.00 s`（`73.1`） | `11.67 s`（`87.8`） | **`11.08 s`（`92.4 tok/s`）** | **+79.1%** |
| **WARM C=4**（95% 命中 + 2048 out） | `31.68 s`（`64.7`） | `25.46 s`（`80.4`） | `23.05 s`（`88.8`） | `20.59 s`（`99.5`） | `20.57 s`（`99.6`） | **`19.90 s`（`102.9 tok/s`）** | **+59.2%** |

> **P4 同步 vs 异步结论**：P4 落地 `hy4_sync_spec_prepare`、Split-KV DSA Verify、Flash-SWA 统一 Decode、MLA Q Absorb+Cat 与 79 处 `AR + iHC Sandwich` 通算融合后，**同步 `O2`（`--no-async-scheduling` + `N=5`）已在 C=1 / C=2 / C=4 全档位全面反超异步 `O3`**，成为所有 DFly 投机方案（方案 A / C1 / C2 / D）的默认推荐调度模式。

### 7.3 FP8 专题 8×TYD 实测容量与 64K 高并发对照（Sync `O2` + DFly-5）

| 配置（`ENGRAM/KV/INDEXPOOL`） | 对应部署方案 | 模型显存/卡 | GPU KV 容量 | 64K 最大并发 | COLD 64K | WARM C=1 | WARM C=2 | WARM C=4 | WARM C=6 | WARM C=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 P4 (`0/0/0`)** | 方案 C1 | ~30.20 GiB | 174,230 tok | `2.62×` | 27.37 s | **9.60 s (53.3)** | **11.08 s (92.4)** | 19.90 s (102.9) | 无法同批 | 无法同批 |
| **Pillar A (`1/0/0`)** | 方案 C2（极简） | **22.47 GiB** | 222,020 tok | `3.34×` (+27.5%) | **27.27 s** | 10.41 s (49.2) | 12.80 s (80.0) | **19.51 s (105.0)** | — | — |
| **Pillar A+C (`1/0/1`)** | 方案 C2（推荐） | **22.47 GiB** | 241,251 tok | `3.62×` (+38.5%) | **27.32 s** | 10.26 s (49.9) | 12.55 s (81.6) | 20.72 s (98.8) | — | — |
| **Pillar A+B+C (`1/1/1`)** | **方案 D** | **22.47 GiB** | **543,650 tok** | **`8.17×` (3.12×)** | 32.04 s | 10.82 s (47.3) | 12.82 s (79.9) | 22.25 s (92.0) | **21.48 s (143.0)** | **23.54 s (174.0)** |

> **速度与容量验收参考**：
> - **低并发（C=1–2）单路极速**：以 **BF16（方案 C1）** 最快（`53.3 / 92.4 tok/s`）；
> - **C=1–4 均衡扩容与前缀安全**：**FP8 A / A+C（方案 C2）** Prefill 零降速（`27.3s`），KV 增加 `+27.5%~+38.5%`，A 档 C=4 `105.0 tok/s` 反超 BF16；
> - **高并发（C=4–8+）与 128K 长文**：**FP8 A+B+C（方案 D）** 以约 ~10% 同并发延迟换取 **3.12× 总 KV 容量**，将 64K 整机峰值吞吐从 `102.9 tok/s` 提至 **`174.0 tok/s（+69.1%）`**，且 64K 三针召回 100%。

---

## 8. 常见问题排查与回退方案

### 8.1 常见部署问题速查

1. **启动报 `Free memory on device dlc:X is less than desired GPU memory utilization`**
   - 原因：上次服务异常退出有残留 `VLLM::Worker` 进程占用 HBM。
   - 解决：检查并清理残留进程，确认 8 卡显存归零后再启动：
     ```bash
     ps -ef | grep -E "VLLM::|EngineCore|vllm serve|openai\.api_server" | grep -v grep
     # 确认 PID 后 kill -9，再用 2.4 节脚本确认 8 卡均 free ~63.87 GiB
     ```
2. **吞吐远低于基线（如 B=1 仅 ~6–15 tok/s）**
   - 检查是否漏设 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1` 和 `DLC_SYN_GRAPH_CACHE=1`；
   - 检查启动日志是否出现 `Graph capturing finished in ...` 以及 `Captured ... FULL DLC graphs for DFly draft`；
   - 检查是否未关闭 `DLC_DFLY_STATS=1`（开启统计会每步触发 D2H 同步）；
   - 检查压测 DFly 时是否误用了 `--dataset-name random`（请改用自然语言数据集）。
3. **导入报 `No module named 'vllm_cl.vllm_cl_C'` 或缺少 `torch.ops._C_dlc.hy4_*`**
   - 原因：未在当前 `vllm-cl` 目录编译 C++ 扩展，或运行目录正好在 `/root/workspace/vllm` 导致 Python 优先导入了未编译源码目录。
   - 解决：按 2.3 节执行 `setup.py build_ext --inplace`（或重打 wheel），并始终先 `cd /tmp` 再启动服务。
4. **运行时报 `convert_req_index_to_global_index() takes from 3 to 4 positional arguments but 5 were given`**
   - 原因：容器内 `pytorch`（`torch-cl`）版本落后于 rebased 后的 `vllm-cl`/`DLC_Custom_Kernel`（旧版 `17c895e853` 缺少上游 `#2346` 的 5 参 ABI）。
   - 解决：按 2.1 节第 4 步将 `/root/workspace/pytorch` fast-forward 至 `origin/main`（`>= f9a6e4dad8`），在 `build/` 目录执行 `ninja -j $(nproc) install` 增量安装 Release 版 PyTorch，然后按 2.3 节重编 `vllm_cl_C`。
5. **验证 DFly 实际接受率**
   - 临时加 `DLC_DFLY_STATS=1` 跑一小批真实对话请求后优雅退出服务（`kill -TERM`），日志末尾会打印类似：
     `[DLC-DFLY] steps=... reqs=... drafted=... accepted=... accept_rate=0.3386 mean_accepted=1.69 pos_accept=[0.6818, 0.447, 0.2866, 0.1509, 0.1269]`。
6. **设备卡死或异常退出后的标准软复位流程**
   - 若 `kill -9` 后设备仍报异常或驱动挂起，先清理全部占卡进程再执行全卡软复位：
     ```bash
     lsof -t /dev/cltech* | xargs -r kill -9
     cltechpd_clnt -s --full
     ```
7. **开启 FP8 后低并发速度略低于 BF16 或大幅偏慢**
   - TYD v2 无原生硬件 FP8 指令，**C=1–2 低并发下 `DLC_HY4_FP8_KV=1` 略慢于 BF16（约 10%）属硬件预期**；若仅跑低并发请按 4.0 节改用 **方案 C1（纯 BF16）** 或 **方案 C2（仅开 `ENGRAM`/`INDEXPOOL`）**，高并发/大上下文（C=4–8+）再开 **方案 D（`1/1/1`）** 释放 3.12× 容量与 174 tok/s 峰值吞吐；
   - 若实测慢于第 7.3 节基线 20% 以上，请重点检查是否漏设 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1`、`DLC_SYN_GRAPH_CACHE=1`、`DLC_SYN_URING=0` 或未关闭 `DLC_DFLY_STATS=0`。

### 8.2 运行时单点回退（无需重编代码）

- 关闭全图回退 eager：将 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 替换为 `--enforce-eager`
- 单独关闭 DFly 图回放：`DLC_DFLY_GRAPH=0`
- 单独关闭某个 Hy4 融合算子：`DLC_HY4_FUSED_IHC=0` / `DLC_HY4_FUSED_INDEXER=0` / `DLC_HY4_FUSED_WINDOW=0` / `DLC_HY4_FUSED_ENGRAM=0` / `DLC_HY4_DLC_ENGRAM_HASH=0` / `DLC_HY4_FAST_LM_HEAD=0`
- 单独关闭 P0/P1 新增优化：`DLC_HY4_SWA_GLOBAL_CACHE=0` / `DLC_HY4_FAST_ROUTER=0` / `DLC_HY4_FUSED_DFLY_EH=0` / `DLC_HY4_GLOBAL_INDEXPOOL=0` / `DLC_HY4_FUSED_IHC_BOUNDARY=0` / `DLC_HY4_FUSED_DFLY_PREP=0` / `DLC_HY4_FLASH_SWA_PREFILL=0`
- 单独关闭 P2 新增优化：`DLC_HY4_FAST_SPEC_PREP=0` / `DLC_HY4_DFLY_GRAPH_PREP=0` / `DLC_HY4_DFLY_SHARED_KV=0` / `DLC_HY4_DSA_MULTI_QUERY=0` / `DLC_HY4_INDEXPOOL_V2=0` / `DLC_HY4_MOE_PREFILL_PERMUTE=0` / `DLC_HY4_FUSED_ASYNC_SPEC=0`
- 单独关闭 P3 新增优化：`DLC_HY4_FUSED_SANDWICH_IHC=0` / `DLC_HY4_ENGRAM_HASH_V2=0` / `DLC_HY4_ASYNC_PREFILL_CPU_ENGRAM=0` / `DLC_HY4_MERGE_ASYNC_D2H=0` / `DLC_HY4_DSA_BITMAP_UNION=0` / `DLC_HY4_FUSED_MLA_QKV_NORM=0` / `DLC_HY4_FUSED_SIGMOID_GATE_MUL=0` / `DLC_HY4_CACHE_POS_I32=0`
- 单独关闭 P4 新增优化：`DLC_HY4_DSA_VERIFY_SPLITKV=0` / `DLC_HY4_FLASH_SWA_DECODE=0` / `DLC_HY4_MLA_Q_ABSORB_CAT=0` / `DLC_HY4_SYNC_SPEC_PREPARE=0` / `DLC_HY4_GREEDY_LOCAL_ARGMAX=0` / `DLC_HY4_DFLY_BF16_LM_HEAD=0` / `DLC_HY4_AR_IHC_FUSE=0`
- 单独关闭 FP8 专题开关（默认全 `0`）：`DLC_HY4_FP8_ENGRAM=0` / `DLC_HY4_FP8_KV=0` / `DLC_HY4_FP8_INDEXPOOL=0`
- 关闭 DFly 投机解码：去掉 `--speculative-config`
- 算子库紧急回退：
  ```bash
  cp -f /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so.bak.<日期> \
        /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so
  ```
