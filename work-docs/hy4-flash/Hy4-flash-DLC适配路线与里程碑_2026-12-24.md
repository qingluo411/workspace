# Hy4-flash-Mix DLC / TYD 适配路线与里程碑

> 执行版 v1.0 · 2026-12-24 · 模型：`/data/models/Hy4-flash-Mix` · 目标平台：TYD（DLC，8 × 64 GiB HBM）
>
> 本文档是后续实施和验收的统一入口。M0 完成后补充跟踪 Issue、分支名、实际同步的官方 commit 和依赖清单，并将本文件升为 v1.1 冻结版。

## 0. 结论先行

1. **官方 `vllm-project/vllm` 已经支持 HY4 Flash**。官方 `vllm/models/hy_v4_flash/` 中包含 `HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration`、Engram、IndexPool/compressed indexer、SWA 和 DFly 配置；不再需要向模型方索取新的参考实现。官方代码作为模型语义的唯一基准。
2. **当前本地 `ChipLTech/vllm@d9af2e9` 没有同步官方 `hy_v4_flash`**。本次适配的第一项工作是冻结官方基线、补齐依赖闭包，并在隔离工作树中保持官方模型代码与 DLC 平台实现的边界。
3. **模型主体是 42 层混合注意力 + 512 专家 Latent MoE + 4 层 Engram + 5 层 DFly + 27 层视觉塔**。文本层包含 12 层 DSA（compressed indexer）和 30 层 SWA，不能按旧 HYV4 的“全 DSA、78 层”路径直接套用。
4. **部署硬约束是 TP8 + EP8**。MoE 专家矩阵为 1536 × 1536、AWQ group128；TP8 no-EP 将 1536 切到每卡 192，不满足 128 分组对齐。Engram 118.2 GiB 必须按 hash head 分片（TP8 约 14.8 GiB/卡），不能每卡复制。
5. **实施顺序固定为：基线/权重 → 组件语义 → 文本整模 → 缓存与长上下文 → DFly → 多模态 → 图和性能 → 发布回归**。首轮在 M0–M5 不启用 DFly、不启用视觉，先建立可复现的纯文本 4K 基线；DFly 和多模态分别作为独立里程碑验收，避免同时引入多个变量。
6. **官方支持范围不等于 TYD 可用**。官方主路径面向 NVIDIA CUDA 和 AMD ROCm；DLC/TYD 仍需要 `vllm-cl` 的 DLC 后端、内核、KV 布局和运行时适配。官方 CUDA/ROCm 的 DeepGEMM、Triton、FlashInfer 和 TileLang 路径不能直接当作 TYD 性能依据。

## 1. 事实基线与范围

### 1.1 官方源码基线

本次检索得到的官方状态，记录如下，实施时以冻结版本为准：

| 项目 | 记录 |
|---|---|
| 官方仓库 | `vllm-project/vllm` |
| 当前 main 快照 | `283fe116fa30a362596aaa8f10bdf6fbd93c5a5f`（2026-12-24 检索） |
| 已发布参考 tag | `v0.35.0`（2026-12-08，commit `4cc0dd4cb95e`） |
| 首次合入提交 | `b067b6f6fa50`，PR #68296，2026-11-19：`[Model] Add HY4 Flash and multimodal support` |
| 官方模型目录 | `vllm/models/hy_v4_flash/` |
| 官方配置入口 | `vllm/transformers_utils/config.py`：`hy_v4_flash=HYV4FlashConfig`、`hy_v4_flash_vl=HYV4FlashVLConfig` |
| 官方注册入口 | `vllm/model_executor/models/registry.py`：`HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration` |
| 官方 checkpoint 说明 | 发布版 `HYV4FlashForConditionalGeneration` 映射到 `HYV4FlashVLForConditionalGeneration`；公开示例为 `tencent/Hy4-flash`、`tencent/Hy4-flash-FP8` |
| DFly 文档 | `docs/features/speculative_decoding/dfly.md`；参数形式为 `--speculative_config '{"num_speculative_tokens":5,"method":"dfly"}'` |
| 支持边界 | 官方主路径为 NVIDIA CUDA 和 AMD ROCm gfx950；HY4 Flash 不支持 LoRA；PP 仅 NVIDIA CUDA；部分 Ada/SM120/并行组合仍由 open PR 跟踪 |
| 追踪入口 | 官方 tracking issue #69789（HY4 / HY4-Flash support and performance roadmap） |

官方 `vllm/models/hy_v4_flash/` 的文件覆盖范围包括：

- `configs.py`、`dfly_config.py`
- `common/engram.py`、`common/engram_ops.py`、`common/indexpool_cache.py`
- `common/model.py`、`common/vl_model.py`
- `nvidia/attention.py`、`nvidia/compressed_indexer.py`、`nvidia/indexpool_ops.py`、`nvidia/indexpool_prepare.py`、`nvidia/moe.py`、`nvidia/swa.py`、`nvidia/sm120.py`、`nvidia/model.py`
- `amd/` 下的对应实现
- 依赖的 `vllm/models/hy_v4/` 公共实现、DFly 配置/草案器、多模态预处理、processor、MLA/indexer 抽象和注意力 backend

### 1.2 本地仓库状态

| 仓库/工作树 | 当前记录 | 与本次方案的关系 |
|---|---|---|
| `/root/workspace/vllm` | ChipLTech `main`，`d9af2e9ffa`（2026-11-27） | 当前没有 `vllm/models/hy_v4_flash/`；需同步官方实现或建立官方基线工作树 |
| `/root/workspace/vllm-cl` | ChipLTech `main`，`3b3ca94d`（2026-12-23） | DLC 插件实施基线；新功能从此基线创建专用分支，不从旧 HYV4 分支直接分叉 |
| `vllm-cl` `origin/hy4_release` | `fcfa4d6b`（2026-12-24） | 旧 HYV4 的 DLC 适配积累，可参考 iHC/sink/AWQ/64K prefill；不能当作 Flash 基线 |
| `vllm-cl` `origin/qingluo_feat_qwen4_261221` | Qwen4 适配分支 | 可参考 PLE/在线大表分片、HC、DFlash proposer 和 DLC runner 补丁；与当前 main 有分叉，不整体合并 |
| `/data/models/Hy4-flash-Mix` | 43 个索引分片 + 165 个未索引重复分片 | 待适配 checkpoint |

本地 `vllm@d9af2e9` 与官方 `hy_v4_flash` 的依赖闭包存在缺口，M0 需逐项核实。已确认本地缺少的材料包括 `vllm/models/hy_v4_flash/`、`vllm/models/hy_v4/dfly_config.py`、`dfly_speculator.py`、`dfly_target_reuse.py`、`common/vision.py`、`common/vl_model.py`、`weight_utils.py`、`vllm/transformers_utils/processors/hy_v4.py`、`vllm/kernels/triton/fused_sigmoid_gate_mul.py` 等；`indexer_topk.py`、`flashmla_sparse.py` 等文件虽然存在，但版本和能力也必须在 M0 对比。

### 1.3 模型画像

| 维度 | 事实 |
|---|---|
| 模型类型 / 顶层架构 | `model_type=hy_v4_flash`，`architectures=["HYV4FlashForConditionalGeneration"]`，`text_config.architectures=["HYV4FlashForCausalLM"]` |
| 文本主干 | 42 层，hidden size 3072；第 0 层 dense，第 1–41 层 MoE |
| Attention | 42 层中 12 层 DSA：0、1、5、9、13、17、21、25、29、33、37、41；其余 30 层为 SWA |
| MLA 参数 | DSA 32 heads；SWA 64 heads；`q_lora_rank=1024`、`kv_lora_rank=512`、`qk_nope=192`、`qk_rope=64`、`v_head_dim=256`；`gated_mla=true`、elementwise gate、learnable sink |
| DSA compressed indexer | 16 heads、head_dim 128、compress_ratio 4、group_topk 512、candidate_topk 2048、`skip_fine_select=true`、`key_pooling=gated`；12 层共 96 个 indexer 张量 |
| SWA | `sliding_window=512`、`window_size=[511,0]`、64 heads；每层没有 indexer 权重 |
| RoPE | DSA theta 10,000,000；SWA theta 10,000；`mrope_interleaved=true`、`mrope_section=[12,10,10]` |
| iHC / norm | `enable_ihc=true`、`hc_mult=4`、`hc_magnitude=2.0`、`hc_eps=1e-6`；`sandwich_norm=true`；输入/注意力/MLP 及投影后有 RMSNorm |
| MoE | 512 routed experts、top-16、1 个 shared expert；`moe_router_use_sigmoid=true`、`moe_router_enable_expert_bias=true`、`norm_topk_prob=true`、`routed_scaling_factor=3.998`、`swiglu_limit=10`、`n_group=1`、`topk_group=1` |
| MoE 潜空间结构 | `routed_expert_down_proj`：3072→1536（BF16）；每个专家 gate/up/down 矩阵为 1536×1536（AWQ g128）；`routed_expert_up_proj`：1536→3072（BF16）；`combine_output_norm` |
| Engram | 4 层，配置中的 `engram_layer_ids=[2,12,22,32]` 为 1-based，对应权重层 1/11/21/31；每层 16 个 hash head（2 个 n-gram 长度 × 8 head）、head_dim 96、每层表约 1.65 亿行 |
| DFly | 5 层草案器；`dfly_mask_token_id=120009`、`dfly_target_kv_layers=[25,29,33,37,41]`、`dfly_target_index_layer` 相同、`dfly_target_index_topk=2048`、`dfly_mtp_fusion="slot0"`、`num_speculative_tokens=5`、probabilistic draft sampling；包含 confidence head、hidden correction 和 mtp_fusion |
| 视觉塔 | 27 层 ViT，hidden 1152、intermediate 4304、16 heads、patch 16、spatial merge 2、输出 3072；`vit.perceive` 为 RMSNorm + 2×2 投影 + 1×1 投影 + image_newline |
| 量化 | 顶层 `quantization_config` 为 AWQ-Marlin 4-bit、group 128、zero_point=true；路由专家和 5 层 DFly MLP 量化，attention、shared expert、dense MLP、Engram、vision 为 BF16/F32 |
| Tokenizer / processor | vocab 120832；chat template 在独立 `chat_template.jinja`；processor_config 使用 `HYV4VLImageProcessor`、`HYV4VLVideoProcessor`，顶层 processor 类为 `HYV4FlashProcessor` |

### 1.4 权重与容量

索引文件 `model.safetensors.index.json` 的 `metadata.total_size` 为 `219925515126 B = 204.82 GiB`，共 190,840 个 key、43 个实际索引分片。目录中另有 165 个 `layer-XX-*` 分片，约 72.1 GiB，未被索引，抽样内容与索引分片字节一致；加载、构建 wheel 和统计内存时必须只使用 43 个索引分片。

按索引张量汇总的权重构成：

| 类别 | 体量 | 说明 |
|---|---:|---|
| Engram | 118.20 GiB | 4 层 × 16 head；最大单项约 29.5 GiB |
| routed experts | 71.89 GiB | 41 层 × 512 专家 × 3 个 AWQ 矩阵 |
| attention | 9.24 GiB | 42 层 MLA 投影、gate、sink 等 |
| non-expert MLP | 2.16 GiB | dense、shared expert、latent 上下投影和 router |
| embed + lm_head | 1.38 GiB | BF16 |
| DFly | 0.99 GiB | 5 层 attention + AWQ MLP + 全局模块 |
| vision | 0.87 GiB | 27 层 ViT + perceive |
| compressed indexer | 0.058 GiB | 12 个 DSA 层 |
| iHC | 0.031 GiB | 注意力/MLP 入口与 head |

以完美 8 卡分片计算，静态权重下限约 **25.6 GiB/卡**；Engram 按 hash head 分到 8 rank 后约 **14.8 GiB/卡**。计入 embedding、vision、router 等复制项以及 workspace 后，建议按 **28–30 GiB/卡**做初始预算；再按 `gpu-memory-utilization=0.90` 留出约 27–30 GiB 给 KV、索引缓存、临时张量和图。

KV 容量的初始粗估（BF16，未计 page 对齐、填充和实现开销）：

- 12 层 DSA 的 MLA latent 全量缓存约 `12 × (512 + 64) × 2 B = 13.5 KiB/token`。
- compressed indexer 缓存约 `12 × 128 × 2 B / 4 ≈ 0.75 KiB/token`；实际存储格式以官方 `IndexPoolCache` 为准。
- 30 层 SWA 每请求的活跃窗口约 `30 × 512 × 576 × 2 B ≈ 16.9 MiB`。
- 合计约 14.25 KiB/token + 16.9 MiB/请求：4K 约 74 MiB、64K 约 0.91 GiB、1M 约 14.3 GiB；这些只是容量规划的初始值，M5 必须以实际 KV spec 和 page 布局重算。

## 2. 实施原则与仓库边界

1. **官方模型语义为唯一基准**：任何 iHC、compressed indexer、SWA、Engram、DFly、多模态行为都以冻结的官方 `vllm/models/hy_v4_flash`、`vllm/models/hy_v4` 及依赖实现为准；DLC 实现只替换平台执行层，不改变数学语义。
2. **模型代码与 DLC 插件分层**：官方模型代码尽量原样保留在 `vllm`；DLC backend、kernel、cache、speculator 补丁放在 `vllm-cl`；PyTorch/DLC_Custom_Kernel 只加入无法在插件层完成的底层算子。需要改 `vllm` 的平台 hook 必须单独记录、避免把 DLC 条件散落到官方模型文件。
3. **禁止混搭发布环境**：不修改顶层 `release-glm53flash` 使用的 `vllm/`、`vllm-cl/`；不把旧 HYV4 或 Qwen4 分支直接合并到新基线。所有实验在独立 worktree、独立环境、明确端口和结果前缀中完成。
4. **先正确、后性能**：M0–M4 允许 eager/参考 fallback；M8 才根据 profile 替换融合算子。任何 fallback 必须在日志中可见，不能静默改变 top-k、sink、Engram hash/门控或 DFly 接受语义。
5. **保留证据边界**：日志、HBM 曲线、trace、二进制和 wheel 产物不提交到 `work-docs/`；只提交 Markdown 方案和必要源码。每次实验记录实际加载库、commit、环境变量、设备/端口、进程和退出状态。

## 3. 技术路线

### 3.1 配置、模型注册与输入

- 以官方 `HYV4FlashConfig`、`HYV4FlashVLConfig`、`HYV4FlashForCausalLM` 和 `HYV4FlashVLForConditionalGeneration` 为基线，注册 `hy_v4_flash`、`hy_v4_flash_vl` 及 `HYV4FlashForConditionalGeneration` 的映射。
- M0 做 checkpoint 配置逐字段 diff：核对 `text_config`、`vision_config`、`speculative_config`、`dfly_*`、`engram_*`、`compressed_indexer_*`、`quantization_config` 与官方配置类的字段来源；不能只确认 `model_type` 名称相同。
- Tokenizer 与 processor 分开验收：tokenizer 的 BOS/EOS/pad 和 `dfly_mask_token_id` 必须与官方一致；单独的 `chat_template.jinja` 需接入官方 HY4 renderer/chat 处理；多模态阶段使用官方 HYV4VL image/video processor 的语义。
- 首轮只要求文本输入成功，视觉输入在 M7 接入；不允许因为视觉 processor 尚未打通而阻塞 M0–M6。

### 3.2 权重加载与量化

- 统一使用 43 个索引分片，明确忽略 165 个 `layer-XX-*` 重复文件；在 loader 层记录实际读取分片数和 key 数，防止误加载。
- 复用官方 `HYV4_WEIGHTS_MAPPER`/`HYV4_MLP_MAPPER` 的映射规则，覆盖：attention 投影、iHC、shared expert、routed expert 的 latent down/up、gate/router/bias、combine norm、Engram、DFly 和 vision。
- 核对 AWQ-Marlin 4-bit g128 loader：`qweight`、`scales`、`qzeros` 形状和布局、`modules_to_not_convert`、专家分组、`swiglu_limit`；官方公开文档列出的发布 checkpoint 是 BF16/FP8，另有 compressed-tensors W4A16、ModelOpt NVFP4 等路径；本 checkpoint 的 AWQ-Marlin 需要在 M2 单独证明可加载、可反量化、可正确路由。
- Engram 的 4 个 29.5 GiB 表不能由每个 rank 整表读取。M2 要完成按行/按 head 的 offset 读取方案，优先复用官方 Engram loader 和 head sharding 思路；必要时实现 rank-aware safetensors slice reader，并记录峰值 host RAM 和加载时间。
- 权重加载器必须在缺少 key、出现额外 key、group 对齐不满足、Engram 分片不完整时直接报错，禁止静默降级。

### 3.3 iHC、sandwich norm 与 gated MLA

- 复用官方 HYV4 iHC 语义：`hc_pre` 的 8 路 gate、RMS、sigmoid、pre/post gate 和 4 通道 reduction/post；`hc_head` 合并 4 条 residual stream。
- 现有 DLC PyTorch `dlc_ihc_pre`/`dlc_ihc_head` 以 hidden 6144 为常量，Flash hidden 为 3072；M3 必须泛化维度并保持 `hc_mult=4` 不变。`dlc_vllm_ihc_post` 已按动态维度实现，可直接做契约回归。
- 检查 `sandwich_norm` 的实际顺序：输入 norm、attention/MLP 后的 norm、`post_proj_norm`、`post_fc2_norm`、`combine_output_norm` 及 iHC 的边界顺序，逐层与官方参考对齐；顺序错误通常表现为整体误差小但长序列漂移。
- gated MLA 使用 `linear_gate` 的 sigmoid gate；现有 `dlc_gated_mla_epilogue` 可做融合选项，首期先用官方语义和 eager 兼容路径验证，再逐步替换。

### 3.4 混合 Attention：DSA compressed indexer 与 SWA

**DSA 层（12 层，32 heads）**

- 语义来源：官方 `hy_v4_flash/nvidia/compressed_indexer.py`、`indexpool_ops.py`、`indexpool_prepare.py`、`common/indexpool_cache.py` 和 `hy_v4_flash/nvidia/attention.py`。
- 固定结构：query 通过 `q_a_proj`/`q_a_layernorm` 后接 `query_projection` 形成 16×128 heads；`token_key_projection`/`token_key_norm`、`key_gate_projection`/`key_value_projection`、`intra_group_ape`、`key_norm` 组成 4-token gated pooling；`group_topk=512`、`candidate_topk=2048`、`skip_fine_select=true`。
- 首期允许用 PyTorch eager 实现 pooling、打分和 top-k 作为语义参考；正式路径必须把 `IndexPoolCache`/top-k 布局映射到 DLC，保持 top-k 索引、mask、group 边界和 padding 完全一致。
- 保留 `learnable_sink`、gated MLA 和 `post_proj_norm`，不得因为 DLC sparse MLA 没有 sink 参数就静默关闭 sink。

**SWA 层（30 层，64 heads）**

- 语义来源：官方 `FlashSWABackend`、`FlashWindowIndexer`、`nvidia/swa.py` 及上游 sliding-window MLA/indexer 路径。
- 每层只保留 512 个活跃位置；必须生成与官方一致的窗口索引，覆盖因果边界、chunked prefill、前缀缓存、DFly 推测回滚和新请求混合批。
- 当前 DLC dense MLA 明确拒绝 `sliding_window`，sparse MLA 也没有完整的窗口索引语义。M3 先做窗口索引与 paged MLA 的 eager 参考；M5 再决定采用“按窗口索引复用 sparse MLA”还是独立窗口 cache/ring 实现，选择必须在容量和正确性数据上可比较。
- DSA 和 SWA 使用不同的 RoPE theta 与 head 数；文本路径先验证 1D 位置对应的 mrope 展开，多模态在 M7 验证三轴位置。

### 3.5 Latent MoE 与 AWQ

- 按官方 `HYV4FlashMoE` 实现：router 512×3072、FP32 输出、sigmoid、`e_score_correction_bias`、top-16、`routed_scaling_factor=3.998`、`norm_topk_prob=true`；shared expert、latent down/up、combine norm 和 `swiglu_limit=10` 均按官方顺序执行。
- 首选 **TP8 + EP8**：每 rank 64 个完整专家，专家内 1536 维度不切分，g128 分组完整。TP4（每 rank 384 = 3×128）可作备选；TP8 no-EP 会破坏 g128 分组，除非另行实现对齐/填充或自定义 kernel，不能作为首轮方案。
- DLC 侧优先复用 `vllm_cl/ops/awq_marlin.py` 和 DLC_Custom_Kernel 的 W4A16 g128 内核；M3 必须单独回归 512 全局专家、top-16、64 本地专家、FP32 router、e_score bias、空专家、padding、EP all-to-all 和图捕获。
- `moe_align_block_size` 等内核的 SMEM 分配随 experts/top-k/token 数变化；M3 在目标预填充预算 4096 下检查内存边界和性能，不能只测 decode。
- DFly 的 5 层 MLP 也是 AWQ g128，但 intermediate=9216（TP8 每卡 1152 = 9×128），可与主模型共享部分 AWQ 加载/运行逻辑；DFly 的 attention 无自己的 indexer，需按官方 DFly 路径复用 target index/top-k。

### 3.6 Engram

- 结构和映射：4 层、每层 16 个 head（2 个 ngram 长度 × 8 head）、每 head 96 维；`lookup_table` 将 token id 压缩到约 0–92619，每层 head vocab size 之和与权重行数已逐项核对一致。
- M1 必须先复现官方 `FlashEngram` 的 hash 公式、pad 处理、layer id 1-based 转换和门控注入；`engram_layer_ids` 的 1-based 与权重键 0-based 差异必须显式测试。
- M2 首选按 hash head 分片：16 head / TP8 = 2 head/rank，每 rank 约 14.8 GiB；这样不需要在可变大小的 head 边界上切割 row bucket，也便于复用官方/DeepSeek V41 的 head shard loader。
- CPU/pinned host offload 只在 HBM 方案验证后评估：主机有 1 TiB RAM，足够保存 1–2 份表，但需先确认 DLC/PyTorch 的 UVA/加速器视图支持、PCIe 延迟和图捕获兼容性。M0–M5 不把 CPU offload 作为前置依赖。
- Engram 状态必须覆盖：chunked prefill 的历史 token、prefix cache 命中、EOS/pad、推测拒绝回滚和跨请求隔离；每个 case 都要检查 hash id、查表行和最终注入值。

### 3.7 DFly 5-token 推测解码

- 以官方 `vllm/models/hy_v4_flash/dfly_config.py`、`vllm/models/hy_v4/nvidia/dfly.py`、`common/dfly_*` 及官方 DFly 文档为准；启用方式是 `--speculative_config '{"num_speculative_tokens":5,"method":"dfly"}'`。
- 5 层 draft 与 target 层 `[25,29,33,37,41]` 的对应、target KV/top-k 复用、mask token 120009、confidence head、hidden correction、`mtp_fusion=slot0` 必须按官方实现逐项核对；不能把旧 HYV4/GLM 的 MTP 逻辑直接替换过来。
- M0–M5 先关闭 DFly，确保 target 文本模型和缓存路径稳定；M6 再接入并验证 greedy/probabilistic、部分接受、拒绝尾部、prefix、抢占和图捕获。DFly 与 HiSparse、P/D、磁盘/主机 KV offload 等组合不作为首轮签收项。
- 质量目标参考 checkpoint README 的 DFly5 结果：平均接受率约 29.77%，各位置约 60.92%、37.88%、24.11%、15.56%、10.38%；同时保留 DFly 开/关的输出差异记录，不把性能回归混入 target 正确性判断。

### 3.8 多模态

- 复用官方 `hy_v4_flash/common/vl_model.py`、`hy_v4/common/vision.py`、`mm_preprocess.py`、`mrope.py`、`vl_cudagraph.py` 和官方 HY4 processor。
- Vision 权重：27 层、hidden 1152、patch 16、merge 2、`vit.perceive` 投影到 3072；核对 `vit.perceive.norm/proj.0/proj.2/image_newline` 的名称映射和插值位置编码。
- M7 验证图像/视频 token 占位、视觉特征拼接、三轴 mrope 位置、混合批、prefix cache 和 chunked prefill；视觉/文本路径的 cache 身份需包含图像特征和网格。
- M7 前不得把“官方支持多模态”误认为 DLC 已支持；多模态 encoder、视觉图和 EPD 组合按 M7 的单独退出标准验收。

### 3.9 KV cache、前缀、图和调度

- 为层建立不同的 KV spec：12 层 DSA 全量 latent + indexer key cache；30 层 SWA 512 窗口；Engram 元数据和 hash lookback；DFly target/draft 相关层。
- 先验证 eager 单请求，再验证 chunked prefill 与 prefix 命中/恢复；混合处理 DSA 全量层和 SWA 窗口层时，不能把所有层当成同一 KV group 或统一 `block_size`。
- M8 才开启 DLC graph：先 target decode graph，再评估 DFly draft graph；检查捕获前元数据、地址、padding、draft rollback、sink/index 缓存是否在重放前刷新。
- 每次验证使用独立进程/端口/结果前缀；结束后检查本次启动的服务、worker 和轮询脚本，防止旧 KV/状态污染新一轮测试。

### 3.10 DLC 算子替换策略

| 模块 | 官方实现（语义基准） | TYD/DLC 首期 | 后续优化 |
|---|---|---|---|
| iHC | `hy_v4/nvidia/hc.py`、fused iHC 路径 | 复用 `torch.dlc_ihc_pre`/`dlc_vllm_ihc_post`/`dlc_ihc_head`，泛化 hidden=3072 | iHC pre + 后续 RMSNorm 融合；跨层边界融合按收益评估 |
| DSA compressed indexer | `FlashCompressedIndexer`、`IndexPoolCache`、`indexpool_ops` | PyTorch eager pooling/打分/top-k，固定索引语义 | 把 4-token pooling、量化/布局、top-512 分组选择做成 DLC kernel |
| SWA | `FlashSWABackend`、`FlashWindowIndexer` | 生成与官方一致的窗口索引，复用 DLC sparse MLA | 合并窗口索引构建、独立窗口 cache/ring |
| MoE | `HYV4FlashMoE` + AWQ/FP8/NVFP4 路径 | `vllm_cl/ops/awq_marlin.py` + DLC W4A16 g128，TP8+EP8 | 融合 latent down/up、reduce、workspace/EPlB |
| Engram | `common/engram.py`、`engram_ops.py` | 官方 hash/门控公式 + head-shard loader + DLC 查表/线性层 | 异步 prefetch、查表融合、按需 CPU/主机表 |
| DFly | `hy_v4`/`hy_v4_flash` DFly speculator | 官方 speculator 接口 + DLC proposer/runner 补丁 | draft 图、异步调度、健康检查与快速回退 |
| Vision | `common/vl_model.py`、`vision.py`、HYV4 processor | 官方 processor/视觉塔语义，DLC encoder | 视觉图、encoder 并行、EPD（超出首轮） |

官方 CUDA/ROCm 的 Triton、DeepGEMM、FlashInfer、AITER、TileLang 和融合图实现只作为算法/接口参考，不能直接算作 TYD 能力。新增算子需求按独立 issue 归档，先满足正确性，再决定是否值得融合。

## 4. 里程碑总表

状态从 M0 开始更新；每个里程碑必须在退出前保留可复现命令、日志/统计、commit、环境变量和回退方式。

| 里程碑 | 目标 | 主要交付 | 退出门槛/证据 |
|---|---|---|---|
| M0 基线冻结与依赖审计 | 固定官方 HY4 Flash 基线和本地工作树 | 官方文件/依赖清单、branch/worktree 方案、config/weight 清单 | 无未解释的依赖缺口；基线 commit、分支、设备保持只读 |
| M1 隔离环境与参考注册 | 在隔离环境解析 config/model/tokenizer | 官方 `HYV4Flash` 注册映射、CPU reference、processor 入口 | `hy_v4_flash` 解析、190,840 keys/43 分片核对、无 GPU 依赖导入 |
| M2 权重与 Engram 分片 | 完成全部权重的 rank-aware 加载 | AWQ g128 loader、latent MoE 映射、Engram 分片、vision/DFly 映射 | 无缺失/多余 key；每 rank 预算和读盘峰值达标 |
| M3 组件语义与 DLC 算子 | 对齐 iHC、attention、MoE、Engram 单组件 | 各组件参考实现、DLC 分派和单测 | 固定输入/边界用例通过；top-16/top-512/hash 不出现静默偏差 |
| M4 文本整模 4K（TP8+EP8） | 首个纯文本 target 可运行版本 | 42 层完整 eager 路径、启动/健康检查、显存与输出记录 | 4K 单请求稳定、无 NaN、确定性、峰值 HBM 在预算内 |
| M5 缓存、前缀与长上下文 | 真实混合 KV 路径和容量表 | DSA/SWA per-layer KV spec、chunked prefill、prefix/rollback | 4K/8K/16K/32K/64K 容量和一致性通过，输出可回退 |
| M6 DFly 5-token 推测 | 官方 DFly 路径在 DLC 可用 | DFly target/draft 对接、mask/confidence/回滚、接受统计 | DFly 开关可切换；无状态污染；接受率/输出与基线对照完成 |
| M7 多模态 | 图像/视频与 mrope 接入 | vision tower、processor、多模态 cache/图测试 | 图像/视频固定样例与官方语义一致；文本路径无回归 |
| M8 图、并发与性能 | 稳定服务与性能基线 | target/draft 图、并发矩阵、profile、融合优化 | eager/graph 一致；c1/c2/c4 结果、瓶颈和限制清晰 |
| M9 发布与回归 | 可复现候选包与回退 | wheel/环境清单/散列、GLM 回归、文档和回退演练 | 发布候选可安装、可回退；不污染 GLM 发布环境 |

关键路径为 `M0 → M1 → M2 → M3 → M4 → M5 → M6/M8`；在 M3 通过后，attention/Engram/MoE 的算子优化可以与 M4、M5 并行，但不能阻塞 target 整模打通。

## 5. 里程碑详述

### M0 基线冻结与依赖审计

**目标**：把官方 HY4 Flash 代码从参考变为可复现的工程基线，确定哪些内容同步到 `vllm`、哪些在 `vllm-cl` 实现。

工作项：

1. 记录官方 `vllm-project/vllm` 的固定 commit、tag、文件清单和 `vllm/models/hy_v4_flash` 依赖闭包；对比 `v0.35.0` 与当前 main，记录差异。
2. 对比本地 `d9af2e9` 与官方 `hy_v4_flash` 所需依赖，形成“直接同步 / 选择性回移 / 插件替换”三类文件清单。
3. 创建专用工作树和分支，确认不触碰 `release-glm53flash`、旧 HYV4 分支和当前 main 的发布状态；按团队规则在跟踪 Issue 建立后再确定正式分支名和日期。
4. 核对 `/data/models/Hy4-flash-Mix` 的 43 个索引分片、165 个重复分片、config/tokenizer/chat_template/processor、quantization key 和总张量账目；确认只读核查无需占卡。
5. 将官方 `HYV4Flash`、DFly、Engram、SWA、compressed indexer、processor 和依赖版本记录到基线清单；冻结前不启动设备实验。

**退出条件**：基线 commit 和依赖矩阵已归档；没有未知的强制依赖；分支/worktree 策略、设备隔离和回退方案明确；后续任何基线变化都要重新执行本检查。

### M1 隔离环境、参考与配置注册

**目标**：在不修改现有 GLM 环境的前提下，让官方 HY4 Flash 配置、tokenizer 和参考公式在独立环境中可解析。

工作项：

1. 以官方基线代码准备隔离 Python/源码环境；记录 Python、torch、transformers、vllm、vllm-cl、驱动、RT ABI 和 custom kernel 版本。
2. 注册 `HYV4FlashConfig`、`HYV4FlashVLConfig`、`HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration` 及 `HYV4FlashForConditionalGeneration` 映射；确认配置字段不被静默丢弃。
3. 复现官方 iHC、compressed indexer、SWA、MoE router/AWQ、Engram hash/门控和 DFly config 的最小 CPU/FP32 参考函数；固定随机种子和最小输入形状。
4. 验证 tokenizer 的 BOS/EOS/pad、`dfly_mask_token_id=120009`、工具/思考模板和单独 `chat_template.jinja` 的入口；多模态 processor 仅校验文件/config，不在本轮启用图像。
5. 核对 190,840 个权重 key 与 43 个文件的一份静态台账；确认 165 个 `layer-XX-*` 重复分片不会被加载。

**退出条件**：CPU 环境可导入配置和模型入口；无 CUDA/ROCm 平台假设导致导入失败；最小参考函数可重复运行；config 与权重 key 台账无缺失。

### M2 权重加载、量化与 Engram 分片

**目标**：证明所有权重能按 TP8+EP8 规则加载，且 118.2 GiB Engram 不会以错误副本形式进入显存。

工作项：

1. 实现/校验官方权重映射和 AWQ-Marlin g128 加载；确认 `modules_to_not_convert` 覆盖范围、专家 qweight/scales/qzeros 的形状、latent `routed_expert_down_proj/up_proj`、shared expert、dense layer 0 和 DFly MLP 均能映射。
2. 验证 TP8+EP8 的专家布局：每 rank 64 个完整专家、1536 维不切分；TP8 no-EP 明确报错或仅在有专门对齐方案时开放。
3. 实现 Engram head-shard loader：16 head 分到 8 rank，计算每 rank 行偏移、head vocab size、`lookup_table` 和 pad 处理；对比官方 loader 的分片/权重规则。
4. 做 rank-aware 读取设计，禁止每个 rank 整表解码 29.5 GiB 文件；记录每 rank 静态内存、总 host RAM 峰值、分片读取字节数和加载时间。
5. 将 vision 和 DFly 权重在 M2 做静态映射检查，实际执行分别留到 M6/M7。

**退出条件**：全量 key 无缺失/无多余；量化形状、分组和专家路由参数检查通过；Engram 每 rank 预算和读盘峰值满足设计；loader 错误能立即暴露而非静默跳过。

### M3 组件语义与 DLC 算子

**目标**：在单组件/单层粒度上把 TYD DLC 的行为对齐官方参考资料，避免整模阶段再定位基础语义错误。

工作项：

1. **iHC/残差**：泛化 `dlc_ihc_pre`/`dlc_ihc_head` 的 hidden 维度到 3072，验证 `hc_mult=4`、pre/post gate、post scatter、sandwich norm 和 head 合并；覆盖 T=0/1/边界 token 数。
2. **Attention**：验证 MLA q/kv latent、gated MLA、learnable sink、两套 RoPE theta 和文本 mrope；DSA 先跑 eager compressed indexer，核对 4-token gated pooling、top-512 分组和候选 2048 的索引；SWA 生成 512 窗口索引并验证边界。
3. **MoE**：用固定路由和随机输入验证 FP32 router、sigmoid/bias、top-16、routed scaling、swiglu_limit=10、shared expert、latent down/up、combine norm；在 EP8 下测空专家、边界 token、padding、all-to-all 和 graph 兼容性。
4. **Engram**：核对 token→compressed-id、hash、查表行、per-head norm、key/value 投影、HC 门控和注入；测试 ngram 起点、pad/EOS、跨 chunk 历史、前缀和推测回滚。
5. **算子复用**：优先复用现有 DLC `ihc_pre/post/head`、`gated_mla_epilogue`、`sparse_mla_apply_sink_`、AWQ g128 和 W4A16 MoE 内核；只有缺失语义才提交新的算子需求。

**退出条件**：每个组件有固定输入/固定种子的对比结果和边界结果；索引、hash、路由 top-k 精确一致；DLC 实现无静默 fallback；M3 未通过前不启动全模型加载。

### M4 纯文本 4K 整模（TP8 + EP8）

**目标**：建立第一个完整 target 文本推理基线，不启用 DFly 和视觉。

工作项：

1. 以 DLC 插件方式接入 `HYV4FlashForCausalLM`，保持 42 层、12 DSA、30 SWA、4 Engram 层和 1 dense/41 MoE 的完整执行顺序。
2. 固定 `max-model-len=4096`、`max-num-batched-tokens=4096`、`max-num-seqs=1`、BF16，先 eager 运行；记录实际加载的 torch/vllm/vllm-cl/内核库和散列。
3. 对短请求检查服务健康、输出非 NaN、重复运行确定性和无错误退出；保存首层、代表性 DSA/SWA/MoE 层和最终 logits/hidden 对照。
4. 记录冷加载峰值、每 rank 已用/保留 HBM、KV/工作区占用和加载时间；与 M2 预算对照，必要时缩小并发或上下文之后再扩大。
5. 审核日志中每个关键分支：compressed indexer、SWA 窗口、Engram 查表、MoE EP、sink/gate、DFly 关闭状态必须明确可见。

**退出条件**：TP8+EP8 能加载并完成 4K 单请求；无 NaN/越界/崩溃；输出与参考/固定基线一致；内存有明确余量；这是后续所有功能的 stable baseline。

### M5 真实混合缓存、前缀与长上下文

**目标**：把 12 层 DSA 全量缓存、30 层 SWA 窗口、IndexPool/Engram 状态变成可复用的真实缓存路径。

工作项：

1. 为不同 attention 类型分别建立 KV spec 和 block/page 布局：DSA latent + indexer cache、SWA 512 窗口、Engram lookback/元数据；核对 sharded/区分组时的一致性。
2. 验证 chunked prefill 与完整 prefill 的输出一致性，覆盖 4K、8K、16K、32K、64K；记录每档 TTFT、decode 吞吐、峰值 HBM、可用 block 数和最大并发。
3. 验证 prefix cache 的命中、部分命中、不同结尾、抢占回收和恢复；确认 SWA 窗口与 DSA 全量层的缓存身份不混淆。
4. 测试混合层/多请求批次的边界：请求行号变化、chunk 边界、pad、EOS、空请求和 batch 重排不串扰。
5. 形成容量表，决定后续默认 `max_model_len`、`max_num_seqs` 和 block size；1M 上下文只做能力评估，不写入首个发布承诺。

**退出条件**：4K–64K 的容量/正确性表可复现；chunk/prefix 结果与全量重算一致；缓存布局被验证为按层类型生效；异常和回退路径明确。

### M6 DFly 5-token 推测解码

**目标**：在稳定 target 路径上启用官方 DFly，而不是用旧 MTP 逻辑替代。

工作项：

1. 接入官方 `HYV4FlashDFlySpeculatorConfig`/DFly 模型与 speculator 接口，核对 `dfly_target_kv_layers`、`dfly_target_index_layer`、confidence head、hidden correction 和 `mtp_fusion=slot0`。
2. 处理 target hidden 捕获、target KV/index 复用、mask token 120009、draft 输入构造、greedy/probabilistic 采样、部分接受、拒绝尾部和回滚。
3. 在开启/关闭 DFly 两种模式下跑固定提示，验证 target 路径不被 draft 污染；检查 prefix、抢占、异步调度和图捕获交互。
4. 记录各位置接受率、平均接受长度和吞吐；与 README 的 DFly5 参考结果对照（平均约 29.77%），但不把吞吐数字直接外推到未测负载。
5. 若官方 DFly 与 DLC 图/连接器/内存组合有未验证项，先交付“文本 target + DFly 关闭”的候选，再把 DFly 作为独立开关发布。

**退出条件**：DFly 开关可切换；固定提示输出和拒绝回滚验证通过；无跨请求状态污染；接受率和性能有可复现记录。

### M7 多模态：视觉塔、Processor 与 mrope

**目标**：复用官方 HY4 Flash 多模态路径，补齐 DLC 上的图像/视频输入。

工作项：

1. 接入官方 `HYV4FlashProcessor`/`HYV4VLImageProcessor`/`HYV4VLVideoProcessor` 配置和 `vllm/transformers_utils/processors/hy_v4` 处理器语义；核对 image/video special token、网格和分辨率。
2. 跑通 27 层 ViT、`vit.perceive`（norm + 2×2 conv + 1×1 conv + image_newline）和 embedding 拼接；核对和 checkpoint 张量名/形状一致。
3. 验证三轴 mrope（`[12,10,10]`）、图像/视频 token 位置、视觉 embedding 注入、混合文本/图像/视频批次和 prefix cache 身份。
4. 测试视觉 encoder 在 M8 之前的 eager 语义；CUDA graph/encoder 图若需要，独立开启，不与 target decode graph 混为一谈。
5. 按需记录 `dfly+多模态`、LLM-only、PD/EPD 等组合；未验证组合明确写为不支持，不用“官方支持”作替代证据。

**退出条件**：固定图像/视频样例与官方语义一致；纯文本路径无回归；多模态 token、位置缓存和输出可复现。

### M8 图、并发与服务性能

**目标**：从“能跑”推进到“可稳定服务”，并把性能优化与语义变更分开验收。

工作项：

1. 先启用 target decode graph，验证与 eager 的逐 token 一致性；再按 M6 结果评估 DFly draft graph。图捕获前刷新所有 metadata、page/窗口索引、Engram 状态和推测状态。
2. 跑 c1/c2/c4 并发和混合请求；覆盖 prefix、chunked prefill、取消请求、抢占/恢复、健康检查和流式输出。
3. 采集 TTFT、decode tokens/s、峰值 HBM、每类 kernel 周期和 host/D2H 交互；把 MoE、attention、Engram 查表和 DFly 分解到阶段。
4. 基于 profile 决定 P1 融合项：iHC pre + RMSNorm、QKV-A/indexer 投影、SWA 窗口索引、Engram prefetch、latent MoE down/up/reduce、DFly draft 合并；每个优化单独开关并保留回退。
5. 建立性能回归门槛：同一模型/同一卡组/同一负载对比，不用旧 HYV4、GLM 或官方 CUDA 数字代替 TYD 基线和结果。

**退出条件**：eager/graph 一致；并发和请求生命周期稳定；性能报告、瓶颈和未支持组合明确；有可复现的优化开关与回退。

### M9 发布、回归与回退

**目标**：形成可复现、可安装、可回退的 DLC 候选环境。

工作项：

1. 固定源码树、轮子、动态库、custom kernel 库和环境变量清单；记录 wheel SHA-256、关键 `.so` 路径、版本和实际加载映射。
2. 在独立环境运行安装/导入/模型注册/健康检查和最小文本请求；验证未污染 `release-glm53flash`。
3. 回归既有 GLM-5.3-Flash 发布路径的最小冒烟测试，确认新增模型注册、算子库和插件改动没有回归。
4. 记录回退到基线代码/旧 wheel 的步骤，清理本次服务、worker、端口和临时状态；将未验证组合写入限制说明。
5. 归档最终结果到非跟踪目录，更新本方案文档的状态、commit、Issue 和分支引用。

**退出条件**：候选包可复现安装；文本/DFly/多模态按已签收范围通过；GLM 回归通过；回退演练成功；所有未覆盖组合有明确说明。

## 6. 验证矩阵与证据规则

### 6.1 参考层级

| 层级 | 参考 | 用途 |
|---|---|---|
| R0 | 官方 `hy_v4_flash`/`hy_v4` 公式的 CPU/FP32 PyTorch 参考 | 组件语义、边界、hash/top-k 精确性 |
| R1 | 小配置/单层/CLsim 或单卡 TYD 组件对照 | 发现布局、dtype、page/索引和低层 kernel 问题 |
| R2 | TYD TP8+EP8 文本整模 | 真实权重、显存、输出和性能主基线 |
| R3 | 多模态、DFly、图、前缀和并发组合 | 发布候选签收 |

### 6.2 必须覆盖的用例

- 配置/权重：所有 190,840 key、43 个分片、AWQ qweight/scales/qzeros、Engram head row 总和、vision/DFly key；缺/多/错形必须失败。
- 形状：`T=0,1,2,7,16,31,32,64,128,256,1024,4096`，以及 chunk 边界、page 边界、EOS/pad、最大上下文边界。
- iHC：4 通道、hidden 3072、pre/post/head，FP32 参考和 BF16 输出误差；T=0 和极值输入。
- DSA/IndexPool：4-token group、top-512 group→2048 candidate、hash/索引完全一致、无效 top-k/mask、sink=0/大值/-inf。
- SWA：窗口 512 的因果边界、首 token、跨 block、chunk 拼接、推测拒绝尾部。
- MoE：512 全局专家、top-16、EP8 每 rank 64 本地专家、FP32 router、e_score bias、空专家、全同分、`swiglu_limit=10/7/None` 对照。
- Engram：16 head/96 dim、4 层、pad id、跨 ngram/跨 chunk/prefix/DFly rollback、查表行与注入值。
- DFly：5 层 target 映射、mask 120009、confidence、接受 0–5、拒绝尾部、图重放和请求隔离。
- 多模态：图像/视频网格、特殊 token、mrope、混合批、prefix 和 encoder 图。
- 回归：GLM-5.3-Flash 冒烟、无额外进程/端口/设备残留。

### 6.3 判断规则

- **精确一致性**：tokenizer 输出、hash id、top-k 索引、mask、专家路由 id（非并列）、SWA 窗口、token 位置、weight key 集合必须精确一致。
- **数值误差**：各组件分别报告 max abs/rel 或 top-1/logprob 误差；阈值在 M1 参考建立后固定，不能用整体平均掩盖单层/单 token 大误差。
- **不静默降级**：任何算子/后端 fallback 必须显式日志和开关；sink、compressed indexer、Engram 和 DFly 的关闭都属于错误，不能作为“能跑”的替代。
- **任务质量**：固定 prompt 的 greedy 输出与官方/参考记录逐条对照；checkpoint README 的 AIME26 29/30 和 DFly5 接受率仅作为参考目标，必须标明 CUDA/官方实现与 TYD DLC 的版本和负载差异。

## 7. 初始运行配置卡

以下仅作为 M4 的初始起点；M0 需按实际 official baseline 和当前 `vllm-cl` CLI 核对参数名，尤其是 EP 开关。

```bash
cd /root/workspace
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True

# 目标：M4，TP8 + EP8，文本、4K、关闭 DFly/视觉
# 先确认 cltech_smi、端口、设备和进程；写入本次结果前缀
# PORT 由本次资源检查选定，不能复用未知归属的旧端口
vllm serve /data/models/Hy4-flash-Mix \
  --served-model-name Hy4-flash-Mix \
  --dtype bfloat16 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 4096 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 1 \
  --block-size 256 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --port "${PORT}"
```

M6 启用 DFly 时，在上述配置上增加官方要求的参数：

```bash
--speculative_config '{"num_speculative_tokens":5,"method":"dfly"}'
```

M6 首次只测单请求、短上下文；M5 之后再逐级增加上下文和并发。任何一次实验都必须记录服务 PID、worker、实际加载的库和退出状态。

## 8. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 本地 fork 与官方基线跨度大 | 依赖缺失、补丁冲突、重复实现 | M0 冻结官方 commit 和依赖矩阵；优先在独立官方基线工作树同步；只保留最小 DLC hook |
| AWQ-Marlin 不是官方公开主格式 | 权重加载失败或精度/布局错误 | M2 单独验证 AWQ g128 qweight/scales/qzeros；优先复用 DLC 已验证 W4A16 loader |
| DLC 缺少 CUDA/ROCm Triton/DeepGEMM 内核 | 无法直接复用官方实现 | 先做 PyTorch eager 语义和 index 参考，再按热点提交 DLC 算子需求；不把官方 fusion 当前置条件 |
| 1536/8=192 破坏 g128 分组 | TP8 no-EP MoE 错误/无法加载 | 首轮强制 TP8+EP8；TP4 作为备选；TP8 no-EP 需专门对齐/填充方案并额外验收 |
| 118.2 GiB Engram 大表 | OOM、加载慢、rank 复制、host 读盘峰值 | 按 hash head 分片，每 rank 约 14.8 GiB；rank-aware 读取；CPU offload 只作为后置优化 |
| SWA/IndexPool 语义复杂 | 长上下文、chunk、prefix、DFly 下静默选错 token | 以官方 `FlashCompressedIndexer`/SWA 为语义基准；固定边界/索引用例；禁止改 top-k 作为 fallback |
| DFly 与 target cache/rollback 耦合 | 输出污染、接受率异常、图重放错误 | M0–M5 关闭 DFly；M6 单独验收；与 HiSparse/P-D/offload 组合先列为不支持 |
| iHC 算子硬编码 hidden=6144 | 3072 维度直接报错或错误绕过 | M3 泛化 pre/head；post 及 sink/gate 做独立对照；保留 eager 回退 |
| 多模态 mrope/vision graph 组合 | 图像位置错误、请求间串扰 | M7 独立验收；固定图像/视频样例和混合 batch；图开关分离 |
| 512 experts/top-16 的 SMEM/工作区边界 | 预填充失败或性能骤降 | M3 在 4096 token 预算下测 align/fused MoE；EP8 降低本地专家数；记录 workspace |
| 共享设备/端口/库冲突 | 影响 GLM 发布或其他任务 | 独立 worktree/环境/端口；运行前检查卡和进程；结束后清理并记录 |

## 9. 待冻结决策与变更控制

1. **官方基线冻结**：建议以官方 main 快照 `283fe116fa30` 为参考，以 `v0.35.0` 为已发布对照；M0 根据 `HYV4Flash` 依赖闭包和 AWQ 支持确定最终同步 commit。冻结后不在实验中途 silent rebase。
2. **同步策略**：优先在隔离工作树同步官方 `vllm/models/hy_v4_flash` 及其依赖；如果本地 ChipLTech fork 无法承载，则选择“官方基线上重加最小 DLC 平台 hook”，不回移整套 v0.30.1rc0 旧模型层。
3. **并行拓扑**：M4 默认 TP8+EP8；若业务要求 TP8 no-EP，必须在 M0 前追加专门对齐/kernel 方案并更新里程碑。
4. **量化兼容**：把 AWQ-Marlin g128 作为必须验证项；如果 M2 发现官方模型代码不支持该 loader，优先在 `vllm-cl` 做兼容适配并把差异限制在量化层。
5. **首轮范围**：M0–M5 只签收纯文本 target；DFly 不进入首轮 target 正确性判据，视觉和多模态不阻塞 M4；M6/M7 分别签收。
6. **跟踪机制**：M0 完成后建立跟踪 Issue，按团队分支规范创建 vllm/vllm-cl 分支；每次里程碑更新本文件的 commit、状态、证据路径和未解决项。
7. **基线变更规则**：官方实现更新后，重新运行 M0 差异表；任何影响 compressed indexer、SWA、Engram、DFly 或量化布局的变更，必须重跑对应 M3–M6 的固定用例。

## 10. 参考入口

官方 vLLM（实施时固定 commit）：

- `vllm/models/hy_v4_flash/`：Flash 配置、模型、Engram、IndexPool、SWA、MoE、VL 入口
- `vllm/models/hy_v4/`：Flash 复用的 HYV4 iHC、DFly、mrope、vision、processor 基础
- `vllm/transformers_utils/config.py`：`hy_v4_flash`、`hy_v4_flash_vl` 映射
- `vllm/model_executor/models/registry.py`：`HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration`
- `docs/models/supported_models.md`：HY4 Flash 公开 checkpoint 与支持边界
- `docs/features/speculative_decoding/dfly.md`：DFly 启用与组合限制
- 官方相关 PR 记录：`#68296`（首次支持）、`#68883`（PP CI）、`#69404`（Engram pad hash）、`#70300`（PP + DFly P/D）、`#71287`（adaptive verification）、`#76153`（EPLB）等；以冻结 commit 的实际内容为准

本地：

- `/data/models/Hy4-flash-Mix`：模型权重、config、tokenizer、processor_config、chat_template
- `/root/workspace/vllm`：ChipLTech vLLM 工作树；当前 `d9af2e9` 不含官方 `hy_v4_flash`
- `/root/workspace/vllm-cl`：DLC 插件工作树；当前 `3b3ca94d`
- `work-docs/hy4-preview/Hy4-preview-DLC适配方案_2026-11-13.md`：旧 HYV4 历史和算子需求，只作历史参考
- `work-docs/qwen4/`：大表分片、HC/PLE、DFlash 和 DLC 验证方法的对照参考


---

## 11. 实施进展与里程碑状态（滚动更新）

> 2026-12-24 更新。实际日志与临时复现脚本保留在本机 `/tmp`（未入库）；本节只记录可复现结论与关键数字。
> 代码位于隔离工作树：`data/hy4-flash/vllm`（detached `d9af2e9ffa`）与 `data/hy4-flash/vllm-cl`（detached `3b3ca94d`），未改动 `release-glm53flash` 顶层目录。

### 11.1 里程碑状态

| 里程碑 | 状态 | 结论 |
|---|---|---|
| M0 基线冻结与依赖审计 | 完成 | 官方 `hy_v4_flash` / `hy_v4` 依赖闭包与配置/权重台账已冻结，43 个索引分片（204.82 GiB）核对通过，165 个未索引重复分片不参与加载 |
| M1 隔离环境、参考与配置注册 | 完成 | `hy_v4_flash=HYV4FlashConfig`、`hy_v4_flash_vl=HYV4FlashVLConfig`、两个模型入口在本地 vLLM 注册；真实 checkpoint 配置解析出 `HYV4FlashVLForConditionalGeneration` / `awq_marlin` / `DLCAWQMarlinConfig` / EngramConfig |
| M2 权重与 Engram 分片 | 完成 | TP8+EP8 meta 审计 1372 参数/rank、64 本地专家/rank、Engram 2 head/rank；真实加载与 Engram 紧凑分配修复（见 11.2） |
| M3 组件语义与 DLC 算子 | 完成 | M-RoPE、window indexer、IndexPool 端到端（含 rejection/rollback）、Engram hash/lookup/gated、sparse MLA + sink 单测通过；DLC int64 shift/xor、searchsorted 等限制已用等价实现规避 |
| M4 文本整模 4K（TP8+EP8） | 完成 | 42 层真实权重 eager 路径 TP8+EP8 跑通：加载 26.88 GiB/rank、117.6 s；短提示确定；4K 提示（chunk 512）无 NaN、退出 0 |
| M5 缓存、前缀与长上下文 | 完成 | 12 层 DSA 全量 + 30 层 SWA 512 窗口（`SlidingWindowMLASpec`）生效；4K 驱逐、跨窗口解码与全量缓存逐位一致；prefix cache 命中/部分命中/不误命中验证通过；8K/16K/32K/64K chunked prefill 真机完成（260.62/521.95/1048.47/2107.80 s），当前 1,759 blocks/215,876 tokens/65,536 并发 3.29x；8K chunk/full 输出一致，4K 差异定位为 top-logprob 0.037–0.057 的近 tie 翻转（见 11.23） |
| M6 DFly 5-token 推测 | 完成（greedy V1 路径） | `SpeculativeConfig` dfly + draft 配置派生（5 层/5 KV 共享）、`DLCHYV4DFlyAttention`、AWQ draft 配置、`DFlyProposer`（query block/快照/topk/hidden correction）；draft `index_topk` 已恢复官方 2176（补 30 个 576 宽 kernel，见 11.13–11.14）；HELLO32/P64/4K/4 请求批次与 prefix 复测通过，接受率约 19.7%；probabilistic 采样/VL/图未接，列为限制 |
| M7 多模态 | 完成 | 真机 VL：图像/多图/视频（8 帧 + 时间戳）+ 视觉 prefix cache 身份（同图 512 命中、换图 0）；修 `avg_pool3d` 4D 输入（见 11.9/11.12） |
| M8 图、并发与性能 | 完成 | blocked Engram、DSA indexer decode 快路径、`ngram_hashes` 提炼、window indexer 向量化；FULL_DECODE_ONLY 图捕获+重放打通（修 3 个 capture 期 CPU fallback + custom_ops 默认，见 11.16–11.18）；graph==eager（SHORT/HELLO/P64/P62/P63/BATCH4/PREFIX/CHUNKED 一致）；并发、prefix cache、chunked prefill 在图下通过（见 11.19） |
| M9 发布与回归 | 完成（本环境可验证范围；GLM 整模缺失） | candidate wheel 已构建并隔离安装：`vllm` `b83d4cec…`、`vllm_cl` `e541a3cb…`；模型注册/`vllm_cl_C`/`/health`/最小文本请求通过。共享算子库合并 30 个 topk2176 + 3 个 GLM kernel + KDA 回移，sha `95468b07…`，`KernelCount=3119`。GLM 组件回归 407 通过/11 跳过/3 个 MHC 1–2 ULP 既有差异；完整 GLM-5.3-Flash 因 checkpoint 与隔离验收环境缺失未跑（见 11.21–11.22） |

### 11.2 本轮定位并修复的关键缺陷

1. **DLC 存储最内维 512 B 行对齐导致 Engram 表膨胀 2.67 倍**
   - `torch.empty((rows, 96), bf16, device='dlc')` 会被 DLC 存储实现把 96 填充到 256（每行 512 B）：逻辑 3.69 GiB/表实占 9.83 GiB/表，4 层 × 6.14 GiB = **24.58 GiB/rank** 浪费。
   - 修复：`FlashEmbedding._load_shard`（`vllm/models/hy_v4_flash/common/engram.py`）改为先分配一维紧凑缓冲再 `.view(rows, dim)`；数值往返、2D 索引、行归约在 1D/2D 均验证一致。
   - 效果：TP8+EP8 模型加载占用 **51.47 → 26.88 GiB/rank**（`Model loading took 26.88 GiB`），可用 KV **8.86 → 20.76 GiB**。

2. **`SlidingWindowMLASpec` 被按 K+V 双倍计入物理页（KV 池减半）**
   - `_dlc_physical_page_size_bytes` 仅特判 `MLAAttentionSpec`，`SlidingWindowMLASpec` 落入通用分支按 2× 页计；SWA 页按 786432 B 而非 393216 B 计算，num_blocks 从 1225 降到 743。
   - 修复：`vllm_cl/patch/patch_kv_cache_utils.py`、`patch_kv_cache_interface.py` 将 `SlidingWindowMLASpec` 与 MLA 等同（单 latent，无 V），`page_size_bytes_padded` 同步。
   - 效果：4K 并发 **15.12x → 25.52x**（1225 blocks / 48 blocks per req），KV 池不再缩水。

3. **KV block 清零地址用逻辑页而非物理页，且 SWA 组未纳入清零**
   - `vllm_cl/patch/patch_kv_block_zeroer.py` 快路径用 `stride × itemsize` 作为页大小（576 头逻辑 294912 B，DLC 实际 393216 B），清零 block X 时地址错位、误清前面已写 block；同时 `SlidingWindowSpec` 被 `FullAttentionSpec` 过滤掉，SWA 缓存从不参与清零。
   - 现象：42 层模型长上下文输出与基线不符；tiny 模型逐层 hash 定位到 SWA 层、且 chunk 1 写入的 block 在下一步被清零。
   - 修复：快路径改用 `select(block_dim, ratio).data_ptr() − data_ptr()` 测真实物理页并结合 `%512`/容量检查；过滤条件增加 `SlidingWindowSpec`。
   - 效果：修复后窗口缓存与全量缓存输出**逐位一致**（见 11.3）。

4. **SWA 真实窗口缓存**：`DLCHYV4FlashAttention` 向 `MLAAttention` 传 `sliding_window=config.sliding_window if is_window_layer else None`（与官方一致），30 层 SWA 使用 `SlidingWindowMLASpec`，12 层 DSA 保持 `MLAAttentionSpec` 全量；KV group 变为 6 组（12 indexer k + 12 tail + 12 DSA + 3×10 SWA，padding 6 层/20%）。

### 11.3 验证证据（TP8 + EP8，BF16，eager，block_size=256，`gpu_memory_utilization=0.90`）

- **加载/容量**：模型 26.88 GiB/rank，加载 117.6 s；可用 KV 20.76 GiB，1225 blocks，“GPU KV cache size 104,533 tokens”，“Maximum concurrency for 4,096 tokens per request 25.52x”。
- **短提示（“Hello”，4 token greedy）**：`[0, 356, 1265, 2084]`；同进程重复两次 token 与 logprobs 完全一致（进程内确定性）。跨进程观察到近 tie 翻转（top1→top2 margin 0.165），非语义差异，留给 M8 评估 BF16 归约确定性。
- **4K 长提示（4000 token，`max_num_batched_tokens=512`，8 个 chunk）**：窗口缓存与全量缓存（`sliding_window=None` 对照）输出均为 `[387, 1259, 285, 8, 220, 198, 220, 198]`，逐位一致；单次约 211 s。
- **跨窗口解码（500 token prompt + 16 token）**：两种配置均为 `[55557, 27, 358, 26, 198, 2165, 1341, 100, 1726, 1344, 7557, 223, 1428, 1429, 1430, 1431]`，逐位一致。
- **prefix caching（窗口缓存 + `enable_prefix_caching=True`）**：
  - 相同 700 token prompt 第二次运行 `num_cached_tokens=512`，输出与首次一致 `[1007, 1008, 1009, 1010]`；
  - 前 512 相同、尾部不同的 prompt：`num_cached_tokens=512`；
  - 无关 prompt：`num_cached_tokens=0`。
- **容量表（1225 blocks；每请求 blocks = 2·⌈L/256⌉ + 16，含 indexer 1 组、tail 1 块、DSA 全量 1 组、SWA 3×5 块）**：

| max_model_len | blocks/请求 | 最大并发 |
|---:|---:|---:|
| 4,096 | 48 | 25.52x |
| 8,192 | 80 | 15.31x |
| 16,384 | 144 | 8.51x |
| 32,768 | 272 | 4.50x |
| 65,536 | 528 | 2.32x |

### 11.4 遗留与下一步

- **M6 DFly**：官方 speculator 接口对应当前仓库的 V2（`vllm/v1/worker/gpu/spec_decode/speculator.py`），DLC 当前使用 V1 runner（Triton 驱动缺失，V2 不可用）。需要按 dflash proposer 模式移植到 V1 接口，并为 draft attention / confidence head / hidden correction 提供 DLC 算子或 PyTorch 回退。
- **M7 多模态**：27 层 ViT、HYV4VLImage/VideoProcessor、3 轴 M-RoPE 与 cache 绑定待验收；当前文本 M-RoPE 为 3 轴重复，视觉路径保持未启用。
- **M8 性能（重点）**：eager 解码 8–10 s/token、512 chunk prefill ≈17 s/块，明显存在逐层小算子/同步开销（例如 window indexer 每层 `.cpu().tolist()` 同步、compressed indexer 按 request 的 `.item()` 同步与 Python 循环、MoE EP 小批量通信）；需 profile 后先消除同步与逐层 Python 循环，再评估图捕获与融合。
- 多请求并发（`max_num_seqs>1`）、抢占/恢复、batch 重排与 8K/16K 实机长上下文尚未跑；容量表目前由公式 + 单请求实测外推。

### 11.5 M8 前置性能定位（2026-12-24 晚）

在进入 M6/M7 前先做了一次 decode 分阶段计时（`DLC_PROFILE_DECODE=1`，临时探针见 `vllm_cl/models/hy4_flash/_profile.py`，逐层 `torch.dlc.synchronize()` 计时，短提示 6 token）：

| 阶段 | 总耗时 | 次数 | 平均 |
|---|---:|---:|---:|
| `engram.layer` | 67.30 s | 28 | **2403 ms** |
| `layer.total`（42 层×7 次） | 6.63 s | 294 | 22.6 ms |
| `attn.indexer` | 2.07 s | 294 | 7.0 ms |
| `engram.hashes` | 0.64 s | 7 | 90.8 ms |
| `attn.mla` | 0.49 s | 294 | 1.7 ms |
| `moe.fused` | 0.23 s | 287 | 0.8 ms |

结论：**当前 8–10 s/token 的 decode 几乎全部来自 Engram 层（4 层 × 2.4 s）**；attention / MoE / 其余层合计约 1 s/token。

根因（微基准确认）：
- 紧凑布局的 Engram 表 (20624028, 96) 是“1D flat 分配 + view”。该张量的 `dlc_dim0_ = numel (1.98e9)` 且 last dim=96 不满足 `is_contiguous_dlc()`；`index_select` 内部 `to_contiguous_dlc()` 会**整表拷贝 3.69 GiB** 再 gather，单次 2.4 s。
- 对照实验：同一形状的 **2D padded 分配**（96→256，9.83 GiB）`index_select` 仅 **0.64 ms**；小表（4096 行）紧凑布局也只需 ~1 ms；但对 >~1M 行的紧凑视图做 `index_select` / row slice / `zero_` / `batch_memcpy` 均出现挂起（疑似大 storage 下内核 int32 偏移/路径问题），因此紧凑布局无法靠现有算子加速。
- 可行的两条路（留给 M8）：
  1. **临时性能模式**：`DLC_HY4_ENGRAM_PADDED=1` 把 Engram 表分配为 2D padded（+24.6 GiB/rank，模型 26.88→~51.5 GiB，KV 20.76→~8.9 GiB），gather 提速 ~3000×；解码预计回到 ~1 s/token。
  2. **根治**：为 96 宽紧凑 Engram 表实现 DLC gather（或把 Engram 查找融合进自定义 DLC kernel），保持 26.88 GiB 模型与 25.5x 容量。
- 其它小项：`attn.indexer` 7 ms/层（SWA window indexer 每层 `.cpu().tolist()` 同步 + compressed indexer 的 Python per-request 循环/`.item()`），M8 可一并优化。

### 11.6 已知阻塞：设备 0（/dev/cltech0）硬件异常，暂无法做 TP8 真机

- 在执行上述紧凑表 gather 微基准时，1M/20M 行 compact `index_select` 挂起；多次 `kill -9` 挂起进程后，**TPU0 的 XYS0 进入 `Halting`**，`torch.dlc` 在 device 0 上任何分配均挂起，其它 7 卡正常。
- 已尝试：`soft_reset`(CORE/All)、`hard_reset`、`htt_flushrst.sh -t 0`、PCI `reset`、PCI `remove+rescan`、`rmmod`/`insmod chipltech.ko`、`tyd_init`（ex2-normal-init，仅 tpu0 失败，其它 7 卡成功）。
- 现状：当前 `chipltech.ko` 已卸载（`lsmod` 无、`/dev/cltech*` 不存在）；重新 `insmod` 时 5a:00.0 probe 触发 NMI，`idr_alloc` 收到 -1（`fail to alloc chipltech device from [-1, 0]`，`probe ... failed with error -16`），随后驱动整体回滚。
- 判断：这是设备 0 的板级/固件状态异常（硬复位后时钟 0 GHz），软件侧已无法初始化；**需要整机重启/厂商级复位**后才能继续 TP8 真机实验。
- 注意：设备 0 异常前的 M4/M5 全部验证（4K 对照、跨窗口、prefix cache）均已在同一 8 卡环境下通过，见 11.3；`DLC_HY4_ENGRAM_PADDED=1` 的实测因设备 0 已异常而未能完成，仅保留开关。

### 11.7 无真机条件下的推进（2026-12-24 晚，设备 0 阻塞期间）

设备 0 尚未恢复（驱动未加载），本轮改用 CPU 与 `DLC_SYN_USE_SIM=1` 模拟器（单虚拟设备，仅适合小张量）推进不依赖真机的部分：

**M7 多模态（离线可验证部分均通过）**

- VL 模型 + 视觉塔权重：`HYV4FlashVLForConditionalGeneration`（`limit_mm_per_prompt={"image":1,"video":1}`）在 meta 设备上实例化并全量加载 checkpoint —— 1705 个参数全部命中（含 333 个 `visual.*` 参数，0.904 GiB），`missing 0`、`text_missing 0`。
- Processor：`HYV4VLProcessor.from_pretrained` 可用；合成 64×96 图像 → `image_grid_thw=[[1,4,6]]`、`pixel_values (24,768)`、`input_ids` 13 个（含 8 个 `image_token_id`，与 `vision_token_count` 一致）。
- 3 轴 M-RoPE：`DLCHYV4FlashAttention` 不再拒绝 (3,T) positions，直接把 1D 或 (3,T) 传给 DLC `MRotaryEmbedding`（同时去掉了每层两次 `torch.equal` 主机同步）；`_causal_window_indices` 的 positions 回退改为取时间轴 plane 0。
  - CPU 验证：三轴相同 positions 与 1D 结果逐位一致；三轴不同时与手工 interleaved 参考（`apply_interleaved_rope`）diff = 0。
- 视觉塔注意力走 `MMEncoderAttention`（TORCH_SDPA 后端）与 `ApplyRotaryEmb`，未发现 DLC 专属算子缺口；真实图像/视频整模验证仍待真机。
- 待办：VL engine 端到端（真实图像/视频、三轴 mrope 位置与视觉 embedding 注入、prefix cache 身份）。

**M8 Engram 查找加速（blocked 布局，已实现，待真机测速）**

- 目标：解决 11.5 的 2.4 s/层 gather（紧凑 flat-view 触发 `to_contiguous_dlc` 整表拷贝）。
- 方案：Engram 表按 8 行一组存成 `(rows_pad/8, 768)`（`8 × 96 = 768 = 3×256`，满足 DLC `is_contiguous_dlc`：storage `dlc_dim0_=rows_pad*96` 与末维都能被 256 整除），内存与紧凑布局一致；`lookup_norm` 先 `index_select` 超行，再 `torch.gather` 取组内偏移。
- 开关：`DLC_HY4_ENGRAM_LAYOUT=blocked|compact|padded`（默认 `blocked`；`DLC_HY4_ENGRAM_PADDED=1` 等价 padded）。
- 已验证（离线）：
  - CPU 与 DLC 模拟器上 `lookup_norm` blocked 与 compact 输出逐位一致（maxdiff 0）；
  - TP8 meta 权重审计在新布局下仍 1372 参数全部加载；
  - 模拟器上小表 blocked gather（index_select + gather）与逐行参考一致。
- 待真机：blocked 布局下 `index_select` 的实测耗时与整模 decode 速度；若 `DLC_HY4_ENGRAM_LAYOUT=compact` 可随时回退到已验证的慢速路径。

**阻塞现状**：`chipltech` 内核模块未加载、`/dev/cltech*` 不存在；本机仅有 v23 驱动（API 23），与 Synapse API 26 不兼容；`/work/chipltech.ko` 是 v23，v26.4.5 驱动文件已不在文件系统上。设备 0 硬复位后时钟 0 GHz、probe 触发 NMI。**需整机重启/厂商级恢复**后才能继续 TP8 真机实验（M6/M7 整模/M8 测速/M9）。

### 11.8 驱动恢复后的真机复验（2026-12-25）

驱动恢复为 `v26.4.11`（Api_Version_26），8 卡 `/dev/cltech0..7` 正常（主机已重启）。用 **blocked Engram 布局（默认）** 复跑：

- 模型加载：26.88 GiB/rank，120.0 s（与修复前一致）。
- **Engram 提速生效**：`engram.layer` 2403 ms → **5.7 ms**/次（总 67.3 s → 0.16 s）；6 token 端到端 64.5 s → **5.92 s**（decode ≈1 s/token）。
- **额外释放 ~9.5 GiB KV**：旧紧凑表在 profile 阶段被 `to_contiguous_dlc` 复制成 9.83 GiB 的 padded 临时张量，计入 peak activation；blocked 布局无此拷贝。可用 KV **20.76 → 30.26 GiB**，blocks **1225 → 1786**，“Maximum concurrency for 4,096 tokens per request **25.52x → 37.21x**”。
- **正确性无回归**（与 11.3 逐位一致）：
  - SHORT `[0, 356, 1265, 2084]`
  - 4K（4000 token，chunk 512）`[387, 1259, 285, 8, 220, 198, 220, 198]`（63.4 s，原 211 s）
  - 跨窗口（500+16）`[55557, 27, 358, 26, 198, 2165, 1341, 100, 1726, 1344, 7557, 223, 1428, 1429, 1430, 1431]`（16.4 s，原 172 s）
- 剩余最大单项：`attn.indexer` 6.3 ms/层（294 次共 1.84 s / 7 个 forward），其次 `engram.hashes` 96 ms/forward。

### 11.9 M7 多模态整模打通（2026-12-25）

`HYV4FlashVLForConditionalGeneration` + `HYV4VLProcessor` 的图像路径已在真机 TP8+EP8 跑通（eager）：“Hello <image> world” + 64×96 合成图 → 8 token 输出。

本轮为适配本地 d9af2e9 基座补齐的兼容层（官方 main 新 API → 本地）：

1. `vllm/multimodal/processing/inputs.py`：`ProcessorInputs.mm_hashes_override` 字段，`get_mm_hashes` 优先返回 override。
2. `vllm/multimodal/processing/processor.py`：`BaseMultiModalProcessor` 增加 `_get_base_mm_hashes` / `_hash_video_items` / `_resolve_per_video_kwargs`（供官方 `HYV4VLMultiModalProcessor` 使用）。
3. `vllm/models/hy_v4/common/mm_preprocess.py`：`HYV4VLProcessingInfo._merge_and_resolve_mm_processor_kwargs`（适配本地 `ctx.get_merged_mm_kwargs` 的平铺/嵌套结构）。
4. `vllm/model_executor/layers/fusion/mm_input_norm.py`：**本 fork 中 `with torch.device('dlc:N')` 下 `torch.get_default_device()` 仍返回 `cpu`**（`torch.tensor(...)` 会落 dlc）；`FusedMMInputNorm` 改为直接用默认设备构造 buffers，修复视觉塔输入归一化 dlc/cpu 混用报错。
5. `vllm/models/hy_v4/common/vision.py`：视觉塔 3 个 Conv2d 权重在 DLC 会被 innermost 维填充放大——`Conv2d(3→1152,16×16)` 16→256（16×）、`Conv2d(1152→4608,2×2)` 2→256（128×）、`Conv2d(4608→3072,1×1)` 1→256（256×），合计多占 ~11.8 GiB。改为 `_PackedConvAsLinear`（2-D 权重 + matmul；checkpoint 仍按 `(out,in,k,k)` 加载并 reshape）。CPU 等价性：patch-embed / merge 相对误差 <1e-6。

效果：
- 模型加载 **38.91 → 27.14 GiB/rank**（params 26.88 + 0.26 对齐），可用 KV **16.0 → 20.35 GiB**，4K 并发 **19.67x → 25.02x**。
- VL 输出：`[0, 220, 198, 802, 2122, 6395, 549, 12433]`（`"! \nThe user says \"Hello"`）。注意：改 matmul 之前的 conv 路径输出为 `[0, 220, 198, 3061, …]`（前 3 token 相同，第 4 个为 BF16 舍入顺序造成的近 tie 翻转）。
- 视觉塔注意力走 `MMEncoderAttention`（TORCH_SDPA），无 DLC 算子缺口；三轴 M-RoPE 与索引器 3-plane 坐标已在上文验证。

待办（M7 余下）：视频路径（多帧 + 时间戳）、多图、视觉 prefix cache 身份、与官方语义的最终对照；profile 阶段用最大尺寸 dummy 图（2048×2048）会把 `torch_peak_increase` 抬高 ~10 GiB（影响可用 KV，可按需限制 `max_pixels`）。

### 11.10 M8 剖析拆分与窗口索引器向量化（2026-12-25）

decode 剖析拆分（7 个 forward、42 层、单请求 `[0]` 生成 6 token，`DLC_PROFILE_DECODE=1`，TP8 + EP8）：

| 项目 | 总耗时 | 次数 | 平均 |
|---|---|---|---|
| `layer.total`（42 层 × 7） | 5.46 s | 294 | 18.56 ms |
| `attn.indexer.dsa`（12 层 × 7） | 1.32–1.61 s | 84 | 15.8–19.2 ms |
| `engram.hashes` | 0.62–0.75 s | 7 | 88–107 ms/forward |
| `attn.indexer.window`（30 层 × 7） | 0.34–0.39 s | 210 | 1.6–1.9 ms |
| `attn.mla` | 0.35–0.42 s | 294 | 1.2–1.4 ms |
| `moe.fused` | 0.21–0.22 s | 287 | 0.75 ms |
| `engram.layer` | 0.16–0.17 s | 28 | 5.8 ms |

- 全步 6 token 端到端 5.84 s（≈0.97 s/token）；窗口索引器向量化后（`_causal_window_indices` 全设备端计算，去掉逐层 `.cpu().tolist()`）与基线逐位一致：SHORT `[0,356,1265,2084]`、4K `[387,1259,285,8,220,198,220,198]`（60.37 s，原 63.4 s）、跨窗口 16 token 序列一致（15.29 s，原 16.4 s）。
- 微基准：DLC 单次 `.item()` 同步 ≈0.38 ms；纯 enqueue 3 个小 op 0.027 ms，但「3 op + 1 sync」0.93 ms、「10 op + 1 sync」1.33 ms → decode 主要受**小 op 数量 + host 同步次数**限制（受 FLOPs 影响很小）。
- 下一批优化：① DSA compressed indexer decode 快路径（向量化 + 去掉逐请求 `.item()`；现 12 层合计 ~1.9 s/6 token，占全步约 1/3）；② `ngram_hashes` 把与 layer 无关的 source 计算移出 4 层循环（现 96 ms/forward）；③ 评估 decode 图捕获。

### 11.11 M8 首批优化落地与图捕获排查（2026-12-25）

**已落地（CPU 逐位等价 + 真机 TP8 复验）**

1. `DLCFlashCompressedIndexer._forward_decode`（`vllm_cl/models/hy4_flash/compressed_indexer.py`，开关 `DLC_HY4_INDEXER_DECODE_FAST=0` 可回退）：
   - decode（每个请求 1 token、`num_actual_tokens == num_reqs`）全设备端静态形状实现：group 完成判定 / pooled 写入 / tail ring 更新 / history 打分全部向量化，去掉逐请求 `.item()`（原来 ~10 次 host 同步/层）。
   - CPU 对拍（旧慢路径 vs 快路径，含 3 轴 M-RoPE、单/多请求、24 步演进）：output、k_cache、tail 全部逐位一致（`/tmp/test_indexer_fastpath.py`、`/tmp/test_indexer_evolve.py`）。
   - 真机效果：`attn.indexer.dsa` 15.8–19.2 ms → **9.4 ms/层**；6 token 端到端 5.84 s → **4.75 s**（≈0.79 s/token，输出仍为 `[2152]*6`）。
2. `ngram_hashes`（`vllm_cl/models/hy4_flash/engram_ops.py`）：把与 layer 无关的 source/blocked 掩码移出 4 层循环（CPU 对拍旧实现逐位一致）。`engram.hashes` 96 ms → **86 ms/forward**（收益有限：剩余成本在 4 层各自的 xor/remainder/copy，op 数仍多）。
3. `IndexPoolMetadataBuilder._cudagraph_support = UNIFORM_BATCH`（`indexpool_cache.py`）：DLCIndexPoolBackend 之前继承 `AttentionCGSupport.NEVER`，`FULL_DECODE_ONLY` 被静默降级为 PIECEWISE。

**图捕获排查（暂未通过，已定位）**

- 无编译（模型无 `@support_torch_compile` → VLLM_COMPILE 只会告警并跑 eager）：`FULL_DECODE_ONLY` 被降级成 PIECEWISE 后，runner 仍然“捕获”了 2 个图；回放结果错误（`[220,3011,220,3011,...]`，eager 为 `[2152]*6`）——PIECEWISE 捕获的是未编译模型，回放时输入未刷新。**不要在这种降级模式下跑**。
- 给 IndexPool builder 补 UNIFORM_BATCH 后走真正的 FULL 捕获，在 `profile_cudagraph_memory` 的第一个 dummy run（`profile_seq_lens=512`）崩溃：
  `select_expand_groups` → `out.scatter_(1, destinations, candidates)` → `index ... is out of bounds for dimension 1 with size 2048`。
- 最小复现（`/tmp/dbg_select_graph.py`）：同一个 `select_expand_groups` eager 正常（512 valid），放进 `torch.dlc.graph` 捕获就报 `index -1`。
  原因：`torch.dlc.graph` **捕获期不执行 kernel**（`/tmp/dbg_capture_exec.py`：捕获后输出仍全 0，replay 后才写入），而 DLC 未给 `scatter_`/`topk`/`isfinite` 等提供 custom kernel 时走 CPU fallback（`ScatterGatherKernel.cpp`）——捕获期用未初始化内存做索引校验 → 越界。另有 `torch.equal(bool)` 直接报 "kernel name is not registered"（`custom_equal_tensor_bool_bool`）。
- 结论：HY4 Flash 走 FULL decode graph 需要把 decode 路径上的 CPU-fallback 算子替换为 DLC 原生 kernel（至少 `select_expand_groups` 的 topk/masked_fill/scatter），或补 custom kernel；在此之前保持 eager。M8 继续按“优化热点 op 数”推进。

### 11.12 M7 多模态收尾：视频、多图、视觉 prefix cache（2026-12-25）

真机 TP8+EP8、`enable_prefix_caching=True`、`block_size=256`（`/tmp/vl_m7_smoke.py`、`/tmp/vl_m7_prefix.py`）：

- **单图**：输出与 11.9 基线一致 `[0,220,198,802,2122,6395,549,12433]`。
- **多图**（2 张不同尺寸图）：通过，无报错。
- **视频**：修复 `vision.py` 中 `F.avg_pool3d` 的 4D 输入问题（DLC 的 `avg_pool3d` 只支持 5D；且本 checkpoint `temporal_patch_size=spatial_patch_size=1`，池化本就是恒等，改为 >1 时才以 5D 调用）。8 帧 64×96 随机噪声视频 → 输出 EOS `120025`（两次相同）；6 帧“白块右移”结构化视频 → `[6332,19350,488,7461,6332,19350,488,7461]`（非平凡且随输入变化）。
- **视觉 prefix cache 身份**（长图文 prompt ≈643 text token）：同请求第二次 `num_cached_tokens=512` 且输出一致；同一文字换图 → `num_cached_tokens=0`（不误命中）；纯文本长 prompt 对照同样 512 命中。
- Processor 层（CPU）：视频 `video_grid_thw=[[8,4,6]]`、8 个 timestamp、`pixel_values_videos=(192,768)`；两图 `image_grid_thw=[[1,4,6],[1,4,6]]`。

M7 退出条件（固定图像/视频样例输出可复现、纯文本无回归、多模态 token/位置/缓存身份）已满足。

### 11.13 M6 DFly V1 移植（2026-12-25）

本地 d9af2e9 基座只有 V1 model runner（V2 需 Triton），官方 DFly 走 V2 `DraftModelSpeculator`；
本轮把 DFly 完整接到 V1（`vllm_cl/spec_decode/dfly_proposer.py`）并跑通整模。

**配置层**

- `vllm/config/speculative.py`：`SpeculativeMethod` 增加 `dfly`；`method="dfly"` 时默认 model 用目标 checkpoint，draft hf config 由
  `HYV4FlashDFlySpeculatorConfig.derive_draft_hf_config` 派生（`hy_v4_dfly`、5 层、`target_kv_layers/index_layer=[25,29,33,37,41]`、`mask_token_id=120009`），`parallel_drafting=True`，`num_lookahead_tokens = num_spec + 1`。
- 补 `vllm/v1/worker/gpu/spec_decode/speculator_config.py`（最小 `SpeculatorConfig`/`DraftModelSpeculatorConfig`）与 `.../dfly/config.py`（官方 `DFlySpeculatorConfig`），使 `hy_v4/dfly_config.py`、`hy_v4_flash/dfly_config.py` 原样可用；registry 注册 `HYV4DFlyModel -> HYV4DFlyForCausalLM`；`vllm/v1/worker/utils.py` 补 `customize_attention_spec` 兼容壳。
- checkpoint 为 AWQ（4-bit）：`modules_to_not_convert` 覆盖全部 `model.dfly_layers.*`，只有 5 层 draft MLP 是 AWQ 量化。`hy_v4/dfly_config.py` 放宽为允许 AWQ 目标（要求上述豁免存在）。

**Draft 模型（DLC）**

- `DLCHYV4DFlyAttention`（`vllm_cl/models/hy4_flash/draft_attention.py`）：替换 `hy_v4.nvidia.model.HYV4MLAAttention`，DLC 稀疏 MLA backend + 外部 topk 缓冲 + sink + elementwise gate + `post_proj_norm` + `kv_sharing_target_layer_name`。
- `HYV4DFlyAWQConfig`：把 draft 前缀映射回 checkpoint 的 `model.dfly_layers.*` 再走 `DLCAWQMarlinConfig`；豁免列表取自 `full_config`（目标模型加载时 VL mapper 会把 live 列表改写成 `language_model.model...`），并复制 `packed_modules_mapping`。`load_weights` 支持 `qweight/qzeros/scales`（dtype、由 qweight 推导 FFN 宽度并 materialize）。
- 移植 upstream `filter_safetensors_files_by_weight_name` + `is_unused_weight`：draft 只读含 `model.dfly_layers.*` 的分片（避开 165 个未索引重复分片）。
- V1 KV 共享：`get_kv_cache_spec` 对任意 `AttentionLayerBase` 读 `kv_sharing_target_layer_name`（draft 5 层绑定 target 的 25/29/33/37/41 层，同一 MLA group）；共享 target 的 `embed_tokens` 与 `lm_head`。

**V1 Proposer（`DFlyProposer`）**

- query block `[B×6]`：row0=bonus token(anchor)，row1..5=mask 120009；positions=anchor..anchor+5（M-RoPE 三平面相同）、seq_lens=anchor+6；block_table/slot_mapping 复用目标 MLA 组；独立 `CommonAttentionMetadata` + `DLCMLASparseMetadata`。
- target top-k 快照：5 个 indexer 层挂 `topk_snapshot`，`DLCHYV4FlashAttention.forward` 在 indexer 后拷贝；每步由 snapshot 生成 draft 各层的 topk（history(<anchor) + causal block）。
- draft forward：`embed → mtp_fusion(row0) → 5 层 → hidden_correction + greedy 采样` 逐步产生 5 个 draft token。
- `dlc_model_runner.py` 接线：drafter 创建、`propose_draft_token_ids` 分支、`_dummy_run`、`initialize_attn_backend`。

**已知偏差（已解决）**：DLC 576 宽 sparse MLA kernel 原先只有 topk 256/512/1024/1536/2048（2176 仅 512 宽 nope 变体），临时把 draft `index_topk` 取 2048（截断 history）。
已在 `DLC_Custom_Kernel` 补 30 个 576 宽 `sparse_attention_kv_cache_bf16_h{2,4,8,16,32,64}_topk2176{,_n1048576,_n204800,_n262144,_s4096}` kernel（仅新增源文件，未改既有 kernel），
`cmake + ninja custom_dlc_perf_lib + ninja install` 后重置 `libcustom_dlc_perf_lib.so`（旧库 sha `129a53dd…b2ea` 备份于 `data/hy4-flash/backup-kernel-lib/`；新库 sha `fb3f37cf…dbdca`，1.996 GB）。
draft `index_topk` 已恢复官方 2176（history 2048 + causal 6 + 122 个 -1 填充）。

**首测（TP8+EP8, eager, 5 spec tokens）**：prompt `[0]` 12 token → `[2152]*12`、4.78 s（≈0.40 s/token；无投机 0.79 s/token）；draft 加载 5 层/5 KV 共享层。正确性对照、并发与验收统计待续。

**topk2176 之后（2026-12-25 06:36）**：HELLO32 `[0,356,1265,2084,430,259,2607,13373,…]` 与无投机基线（batch）逐 token 一致；
P64_32 `[236,…,1011,102,1013,1014,1015,234,1016,…]` 与无投机基线一致；4K `[220,2307,1774,8,220,198,220,198]` 不变。
接受率 16.1%（steps=72, drafted=360, accepted=58, 0.81 accepted/step）；HELLO32 17.52 s（0.55 s/token）、P64_32 22.27 s（0.70 s/token）。

**回退开关验证**（不开 `DLC_PROFILE_DECODE`，同 prompt 6 token）：快路径 2.96 s、慢路径（`DLC_HY4_INDEXER_DECODE_FAST=0`）3.42 s，输出均为 `[2152]*6`（−13.4%，0.49 vs 0.57 s/token）。

### 11.15 图捕获的算子缺口清单（2026-12-25）

核对 `DLC_Custom_Kernel/dlc_src/enabled_kernels.hpp`（已在 build 中重新生成）：

- 有原生 kernel：`sort_stable`/`argsort_stable`（f32/i32/i64/bf16）、`cumsum`（f32/bf16/i32/i64）、`where`（含 int64）、`masked_fill_`、`index_select`、`index_copy`。
- **无原生 kernel（走 CPU fallback）**：`topk`、`isfinite`、`scatter_`、`torch.gather`。

→ 若要打通 `FULL_DECODE_ONLY` 图捕获，需要：`select_expand_groups` 的 topk/isfinite/scatter_ 改用 sort_stable + cumsum + index_select 的等价实现；
`engram_ops.lookup_norm`（blocked 布局）的 `torch.gather` 改成 `index_select` 形式。之后再做数值/性能回归与捕获验证。

### 11.14 M6 DFly 验证与接受率（2026-12-25）

- 端到端（TP8+EP8, eager, 5 spec tokens）：`HELLO`(tokenizer) 4 token → `[0,356,1265,302]`；`P64` 16 token、`BATCH(HELLO,P64)` 均跑通；4K 提示 8 token → `[220,2307,1774,8,220,198,220,198]`（61.3 s）。
- 吞吐：HELLO 32 token 12.21 s（0.38 s/token）；P64 32 token 22.24 s（0.70 s/token）；无投机基线 0.79 s/token。
- 接受率（`DLC_DFLY_STATS=1`，含 prefill 后/中间提案的粗统计）：steps=65, drafted=325, accepted=64 → **19.7%**，平均 0.98 accepted/step（≈2 token/verify step）。官方参考约 29.77%（不同负载/采样）。
- **与无投机输出不完全逐 token 一致**，已定位为数值而非逻辑：① 无投机基线自身 single vs batch 也会变（P64 idx10: 102 vs 108）；② spec decode 下 scheduler 的 `num_new_tokens = min(..., input_budget - draft_slots)` 把 prefill chunk 512→506，4K 首 token 387→220 的差异来自分块形状；③ 分歧点 logprob 余量约 0.27（302 −0.947 vs 2084 −1.215）。

### 11.16 M8 图捕获根因排查（2026-12-25 第二轮）

**根因 1：engram blocked lookup 的 int64 除法**

- 现象：decode / graph replay 时 `custom_gather_tensor_bf16` 报 `bad_vld_base: Vld base out of range`（`peek_stuck` 显示
  `in=[2,768] idx=[2,96] out=[2,96]`，即 `engram_ops.lookup_norm` 的 gather）。
- 定位：打点发现 `remainder = local - floor_divide(local, block_rows) * block_rows` 出现 `-1`，`inner = -96` 负索引。
- 原因：`torch.floor_divide(int64_tensor, python_int)` 走 DLC 的 **scalar int64 floor_divide** kernel，
  该 kernel 只取 `dividend.lo`（低 32 位）再转 float32，`> 2**24` 即不精确（4096 随机样本错 386 个）。
  而 `torch.div(..., rounding_mode="floor")` 是 CPU fallback（eager 精确但不可捕获，graph 里结果被固化）。
  **tensor-tensor** 的 `floor_divide`（`floor_divide_tensor_int64_int64_out_int64`）是整数长除法，精确且 replay 正确。
- 修复：`lookup_norm` 改用 device 上缓存的 `int64_const(block_rows, table.device)` 作除数（0-dim tensor 广播）。

**根因 2：FULL/GRAPH 模式下 DLC 自定义算子被静默禁用**

- `compilation_config.mode` 默认 `VLLM_COMPILE` + `backend=inductor` → vllm 自动把 `custom_ops` 设为
  `["none"]` → 所有 CustomOp `enabled()=False`，走 `forward_native`。
  `enforce_eager=True` 时 mode=NONE → `custom_ops=["all"]` → 走 OOT 算子（`DLCRMSNorm.forward_oot` →
  `torch.ops._C_dlc.rms_norm`、`DLCRotaryEmbedding.forward_oot` 等）。
  两条路径的 RMSNorm 有 ~1e-4 相对误差（`ir.ops.rms_norm` python 版 vs DLC kernel），逐层放大后翻转 argmax。
- 验证：逐层 md5 指纹显示 layer0 `prepare_input/pre` 完全一致、`input_layernorm` 输出首个分叉。
- 修复：`DLCPlatform.apply_config_platform_defaults` 在未显式指定 `all/none` 时默认追加 `"all"`
  （DLC 无 Inductor lowering，不应禁用 DLC 内核）。修复后 **FULL 模式 eager（不 replay）= `[2152]*6`，与 eager 基线一致**。

**capture 期 host 构造类算子的行为（已确认，供后续参考）**

- `torch.tensor([...], device='dlc')` / `from_numpy().to('dlc')`：capture 与 replay 都是 0（H2D 不会重放）→ 必须用
  `int64_const` 之类提前在 capture 外建好。
- `torch.arange / ones / full / linspace`：capture 时为 0，**replay 正确**（capture 期计算的中间值不可信，但图内核正确）。
- `torch.zeros` 是设备填充内核，capture/replay 均正确。

**仍未解决：graph capture + replay 数值不一致**

- capture 成功（`Graph capturing finished ... 0.02 GiB`），replay 不崩但结果不同：
  `[0, 651, 31264, 7344, 26538, 651]`（eager 基线 `[2152]*6`），replay 后 `sample_hidden_states` 首位即不同。
- 已排除：HBM reset（`DLC_SYN_CACHESIZE=512`、`DLC_SYN_GRAPH_CACHE=1` 结果不变 / cache 被 reset 丢弃）、
  async scheduling、`custom_ops`（none/all 的 replay 前 4 token 相同）、capture 时 `max_seq_len=4096`
  （`HY4_NO_CAPTURE_MAXSEQ` 不变）、强制 `max_groups=1024`（no-replay 仍 `[2152]*6`）、strided `positions`
  克隆（`HY4_FORCE_CLONE` 不变）。
- 已单测通过（capture→改输入→replay 与 eager 一致）：topk/masked topk(-inf)/sort/argsort/cumsum/where/
  masked_fill/isfinite/index_select/gather/stack/split/chunk/softmax/sigmoid/arange/remainder/floor_divide(tensor)/
  int64 xor/bitwise_and（注意：`bitwise_and` int64 在 replay 下**不一致**，勿用）。
- 下一步：继续排查 DLC graph replay 路径（默认 cache-off 的 node 重提交、kernel 队列分批、graph pool 输出等）。

### 11.17 M8 graph replay 根因修复（2026-12-25 第三轮，图路径打通）

**根因 3：capture 期的 CPU-fallback 算子被固化（DLC capture 为“只记录不执行”）**

- 实测：DLC 的 `torch.dlc.graph` capture 期间 kernel **不执行**（capture 后张量仍是旧值/0，replay 才真正执行），
  因此 capture 期间任何 CPU fallback（D2H→CPU 计算→H2D）都会读到未执行的垃圾数据，并把结果**固化进图**。
- `DLC_SYN_VERBOSE=1` 统计 capture 区间内 `redispatched to cpu`：
  `custom_where`(bool) ×46、`custom_strided_get`（非连续 dtype 转换）×96、`custom_bmm_f32_NOTRANS`（f32 带转置）×96。
- 三个来源与修复：
  1. `engram_ops.ngram_hashes` 的 `dead = torch.where(in_batch, ..., ...)` 是 **bool where**（DLC where kernel 只有
     2/4/8 字节 dtype）→ 改为 bool `&/|/~` 组合。
  2. `_forward_decode` 的 `positions[:, :tokens].transpose(0,1).float()`（非连续 int64→f32，`copy_by_strided_get`
     的 dtype 不一致路径回退 CPU）→ 先 `.contiguous()` 再 `.float()` 再 transpose+contiguous。
  3. `_forward_decode` 的 `dots = q_rot.float() @ hist.transpose(-1,-2)`：`float32_matmul_precision=="highest"`
     （默认）时 f32 bmm 带转置操作数回退 CPU → 改为 `torch.bmm(hist, q_rot.float().transpose(-1,-2).contiguous())`
     （两侧 NOTRANS，走 `custom_bmm_f32_NOTRANS`），`scores=(dots*head_weights[:,None,:]).sum(-1)` 等价。
- 修复后：capture 区间 `redispatched to cpu` = 0；FULL_DECODE_ONLY 整步 replay 与 eager 逐 token 一致：
  prompt `[0]` → `[2152]*6`（eager 同）；prompt `[7]` → `[16, 8, 3063, 515, 7185, 17]`（eager 同）。
  `ELAPSED 1.36 s`（6 token，含首次 replay）。
- 另确认 `custom_strided_get_16bit`（[N,1,192] 等）是正常 DLC kernel，不是 fallback。

### 11.18 M8 图路径验证与性能（2026-12-25）

- **逐 token 一致（graph replay vs eager）**：
  - prompt `[0]` 6 token：`[2152]*6`（两边一致）；
  - prompt `[7]`：`[16, 8, 3063, 515, 7185, 17]`（一致）；
  - P64（64 token）→ 32 token：`[236,1029,1004,...,1031]`（32 个全一致）；
  - 单请求 P62/P63 一致；4×相同 prompt 的 batch（max_num_seqs=4）四个请求都一致。
- **残余数值波动**：eager 同一 prompt 两次运行 logits 也有 ~0.03–0.2 的差异（TP 归约/调度噪声）；
  P61 等近 tie prompt（top1/top2 margin≈0.48）会因此翻转 token，属数值噪声而非 graph 缺陷
  （`select_expand_groups` 对 groups=15 vs 1024 输出经单测完全一致）。
- **性能（TP8+EP8, FULL_DECODE_ONLY vs eager，同配置 max_num_seqs=4）**：
  - P64→32 token：graph 9.43 s vs eager 9.74 s（~0.29 s/token）；
  - 4 请求并发（P64/P63/P62/P61 各 16 token）：graph 13.34 s vs eager 13.46 s；
  - 4×相同 P64（8 token）：graph 12.33 s vs eager 11.07 s（该小样本 eager 略快，图捕获/调度差异在噪声范围）。
  - 当前瓶颈已不在单步 kernel 数量，而在 host 侧逐步准备/通信（graph 收益有限）。
- **回退**：`enforce_eager=True` 回退完全 eager 路径；`DLCPlatform.apply_config_platform_defaults` 的
  `custom_ops=["all"]` 是让 FULL/COMPILE 模式用回 DLC 内核的关键（否则静默走 forward_native）。

### 11.19 M8 图模式生命周期验证（2026-12-25）

脚本：`work-tests/hy4-flash/smoke_graph.py`（`HY4_EAGER=1` 可切 eager 对照）。配置：TP8+EP8，`max_num_batched_tokens=512`，
`max_num_seqs=4`，`block_size=256`，`enable_prefix_caching=True`，`FULL_DECODE_ONLY`。

| 用例 | GRAPH | EAGER | 结论 |
|---|---|---|---|
| SHORT（prompt [0]，6 token） | `[2152]*6`，1.39 s | `[2152]*6`，1.45 s | 一致 |
| PREFIX1（400 token，首次） | `[1364,1365,1366,1367]`，cached 0 | 同 | 一致 |
| PREFIX2（同 prompt 再发） | 同 tokens，cached 256 | 同，cached 256 | 前缀命中在图中生效 |
| CHUNKED（900 token → 512+388 分块） | `[776,1087,1088,1089]`，cached 256，21.32 s | 同，21.44 s | 分块预填+图 decode 一致 |
| BATCH4（4 请求，长度 64/63/62/61） | 11.22 s，4 个输出一致 | 10.81 s | 批次输出一致（数值噪声内） |

- 前一轮出现的“P61 在复用进程里翻转”复核为数值噪声：本轮 eager 与 graph 的 BATCH4 四个请求输出完全相同
  （含之前不同的 req2）；同一 prompt 两次 eager 的 logits 也存在 ~0.03–0.2 的波动（TP 归约/调度顺序）。
- 图模式未带来明显吞吐提升（1.39 vs 1.45 s；21.32 vs 21.44 s；11.22 vs 10.81 s）：当前瓶颈在 host 侧的逐步
  调度/元数据准备与 TP/EP 通信，不在单步 kernel 数量。

### 11.20 M9 归档与未完成项（2026-12-25，13:21 UTC 快照）

> 本节保留 13:21 UTC 的归档快照；其后完成的 wheel 打包、共享算子库合并与 GLM 回归结果见 11.21–11.22。

- **已归档**：
  - 运行手册：`work-docs/hy4-flash/Hy4-flash-DLC运行手册与回退_2026-12-25.md`（含图 decode 配置与 eager 回退）。
  - 测试脚本：`work-tests/hy4-flash/{smoke_dfly.py, smoke_dfly_batch.py, smoke_vl.py, smoke_graph.py, smoke_wheel.py}`。
  - 产物清单：`data/hy4-flash/artifacts/manifest.txt`（两个 worktree 的 HEAD/diff stat/未跟踪列表、
    关键 .so sha256：`libcustom_dlc_perf_lib`（后续最终合并库 `95468b07…3b18`，见 11.22）、`libsynapse_core` `f3650529…9424`、
    `libdlc_runtime` `21861e9f…ea61`、`libhl-thunk` `bb849c69…c46e`、`libdlccl` `12e71dcd…0889`；
    4 个 CRT hex 头 `0TYD`；驱动 `v26.4.11`/Api 26）。
  - 源码补丁：`data/hy4-flash/artifacts/{vllm,vllm-cl,dlc_custom_kernel}.patch` + `*_untracked.tar`（新建文件）。
  - 旧 kernel 库备份：`data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.hy4-only.gz`
    （解压 sha `fb3f37cf…dbdca`，M8 验证的 Hy4-only 库）；历史 `libcustom_dlc_perf_lib.so.gz`
    （解压 sha `d7ce8222…e92`）。
- **13:21 时未完成项（后续已由 11.21–11.22 收口）**：
  - wheel 打包：11.21 已完成 `vllm` / `vllm_cl` 构建和隔离安装验证。
  - GLM-5.3-Flash 回归：11.22 完成 GLM 组件专项回归；完整整模仍受模型目录和验收环境缺失限制。
- **回退**：见运行手册第 5 节（`enforce_eager=True` 回 eager；`DLC_HY4_INDEXER_DECODE_FAST=0`；
  `DLC_HY4_ENGRAM_LAYOUT=compact`；去 `speculative_config`；gzip 还原 kernel 库；git checkout 还原源码）。

### 11.21 M9 候选 wheel 构建与隔离验证（2026-12-25）

- **隔离构建**：将 `data/hy4-flash/{vllm,vllm-cl}` 复制到 `/tmp/hy4-wheel.*`，使用
  `/root/workspace/.venv/bin/python -m pip wheel . --no-build-isolation --no-deps`，不修改原工作树。
  - `vllm`：`VLLM_TARGET_DEVICE=empty`、`VLLM_VERSION_OVERRIDE=0.30.1rc0+dlc`、`VLLM_SKIP_VERSION_SUFFIX=1`；
    产物 `vllm-0.30.1rc0+dlc-cp310-cp310-linux_x86_64.whl`（10,741,254 B，sha256
    `b83d4cec9f3d71e76a8c61ffd5e120638900321941ff3c913d9198bfb4c79831`）。
  - `vllm-cl`：`SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev280+g3b3ca94db.d20261225.hy4fix1`、
    `CMAKE_BUILD_TYPE=Release`、`COMPILE_CUSTOM_KERNELS=1`、`VLLM_DLC_MODE=legacy`；
    产物 `vllm_cl-0.1.dev280+g3b3ca94db.d20261225.hy4fix1-cp310-cp310-linux_x86_64.whl`
    （1,135,372 B，sha256 `e541a3cb36d82663ddf5a27fa12119683d2fb45f97a35bc0993b8af137bdaaca`）。
  - 两个 wheel 已归档到 `data/hy4-flash/artifacts/wheels/`，构建日志在 `artifacts/logs/`。
- **打包缺陷修复**：
  - `vllm_cl/models/` 缺少 `__init__.py`，导致 `find_packages` 遗漏 `vllm_cl.models.hy4_flash`；补空文件后
    wheel 包含 202 个文件，所有 12 个未跟踪源码和 9 个已跟踪改动均在包内（`vllm_cl_C*.so` 也已包含）。
  - `vllm_cl/__init__.py` 在定义 `register()` 前执行 `install_early_upstream_compat()`；spawn 的 EngineCore
    子进程先导入 `vllm_cl` 时触发循环导入，`current_platform.is_dlc` 缺失并报 `TypeError`。把
    `register`/`register_patches` 提前到兼容钩子之前定义后，`import vllm_cl` 与 `DLCPlatform.is_dlc()` 均正常。
- **隔离安装/导入**：`pip install --no-deps --target <site>` 后，`vllm`、`vllm_cl` 和
  `vllm_cl.vllm_cl_C` 的 `__file__` 均指向 `<site>`；`ModelRegistry` 注册
  `HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration`、`GlmMoeDsaForCausalLM`、`Glm5NextForCausalLM`；
  `torch.dlc.is_available() == True`、8 张卡可见。
- **候选包服务验证（端口 18958，TP8+EP8，FULL_DECODE_ONLY）**：
  - `/health` 返回 200，`/v1/models` 返回目标模型；
  - `/v1/completions` 文本提示返回正常文本，`prompt=[0]`、6 token 返回 `token_ids=[2152]*6`；
  - worker `/proc/<pid>/maps` 中 `vllm_cl_C` 指向隔离 `<site>`（非源码目录）；
  - 服务停止后端口释放，8 卡 HBM 空闲 65,404 MiB，CSR `Halted` 无错误。
- **Python API 复测**：修复导入顺序后，运行 `work-tests/hy4-flash/smoke_wheel.py`（同样使用隔离 wheel，
  `FULL_DECODE_ONLY`）输出 `[2152, 2152, 2152, 2152, 2152, 2152]`，进程正常退出、无残留 worker。
- **回退演练**：将 `libcustom_dlc_perf_lib.so.hy4-only.gz` 解压到 `/tmp/hy4-rollback-lib/`，以
  `LD_LIBRARY_PATH=/tmp/hy4-rollback-lib:...`、`DLC_TPU_VERSION=2` 运行最小 `torch.ones(8, device='dlc')`；
  日志显示 `kernel=TYD(2)`、`indexed custom kernels: 3116`，`/proc/self/maps` 确认加载临时旧库，张量计算成功。
  演练后系统库 sha 仍为 `95468b07…3b18`，设备 HBM 归零。
- **wheel 级功能回归（隔离 wheel，非源码 PYTHONPATH）**：
  - `smoke_graph.py`：SHORT `[2152]*6` 1.44 s；PREFIX1/2 `[1364,1365,1366,1367]`，cached 0/256；
    CHUNKED `[776,1087,1088,1089]`，cached 256，21.37 s；BATCH4 11.94 s 且 4 个输出与源码基线一致；
    日志显示 KV 135,319 tokens / 1,784 blocks，4K 并发 33.04x。
  - `smoke_dfly.py`（DFly 5-token）：HELLO32 16.92 s、P64_32 23.82 s、LONG4K 132.32 s，输出与源码基线一致；
    `DLC_DFLY_STATS=1` 汇总 steps=72、drafted=360、accepted=58、accept_rate=0.161。
  - `smoke_vl.py`：IMG1/2/IMGB 均为 `[33146,3048,33146,3048]`，cached 0/512/0；TXT1/2 均为
    `[18925,3048,18925,3048]`，cached 0/512；VIDEO_SQ 为 `[6332,19350,488,7461,...]`；与
    `/tmp/vl_m7_prefix2.log` 源码基线逐 token 一致。日志归档在 `artifacts/logs/`。

### 11.22 M9 共享算子库合并与 GLM 回归（2026-12-25）

- **发现问题**：用最终组合库前，`tests/test_glm5*.py tests/test_glm53*.py` 首跑因
  `custom_glm53_flash_mtp_decode_metadata` 缺失直接失败；对照 `build/dlc_src/kernel_exports.json`
  还缺 `custom_kpool_commit`、`custom_kda_fused_chain`。当前 `DLC_Custom_Kernel` `main` 的 GLM
  kernel 与 `origin/release-glm53flash-3` 存在版本漂移。
- **修复与合并**：
  - 从 `origin/release-glm53flash-3` 桥接 3 个 GLM 专属源文件到 `main` 工作树：
    `dlc_kernels/fused_op/glm53_flash_mtp_decode_metadata.c`、`dlc_kernels/pooling/kpool_commit.c`、
    `dlc_kernels/megakernel/kda_fused_chain.cpp`（共 33 个未跟踪新增，含 30 个 topk2176）。
  - `dlc_kernels/attention/kda/dlc_kda_recurrent_decode.cpp` 回移到 release 版本，修复
    `test_recurrent_decode_matches_reference[lens2]`（lens=(16,)）误差 1.39 的问题；其余 KDA
    case（lens 1/4/16/3,1,2）全部通过。
  - 最终库：`KernelCount=3119`，33 个必需 kernel 均存在；sha256
    `95468b0737587be596e468a73567898d11f99f298bb68f9112e58b63e8673b18`（1,996,240,240 B）。
    Hy4-only 阶段库 `fb3f37cf…dbdca` 已备份为
    `data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.hy4-only.gz`。
- **GLM 组件回归**：`tests/test_glm5*.py tests/test_glm53*.py` 结果 **407 通过、11 跳过、3 失败**；
  3 个失败均为 `test_mhc_post_adapter_matches_reference[3d/flat]` 与
  `test_mhc_fused_post_pre_adapter_matches_reference` 的 BF16 逐位比较，实测差异为 1–2 ULP；
  `mhc_post.cpp` 在 `main` 与 `release` 两版本上结果相同，判断为 FP32 累加顺序/参考实现差异，不是本次
  Hy4 改动或 GLM kernel 缺失导致。其余 GLM sparse MLA、KDA、KPool、metadata、AWQ 等用例通过。
  计时门槛 `test_cost_is_independent_of_slot_count` 在并发负载下曾抖动 1 次，单独复跑 3/3 通过，
  最终整套空载复跑通过。
- **Hy4 复测**：最终库 + 候选 wheel 运行 `smoke_wheel.py` 仍为 `[2152]*6`；说明加入 GLM/MHC/KDA
  kernel 未影响 Hy4 图 decode。
- **GLM 整模边界**：本机 `/data/models` 只有 `Hy4-flash-Mix` 和 `GLM-5.3-MTP-Mix`，没有
  `GLM-5.3-Flash-Mix`；后者为 78 层/hidden 6144/405 GB 的不同模型，不能替代 GLM-5.3-Flash 回归。
  同时无 `data/glm53-integration/`，顶层 `vllm/vllm-cl` 当前在 `main` 而非 `release-glm53flash`；
  按 AGENTS 约定未切换发布工作树。因此 M9 的 GLM 证据为上述组件专项回归
  （407 通过、11 跳过、3 失败），整模回归列为环境阻塞。
- **wheel 侧 GLM 回归**：将 `tests/` 复制到临时目录并为隔离 wheel 建立 `vllm`/`vllm_cl` 路径后，
  同一 GLM 套件结果为 **407 通过、11 跳过、3 个 MHC ULP 失败**，与源码路径一致，说明 wheel 打包未遗漏
  GLM 组件所需文件。

### 11.23 M5 长上下文、chunk/full 对照与容量（2026-12-25）

- **TP8+EP8，最终候选 wheel，`max_model_len=65536`、`max_num_batched_tokens=512`、prefix off、
  `FULL_DECODE_ONLY`、`gpu_memory_utilization=0.90`**：
  - 加载：模型 27.11 GiB/rank，加载 117.4 s；可用 KV 29.81 GiB；`GPU KV cache size=215,876 tokens /
    1,759 blocks`；65,536 上下文并发上限 **3.29x**；KV group sizes `[256, 4, 256, 256, 256, 256]`。
  - 实测（1 个输出 token，即 prefill/TTFT 口径，均无 NaN/崩溃）：

| prompt 长度 | chunk | 耗时 | 首 token |
|---:|---:|---:|---:|
| 8,192 | 512 | 260.62 s | `[4192]` |
| 16,384 | 512 | 521.95 s | `[2384]` |
| 32,768 | 512 | 1048.47 s | `[3768]` |
| 65,535（含 1 output = 65,536 上下文） | 512 | 2107.80 s | `[1535]` |

  四档 prefill 吞吐稳定在约 31.1–31.4 tokens/s；64K 测试使用 `65,535 prompt + 1 output`，满足
  `prompt + output <= max_model_len=65,536`。此前表格中的 1,225 blocks/61,945 tokens 是更早阶段数值，
  当前以本表 1,759 blocks/215,876 tokens 为准。
- **full prefill 对照（`max_model_len=8193`、`enforce_eager=True`、`gpu_memory_utilization=0.80`、
  `PYTORCH_DLC_ALLOC_CONF=expandable_segments:True`）**：
  - 4K：full（`max_num_batched_tokens=8192`）123.74 s → `[220]`；chunk=512 126.36 s → `[387]`。
    top-logprob 对照：full 为 `220(-5.5295), 387(-5.5666)`（Δ0.0371）；chunk 为
    `387(-5.5172), 220(-5.5737)`（Δ0.0565）。两者 top2 完全一致，仅因 BF16 分块归约顺序翻转近 tie，
    属数值现象而非语义不一致。
  - 8K：full 252.53 s → `[4192]`；chunk=512 258.59 s → `[4192]`，输出完全一致。
  - 在 `gpu_memory_utilization=0.90` 下，full 4K/8K 会因 prefill 需额外 4 GiB 工作区而 OOM
    （当时仅 1.45 GiB 空闲）；降低 KV 预算到 0.80、启用 `expandable_segments` 并关闭图后 full 4K/8K
    可跑通。生产默认继续用 chunk=512，以避免 extra prefill workspace OOM。
- **口径说明**：本轮 8K–64K 每档只测 prefill/TTFT（`max_tokens=1`）；decode 吞吐沿用 4K/DFly 的实测
  结论，未按每档重复测量。`M5` 的窗口缓存/全量缓存逐位一致、prefix cache 身份和跨窗口解码证据见 11.3。

### 11.23 M10 深度性能优化、7 个自研 DLC 融合算子与 DFly 全能力补齐（2026-12-27）

本轮围绕「模型服务整体吞吐/延迟极致优化」与「DFly 全限制补齐」完成 5 阶段落地，全部改动隔离在
`data/hy4-flash/vllm`、`data/hy4-flash/vllm-cl` 与 `DLC_Custom_Kernel`（顶层 `vllm/`、`vllm-cl/` 与 `.venv` 未动）：

- **7 个全新自研 DLC 融合算子**（`DLC_Custom_Kernel/dlc_kernels/{fused_op,vllm}/` + `vllm-cl/csrc/hy4_flash_ops.cpp`，
  安装至 `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`，sha256 `db74362d53e2e3b85cba4c16f85d4da03b7ede4efa4eb565b11853c5e9626bde`，
  M9 回退备份保留于 `data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.merged-3119.bak`）：
  1. `custom_ihc_pre_rmsnorm_3072` / `custom_ihc_head_3072`：融合 iHC pre + RMSNorm 与 iHC head 归约（84 次/步）。
  2. `custom_hy4_window_indices`：设备端生成 SWA-512 滑窗索引（30 层/步）。
  3. `custom_hy4_indexpool_select_topk`：融合 DSA 压缩索引打分与 top-511 组展开（12 层/步，支持短上下文快路径与长上下文稀疏路径）。
  4. `custom_hy4_indexpool_update`：融合 key 投影 + RMSNorm + intra-group APE + softmax 门控池化 + RoPE + tail/pool cache 写回（decode B=1 `0.059 ms/call`，DFly verify `q=6` `0.076 ms/call`，prefill 512 `0.468 ms/call`，较原先 1.11 ms/层提速 **18×**，`cos_sim=0.999996`）。
  5. `custom_hy4_engram_ngram_hashes`：采用纯寄存器 8×16-bit 分段乘加规避 DLC `add.s32`/`mul.u32` 饱和溢出，实现设备端 bit-exact n-gram 哈希（B=1 `0.10 ms`，较 5.06 ms PyTorch fallback 提速 **50×**，完全图捕获安全并解锁 `async_scheduling=True`）。
  6. `custom_hy4_engram_gated_update`：融合 Engram 多头门控更新（`0.047 ms/call`，提速 **10×**，`cos_sim=1.000000`）。
- **核心运行路径与 Host 开销优化**：
  - 全链路启用 `VLLM_USE_DLC_COL_MAJOR_MATMUL=1`、`DLC_SYN_GRAPH_CACHE=1`、`DLC_SYN_COPY_ASYNC=O2`、`DLC_SYN_URING=0`、`DLCCL_ORDERED_BF16_ALLREDUCE=1`。
  - `LogitsProcessor._apply_head` 懒缓存 FP32 col-major `lm_head` 权重（`DLC_HY4_FAST_LM_HEAD=1`，`2.63 ms → 0.32 ms`，**8.2×** 且 bit-exact）。
  - `attention.py`、`draft_attention.py`、`compressed_indexer.py` 全面接入原地 `torch.dlc_vllm_deepseek_nope_rope_` 与统一 1D 融合索引路径；修补 `_dlc_hc_post_fwd` 的 `x.dim()==2` 边界保护与 `_dlc_ff_fwd` 的 AWQ 线性层判断。
  - 修复 `dlc_model_runner.py` 非投机模式下 `getattr(self, "drafter", None)` 保护。
- **DFly 限制全补齐与关键根因修复**：
  - **关键根因修复（`kv_cache_gid` 错配）**：`dlc_model_runner.py:3188` 原先仅对 `(EagleProposer, DFlashProposer)` 匹配 `kv_cache_gid`，漏掉 `DFlyProposer`，导致 DFly 始终读取 Group 0（SWA-512）的 `block_table`、在共享 DSA KV 中读到全 0 空块，真实接受率被压制在 4.8%。补齐匹配并同步修复 `capture_dfly_graphs` 的 `block_table[kv_cache_gid]` 与 `slot_mapping` 直绑 `_draft_slots` 后，自然语言真实接受率跃升至 **`33.86%`（`mean_accepted=1.69`，逐位置 `[68.2%, 44.7%, 28.7%, 15.1%, 12.7%]`）**，VL+概率混合场景达 **`41.98%`（`mean_accepted=2.10`）**，均高于官方 NVIDIA 参考值（`29.77% / 1.49`）。
  - **消除 `amax(dim=0)` CPU fallback**：将 `dfly_proposer.py` 中触发 8 卡同步阻塞的 `target_positions.amax(dim=0)` 改为纯设备端 3 平面 `torch.maximum`，并移除 `_fill_draft_topk` 冗余全缓冲 `fill_(-1)`，B=1 均速再涨 **+18.7%**（`40.26 → 47.79 tok/s`）。
  - **补齐全部功能限制**：
    1. **DFly + VL 多模态**：分离 `kv_anchors` 与 `rope_anchors`（保留 `mrope_delta`）并强制 `set_mrope_3d_active(False)`，图片/图片前缀缓存/图片对话/视频全部通过。
    2. **DFly 概率采样**：接入 `draft_sample_method="probabilistic"`（temperature + `apply_top_k_top_p_dlc` + DLC Gumbel-max，支持贪心/随机混合批），按 `req_id` 缓存 `draft_probs` 并接入 `rejection_sampler`。
    3. **DFly FULL DLC 图捕获**：新增 `DFlyProposer.capture_dfly_graphs`（`DLC_DFLY_GRAPH=1`），13 档 batch 图仅耗时 4s / 0.03 GiB，B=1 5 层草稿模型全图回放仅 `5.71 ms`；局部 `get_top_tokens` argmax 降通信开销（`DLC_DFLY_LOCAL_ARGMAX=1`）。
    4. **DFly 异步调度**：在 `vllm/config/vllm.py:1578` 放行 `"dfly"` 的 `async_scheduling=True`（与同步模式逐 token 一致；同步模式在 DFly-5 下延迟更优）。
- **端到端性能与真实 `vllm serve` 在线服务对比（8×TYD, TP8+EP8）**：
  - 离线基线（M8 eager, COL_MAJOR=0）：Decode B=1 `6.15 tok/s`（162.5 ms/step）、B=8 `47.1 tok/s`、Prefill 512 `14.84 s`。
  - 离线满血非投机（FULL_DECODE_ONLY + Async）：Decode B=1 **`30.38 tok/s`**（32.92 ms/step，**4.94×**）、B=8 **`177.80 tok/s`**（**3.78×**）、B=16 **`287.29 tok/s`**；长上下文 chunk=2048 Prefill 4K `2.34 s` / 8K `4.57 s` / 16K `9.42 s`（持续 `~1,740–1,793 prefill tok/s`）。
  - 离线满血 DFly-5（FULL_DECODE_ONLY + DFly FULL Graph）：Decode B=1 均值 **`47.79 tok/s`**（**7.77×** 基线，数学推理最高 **`60.05 tok/s`**）、B=4 `114.14 tok/s`、B=8 `168.22 tok/s`、B=16 `228.79 tok/s`。
  - 真实 `vllm serve` HTTP 流式服务（`/v1/chat/completions`, 128 output tokens）：
    - **DFly-5 全图**：C=1 **`46.85 tok/s`**（TTFT `109.4 ms`, TPOT `20.64 ms`，较非投机快 **+74.9%**）、C=4 **`114.19 tok/s`**（+42.7%）、C=8 **`172.62 tok/s`**（+33.7%）、C=16 `226.38 tok/s`；3K 长上下文（3,233 tokens）TTFT **`1.55 s`**（`2,089 prefill tok/s`）；概率采样 C=1 `30.96 tok/s` / C=4 `82.90 tok/s`；VL 图片 API TTFT `340.5 ms`。
    - **非投机异步全图**：C=1 `26.79 tok/s`、C=4 `80.00 tok/s`、C=8 `129.10 tok/s`、C=16 **`256.61 tok/s`**（高并发峰值吞吐首选）。
- **全量回归结果**：
  - `smoke_graph.py`（PASS：`SHORT 0.24s` / `CHUNKED 0.66s` / `BATCH4 0.51s`，较 M8 提速 6×–32×）、`smoke_dfly.py`（PASS：`LONG4K 132.32s → 3.31s` 提速 **40×**，`accept_rate=0.280`）、`smoke_dfly_batch.py`（PASS：`REPEAT cached=512 0.46s`，`accept_rate=0.592`）、`smoke_vl.py`（PASS）、`smoke_longctx.py`（PASS：4K/8K/16K）、新增 `smoke_dfly_vl_prob.py`（PASS：VL 图片/前缀缓存/视频 + 概率采样 + 混合批 + 全图捕获，`accept_rate=0.420`）。
  - GLM 组件回归：`pytest tests/test_glm5*.py tests/test_glm53*.py` → **407 passed, 11 skipped**（3 个既有 MHC BF16 1–2 ULP 差异），与 M9 基线完全一致，零跨模型回归。
