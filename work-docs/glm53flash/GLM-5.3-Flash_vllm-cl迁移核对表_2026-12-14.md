# GLM-5.3-Flash 的 vllm-cl 迁移核对表

> **2026-12-15 归档说明**　下文按 12 月 14 日的验收快照记录。插件分支随后更名为 `qingluo_feat_306_261214`，对应 [vllm-cl #306](https://github.com/ChipLTech/vllm-cl/issues/306) 和 [PR #308](https://github.com/ChipLTech/vllm-cl/pull/308)。重写提交信息后，`144d06c2c0` 对应 `a64e08775c`，18 笔提交的文件树逐一相同。见[迁移方案第 9 节](GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md)的提交对照表。

配套 [代码迁移及合并方案](GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md) · 2026-12-14 · 已核对 122 / 122 个文件 · [验收报告](GLM-5.3-Flash_vLLM与vllm-cl迁移验收报告_2026-12-14.md)

集成分支 `integration/glm53flash@144d06c2c0` 基于 `origin/main@de10c4bd`。路径均相对 `vllm-cl/`。一行对应一个发布侧文件，按原计划首次处理批次分组。提交列列出实际改变该路径的集成提交，跨路径迁移另标新位置。

已迁入 92 个，已拆分 22 个，主线已有 4 个，已排除 4 个。113 个发布侧路径在集成差异中同名出现，另有 1 个清零模块迁至新位置，其余 8 个路径保留主线或排除。集成相对主线另有 21 个发布侧清单以外的路径，见附表。

- 行数来自 `git diff --numstat e3fa546f 8877152a`。主线独有工作以 `git diff e3fa546f de10c4bd` 为依据。
- “双方修改”表示两边都改过且隔离合并未出现文本冲突，仍需检查行为。“冲突”列出以 `de10c4bd` 合并 `8877152a` 时的冲突块数。当前为 105 个仅发布侧修改，8 个双方修改无文本冲突，9 个文件共 27 处冲突。
- “已拆分”含按模型隔离、提取部分行为及改放新模块。证据列是测试范围，具体通过数、跳过、整模限制和日志见验收报告。测试批次有重叠，不累加为独立用例数。

| 批次 | 首次处理范围 | 文件数 | 新增 | 删除 |
|---|---|---:|---:|---:|
| P0 | 测试环境和发布范围 | 8 | 139 | 20 |
| P1 | 调度与跨进程原型 | 5 | 790 | 39 |
| P2 | 缓存规划与基础算子 | 47 | 10389 | 1531 |
| P3 | KDA 与前缀缓存 | 18 | 5540 | 0 |
| P4 | 多组 MTP 与 V1 整步融合 | 28 | 7289 | 62 |
| P5 | TP4 offload 与可选路径 | 14 | 4002 | 0 |
| P6 | V2 集成复核 | 2 | 385 | 397 |
| 合计 | 全部发布侧差异 | 122 | 28534 | 2049 |

## P0 测试环境和发布范围

仅为缺失可选依赖的单测提供兼容，集成测试加载真实依赖。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/conftest.py` | +104 / -0 | 仅发布侧 | 已拆分 `ed33606`、`3513b63` 真实媒体依赖下执行两套测试 |

保留主线，忽略发布侧排版差异。环境变量文件仅增加集成所需的开关声明。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/__init__.py` | +0 / -1 | 双方修改 | 主线已有 `de10c4bd` 保留主线平台与 PrivateUse1 入口，发布差异仅空行 |
| `vllm_cl/envs.py` | +8 / -4 | 仅发布侧 | 已拆分 `dd64816` 舍弃发布排版，新增模型开关注册，严格校验保留未知项报错 |
| `vllm_cl/patch/patch_attention_v1_common.py` | +0 / -1 | 仅发布侧 | 主线已有 `de10c4bd` 仅空行差异，保留主线 Attention 补丁 |

排除生成文件。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/_version.py` | +3 / -3 | 仅发布侧 | 已排除 构建时生成，避免覆盖插件版本 |

未发现静态或动态引用，排除未使用工具。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/_searchsorted_utils.py` | +23 / -0 | 仅发布侧 | 已排除 发布最终树与主线均无调用，未带入未使用工具 |

保留主线 Qwen 校验、递推和日志行为，通用清理另评。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/ops/gdn_linear_attn.py` | +1 / -1 | 双方修改 | 已排除 保留主线 Qwen 的数据校验，GLM 单独走 DLC KDA 层 |
| `vllm_cl/patch/patch_fused_recurrent.py` | +0 / -10 | 双方修改 | 已排除 仅清理非 GLM 打印，保留主线递推与日志 |

## P1 调度与跨进程原型

扩展已有输出，保留 pending commits 和归档字段。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/kv_cache/types.py` | +8 / -0 | 仅发布侧 | 已拆分 `ed33606`、`19d4366`、`4fff0dc` 按组清零和归档字段经 replace、spawn 与真实消息队列传递 |

优先迁同号块测试，补异步加载、延迟释放和共享池耗尽。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_group_owned_zeroing.py` | +618 / -0 | 仅发布侧 | 已迁入 `19d4366` CPU回归 |

分批增量注册，同步清单，验证主进程与子进程幂等。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/__init__.py` | +13 / -0 | 仅发布侧 | 已拆分 `19d4366`、`3513b63` 保留主线插件顺序和补丁幂等性，验证服务多进程导入 |
| `vllm_cl/patch_import_manifest.yaml` | +84 / -0 | 双方修改 | 已迁入 `3513b63`、`144d06c` 51 个路径唯一，逐项检查被补丁模块存在，打包清单随 wheel 提供 |

先接配置和平台选择，P2 隔离 GLM 页布局。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/platform.py` | +67 / -39 | 仅发布侧 | 已拆分 `ed33606`、`3513b63`、`0101016` DLC 平台登记模型开关，仅 GLM 选用专有调度器，CLI、spawn、Qwen 回归 |

## P2 缓存规划与基础算子

隔离 GLM 的按组容量、页大小和 Tail，保留 overlay 与 DCP。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/patch_kv_cache_utils.py` | +640 / -109 | **冲突 4 处** | 已拆分 `ed33606`、`19d4366`、`4fff0dc` 分组算法见 `kv_cache/glm53_layout.py`，DCP、overlay 与 TP4 场景分流 |
| `vllm_cl/patch/patch_kv_cache_interface.py` | +54 / -15 | 仅发布侧 | 已迁入 `19d4366` 布局、空页与分组清零回归 |
| `vllm_cl/kpool_cache_layout.py` | +71 / -0 | 仅发布侧 | 已迁入 `19d4366` 布局、空页与分组清零回归 |
| `vllm_cl/patch/patch_kpool_cache_manager.py` | +162 / -0 | 仅发布侧 | 已迁入 `19d4366` 布局、空页与分组清零回归 |

按组处理槽位、清零和页表提交，校验脏标记。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/patch_kv_block_zeroer.py` | +607 / -126 | **冲突 4 处** | 已拆分 `19d4366` 将分组清零放入 `kv_cache/zeroer.py`，主线共享路径保留，同号页测试 |
| `vllm_cl/patch/patch_block_table.py` | +131 / -66 | 仅发布侧 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/patch/patch_block_table_commit.py` | +72 / -0 | 仅发布侧 | 已拆分 `20886c6` GLM 脏行提交测试，其他布局保持主线行为 |
| `vllm_cl/kpool_worker_slots.py` | +454 / -0 | 仅发布侧 | 已拆分 `20886c6` 与 `kpool_context.py` 分离执行上下文，验证重排和槽位 |

状态池、原生状态复制及空页，核对设备布局。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/mamba_cache.py` | +107 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |
| `vllm_cl/patch/patch_mamba_state_copy.py` | +211 / -0 | 仅发布侧 | 已拆分 `6142383` 仅 GLM KDA 特化，非 GLM 保留批量拷贝 |
| `vllm_cl/patch/patch_mamba_state_pool.py` | +90 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |

按 P2 缓存、P3 元数据、P4 MTP、P5 可选能力拆分。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/dlc_model_runner.py` | +933 / -164 | **冲突 9 处** | 已拆分 `3513b63` 在主线 V1 上接入布局、元数据、归档和整步图，保留主线入批窗口 |

检查 worker 初始化、warmup 清零与能力检测。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/dlc_worker.py` | +50 / -43 | 仅发布侧 | 已拆分 `3513b63` 启动后清空空页，复核预热与回放 |

核对算子签名、AWQ 和融合算子。MTP 专用项随 P4。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/_custom_ops.py` | +418 / -867 | **冲突 2 处** | 已拆分 `95295be` 按需增加六个入口，保留主线 W8A16 和算子表面 |
| `vllm_cl/ops/activation.py` | +25 / -3 | 仅发布侧 | 已迁入 `95295be` 算子、布局与 GLM 整模回归 |
| `vllm_cl/ops/awq_marlin.py` | +42 / -12 | **冲突 1 处** | 已拆分 `95295be`、`dd64816` 主线与 GLM 的截断次序、权重逆变换、缓存失效回归 |
| `vllm_cl/patch/patch_fused_qk_rmsnorm.py` | +63 / -0 | 仅发布侧 | 已迁入 `95295be` 算子、布局与 GLM 整模回归 |
| `vllm_cl/patch/patch_mhc.py` | +225 / -0 | 仅发布侧 | 已迁入 `95295be` 算子、布局与 GLM 整模回归 |

验证 RoPE、MLA 布局和索引器。保留主线原地掩码。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/attention/mla.py` | +1 / -0 | 仅发布侧 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/attention/sparse_mla.py` | +310 / -82 | 双方修改 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/ops/deepseek_scaling_rope.py` | +1 / -1 | 仅发布侧 | 已迁入 `95295be` 算子、布局与 GLM 整模回归 |
| `vllm_cl/patch/patch_merge_attn_states.py` | +11 / -0 | 仅发布侧 | 主线已有 `de10c4bd` 发布侧只加旧 TODO，主线 `csrc/torch_bindings.cpp` 已注册，保留原实现 |
| `vllm_cl/patch/patch_mla_attention.py` | +11 / -2 | 双方修改 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/patch/patch_mla_indexer.py` | +454 / -14 | **冲突 1 处** | 已拆分 `20886c6` 保留主线原地掩码，验证持久缓冲、组内槽位与回放 |

注册 GLM 模型、索引器和 KPool，P3 接入 KDA 层。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/models/__init__.py` | +8 / -8 | 仅发布侧 | 已拆分 `3513b63` GLM 及 MTP 构造模块绑定，幂等性回归 |
| `vllm_cl/patch/models/glm5_indexer.py` | +325 / -0 | 仅发布侧 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/patch/models/kpool_indexer.py` | +398 / -0 | 仅发布侧 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |
| `vllm_cl/patch/models/patch_glm5next.py` | +303 / -0 | 仅发布侧 | 已拆分 `6142383` 模型构造入口重绑与参数加载，KDA 层独立实现 |

迁移缓存与页表测试，覆盖布局互斥、池耗尽及清零。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_block_table_commit_dirty.py` | +69 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |
| `tests/test_dlc_mamba_cache.py` | +591 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |
| `tests/test_glm5_kv_grouping_dlc.py` | +291 / -0 | 仅发布侧 | 已迁入 `19d4366`、`4fff0dc`、`6791203` CPU回归 |
| `tests/test_kpool_cache_layout.py` | +37 / -0 | 仅发布侧 | 已迁入 `19d4366` CPU回归 |
| `tests/test_kpool_cache_manager.py` | +257 / -0 | 仅发布侧 | 已迁入 `19d4366`、`4fff0dc`、`6791203` CPU回归 |
| `tests/test_kpool_weight_layout.py` | +83 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |
| `tests/test_kpool_worker_slots.py` | +152 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |
| `tests/test_kv_cache_capacity.py` | +20 / -3 | **冲突 2 处** | 已迁入 `19d4366` CPU及设备回归 |
| `tests/test_mamba_state_copy_native.py` | +194 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |
| `tests/test_slot_modes.py` | +171 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |

核对算子与模型契约，两侧索引器用例均保留。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_awq_marlin_swiglu.py` | +187 / -0 | 仅发布侧 | 已迁入 `95295be` CPU回归 |
| `tests/test_glm5_awq_weight_mapping.py` | +232 / -0 | 仅发布侧 | 已迁入 `95295be` CPU回归 |
| `tests/test_glm5_indexer_integration.py` | +181 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |
| `tests/test_glm5_new_fused_ops.py` | +793 / -0 | 仅发布侧 | 已迁入 `95295be` 设备回归 |
| `tests/test_glm5_op_integration.py` | +528 / -0 | 仅发布侧 | 已迁入 `95295be` 设备回归 |
| `tests/test_glm5_sparse_mla_nope512_op.py` | +185 / -0 | 仅发布侧 | 已迁入 `95295be` 设备回归 |
| `tests/test_glm5next_dlc_contract.py` | +229 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |
| `tests/test_mla_indexer_graph_buffer.py` | +9 / -7 | 双方修改 | 已迁入 `20886c6` CPU及设备回归 |
| `tests/test_sparse_attn_indexer.py` | +3 / -9 | 双方修改 | 主线已有 `de10c4bd` 两版测试 AST 一致，主线 DCP 全局 top-k 及 LSE 校验保留 |

## P3 KDA 与前缀缓存

卷积权重、状态、原生 checkpoint 和分段执行，P5 补融合。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/patch_kda.py` | +954 / -0 | 仅发布侧 | 已拆分 `6142383`、`70aaf21` 结合 `patch/models/glm5_kda.py`，分段、两种融合页表与后续状态对照 |
| `vllm_cl/patch/patch_linear.py` | +10 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |

图填充、分组元数据复用、H2D 合并和刷新。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/patch_gdn_prefill_metadata.py` | +111 / -0 | 仅发布侧 | 已拆分 `6142383` 实例缓存和 `worker/gdn_metadata.py` 分工，验证跨组与跨轮刷新 |
| `vllm_cl/worker/gdn_decode_reuse.py` | +124 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |
| `vllm_cl/worker/gdn_spec_metadata.py` | +342 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |
| `vllm_cl/worker/metadata_packer.py` | +241 / -0 | 仅发布侧 | 已迁入 `6142383` KDA、GDN 与前缀状态回归 |

验证数值和状态页，补非连续物理页及下步输出。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/references/kda_reference_dv_dk.py` | +412 / -0 | 仅发布侧 | 已迁入 `6142383` KDA 设备对照参考实现 |
| `tests/test_glm5_kda_chunk_prefill_op.py` | +338 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |
| `tests/test_glm5_kda_conv_update_op.py` | +578 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |
| `tests/test_glm5_kda_recurrent_decode_op.py` | +613 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |
| `tests/test_glm5_kda_token_state_pages.py` | +103 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |
| `tests/test_kda_checkpoint_destinations.py` | +151 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |
| `tests/test_kda_state_indices_pack.py` | +242 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |
| `tests/test_kda_state_pool.py` | +102 / -0 | 仅发布侧 | 已迁入 `6142383` 设备回归 |

验证普通及投机 padding、复用范围和元数据打包。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_gdn_decode_reuse.py` | +307 / -0 | 仅发布侧 | 已迁入 `6142383` CPU及设备回归 |
| `tests/test_gdn_prefill_metadata_cache.py` | +54 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |
| `tests/test_gdn_spec_metadata.py` | +678 / -0 | 仅发布侧 | 已迁入 `6142383` CPU及设备回归 |
| `tests/test_metadata_packer.py` | +180 / -0 | 仅发布侧 | 已迁入 `6142383` CPU回归 |

## P4 多组 MTP 与 V1 整步融合

重配构建并检查注册，验证两条 PyTorch 后端构建路径。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `csrc/glm53_flash_mtp_decode_metadata.cpp` | +82 / -0 | 仅发布侧 | 已迁入 `9654c95` 双 ABI 构建、注册和 K=1 至 7 元数据测试 |
| `csrc/kpool_commit.cpp` | +74 / -0 | 仅发布侧 | 已迁入 `20886c6` 双 ABI 构建、注册和 KPool 拒绝回滚测试 |

多组路由、采样、KPool 事务和拒绝回滚。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/models/patch_glm5_mtp.py` | +94 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` 逐组 MTP、换序和拒绝回滚 |
| `vllm_cl/patch/patch_eagle.py` | +297 / -59 | 仅发布侧 | 已拆分 `8b7cd6c` `patch/mtp_groups.py` 按 gid 与 backend 路由，主线单组路径保留 |
| `vllm_cl/patch/patch_rejection_sampler.py` | +6 / -1 | 仅发布侧 | 已迁入 `8b7cd6c` 逐组 MTP、换序和拒绝回滚 |
| `vllm_cl/kpool_speculative.py` | +641 / -0 | 仅发布侧 | 已迁入 `20886c6` MLA、KPool 事务与整模回放 |

按需启用 V1 整步融合，按步刷新状态，保留非融合对照。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/fused_decode.py` | +648 / -0 | 仅发布侧 | 已迁入 `9654c95` 整步图及采样回归 |
| `vllm_cl/worker/fused_decode_graph.py` | +466 / -0 | 仅发布侧 | 已迁入 `9654c95` 整步图及采样回归 |
| `vllm_cl/worker/fused_decode_metadata.py` | +269 / -0 | 仅发布侧 | 已迁入 `9654c95` 整步图及采样回归 |
| `vllm_cl/worker/fused_decode_readback.py` | +48 / -0 | 仅发布侧 | 已迁入 `9654c95` 整步图及采样回归 |
| `vllm_cl/worker/fused_decode_sampling.py` | +183 / -0 | 仅发布侧 | 已迁入 `9654c95` 整步图及采样回归 |

验证页表、捕获回放、拒绝、换序和多组元数据。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_drafter_dummy_cudagraph.py` | +8 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` CPU回归 |
| `tests/test_glm53_flash_mtp_metadata.py` | +316 / -0 | 仅发布侧 | 已迁入 `9654c95` 设备回归 |
| `tests/test_glm5_kpool_graph_rollback.py` | +65 / -0 | 仅发布侧 | 已迁入 `20886c6` CPU回归 |
| `tests/test_glm5_kpool_speculative_transaction.py` | +225 / -0 | 仅发布侧 | 已迁入 `20886c6` 设备回归 |
| `tests/test_glm5_mtp_fused_eh_norm.py` | +68 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` CPU及设备回归 |
| `tests/test_glm5_mtp_kpool_ops.py` | +143 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` 设备回归 |
| `tests/test_glm5_mtp_rejection_and_moe.py` | +100 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` 设备回归 |
| `tests/test_mtp_group_routing.py` | +732 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` CPU回归 |
| `tests/test_mtp_kpool_metadata.py` | +495 / -0 | 仅发布侧 | 已迁入 `8b7cd6c` CPU及设备回归 |
| `tests/test_patch_eagle_graph.py` | +147 / -1 | 仅发布侧 | 已迁入 `8b7cd6c`、`144d06c` 设备回归 |

验证整步图、采样、读回与 runner 行为。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `tests/test_fused_decode_device.py` | +489 / -0 | 仅发布侧 | 已迁入 `9654c95` 设备回归 |
| `tests/test_fused_decode_graph.py` | +210 / -0 | 仅发布侧 | 已迁入 `9654c95` CPU回归 |
| `tests/test_fused_decode_metadata.py` | +229 / -0 | 仅发布侧 | 已迁入 `9654c95` 设备回归 |
| `tests/test_fused_decode_runner.py` | +485 / -0 | 仅发布侧 | 已迁入 `9654c95` CPU回归 |
| `tests/test_fused_decode_sampling.py` | +190 / -0 | 仅发布侧 | 已迁入 `9654c95` 设备回归 |
| `tests/test_structural_runner_contracts.py` | +177 / -0 | 仅发布侧 | 已迁入 `3513b63` CPU回归 |

按最终实现更新启动和验证方式。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `docs/mtp_dlc_graph.md` | +402 / -1 | 仅发布侧 | 已迁入 `b73ac29`、`0fab5c7` FP64 与两轮递推状态对照 |

## P5 TP4 offload 与可选路径

独立验收归档、恢复、配额、调度与 checkpoint 对齐。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/patch/kda_archive_quota.py` | +181 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |
| `vllm_cl/patch/kda_async_scheduler.py` | +404 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |
| `vllm_cl/patch/patch_kda_offload.py` | +364 / -0 | 仅发布侧 | 已拆分 `04d62d5` 按 engine 选择共享 ID 协调器，按请求 epoch 校验归档 |
| `vllm_cl/worker/kda_archive_budget.py` | +314 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |
| `vllm_cl/worker/kda_archive_worker.py` | +518 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |
| `vllm_cl/worker/kda_offload.py` | +683 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |
| `vllm_cl/worker/kda_offload_checkpoint.py` | +93 / -0 | 仅发布侧 | 已迁入 `04d62d5` TP4 归档、恢复与配额回归 |

单独核验紧凑状态和共享位置 ID 的限制，保留显式开关。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/compact_kda.py` | +241 / -0 | 仅发布侧 | 已拆分 `19d4366`、`04d62d5` TP4 工作页、原生前缀和配置互斥检查 |

迁移说明及归档测试，补并发和恢复校验。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `docs/kda_native_offload.md` | +60 / -0 | 仅发布侧 | 已迁入 `b73ac29` 文档与启动参数对照 |
| `tests/test_kda_archive_budget.py` | +244 / -0 | 仅发布侧 | 已迁入 `04d62d5` CPU回归 |
| `tests/test_kda_archive_worker.py` | +178 / -0 | 仅发布侧 | 已迁入 `04d62d5` CPU回归 |
| `tests/test_kda_native_offload.py` | +321 / -0 | 仅发布侧 | 已迁入 `04d62d5` CPU回归 |
| `tests/test_kda_native_offload_device.py` | +135 / -0 | 仅发布侧 | 已迁入 `04d62d5` 设备回归 |
| `tests/test_kda_offload.py` | +266 / -0 | 仅发布侧 | 已迁入 `04d62d5` 设备回归 |

## P6 V2 集成复核

保留主线 #283，按需提取 KPool 缓存与回滚，回归 V2、DCP。

| 文件 | 增删 | 主线交集 | 进度与证据 |
|---|---:|---|---|
| `vllm_cl/worker/dlc_model_runner_v2.py` | +127 / -54 | **冲突 1 处** | 已迁入 `e45a322` V2 组件和组合图回归，未跑 V2 整模 |
| `vllm_cl/worker/v2_ops.py` | +258 / -343 | **冲突 3 处** | 已迁入 `e45a322` V2 组件和组合图回归，未跑 V2 整模 |

## 附表　从 vLLM 移入的功能与主线补充文件

下列路径不计入 122 个发布侧文件。这里也列出主线已有文件的额外修改。

| 集成路径 | 提交 | 用途或证据 |
|---|---|---|
| `setup.py` | `dd64816` | wheel 附带补丁导入清单 |
| `tests/test_awq_int8_integration.py` | `95295be` | AWQ 量化测试，CPU 转换器 1 项跳过 |
| `tests/test_dcp_partial_prefix_cache.py` | `4fff0dc` | 设备回归 |
| `tests/test_dcp_partial_prefix_lifecycle.py` | `19d4366` | CPU回归 |
| `tests/test_glm53_gdn_padding.py` | `6142383` | CPU回归 |
| `tests/test_glm53_grouped_cache.py` | `ed33606`、`4fff0dc`、`dd64816` | CPU回归 |
| `tests/test_glm53_megakda.py` | `70aaf21`、`0fab5c7` | CPU及设备回归 |
| `tests/test_hybrid_mtp_suffix_config.py` | `8b7cd6c` | CPU回归 |
| `tests/test_mla_col_major_layout.py` | `20886c6` | MLA 权重独立脚本 |
| `vllm_cl/kpool_context.py` | `20886c6` | 每个执行上下文独立保存 KPool 槽位 |
| `vllm_cl/kv_cache/glm53.py` | `ed33606`、`4fff0dc` | 配置解析、旧 CLI 兼容和调度器选择 |
| `vllm_cl/kv_cache/glm53_layout.py` | `19d4366`、`4fff0dc` | 独立预算、TP4 共享布局和最紧张组容量 |
| `vllm_cl/kv_cache/grouped.py` | `ed33606`、`19d4366`、`4fff0dc` | 分组协调器、准入、延迟归还与同步和异步调度 |
| `vllm_cl/kv_cache/zeroer.py` | `19d4366` | 按组与物理 stride 清零 |
| `vllm_cl/patch/models/glm5_kda.py` | `6142383`、`70aaf21` | 继承上游投影的 DLC KDA 层，整合两种页表 |
| `vllm_cl/patch/mtp_groups.py` | `8b7cd6c` | 多组 drafter 路由、逐层 block size |
| `vllm_cl/patch/patch_arg_utils.py` | `ed33606`、`dd64816`、`0101016` | 旧 CLI 归入 additional_config，保留主线批量默认值 |
| `vllm_cl/patch/patch_engine_core.py` | `4fff0dc`、`144d06c` | 排除 Tail 对粒度的干扰，传递 engine 归属，初始化前协商布局 |
| `vllm_cl/patch/patch_partial_prefix_cache.py` | `ed33606`、`04d62d5` | 统一调度器与协调器构造入口 |
| `vllm_cl/worker/gdn_metadata.py` | `6142383` | 普通及投机填充和等宽判定 |
| `vllm_cl/worker/kda_checkpoint.py` | `6142383` | 从组内主机页表构造有效暂存行和物理目的页 |
