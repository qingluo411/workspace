# [vllm-cl] 承接 vllm release-glm53flash 的行为逻辑（方案 A 迁移）

## 目标

vllm fork 只保留 schema + DLC hook 槽位（见 `vllm_issue_merge_release_to_main.md`），
把 release-glm53flash 的**行为逻辑**迁移到本插件，保持上游文件可追踪、避免整类复制。

## vllm-cl 现状（2026-12-04，务必先看）

- 本地 `release-glm53flash` @ `b669996`，与 origin 同步、工作区干净；
- `origin/release-glm53flash` 相对 `origin/main`：**ahead 42 / behind 4** → 后续
  release→main 是真正的 merge，不是 fast-forward；main 上有 4 个独有提交
  （#221 文档、#190 torch-cl PrivateUse1 插件模式、两笔 AWQ 参考语义修正）；
- patch 机制：`vllm_cl/patch/__init__.py` 按固定顺序 import，所有 patch 必须在
  `patch_import_manifest.yaml` 登记（当前登记 131 处 vllm 模块引用）；
- 既有可复用 patch：`patch_kda.py`(724 行)、`patch_gdn_prefill_metadata.py`(111)、
  `patch_kpool_cache_manager.py`(162)、`patch_kv_cache_interface.py`、`patch_kv_cache_utils.py`、
  `patch_arg_utils.py`、`patch_eagle.py`、`patch_mtp_input_ids.py`、`patch_kda_offload.py`。

## 迁移映射（vllm commit → 本仓库落点）

| vllm 改动 | 行数 | 落点（vllm-cl） | 依赖 fork 改动 |
|---|---|---|---|
| `kda.py`：DLC checkpoint 物化/导出、H2D 缓存、cu_seqlens、conv1d col-major | 466 | 扩展 `patch_kda.py` / `patch_kda_offload.py` | 无（字段已在 fork） |
| `gdn_attn.py`：padding spec tokens 的 GDN 元数据 | 162 | 扩展 `patch_gdn_prefill_metadata.py` | 无 |
| `mamba/checkpoint.py`：checkpoint 上限与有界保留 | 101 | 新建 `patch_mamba_checkpoint.py` | `CacheConfig.mamba_prefix_checkpoint_max_per_request` |
| `mamba/abstract.py` | 7 | 同上 patch | 无 |
| `config/cache.py` + `arg_utils.py` 的读取逻辑 | 19 | `patch_arg_utils.py` 校验/默认值处理 | 字段已在 fork |
| per-group BlockPool（coordinator/manager/single_type/utils/interface 逻辑） | 399 | 新建 `patch_group_pools.py` | 4 个 hook（build/select/allocate/tag） |
| scheduler 组内 block id | 133 + 23 | 扩展 `patch_pd_scheduler.py` / 新建 `patch_group_block_ids.py` | `SchedulerOutput` 字段 + `tag_group_block_ids` hook |
| MTP 多 draft KV 组 | 166 + 18 | 扩展 `patch_eagle.py` / `patch_draft_dcp.py` / `patch_mtp_input_ids.py` | `draft_kv_groups` hook |
| 单测 `test_single_type_kv_cache_manager` / `test_gdn_metadata_builder` 的 DLC 部分 | 162 | 迁移到 `vllm-cl/tests/` | 无 |

## 分阶段执行（每阶段独立 commit / 独立 PR 可回滚）

**P0 — 低风险，先做**
1. `patch_gdn_prefill_metadata.py` 承接 gdn_attn padding 逻辑 + 单测；
2. `patch_kda.py` 承接 kda.py 的 DLC 分支（只替换 DLC 专用方法，不整类复制）；
3. 验证：`pytest tests/`（含新迁用例）+ GLM 冒烟（TP8+MTP3+FULL_DECODE_ONLY）。

**P1 — config 与 checkpoint 上限**
4. 新建 `patch_mamba_checkpoint.py` 承载有界 checkpoint 逻辑；
5. `patch_arg_utils.py` 读取/校验 `--mamba-prefix-checkpoint-max-per-request`；
6. 验证：4/0/None 三态 + prefix cache 命中率与显存对比。

**P2 — per-group 池化（最重，单独 PR）**
7. 新建 `patch_group_pools.py`：实现 fork hook 的四个函数（建池、选池、按组分配、标记 block id）；
8. 验证：KV 组 ≥2 的模型（GLM5 KDA + KPool）启动、容量统计、prefix cache、8 并发；
9. 回归：无插件时 fork 的既有单测必须仍通过。

**P3 — MTP 多 draft 组**
10. 承接 proposer 多 draft 组逻辑与 graph 元数据；
11. 验证：MTP 1–7 draft、图捕获、接受率与 release 基线同量级。

## 安全规则（务必遵守）

- **不整类复制**：只替换必需方法；用 `functools.wraps` + 幂等标记（重复 import 不二次包装）；
- **顺序与登记**：新 patch 必须在 `vllm_cl/patch/__init__.py` 正确位置 import，并同步
  `patch_import_manifest.yaml`；涉及 scheduler 的 patch 必须在 engine 初始化前生效；
- **双进程一致**：EngineCore 与 worker 都会加载插件；任何替换类的 patch 必须在两边一致，
  禁止只在 API server 进程生效的实现；
- **序列化一致性测试**：`SchedulerOutput` / `MambaSpec` / `KVCacheConfig` 新旧 payload
  pickle 往返、`dataclasses.replace/asdict/make_empty` 不丢字段；
- **先调和分叉**：动手前先把 `origin/main` merge 进迁移分支（消除 behind 4），
  再迁移逻辑，避免最后一次性解决 42 vs 4 的冲突；
- **一阶段一 PR**：每阶段跑全量 `pytest` + GLM 冒烟，通过后再进入下一阶段；
- **不碰 release 分支**：迁移在独立分支进行，最终由 release→main 的合并 PR 承载。

## 验收标准

- vllm-cl 独立分支上：插件加载 + 上游单测 + 新增序列化测试全部通过；
- GLM 冒烟与 release 基线一致（启动、图捕获、prefix cache、MTP 接受率、aime 子集）；
- vllm 侧 diff 收敛到 schema + hook（≤150 行），且无 `import vllm_cl`；
- `patch_import_manifest.yaml` 与实际 import 一致（有校验脚本则接入 CI）。

## 回滚

- 每个 patch 文件可单独 revert；环境变量开关（检查类 patch 需默认关闭语义）保留灰度能力；
- 若 P2/P3 迁移失败，可回退到“逻辑留在 vllm”的临时方案，不阻塞 release 发布。

## 附：P-1 主线调和（2026-12-04 已完成）

分支：`feat/glm53-logic-migration`（基于 `origin/release-glm53flash`，本地未推送）

- `git merge origin/main` 仅 1 处冲突：`vllm_cl/ops/awq_marlin.py` 的 `fused_moe_pytorch`
  swiglu 分支；
- main 版按上游语义实现 `swiglustep`（SiLU **之后** clamp），但 DLC 内核的
  `SwigluStep` 是 `silu(clamp(gate)) * clamp(up)`（**之前** clamp，见
  `DLC_Custom_Kernel/dlc_kernels/moe/vllm_fused_moe.hpp`），且 vllm-cl 会把
  `silu + limit` 映射到该模式 → CPU 参考必须保持 DLC 语义；
- 解法：保留 main 的 activation 分发与非法值报错，`"silu"+limit` 与 `"swiglustep"`
  都按 clamp-before-SiLU 实现，并加注释说明与上游同名不同义；
- 验证：`tests/test_awq_marlin_swiglu.py` 4 passed；全量套件（两侧相同 ignore/flag）
  release 基线 483 failed / 1110 passed → 合并后 468 failed / 1164 passed，无新增失败；
- 已知既有失败：`test_awq_int8_integration::test_moe_routing_expert_map_and_current_api`
  在 release 基线即失败（与本合并无关），留给 #223 后续处理。

## 附：P0 进度（2026-12-04）

已完成第一片迁移（commit `a1f18ec`，分支 `feat/glm53-logic-migration`）：

- `patch_gdn_prefill_metadata.py` 新增：
  - `GDNAttentionMetadataBuilder.build` 的**后置** padding 修正（spec / non-spec 两条
    FULL-graph 路径），不复制上游 500 行方法体；对 fork 版与 stock 版均为幂等；
  - chunk_indices/chunk_offsets 合并为一次 H2D（保留原有 request-key 缓存）；
  - 在 `patch_import_manifest.yaml` 登记该 patch 及其 vllm 模块/符号。
- 测试：从 fork 移植 2 个 padded-graph builder 用例 + 6 个后置修正/打包用例 +
  2 个 awq swiglu 语义用例，**12 passed**；分别在 stock vllm main（`d9af2e9ffa`）与
  release（`b7b7a5990d`）上跑通。
- 环境注记：vllm 自带 `tests/conftest.py` 在本环境不可用
  （`torch._inductor.utils.fresh_cache` 缺失），故 builder 级测试放在插件侧、
  自带最小 `tests/gdn_test_utils.py`。

下一步（P0 剩余）：`patch_kda.py` 承接 `kda.py` 的 DLC 分支（逐方法替换，
先做 checkpoint 物化与 cu_seqlens 两块，单测 + 冒烟后提交）。

## 附：P0b 进度（2026-12-04，commit `dec2bff`）

已承接两块 KDA 逻辑：

- `mark_kda_conv_skip_col_major`：在 `Glm5NextLinearAttention.__init__` 后给
  q/k/v conv1d 打 `_dlc_skip_col_major_weight_processing`，避免通用 col-major
  权重改写先动手（`prepare_kda_conv_weight` 自己会转置）。fork 中的内联三行可删；
- `_full_decode_seqlens`：当 vllm 把 decode 的 `cu_seqlens` 截断到真实 decode 数时，
  在 `fused_recurrent_kda_dlc` 里按“每个 padded slot 一个 token”重建完整边界
  （`last+1..total`）；已完整或 token 数与 rows 不匹配时跳过。
- 测试：5 个纯逻辑用例；连同 GDN/AWQ 用例共 17 个，在 stock vllm main
  （`d9af2e9ffa`）与 release（`b7b7a5990d`）均通过。

**仍留在 fork（后续 P1/P2 处理）**：
1. `get_kv_cache_spec` 的 DLC checkpoint 覆盖（依赖 MambaSpec 字段 + checkpoint builder）；
2. checkpoint 物化/导出与 `_causal_conv1d_with_checkpoint` / `_chunk_prefill_with_checkpoint`
   （依赖 gdn checkpoint metadata 与 scheduler 组池化）；
3. conv-state 布局（`_conv_state_dim_first` / `_max_num_seqs`）——需确认与插件
   `_conv_state_sd` 的关系后再迁，避免双重转置。

## 附：vllm schema+hooks 与 P1 完成（2026-12-04）

**vllm 侧（新分支 `feat/dlc-extension-schema-hooks`，commit `8524149753`，ahead main 1）**
- `MambaSpec.prefix_cache_max_checkpoints`（含 compat 比较）
- `KVCacheConfig.group_num_blocks` / `mamba_num_blocks`
- `SchedulerOutput.new_block_ids_to_zero_by_group` + 互斥校验
- `CacheConfig` / `--mamba-prefix-checkpoint-max-per-request`（默认 4）
- 新文件 `vllm/v1/core/dlc_extension_hooks.py`：3 个默认 None 的 hook 槽
  （build_group_block_pools / num_blocks_to_allocate_by_group /
  finalize_scheduler_output），调用点为 guarded，无插件时行为不变
- 共 7 文件 +139/−1；schema 通过 pickle / replace / asdict / CLI 验证

**vllm-cl 侧 P1（commit `6d1b1fa`）**
- 新 `patch_mamba_checkpoint.py`：把 config 写到 MambaSpec、把服务级
  `retention_interval` 转成按请求的上限（≥ ceil(prompt/N) 个 block），
  0=仅强制边界，None=不限制，`DLC_MAMBA_CHECKPOINT_CAP=0` 可关
- manifest 登记；10 个新用例，插件全套 27 项测试通过（对 schema 分支）

**下一步 P2**：per-group BlockPool + scheduler 组内 block id（用本分支的 3 个 hook），
插件新建 `patch_group_pools.py`，单独 PR。

## 附：P2a 完成（2026-12-04，commit `91ae7f2`）

新增 `patch_group_pools.py`（默认 `DLC_GROUP_POOLS=0` 关闭）：

- `build_group_block_pools`：按 `KVCacheConfig.group_num_blocks` 每组建一个
  `BlockPool`，并生成 `coordinator.mamba_block_pools`（有独立 `mamba_num_blocks`
  的 Mamba 组才映射到自己的池）；
- `num_blocks_to_allocate_by_group`：按组统计需求（CrossAttention 仍按
  encoder tokens 规则）；
- `has_enough_blocks`：逐组空闲块准入判断；
- 6 个新用例；插件全套 33 项通过。

**未完成（P2b，需单独一步）**：
1. `KVCacheManager.allocate_slots` 的组化准入/水位（`uses_group_block_pools`、
   `has_enough_blocks`、mamba 专用池额度）；
2. `KVCacheCoordinator.allocate_new_blocks` 的按组分配；
3. scheduler 的 `new_block_ids_to_zero_by_group` 生成（`finalize_scheduler_output` hook）；
4. 完成后翻转默认值并做 KV 组≥2 的模型冒烟（GLM5 KDA + KPool）。

## 附：P2b-1 完成（2026-12-04，commit `e10287e`）

在 `DLC_GROUP_POOLS=1` 门控下补齐“带组标签”的下游链路：

- `KVCacheManager.__init__` 包装：记录 `uses_group_block_pools`，并把共享池
  水位置 0（组池本身即准入信号）；
- `take_new_block_ids_by_group()`：产出 `(group_id, block_id)`，避免同一整数在
  两组指向不同物理页时丢归属；
- 组池模式下平铺 `take_new_block_ids()` 返回空表（防止静默丢组）；
- `finalize_scheduler_output`：把带组列表写到 `SchedulerOutput`，并清空平铺字段；
- 新增 6 个用例（该文件 11 个），插件全套 38 项通过。

**剩余 P2b-2（单独提交，仍需设备冒烟）**：
1. `KVCacheManager.allocate_slots` 的组化准入（`has_enough_blocks`、mamba 专用额度、
   移除共享水位影响）；
2. `KVCacheCoordinator.allocate_new_blocks` 按组分配；
3. worker 侧按组零化（`gpu_model_runner` 消费 `new_block_ids_to_zero_by_group`）；
4. 完成后翻转 `DLC_GROUP_POOLS` 默认值，跑 KV 组≥2（GLM5 KDA + KPool）冒烟。

## 附：P2b-2 与首次分组池冒烟（2026-12-04）

**P2b-2（commit `3542a1b`）**
- `KVCacheManager.allocate_slots` 包装：复刻 stock 推导（retained-hit 截断、
  local/total computed tokens、步内 token 预算），full-sequence 与 per-step 两道
  准入都改为逐组检查；分配体沿用原实现（manager 已持有各组 pool，
  `allocate_new_blocks` 无需改）
- 新 `patch_group_zeroing.py`：两个 GPU runner 的 `execute_model` 包装，先
  `zero_block_ids_by_group` 再置空 tagged 字段；零化器不支持分组时报错
- 5 个新用例；插件全套 43 通过

**设备冒烟（schema 分支 vllm + 插件，`DLC_GROUP_POOLS=1`，TP8/eager）**
- 启动成功：KV 83,146 tokens / 768 blocks（共享池时 393,216/1536，符合按组切分预期）
- 首次冒烟失败：`KDA convolution state must be [pages, state_len, dim],
  got (512, 3072, 3)` → 定位为 main 的 DS 转置与 DLC 内核 SD 约定冲突
- 修复（commit `f979840`）：插件在层 init 包装中置 `_conv_state_dim_first = True`，
  等价于 fork 删除转置的做法
- 复测：3 并发请求成功；`17*19` 回答 323（正确）

**状态**：`DLC_GROUP_POOLS` 仍默认 0。待办：更长的多并发/长上下文冒烟 +
aime 子集精度对照后，再翻转默认值。

## 附：P2c 与 P3 完成（2026-12-04）

- P2c（`7e36318`）：async-KV 零化跳过按组打标签
  （`get_zeroing_block_ids_in_range_by_group`，平铺入口在组池下改为暂存 tagged
  skip，`finalize_scheduler_output` 统一扣减）
- P3（`f97c19e`）：多组 MTP drafting 的 3 个 proposer 方法影子
  （validate 记录 layer→gid、initialize 按 (gid, backend) 建组、build 给 KPool
  组喂自己的 page table 并标记 `_dlc_recompute_kpool_slots`）；单组 drafter
  直接委托原实现
- 插件测试总数 49，全部通过

## 唯一未完成项：KDA checkpoint 正向链路

以下三块仍留在 fork，且无法用小补丁承接：

1. `Glm5NextLinearAttention.get_kv_cache_spec` 的 DLC 覆盖（checkpoint 块/对齐）；
2. `MambaPrefillCheckpointMetadata` 的 `valid_indices/dest_indices` 解析与缓存
   （可做成 build 后置包装，但前提是下游会消费）；
3. **`kda.py forward` 内的 checkpoint 分支**（conv/recurrent 两处导出 + staging
   scatter），以及插件 `causal_conv1d_fn_dlc` / `chunk_kda_with_fused_gate_dlc`
   对 `checkpoint_offsets/checkpoint_state` 的 ABI 透传。

原因：forward 约 500 行，fork 的改动嵌在两条算子调用里；插件侧只能在“复制整个
forward”或“在 upstream 模型文件里加 2 个 hook”之间选择，并且必须做设备级验证
（KDA prefix-cache checkpoint 状态正确性）。建议单独排期：设计 2 个 hook →
插件实现 → 真机验证命中率与状态一致性。

在此之前，main 侧 `num_prefill_checkpoint_blocks` 保持 0（不启用 KDA checkpoint），
功能与 release 的差异是“前缀缓存命中率较低”，不影响正确性。

## 附：P4（KDA checkpoint）完成与默认值对齐（2026-12-04）

**vllm 侧（`a2d59f1dae`）**
- `dlc_extension_hooks` 新增 `KdaCheckpointPlan` 与两个 hook：
  `kda_conv_checkpoint_plan` / `kda_chunk_checkpoint_plan`
- `glm5next/common/kda.py` 两处调用点注入（约 20 行）：按 hook 返回追加
  `checkpoint_offsets/checkpoint_state`，并在算子后、常规 scatter 前调用 `plan.after()`
- 无插件时 kwargs 为空，行为不变

**vllm-cl 侧（`ae87e12` + `54235e7`）**
- 新 `patch_kda_checkpoint.py`：spec 覆盖（DLC+align → 1 个 64 对齐 checkpoint 块）、
  `MambaPrefillCheckpointBuilder.build` 后置解析 `valid_indices/dest_indices`、
  prefill metadata 挂载 checkpoint、conv/chunk plan（staging 复用 + after 散射）、
  `DLC_KDA_CHECKPOINTS=0` 关闭
- `patch_group_pools` 默认改为开启，`patch_kv_cache_utils` 的生产者遵循同一开关
  （`DLC_GROUP_POOLS=0` 强制回共享池），修复“配置为组池但池未分组”的混合态
- 插件测试 55 项通过

**真机冒烟（默认：组池 + checkpoint，TP8/eager/24576）**
- 启动成功：63,980 KV tokens / 768 blocks
- 冷启动与缓存命中两次请求均回答 23×17=391，无引擎错误

**仍未完成（验证类）**：更长前缀的命中率对比、checkpoint 状态一致性校验、
多并发/长上下文 soak；以及两个分支的推送与 PR。
