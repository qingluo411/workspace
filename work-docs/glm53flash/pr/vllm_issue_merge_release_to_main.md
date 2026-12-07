# [vllm] 合入 release-glm53flash：仅保留 schema 与 DLC hook 槽位（方案 A）

## 背景与目标

GLM-5.3-Flash 的 vLLM 适配迭代在 `release-glm53flash`（相对 main ahead 14 / behind 0）。
为降低 fork 维护成本，确定采用**方案 A**：

- vllm fork **只保留数据结构字段（schema）与少量 hook 调用点**；
- 全部行为逻辑迁移到 `vllm-cl` 插件（通过既有 patch 机制实现）；
- 目标是让 vllm 的净改动从当前 18 文件 +1439/−217 收敛到**约 100 行**。

## 分支现状（2026-12-04）

- `origin/release-glm53flash` 相对 `origin/main`：ahead 14 / behind 0，merge-base 即 main tip；
- 其中 2 笔（`6500b5d91d` + `b7b7a5990d`）互为回滚，树净变化为 0；
- 其余 12 笔按归属拆分：模型/DLC 语义（约 854 行）→ vllm-cl；通用引擎（约 802 行）→ 本仓库，但只保留 schema 与 hook。

## 本仓库保留范围（约 100 行）

### 1. 数据结构字段（必须改类定义，不能运行时加）

| 文件 | 变更 |
|---|---|
| `vllm/v1/kv_cache_interface.py` | `MambaSpec.prefix_cache_max_checkpoints: int \| None = None`（含 compat 比较）；`KVCacheConfig.group_num_blocks: tuple[int, ...] \| None`、`mamba_num_blocks: int \| None` |
| `vllm/v1/core/sched/output.py` | `SchedulerOutput.new_block_ids_to_zero_by_group: list[tuple[int, int]] \| None = None` + `__post_init__` 互斥校验（与 `new_block_ids_to_zero` 二选一） |
| `vllm/config/cache.py`、`vllm/engine/arg_utils.py` | `mamba_prefix_checkpoint_max_per_request`（默认 4；0=仅强制边界；None=不限制）与 `--mamba-prefix-checkpoint-max-per-request` |

> `SchedulerOutput` 经 MessageQueue pickle，`dataclasses.replace/asdict/make_empty` 会丢弃
> ad-hoc 属性，因此字段必须写进类定义；`MambaSpec` 为 frozen dataclass 同理。

### 2. DLC hook 槽位（新文件，默认 None）

新增 `vllm/v1/core/dlc_extension_hooks.py`（约 30 行），只声明可替换的模块级 callable：

- `build_group_block_pools(coordinator, kv_cache_config, enable_caching, ...)` → `list[BlockPool] | None`
- `select_manager_block_pool(coordinator, group_id, spec)` → `BlockPool | None`
- `num_blocks_to_allocate_by_group(kv_cache_manager, request_id, num_tokens)` → `dict[int, int] | None`
- `tag_group_block_ids(scheduler, scheduler_output)` → `None`
- `draft_kv_groups(proposer, ...)` → `list[int] | None`

调用点各 2–3 行：`hook = dlc_extension_hooks.X; if hook is not None: hook(...)`。
vllm 不依赖 vllm_cl；由插件在 import 时安装实现。

### 3. 明确不做

- per-group BlockPool 的分配算法、scheduler 组内 block id 的具体生成、MTP 多 draft 组的
  元数据构造、KDA/GDN checkpoint 逻辑——全部在 vllm-cl 实现；
- 不在本仓库保留任何 `import vllm_cl` 或 DLC 设备判断。

## 风险

- hook 调用点改变了热路径的一处分支（可忽略开销，但需要在性能回归中确认）；
- 字段进入 pickle 结构：新旧进程混跑（升级期）不兼容，需与 vllm-cl 版本同步发布。

## 测试

- `tests/v1/core/test_single_type_kv_cache_manager.py`、`tests/v1/attention/test_gdn_metadata_builder.py`
  的**非 DLC 部分**保留在 vllm；DLC 语义部分随迁 vllm-cl；
- 无插件加载时（hook 全为 None）全部既有单测必须通过；
- GLM 冒烟在“vllm + vllm-cl 固定版本组合”下验证。

## 验收

- `git diff main...release` 中仅剩上述 schema/hook 文件与行数；
- 无插件时行为与 main 一致；有插件时行为与当前 release 一致；
- 合并为 fast-forward，无冲突。

## 参考

- 迁移执行计划：`work-docs/glm53flash/pr/vllm-cl_issue_glm53_logic_migration.md`
- 分支：`origin/release-glm53flash`（tip `b7b7a5990d`）
