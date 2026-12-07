# GLM-5.3-Flash：主线合入前的重构与解冲突路线图

> 日期：2026-12-07
> 范围：`vllm`、`vllm-cl`、`pytorch`、`DLC_Custom_Kernel` 四条线的 release → main 收敛，
> 以及 MegaKDA、fused decode 两条实验线的去留。
> 配套文档：`vllm-cl_主线合入前重构与解冲突计划_20261207.md`（milu 冲突细节）、
> `pr/vllm_issue_merge_release_to_main.md`、`pr/vllm-cl_issue_glm53_logic_migration.md`、
> `pr/pytorch_pr_dlc_async_h2d_kpool.md`、`GLM-5.3-Flash_MegaKDA分支说明_20261203.md`。

## 0. 总原则

1. **vllm fork 只留 schema + hook**：行为逻辑全部沉到 `vllm-cl`，fork 侧 diff 目标 ≤150 行，
   且不得 `import vllm_cl`。
2. **一条线一个 PR，可单独回滚**：schema、插件迁移、release 收缩、kernel 精度修复分开提。
3. **先调和再迁移**：任何分支动手前先 merge `origin/main`，不把 42 vs 4 的冲突留到最后。
4. **实验分支不合 release**：MegaKDA、fused decode 保持独立分支，产品化必须重新走评审链。
5. **精度门禁优先于性能**：kernel release → main 前必须给 AIME 回归一个结论。

## 1. 分支矩阵（2026-12-07）

| 仓库 | 分支 | HEAD | 相对主线 | 用途 / 状态 |
|---|---|---|---|---|
| vllm | `feat/dlc-extension-schema-hooks` | `a2d59f1dae` | main +2 | schema + hooks，待提 PR |
| vllm | `origin/release-glm53flash` | `b7b7a5990d` | main +14 | 现有交付线；14 笔均为待迁移行为逻辑 |
| vllm-cl | `feat/glm53-logic-migration` | `54235e7` | release +16（含 merge main） | 迁移完成，待 milu 先合 main 后提 PR |
| vllm-cl | `origin/release-glm53flash` | `b669996` | main +42 / −4 | 现网交付线，最终要被迁移分支取代 |
| vllm-cl | `origin/milu_feat_233_261117` | `0e94a0c` | main +1 / −1 | Qwen3.5/3.6 hybrid，与我们 7 文件 23 处冲突 |
| vllm-cl | `origin/megakda-20261203` | `5950bcf` | release(12-03) +4 | 已合入 release（默认关闭） |
| pytorch | `origin/release-glm53-flash` | `563d776895` | main +16 / −13 | #2329 三笔已单独出 PR；其余待审计 |
| pytorch | `fix/dlc-kpool-async-h2d` | `b7697f00fd` | 单提交 PR | 已推远端，待合 |
| pytorch | `origin/megakda-20261203` | `bd79861077` | release +1 | 已合入 release；2-D slots 已支持 |
| kernel | `origin/release-glm53flash-3` | `c7e136991` | main +45 / −60 | 交付线；AIME 二分未闭环 |
| kernel | `origin/megakda-20261203` | `e0b115aae` | release(12-03) +2 | 已合入 release-3；2-D 页表已支持 |
| kernel | `origin/heilong-megakda` | `0e1a81121` | 算子组持续更新 | 比我们 vendored 快照多 token-page / 测试提交 |

## 2. 推荐顺序（每条独立可回滚）

| 阶段 | 内容 | 前置 | 产出 |
|---|---|---|---|
| **P0** | vllm schema/hooks → main | 无 | 解锁插件迁移，fork diff ≤150 行 |
| **P1** | milu PR 合 main | milu 满足 3 条前置 | main 不再漂移 |
| **P2** | vllm-cl 迁移分支 → main | P0、P1 | 逻辑全部进插件；7 文件冲突按序解 |
| **P3** | vllm release 收缩 | P2 验证通过 | release = main + schema/hooks，删 14 笔逻辑 |
| **P4** | pytorch 剩余 release 提交分 PR | #2329 合入 | trace lanes(#2311)、C32/mhc_pre 等独立评审 |
| **P5** | kernel release → main | AIME 二分闭环 | 60/45 大分叉一次性收敛，单独窗口 |
| **P6** | MegaKDA / fused decode 决策 | P2 稳定 | 保持实验或走独立产品化链 |

P0/P1 可以并行；P2 必须等 P1；P3 必须等 P2 在现网跑过一轮。

## 3. vllm fork 侧（P0）

### 3.1 改动面（2 提交 / 9 文件 / +192 −1）

| 文件 | 内容 |
|---|---|
| `vllm/config/cache.py` | `mamba_prefix_checkpoint_max_per_request` |
| `vllm/engine/arg_utils.py` | `--mamba-prefix-checkpoint-max-per-request` |
| `vllm/v1/kv_cache_interface.py` | `KVCacheConfig.group_num_blocks / mamba_num_blocks` |
| `vllm/v1/core/sched/output.py` | `new_block_ids_to_zero_by_group`（与平铺字段互斥校验） |
| `vllm/v1/core/sched/scheduler.py` | hook 调用点 |
| `vllm/v1/core/kv_cache_coordinator.py` | 建池 / 选池 hook |
| `vllm/v1/core/dlc_extension_hooks.py` | 默认 no-op 的 hook 表 |
| `vllm/models/glm5next/common/kda.py` | checkpoint plan 两处注入 |

### 3.2 Review 重点

- **默认零行为变化**：无插件时所有 hook 必须 no-op，既有单测与 GLM 路径不受影响；
- **序列化兼容**：`MambaSpec` / `KVCacheConfig` / `SchedulerOutput` 的
  pickle / `replace` / `asdict` / `make_empty` 往返不丢字段（插件侧已有用例）；
- **互斥校验**：`new_block_ids_to_zero_by_group` 与平铺 `new_block_ids_to_zero`
  同时非空应报错，避免两套零化叠加；
- **不引入插件依赖**：hooks 只做“查表调用”，不得出现 `vllm_cl` 字样。

### 3.3 潜在冲突

main 上 `glm5next/common/kda.py` 与 release 的 14 笔逻辑提交同文件。
schema 分支基于最新 main，自身可干净合入；真正的冲突发生在 P3——
release 收缩时要整段删除自己的 inline 实现，只保留 hooks。

## 4. vllm-cl 侧（P2 / P3）

### 4.1 迁移分支现状

- `feat/glm53-logic-migration`：release 基底 + merge main + 12 笔迁移提交；
- 相对 `origin/release-glm53flash`：37 文件 / +2524 −167（含 merge main 带入的 CSRC 变更）；
- 其中真正属于迁移的新文件：
  `patch_group_pools.py`、`patch_group_zeroing.py`、`patch_kda_checkpoint.py`、
  `patch_mamba_checkpoint.py`、`patch_mtp_groups.py`、8 个新测试；
- 插件测试 55 passed；真机冒烟（默认组池 + checkpoint，TP8/eager/24576）冷/热均正确。

### 4.2 与 milu 分支的冲突（汇总）

merge-tree 预演：**7 文件 / 23 处**。

| 类型 | 文件 | 处理 |
|---|---|---|
| 机械 | `vllm_cl/_custom_ops.py` | 保留双方新增，按符号去重 |
| 机械 | `vllm_cl/ops/gdn_linear_attn.py` | 保留 main 的 GDN 路径 + 我们的 padding 修正 |
| 机械 | `vllm_cl/patch/patch_fused_recurrent.py` | 同上 |
| 机械 | `tests/test_kv_cache_capacity.py` | 两边用例并存 |
| 设计 | `patch_kv_cache_utils.py` | overlay 与 `group_num_blocks` 互斥分层 |
| 设计 | `patch_kv_block_zeroer.py` | 合并 `__dlc_init__` 与 gid 注册模型 |
| 设计 | `worker/dlc_model_runner.py` | 保留 `_dlc_group_block_tables` 与 Qwen MTP |

冲突根因是两套 hybrid KV 内存模型：

- 我们：**每组独立 BlockPool**（容量按组切分，`group_num_blocks`）；
- milu：**单池 + 同尺寸页 overlay**（`_dlc_cache_slots` 复用物理页）。

### 4.3 给 milu 的三条前置（其 PR 合 main 前）

1. planner 在 `group_num_blocks is not None` 时禁用 overlay，并打日志；
2. `__dlc_init__` 保留按 gid/segment 注册的扩展位（Qwen 不用也要留接口）；
3. `dlc_model_runner` 保留 `_dlc_group_block_tables` 接线或标注原位置。

### 4.4 解冲突顺序

`patch_kv_cache_utils.py` → `patch_kv_block_zeroer.py` → `dlc_model_runner.py`
→ `_custom_ops.py` / GDN 系列 → `tests/test_kv_cache_capacity.py`。

每步后：`py_compile` + 对应单测；zeroer 合并后补一条
“overlay 下 `(gid, block_id)` → 物理页唯一”的一致性用例。

### 4.5 P3 收缩清单（迁移验证后必须做）

- 删除 vllm release 中的 `get_kv_cache_spec` 覆盖、checkpoint forward 分支、
  scheduler 组内 block id 逻辑、Mamba checkpoint 上限逻辑；
- 删除后 fork diff 应回落到 schema + hooks；
- 同步清理 `vllm-cl` 中只为“双实现并存”写的兼容分支（保留灰度开关即可）。

## 5. MegaKDA 实验线（P6，暂不合主线）

### 5.1 分支与开关

四条同名 `megakda-20261203` 分支，均以 12-03 release 为基底：

| 仓库 | HEAD | 内容 |
|---|---|---|
| kernel | `e0b115aae` | `custom_kda_fused_chain` + serving partial-accept ABI + 设计文档 |
| pytorch | `bd79861077` | `torch.dlc_kda_fused_chain` aten op |
| vllm | `390c8b2677` | spec-verify 接线、跳过 `o_norm`、保持 conv 池宽度 |
| vllm-cl | `5950bcf` | wrapper / operand 契约 / 宽 conv 窗口 / 去掉 per-layer D2H |

启用：必须用 megakda 的 kernel + pytorch 构建，`VLLM_DLC_KDA_FUSED_CHAIN=1`；
调试开关 `VLLM_DLC_KDA_FUSED_CHAIN_DEBUG=1` 会加回 per-layer D2H。

生效条件：纯 spec-verify、每请求 ≤32 token、H∈{2,4,8,16,32,64}、conv 池 ≥3 行、
state 池 >1 页；不满足自动回退三段链。

### 5.2 实测（12-03）

| 项目 | 三段链 | fused | 结论 |
|---|---:|---:|---|
| op 级 accept=4 | 514.5 µs | 226.2 µs | 2.27× |
| op 级 accept=2 | 513.3 µs | 233.9 µs | 2.19× |
| 32×4K/512/C8 warm TPOT | 48.7 ms | 45.1–45.5 ms | −6.6%~−7.4% |
| 吞吐 | 155.3 tok/s | 159.6–163.8 | +2.8%~+5.5% |

### 5.3 未闭环事项

1. `B=8, T=1` 配 6 宽 conv 池时 conv 池整池比较差 1.81：输出与 recurrent state
   完全一致，差异只在 T=1 未写入的尾部 3 行（融合 kernel 保留旧值，split 参考
   写回 VMEM 残值）。属未使用行的写回约定差异，不是数值精度问题；线上要么
   纯 decode（不传 accepted，走整窗滑动）、要么 MTP3（T=4，六行写满），
   都不会出现该组合。建议在 wrapper/kernel 加断言拒绝 `has_accepted && 2+T < conv_rows`；
2. 只覆盖 decode / 短链 verify，长上下文 chunk prefill 仍走原路径；
3. 任何 per-layer 主机同步（`.item()` / `.tolist()`）都会吃掉收益，接入时必须保持
   `5950bcf` 的“无 D2H”约束；
4. 上游 `origin/heilong-megakda` 已比我们快照多出 token-page 支持与测试提交
   （`35dfca23f`、`9fe4ab114`、`0e1a81121`），产品化前需重新对齐并回归；
5. 分支基底已落后：kernel release 到 `c7e136991`、vllm-cl release 到 `b669996`，
   合入前必须 rebase 并重跑整模。

### 5.4 合入状态（2026-12-07）

- 已合入四个 release 分支（kernel `807f62fa4`、pytorch `29c7a36bde`、
  vllm `9e69f9e2be`、vllm-cl 4 笔 + `5af7d4d`），仍为 `VLLM_DLC_KDA_FUSED_CHAIN=0`
  默认关闭；
- state page 已改为 2-D `[B,1+num_spec]` 传入（kernel `3cede1b49`、
  pytorch `7e97a4a4e1`、vllm `fd9b33732b`、vllm-cl `f0c87d0`），op 级
  B=2/8、accept=1..4 与 split 链逐值一致；旧 1-D 写法在 accept>1 时 out 差
  0.28–0.33；
- 开启前仍需整模 A/B（fused vs split）+ 32×4K/512/C8 性能复测；prefill 仍走
  原三段链，不做回退以外的覆盖。

## 6. fused decode（P6，已在 release 中但默认关闭）

- 12-03 之后 release 已前进 7 笔（`c3be0f8..b669996`），包含
  `03bd592 → af4232c → 4ff7602` 三笔，以及 `6a56d3c`（放开 TP8）、
  `9031953`、`7bffa03` 两个 aligned-state 修复；
- 默认 `DLC_FUSED_DECODE_GRAPH=0`，只有显式打开才走融合图；
- 当前门槛（`fused_decode_graph.py`）：MTP、FULL_DECODE_ONLY、每请求等宽 decode、
  TP∈{4,8} 且 PP1/DCP1、B 上限 4、greedy 或 random（按 sampling profile 分键）、
  不支持 LoRA / penalties / logprobs / grammar / 多模态 / KV transfer；
- profiler 下 MTP5/B1 周期约 `110.21 → 70.19 ms`，但该数字来自打开采集，
  不等于真实吞吐；
- 结论：**本次 main 收敛不动它**（默认关闭即安全）；如要转正，单独补
  B2..4、K1..7、关闭 profiler 的真实吞吐与 `DLC_SYN_COPY_ASYNC` 时序验证。

## 7. 精度与发布门禁

- kernel 侧 AIME 回归二分停在 5 个嫌疑 commit：
  `82852d0e`、`bad01eb0`、`ac815a76`、`feda51f6`、`6dc3faf3`；
  已知无问题基线 `177afb05`，测试输出上限已提高到可完整答题；
- **P5 之前必须闭环**：给出“哪个 commit、什么数值路径、是否影响 GLM 生产”的结论；
- 合入 main 的验收矩阵：
  - vllm schema：上游单测 + 序列化往返 + 无插件 no-op；
  - vllm-cl：55 项插件测试 + milu 容量测试 + GLM5 冒烟（组池+checkpoint）
    + Qwen3.5 冒烟（overlay+MTP）；
  - pytorch：#2329 定向用例 + 图捕获/回放 + KPool slot mapping 默认关闭；
  - kernel：AIME 子集对照 + 32×4K/512/C8 整模基线不退化。

## 8. 回滚开关

| 开关 | 默认 | 作用 |
|---|---|---|
| `DLC_GROUP_POOLS=0` | 1 | 回共享池（planner 与消费端同开关） |
| `DLC_KDA_CHECKPOINTS=0` | 1 | 关 KDA checkpoint 导出 |
| `DLC_MAMBA_CHECKPOINT_CAP=0` | 1 | 关 checkpoint 上限 |
| `VLLM_DLC_KDA_FUSED_CHAIN=0` | 0 | MegaKDA 总开关 |
| `DLC_FUSED_DECODE_GRAPH=0` | 0 | 远端 fused decode 图 |
| `DLC_GDN_PREFILL_META_CACHE=0` | 1 | GDN metadata 缓存 |

## 9. 风险台账

| 风险 | 影响 | 缓解 |
|---|---|---|
| milu 先合 main 后再次漂移 | 冲突面扩大 | 约定同一周内跟进；合并点打 tag |
| overlay 与分组池同时生效 | 物理页重复分配 / 零化错块 | planner 互斥 + `(gid, block_id)` 唯一性测试 |
| release 收缩删多/删少 | 现网回退或双实现 | 按文件清单逐项删，保留开关灰度 |
| MegaKDA 快照过期 | 性能/正确性结论失效 | rebase 到最新 release 后重跑 op + 整模 |
| kernel 精度问题未闭环 | main 带入数值回归 | P5 前完成 AIME 二分并归档 |
| patch 双进程不一致 | EngineCore/worker 行为分叉 | 所有替换类 patch 在两侧加载，manifest 校验 |
