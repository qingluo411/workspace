# GLM-5.3-Flash 的 vLLM 与 vllm-cl 代码迁移及合并方案

> **2026-12-15 归档说明**　下文按 12 月 14 日的验收快照记录。插件分支随后更名为 `qingluo_feat_306_261214`，对应 [vllm-cl #306](https://github.com/ChipLTech/vllm-cl/issues/306) 和 [PR #308](https://github.com/ChipLTech/vllm-cl/pull/308)。重写提交信息后，`144d06c2c0` 对应 `a64e08775c`，18 笔提交的文件树逐一相同。见文末第 9 节的提交对照表。

2026-12-14 · 已在本地集成分支实施 · 适用于 ChipLTech 的 vLLM V1 发布路径

## 实施结果

代码位于 `data/glm53-integration/vllm-cl` 的 `integration/glm53flash@144d06c2c0`，基线为 `origin/main@de10c4bd`。`data/glm53-integration/vllm` 使用原生 `origin/main@d9af2e9ffa`，无提交和工作树差异。保留发布组合供 A/B 对照。没有向远端推送、发起 PR 或修改主分支。

- [验收报告](GLM-5.3-Flash_vLLM与vllm-cl迁移验收报告_2026-12-14.md) 汇总最终环境、运行命令、数值差异、测试覆盖与发布限制。下文第 1 至 6 节保留原设计依据、风险判断和验收要求，实施差异以本节和报告为准。
- 第 4 节的 vLLM 扩展点均未触发。插件通过已有构造位置选择管理器和协调器，按引擎配置选择调度器。普通共享池走原语义，分组池保留物理归属。带分组的 CoW 如果没有 owner 就明确拒绝。
- 发布 `vllm` 的 16 个有效提交均已在第 2.1 节关联目标提交。另 2 笔互相回滚，1 笔是纯合并。插件 50 个发布提交按最终行为归并到第 7 节，122 个文件均已关联去向。
- 设备核验新增一项兼容要求。kernel `main@8a36ab1af` 要求 `[B,N]` 页表，发布库另支持 `[B,W]`。`W` 为验证宽度，`N=B*W`。插件默认使用双方都接受的格式。超过 128 列先选分段路径。仅在确认配套 kernel 支持紧凑格式后设置 `VLLM_DLC_KDA_COMPACT_PAGES=1`。
- 直接构造主线 `EngineArgs` 时，使用 `additional_config={"dlc_glm53": {"mamba_prefix_checkpoint_max_per_request": 64}}`。已核查工作区归档 Python 调用，没有依赖旧版同名构造关键字的脚本。原有 CLI `--mamba-prefix-checkpoint-max-per-request 64` 继续可用。

配套 [vllm-cl 迁移核对表](GLM-5.3-Flash_vllm-cl迁移核对表_2026-12-14.md) 列出 122 个发布侧文件、首次处理批次、冲突和实际去向。

## 1. 合入决策

以 **`vllm/main` 零改动、`vllm-cl/main` 承载 GLM-5.3-Flash 适配** 为首选目标。先用最难的 KV 分组调度验证边界，再迁移模型与性能优化。发布分支保留为行为对照和回滚版本。两个仓库均不直接合并整条 release 历史。

- vLLM 继续负责通用引擎语义。优先复用已有的调度器选择、KV 类型注册、模型构造和插件加载机制。
- vllm-cl 负责模型实现、设备布局、缓存策略、分组调度、MTP、融合算子调用和回归测试。非 GLM 路径沿用插件主线行为。
- 零改动是目标。若实现需要复制整个调度循环、依赖全局临时换类或让不同引擎共享可变状态，改为在 vLLM 增加最小通用扩展点，按第 4 节逐项决定。
- 第一版交付以 V1 的已发布功能为准。保留 TP4 offload、融合解码和 MegaKDA 的可选能力，分别验收。保留主线 V2 能力并做回归，不把 V2 重写列入本次迁移。

### 1.1 版本和工作方式

| 仓库 | 合入基线 | 功能对照 | 已核实差异 |
|---|---|---|---|
| vllm | `d9af2e9ffa` | `release-glm53flash@0f1c922d72` | 主线是发布线祖先。19 个提交，18 文件，+1528 / -224 |
| vllm-cl | `de10c4bd` | `release-glm53flash@8877152a` | 共同祖先 `e3fa546f`。主线独有 17 个提交，发布线独有 50 个提交，发布侧 122 文件，+28534 / -2049 |
| pytorch | `main@2b4b464864` | `feature/megakda@f84b648829`，#2373 | MegaKDA 需同时具备 PyTorch 接口和配套 kernel |
| DLC_Custom_Kernel | `main@d9f107988` | `release-glm53flash-3@e810ad0bd` | 由 kernel 团队交付。单独核对 Sparse Attention 分发、MegaKDA 和二维页表支持 |

上述 SHA 是制定方案时的检查快照。实施期间 kernel 主线前进至 `8a36ab1af`，两套库的测试用途见验收报告。开工时先 fetch 并记录两个仓库、PyTorch、kernel、运行时和实际加载的库版本。若主线前移，重算差异。比较发布侧功能用共同祖先到 release 的差异，检查主线新增能力用共同祖先到 main 的差异。这里的 `vllm-cl/main` 指远端主线，本地同名分支可能落后。

**建议工作区**。用独立 worktree 保留两套可运行环境。A 组固定发布组合，B 组固定 vLLM main，在插件最新 main 上建立本地集成分支 `integration/glm53flash`。各批从已验证的前置提交派生，按依赖顺序进入插件主线。每批记录源提交、保留行为、舍弃原因、测试和回退点。若需要改 vLLM，另开独立小分支。不要在交付工作区切换构建产物，核对实际导入的 `vllm.__file__`、`vllm_cl.__file__` 和 C++ 扩展路径。

### 1.2 已有证据和未验证边界

| 证据 | 结论 |
|---|---|
| 在临时索引重放 vLLM 16 个有效提交 | 得到与 release 完全相同的 Git tree。跳过 `6500b5d91d`、`b7b7a5990d` 回滚对和 `9e69f9e2be` 纯合并 |
| 发布线新增的 4 个 CPU 用例 | 普通及投机 Graph padding、checkpoint 上限 4 和 0 通过。使用可访问 DLC pinned memory 的环境，以 `--noconftest` 运行定向用例，未运行全量套件 |
| 共享池只有 1 个可分配块的 Mamba 用例 | main 第二次分配返回 `None`，release 抛出 `ValueError: Cannot get 1 free blocks from the pool` |
| 独立池已耗尽的用例 | release 实际池使用率 100%，`KVCacheManager.usage` 报告 0% |
| 两个 main 的隔离源码试验 | 临时定义配置、冻结的 MambaSpec 和 DLCSchedulerOutput 子类。验证注册新 manager 不改变原 MambaSpec 的 manager，调度配置生成保留子类，输出支持 `make_empty`，深拷贝、replace、asdict、pickle 和另一 Python 进程读回通过 |
| 直接合并插件分支的隔离预演 | Git 默认三方合并出现 9 文件、27 处冲突。仅用于定位风险，不采用预演产物 |

子类试验最初只覆盖 Python 数据传递。实施后已补充真实消息队列、EngineCore 构造、真实模型服务、worker 广播、图回放和物理内存验收。

## 2. 18 个 vLLM 文件如何处理

以 release 的最终行为为准，按功能重写或提取。本表路径相对各仓库，中栏为插件实际承接位置。插件已有模块优先扩展。

| vllm 发布线改动 | vllm-cl 承接方式 | 验收重点 |
|---|---|---|
| `vllm/config/cache.py`、`vllm/engine/arg_utils.py` | `platform.py`、`patch/patch_arg_utils.py`，解析插件配置并兼容旧 CLI | 默认值仅限 DLC GLM。配置进程间一致 |
| `vllm/v1/kv_cache_interface.py`、`vllm/model_executor/layers/mamba/abstract.py` | 扩展 `kv_cache/types.py`，新增 `DLCKVCacheConfig` 和 `DLCKdaSpec`。仅 GLM KDA 创建该 spec | dataclass、冻结字段、分组兼容性、复制及序列化 |
| `vllm/v1/core/kv_cache_utils.py` | `patch/patch_kv_cache_utils.py` 选择方案，分组规划算法独立放到 `kv_cache/` | 物理字节、每组容量、最大并发、跨 rank 一致 |
| `vllm/v1/core/kv_cache_coordinator.py`、`kv_cache_manager.py`、`single_type_kv_cache_manager.py` | `kv_cache/` 实现分组协调、准入及 KDA manager，注册到现有工厂 | 共享池零行为变化，分组池完整生命周期，checkpoint 保留策略 |
| `vllm/v1/core/sched/scheduler.py`、`sched/output.py` | 插件调度器适配与现有 `DLCSchedulerOutput`，保留按组清零、异步加载跳过和延迟释放语义 | 每步一次消费、异常清理、同步与异步调度一致 |
| `vllm/v1/worker/gpu_model_runner.py`、`worker/gpu/model_runner.py` | `worker/dlc_model_runner.py`、`kv_cache/zeroer.py` 消费分组消息。启动时检查 runner 支持 | 原生 GPU runner 不收到分组消息，不向其增加 GLM 专用报错分支 |
| `vllm/models/glm5next/common/kda.py` | `patch/models/` 中的 DLC KDA 层及 `patch/patch_kda.py` 算子封装 | 权重、布局、padding、checkpoint、融合与分段选择 |
| `vllm/v1/attention/backends/gdn_attn.py`、`vllm/model_executor/layers/mamba/checkpoint.py` | `patch/patch_gdn_prefill_metadata.py`、`worker/gdn_*.py` 和插件 checkpoint 辅助模块 | 保留图缓冲区生命周期、组内物理页、合并 H2D |
| `vllm/v1/spec_decode/llm_base_proposer.py` | `patch/patch_eagle.py`、`patch/models/patch_glm5_mtp.py` 与 DLC runner | 单组原行为，多组按各自页表计算 |
| `tests/v1/attention/test_gdn_metadata_builder.py`、`tests/v1/core/test_single_type_kv_cache_manager.py` | 把新增的 4 个用例迁入插件对应测试文件，保留断言并补端到端消费检查 | 通过插件入口验证实际实现，不能只测新辅助函数 |

### 2.1 源提交追踪

| vLLM 提交 | 保留内容与拆分原则 | 插件目标提交 |
|---|---|---|
| `e7b132d8de`、`6dd290dea1`、`4d8380167b`、`d2bdbb68d7` | 卷积权重与普通、投机解码的图填充 | `6142383`、`3513b63` |
| `949329cf64`、`766db024d9` | 分组池、checkpoint 上限及测试。放弃共享池扣减 Mamba 的实现 | `ed33606`、`19d4366`、`4fff0dc` |
| `169b91900c` | 分别提取分组清零、checkpoint 物理页、MTP 组内页表三部分，随各自功能提交 | `19d4366`、`6142383`、`8b7cd6c` |
| `cb2c6828ae`、`b0d89e7d69`、`d510fc4710`、`584465e709` | 原生 checkpoint 导出、元数据复用、减少同步。两个无调用的分段 helper 不迁入 | `6142383`、`3513b63`、`04d62d5` |
| `c27a5d12d2` | 多组 drafter 及每层 block size | `8b7cd6c` |
| `44ea3b4f8a`、`390c8b2677`、`fd9b33732b` | MegaKDA 接线、宽卷积池、完整二维页表 | `70aaf21` |
| `0f1c922d72` | 先将完整 padding 行用于分段路径，融合路径复用相同元数据。关闭 MegaKDA 也必须正确 | `6142383`、`70aaf21` |

## 3. 插件实现边界

### 3.1 只在匹配的模型和布局上启用

由平台配置阶段识别 DLC、GLM-5.3-Flash、runner 版本、offload 和实际 KV 拓扑。最终布局由 planner 根据真实 spec 确认并写入配置。禁止仅凭出现 Mamba 层或模型名为所有请求开启分组。进程内多实例不得共享可变布局或请求状态。

| 条件 | 采用的路径 |
|---|---|
| GLM V1，具有 Sparse MLA、KPool、Tail 和 KDA 组，正常设备预算且未开启 offload | 独立池，各组单独预算，禁止跨组物理页叠放 |
| TP4 KDA offload | 维持发布线共享逻辑 ID 与 worker 私有行映射，单独验证多 draft 组 |
| Qwen hybrid、DCP、细粒度 MLA 前缀或其他模型 | 使用插件主线对应的 overlay、DCP 或原共享池逻辑 |
| profile、最小容量、dummy capture | 明确标记探测用途，保留空页，禁止用单页状态池执行融合算子 |

配置采用 `VllmConfig.additional_config` 下的 DLC GLM 专用键，建议在 `dlc_glm53` 对象中设置 `mamba_prefix_checkpoint_max_per_request`。兼容 `--mamba-prefix-checkpoint-max-per-request`，现有 `work-tests/glm53-flash/start_ab_load_20261125.sh` 传入 64。用 `DLCPlatform.pre_register_and_update(parser)` 注册，在 `EngineArgs.from_cli_args` 仅保留 dataclass 字段前将其归入 `additional_config`。同值允许重复，冲突时给出错误。未指定时仅 GLM align 默认 4，0 仅保留强制边界，显式 null 取消上限。规划器和 manager 读取同一解析结果。直接用 Python 构造旧版 `EngineArgs` 关键字的调用需逐一盘点，主线原生构造器没有该字段。

### 3.2 KV 分组、调度和清零

1. **配置与注册**。分组容量写入插件配置子类，保留 `group_num_blocks` 与 `mamba_num_blocks` 的含义。每个 rank 核对组顺序、类型、物理页大小与可用块数，再生成调度配置。先完成内建 spec 注册，再用 `KVCacheSpecRegistry.register` 只为 DLC KDA 子类注册 manager，验证分组比较不会合并不同上限或布局的 spec。
2. **构造时选池**。在插件已有协调器工厂入口统一分派，复用主线混合缓存的命中和回放算法。创建每组 manager 时传入真实池，使空页、hash 索引与所有者从构造开始一致。不要初始化后只替换 `block_pool`，因为 manager 已缓存 `_null_block`。合并 `patch_partial_prefix_cache.py`、`patch_kda_offload.py` 的入口，避免多次覆盖同一个工厂。
3. **调度器选择**。优先用 `SchedulerConfig.scheduler_cls` 选择 DLC 的同步或异步子类。主线 `Scheduler.__init__` 直接构造 `KVCacheManager` 后立即绑定 connector。第一阶段验证由插件在该调用点安装一次按配置分派的构造器，普通配置委托原类。必须在 connector 绑定前得到最终 manager，禁止按请求临时换类。显式自定义 scheduler 需检查兼容性。
4. **容量检查**。共享路径完整委托 main，Mamba 需求只计算一次。独立池按实际物理池累计所有 owner 的需求，同一池有多个使用者时合计。逐池考虑空页、水位、在途预留和已命中块。完整请求准入与单步分配都使用该规则。任一池不足返回 `None`，不提交部分分配。验证不再绕过 `reserved_blocks`。最大并发由最紧张的组决定，兼顾宿主池约束。
5. **清零消息**。用现有 `DLCSchedulerOutput` 增加可选的 `new_block_ids_to_zero_by_group`。独立池在 manager 内按 `(gid, block_id)` 记录新块及异步加载跳过项。利用调度器清零调用点一次性取出，禁止先后读取扁平和分组列表。正常共享路径只发扁平列表，两种字段不能同时填充，无任务允许都为空。保留 prefix commit、CoW 和 offload 字段。异常、取消和下轮调度间不得遗留临时记录。
6. **释放与统计**。按块对象与所属池记录释放归属。延迟释放和 CoW 需保留 fence 及逆序释放，不能把同号块送回共享池。逐项覆盖 reset、evict、事件、失败重试、抢占和 prefix 命中。建议总使用率按各物理池已用字节之和除以可用字节之和，去除空页并按物理池去重，同时报告每组使用率及最满组。没有组标识的外部驱逐请求不得猜测归属。

### 3.3 模型、前缀缓存和投机解码

- **KDA 模型**。沿用插件 GLM MLA 层的构造方式。主线 `common/model.py` 已按名称导入 `Glm5NextLinearAttention`，应验证实际实例类型，避免只替换定义模块而漏掉构造模块。继承现有投影、参数命名和权重加载，DLC 专用实现处理三路卷积权重、SD 布局和 KDA 执行。保留其他平台的布局转换。
- **Graph 元数据**。普通 decode 和投机验证一起检查生产、消费两端。页表、接受长度、卷积索引的请求维度为填充后的 B，偏移向量长 B+1，末项覆盖填充后 token 数。普通 padding 沿用原有哨兵，投机 padding 空页为 0、接受长度为 1。不得对真实行以外的槽位写入有效状态。禁止在层循环内通过设备 `.item()`、`.tolist()` 或动态掩码重建边界。
- **前缀 checkpoint**。由 DLC KDA 层在 align 模式请求原生导出。保留 64-token checkpoint 对齐，同时独立维护 C32 计算分块。临时缓冲行号 `valid_indices` 和真实物理页号 `dest_indices` 分开，过滤 0 和负哨兵。用组对应的 CPU block table 构造映射，缓存仅在同一步、相同布局和页表上复用，跨组同形状不可误用。缓存和工作缓冲区按模型实例、设备与并发执行域隔离。
- **MTP**。扩展插件已有 proposer 入口，初始化和执行统一按 `(gid, backend)` 分组，按层记录 block size。MLA、KPool、Tail 根据各组物理页表和 positions 计算槽位。验证 capture、replay、部分拒绝、全拒绝和请求重排时刷新元数据、回滚 KPool。保留单组 draft 的主线实现。
- **MegaKDA**。复用插件发布线 `patch_kda.py`，`VLLM_DLC_KDA_FUSED_CHAIN` 默认 0。仅纯投机验证、支持的等宽批次、足够的卷积历史和完整页表才走融合。卷积使用第 0 列，递推从接受长度减一对应列读取，融合成功时跳过外层第二次归一化。缺少配套能力时在状态写入前选择分段路径并给出一次性原因，已启动后发生异常不得重复执行。与 V1 整步 fused decode、V2 fused graph 分开开关和测试。

## 4. 哪些证据会触发 vLLM 改动

先在插件隔离分支做小范围试验。以下为备选改动，初始均不创建 vLLM 提交。

| 需要证明的边界 | 插件优先实现 | 若验证失败的最小备选 |
|---|---|---|
| scheduler 与 connector 持有同一 manager，且不干扰显式自定义 scheduler | 复用插件工厂、按配置选择同步和异步调度器 | 在 `sched/scheduler.py` 提取可覆写的 manager 创建方法，默认仍构造原类 |
| 分组 manager 从构造起就使用正确物理池 | 插件协调器在建立 manager 时提供池，复用主线前缀查找 | 在 `kv_cache_coordinator.py` 提取按组选择池的方法，默认返回共享池 |
| 分组清零在 connector、调度后处理与 worker 之间只消费一次 | 优先由插件调度器在输出构造期间或安全的返回边界生成子类，验证 connector 实际所需时序 | 若必须在 connector 之前生成，提取调度输出构造方法，默认仍为 `SchedulerOutput` |
| 延迟释放、CoW、预留值或异步跳过在基类内丢失 owner | 插件管理器和调度子类接管相关小方法，使用有归属的记录 | 仅对证明确实绕过 manager 的调用提取通用转发方法，避免复制整个 `schedule()` 或 `allocate_slots()` |

触发时提交最小复现和两组测试，覆盖默认实现与自定义实现。通用改动先合，插件再切到支持该能力的主线。没有失败证据就不预埋接口。若真实传输层丢失插件子类，先查序列化编码与接收端重建位置，再决定是否需要通用数据字段。vLLM 中不引入 `vllm_cl` 导入、DLC 环境开关或 GLM 特定的缓存算法。

## 5. vllm-cl 发布线如何并入最新主线

插件发布侧的 122 个文件包括 54 个测试、2 个 C++ 文件、2 个文档和 64 个 `vllm_cl/` 文件。按功能从发布最终版本取差异，逐项确认主线是否已有实现。不要将整个 `dlc_model_runner.py`、`patch/__init__.py` 或 `patch_import_manifest.yaml` 替换为发布版。保留主线插件加载顺序和 torch-cl PrivateUse1 支持。生成的 `_version.py`、临时采集与已撤销调试逻辑不带入。

### 5.1 合并预演发现的 9 个冲突文件

| 插件内路径 | 冲突块 | 处理办法 |
|---|---:|---|
| `vllm_cl/worker/dlc_model_runner.py` | 9 | 按缓存配置、清零、GDN、drafter、回放逐段接入，分别验证主线其他模型 |
| `vllm_cl/patch/patch_kv_cache_utils.py` | 4 | 保留主线 Qwen overlay 与 DCP，新增 GLM 独立布局，统一从 planner 选择 |
| `vllm_cl/patch/patch_kv_block_zeroer.py` | 4 | 共享布局保留主线 segment 批处理，分组布局由 `vllm_cl/kv_cache/zeroer.py` 按 gid 精确选段 |
| `vllm_cl/worker/v2_ops.py`、`worker/dlc_model_runner_v2.py` | 3 + 1 | 主线 #283 的 V2 组合图优先，逐项核实发布独有行为和测试，不将 V1 整步图覆盖到 V2 |
| `vllm_cl/_custom_ops.py`、`ops/awq_marlin.py` | 2 + 1 | 保留 #223 AWQ 语义和 #257 W8A16。按算子签名补齐 GLM 功能，验证 CPU fallback |
| `vllm_cl/patch/patch_mla_indexer.py` | 1 | 同时验证主线 #291 原地掩码和 GLM KPool 组内映射、持久缓冲与回滚 |
| `tests/test_kv_cache_capacity.py` | 2 | 两侧用例均保留，按布局隔离 fixture |

另有 8 个双方都修改、Git 能自动合并的文件。重点审查 GDN、稀疏 MLA、插件入口、导入清单和索引器测试的实际调用顺序。保留主线 #231 在 EngineCore 构造前加载通用插件的修复。发布侧 `csrc/glm53_flash_mtp_decode_metadata.cpp` 与 `csrc/kpool_commit.cpp` 要重新配置构建并核对算子注册，分别检查当前 DLC PyTorch 和主线 torch-cl 构建路径。

### 5.2 实施批次和合入依赖

下表是评审与回退单位。按依赖准备提交，插件功能在成套验证前不对默认用户启用。若两个提交只能一起运行，放入同一可独立验证的合入批次。

| 批次 | 工作及依赖 | 本批完成条件 |
|---|---|---|
| P0 基线与回归 | 固定 A/B 环境。为 16 个 vLLM 提交和插件 122 文件建立去向清单，记录迁入、主线已有、拆分或排除及理由 | 重放两处已知问题，保存完整构建版本、命令和对照结果。先做 CLI、序列化和两模型同进程测试 |
| P1 分组调度可行性 | 依赖 P0。先用合成混合组打通 planner → manager → scheduler → worker 的最短路径，包含真实 EngineCore 启动与消息传递 | **决定 vLLM 能否保持零改动**。验证容量、清零、延迟释放、offload 隔离和插件加载。必要时先落第 4 节最小备选 |
| P2 基础与缓存 | 依赖 P1。合入插件基础配置、GLM 权重与 MLA/KPool 基础算子、缓存规划、分配、清零和统计，保留主线构建与注册 | 容量和生命周期测试通过，Qwen、DCP、共享池无回归，未完成的 GLM 入口保持关闭 |
| P3 GLM V1 基线 | 依赖 P2。迁入 KDA 层、GDN 普通及投机 padding、原生 checkpoint、分层缓存复用和空页保护 | 无 MTP 的 eager 与 Graph、prefix 冷热命中、chunked prefill 和状态写回通过 |
| P4 MTP | 依赖 P3。多组 proposer、KPool 事务、拒绝回滚、图元数据刷新与 V1 整步融合解码按小提交引入 | MTP 关闭、MTP1、MTP3，分段及融合图分别通过。验证发布支持的 1–7 个 draft token 边界 |
| P5 可选加速 | 依赖 P4。分两笔处理 TP4 offload 与 MegaKDA。后者依赖 PyTorch #2373 和 kernel 二维页表 | 分别开启和关闭、兼容形状及回退路径通过。独立记录收益与限制 |
| P6 整体验收 | 刷新主线，复核每个文件去向，重跑受影响测试、CI 和模型评测 | 无未解释功能差异，默认路线验证通过，发布依赖固定，回滚演练完成，再启用已验证的 GLM 路径 |

## 6. 验收与回滚

### 6.1 必测场景

| 范围 | 核心断言 |
|---|---|
| 共享池容量 | `num_blocks=2` 含 1 个空页，单 Mamba align 组，block size 16。连续两个 16-token 请求，第二个返回 `None`，释放后重试成功。再覆盖混合组、水位和在途预留 |
| 独立池容量与统计 | 单组耗尽时实际与对外使用率均为 100%。两个不同容量组中有一组不足时拒绝整笔分配，释放后计数复原。验证事件、reset、evict 和最大并发 |
| 同号块与异步时序 | 组 0 与组 1 同时有块 2。只跳过组 0 的异步写，组 1 仍被清零。失败重记、取消、抢占、CoW 和延迟释放均不串组，空页不污染 |
| 数据传递 | 默认值、0、4、64、null、无效值和冲突参数。同步与异步、spawn、真实 MessageQueue、worker、prefix 与 offload 组合均保留字段。未启用插件时主线结果不变 |
| Graph 与 checkpoint | 6 个真实请求填充到 8，普通和投机偏移分别到 8、16。真实行与 eager 对齐。验证不连续物理页、null 页、冷热 prefix 命中、64 对齐、C32、重排及跨轮复用 |
| MTP 与 MegaKDA | B=2/8，T=4，6 行卷积池，接受长度 1–4 及同批混合接受。比较输出、卷积与递推状态、无关页哨兵和下一步输出。融合成功时只做一次归一化，关闭和不支持形状走分段 |
| 其他模型与环境 | Qwen3.5/3.6 hybrid、细粒度 MLA、DCP、单组 MTP、V2 组合图、AWQ/W8A16、无插件和非 DLC 路径。核实未加载 GLM 特化或改变默认配置 |

优先复用插件测试 `test_kv_cache_capacity.py`、`test_group_owned_zeroing.py`、`test_glm5_kv_grouping_dlc.py`、`test_kda_checkpoint_destinations.py`、`test_gdn_spec_metadata.py`、`test_mtp_group_routing.py`、`test_glm5_kpool_graph_rollback.py`、`test_kda_native_offload.py`。主线对照包括 `test_batch_admission.py`、`test_dcp_partial_prefix_lifecycle.py`、`test_eagle_dcp_metadata.py`、`test_fused_decode_v2.py`。测试要随相应实现迁入，两个分支的测试不能假定已同时存在。

### 6.2 整模与性能口径

1. 两套环境使用同一模型、同一组卡、兼容的 PyTorch 与 kernel、相同输入、种子、并发、MTP 和图配置。先对齐已安装库及实际分发，再测模型。Sparse Attention 旧容量特化与新 S16384 路由不可随意混搭。
2. TP8 从 4096 上下文、block size 256、显存利用率 0.80、`FULL_DECODE_ONLY`、graph cache=1 开始。覆盖 C1/C8、非整桶并发、长 prompt、16K/32K 分块预填充及可选 TP4。打印实际组容量、算子命中、接受率与空页检查结果。
3. 同实现同精度用确定性输出和状态对比。融合数学导致舍入差异时，记录算子误差及任务评测结果。逐题检查 AIME 等已有固定题集的变化。NaN、越界、错误页写入或接受回滚错误均需解决后再放量。
4. 对照 [12 月 11 日性能记录](GLM-5.3-Flash_最终性能结果_2026-12-11.md) 的短请求负载。历史 C1/C8 输出吞吐 57.76/154.60 tok/s，TPOT P50 为 15.40/38.55 ms，各仅 1 次。建议预热后同机交替测至少 3 轮，报告 TTFT、TPOT、吞吐、接受率、显存和新增同步。以本次 A/B 为依据，性能退化超过 5% 建议复测和定位，此值仅作排查参考。

### 6.3 发布与回退

- 按批记录源码 SHA、插件 wheel、已加载动态库、平台模式、配置和测试报告。主线前移后，重新检查冲突及同名 patch 的安装顺序。
- 可选优化单独退回已验证的分段路径。布局、序列化或调度异常时停止接收新请求，排空并重启整套匹配的 engine 和 worker，清空旧 KV、状态池及图缓存。禁止在存活的实例上切换物理布局。
- 保留 A 组完整发布构建。若主线路线尚未覆盖所需场景，继续使用 A 组服务。回滚时明确 A 组仍存在第 1.2 节已知问题，不能将其当作共享池通用修复版本。

## 7. 插件 50 个发布提交的归并结果

表中每个源提交出现一次。目标提交列给出主要承接点，按文件核对时以配套清单为准。保留发布分支，便于追溯原始作者、历史性能优化及回滚前后的差异。

| 发布提交 | 集成提交 | 最终处理 |
|---|---|---|
| `61ae563` | `95295be`、`20886c6` | 保留 DLC RoPE、MLA 连续值布局。 |
| `7f32ebb`、`f06d900`、`378f871`、`cfea08d` | `95295be`、`20886c6`、`6142383`、`3513b63` | 模型、算子、权重、KPool、KDA 与配套测试按主线接口拆分。 |
| `257e256`、`17e2791` | 不单独迁入 | 调试采集曾加入后又删除，最终实现无该入口。 |
| `099bf9f` | 不单独迁入 | 不移植非 GLM 日志清理。GLM 最终代码不带已撤销的采集钩子。 |
| `a54cf31` | 不单独迁入 | 排除构建生成的版本文件。 |
| `38f0212`、`21c4082`、`bf0697a`、`2d30823` | `6142383`、`8b7cd6c`、`3513b63` | MTP、并发验证、align 后处理、EH norm 及原生 checkpoint。 |
| `b627985`、`c5e95b6`、`8877152` | `20886c6`、`8b7cd6c`、`9654c95` | 设备端快照、恢复和拒绝回滚，去掉逐步主机往返。 |
| `5502af6`、`87a308d`、`e3975f2` | `ed33606`、`19d4366`、`4fff0dc` | 独立池、按组清零、前缀上限及按内存计算稀疏容量。 |
| `0a4de16`、`e91104c`、`b6b1a15`、`47933c3`、`77a4c43` | `6142383`、`8b7cd6c`、`3513b63` | 跨层复用 GDN 计划，按组绑定页表并刷新填充行。 |
| `0717fb6` | `6142383` | C32 计算块与 64-token checkpoint 对齐分别处理。 |
| `8b7b9c8`、`369612a`、`619ed76`、`dbf0714` | `19d4366`、`20886c6`、`3513b63` | 槽位、pinned 清零 ID、脏行提交和相关测试。 |
| `e640e6b` | `20886c6`、`3513b63`、`e45a322` | 按当前主线重新协调入口和 runner，舍弃过时注释与纯排版差异。 |
| `e65e75b` | `95295be`、`20886c6` | TP4 的 16-head 稀疏 NoPE 布局。 |
| `76e708b`、`9ae19e0`、`22e02da` | `8b7cd6c`、`3513b63` | 保留最终的 proposer 捕获和重放前刷新。重复修复只落一次。 |
| `ad9ed92`、`3486cd9`、`b669996` | `04d62d5`、`3513b63` | TP4 归档、按层清理 padding 与原生 checkpoint 边界。 |
| `03bd592`、`af4232c`、`4ff7602`、`6a56d3c`、`9031953`、`7bffa03` | `9654c95`、`3513b63` | V1 整步图、采样、元数据、TP8、K=1 至 7 与 align 状态刷新。 |
| `952a2ec`、`a78b833`、`8bb1614`、`8d355b4`、`5af7d4d`、`f0c87d0`、`037a808` | `70aaf21`、`dd64816` | MegaKDA、宽卷积历史、无逐层主机同步、二维页表和一次性日志。 |

## 8. 提交与回退单位

18 笔提交形成一个完整的合入批次。前置提交供按功能评审，运行与回退使用成套版本。`ed33606` 至 `4fff0dc` 解决配置、调度和布局，`95295be` 至 `6142383` 承接算子、KPool 与 KDA，`8b7cd6c` 至 `04d62d5` 承接 MTP、融合图与归档，`3513b63` 和 `e45a322` 接入 runner，`70aaf21` 独立引入 MegaKDA。其余提交补全平台开关注册、分发清单、KV 布局协商、数值回归、文档和格式。回退单项加速可关闭相应开关并重启。涉及调度器或物理布局时回到 A 组的整套环境，禁止混用两版进程与状态。

## 9. 验收提交与 PR 提交对照

本方案和迁移核对表保留验收当天的短提交号，方便追溯原始日志、wheel 和回退点。评审时可按下表查找提交。

| 验收提交 | PR #308 提交 | 改动 |
|---|---|---|
| `ed33606` | [`334c7329dd`](https://github.com/ChipLTech/vllm-cl/commit/334c7329dd413fe556f878a06a24f3e6b0614b91) | isolate GLM cache pools in the DLC scheduler |
| `19d4366` | [`95f30e0d39`](https://github.com/ChipLTech/vllm-cl/commit/95f30e0d39dd57ec609e5dae1d8ac6be30166796) | budget and clear GLM cache pages by owner |
| `4fff0dc` | [`7a48ba9f83`](https://github.com/ChipLTech/vllm-cl/commit/7a48ba9f837141f7f8ba03397a812e20125726de) | keep KPool scratch pages out of scheduler block sizing |
| `95295be` | [`4e0632c8ff`](https://github.com/ChipLTech/vllm-cl/commit/4e0632c8ffd755fb7da30321ab55beab6b8a7bc2) | support GLM projections, activations and AWQ layouts |
| `20886c6` | [`e09a57bb73`](https://github.com/ChipLTech/vllm-cl/commit/e09a57bb736ae59bcae3e043430e575313243d8b) | support sparse MLA and KPool rollback for GLM |
| `6142383` | [`a738043728`](https://github.com/ChipLTech/vllm-cl/commit/a738043728f264a0ef0a72c63c9cbcfb2afa45d2) | support GLM KDA checkpoints and padded GDN batches |
| `8b7cd6c` | [`239ff3669f`](https://github.com/ChipLTech/vllm-cl/commit/239ff3669f8b0dc40fed430eb06d940de2f33f5f) | route MTP drafts and KPool metadata by cache group |
| `9654c95` | [`dbd0a59e07`](https://github.com/ChipLTech/vllm-cl/commit/dbd0a59e07ada7f3818b848f4b6239ab7fde7c5d) | add optional fused decode graphs for the V1 runner |
| `04d62d5` | [`f185360fbf`](https://github.com/ChipLTech/vllm-cl/commit/f185360fbf33b59c563710dfb4d28ec79e10ea05) | archive and restore TP4 KDA checkpoints per engine |
| `3513b63` | [`e574b30225`](https://github.com/ChipLTech/vllm-cl/commit/e574b30225ab78144075690e35145aef4e6dcbf1) | run GLM-5.3-Flash on V1 with unmodified vLLM |
| `e45a322` | [`d6d8846863`](https://github.com/ChipLTech/vllm-cl/commit/d6d8846863bc75b8e91d6b9716996c6a69dc6b6f) | preserve KPool transactions during V2 graph replay |
| `70aaf21` | [`f3e7313e22`](https://github.com/ChipLTech/vllm-cl/commit/f3e7313e22026bfbf7845254b3a9662f8887cb2d) | support both MegaKDA page table layouts |
| `dd64816` | [`27b75badba`](https://github.com/ChipLTech/vllm-cl/commit/27b75badba05b42f17a3cadbc23c0e33a6c687f2) | package the patch manifest and validate DLC flags |
| `b73ac29` | [`5a561086a7`](https://github.com/ChipLTech/vllm-cl/commit/5a561086a7b12cedbb2026ee05ea075aa73fc039) | explain V1 graphs, MegaKDA page tables and TP4 offload |
| `6791203` | [`adeef4e571`](https://github.com/ChipLTech/vllm-cl/commit/adeef4e5714eaac70485a9f2f80aaf6c4a0ea50b) | format the GLM cache grouping and KPool fixtures |
| `0101016` | [`56a553d9c4`](https://github.com/ChipLTech/vllm-cl/commit/56a553d9c451716ea3cb6a7ef48899741969ce1c) | register GLM flags during DLC platform initialization |
| `0fab5c7` | [`08685406df`](https://github.com/ChipLTech/vllm-cl/commit/08685406dfbb1e1cc25662c5a2cd08b22b702bad) | trace BF16 midpoint rounding across KDA state pages |
| `144d06c` | [`a64e08775c`](https://github.com/ChipLTech/vllm-cl/commit/a64e08775c90a51d7e296be92a41e0188772f86e) | resolve KV layouts before profiling hybrid DLC models |
