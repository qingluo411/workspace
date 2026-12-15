# GLM-5.3-Flash 迁移验收报告

> **2026-12-15 归档说明**　下文按 12 月 14 日的验收快照记录。插件分支随后更名为 `qingluo_feat_306_261214`，对应 [vllm-cl #306](https://github.com/ChipLTech/vllm-cl/issues/306) 和 [PR #308](https://github.com/ChipLTech/vllm-cl/pull/308)。重写提交信息后，`144d06c2c0` 对应 `a64e08775c`，18 笔提交的文件树逐一相同。见[迁移方案第 9 节](GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md)的提交对照表。配套的 MegaKDA 绑定见 [PyTorch #2373](https://github.com/ChipLTech/pytorch/issues/2373) 和 [PR #2374](https://github.com/ChipLTech/pytorch/pull/2374)。

2026-12-14 UTC · TYD 8 卡 · 本地集成 `integration/glm53flash@144d06c2c0`

[迁移方案与提交映射](GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md) · [122 个发布文件核对表](GLM-5.3-Flash_vllm-cl迁移核对表_2026-12-14.md) · [整模对照脚本](../../work-tests/glm53-flash/verify_glm53_migration.py)

## 验收结论

本地集成与回退演练已完成，建议按完整插件分支评审。只需为 vllm-cl 提交合入请求。文中的 A 为原发布组合，B 为集成组合。可选加速维持原有开关，远端 CI 和正式合入尚未执行。

| 验收项目 | 结论 | 范围和例外 |
|---|---|---|
| 迁移覆盖 | vllm 零改动，插件发布线 122 / 122 个文件去向已核对 | 最终行为按功能归并，包含主线已有实现及明确排除项 |
| 固定批次 | MegaKDA 开启时 61 / 61，关闭时 61 / 61 | 两种模式各 2,856 个生成 token 及 logprob 分别逐项一致。在线自由入批仍有差异，详见第 4 节 |
| AIME 2026 开启融合 | 两版均 21 / 30，全部 317,328 个输出 token 相同 | 14 题截断，第 9 题仅末尾整数匹配。16 题自然结束且答案正确 |
| AIME 2026 关闭融合 | 两版均 17 / 30，全部 316,439 个输出 token 相同 | 16 题截断。14 题自然结束且答案正确。切换开关会改变序列，见第 6.5 节 |
| TP8 短请求 | 开启 MegaKDA，单请求及 8 并发吞吐分别较 A 增加 2.41% 和 0.25% | 同一 B wheel 对比分段分别增加 5.11% 和 2.54%。每个并发档各测 3 次 |
| TP4 与共享路径 | 归档恢复、Qwen3.6、共享池耗尽、分组清零和统计已验证 | TP4 Ring 和 TP8 的归约设置必须隔离。V2、Qwen3.5 与 PyTorch 2.14 的覆盖范围见第 3 节 |

## 1. 交付范围

- vLLM 使用 `main@d9af2e9ffa`，相对该基线没有源码改动。功能集中在 vllm-cl 的 `integration/glm53flash`，从 `main@de10c4bd` 创建，当前提交 `144d06c2c0d7910343bcd925d77e498f47a645ee`。共 18 笔本地提交，`134 files changed, 33166 insertions(+), 637 deletions(-)`。分支可以整体评审，尚未推送、发 PR 或合入远端主线。
- 发布组合 A 原地保留。vllm `release-glm53flash@0f1c922d72`，vllm-cl `release-glm53flash@8877152a`，既有 `_version.py` 生成改动保留。B 对应 `data/glm53-integration` 下两个隔离工作树。下文用 `$I` 表示 `/root/workspace/data/glm53-integration`。路径和日志均在本机，原始数据及构建产物未加入业务仓库。
- 对照两个发布分支的最终行为。vllm 的 16 个有效提交、回滚对和合并提交，以及插件的 50 个发布提交均有记录。插件 122 个路径按 92 个迁入、22 个拆分、4 个主线已有、4 个排除归档。生成版本文件、未用工具、非 GLM 校验变更和纯日志清理没有带入。21 个清单外路径承担从 vLLM 移入的功能、接口衔接和回归测试。
- 保留同步和异步调度器差异，按引擎选择缓存池。GLM 特化依赖真实 KV 拓扑，TP4 归档继续共享逻辑块号。普通模型仍走主线共享池。新增的通用修复在插件引擎初始化中恢复主线 KV 布局协商，先向所有 worker 广播，再探测显存、分组及分配。

## 2. 构建与运行环境

| 项目 | 验收记录 |
|---|---|
| 运行环境 | TYD 8 卡，驱动 `v26.3.7`，Python 3.10，PyTorch `2.5.0`，V1 runner，模型 `/data/models/GLM-5.3-Flash-Mix` |
| PyTorch | 运行时版本文件 `7e97a4a4e1`，`feature/megakda@f84b648829` 的 `KdaRecurrentDecode.cpp` 与该版本逐字一致。没有将当前 feature 整库重新编译成受测二进制 |
| Kernel | 整模使用已安装的 `libcustom_dlc_perf_lib.so`，发布源码 `e810ad0bd`。隔离编译的 `main@8a36ab1af` 只用于 W8A16 及 MegaKDA 主线协议试验，未替换系统库。两套 kernel 未混入同一模型服务 |
| 配套源码快照 | DLCSynapse `0dd51cda8cd7`，DLC_CL `38c004e89828`，CLsim `59a6ea77d564`。实际二进制以进程映射和文件散列为准 |
| 插件模式构建 | Python 3.11，PyTorch `2.14.0+cpu`，torch-cl `81db834040de`，按 kernel 主线生成头文件构建，`TORCH_DEVICE_BACKEND_AUTOLOAD=0`。已加载扩展验证注册，未在 2.14 上跑整模 |
| 环境隔离 | 使用 `PYTHONPATH` 指定工作树或 wheel 解包目录。已核对 worker 的 `/proc/<pid>/maps`，详见 `logs/loaded-perf4.txt`、`logs/loaded-split3clean.txt` 和 `logs/loaded-sha256.txt`。未修改系统安装或全局 Python 包 |

安装库的 Sparse Attention 分发需要单独确认。`torch/version.py` 的 `7e97a4a4e1` 对应 `FusedOps.cpp` 仍使用 `_n262144` 等容量特化。加载的 `libtorch_dlc.so` 带有 `_s16384` 和 `_s4096`，与 PyTorch 发布分支 `65e02fec9a` 的 NoPE 分发相符。对应 `libcustom_dlc_perf_lib.so` 已核对 H8/H16、top-k 2048/2176 的基础及 `_s16384` 入口，见 `logs/sparse-symbols.log`。这些符号和整模实际运行可核实所需路径可用，未逐次追踪每次 kernel 发射。不要按版本文件单独推断需要的 kernel，也不要把当前 PyTorch 特性分支和旧容量特化库直接视为已验证的发布组合。

### 2.1 两种 wheel

`$I/wheels/144d06c2c0/` 下每个子目录都有 `SHA256SUMS` 和 `unpacked/`。两份 wheel 均通过 ZIP 和 SHA256 检查。除构建生成的 `_version.py` 外，180 个 Python 模块及补丁清单均与目标提交逐字相同。实际加载两版 C++ 扩展，确认 `_C_dlc::kpool_commit` 和 `_C_dlc::glm53_flash_mtp_decode_metadata` 分别注册在 DLC 和 PrivateUse1 上。

| 子目录 | 文件 | SHA256 |
|---|---|---|
| `legacy/` | `vllm_cl-0.30.1rc0+dlc.glm53.144d06c2c0-cp310-cp310-linux_x86_64.whl` | `d7731fcbe075b9ab01dc21be24b78024d04aaca7d1e0ebcaaf6c5916ac08db7a` |
| `plugin/` | `vllm_cl-0.30.1rc0+dlc.glm53.144d06c2c0-cp311-cp311-linux_x86_64.whl` | `21293a4df94a9bd12a9b1b5621ce289df97fba62b2b5380f4bf778192f85bd18` |

### 2.2 二进制和输入指纹

主线和发布服务共用的运行库取自加载映射。A、B 的插件扩展分别来自对应工作树或 wheel。下表列出实际文件的 SHA256。其余运行库及模型配置详见 `logs/loaded-sha256.txt`。

| 文件 | SHA256 |
|---|---|
| 运行库 `libtorch_dlc.so` | `52269b1567034f7356d51b9bf10fbebc60ebf33e081e0a5e57cac56c20a755af` |
| 运行库 `libdlccl.so` | `e5e9b503158b0139c106ef95bf1ab4e1b6ffba8936153ad15df479be99f4e1b4` |
| 运行库 `libcustom_dlc_perf_lib.so` | `aa2e27fe5416abe2a79319c3abc69ef49b859a339325dcea9e75c2bc2d08c941` |
| 运行库 `libdlc_runtime.so` | `f2d64a64aa69fdbfe6da7f458d6b47b7d7932c00e1aa8bb5e5d538083bc78c52` |
| 运行库 `libsynapse_core.so` | `a10bb0e4fe8b77638a39a30d472863b94bfe8184472dde30f5c5c0e845e9ecf5` |
| A 插件 `vllm_cl_C.cpython-310-x86_64-linux-gnu.so` | `8ec996fc4037eaa5d13b9fd46506c6f5ff8407d1c6007b06371ca950b79490a7` |
| 隔离主线 `libcustom_dlc_perf_lib.so` | `ace99f0af8e9b7f386d14c8e327362af9ac4f498eb1c5b089c7c6ffca2224ebb` |
| 输入 `train.parquet` | `ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e` |
| 输入 `config.json` | `2a9b0d2a7b7331d09dfb128062ce5a600c1a49e428277894e5f57ed20b72b08a` |
| B legacy `vllm_cl_C.cpython-310-x86_64-linux-gnu.so` | `205f3cca35175db747f3094e5ee5b16708d945899c062fc9b44c95e9a60cf172` |
| B plugin `vllm_cl_C.cpython-311-x86_64-linux-gnu.so` | `9cb87380ddd579b095f9ef66b7298de6a0af32032aa2838e2b281ef8c9b07a08` |

## 3. 功能与回归

以下批次有重叠，不能把通过数相加作为独立测试总数。完整命令、测试文件列表和日志保存在 `$I/tools` 与 `$I/logs`。

| 范围 | 结果 | 主要证据 |
|---|---|---|
| CPU 和配置 | 1,105 通过、169 个子测试通过、8 跳过。MLA 三种权重布局的 CPU 参考值逐项相等 | `cpu-verified.log`、`cpu-list` |
| DLC 设备 | 869 通过、149 个子测试通过、1 跳过。包含分组清零、GDN 图重放、MTP 元数据、KDA、offload、组合图和主要算子 | `dev-verified.log`、`dev-list` |
| 引擎初始化 | 普通和弹性启动、混合组解析顺序、显式不兼容布局，4 项通过。引擎改动后单独复跑完整文件，21 项全部通过 | `layout-check.log`、`patch-verified.log` |
| 两种页表 | 发布库紧凑页表 12 项通过，隔离 kernel 主线完整页表 12 项通过。发布库默认完整页表另在设备批次内验证 | `mega-compact-verified.log`、`mega-full-verified.log` |
| 布局及 AWQ | MLA CPU 和真机 G32、G128、BF16 权重投影与参考结果逐项相等。AWQ 1280×1280 的恒定及分组缩放各两种，4 项通过，有限值且逐项相等 | `mla-layout.log`、`awq-layout.log` |
| 量化 | 主线 kernel 隔离构建补齐 G32/G64 的 W8A16 实例，重复执行共 76 项通过。没有替换 GLM 整模库 | `w8-repeat.log`、`w8-kernel.log` |
| Spawn 和隔离 | 移除通用插件导入阶段对未就绪平台的读取，改在 DLC 平台登记开关。Spawn 等 27 项通过，严格开关校验 10 项通过 | `spawn-recheck.log`、`env-recheck.log` |
| 无插件 | 2.14 CPU 下 `VLLM_PLUGINS=''`，主线 manager 身份保持，未加载 vllm-cl。2.5 裸环境缺少兼容的 `CustomGraphPass`，该组合未能独立启动 | `no-plugin-214.log`、`no-plugin.log` |

CPU 批次跳过的 7 个设备用例已在打开相应环境变量后执行。两个批次都跳过同一条 AWQ INT8 CPU 转换测试。旧版 PyTorch 只注册了 DLC 实现，测试明确要求 CPU kernel。未改动此条件。

### 3.1 缓存和调度

| 风险 | 复现与处理 |
|---|---|
| 共享池耗尽 | 发布环境中 2 块含空页，单组 Mamba align，16-token 请求连续两次，第二次触发 `ValueError`。B 保留主线分配逻辑，第二次返回 `None`，释放后可重试。另测完整请求准入、水位及在途预留 |
| 独立池统计和原子性 | A 在实际耗尽时对外显示 0。B 验证单组耗尽为 100%，多组按字节统计并保留各组及最满组使用率。任一组不足时不提交部分分配。容量按空页和最紧张组核算 |
| 清零与生命周期 | 相同块号按组区分。异步跳过只作用于目标组，验证空页、释放顺序、失败重记、前缀提交和重置。共享路径保留扁平字段。分组路径对缺失归属的块拷贝或驱逐请求明确拒绝，避免猜测目标组 |
| 配置与传输 | 旧 CLI 和 `additional_config.dlc_glm53` 归一，验证缺省、0、4、64、null、冲突及非法值。真实 MessageQueue、spawn、同步及异步调度验证字段传递。用合成双组构造真实 EngineCore，两种调度器均发出 `[(0, 1)]`，原扁平字段为空 |
| 引擎隔离 | 同进程保留 GLM 同步上限 0、Qwen 默认及 GLM 异步上限 64 三个配置，三个池相互独立。用模拟 connector 验证绑定最终 manager 的对象身份，冲突调度器拒绝，兼容子类保留。没有启动三套同时驻卡的整模服务 |
| 填充与状态 | 普通和投机 6 个真实请求扩展到 8，偏移末项分别为 8 和 16。覆盖真实行、无效页、重排、64-token checkpoint、C32 分块、临时行到不连续物理页映射以及缓存失效 |
| MTP 与图 | 按组和 backend 路由，保护单组 draft。KPool 覆盖接受、部分及全部拒绝、快照恢复和槽位刷新。同步 V1 整步图有真实 replay 记录。V2 仅组件和组合图，机器无可用 Triton driver，未验证 V2 整模 |

主要复现记录为 `repro-A.log`、`core-final.log`、`engine-isolation.log`，以及插件的 `test_glm53_grouped_cache.py`、`test_group_owned_zeroing.py`、`test_glm53_gdn_padding.py`、`test_kda_checkpoint_destinations.py` 和 `test_mtp_group_routing.py`。细粒度 MLA、DCP、Qwen3.5 走组件回归，本机实际提供的 Qwen 混合模型权重为 Qwen3.6。

### 3.2 MegaKDA 数值检查

验证 `B=2/8`、`T=4`、卷积池 6 行、接受长度 1 至 4 和混合接受。第一轮和下一轮重排后比较输出、卷积历史、递推状态、空页及无关页。融合只做一次归一化。配套算子缺失或形状不兼容在发射前回退，发射后报错直接终止该调用，不重复写入状态。

- 输出按 kernel 对照标准 `rtol=0.02, atol=0.0003` 核对，观测最大绝对差 `0.00390625`。卷积历史和未写页面逐位比较。递推状态常规标准为 `rtol=0.005, atol=2e-6`。
- 初次 `B=8`、接受 4 的首轮有 24 / 4,456,448 个状态元素超过常规标准，最大绝对差约 `4.56e-5`。独立 FP64 卷积定位到两个 SiLU 值与相邻 BF16 中点相距约 `1.43e-9` 和 `2.13e-9`。分段和融合的倒数实现不同，舍入到相邻值。
- 对这类超限行，测试使用 `D = decay * Δprev` 和 `Δstate = D + beta * (ΔV - dot(D, K)) * K` 逐页预测，后续没有新舍入时 `ΔV=0`。只有定位到中点且整行实际误差与预测的绝对残差不超过 `2e-8` 才接受。实测最大残差 `2.02e-9`。其余行和下一轮继续使用常规标准。故意污染状态的负例被检测到。记录见 `tie4.log` 和 `check-math.log`。
- `VLLM_DLC_KDA_FUSED_CHAIN` 默认关闭。开启后使用 `[B,N]`，其中 `N=B×W`，适配两版 kernel。`N>128` 提前走分段。`VLLM_DLC_KDA_COMPACT_PAGES=1` 只适用于已证实支持 `[B,W]` 的发布库，误用于 `8a36ab1af` 会触发设备断言。开关与同步 V1 的 `DLC_FUSED_DECODE_GRAPH`、V2 组合图分别控制。

## 4. 整模覆盖与限制

### 4.1 GLM-5.3-Flash-Mix

TP8 主对照采用相同设备、权重、BF16、最大长度 4,096、并发槽位 64、block size 256、显存比例 0.80、`FULL_DECODE_ONLY`、`DLC_SYN_GRAPH_CACHE=1`、`mamba_cache_mode=align` 和前缀保留间隔 256。预填充走 eager，decode 使用图。MTP3 主测使用 async 和 MegaKDA，整步融合图另在同步模式验证。

- A 报告 1,024 个 token 块。B 每卡分配预算 19.30 GiB，KDA 896 个状态块占 15.92 GiB，token 池 1,025 个块含独立空页，Tail 65 个块。可用容量均为 262,144 token，对应 4,096 满长并发 64。B 图占用 0.12 GiB，8 个 worker 均有 `[fused-chain] enabled H=8 B=32 N=128 S=896 conv_rows=6` 记录。探测期的单页布局使用分段路径。
- 16,409 和 32,777 token 的长提示使用最大长度 36,864、8 个槽位、显存比例 0.85。各生成 8 token，两个独立长请求在 A/B 的所有生成 token 和 logprob 均相同。该测试验证分块预填充，不代表完整 32K 生成。冷热前缀和单请求亦有独立对照。
- MTP1 和 MTP7 均执行整模对照，K=1 到 7 的中间宽度还覆盖元数据和事务单测。`fused.graph` 为同步整步图，无 logprobs 的 96-token 输出。文件按并发保留第一个批次，跨版本对照为 1、2、8 并发共 11 条。额外重复批次不计入这 11 条。

### 4.2 在线请求对照

下表直接比较客户端保存的 token 序列。无 logprobs 的探测按文本比较。最大差值只在输出序列一致的样本上统计。`graphfix`、`eagerfix`、`fixed` 同用 65 ms 入批窗口，但服务进程仍能在不同步次接收请求。`perf` 探测中的数学题只有 64-token 续写，不计入第 6 节得分。

| A / B 日志前缀 | 覆盖 | 一致条数 / 总数 | 最大 logprob 绝对差 |
|---|---|---:|---:|
| `A-graph` / `B-graph` | 无 MTP 图 | 11 / 17 | 0.304854 |
| `A-eager` / `B-eager` | 无 MTP eager | 16 / 17 | 0.000000 |
| `A-mtp1` / `B-mtp1` | MTP1 | 17 / 17 | 0.000000 |
| `A-mtp7` / `B-mtp7` | MTP7 | 17 / 17 | 0.475180 |
| `A-long` / `B-long` | 长提示及普通并发 | 17 / 19 | 0.000000 |
| `A-fused` / `B-fused` | 同步 MTP3，带 logprobs | 16 / 17 | 0.153628 |
| `A-fused.graph` / `B-fused.graph` | 同步整步图首次各批 | 11 / 11 | 未返回 |
| `A-graphfix` / `B-graphfix` | 固定入批窗口，无 MTP 图 | 12 / 29 | 0.528205 |
| `A-eagerfix` / `B-eagerfix` | 固定入批窗口，无 MTP eager | 26 / 29 | 0.112372 |
| `A-fixed` / `B-fixed` | 固定入批窗口，MTP3 | 38 / 59 | 0.268062 |
| `A-ring35` / `B-ring35` | TP4 MTP5 归档 | 11 / 15 | 0.394058 |
| `A-perf2` / `B-perf3` | 中间版本 | 31 / 47 | 0.278042 |
| `A-perf2` / `B-perf4` | 最终 wheel，MegaKDA 开 | 44 / 47 | 0.355513 |
| `A-perf2` / `B-split3clean` | 最终 wheel，MegaKDA 关 | 16 / 47 | 0.550474 |

不能承诺在线并发逐 token 复现。对照日志中，同一批 8 条请求在 A 可分为 1、2、5，B 一次进入 8 条。TP4 也出现 A 分为 1、3，B 整批 4 条的情况。主线的入批窗口与发布线存在差异，批量形状是一个已观察到的变量。表中差异未逐条归因。`A-perf2` 启用 MegaKDA，和 `B-split3clean` 对比时还切换了算子路径，不能据此计算迁移导致的偏差。为隔离并发到达顺序，另用单进程引擎在同一次 `generate` 中交入相同请求，结果单列在第 6 节。

### 4.3 TP4 归档和非 GLM

- TP4 用 `DLCCL_ALGO=Ring`、`DLCCL_ORDERED_BF16_ALLREDUCE=0`、同步 MTP5、4 个槽位、0.95 显存比例。首次沿用 TP8 的有序归约组合出现异常文本，该配置不作为通过证据。归档关闭对照为 `B-ringbase`。启用异步归档和 decode 保存后，4 GiB 配额、3,584 块、最大长度 36,864 的 A/B 和最终 wheel 均完成。4,096 块需要 14.81 GiB，超过当时约 13.68 GiB 可用预算，B 在分配前明确拒绝，见 `B-ring.log`。
- `A-ring35`、`B-ring35`、`B-ringfinal` 分别测了单请求和 4 并发，带 logprobs 与图回复在各自服务内逐条相同。前缀命中为 768 token。另生成 640 token，再用原 salt 和新 salt 各续写 48 token，三套保存的 `*.restore.json` 逐字段相同。最终 wheel 归档命中 2 次、未命中 16 次、峰值 0.1738 GiB，排空后占用为 0，失败和回收超时均为 0。
- Qwen3.6-35B-A3B 在未改动的两条 main 上和初版 B 均遇到 KV 布局未解析。`144d06c` 在插件恢复上游协商，混合模型按 `LBHNC` 初始化。4 卡 eager MTP1 和关闭 MTP 且保留 `DLC_KDA_STATE_OFFLOAD=1` 两组均完成 1、2、4 并发和重复前缀。MTP1 接受 127 / 154 个草稿 token，重复提示输出一致但计数器为 0。关闭 MTP 的重复请求命中 512 token，输出一致，未启用 GLM 专用池或归档。见 `M-qwenmtp`、`B-qwenmtp`、`B-qwen2mtp`、`B-qwenoffenv`。

## 5. 性能对照

使用 `run_final_vllm_bench.py` 的 `short_decode_c1,short_decode_c8`，每组预热 1 次、正式 3 次。49 / 96 为客户端指定的输入和输出长度，服务端记录平均 61 / 96。表中为各次输出吞吐、TPOT P50 和 TTFT P50 的中位数。单位分别为 token/s、ms 和 ms。`A-perf2` 与 `B-perf3` 为同机空载完整对照，最终 wheel 再测一次开启和关闭 MegaKDA 的效果。服务间串行切换，各自连续跑三次，没有逐轮交替重启。

| 组合 | 并发 | 吞吐 | TPOT | TTFT | 相对 A 吞吐 | 日志 |
|---|---:|---:|---:|---:|---:|---|
| A 发布 | 1 | 60.28 | 14.72 | 193.82 | +0.00% | `bench-A-perf2.md` |
| A 发布 | 8 | 160.01 | 37.58 | 955.39 | +0.00% | `bench-A-perf2.md` |
| B 中间版本 `6791203` | 1 | 60.26 | 14.80 | 176.03 | -0.03% | `bench-B-perf3.md` |
| B 中间版本 `6791203` | 8 | 163.68 | 37.52 | 927.10 | +2.29% | `bench-B-perf3.md` |
| B 最终 wheel | 1 | 61.73 | 14.55 | 171.94 | +2.41% | `bench-B-perf4.md` |
| B 最终 wheel | 8 | 160.41 | 37.77 | 904.90 | +0.25% | `bench-B-perf4.md` |
| B 最终 wheel 关闭 MegaKDA | 1 | 58.74 | 15.40 | 171.16 | -2.56% | `bench-B-split3clean.md` |
| B 最终 wheel 关闭 MegaKDA | 8 | 156.44 | 39.68 | 959.96 | -2.23% | `bench-B-split3clean.md` |

下表的草稿接受率来自同一服务在压测前跑的 47 个探测请求。它包含单请求、并发、重复提示及数学题的短续写，统计时间与正式吞吐样本分开。

| 组合 | 已接受 / 草稿 token | 接受率 | 前缀命中 token |
|---|---:|---:|---:|
| A 发布 | 1,543 / 2,706 | 57.02% | 256 |
| B 中间版本 `6791203` | 1,540 / 2,676 | 57.55% | 256 |
| B 最终 wheel | 1,543 / 2,694 | 57.28% | 256 |
| B 最终 wheel 关闭 MegaKDA | 1,530 / 2,697 | 56.73% | 256 |

在相同 B wheel 上开启 MegaKDA，C1 和 C8 吞吐相对分段路径分别变化 `+5.11%` 和 `+2.54%`。两者的实际入批时刻有波动，三轮测量不足以推断所有负载上的稳定增益。

首次 `B-perf1` 与编译重叠，C8 曾比同批 A 低约 6.4%，已单独复测。`B-perf2` 的客户端遇到开发过程中的环境注册变更，未跑完，未用于结论。首次关闭融合的 `B-split3` 从 TP4 测试进程继承了 `DLCCL_ALGO=Ring`，TP8 输出异常。中止这轮压测并保留原始异常日志。`B-split3clean` 使用相同 wheel，移除该设置，运行环境摘录见两份 `.run-env`。12 月 11 日的单次历史数据为 57.76 / 154.60 token/s，仅供参考。非整桶并发的 TTFT 受入批时机影响，不能把一次较低的 TTFT 归为算子收益。

引擎启动增加布局查询和广播，均在显存探测前执行。验证宽度和候选页由已有主机元数据决定，默认完整页表在设备上补齐。没有在 KDA 层循环内新增取回标量的主机同步。本轮未对比全量 profiler 时间线或测量每个同步点的成本。

## 6. 固定批次与 AIME 2026

两个独立的 TP8 进程依次运行 B 最终 wheel 和 A 原发布环境。`VLLM_ENABLE_V1_MULTIPROCESSING=0` 让引擎在调用进程内收齐同一批请求，TP worker 仍使用多进程。使用原始 30 题、greedy、采样种子 753、引擎默认种子 0、最大 32 个序列、预填充预算 4,096、上下文 17,408、MTP3、MegaKDA 和异步调度。每一对结果都核对了实际提示 token ID。原始记录和比较输出见 `logs/A-inproc.json`、`logs/B-inproc.json`、对应的 `.aime.json` 和 `logs/eval-report.log`。

### 6.1 开启 MegaKDA 的生成一致性

短请求共 **61 / 61** 条生成 token ID 一致，同序列的最大 logprob 绝对差 `0`。包含单条数字续写、两轮 6 和 8 并发、30 道原题各 64-token 续写、703-token 确定性输入的冷热前缀。每轮都检查长度和 logprob 有限性。冷热输出在各自服务内相同。

| 批次 | 生成 ID 相同 / 总数 | 不同的批内下标，从 0 开始 |
|---|---:|---|
| `one` | 1 / 1 | 无 |
| `c6-0` | 6 / 6 | 无 |
| `c8-0` | 8 / 8 | 无 |
| `c6-1` | 6 / 6 | 无 |
| `c8-1` | 8 / 8 | 无 |
| `aime0` | 8 / 8 | 无 |
| `aime8` | 8 / 8 | 无 |
| `aime16` | 8 / 8 | 无 |
| `aime24` | 6 / 6 | 无 |
| `cold` | 1 / 1 | 无 |
| `warm` | 1 / 1 | 无 |

### 6.2 开启 MegaKDA 的逐题作答

用模型自带的聊天模板和既有评测脚本的解题指令，一次提交全部 30 题，每题最多生成 16,384 个 token。答案取最后一个 `\boxed{}`，缺失时按原脚本提取最后一个整数。`length` 表示达到上限，单列截断数量，避免将其解释为完整推理。该题集的单次结果不能外推到其他负载。

| 版本 | 答对 | 截断 | 缺少 boxed | 总生成 token |
|---|---:|---:|---:|---:|
| A 发布 | 21 / 30 | 14 | 10 | 317,328 |
| B 集成 | 21 / 30 | 14 | 10 | 317,328 |

A 组自然结束的题答对 16 / 16，另有 5 道截断题被原脚本计为答对。其中第 9 题没有完整的 boxed 答案，仅末尾整数匹配，不能据此确认模型已完成解答。

B 组自然结束的题答对 16 / 16，另有 5 道截断题被原脚本计为答对。其中第 9 题没有完整的 boxed 答案，仅末尾整数匹配，不能据此确认模型已完成解答。

完整生成 token ID 相同 **30 / 30**。没有题目发生对错翻转。题号沿用原始 `problem_idx`。每列按提取答案、是否正确、输出长度和结束原因展示。

| 题号 | 标准答案 | A | B | 完整 ID |
|---:|---:|---|---|---|
| 1 | 277 | 277 ✓ · 1,075 · 结束 | 277 ✓ · 1,075 · 结束 | 相同 |
| 2 | 62 | 62 ✓ · 4,859 · 结束 | 62 ✓ · 4,859 · 结束 | 相同 |
| 3 | 79 | 79 ✓ · 2,067 · 结束 | 79 ✓ · 2,067 · 结束 | 相同 |
| 4 | 70 | 70 ✓ · 3,592 · 结束 | 70 ✓ · 3,592 · 结束 | 相同 |
| 5 | 65 | 65 ✓ · 3,066 · 结束 | 65 ✓ · 3,066 · 结束 | 相同 |
| 6 | 441 | 441 ✓ · 2,401 · 结束 | 441 ✓ · 2,401 · 结束 | 相同 |
| 7 | 396 | 396 ✓ · 4,073 · 结束 | 396 ✓ · 4,073 · 结束 | 相同 |
| 8 | 244 | 244 ✓ · 2,215 · 结束 | 244 ✓ · 2,215 · 结束 | 相同 |
| 9 | 29 | 29 ✓ · 16,384 · 截断 | 29 ✓ · 16,384 · 截断 | 相同 |
| 10 | 156 | 156 ✓ · 16,384 · 截断 | 156 ✓ · 16,384 · 截断 | 相同 |
| 11 | 896 | 77 ✗ · 16,384 · 截断 | 77 ✗ · 16,384 · 截断 | 相同 |
| 12 | 161 | 161 ✓ · 13,427 · 结束 | 161 ✓ · 13,427 · 结束 | 相同 |
| 13 | 39 | 0 ✗ · 16,384 · 截断 | 0 ✗ · 16,384 · 截断 | 相同 |
| 14 | 681 | 308 ✗ · 16,384 · 截断 | 308 ✗ · 16,384 · 截断 | 相同 |
| 15 | 83 | 5 ✗ · 16,384 · 截断 | 5 ✗ · 16,384 · 截断 | 相同 |
| 16 | 178 | 178 ✓ · 1,050 · 结束 | 178 ✓ · 1,050 · 结束 | 相同 |
| 17 | 243 | 10 ✗ · 16,384 · 截断 | 10 ✗ · 16,384 · 截断 | 相同 |
| 18 | 503 | 503 ✓ · 16,384 · 截断 | 503 ✓ · 16,384 · 截断 | 相同 |
| 19 | 279 | 279 ✓ · 4,613 · 结束 | 279 ✓ · 4,613 · 结束 | 相同 |
| 20 | 190 | 190 ✓ · 2,415 · 结束 | 190 ✓ · 2,415 · 结束 | 相同 |
| 21 | 50 | 50 ✓ · 13,016 · 结束 | 50 ✓ · 13,016 · 结束 | 相同 |
| 22 | 754 | 754 ✓ · 6,291 · 结束 | 754 ✓ · 6,291 · 结束 | 相同 |
| 23 | 245 | 245 ✓ · 14,590 · 结束 | 245 ✓ · 14,590 · 结束 | 相同 |
| 24 | 669 | 669 ✓ · 16,384 · 截断 | 669 ✓ · 16,384 · 截断 | 相同 |
| 25 | 850 | 850 ✓ · 9,202 · 结束 | 850 ✓ · 9,202 · 结束 | 相同 |
| 26 | 132 | 132 ✓ · 16,384 · 截断 | 132 ✓ · 16,384 · 截断 | 相同 |
| 27 | 223 | 4 ✗ · 16,384 · 截断 | 4 ✗ · 16,384 · 截断 | 相同 |
| 28 | 107 | 0 ✗ · 16,384 · 截断 | 0 ✗ · 16,384 · 截断 | 相同 |
| 29 | 157 | 12121 ✗ · 16,384 · 截断 | 12121 ✗ · 16,384 · 截断 | 相同 |
| 30 | 393 | 2 ✗ · 16,384 · 截断 | 2 ✗ · 16,384 · 截断 | 相同 |

### 6.3 整模缓存统计与回退验证

MegaKDA 开启时，两版模板产生相同的 4,459 个输入 token。第一步预填充 28 条共 4,060 个 token，第二步预填充另外 2 条共 399 个 token，并为前 28 条解码。随后 30 路共同解码。引擎内置统计在 17 条请求运行时的首个样本和全程峰值如下。采样时刻取自各自服务日志，百分比按各自的缓存统计口径计算。

| 版本 | 采样数 | 17 条请求时 | 报告峰值 |
|---|---:|---:|---:|
| A 发布 | 113 | 0.0% | 0.0% |
| B 集成 | 113 | 20.2% | 25.4% |

整个答题批次的 33 次批量构成记录在 A、B 之间完全相同，见 `logs/batch-shapes-final.log`。短请求和逐题记录分别逐字节一致，文件指纹见 `logs/eval-sha256.txt`。

A 的虚假零占用在整模中再次出现。B 按实际物理池字节计量，能够反映请求运行和释放过程。独立单组耗尽为 100% 的断言见第 3 节。

### 6.4 分段路径的固定批次复核

针对在线并发对比中出现的差异，使用两套环境相同的 MTP3 配置，将 `VLLM_DLC_KDA_FUSED_CHAIN` 均设为 0，重跑全部 61 条短请求。另将同一版本的开关两侧做交叉对照。每次在独立进程中重新初始化，并检查输入 ID、冷热一致性和有限 logprob。下面的最大差值只统计生成序列一致的请求。

| 左侧 | 右侧 | 生成 ID 相同 / 总数 | 最大 logprob 绝对差 |
|---|---|---:|---:|
| `A-shortsplit` | `B-shortsplit` | 61 / 61 | 0 |
| `A-inproc` | `B-inproc` | 61 / 61 | 0 |
| `A-shortsplit` | `A-inproc` | 23 / 61 | 0.495991 |
| `B-shortsplit` | `B-inproc` | 23 / 61 | 0.495991 |

相同模式、固定批次的短请求在 A、B 之间逐 token 一致。两版各自切换 MegaKDA 所观察到的差异条数、位置和同序列最大 logprob 误差也一致。


### 6.5 关闭 MegaKDA 的完整答题及开关影响

同一套提示、上下文预算、解码和并发设置再运行两次完整评测，只关闭 `VLLM_DLC_KDA_FUSED_CHAIN`。A、B 的分段结果见 `A-splitfull.aime.json` 和 `B-splitfull.aime.json`。下表把两种判断分开。首先检查同一开关下的迁移一致性，再检查同一个版本内开关变化对答题的影响。

| 版本和模式 | 原脚本答对 | 自然结束题答对 / 自然结束题 | 达长度上限 | 未取到 boxed | 生成 token |
|---|---:|---:|---:|---:|---:|
| A 分段 | 17 / 30 | 14 / 14 | 16 | 13 | 316,439 |
| B 分段 | 17 / 30 | 14 / 14 | 16 | 13 | 316,439 |
| A、B 各自开启融合 | 21 / 30 | 16 / 16 | 14 | 10 | 317,328 |

- **同模式迁移**。关闭 MegaKDA 后，A、B 的完整生成 ID 相同 30 / 30。没有题目发生对错翻转。两版分段的完整结果文件逐字节一致。
- **开关影响**。在 B 上由分段切到融合，完整生成 ID 相同 0 / 30。由对变错的题号为 13，由错变对的题号为 9、10、18、25、26。开关改变了算子计算路径，不能将这种变化计作同模式下的迁移差异。每种模式只取一次完整评测，且存在截断，不能据此判定哪种模式在总体上更准确。
- 分段模式中，所有被计为答对的截断题都包含可提取的 boxed 值。推理未结束的题目只能用于给定预算下的比较。

这 6 题在至少一种模式下达到上限。第 13 题在两种模式下都截断，分段输出中出现了正确的 boxed 值 39，融合输出尚未给出完整答案。第 25 题由分段截断变为融合正常结束并答对。两种模式均自然结束的题目没有对错变化。若只采纳完整 boxed 提取值，分段答对 17 题，融合答对 20 题，这一补充统计同样包含在推理过程中提前给出 boxed 的截断题。

下表保留每题的提取值、输出长度和是否达到上限。融合的逐题数据见第 6.2 节。最后一列为 B 从分段切到融合后原脚本的判分变化。

| 题号 | 标准答案 | A 分段 | B 分段 | A/B 分段 ID | B 切换开关 |
|---:|---:|---|---|---|---|
| 1 | 277 | 277 ✓ · 1,167 · 结束 | 277 ✓ · 1,167 · 结束 | 相同 | 不变 |
| 2 | 62 | 62 ✓ · 4,207 · 结束 | 62 ✓ · 4,207 · 结束 | 相同 | 不变 |
| 3 | 79 | 79 ✓ · 2,180 · 结束 | 79 ✓ · 2,180 · 结束 | 相同 | 不变 |
| 4 | 70 | 70 ✓ · 3,940 · 结束 | 70 ✓ · 3,940 · 结束 | 相同 | 不变 |
| 5 | 65 | 65 ✓ · 2,086 · 结束 | 65 ✓ · 2,086 · 结束 | 相同 | 不变 |
| 6 | 441 | 441 ✓ · 4,766 · 结束 | 441 ✓ · 4,766 · 结束 | 相同 | 不变 |
| 7 | 396 | 396 ✓ · 1,938 · 结束 | 396 ✓ · 1,938 · 结束 | 相同 | 不变 |
| 8 | 244 | 244 ✓ · 3,398 · 结束 | 244 ✓ · 3,398 · 结束 | 相同 | 不变 |
| 9 | 29 | 6480 ✗ · 16,384 · 截断 | 6480 ✗ · 16,384 · 截断 | 相同 | 错 → 对 |
| 10 | 156 | 2 ✗ · 16,384 · 截断 | 2 ✗ · 16,384 · 截断 | 相同 | 错 → 对 |
| 11 | 896 | 64 ✗ · 16,384 · 截断 | 64 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 12 | 161 | 161 ✓ · 16,384 · 截断 | 161 ✓ · 16,384 · 截断 | 相同 | 不变 |
| 13 | 39 | 39 ✓ · 16,384 · 截断 | 39 ✓ · 16,384 · 截断 | 相同 | 对 → 错 |
| 14 | 681 | 2 ✗ · 16,384 · 截断 | 2 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 15 | 83 | 2 ✗ · 16,384 · 截断 | 2 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 16 | 178 | 178 ✓ · 1,008 · 结束 | 178 ✓ · 1,008 · 结束 | 相同 | 不变 |
| 17 | 243 | 2001 ✗ · 16,384 · 截断 | 2001 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 18 | 503 | 270 ✗ · 16,384 · 截断 | 270 ✗ · 16,384 · 截断 | 相同 | 错 → 对 |
| 19 | 279 | 279 ✓ · 5,360 · 结束 | 279 ✓ · 5,360 · 结束 | 相同 | 不变 |
| 20 | 190 | 190 ✓ · 3,990 · 结束 | 190 ✓ · 3,990 · 结束 | 相同 | 不变 |
| 21 | 50 | 50 ✓ · 10,642 · 结束 | 50 ✓ · 10,642 · 结束 | 相同 | 不变 |
| 22 | 754 | 754 ✓ · 2,619 · 结束 | 754 ✓ · 2,619 · 结束 | 相同 | 不变 |
| 23 | 245 | 245 ✓ · 6,994 · 结束 | 245 ✓ · 6,994 · 结束 | 相同 | 不变 |
| 24 | 669 | 669 ✓ · 16,384 · 截断 | 669 ✓ · 16,384 · 截断 | 相同 | 不变 |
| 25 | 850 | 25 ✗ · 16,384 · 截断 | 25 ✗ · 16,384 · 截断 | 相同 | 错 → 对 |
| 26 | 132 | 1 ✗ · 16,384 · 截断 | 1 ✗ · 16,384 · 截断 | 相同 | 错 → 对 |
| 27 | 223 | 5 ✗ · 16,384 · 截断 | 5 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 28 | 107 | 1 ✗ · 16,384 · 截断 | 1 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 29 | 157 | 2 ✗ · 16,384 · 截断 | 2 ✗ · 16,384 · 截断 | 相同 | 不变 |
| 30 | 393 | 4 ✗ · 16,384 · 截断 | 4 ✗ · 16,384 · 截断 | 相同 | 不变 |

## 7. 复现、CI 和回退

### 7.1 本机复现

以下为验收时的本机命令。脚本和产物保存在本机的 `data/glm53-integration/`。部分脚本会按当前 HEAD 查找 wheel，重写提交信息后不能直接用这些脚本定位旧包。复查旧结果请使用[根目录 README](../../README.md) 的离线对照命令。启动已验收的 B 组合时显式指定 `wheels/144d06c2c0/legacy/unpacked`，校验散列见 [AGENTS.md 第 7 节](../../AGENTS.md)。

重新构建当前 HEAD 的 wheel 后，再在集成目录执行对应测试。仅在设备空闲且 18953 端口未占用时启动服务，A 和 B 串行运行。日志名称使用新前缀，避免覆盖原始结果。`env.sh` 选择 Python 3.10 虚拟环境并设置 `VLLM_PLUGINS=dlc,dlc_patches`、离线模式和 B 的源码路径。

```bash
cd /root/workspace/data/glm53-integration
source env.sh
bash tools/final-audit.sh
bash tools/cpu-all.sh
VLLM_DLC_ZEROER_DEVICE_TEST=1 bash tools/devtests.sh \
  tests/test_glm53_megakda.py tests/test_fused_graph_composition.py \
  tests/test_mtp_prefill_inputs.py tests/test_mla_query_projection.py
python tools/verify-wheels.py
```

`tools/build-wheels.sh` 以 `git archive HEAD` 生成两份独立源码目录，使用 `COMPILE_CUSTOM_KERNELS=1`、`CMAKE_BUILD_TYPE=Release` 及 `VLLM_DLC_MODE=legacy` 或 `plugin`。如需重新编译，在新的输出目录构建并重算散列。不可把重新生成的包混入本次验收的目录。

```bash
unset DLCCL_ALGO
bash tools/suite.sh A perf_repeat
GLM_WHEEL=1 bash tools/suite.sh B perf_repeat
bash tools/suite.sh B split3_repeat
bash tools/offline_model.sh B repeat
bash tools/offline_model.sh A repeat
bash tools/offline_split.sh B split_repeat
bash tools/offline_split.sh A split_repeat
bash tools/offline_split_full.sh B full_repeat
bash tools/offline_split_full.sh A full_repeat
run_python "$WS/work-tests/glm53-flash/verify_glm53_migration.py" \
  compare logs/A-repeat logs/B-repeat
```

性能测试用 `tools/serve.sh` 和 `tools/measure.sh`，由 `tools/suite.sh` 按配置启动、预热、测量和关闭。固定输入和逐题评测可独立使用根仓库的 `verify_glm53_migration.py run <新结果前缀>`，指定 `--short-only` 可仅执行 61 条短请求。沿用同一目录的 `eval_aime2026_20261203.py` 和原始 Parquet 文件。除运行环境外，评测关键开关如下。

```bash
unset DLCCL_ALGO
export VLLM_PLUGINS=dlc,dlc_patches DLC_SKIP_VERSION_CHECK=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export DLC_SYN_GRAPH_CACHE=1 DLC_SYN_COPY_ASYNC=O3
export DLC_MTP_DRAFTER_CUDAGRAPH=1 DLC_MTP_PROPOSER_CUDAGRAPH=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1 DLCCL_ORDERED_BF16_ALLREDUCE=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_DLC_KDA_FUSED_CHAIN=1 DLC_FUSED_DECODE_GRAPH=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

TP4 对照使用 `tools/matrix.sh B ring35 <新名称>`，另设 `DLC_KDA_STATE_OFFLOAD=1`、`DLC_KDA_STATE_OFFLOAD_ASYNC=1`、`DLC_KDA_STATE_OFFLOAD_DECODE=1`、`DLC_KDA_ARCHIVE_BUDGET=1`、`DLC_KDA_ARCHIVE_MAX_GB=4`。它有独立的归约配置，不能套用上面 TP8 的有序归约设置。

### 7.2 静态检查和 CI

- `git diff --check` 和 `compileall` 通过。Ruff 0.17.2 对全部 93 个新增 Python 文件执行检查和格式核对，均通过。129 个变更 Python 文件中，Ruff 诊断与新增行的交集为 0。整文件仍有 278 条未触及行的诊断，未对存量文件整体重排。根仓库新增对照脚本另行通过 Ruff 检查和格式核对。
- `patch_import_manifest.yaml` 共 51 个唯一入口，目标模块存在。使用本地 CI 分流脚本对 `de10c4bd..HEAD` 计算得到 `ARC MultiRepo`、`ARC MultiRepo TYD`。远端工作流尚未触发，不能据此宣称远端 CI 已通过。详见 `audit.log`、`ci-route-outputs` 和 `lintdelta.json`。

### 7.3 回退边界

1. 仅停用 MegaKDA 时将 `VLLM_DLC_KDA_FUSED_CHAIN=0`，按分段路径重启。整步图开关 `DLC_FUSED_DECODE_GRAPH=0` 独立生效。TP4 归档还需关闭成套 offload 参数并按新内存预算建池。
2. 一旦出现页表、调度或进程间协议异常，停止接收请求、排空并终止该服务的所有进程，确认端口和设备释放。使用匹配的 A 源码、插件和配套库重启，重建全部 KV、KDA 池和图。禁止在存活实例间交换布局或缓存。
3. 发布组合只用于回退到原业务配置。它保留共享池二次分配异常和独立池使用率错误。调度器、缓存配置和 worker 序列化相关提交应整体合入或回退，禁止跨版本拼接。

已从 B 退出并以原发布组合 A 启动独立进程，完成同一套短请求和逐题评测，随后关闭。最终检查时，18953 端口已释放，8 张卡均没有残留占用。两个仓库的远端 main 和发布分支均与本次使用的快照一致，复核见 `logs/heads-final.log`。
