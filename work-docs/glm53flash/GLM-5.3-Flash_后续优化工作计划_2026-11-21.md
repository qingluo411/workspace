# GLM-5.3-Flash 后续优化工作计划

日期：2026-11-21  
适用模型：GLM-5.3-Flash-Mix  
当前发布候选：MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3

## 1. 当前基线

### 1.1 已完成的阻断修复

- KPool slot-mapping host check 改为默认关闭，`DLC_KPOOL_SLOT_MAPPING_CHECK` 不再需要出现在发布配置中。
- async H2D worker 改为使用 caller/capture stream，使 O3 下 H2D 与 consumer kernel 同 stream 保序。
- MTP=2 + graph + prefix-cache + async + O3 已完成基础启动和请求 smoke。
- caller-stream 修复分支：`pytorch/fix/async-h2d-caller-stream`。
- event 方案已验证不适用当前 DLC graph capture，仅保留实验分支。

### 1.2 当前基线配置

```bash
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_COPY_ASYNC=O3
export DLC_MTP_DRAFTER_CUDAGRAPH=1
export DLC_MTP_PROPOSER_CUDAGRAPH=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export DLCCL_ORDERED_BF16_ALLREDUCE=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export VLLM_LOGGING_LEVEL=INFO
```

```bash
vllm serve /data/models/GLM-5.3-Flash-Mix \
  --served-model-name GLM-5.3-Flash-Mix \
  --language-model-only \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 8 \
  --block-size 256 \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --port 18005 \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kernel-config '{"enable_jit_warmup": false}'
```

### 1.3 当前尚未闭环的事项

- MTP + prefix-cache 的长上下文冷/热一致性仍有历史问题记录。
- MTP=2 + 更高并发、长上下文和 AIME 尚未做完整发布级验证。
- O3 与 O0 的性能差、caller-stream 修复的开销尚未量化。
- 部分仓库 build 目录已清理；修改 LLVM/CLsim/DLCSynapse/kernel/DLC_CL 后需要重新配置构建。

## 2. 工作项一：接入新增优化算子

### 2.1 输入

等待提供：

- 算子名称与用途；
- kernel 远端仓库/分支/commit；
- pytorch 适配仓库/分支/commit；
- 对应 issue 文档（ABI、布局、dtype、shape、边界条件、精度要求）；
- vLLM/vllm-cl 是否需要调用侧接入。

### 2.2 接入流程

1. 从远端拉取 kernel/pytorch 分支，检查 diff 和依赖分支。
2. 合并/移植到当前发布分支：
   - `DLC_Custom_Kernel release-glm53flash-3`；
   - `pytorch fix/async-h2d-caller-stream` 或后续发布分支。
3. 编译 AOT kernel 库和 pytorch DLC 适配层。
4. 先做算子级验证：shape/dtype/stride/offset/边界/NaN/精度对比。
5. 再接入模型路径，跑 eager/graph、prefix-cache、MTP 基础场景。
6. 做性能 before/after：kernel cycle、端到端 TTFT/decode、内存占用。

### 2.3 验收标准

- 算子级数值误差满足 issue 要求；
- 不改变现有 graph capture/replay 正确性；
- 与现有 KPool/KDA/MLA/MoE 路径无布局冲突；
- 至少覆盖 8/64-token 基础请求、单请求和 8 并发；
- 提交 kernel、pytorch、vllm-cl 的必要 commit，并记录回滚点。

## 3. 工作项二：发布级性能测试与瓶颈定位

### 3.1 无 profile 基线

目标：先得到不受 profiler 干扰的发布级性能数据。

测试维度：

- 单请求短 prompt、8/64-token；
- 4K/16K/32K/64K 长上下文；
- 并发 1/2/8/16/32/64；
- prefill、decode、prefix-cache cold/hot；
- MTP=2 与 no-MTP 对照；
- 记录 TTFT、TPOT、decode tok/s、总吞吐、显存/KV 容量。

输出：

- 一份无 profile 性能表；
- 每个场景的请求配置、随机种子、输出 token 数和完成时间；
- 与旧发布基线的相对变化。

### 3.2 Host profile

目标：分析 Python/C++/runtime 侧调度、H2D、allocator、graph replay、同步等待。

要求：

- 保存原始 profiler 文件；
- 区分 prefill/decode、MTP target verify、drafter proposer、sampler/rejection；
- 统计每个阶段的 host 时间、设备等待、copy 次数和 graph replay 次数。

### 3.3 Kernel log

使用 Synapse kernel log + 现有解析工具：

- 统计各 kernel 次数、总 cycles、cycles 占比、平均 cycles；
- 按 forward round 拆分 prefill/decode/draft step；
- 标记 `reshape-offset`、transpose、contiguous、staging、copy 类 kernel；
- 建立“Python/C++ 调用点 -> kernel 名称/形状/布局 -> cycles”的映射表。

### 3.4 验收标准

- 能明确指出前 10 个耗时 kernel 和对应调用路径；
- 能把总时间拆成 prefill、target verify、MTP drafter、sampler、通信、H2D/拷贝、graph replay；
- 后续每项优化都有对应的瓶颈证据和量化收益。

## 4. 工作项三：提高 MTP 比

### 4.1 测试配置

在固定发布基线之上测试：

```text
num_speculative_tokens = 2 / 3 / 5
```

组合至少覆盖：

- eager、graph；
- prefix-cache cold/hot；
- 单请求、8 并发；
- 短 prompt、4K、长上下文；
- 有/无 ordered allreduce 的性能对照。

### 4.2 指标

- MTP acceptance rate，按 draft position 分别统计；
- 每轮 draft/verify 的接受 token 数；
- target verify 时间；
- drafter forward 时间；
- rejection sampling/sampler 时间；
- 端到端 TTFT/TPOT/tok/s；
- 输出正确性和冷/热一致性。

### 4.3 验收标准

- `num_spec=3/5` 能稳定启动并保持正确输出；
- 明确接受率随 num_spec 的变化曲线；
- 明确“接受率收益”是否被 verify/drafter 开销抵消；
- 给出默认发布值建议（若 2 仍最优，则维持 2）。

## 5. 工作项四：性能优化

### 5.1 MTP 模型执行路径

背景：开启 MTP 后端到端时延增加明显，怀疑 target verify + drafter + sampler/rejection 路径存在额外开销。

排查方向：

1. target verify 是否重复执行了不必要的 metadata build 或 H2D；
2. MTP drafter 是否产生额外 graph bucket、padding 或同步；
3. proposal/rejection sampling 的 kernel 次数和 host 等待；
4. MTP sample hidden state、logits、token indices 的拷贝和 staging；
5. prefix-cache/KDA checkpoint 与 MTP 组合下是否引入额外 prefill 或 state copy；
6. graph replay cache 是否命中，是否出现额外 kernel queue 下发。

验收：

- 给出 MTP 开启前后逐阶段 latency 对比；
- 每项优化都要有 kernel cycles 或 host profile 证据；
- 不以牺牲正确性或 graph 稳定性换性能。

### 5.2 减少模型路径中的形状转换/reshape-offset

已知现象：kernel log 中 `reshape-offset` 及类似 staging/transpose kernel 数量较多。

排查方法：

1. 在 kernel-log 中筛选：
   - `reshape` / `offset` / `transpose` / `contiguous` / `staging`；
   - layout pack/unpack、H2D staging、copy-back；
2. 按 shape/stride/offset 聚类，确认是合理的非连续布局适配，还是可以避免的临时 tensor；
3. 将 kernel 追溯到 Python/C++ 调用点：
   - vLLM/vllm-cl 模型层；
   - pytorch DLC copy/launcher；
   - kernel 内部 layout 选择；
4. 优先消除：
   - 每次 forward 重复的 `.contiguous()` / `.reshape()` / `.view()` 物化；
   - 不必要的 column-major/row-major 转换；
   - 为小 metadata 单独创建的临时 tensor；
   - 可在 graph capture 外完成的布局转换。

验收：

- 输出一份 reshape/staging kernel 清单和调用点映射；
- 统计优化前后 kernel 次数、cycles 和 HBM 访问量；
- 端到端 decode latency 至少有一项明确改善；
- 不引入新的 capture 竞态或数值差异。

## 6. 推荐执行顺序

1. **P0**：接入新算子并完成算子级/模型级验证。
2. **P1**：跑无 profile 发布性能基线，建立 host profile + kernel-log 瓶颈表。
3. **P2**：测试 num_spec=3/5 接受率和端到端收益，确定发布默认值。
4. **P3**：优先优化 MTP target verify/drafter/rejection 路径。
5. **P4**：定位并减少 reshape/staging 转换，结合 kernel-log 逐项验证。
6. **P5**：综合优化后重新跑 AIME、长上下文、并发和发布性能表。

## 7. 测试与产物规范

- 每个工作项必须保存：
  - 启动命令和环境变量；
  - 服务日志；
  - 请求配置和原始响应；
  - 性能/profile/kernel-log 原始文件；
  - 结论和回滚 commit。
- 所有性能结论必须标注：
  - 是否使用 profile；
  - num_spec、并发、上下文长度；
  - prefix-cache cold/hot；
  - 是否使用 ordered allreduce；
  - 设备和驱动版本。
- 不以单次结果作为最终结论；概率性启动问题至少多轮复位验证。

## 8. 风险与依赖

- async H2D event 跨 capture 依赖当前不可用，不能回收 event 实验分支作为发布路径。
- KDA/Mamba prefix-cache 长上下文冷/热一致性仍是独立缺口。
- 修改 DLC_Custom_Kernel/pytorch/vllm-cl 后必须同步更新安装库和 wheel；镜像清理后需重建对应 build 目录。
- 高 num_spec、长上下文和 64 并发组合可能受 KV 容量和 graph bucket padding 限制。
- ordered allreduce 与性能优先通信模式之间需要单独做正确性和性能权衡。

## 9. 本期最终目标

形成一套可发布配置：

- 新算子已接入并验证；
- 发布级无 profile 性能表完整；
- MTP 默认值有接受率和端到端数据支撑；
- MTP 路径和 reshape/staging 至少完成一轮可量化优化；
- 长上下文、并发和 AIME 结果满足发布要求。

## 10. 2026-11-22 代表性负载优化计划

### 10.1 代表性负载

为控制 profile 成本，从 Prefix-Repetition 发布矩阵中选择两个 C1 负载作为本轮优化对象：

| 负载 | Prefix | Suffix | 总输入 | Output | 请求/并发 | 目标 |
|---|---:|---:|---:|---:|---:|---|
| A：冷 prefill | 0 | 64K | 64K | 32 | 1 / C1 | 定位长上下文冷 prefill 主耗时 |
| B：热 prefix | 57.6K（90%） | 6.4K | 64K | 32 | 1 / C1 | 定位 prefix-cache 命中后的剩余工作 |

共同口径：

- `MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3`；
- output 从 512 降到 32，减少 decode/MTP/sampler 对 profile 的干扰；
- A 先清空 prefix cache；B 先用相同 seed、`prefix_len=57600, suffix_len=1` 预热；
- kernel-log 与 host profile 分开运行，避免同时开启两套观测工具互相影响。

### 10.2 目标一：kernel-log 与 host profile

对 A/B 分别执行：

1. Synapse kernel log：
   - 保存原始 ANSI kernel log；
   - 解析 kernel 次数、cycles、平均 cycles、cycles 占比；
   - 输出 top 20 kernel 及调用路径；
   - 单独统计 reshape/offset/transpose/contiguous/staging/copy 类 kernel。
2. Host profile：
   - 保存原始 PyTorch profiler trace；
   - 拆分 prefill、decode、MTP target verify、drafter、sampler/rejection；
   - 统计 H2D/D2H、allocator、graph replay、同步等待和 Python/C++ host 热点。

### 10.3 目标二：执行优化

根据 profile 证据执行优化，重点包括：

- 算子侧：选出长上下文 prefill、KPool/indexer、sparse attention、KDA 等主要热点，给算子同事提交自包含 issue；
- Host 侧：重点减少模型执行路径中的形状转换和 staging：
  - 定位 kernel-log 中 `reshape-offset` 等 copy/staging kernel 的 Python/C++ 调用点；
  - 检查自研 kernel launch 对输入 tensor 的强制连续化/转形状拷贝；
  - 优先消除可避免的 `.contiguous()`、`.reshape()`、`.view()` 物化和 layout pack/unpack；
  - 目标是让相邻计算算子的输出可以直接作为下一个算子的输入，形成无额外转换的数据流。

### 10.4 目标三：更高 MTP

在代表性负载或更短的 decode 负载上测试：

- `num_speculative_tokens = 3 / 5`；
- acceptance rate、per-position acceptance、acceptance length；
- target verify、drafter、sampler/rejection 与 TPOT；
- 与 `num_spec=2` 对比，判断接受率收益是否覆盖额外 verify 成本。

### 10.5 本轮交付物

- A/B kernel-log 与 host profile 原始文件；
- top 算子/host 操作分析文档；
- 形状转换与 staging 调用点清单；
- 优化方案、实际代码改动和 before/after 数据；
- 需要算子同事处理的 issue 文档；
- `num_spec=3/5` 接受率与性能对照。

### 10.6 执行进展（2026-11-22）

- A/B 的 kernel-log 与 host profile 已完成并归档。
- Host 侧完成第一轮优化：KDA checkpoint metadata 与 GDN prefill metadata 按 step
  共享，checkpoint valid 索引预计算，staging 改用整数 `index_select`。
- Host 侧完成第二轮优化：KPool speculative 映射在同一 step 内跨层缓存，避免重复
  `pool_slot_mapping` / `tail_block_table` D2H。
- Host 侧完成第三轮优化：KPool replay 的精确 `query_start_loc/seq_lens` D2H 改为
  仅在发生 rejection 回滚时惰性读取。
- Host 侧完成第四轮优化：纯 prefill step 直接跳过 KPool speculative transaction，
  消除 prefill 阶段 snapshot/mapping D2H 和 accepted-token `.tolist()`。
- A 冷 64K TTFT：`190.47 s -> 184.32 s`；B 90% 命中 TTFT：
  `22.53 s -> 20.96 s`；B TPOT：`80.04 ms -> 64.81 ms`。
- B host trace 中 `index/item/nonzero` 累计时间分别下降约
  `97.7% / 98.8% / 99.9%`。
- 已生成 KPool P0 与 KDA chunk prefill P1 算子 issue。
- `num_spec=2/3/5` 单请求接受率分别为 `71.43% / 69.48% / 54.20%`，
  接受长度 `2.43 / 3.08 / 3.71`；更高 spec 的并发与长上下文仍需验证。
- 8 并发补充：`num_spec=2/3/5` 接受率为
  `70.97% / 58.49% / 40.77%`，wall time 为 `21.97 / 21.33 / 29.27 s`；
  暂维持默认 2，3 作为候选，5 不适合高并发默认发布。

### 10.7 初版优先级（2026-11-23，已被 10.8 替代）

以下内容保留为初版决策记录；当前生效顺序以 10.8 为准。

**P0-1 已完成：prefill 跳过 KPool speculative transaction**

- 纯 prefill step 不进入 KPool snapshot/replay；
- 消除 prefill 阶段 mapping D2H、snapshot 和 accepted-token `.tolist()`；
- B 90% 命中 TTFT 已从 `21.66 s` 降到 `20.96 s`。

**P0-2：prefill metadata persistent buffer 与 H2D 合并**

- KDA checkpoint offsets/request rows/cols/valid indices；
- GDN FLA chunk indices/offsets；
- 目标：persistent pinned/device buffer 原地刷新，减少每 step alloc 和多次 H2D；
- 仅在真正需要 checkpoint 的 prefill step 生成。

**P1-1：消除 rejection replay 的精确 D2H**

- KPool replay 的 `query_start_loc` 尽量使用 scheduler/runner CPU authoritative 值；
- `seq_lens` 需要区分 async spec 的 GPU-authoritative 语义；
- 如无法安全使用 CPU 值，则评估 device-side replay。

**P1-2：小 metadata 的 copy/reshape-offset 合批**

- 处理 decode 中约 8.9% 的 `reshape_offset*`；
- 主要 shape：`[7] INT32`、`[1] INT32/BOOL`、`[3] INT64`；
- 目标：step 级 metadata 持久、contiguous、offset=0；
- 评估小 tensor copy fast path，避免通用 strided-copy launch。

**P2-1：KPool snapshot/replay device 化**

- 将 host page 循环和逐页 clone 改为 device-side rollback workspace；
- 保持 speculative 事务语义和低开销 snapshot。

**P2-2：算子 issue 跟进**

- KPool P0：长上下文 `select_topk`；
- KDA chunk P1：chunk recurrence/checkpoint 写回优化；
- 算子落地后重新跑 64K 冷/热与 128K。

**P2-3：高 MTP 长上下文与高并发验收**

- `num_spec=3/5` 在 64K/128K、C8/C16、prefix cold/hot 下复测；
- 当前默认仍保持 2，3 作为候选，5 不用于高并发默认配置。

**流程要求**

- 每轮优化后重跑 A/B kernel-log 与 host profile；
- 原始 ANSI、`*_kernels.txt`、host trace 原始文件全部保留；
- 论文式结论必须附 before/after 的 TTFT/TPOT/E2E 和 host op 对照。

**2026-11-23 复采状态**

- A/B kernel-log 与 host profile 已重新采集并保留原始文件；
- 新目录：`log/klog_ab_after_20261123/`、`log/host_profile_ab_after_20261123/`；
- 新发现问题：A/B trace 中 `argmax/to/copy_` 仍有大额 device wait，
  下一次需采集带栈 trace 精确定位 rejection sampler 或 accepted-token 更新路径。

### 10.8 当前生效执行计划（2026-11-23 调整）

复采结果改变了 host 优化排序。原先 P0-2 的 prefill metadata persistent H2D 不再是
第一优先级；新的第一优先级是清理 `argmax/to/copy_` 的长等待链。

本轮执行边界：从 **P0-A** 开始，按顺序推进到 **P2-A KPool snapshot/replay
device 化**。算子 issue 跟进和高 MTP 长上下文/高并发验收与主线并行，不阻塞
P2-A；只有 P2-A 完成并通过回归后，本轮 host 优化主线才结束。

当前执行状态：

| 优先级 | 工作项 | 状态 |
|---|---|---|
| P0-1 | prefill 跳过 KPool speculative transaction | **已完成** |
| P0-A | 定位并消除 accepted-token/rejection 的 `argmax/copy_` 同步链 | **已完成** |
| P0-B | 合并 KPool rejection replay 与 accepted-count 同步 | **已完成** |
| P1-A | prefill metadata persistent buffer + H2D 合并 | **已完成可安全合并部分** |
| P1-B | 小 metadata copy/reshape-offset 合批 | **部分完成：H2D 合批完成，通用 reshape-offset 待续** |
| P2-A | KPool snapshot/replay device 化 | **本轮主线完成** |
| P2-B | KPool/KDA 算子 issue 跟进 | 并行，等待算子同事 |
| P2-C | 高 MTP 长上下文/高并发验收 | 并行，延后启动 |

执行原则：

- 每项优化先复现或采样，再改代码；不在没有调用点证据时做猜测性重构。
- 先保证语义、输出和 graph capture/replay 不变，再看性能；性能结论必须带
  before/after 数据和原始 trace/kernel-log。
- 每个阶段完成后至少跑一次 B 90% 命中负载；涉及 prefill metadata 或 replay 的
  改动还要跑 A 冷 64K。
- P0-A/P0-B 中必须回 host 的值统一走“批量、一次、延后”路径；能在 device 上完成
  的 accepted-count 和 replay 判断不再逐请求同步。
- P2-A 完成后，host 侧不再保留逐页 snapshot/clone 和 page 级 Python 循环。

#### P0-A：定位并消除 accepted-token/rejection 的长同步链

证据：

- A trace 中 `aten::argmax` 累计 167.12 s、`copy_/to` 约 175 s；
- B trace 中 `argmax` 累计 20.51 s、`copy_/to` 约 22 s；
- 这些是 inclusive 时间并包含 device wait，但 B 的 `argmax` 已接近整个 E2E 24 s；
- A 中单次最长 `argmax` 约 11.90 s；B 中有 12.00 s 和 7.68 s 两次长等待。

执行步骤：

1. 用无 profiler 的发布配置启动服务，在 B 热 prefix 负载运行时对
   `VLLM::Worker_TP0` 做 py-spy 采样，保存 SVG 和文本栈。
2. 逐一确认以下调用点是否承担同步等待：
   - `vllm-cl/vllm_cl/patch/patch_rejection_sampler.py` 中
     `target_logits.argmax()` 与 `score.argmax().item()`；
   - `vllm-cl/vllm_cl/worker/dlc_model_runner.py` 中
     `_update_states_after_model_execute()` 的 accepted-token `argmax(-1)`、
     `.cpu()` 和逐请求 Python 循环；
   - `vllm-cl/vllm_cl/kpool_speculative.py` 中 `finish()` 的 `valid.tolist()`。
3. 按“复用同一步 accepted-count、一次批量 D2H、非 rejection 分支不等待”的原则
   做最小改动；不改 rejection 采样语义，不引入新的 capture 不安全调用。
4. 跑 B 90% 命中、短请求 smoke 和一次 MTP=2 graph 回归，确认输出一致。

验收标准：

- py-spy 能明确指出长等待落在哪个 Python/C++ 调用栈；
- B 的 `aten::argmax` 累计时间和长尾单次等待明显下降；
- B TTFT/E2E 不退化，输出与改动前一致；
- 每个 speculative step 的 accepted-count D2H 不超过一次。

#### P0-B：合并 KPool rejection replay 与 accepted-count 同步

- 原 P1-1 提升并与 P0-A 合并；
- 统一 `valid.tolist()`、`_requires_rollback()` / `_replay_plan()` 的
  `query_start_loc/seq_lens` D2H 和 `_update_states_after_model_execute()` 的
  accepted-count 同步；
- 全接受时不触发任何 accepted-count/replay D2H；发生 rejection 时最多一次批量
  D2H，且复用 scheduler/runner 已存在的 CPU authoritative 值；
- 验收：B 全接受路径 D2H 次数为 0；强制 rejection 路径语义正确、回滚后输出
  与未优化版本一致。

#### P1-A：prefill metadata persistent buffer 与 H2D 合并

- 原 P0-2 下调，但在 P0-B 后执行；
- 覆盖 KDA checkpoint offsets/request rows/cols/valid indices 和 GDN FLA chunk
  indices/offsets；
- 使用 step 级 persistent pinned/device buffer 原地刷新，减少每 step 分配和多次
  H2D；仅在真正需要 checkpoint 的 prefill step 生成；
- 验收：A/B prefill 的 metadata H2D 次数下降，64K TTFT 改善或至少不回退，
  prefix-cache 冷热输出一致。

#### P1-B：小 metadata copy/reshape-offset 合批

- 处理 decode 中约 8.9% 的 `reshape_offset*`，主要 shape 为
  `[7] INT32`、`[1] INT32/BOOL`、`[3] INT64`；
- 以 step 级 persistent contiguous、offset=0 buffer 为主线，减少通用 strided-copy
  和逐项 launch；
- 验收：相关 kernel 次数/cycles 下降，decode TPOT 有可量化改善，graph replay
  不出现新的 capture 竞态。

#### P2-A：KPool snapshot/replay device 化（本轮终点）

- 将 host page 循环、逐页 clone 和 page 级回滚计划迁移为 device-side rollback
  workspace；
- 保持现有 speculative 事务语义：snapshot 低开销、rejection 时可精确恢复、
  全接受时无额外 D2H；
- 评估并复用 graph capture 内的持久 buffer；必要时提供 host fallback，但发布
  路径默认走 device 化实现；
- 验收：B 90% 命中与 A 冷 64K 回归通过，强制 rejection 用例正确，host 侧
  snapshot/replay 不再出现 page 级 Python 循环，P0/P1 收益不回退。

#### 并行项

- **P2-B 算子 issue 跟进**：KPool 长上下文 `select_topk` 与 KDA chunk prefill
  等待算子同事落地；算子版本可用后再跑 64K 冷/热与 128K。
- **P2-C 高 MTP 验收**：`num_spec=3/5` 在 64K/128K、C8/C16、prefix cold/hot
  下复测；当前默认仍保持 2，3 作为候选，5 不用于高并发默认配置。

### 10.9 2026-11-23 执行结果

本轮从 P0-A 推进到 P2-A，已完成代码、单测和真实模型回归。

**P0-A：argmax 同步链定位与纯 prefill fast path**

- 对无 profiler 发布服务采样 `VLLM::Worker_TP0`，共 32,999 个栈样本；
- 4,523 个样本（13.7%）落在
  `_update_states_after_model_execute()` 的 `argmax(-1)` 行；
- 同轮采样中 `finish_kpool_speculative_v1()` 未形成主要等待栈；
- 纯 prefill step 不再执行 accepted-token `argmax(-1)` 和后续 `.cpu()`，
  直接设置 accepted=1 后执行 mamba postprocess；
- 中间 prefill chunk 不再执行 `_copy_valid_sampled_token_count()` 的 accepted-count
  D2H；仅 prefill 结束、即将进入 decode 的 chunk 保留一次。

**P0-B：accepted-count 复用**

- `finish_kpool_speculative_v1()` 现在返回已计算好的 accepted list；
- `_update_states_after_model_execute()` 直接复用该 list，避免同一步再次做
  argmax + `.cpu()`；
- 修正 `_ensure_cpu_metadata()` 的依赖拆分：rollback 判断只要求
  `query_start_loc`，replay plan 才要求 `seq_lens`。

**P1-A/P1-B：metadata H2D 合批**

- `MambaPrefillCheckpointBuilder` 将 request rows、checkpoint cols、valid indices
  三次 int64 H2D 合并为一次；
- GDN FLA 的 chunk indices 与 chunk offsets 两次 H2D 合并为一次；
- 通用小 tensor 的 `custom_reshape_offset*` 仍存在。由于当前 prefill/decode
  主要受 device 计算支配，未继续做高风险 launcher 层改动。

**P1-B 追加定位（2026-11-23）**

- 使用 `with_stack=true` 的 PyTorch profiler 抓到 decode 最大 host copy 来源：
  `gdn_attn.py` 的 `mamba_get_block_table_tensor()`；
- 单次 64/32 请求中该路径约 4,930 次 `aten::copy_`、2,720 次 `aten::to`；
- 尝试在 step 级缓存 gather 结果：naive cache 会造成相同 greedy 请求输出分叉；
- 加入源 tensor 引用保持和 drafter 返回前清空后，输出恢复一致；
- 但安全版本在 MTP 64/256 上没有可证明收益（TPOT `54.79 ms` vs 基线
  `54.01 ms`），因此最终撤掉该缓存，避免无收益的复杂度；
- 又尝试 runner 端每个 KV group 只 precompute 一次、通过 `cm` 局部属性传给
  GDN builder 的无缓存方案；no-MTP 相同请求三次一致，但 MTP 64/256 TPOT
  `54.39 ms`，仍无收益，最终也撤回；
- P1-B 保持“已完成 metadata H2D 合批，通用 reshape-offset 待后续有更强证据再改”。

**P2-A：KPool snapshot/restore 批量化**

- `KPoolSpeculativeStep` 不再对每个 pool slot / tail page 做 Python clone；
- pool 使用 `pool_cache.reshape(-1, D)` 的 `index_select` 一次快照多个 slot；
- tail 使用 `tail_cache.index_select` 一次快照多个 page；
- 回滚使用 `index_copy_` 批量恢复，仍保持原有事务语义；
- 新增单测覆盖 `record -> mutate -> _restore_snapshots`。

**验证结果**

- `test_glm5_kpool_speculative_transaction.py`、
  `test_mamba_state_copy_native.py`、`test_kpool_worker_slots.py`：
  **19 passed**；
- 64/32 decode smoke：成功，接受率 76.92%，TPOT `52.34 ms`；
- 64/256 decode：成功，接受率 67.43%，TPOT `54.01 ms`；
- no-MTP 64/32 smoke：成功，TTFT `434.88 ms`，TPOT `50.87 ms`；
- 16K 冷 prefill：TTFT `38.55 s`，与改造前 `38.96 s` 持平略优；
- B 90% 命中：TTFT `21.07 s`、TPOT `62.28 ms`、E2E `23.00 s`；
- 服务日志无 ERROR/Traceback/synError。

**结论**

P0-A 的 `argmax` 等待本质上是 device 完成点，不是额外 host 计算；移除后总时间
只小幅变化，说明长 prefill 仍由 device 计算支配。当前收益主要来自减少同步点、
减少 H2D/D2H 次数和 KPool rollback 的批量 device 操作；后续更大收益仍需依赖
KPool/KDA 算子优化。

### 10.10 2026-11-23 后续优化计划

基于最新 A/B kernel-log 与 host profile，下一阶段按以下顺序推进：

| 优先级 | 工作项 | 目标 |
|---|---|---|
| P0-A | 剩余 `to/copy_` 长事件归因 | 用 `with_stack=true` 定位 A/B 中 >1 s 的 prefill 边界拷贝/同步 |
| P0-B | 清理确认可消除的 prefill 同步 | 对调用栈已证明的 D2H/H2D/copy 做异步化、延后、合并或 device 化 |
| P1-A | KPool/KDA 算子优化落地 | 接入算子分支，优先改善 A/B prefill 的 KPool 与 KDA chunk 热点 |
| P1-B | decode 通信与 MoE/mhc 路径 | 评估 allreduce 分组/融合、MoE decode、mhc_pre 的优化空间 |
| P1-C | `reshape_offset*` 收敛 | 只基于带栈证据处理小 metadata 布局，不再做无收益 block-table cache |
| P2-A | 高 MTP/长上下文/高并发验收 | 复测 `num_spec=2/3/5`、64K/128K、C8/16/32/64、prefix cold/hot |
| P2-B | 发布回归 | AIME26、MTP+prefix-cache、graph/eager、冷热一致性 |

执行原则：

- 先拿调用栈，再做 host 改动；不再在没有证据时增加 metadata cache。
- 已撤回的 block-table step cache 和 runner precompute 不重新引入。
- 每项设备侧优化必须带 kernel cycles，host 侧优化必须带 trace 前后对照。
- 算子版本可用后优先于 host 微优化推进。

2026-11-23 晚补充：MTP=2 与 no-MTP 的 host profile / kernel-log 已完成对照，
新的优先级合并结果见
`work-docs/glm53flash/GLM-5.3-Flash_2026-11-23工作总结与后续优化计划.md`。

### 10.11 缓存容量专项（2026-11-23 新增）

问题：KV cache 只能覆盖约 160K 单请求（1430 blocks、161,013 tokens），长上下文容量不足。

已定位：KDA state pool 按全局 `num_blocks=1430` 分配，34 层约占 **25.13 GiB**，
占 29.93 GiB KV 预算约 **85%**；sparse MLA 仅约 3.84 GiB。KPool pool/tail 合计约
0.54 GiB，不是主因。

后续工作：

| 优先级 | 工作项 | 目标 |
|---|---|---|
| C0 | 启动日志输出 cache 分类预算 | 明确 KDA/KPool/MLA 各占多少 bytes、blocks、比例 |
| C1 | KDA state pool 与 token block 数解耦 | 用 Mamba 小池或 physical slot 映射，KDA 目标 64–128 blocks/层 |
| C2 | 缓存预算改为固定 KDA reservation + 可变 token cache | KDA 不再随 token block 数线性膨胀 |
| C3 | 短期 BF16 验证 | 修正 GLM5 KDA dtype override，评估 recurrent BF16 的容量和精度 |
| C4 | 长上下文验收 | 160K/512K/1M，C1/C8，prefix cold/hot，AIME |

2026-11-23 进展：C0/C1/C2 已完成两阶段解耦。第一阶段把 KDA state pool 独立，
160K/N=4 下 KDA 从 `13.50 GiB` 降到 `2.25 GiB`；第二阶段把 sparse MLA、
KPool pool、KPool tail 也从共享 token block pool 中解耦，每个 group 独立
`BlockPool`/block 数。最终在 `N=820`、`gpu_memory_utilization=0.95`、
`max_num_seqs=1` 下 1M 服务启动成功：

```text
group_blocks=[4096, 4096, 2, 896, ...]
total KV = 29.25 GiB
GPU KV cache size = 1,048,576 tokens
```

短请求 1.09 s；32K cold/hot TTFT 约 `79.77 s` / `1.109 s`；random 1K
TPOT 51.12 ms、acceptance 74.04%；按 target step 折算仅比 160K 慢约 3%。
输出吞吐差异主要来自 acceptance length，不再是 100% 的重复前缀假象。
C3（BF16）和 C4（完整 1M/C8/AIME）尚未执行。

详细分析见
`work-docs/glm53flash/GLM-5.3-Flash_缓存容量问题研究_2026-11-23.md`。
