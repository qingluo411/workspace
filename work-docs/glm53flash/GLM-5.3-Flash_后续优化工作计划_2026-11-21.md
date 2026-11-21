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
