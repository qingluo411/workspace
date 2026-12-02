# GLM5.3 GDN metadata cache 与 per-group SlotMappingMode 优化

## 背景与用户价值

GLM5.3 是混合状态模型，推理过程中同时存在不同类型的 KV cache group，例如：

- Attention KV cache group；
- GDN/Mamba recurrent-state group；
- KPool/tail 等具有独立页表和布局的 group。

当前 speculative decode 的 metadata 构造路径存在两类可优化问题：

1. **GDN request-level static metadata 被重复准备和复制**

   `spec_sequence_masks`、`spec_query_start_loc`、`spec_token_indx` 等字段，在同一轮 metadata build、多个 GDN group 或连续 graph replay 中经常具有相同内容，但旧路径会重复 staging 和写入 graph buffers。

   这些 tensor 单个并不大，但位于 speculative decode 热路径，且会在多 group、capture/fallback、连续 decode 场景下重复发生，增加 host bookkeeping、CPU staging 和 device copy 成本。

2. **所有 KV group 默认沿用 attention 的 token slot mapping 语义**

   Attention group 需要把 token position 映射为 KV slot；但 GDN/Mamba group 使用 recurrent state/page/checkpoint 语义，并不需要 attention 的 token-to-KV-slot 映射。统一使用 attention mapping 会产生无意义的 slot metadata 和 buffer，也容易让不同 cache group 的布局契约表达错误。

本优化的用户价值是：

- 减少 speculative decode 中重复的 static metadata 准备和复制；
- 避免 Mamba/GDN group 构造不需要的 token KV slot mapping；
- 让多 KV group 的 metadata 和 buffer 语义与实际 cache 类型一致；
- 在不改变模型数值计算和 KV cache ABI 的前提下，降低 Python runner / metadata 层开销。

## 用户故事

作为 **使用 GLM5.3 speculative decode 和 CUDA graph 的 DLC 推理服务用户**，我希望 **GDN metadata 的静态部分能够在 graph buffer 和 request layout 不变时复用，并且每个 KV cache group 使用与自身类型匹配的 slot mapping mode**，以便 **减少 decode 热路径中的重复 metadata copy，避免 Mamba/GDN group 的无效 slot mapping，并提升多 group speculative decode 的稳定性和吞吐潜力**。

## 目标与非目标

### 目标

1. **缓存 GDN static metadata**

   对以下 request-level / graph-stable 字段进行按 builder 的安全复用：

   - `spec_sequence_masks`；
   - `spec_query_start_loc`；
   - `spec_token_indx`。

   static cache key 至少需要考虑：

   - graph buffer 的 `data_ptr`；
   - request 数量和 padding 布局；
   - token 数量；
   - mask/query layout 的实际内容。

2. **保持动态字段每步刷新**

   以下内容不能被 static cache 错误复用：

   - group-specific state page indices；
   - `num_accepted_tokens`；
   - 当前 step 的 recurrent/state metadata；
   - 每个 group 独立的 page identity。

3. **在外部 writer 前主动失效**

   `build()`、`build_for_cudagraph_capture()` 等路径可能直接写入 graph buffers。调用这些 writer 前应 invalidate 对应 builder 的 static cache，避免旧 key 与外部写入产生不一致。

4. **按 KV cache group 选择 slot mapping mode**

   - Attention group：`SlotMappingMode.TOKEN_TO_KV_SLOT`；
   - Mamba/GDN group：`SlotMappingMode.NONE`。

5. **slot mode 变化时重建 InputBatch**

   `InputBatch` 初始化条件需要同时考虑：

   - block sizes；
   - kernel block sizes；
   - max blocks；
   - per-group `slot_mapping_modes`。

6. **保持现有接口兼容**

   不改变 kernel ABI、runtime ABI、模型权重格式、KV cache block ID 语义和外部服务启动接口。

### 非目标

1. 不改变 GDN、Mamba、Attention 的数学计算公式。
2. 不改变模型输出、采样策略或 speculative acceptance 逻辑。
3. 不迁移 KDA checkpoint 物理目的页修复；该修复属于独立 bugfix。
4. 不迁移 group-owned KV block zeroing；该修复属于独立 bugfix。
5. 不迁移 MTP KPool 按 group 页表路由和 pool/tail role-scoped slot 发布；该修复属于独立 bugfix。
6. 不恢复已回退的四项数值修改：
   - BF16 last-K accumulation 括号；
   - FP32 router fast/rest 归约顺序；
   - W4A16 MoE combine 两段归约；
   - Indexer 固定 256-row slab。
7. 不加入诊断 dump、probe、额外同步开关或临时实验路径。
8. 不在本 issue 中承诺具体端到端吞吐百分比；需要单独 benchmark。

## 兼容性、性能、安全与迁移要求

### 兼容性

- 只对 DLC GDN/speculative metadata 和 `InputBatch` group slot mode 做修改。
- 不改变 vLLM 对外 API。
- 不改变 PyTorch DLC native operator schema。
- 不改变 Synapse、CLsim、kernel 或 RT ABI。
- 不允许把不同 group 的 state page buffer 通过 static cache 共享。
- 对不满足 uniform/prefix layout 的请求继续走原始 fallback builder。
- capture 和 fallback writer 必须能够主动清理 static cache。

### 性能

重点观察以下成本：

- metadata build 的 CPU 时间；
- CPU staging tensor 创建次数；
- host→device / device→device metadata copy 次数；
- graph capture 前后的 metadata preparation 时间；
- speculative decode 单步端到端延迟；
- 多 GDN group 下的扩展性；
- Mamba group 是否减少无效 slot buffer 和 slot mapping 工作。

当前已有 CPU 语义验证，但**还不能把它当成设备端性能结论**。需要在同一模型、同一 batch、同一 speculative 配置下比较：

- 优化前/后单步 metadata 时间；
- prefill、decode、FULL graph capture/replay 的端到端 latency；
- 多请求和不同 request layout 下的 graph cache hit/miss 比例。

### 安全与稳定性

- static cache key 必须包含实际内容或等价 layout identity，不能只用 request 数量。
- graph buffer 被重新分配、替换或外部写入后必须 invalidate。
- state page 和 accepted token count 必须每步刷新，不能从 static cache 复用。
- Mamba group 不应生成或消费 attention token slot mapping。
- 不允许通过环境变量绕过必要的 cache invalidation 或 group mode 检查。
- 如果发现未知 KV cache spec，优先 fail closed 或回退原始路径，不能静默套用 Attention mapping。

### 迁移要求

- 先在 CPU/AST 层确认 reference metadata 与优化 metadata 每个字段等价。
- 先验证单请求，再验证多请求、非均匀 query length、padding 和 graph capture/replay。
- 先完成 Python CPU contract，再进行真实 DLC graph/device 验证。
- 不重建 kernel，不修改 CLsim/Synapse/LLVM，不需要重新安装 native extension，除非后续发现接口或 C++ ABI 变化。
- 现有本地修改必须与该优化保持边界：GDN/slot 优化可独立提交，不能混入机器路径、版本生成文件或其他 bugfix。
- 当前代码曾以本地工作区形式存在，并已拆出独立优化 commit；后续迁移/回滚应使用 git commit，而不是依赖 `/tmp` 候选目录。

## 实现线索与依赖

### 主要代码位置

- `vllm_cl/worker/gdn_spec_metadata.py`
  - request plan 生成；
  - static cache key；
  - lazy staging；
  - static buffer upload；
  - invalidate helper。
- `vllm_cl/worker/dlc_model_runner.py`
  - `build()` / `build_for_cudagraph_capture()` 前的 static buffer invalidation；
  - per-group `SlotMappingMode` 选择；
  - `InputBatch` 重建条件和参数。
- `tests/test_gdn_spec_metadata.py`
  - reference metadata field-by-field 等价性；
  - static cache hit；
  - state/acceptance refresh；
  - capture/fallback invalidation。
- `tests/test_slot_modes.py`
  - Attention/Mamba group mode 选择；
  - mode-only change 触发 InputBatch 重建；
  - 不变 geometry/mode 时保持 batch。

### 依赖关系

```text
KVCacheSpec / group kind
        │
        ▼
DLCModelRunner.may_reinitialize_input_batch
        │
        ├── Attention → TOKEN_TO_KV_SLOT
        └── Mamba/GDN → NONE

DLCModelRunner metadata build
        │
        ├── invalidate before external build writer
        └── gdn_spec_metadata.try_build_spec_metadata
                │
                ├── static mask/query/token-index cache
                └── dynamic state pages/accepted counts refresh
```

### 已知验证边界

- GDN CPU metadata contract：20 项通过。
- Slot-mapping CPU contract：5 项通过。
- 当前没有真实 DLC device、FULL graph replay 或端到端性能 benchmark 结果。
- 当前优化 commit：`6617b628aba6dba2045ad7bea2a61f987d51c04b`。
- 该 commit 位于远端 concurrent MTP metadata 修复 `9fdc9484ad0ea134defdcbf3b33ccb944e2f6376` 之后。
- 后续应补充多请求非均匀 query、graph capture/replay 以及真实设备 latency 对比。
