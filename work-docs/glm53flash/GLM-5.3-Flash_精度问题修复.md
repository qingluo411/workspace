# GLM5.3-Flash 精度 Bug 修复说明

## 一、KDA checkpoint 写回错误：staging 行号被当成物理页号

### 背景

GLM5 的 KDA prefill checkpoint 会先把 checkpoint 状态写入临时 staging buffer，再把有效 staging 行写回 `conv_state` 和 `recurrent_state`。

这里有两个不同的坐标系：

- `valid_indices`：staging buffer 中的**行号**；
- `checkpoint_indices` / `state_indices`：KV/state cache 中的**物理 block/page ID**。

两者数值可能完全不同，不能直接混用。

### 复现环境

- vLLM：`release-glm53flash`
- Bugfix commit：`169b91900c3b95bd878458b34c12d9ee8d104c46`
- 相关文件：`vllm/models/glm5next/common/kda.py`
- 场景：GLM5 KDA checkpoint prefill、prefix-cache/state checkpoint 写回

### 复现步骤

1. 假设 staging 有三行，对应真实物理页 `[7, 13, 29]`。
2. 本次只有 staging 行 `[0, 2]` 有效。
3. 旧逻辑把 `[0, 2]` 直接作为 `index_copy_` / `scatter_states` 的目的位置。
4. 状态会被写入物理页 `0` 和 `2`，而不是物理页 `7` 和 `29`。

### 期望结果

staging 行 `i` 应写入 `checkpoint_indices[i]` 指定的真实物理页；无效、负数或 `NULL_BLOCK_ID` 目的页不应写入。

### 实际结果

旧代码在特定 checkpoint 布局下把 staging ordinal 当成物理 page ID，导致 state 写入错误页。后续 KDA 读取错误 state 时，可能出现跨请求污染、错误 prefix 状态或数值异常。

### 影响范围与严重等级

- 严重等级：**High，正确性问题**。
- 影响范围：KDA checkpoint prefill、带 prefix cache/state checkpoint 的路径。
- 普通无 checkpoint 的 decode 路径不一定触发。

### 修复点

- 保留 `checkpoint_valid_indices` 作为 staging 行号。
- 新增 `checkpoint_dest_indices = checkpoint_indices.index_select(0, checkpoint_valid_indices)`。
- 在设备侧过滤 `dest <= 0` 的无效页。
- `conv_state.index_copy_` 和 `scatter_states` 均改用 `checkpoint_dest_indices`。
- 不调用 `.item()` 或 Python `bool()`，避免每层 host sync。

关键源码位置：`kda.py` checkpoint 初始化、conv state 写回和 recurrent state 写回处。

### 日志、堆栈或最小复现

- 静态最小例子：`staging rows=[0,2]`、`physical pages=[7,13,29]`，正确目标应为 `[7,29]`。
- 回归测试：`tests/test_kda_checkpoint_destinations.py`。
- 合入前源码负对照能够检测到旧的错误目的页行为。

---

## 二、KV block 清零丢失 group owner：相同 block ID 被清错 cache pool

### 背景

多 KV cache group 使用独立 `BlockPool` 时，每个 group 的 block ID 都从 `0` 开始编号。因此：

```text
group 0, block 6
和
group 1, block 6
```

是两个不同的物理页。

旧的 scheduler wire 只有 `list[int]`，传递 block ID 时丢失了 group owner。

### 复现环境

- vLLM：`release-glm53flash`
- vllm-dlc：`release-glm53flash`
- Bugfix commits：
  - vLLM：`169b91900c3b95bd878458b34c12d9ee8d104c46`
  - vllm-dlc：`be32f20954afee7e8a34f834f8a269a066f94721`
- 相关层：KVCacheManager → SchedulerOutput → Scheduler → DLCModelRunner → `KVBlockZeroer`

### 复现步骤

1. group 0 和 group 1 各自分配 block `6`。
2. scheduler 产生需要清零的 block 列表 `[6]`。
3. worker 无法知道这个 `6` 属于哪个 group。
4. 旧实现只能广播、猜 owner，或把 `6` 写入错误的 cache table。
5. 错误页中的旧 NaN/旧请求数据可能继续被 attention 或 state-space 路径读取。

### 期望结果

清零消息必须保留 owner：

```text
[(group_id, block_id), ...]
```

每个 pair 只能作用于对应 group 的 segment tables。

### 实际结果

旧 flat wire 丢失 group 信息。在独立 BlockPool 场景中，可能发生：

- 清零错误 group 的同号 block；
- 另一 group 的 stale data/NaN 未清除；
- 不同 cache group 之间出现数据污染。

### 影响范围与严重等级

- 严重等级：**High，cache 正确性和稳定性问题**。
- 影响范围：多 KV group、独立 BlockPool、KPool/Mamba/attention 混合 cache 场景。
- 单一共享 BlockPool 仍保留 flat 兼容路径。

### 修复点

- `KVCacheManager` 新增按 group drain 和 range 查询。
- `SchedulerOutput` 增加 `new_block_ids_to_zero_by_group`，并禁止 flat/group 两种 wire 同时出现。
- Scheduler 只 drain 一次，并按布局选择一种 wire。
- async-KV skip 集合按 gid 隔离。
- DLC zeroer 为每个 owner 建立独立 segment table 和 pinned staging buffer。
- 所有 pair 先完成格式、owner、范围校验，再进行任何 device write。
- 共享 BlockPool 保留明确的 flat broadcast；独立 Pool 拒绝 flat wire。
- Mamba、KPool tail 等已知但不注册为 attention zero owner 的 group 显式 skip并计数；未知 owner 报错。

关键源码位置：

- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm_cl/patch/patch_kv_block_zeroer.py`
- `vllm_cl/worker/dlc_model_runner.py`
- `vllm_cl/worker/dlc_worker.py`

### 日志、堆栈或最小复现

- 静态最小例子：group 0 和 group 1 同时出现 block `6`，消息必须是 `[(0,6),(1,6)]`，不能压扁为 `[6,6]`。
- 回归测试：`tests/test_group_owned_zeroing.py`、`tests/test_structural_runner_contracts.py`。
- 覆盖了 owner 隔离、共享 pool 兼容、错误 pair 不产生部分写入、padded physical stride 和 per-owner staging。

---

## 三、MTP KPool 错用 token group 页表：长请求时 pool 写入被跳过

### 背景

GLM5 MTP 同时存在多个 KV cache group，其中 KPool tail group 有自己的物理页表。旧的 MTP proposer 在构造 draft group metadata 时复用了 token attention group 的 `block_table_tensor`。

这两个 table 的逻辑角色和物理页布局不同，不能共享。

### 复现环境

- vLLM：`release-glm53flash`
- vllm-dlc：`release-glm53flash`
- 相关修复包含在：
  - vLLM bugfix commit `169b91900c3b95bd878458b34c12d9ee8d104c46`
  - vllm-dlc bugfix commit `be32f20954afee7e8a34f834f8a269a066f94721`
- 场景：GLM5 MTP、KPool、长 prefill、FULL graph/MTP proposer

### 复现步骤

1. token group 的 block table 中存在较大的物理页号，例如 `21`。
2. KPool tail 实际只有少量物理页，例如只有 `1~2` 页。
3. MTP proposer 为 KPool group 构造 metadata 时错误地复用 token group 的 table。
4. KPool append/compress 看到越界 page 后跳过写入。
5. 后续 select 从未写入的 pool 行读取旧值或零值。
6. 首次长请求和后续请求可能出现不同 token、错误 marker 或异常 completion。

### 期望结果

每个 KPool/tail draft group 应使用自己的 live `MultiGroupBlockTable` view，并根据本组页表和当前位置重新计算 slots。

### 实际结果

旧实现使用错误 group 的页表，导致 tail/KPool 的物理 page 映射失真；越界检查会保护 kernel 不越界写，但结果是必要的 pool 行根本没有被写入。

### 影响范围与严重等级

- 严重等级：**High，模型输出正确性问题**。
- 影响范围：GLM5 MTP、KPool、长 prefill、prefix cache 和 draft graph 路径。
- 不一定影响没有 KPool 或没有 MTP 的普通路径。

### 修复点

- proposer 按 `kv_cache_group_id` 从 live `MultiGroupBlockTable` 取得本组 `get_device_tensor(num_reqs)`。
- 通过 `dataclasses.replace` 只替换 group-specific `block_table_tensor`，保留 positions、token live mask 和其他 CAD 字段。
- 设置 `_dlc_recompute_kpool_slots`，绕过旧的 token-keyed slot cache。
- pool role 只发布 pool slots；tail role 只发布 tail slots；禁止 dummy counterpart 覆盖另一组有效 cache。
- runner 在 InputBatch 重新构造后把 drafter 指向 live block-table owner。

### 日志、堆栈或最小复现

- 静态最小例子：token table 可含 page `21`，tail table 只有 page `1`；两者不能共用。
- 回归测试：`tests/test_mtp_group_routing.py`。
- 覆盖了 group table 路由、pool/tail role 隔离、capture/replay 指针稳定和原位 page 更新。

---

## 四、MTP graph staging 污染 `arange`：多请求非均匀 query 边界错误

### 背景

指定的 MTP CUDA-graph 输入刷新修复会把当前 target batch 的 `query_start_loc` 写入 proposer 的 persistent buffer。原实现复用了 `self.arange`。

但 proposer 后续 draft-step 逻辑把 `self.arange` 当作纯 `[0, 1, 2, ...]` 表使用，用于构造 draft query boundaries 和 `extend_all_queries_by_N`。

### 复现环境

- 原始提交：`615cca1d2fede827006d2b0871f259d614624a92`
- 当前 vllm-cl bugfix commit：`be32f20954afee7e8a34f834f8a269a066f94721`
- 场景：MTP CUDA graph、多请求、不同 prompt/query 长度

### 复现步骤

1. 两个请求的 target batch 长度不同，例如 query-start 为 `[0, 5, 17]`。
2. graph staging 将 `[0, 5, 17]` 写入 `self.arange`。
3. 后续 draft path 需要的均匀 arange 不再是 `[0, 1, 2, ...]`。
4. draft query boundaries 被错误解释，导致 metadata、slot mapping 或 draft token bookkeeping 偏移。
5. batch size 为 1 时，污染可能不明显，因此旧验证容易漏掉。

### 期望结果

- `self.arange` 始终保持 proposer 的纯均匀序列 buffer。
- target batch 的 `query_start_loc` 使用独立的 persistent buffer。
- graph capture/replay 两侧都使用稳定地址且内容能按 batch 刷新。

### 实际结果

多请求非均匀 query 下，首步 target metadata 的 staging 数据会污染后续 draft-step 的 arange 语义，导致 graph 路径的边界计算错误。

### 影响范围与严重等级

- 严重等级：**Medium-High，MTP graph 正确性问题**。
- 影响范围：MTP proposer graph、多请求、非均匀 prompt/query 长度。
- 单请求 batch 或均匀长度场景可能掩盖问题。

### 修复点

新增 `_dlc_mtp_query_start_loc_buffer`，将 target query-start copy 到独立 buffer，并让 metadata 指向该 buffer；`self.arange` 不再被 staging 覆盖。其余 graph input staging 逻辑保持不变。

### 日志、堆栈或最小复现

- 静态最小例子：target qsl=`[0,5,17]`，draft arange 应仍为 `[0,1,2,...]`。
- 回归测试：`tests/test_mtp_group_routing.py` 中的 arange purity / non-uniform multi-request contract。

---

## 五、MHC pre 1K 精度回归 workaround

### 背景

`mhc_pre` 的两-token 优化改变了 DMA/计算路径。该路径在 1K 场景出现精度回归，因此保留回退提交作为 workaround。

### 复现环境

- Kernel：`release-glm53flash-3`
- 本地提交：`83d2f5878aa85d632407c1ed83e31216901948c0`
- 原始提交：`2a38ee0d593bad2ab2954c1a28e2b64edb8ae0d5`
- 远端重写历史中的等价提交：`40e321847ed30b0c2886a7d297abdaa7cc2ab144`
- 文件：`DLC_Custom_Kernel/dlc_kernels/vllm/mhc_pre.cpp`

### 复现步骤

1. 使用两-token MHC prefill 优化路径。
2. 输入规模落入 1K 精度敏感场景。
3. 对比优化路径与原始路径的输出。
4. 观察精度偏差后，恢复旧 DMA/同步及计算实现。

### 期望结果

1K 场景保持原始精度；其他 MHC 路径不引入无关行为变化。

### 实际结果

优化路径存在 1K precision regression，因此采用指定 revert workaround。

### 影响范围与严重等级

- 严重等级：**High，数值正确性问题**。
- 影响范围：`mhc_pre`、MHC 相关 1K 输入场景。
- 不是所有 kernel 或所有 hidden size 都必然触发。

### 修复点

回退 `c13a91839` 对 `mhc_pre` 的性能优化，恢复 `dma.h` / `pingpong.h` 路径及原始计算组织。当前 kernel 已安装，RT ABI 保持 4.0.0。

### 日志、堆栈或最小复现

- 静态修复来源：`2a38ee0d593bad2ab2954c1a28e2b64edb8ae0d5`。
- 当前等价提交：`83d2f5878aa8`；远端等价提交：`40e321847ed3`。
- 本文不重新执行设备或数值程序。

---

# Commit 信息

## 已推送的 Bugfix commits

### vLLM

```text
169b91900c3b95bd878458b34c12d9ee8d104c46
fix(glm5): preserve physical checkpoint pages and KV group ownership
```

推送到：`origin/release-glm53flash`

### vllm-dlc

```text
be32f20954afee7e8a34f834f8a269a066f94721
fix(glm5): isolate grouped KV zeroing and MTP cache metadata
```

推送到：`origin/release-glm53flash`

## 已存在的关联 commits

```text
45a4897620ffabca8341a3785e81c7240b73aa36
fix(mtp): refresh proposer CUDA-graph inputs before capture and replay
```

该提交是之前 pick 的 `615cca1d2f...`，已存在于 vllm-dlc 本地历史；远端重写历史中已有 patch-equivalent 提交 `027461a41e...`。

```text
83d2f5878aa85d632407c1ed83e31216901948c0
revert: c13a91839 (mhc_pre #8560 perf opt) — local workaround for 1K precision regression
```

该提交是之前 pick 的 `2a38ee0d...`，已安装在当前 kernel；远端重写历史中已有 patch-equivalent 提交 `40e321847e...`，所以没有重复 push。

## 明确没有提交的内容

以下仍只保留在本地工作区，没有进入上述两个 bugfix commits：

- GDN static metadata cache / invalidation 优化；
- slot-mapping modes 优化；
- 本机 PyTorch wheel 路径和 `_version.py`；
- standalone block-table helper 及其本地测试；
- 诊断 dump/probe/sync 开关；
- 四项已回退的数值优化；
- 旧候选中的其他性能实验。

> 本文只做静态说明，没有重新执行程序、服务、测试或设备操作。
## 完成定义
- [x] 修复完成
- [x] 回归测试通过
