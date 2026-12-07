# GLM-5.3-Flash：MTP Fused Decode 远端三提交优化详解

日期：2026-12-03  
调研对象：`ChipLTech/vllm-cl`，分支 `release-glm53flash`  
远端 HEAD：`4ff76025450ef368218aa90cc6837276415eb098`  
调研方式：在 `/tmp` 下临时浅克隆并读取提交、源码和文档；未对本地
`/root/workspace/vllm-cl` 执行 fetch、checkout、merge 或 cherry-pick。

> 本文是远端改动调研记录，不代表这些提交已经应用到当前本地仓库，也不代表
> fused decode 路径已经进入生产默认配置。当前完整 fused runner 仍是实验路径，
> 由 `DLC_FUSED_DECODE_GRAPH=1` 显式开启。

---

## 0. 结论摘要

远端最近三个提交是一组连续的 MTP/fused decode 优化：

| 顺序 | Commit | 类型 | 主题 |
|---:|---|---|---|
| 最新 | `4ff7602` | feature / generalization | 把固定 MTP5 扩展为固定 K=1..7 |
| 中间 | `af4232c` | performance | 降低 metadata、replay、KPool commit 和回传开销 |
| 最早 | `03bd592` | feature foundation | 把 target、采样/rejection、KPool 和 MTP drafting 融成一张图 |

三者的关系不是三个孤立补丁，而是一条逐步推进的链路：

1. `03bd592` 先解决“能不能融成一张固定图”的问题，建立 outer graph、device sampling、
   KPool device transaction 和 KDA offload 兼容。
2. `af4232c` 再解决“图虽然有了，但图外 Python/host 开销仍然很大”的问题，把 metadata
   构建、KPool 恢复/提交和结果回传压缩成少量 device 操作。
3. `4ff7602` 最后解决“只能 MTP5”的问题，把 K 和 K+1 参数化，并补齐 exact capture size
   与奇数 query width 支持。

从文档给出的 profiler 对照看，`af4232c` 是主要性能提交。完整 MTP5 decode 周期在
同一 TP4/offload、B=1 的 profiling 配置下，从约 `110.21 ms` 降到约 `70.19 ms`。
但这些数字来自打开的 profiler/cycle 采集，不应直接等同于关闭 profiler 后的吞吐提升。

---

## 1. 背景：优化前后的执行路径

### 1.1 优化前的典型路径

原路径大致是：

```text
runner 构建 host-side attention metadata
  -> target model forward
  -> 取 logits
  -> sampler / rejection
  -> KPool 根据接受长度回滚或重新 append
  -> MTP proposer first pass
  -> MTP serial drafter step(s)
  -> 汇总 sampled tokens / draft tokens
  -> 按需 D2H 回传主机
```

这条路径的问题不在单个大 kernel，而在每个 decode step 反复发生的主机侧工作：

- Python 对象和 metadata 反复创建；
- 大量 tensor 属性遍历、地址检查和输入 staging；
- KPool 回滚涉及多次 snapshot、gather、packing 和 append；
- sampled tokens、draft tokens、accepted count 分开回传；
- `non_blocking=True` 在同步 copy 模式下仍可能触发 stream synchronize；
- target graph、MTP drafter graph 和 runner bookkeeping 之间存在多次启动/同步边界。

### 1.2 优化后的 fused decode 路径

`03bd592` 引入的 fused graph 把一轮纯 decode 的主干收进一张图：

```text
target forward
  -> logits
  -> sampling / rejection
  -> KPool commit
  -> MTP first pass
  -> MTP serial step(s)
  -> packed sampled/draft/count output
```

`af4232c` 在此基础上把图外的 metadata 刷新和 KPool 事务进一步压缩：

```text
runner 准备少量固定地址输入
  -> replay fused graph
       -> fused metadata refresh
       -> target forward
       -> sampling / rejection
       -> kpool_commit
       -> MTP drafting
       -> packed output
  -> 一次异步 D2H
  -> 原 V1 runner 继续做 scheduler bookkeeping
```

`4ff7602` 不改变整体数据流，只把图中的固定几何从 `K=5` 推广到配置值 `K=1..7`。

---

## 2. `03bd592`：融合 target、采样、KPool 和 MTP drafting

提交：

```text
03bd5927ee738f4e21d0ba2eb3594303d16266b9
feat(mtp): fuse decode sampling and drafting with offload support
```

### 2.1 目标

把原来分离的 target graph、sampling/rejection、KPool 事务和 MTP proposer graph
合并成一个固定 shape 的 outer graph，减少每步 Python launch、graph replay 和同步边界。

该路径默认关闭，需要：

```bash
export DLC_FUSED_DECODE_GRAPH=1
```

### 2.2 固定 shape descriptor

新增 `FusedDecodeDescriptor`，关键字段包括：

- `num_reqs_padded`
- `num_tokens_padded`
- `num_speculative_tokens`
- `has_lora`
- `num_active_loras`
- `sampling_profile`：`greedy` 或 `random`

每个 descriptor 对应一张固定图。初始版本的约束是：

- MTP5；
- B=1..4；
- target token 数 `B * (K + 1)`；
- greedy 和 random 各一套图；
- `FULL_DECODE_ONLY`；
- startup capture，不在线 lazy capture。

例如 MTP5、B=1..4 的 target 输入分别是 6、12、18、24 token。

### 2.3 一张图覆盖的内容

`vllm_cl/worker/fused_decode.py` 中的 `_body()` 负责图体，主要顺序是：

1. target model forward；
2. `compute_logits()`；
3. 从 target 输入中取出本轮 draft token；
4. greedy 或 random 采样与 rejection；
5. 计算 `committed = accepted_drafts + 1`；
6. 执行 KPool device transaction commit；
7. 把 committed count 写回 device accepted-count buffer；
8. 计算下一轮 MTP 输入；
9. 在同一个 outer graph 内执行 MTP first pass 和 serial drafting；
10. 输出 sampled tokens、draft tokens 和 committed count。

### 2.4 Device sampling 与 RNG

`vllm_cl/worker/fused_decode_sampling.py` 把采样路径图化。

#### Greedy

- target logits 直接 `argmax`；
- 用固定 shape 的 rejection 逻辑比较 draft 和 target argmax；
- 计算连续接受长度；
- 生成 `[B, K+1]` 的 accepted token 输出。

#### Random

支持：

- temperature；
- top-k；
- top-p；
- greedy/random 请求混批。

仍然不支持：

- grammar/structured output；
- penalties；
- logprobs；
- 活跃 logits processor；
- MinP；
- probabilistic drafting；
- entropy/synthetic verification；
- FP64 Gumbel。

随机路径使用固定 device buffer 保存 temperature/top-k/top-p、seeded mask 和
`cu_drafts`。当 V1 替换 `SamplingMetadata` 时刷新参数；同一对象后续 decode 不重复上传。

### 2.5 RNG 状态绑定

图内随机数不能依赖 Python 每轮重新创建 generator。实现方式：

- 每个 graph row 绑定一个固定 generator；
- 另建三个 generator 代理原路径的 default bonus/uniform/recovery 随机流；
- replay 前把当前请求 generator 的 CPU seed/offset 换入固定 slot；
- replay 后换回当前请求 generator；
- Philox offset 消耗量由启动时原生随机操作测量，不硬编码；
- 全 seeded batch 时跳过 default bonus 流，保持与原 sampler 一致。

### 2.6 int32 top-k 展开修复

DLC 的 native expand 只有 FP32 和 INT64 kernel。V1 的 top-k 是 int32，直接展开会让
第二个及后续请求行读到错误值。补丁在 `expand_batch_to_tokens_dlc()` 中：

```text
int32 -> int64
  -> DLC expand kernel
  -> 恢复原 dtype
```

这是 fused random sampling 正确性的前置修复，不是独立性能优化。

### 2.7 KPool device transaction

新增 `DeviceKPoolSpeculativeStep`，用于固定容量、uniform speculative decode。

初始版本流程：

1. target append 前记录每层 KPool call；
2. 克隆 target keys/gates，避免后续 layer workspace 复用覆盖；
3. 对 pool cache 和 tail cache 的相关页做 snapshot；
4. rejection 后恢复 snapshot；
5. 按 `accepted_drafts + 1` 计算 committed 前缀；
6. 把 packed 输入映射回原 rectangular target batch；
7. 调用 `dlc_kpool_append_compress` 重新 append accepted prefix。

这里的“device transaction”关键点是：

- 不在 host 读取接受长度；
- 用 device query offsets 决定实际提交 token 数；
- 缓冲区容量固定，因此 graph replay 时地址和 shape 不变；
- KDA candidate state 不做 host 回滚，下一轮 target forward 用 committed count 选择
  对应候选 state。

该版本仍会 snapshot pool/tail 并做 accepted-prefix gather，后续 `af4232c` 才把这一部分
进一步削掉。

### 2.8 MTP proposer 融入 outer graph

`vllm_cl/patch/patch_eagle.py` 新增：

- `prepare_fused_mtp_metadata()`：在 target 前准备 first-pass geometry；
- `propose_inside_fused_graph()`：在调用方 graph 内运行 raw MTP forwards，包括
  input IDs、positions、hidden states 的图内复制；
- `_dlc_mtp_outer_graph_active`：outer graph 激活时强制内层 drafter graph 为 eager，
  避免嵌套 graph；
- `_dlc_mtp_first_pass_metadata`：复用 first-pass metadata，不在每个 serial step 重算。

target 输出相关的 input IDs、hidden states、sample indices 和 rejected counts 都在图内
生成或复制，避免图外重新进入 Python。

### 2.9 KDA offload 兼容

fused 路径保留现有 KDA offload：

- scheduler 在 replay 前记录 row/generation/start；
- graph 保留 target 产生的 KDA candidate state；
- scheduler 在接受前缀和 stop 处理完成后选择归档边界；
- 使用既有 RPC 和 D2H event 读取对应 SSM row/Conv window；
- prefill、恢复后的非均匀 batch 继续走原路径。

### 2.10 兼容性门禁

初始 fused 路径要求：

- speculative method 为 MTP；
- GLM5 Next；
- `FULL_DECODE_ONLY`；
- TP4 / PP1 / DP1 / DCP1 / PCP1；
- 同步调度；
- 无 ubatching、EPLB、KV transfer、KV staging；
- `mamba_cache_mode=none`；
- 无 LoRA、multimodal、mrope、prompt embeds；
- compact serial MTP 输入；
- standard FP32 verification，draft 为 greedy；
- 无 grammar、penalties、logprobs、活跃 logits processor。

不满足时返回 fallback，并记录 fallback reason；不会在线 lazy capture 新 shape。

### 2.11 评价

这一提交的价值主要是建立完整融合路径和正确性基础：

- target、采样、KPool、MTP 在同一张图内；
- random sampling 和 RNG 可 replay；
- KDA offload 未被破坏；
- greedy/random、B1..4 和多类边界场景完成验证。

该提交本身没有宣称稳定的端到端加速，真正的主机开销削减集中在下一提交。

---

## 3. `af4232c`：削减 metadata、replay 和 KPool commit 开销

提交：

```text
af4232ca0a72d21f53bf89a0ddf6335b9afac0cf
perf(mtp): reduce fused decode metadata, replay and cache commit overhead
```

### 3.1 优化目标

`03bd592` 已经减少了大框架上的 Python 调用，但每个 replay 仍然存在：

- target/MTP metadata 的 Python 构建；
- tensor 树遍历和属性检查；
- GDN 静态字段重复 upload；
- KPool compressed pool 的全量 snapshot/restore；
- accepted-prefix gather/packing；
- sampled/draft/count 的多次回传；
- accepted count 的重复 H2D。

`af4232c` 对这些逐项处理。

### 3.2 Metadata：capture 时建对象，replay 时一次 device 刷新

新增 `Glm53FlashMtpMetadataPlan`，位于
`vllm_cl/worker/fused_decode_metadata.py`。

核心思想：

- Python metadata 对象只在 capture 前构建；
- 每轮动态变化的状态通过一个新的 fused metadata kernel 刷新；
- 所有输出 buffer 由 descriptor 持有，地址固定；
- 输出与普通 builder/fallback 的临时 buffer 隔离。

### 3.3 `glm53_flash_mtp_decode_metadata` 算子

新增：

```text
torch.ops._C_dlc.glm53_flash_mtp_decode_metadata
```

入口文件：

- `csrc/glm53_flash_mtp_decode_metadata.cpp`
- `DLC_Custom_Kernel/dlc_kernels/fused_op/glm53_flash_mtp_decode_metadata.c`

插件侧参数检查包括：

- `batch`：1..4；
- `width`：2..8；
- `block_size` 为 4 的倍数；
- state table/output 数量一致，最多 64；
- 输入 dtype/device/geometry 必须匹配；
- 输出必须 contiguous、storage_offset 为 0。

该算子一次生成：

- 各 GDN group 的 compact state indices；
- 规范化后的 KPool pool table；
- pool slot mapping；
- tail slot mapping；
- MTP 独立 draft lengths。

输入包括：

- 当前 runner positions；
- 当前 seq lengths；
- live slot mask；
- KPool pool block table；
- tail block table；
- 各 GDN group 的 state table。

target 和 MTP first pass 位置相同，因此共享本轮生成的 pool/tail mapping 和规范化
pool table。MTP serial drafting 会递增 seq_lens，所以它的 seq_lens 使用独立输出，
不能直接别名 target seq_lens。

### 3.4 不再每轮遍历 tensor 树

新增 `FusedDecodeSources`：

- capture 时绑定 runner、block table、attention builder、proposer buffer 等 owner；
- 只保存必要属性名和映射 key；
- replay 时默认直接返回 capture 时持有的 inputs；
- 不再每轮递归遍历 metadata、收集 tensor、检查地址/shape/stride/dtype/device。

原路径每轮约 407 个 tensor 属性查询，现在默认只剩固定输入准备。

如果打开：

```bash
export DLC_FUSED_DECODE_VALIDATE_INPUTS=1
```

则仍执行地址、shape、stride、dtype、device 检查，便于发现不支持的外部 buffer 替换。
生产默认关闭，换取更低主机开销。

### 3.5 跳过主机 metadata builder

`cached_target_metadata()` 在确认本轮会命中融合图时，直接返回 capture 时缓存的
target metadata、common metadata 和 slot mappings，跳过：

- `_build_attention_metadata()`；
- `_get_slot_mappings()`；
- 37 个 group 的 slot view 创建和空 padding 区间 `fill_()`。

但后续 gate 仍可能拒绝 fused replay。此时 runner 会重新构建 legacy builder buffer，
避免普通 target graph 读到融合图留下的脏缓存。

### 3.6 GDN static cache

`vllm_cl/worker/gdn_spec_metadata.py` 增加：

- 静态 mask/query offsets/token indices 缓存；
- state pages 和 accepted counts 每步刷新；
- 同一 build 内 mask/qsl 只 materialize 一次；
- 各 GDN group 直接引用 graph 持有的常量；
- 只在实际 static-cache miss 时做 D2D upload。

fused replay 后会把 `_dlc_fused_metadata_dirty` 置位。下一次回退普通 builder 时，
runner 主动 invalidate GDN static cache，防止 fallback 错误复用 fused 图写过的 buffer。

### 3.7 图内 clone input IDs 和 positions

runner 传入的 `input_ids`/`positions` 往往只是更大 storage 的短切片，DLC 物理布局不一定
适合后续 kernel 直接读取。融合路径绕过原 `DLCGraphWrapper`，因此需要显式恢复输入整理：

```python
graph_ids = input_ids.clone()
graph_positions = positions.clone()
```

两个 clone 位于图内，原因是：

- 每次 replay 必须读取当前 runner 输入；
- 不能把 clone 移到 capture 外，否则 replay 会使用旧输入；
- clone 后 metadata、target 和 MTP 共用同一份连续布局，减少各消费者重复触发
  reshape offset。

### 3.8 KPool：从全量回滚改为 tail-only + 单 kernel commit

#### 旧实现

`03bd592` 的 device transaction 会：

- snapshot pool cache；
- snapshot tail cache；
- rejection 后恢复；
- 用 `index_select` 把 accepted prefix 打包；
- 每层调用 `dlc_kpool_append_compress`。

#### 新判断

compressed pool 的可见长度是 `floor(sequence_length / 4)`。rejected suffix 位于有效
序列长度之外，不会被 select-topk 读取；后续 append 在它变为可见之前会重新写入。

因此：

- compressed pool 不需要 snapshot/restore；
- 只需要保存每个请求的 old tail；
- tail 旧内容仍必要，因为候选 append 可能覆盖 rejection 后需要保留的旧前缀；
- accepted-prefix gather、packing、counts cumsum 可以在 commit kernel 内完成。

#### 新算子

新增：

```text
torch.ops._C_dlc.kpool_commit
```

插件入口：

- `csrc/kpool_commit.cpp`
- `DLC_Custom_Kernel/dlc_kernels/pooling/kpool_commit.c`

输入/输出包括：

- `keys`、`gates`、`ape`；
- `starts`、`lengths`；
- `tail_slots`、`pool_slots`；
- `tail_table`；
- `tail`、`pool`；
- `counts`；
- 每请求一页的 `snapshot`。

约束：

- `pool_size` 1..256；
- head width 64..256；
- cache/key 为 BF16；
- APE 为 FP32；
- metadata 为 int32；
- 所有 buffer 为 DLC 上 contiguous、storage_offset 为 0。

kernel 行为：

1. 只对发生 rejection 的请求恢复 tail snapshot；
2. 按 `num_committed_tokens` 从原 rectangular target batch 读取 accepted 前缀；
3. 完成 tail 恢复和 suffix 更新；
4. 全部接受的请求行直接跳过；
5. 不扫描整个 tail/pool cache。

效果：

- 22 次通用 index-copy 约 `4.199 ms`；
- 变为 11 次 commit 约 `0.096 ms`；
- graph batch `69.96 -> 63.33 ms`；
- 完整 decode 起点间隔 `77.20 -> 70.60 ms`。

### 3.9 Packed readback：一次 D2H 返回所有信息

新增 `FusedDecodeReadback`，位于
`vllm_cl/worker/fused_decode_readback.py`。

图内将三个结果拼成一个 int32 输出：

```text
[K+1 sampled tokens][K draft tokens][1 committed count]
```

逻辑形状：

```text
[B, 2*K+2]
```

图外只做一次 pinned host async D2H：

- 复制 packed tensor；
- record event；
- 等待 device event；
- 再调用 `tensor_async_wait()` 等待 DLC host 后端完成 strided/unpack 工作。

省掉：

- 主机侧 `cat -> compare -> int32 argmax` 重新计数；
- sampled 和 draft 的多次独立回传；
- 不必要的中间 host tensor。

### 3.10 为什么需要 `DLC_SYN_COPY_ASYNC=O3`

如果保持 `DLC_SYN_COPY_ASYNC=O0`：

- 即使传 `non_blocking=True`，底层仍可能调用 stream synchronize；
- `DLC_SYN_PROF_CYCLE=1` 时还会等待 cycle 采集结果处理。

文档给出的独立小图实验中，event 已确认 3256 个 kernel 完成后，额外 stream synchronize
平均仍约 `6.97 ms`；关闭 cycle 采集时约 `0.036 ms`。

因此性能配置改为：

```bash
export DLC_SYN_COPY_ASYNC=O3
```

使用 `O3` 后，整模 trace 的 19 次 packed readback 内没有 `synStreamSynchronize`，
正常 event 等待仍保留。

### 3.11 回传 buffer 的 512B 对齐

direct async D2H 要求宿主 tensor 的底层 storage 覆盖完整 512B DMA。实现方式：

- 先分配按 512B 向上取整的一维 int32 存储；
- 再用 `resize_()` 设置逻辑形状 `[B, 2*K+2]`；
- 不使用切片 view 作为 copy 目标，否则可能退回通用同步 copy 路径。

### 3.12 避免重复 accepted-count H2D

fused readback 已经在 host 得到 committed counts。runner 记录：

```text
(request ids, accepted counts)
```

如果下一轮请求顺序和接受数没有变化，就不再：

- 同步 `num_accepted_tokens_event`；
- 重复 copy 同一份 counts 到 device。

否则才执行正常 H2D。

### 3.13 关键性能数据

以下均为同一 TP4/MTP5/offload、B=1、随机采样、打开 profiler/cycle 采集的 trace 对照。

#### Metadata 阶段

| 项目 | 优化前 | 优化后 |
|---|---:|---:|
| 完整 MTP5 decode 周期 | 110.21 ms | 91.15 ms |
| graph 前准备 | 31.37 ms | 6.82 ms |
| Python target/MTP metadata 构建 | 16.65 ms | 0 |
| 递归 tensor 遍历 | 5.35 ms | 0 |
| `_get_slot_mappings` | 0.59 ms | 0 |
| 参数 stage（按轮平均） | 0.49 ms | 0.024 ms |
| `run` 包装层 | 1.10 ms | 0.007 ms |

完整周期减少约 `17.30%`。

#### 合并输出 + 异步回传

| 项目 | metadata 优化后 | 合并回传后 |
|---|---:|---:|
| 完整 MTP5 decode 周期 | 91.15 ms | 77.20 ms |
| graph batch | 73.45 ms | 69.96 ms |
| graph 后到下一步 | 10.88 ms | 1.56 ms |
| graph batch / 完整周期 | 80.59% | 90.63% |

完整周期再减少约 `15.30%`。

#### 删除冗余复制 + KPool commit

| 项目 | 优化前 | 优化后 |
|---|---:|---:|
| 完整 MTP5 decode 周期 | 77.20 ms | 70.60 ms |
| graph batch | 69.96 ms | 63.33 ms |
| 开头 metadata 区间 | 1.753 ms | 0.684 ms |
| reshape offset 次数 | 208 | 72 |

#### Metadata 融合 + input clone

| 项目 | copy-elision 版本 | metadata 融合 + clone |
|---|---:|---:|
| 开头 metadata kernel 数 | 142 | 4 |
| 开头 reshape offset 次数 | 72 | 2 |
| 整图 reshape offset 次数 | 848 | 714 |
| 整图 reshape offset 总时长 | 2.920 ms | 2.389 ms |
| 开头 metadata 区间 | 0.684 ms | 0.763 ms |
| graph batch | 63.333 ms | 62.936 ms |
| 完整 decode 周期 | 70.604 ms | 70.193 ms |

这最后一组变化只有约 `0.58%`，且包含通信等待和主机时序抖动。新的 metadata kernel
本身约 `0.749 ms`，比旧组合在该区间略慢约 `0.079 ms`。因此它的主要价值是：

- 减少 metadata kernel 数和 Python launch；
- 减少 reshape offset；
- 给后续继续优化 state/page 搬运留下固定接口；

不能把它单独解释为稳定的端到端吞吐提升。

### 3.14 依赖与边界

该提交依赖：

```text
DLC_Custom_Kernel 36d83272becc53d323810682a223da02c05c8938
```

需要同时重建并安装：

- 包含新 metadata/kpool 入口的 kernel library；
- vllm-dlc extension。

此时完整 fused runner 仍然只支持 MTP5；metadata 算子本身已经覆盖 MTP3。

验证结果：

- 157 项测试、71 个子用例通过；
- ruff 和 diff check 通过；
- TP4 `FULL_DECODE_ONLY`/MTP5/offload 覆盖 B1..4、混合采样、32K 首次/重复、
  generated-checkpoint restore 和回退到 fused replay；
- 单请求 fused 与普通路径 token 和 MTP counters 一致；
- 混合随机并发答案正确，但不要求不同调度下逐 token 一致。

---

## 4. `4ff7602`：把固定 MTP5 推广到 K=1..7

提交：

```text
4ff76025450ef368218aa90cc6837276415eb098
feat(mtp): support configured draft counts 1 through 7 in fused decode
```

### 4.1 参数化 K 和 K+1

完整 fused 路径不再硬编码：

```text
K = 5
width = 6
```

而是读取启动配置的 `num_spec_tokens`，统一使用：

```text
K = num_speculative_tokens
width = K + 1
```

覆盖范围：

- capture descriptor；
- speculative indices；
- query offsets；
- metadata 常量；
- sampling/readback 容量；
- drafter 长度检查；
- KDA/offload 的候选 state 规划。

支持矩阵：

| K | width=K+1 | B=1 | B=2 | B=3 | B=4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2 | 4 | 6 | 8 |
| 2 | 3 | 3 | 6 | 9 | 12 |
| 3 | 4 | 4 | 8 | 12 | 16 |
| 4 | 5 | 5 | 10 | 15 | 20 |
| 5 | 6 | 6 | 12 | 18 | 24 |
| 6 | 7 | 7 | 14 | 21 | 28 |
| 7 | 8 | 8 | 16 | 24 | 32 |

表中数字是 target 输入 token 数 `B * (K+1)`。

### 4.2 固定 K 的服务约束

- 同一服务内 K 固定；
- 修改 K 需要重启并重新 capture；
- 不支持在线动态调整 K；
- 不支持同一 batch 内混合不同 K；
- scheduler 临时少发 draft、混合长度、接近结尾的请求继续回退原路径；
- KDA candidate state 容量和 offload 元数据继续按启动时 K 规划。

### 4.3 Exact capture size

新增 `ensure_capture_sizes()`，在 dispatcher/cache 初始化前补齐精确尺寸：

```text
B * (K + 1)
```

范围为：

```text
B = 1..min(max_num_reqs, 4)
```

且不超过 `max_cudagraph_capture_size`。

这样做的原因：

- vLLM 默认 capture sizes 可能跳过某些尺寸；
- 例如 MTP1 的 B=3 对应 6 token；
- 如果 6 不在 capture sizes 中，runner 可能把 B3 pad 到 B4；
- padding 后 descriptor 不匹配，融合图无法命中。

显式设置较小的最大 capture size 仍会限制可捕获 batch。

### 4.4 奇数 query width 与 native indexer

旧 DLC patch 只声明 native decode 支持：

```text
(1, 2, 4, 6, 8)
```

但 MTP K=2/4/6 产生的 query width 是：

```text
3 / 5 / 7
```

因此 MTP2/4/6 会触发 flattening，把 `B x width` 展开成 `(B*width) x 1`，带来：

- `repeat_interleave`；
- expanded sequence lengths；
- expanded block table；
- 多次 tiny D2D copy。

新实现把 `_supports_native_decode_dlc()` 改为：

```text
1 <= next_n <= 8
```

前提是 DLC 的 paged MQA 和 decode top-k 已经按动态 `next_n` 实现，测试覆盖 1..8。

这不是新增 kernel 能力，而是取消一个过窄的上层声明。

### 4.5 其他参数化点

- `uniform_spec_metadata()` 使用 K 动态生成 `SpecDecodeMetadata`；
- `spec_layouts` 按 batch 缓存索引 tensor，只更新 draft IDs；
- `spec_constants` 使用 `width` 生成 mask、query start loc 和 token indices；
- `FusedDecodeSampling` 和 `FusedDecodeReadback` 使用 K 作为容量；
- `_gate()` 检查 `num_draft_tokens == [K] * batch`；
- drafter 长度检查从 `max_seq_len + 5` 改为 `max_seq_len + K`；
- `warmup_or_capture()` 和 `_body()` 使用 `K+1` 进行 reshape 和 rejection。

### 4.6 验证状态

提交说明和文档给出的验证范围：

- 627 项硬件测试、71 个子用例通过；
- 覆盖 K1..7、B1..4、全部接受长度、sampler tokens/RNG、metadata replay、
  KPool 连续 rejection/跨页、metadata/fallback 切换、exact capture size、
  checkpoint 边界；
- TP4/offload 整模矩阵已完成 K1、K2、K3；
- 每个 K 成功捕获八张融合图；
- B1..4 和混合采样正确；
- 单请求 greedy/top-k/top-p/组合采样的 token 与 MTP counters 和原路径一致；
- generated-prefix checkpoint 续写与冷启动重算一致；
- K4 在用户要求停止测试时仍在加载；
- K4/K5/K6/K7 的完整整模矩阵尚未完成。

因此：

- “K1..7 单测/部分硬件回归通过”成立；
- “K1..3 整模验证完成”成立；
- “K4..7 已完成整模验证”不成立，不应对外这样表述。

### 4.7 性能含义

该提交本身没有给出新的端到端性能数字。它的价值是：

- 允许按模型/负载选择更合适的 MTP draft 数；
- 避免 MTP2/4/6 因奇数宽度触发 flattening；
- 让 fused graph 覆盖更多固定 K 配置；
- 不要求重新编译 kernel 二进制。

实际最优 K 仍需结合接受率、decode 图长度、KPool commit 成本、通信等待和
CPU bookkeeping 做整模 A/B，不能仅按单测推断。

---

## 5. 跨提交的系统性变化

### 5.1 新增核心文件

| 文件 | 作用 |
|---|---|
| `vllm_cl/worker/fused_decode.py` | fused runner、capture/replay、图体编排 |
| `vllm_cl/worker/fused_decode_graph.py` | descriptor、eligibility、graph manager、greedy rejection |
| `vllm_cl/worker/fused_decode_sampling.py` | device sampling、RNG 绑定、random rejection |
| `vllm_cl/worker/fused_decode_metadata.py` | metadata plan、动态 state/page 刷新、source binding |
| `vllm_cl/worker/fused_decode_readback.py` | packed host readback、event/async wait |
| `vllm_cl/worker/gdn_spec_metadata.py` | GDN static cache、state/accepted 刷新 |
| `csrc/glm53_flash_mtp_decode_metadata.cpp` | fused metadata 算子入口 |
| `csrc/kpool_commit.cpp` | KPool commit 算子入口 |
| `vllm_cl/patch/patch_eagle.py` | outer graph 下的 MTP metadata/forward 集成 |
| `vllm_cl/patch/patch_rejection_sampler.py` | int32 top-k expand 修复 |
| `vllm_cl/patch/patch_mla_indexer.py` | native decode query width 1..8 |

### 5.2 新增/相关环境变量

| 变量 | 作用 |
|---|---|
| `DLC_FUSED_DECODE_GRAPH=1` | 开启实验 fused decode graph，默认关闭 |
| `DLC_FUSED_DECODE_VALIDATE_INPUTS=1` | 每轮检查 capture 输入地址/shape/stride/dtype/device |
| `DLC_SYN_COPY_ASYNC=O3` | 让 packed readback 真正走异步 copy，避免 O0 的额外 synchronize |
| `DLC_MTP_PROPOSER_CUDAGRAPH=0` | 关闭 outer proposer graph，回退 per-forward graph 做 A/B |
| `DLC_MTP_DRAFTER_CUDAGRAPH=0` | 关闭 MTP drafter graph |

### 5.3 回退策略

整套实现采用保守门禁：

- 配置不满足：启动或首次调用时记录 fallback reason；
- runtime shape 不匹配：不 replay fused graph；
- 图未在 startup capture：回退原路径，不 lazy capture；
- fused metadata 命中前仍需通过 gate；
- gate 拒绝后重建 legacy metadata buffer；
- fallback 后清理 GDN static cache；
- 普通 target graph、eager 路径和 KPool 原 transaction 保持可用。

### 5.4 正确性保护点

需要重点关注的保护点如下：

1. **图输入地址稳定**  
   fused graph 捕捉的是固定地址。外部 buffer 被替换时必须报错或 fallback，不能静默
   replay 旧地址。

2. **metadata 双路径隔离**  
   fused metadata 写入 descriptor-owned buffer；普通 builder 使用自己的 buffer。
   切换路径时 invalidate static cache。

3. **RNG 序列连续**  
   replay 前后交换 generator 状态，确保请求换 slot 或回退普通路径时不破坏随机序列。

4. **KPool tail 历史**  
   compressed pool rejected suffix 可以不恢复，但 tail 旧前缀必须恢复，因为候选 append
   可能覆盖 rejection 后仍需要的历史。

5. **accepted count 时序**  
   `committed = accepted_drafts + 1` 既用于 KPool commit，也决定下一轮 KDA 使用哪个
   候选 state；host 侧计数复用必须校验 request id 和 count 完全一致。

6. **随机并发不承诺逐 token 一致**  
   固定相同 logits/RNG 状态下，融合采样与原 sampler 的 token/接受数一致；但不同调度
   顺序、不同 batch shape 下，混合随机并发的文本可能不同。原路径重复运行也可能变化。

### 5.5 性能结论的边界

当前性能数据来自 profiler/cycle trace：

- 适合同一比值的阶段性归因；
- 不适合直接换算生产吞吐；
- graph batch 中包含 TP 通信等待，各 rank 主机时序会影响区间长度；
- B=1 的比例不能直接推广到高并发；
- `af4232c` 的 metadata 融合子项本身略慢，主要收益来自减少 kernel 数和主机工作；
- 最后一组 `70.60 -> 70.19 ms` 只有约 `0.58%`，不应作为稳定收益承诺。

---

## 6. 风险与待办

### 6.1 当前明确限制

- fused decode 默认关闭，仍是实验路径；
- 只覆盖 GLM5 Next、TP4/PP1/DP1/DCP1/PCP1、固定 K、B1..4；
- 只支持纯 decode，不支持 prefill、混合 prefill/decode、非 uniform batch；
- 不支持 async scheduling、LoRA、EPLB、KV transfer/staging、multimodal；
- 不支持 grammar、penalties、logprobs、活跃 logits processor；
- MinP、probabilistic drafting、entropy/synthetic verification、FP64 Gumbel 仍 fallback；
- 混合随机并发不要求不同调度下逐 token 一致；
- K4..K7 完整整模矩阵尚未完成。

### 6.2 需要在后续验证中补齐

1. K4/K5/K6/K7 的 TP4/offload 整模矩阵；
2. 关闭 profiler 后的真实 TPOT/吞吐 A/B；
3. B=2/3/4 与高并发下的收益占比；
4. 长上下文 32K/128K 下 fused metadata 和 KPool commit 的稳定性；
5. KDA offload 异步归档与 fused replay 的长期压力测试；
6. 回退路径反复切换后的 buffer/cache 污染测试；
7. 随机混合并发的可复现性和统计等价性；
8. `DLC_SYN_COPY_ASYNC=O3` 在生产配置下的同步/时序风险复核。

---

## 7. 建议的评审与验证顺序

如果后续要把这些提交接入本地 release 线，建议按以下顺序评审：

1. **先审接口和依赖**  
   确认 `DLC_Custom_Kernel 36d83272...` 已包含 metadata/kpool 入口，并确认
   vllm-dlc extension 同时重建。

2. **再审门禁和 fallback**  
   检查所有 unsupported config 是否在正确阶段拒绝，fallback 后 legacy metadata
   是否被重建，GDN static cache 是否 invalidate。

3. **再审 KPool 语义**  
   重点验证 tail snapshot、committed count、连续 rejection、跨页和 256-token 页边界。

4. **再审 RNG 和采样**  
   用固定 logits/RNG 对照原 sampler，检查 greedy、top-k、top-p、混合采样、
   seed/offset 连续性。

5. **最后做整模和性能**  
   先 K1/K3/K5，再补 K2/K4/K6/K7；先 B1，再做 B2..4；先 closed-loop profiler，
   再关闭 profiler 做吞吐 A/B。

---

## 8. 总体评价

这三笔提交的核心不是某个单独 kernel 变快，而是重新划分了 MTP decode 的执行边界：

- 把 target、采样、KPool 和 MTP drafting 放进同一固定图；
- 把每轮 Python metadata 构建改成 capture 时建对象、replay 时一次 device 刷新；
- 把 KPool 全量回滚改成 tail-only 恢复加单 kernel commit；
- 把多路输出回传合并成一次 packed async D2H；
- 最后把 MTP5 固定几何推广到 K=1..7。

其中最值得复用和继续优化的是：

- `Glm53FlashMtpMetadataPlan` 的“固定对象 + device 刷新”模式；
- `kpool_commit` 的按 committed count 直接读取 rectangular batch；
- packed readback 的“图内合并、图外一次回传”模式；
- native indexer 取消奇数 width flattening。

最需要谨慎的是：

- 输入地址稳定性；
- fused/fallback 双路径 buffer 隔离；
- KPool tail 语义；
- RNG 序列；
- K4..K7 尚未闭环的整模验证。

---

## 附录 A：三个提交的文件范围

### A.1 `03bd592`

主要新增/修改：

- `vllm_cl/worker/fused_decode.py`
- `vllm_cl/worker/fused_decode_graph.py`
- `vllm_cl/worker/fused_decode_sampling.py`
- `vllm_cl/kpool_speculative.py`
- `vllm_cl/patch/patch_eagle.py`
- `vllm_cl/patch/patch_rejection_sampler.py`
- `vllm_cl/worker/dlc_model_runner.py`
- `docs/mtp_dlc_graph.md`

### A.2 `af4232c`

主要新增/修改：

- `vllm_cl/worker/fused_decode_metadata.py`
- `vllm_cl/worker/fused_decode_readback.py`
- `vllm_cl/worker/gdn_spec_metadata.py`
- `vllm_cl/worker/fused_decode.py`
- `vllm_cl/worker/fused_decode_graph.py`
- `vllm_cl/kpool_speculative.py`
- `csrc/glm53_flash_mtp_decode_metadata.cpp`
- `csrc/kpool_commit.cpp`
- `vllm_cl/worker/dlc_model_runner.py`
- `docs/mtp_dlc_graph.md`

### A.3 `4ff7602`

主要修改：

- `vllm_cl/worker/fused_decode.py`
- `vllm_cl/worker/dlc_model_runner.py`
- `vllm_cl/patch/patch_mla_indexer.py`
- `docs/mtp_dlc_graph.md`

---

## 附录 B：关键术语

| 术语 | 含义 |
|---|---|
| fused decode graph | 把 target、sample/rejection、KPool commit、MTP drafting 收进一张固定图 |
| outer graph | 相对 MTP 内部 drafter graph 的外层融合图 |
| descriptor | 固定图捕获 key，通常包含 B、token 数、K、采样 profile |
| committed tokens | `accepted_drafts + 1`，包含本轮 target 输入 token |
| KPool commit | rejection 后恢复 tail 并 append accepted prefix 的 device 操作 |
| packed readback | 把 sampled/draft/count 合并后一次 D2H |
| native next_n | indexer 不 flatten，直接按 `next_n` query width 执行 |
| fallback | 条件不满足时回退原 target/MTP/KPool 路径 |

