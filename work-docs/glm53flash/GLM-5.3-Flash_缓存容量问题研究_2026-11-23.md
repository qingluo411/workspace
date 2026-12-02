# GLM-5.3-Flash 缓存容量问题研究

日期：2026-11-23  
范围：`vllm-cl` DLC KV cache 分配、KDA Mamba state pool、KPool tail/pool、sparse MLA

## 1. 结论

当前缓存容量问题的主因与怀疑方向基本一致，但更准确地说是：

**34 个 KDA 层的 conv/recurrent state pool 按全局 KV block 数分配，导致约 25 GiB KV 内存被 KDA 状态池占用，挤占了 sparse MLA token cache。**

当前 29.93 GiB KV 预算的估算拆分：

| 缓存 | 层数 | 单 block/层 | 1430 blocks 总量 | 占 KV 预算 |
|---|---:|---:|---:|---:|
| KDA state pool | 34 | 555,008 B ≈ 0.529 MiB | **25.13 GiB** | **84.7%** |
| KPool pool | 11 | 32,768 B = 32 KiB | 0.48 GiB | 1.6% |
| KPool tail | 11 | 4,096 B = 4 KiB | 0.06 GiB | 0.2% |
| sparse MLA | 11 | 262,144 B = 256 KiB | 3.84 GiB | 13.0% |
| 合计 | — | — | ≈29.51 GiB | 100% |

服务启动日志当前为：

```text
Available KV cache memory: 29.93 GiB
GPU KV cache size: 161,013 tokens, 1,430 blocks
Maximum concurrency for 160,000 tokens per request: 1.01x
```

所以不是 KPool tail 或 KPool pool 占了大头，而是 **KDA recurrent/conv state pool** 占了大头。

## 2. 根因证据

### 2.1 KDA state pool 使用了全局 num_blocks

DLC runner 分配 Mamba state 时：

```python
kv_caches[layer_name] = allocate_mamba_cache(
    kv_cache_spec, kv_cache_config.num_blocks, self.device
)
```

位置：`vllm-cl/vllm_cl/worker/dlc_model_runner.py:7453`。

这里 `kv_cache_config.num_blocks=1430` 是 token-cache 的全局 block 数，但 align 模式下 KDA 每请求实际只需要少量物理状态页。

### 2.2 align 模式每请求最多只需要少量 KDA 物理页

`MambaManager.get_num_blocks_to_allocate()` 在 align 模式下有：

```python
physical_block_cap = 1 + int(has_partial_hit) + checkpoint_block
if not blocks_allocated or checkpoint_block:
    physical_block_cap += self.num_speculative_blocks
num_new_blocks = min(num_new_blocks, physical_block_cap)
```

位置：`vllm/vllm/v1/core/single_type_kv_cache_manager.py:1796`。

因此单请求 KDA 物理页上限约为：

```text
1（当前状态） + 1（partial hit） + 1（checkpoint） + 2（MTP spec） = 5
```

当前 `max_num_seqs=8` 时，理论最多约 `8 × 5 = 40` 个 KDA 物理页/层。实际分配却给了 `1430` 个，约 **35.8 倍**冗余。

### 2.3 KDA page 的组成

KDA 单页：

- conv state：`3072 × 5 × 2B = 30,720 B`
- recurrent state：`8 × 128 × 128 × 4B = 524,288 B`
- 合计：`555,008 B ≈ 0.529 MiB`

recurrent FP32 state 占单页的 **94.5%**。34 层 × 1430 页：

```text
34 × 1430 × 555,008 B = 26.98 GB ≈ 25.13 GiB
```

### 2.4 内存预算本身也把这个放大计入了每 block 成本

`_get_kv_cache_config_from_groups()` 用所有层的 `_dlc_physical_page_size_bytes(spec)` 求和得到 `bytes_per_block`：

```python
bytes_per_block = sum(
    _dlc_physical_page_size_bytes(spec) * block_multiplier
    for _, spec, block_multiplier in per_layer_specs
)
num_blocks = available_memory // bytes_per_block
```

位置：`vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py:434`。

因此 KDA 页被当成每 token block 都会增长的缓存成本，`num_blocks` 被压到 1430；随后 KDA runner 又按这个 `num_blocks` 分配状态池，形成闭环。

### 2.5 `--mamba-ssm-cache-dtype bfloat16` 当前对 KDA 无效

实测加入：

```bash
--mamba-ssm-cache-dtype bfloat16
```

后，KV cache 仍然是：

```text
GPU KV cache size: 161,013 tokens, 1,430 blocks
```

原因是 GLM5 KDA override 没有把 `mamba_ssm_cache_dtype` 传进 dtype 计算：

`vllm/vllm/models/glm5next/common/kda.py:181`

```python
return MambaStateDtypeCalculator.kda_state_dtype(
    self.model_config.dtype, self.cache_config.mamba_cache_dtype
)
```

第三个参数 `mamba_ssm_cache_dtype` 未传入，所以 recurrent state 仍为 FP32。

## 3. 解决方案

### 3.1 推荐方案：KDA state pool 与 token block 数解耦

核心目标：

```text
KDA state pool = 固定小池（按 max_num_seqs 和 spec/checkpoint 估算）
token cache = 按剩余显存分配 num_blocks
```

建议的 KDA 物理页数：

```text
mamba_blocks = 1
             + max_num_seqs × (2 + num_speculative_blocks + num_prefill_checkpoint_blocks)
             + prefix_cache_reserve
```

当前 `max_num_seqs=8`、`num_spec=2`、`checkpoint=1`：

- 理论下限：`1 + 8 × 5 = 41`
- 建议保守值：`64` 或 `128` 页/层

对应 KDA 内存：

| KDA blocks/层 | KDA 总量 | 占 29.93 GiB |
|---:|---:|---:|
| 64 | 1.12 GiB | 3.7% |
| 96 | 1.69 GiB | 5.6% |
| 128 | 2.25 GiB | 7.5% |
| 256 | 4.50 GiB | 15.0% |

采用 128 blocks 时，KDA 从 `25.13 GiB` 降到 `2.25 GiB`，释放约 **22.9 GiB**。按当前 MLA/KPool 每 token block 约 `3.1 MiB` 估算，可把 token cache 从 1430 blocks 提升到约 8800 blocks，足以覆盖 1M 上下文（模型单请求上限 1,048,576）。

实现上需要解决一个关键问题：当前 Mamba 的 block ID 来自共享全局 BlockPool，可能落在 `[0, 1430)` 的任意位置，不能直接把物理池缩小到 128 个而不做映射。

建议两种实现路径：

1. **独立 Mamba BlockPool / 独立物理槽管理器**
   - MambaManager 使用自己的小 BlockPool；
   - attention/KPool/sparse MLA 继续使用大 token BlockPool；
   - 调度 admission 分别计算两类 pool 的可用量。
   - 这是最干净的方向，但需要改 coordinator、admission 和 preemption 记账。

2. **全局 logical block ID + KDA physical slot 映射**
   - 保留共享 BlockPool 和现有调度语义；
   - MambaManager 维护 `logical_block_id -> physical_slot` 映射；
   - runner 构造 KDA block table 时输出 physical slot；
   - 需要保证所有 KDA 层使用同一映射，并在 free/preempt/prefix-cache 时正确释放槽位。
   - 改动集中在 Mamba manager + runner metadata，风险比独立 pool 小一些。

同时需要修改缓存预算：

```text
token_cache_budget = total_kv_budget - kda_fixed_reservation
num_blocks = token_cache_budget // (bytes_per_block_of_MLA_KPool_tail)
```

KDA 不再参与每 token block 成本线性放大。

### 3.2 短期方案：先启用 KDA recurrent BF16

先修正 GLM5 KDA override，把 `mamba_ssm_cache_dtype` 传入 dtype 计算，然后测试 `--mamba-ssm-cache-dtype bfloat16`。

预计效果：

- KDA page：`555,008 B -> 292,864 B`
- KDA 总量：`25.13 GiB -> 13.26 GiB`
- 释放约 `11.9 GiB`
- token blocks 可从 1430 提升到约 2200–2400，160K 单请求余量明显增加，但距离 1M 仍有差距。

风险：

- recurrent state 从 FP32 降到 BF16，可能影响长上下文精度和 greedy 输出稳定性；
- 必须跑 AIME、prefix cold/hot、长上下文和 MTP 接受率回归。

该方案适合作为短期验证或过渡，不应替代 KDA 池解耦。

### 3.3 不建议的方向

- 只调 `gpu-memory-utilization`：能增加几 GiB，但 KDA 仍按全局 block 数放大，收益有限。
- 只减小 `max-model-len`：绕开问题，不解决缓存结构。
- 优化 KPool tail/pool：两者合计约 `0.54 GiB`，不是主要矛盾。
- 直接缩小 KDA 物理池但不做 block ID 映射：会导致 block ID 越界或状态串用，不能上线。

## 4. 实施顺序

1. **诊断硬化**
   - 在启动日志输出每类 cache 的 layers、page bytes、blocks、总 GiB 和占比；
   - 增加 `KDA fixed reservation + token cache budget` 的显式日志。

2. **短期 BF16 验证**
   - 修正 GLM5 KDA `get_state_dtype()`；
   - 用 160K 长上下文和 AIME 验证精度；
   - 记录 KV block 数和实际上下文容量。

3. **KDA 物理池原型**
   - 先选一种映射方案（独立 BlockPool 或 physical slot map）；
   - 以 128 blocks/层为初始值；
   - 验证 prefill、decode、MTP rejection、prefix cache、preempt/free。

4. **长上下文验收**
   - 160K、512K、1M 单请求；
   - C1/C2/C8，prefix cold/hot；
   - 记录 KV block 数、TTFT、TPOT、显存峰值、AIME 和输出一致性。

## 5. 当前证据文件

- 服务启动日志：`/root/workspace/log/glm53_p1b_final_mtp_service_20261123.log`
- 分配代码：`vllm-cl/vllm_cl/worker/dlc_model_runner.py:7453`
- Mamba align block 上限：`vllm/vllm/v1/core/single_type_kv_cache_manager.py:1796`
- 缓存预算计算：`vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py:434`
- KDA dtype override：`vllm/vllm/models/glm5next/common/kda.py:181`
- KDA/budget 实测：`/root/workspace/log/cache_bf16_probe_20261123/service.log`

## 6. 2026-11-23 固定 checkpoint 上限落地验证

在“KDA 独立 state pool”解耦之后，进一步把池子大小从
`max_model_len / block_size` 改为按每请求常驻状态数估算。

### 6.1 新增配置

```bash
--mamba-prefix-checkpoint-max-per-request 4
```

默认值为 `4`，语义为：

- 每个请求最多保留最新 4 个周期 checkpoint；
- 最新 replay boundary、shared-prefix junction 等语义位点仍然强制保留；
- `0` 表示只保留语义位点；
- `None` 表示不限制，回退到旧的 `max_model_len` 预留方式。

实现上不是简单丢弃已经缓存的 block，而是把服务级
`prefix_cache_retention_interval` 收敛为请求级间隔：

```text
request_interval = ceil(ceil(prompt_tokens / N) / block_size) * block_size
```

因此 160K prompt、N=4 时，周期位点间隔约为 40,192 token，最多保留 4 个周期
checkpoint；`prefix_cache_retention_interval=0` 仍然保持“只看语义位点”。

### 6.2 新的物理池公式

旧公式：

```text
needed = max(1 + max_num_seqs * per_req,
             ceil(max_model_len / block_size) + per_req + 64)
```

新公式（`mamba_cache_mode=align` 且 N 有限时）：

```text
per_req = 2 + num_speculative_blocks + num_prefill_checkpoint_blocks
          + 1 + N + 2
needed = 1 + max_num_seqs * per_req + 16
```

按当前 GLM5 配置 `max_num_seqs=8`、`num_speculative_blocks=2`、
`num_prefill_checkpoint_blocks=1`、`N=4`：

```text
per_req = 12
needed = 1 + 8 * 12 + 16 = 113
向上取整到 128 blocks/层
```

### 6.3 实测结果

启动配置为 `max-model-len=160000`、`max-num-seqs=8`、MTP `num_spec=2`、
`--prefix-cache-retention-interval 256`、`--mamba-prefix-checkpoint-max-per-request 4`。

服务日志：

```text
DLC cache budget:
total=15.94 GiB
mamba_blocks=128
mamba_reserved=2.25 GiB
token_blocks=4096
token_per_block=3.422 MiB
sparse_mla_cap=4096
by_kind={'kda_state': 2.25, 'kpool_pool': 1.5,
         'kpool_tail': 0.188, 'sparse_mla': 12.0}

GPU KV cache size: 461,196 tokens, 4,096 blocks
Maximum concurrency for 160,000 tokens per request: 2.88x
```

KDA 从解耦后的 `13.50 GiB / 768 blocks` 降到 `2.25 GiB / 128 blocks`，总 KV
预算从约 `27.18 GiB` 降到 `15.94 GiB`，为更高 `max-model-len` 留出了约
11 GiB 余量。160K 下 token blocks 仍受 sparse MLA 的 1M-token 上限约束，
保持 4096 blocks。

| 负载 | TTFT | TPOT | MTP acceptance | 结果 |
|---|---:|---:|---:|---|
| 32K cold | 80.09 s | 41.42 ms | 100% | 成功 |
| 32K hot | 1.10 s | 41.06 ms | 100% | 成功 |
| 64K cold | 104.00 s | 45.03 ms | 100% | 成功 |
| 128K cold | 364.05 s | 43.81 ms | 100% | 成功 |
| 128K hot | 2.58 s | 40.70 ms | 100% | 成功 |

64K/128K 未再出现此前小池子实验中的 acceptance 0 或乱码；32K/128K 同 prompt
重发均命中 prefix cache，说明固定 N 上限没有破坏可复用的最新语义位点。

### 6.3.1 acceptance 100% 的判读

`prefix_repetition` 负载的 acceptance 100% 不能直接外推为模型正常水平。该负载
前缀高度重复，MTP draft 很容易全部猜中；验收时必须补自然语言 prompt。

本次补充验证：

- 自然语言短/中 prompt：累计 `accepted/draft = 593/948 ≈ 62.6%`；
- 10,385-token needle：正确回答 `7391`；
- 30,595-token needle：正确回答 `8642`；
- 自然语言输出在 `reasoning_effort=low` 下会先输出 reasoning，再在 `</think>`
  后给出中文最终答案。

模型的 `chat_template.jinja` 在 `add_generation_prompt` 时固定预填 `<think>`，
默认 `reasoning_effort=max`。因此短 `max_tokens` 请求看起来只输出了英文推理，
并不代表生成损坏；需要用足够 `max_tokens`，或配置兼容的 reasoning parser 将
`reasoning_content` 与最终 `content` 分离。

### 6.4 代码位置

- 配置：`vllm/vllm/config/cache.py`
- CLI：`vllm/vllm/engine/arg_utils.py`
- MambaSpec 字段：`vllm/vllm/v1/kv_cache_interface.py`
- 请求级间隔上限：`vllm/vllm/v1/core/single_type_kv_cache_manager.py`
- 物理池估算：`vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py`

当前验证覆盖到 128K；160K 单请求和 C8 并发、AIME26 仍需在发布前补跑。

## 7. N=820 与 0.95 显存验证（2026-11-23）

> 注意：本节 7.1–7.4 是 **token group 尚未解耦** 时的中间结论。后续已完成
> sparse MLA / KPool pool / KPool tail 的独立 block pool 改造，1M 服务已在
> `N=820 + 0.95` 下启动成功，最终结果见第 8 节。

目标负载为 1M 输入、80% prefix-cache 命中，即需要覆盖最近 20%（约 200K token）
的 256-token checkpoint。按 `N = ceil(209,715 / 256) = 820` 设置。

### 7.1 中间结论：token group 未解耦时 1M 在 FP32 / 0.95 下仍不够

启动参数：

```text
max_model_len=1048576
max_num_seqs=1
gpu_memory_utilization=0.95
mamba_prefix_checkpoint_max_per_request=820
```

启动失败，容量检查结果：

```text
To serve at least one request with the model's max seq len (1048576),
43.13 GiB KV cache is needed, which is larger than the available
KV cache memory (36.32 GiB). Based on the available memory, the
estimated maximum model length is 787710.
```

因此当前 FP32 KDA + N=820 下，0.95 也只能到约 787K；1M 还差约 6.8 GiB。

### 7.2 508K 配置可以启动

将 `max_model_len` 降到 `520192` 后启动成功：

```text
DLC cache budget:
total=29.43 GiB
mamba_blocks=896
mamba_reserved=15.75 GiB
token_blocks=4096
token_per_block=3.422 MiB
by_kind={'kda_state': 15.747, 'kpool_pool': 1.5,
         'kpool_tail': 0.188, 'sparse_mla': 12.0}

GPU KV cache size: 503,118 tokens, 4,096 blocks
Maximum concurrency for 520,192 tokens per request: 0.97x
```

`N=820` 加上 `2` 个 pinned 余量和 baseline 后，按 128-block 对齐得到
`mamba_blocks=896`；KDA 占 `15.75 GiB`。520K 单请求还差一点容量
（`0.97x`），但 32K 验证不受影响。

### 7.3 32K cold/hot

| 负载 | TTFT | TPOT | MTP acceptance |
|---|---:|---:|---:|
| 32K cold | 79.98 s | 52.03 ms | 71.15% |
| 32K hot | 1.11 s | 57.22 ms | 64.29% |

服务端累计 prefix-cache 指标：

```text
prefix_cache_queries_total = 64,024
prefix_cache_hits_total    = 31,744
```

两次请求各约 32K，第二次命中约 31.7K token，符合预期；hot TTFT 从约
`79.98 s` 降到 `1.11 s`。另外 10,375-token needle 测试正确回答 `2468`，
说明 N=820 配置下长上下文输出正常。

### 7.4 中间结论（token group 解耦前）

- N=820 可以按预期形成约 200K token 的尾部 checkpoint 覆盖；
- 32K cache hit 正常，输出正常；
- 1M 在 FP32 KDA + 0.95 下仍不可行，容量上限约 787K；
- 若必须支持 1M，需要继续降低 KDA 单页成本（优先 BF16 recurrent）、降低 N，
  或进一步优化 token cache；单纯把 `gpu_memory_utilization` 提到 0.95 不够。

## 8. token group 解耦后的最终结果（2026-11-23 最终）

### 8.1 解耦边界

之前只解耦了 **KDA/Mamba state pool**；sparse MLA、KPool pool、KPool tail 仍共用一个
`block_pool` 和同一个 `num_blocks`。这会让 sparse MLA 的 1M token 上限错误地约束
整个 token block 空间。

本次新增 `KVCacheConfig.group_num_blocks`，每个 group 独立：

- 独立 `BlockPool`；
- 独立 block 数量；
- admission/preemption 逐 group 检查；
- worker 逐 group 分配物理 cache 形状。

### 8.2 1M 实际启动结果

配置：

```text
max_model_len=1048576
max_num_seqs=1
gpu_memory_utilization=0.95
mamba_prefix_checkpoint_max_per_request=820
```

启动成功：

```text
group_blocks=[4096, 4096, 2, 896, 896, ...]
total KV = 29.25 GiB
mamba_blocks=896
KDA = 15.75 GiB
sparse_mla = 12.0 GiB
kpool_pool = 1.5 GiB
kpool_tail = 0.0 GiB

GPU KV cache size: 1,048,576 tokens
Maximum concurrency for 1,048,576 tokens per request: 1.00x
```

相比旧的全局 block 记账，`num_blocks` 不再同时放大 sparse MLA、KPool 和 tail；
`4096` 个 sparse MLA block 正好对应 kernel 的 `4096 × 256 = 1M token` 上限。

### 8.3 功能与性能验证

| 负载 | TTFT | TPOT | acceptance |
|---|---:|---:|---:|
| 短请求 1+1 | 1.09 s | — | — |
| random 1K / 128 out | 0.855 s | 51.12 ms | 74.04% |
| 32K cold | 79.77 s | 55.16 ms | 68.52% |
| 32K hot | 1.109 s | 64.41 ms | 48.44% |

32K hot 命中约 31.7K token，TTFT 从约 `79.8 s` 降到 `1.11 s`。短请求和长上下文
均正常返回。

### 8.4 吞吐判读

按 `target_step ≈ TPOT × acceptance_length` 折算：

| 场景 | acceptance length | TPOT | target step |
|---|---:|---:|---:|
| 160K 32K hot（历史 100% acceptance） | 3.00 | 41.06 ms | ≈123.2 ms |
| 1M random 1K | 2.48 | 51.12 ms | ≈126.8 ms |
| 1M 32K hot | 1.97 | 64.41 ms | ≈126.9 ms |

1M/N=820 的 target step 只比 160K 慢约 3%；输出吞吐差异主要来自 acceptance
length 从 3.0 降到 2.0–2.5。历史上 `prefix_repetition` 的 100% acceptance 不能
作为真实吞吐基线。

### 8.5 当前限制

- 1M 仅验证 `max_num_seqs=1`；C8 长上下文仍不可行；
- 完整 1M 生成、AIME26、C8 和 BF16 KDA 尚未验证；
- 1M 下 KDA 仍占 `15.75 GiB`，BF16 可进一步降低；
- 代码改动尚未提交 commit。

详细代码文件和测试记录见
`work-docs/glm53flash/GLM-5.3-Flash_缓存池解耦与1M上下文进展_2026-11-23.md`。
