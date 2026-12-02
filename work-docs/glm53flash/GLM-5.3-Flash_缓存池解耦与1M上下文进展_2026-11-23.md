# GLM-5.3-Flash 缓存池解耦与 1M 上下文进展

日期：2026-11-23  
范围：vLLM / vllm-cl / DLC KV cache 分配、KDA state pool、sparse MLA、KPool

## 1. 结论摘要

本轮完成了两级缓存解耦：

1. KDA/Mamba state pool 从全局 token block 数中解耦；
2. sparse MLA、KPool pool、KPool tail 也从同一个全局 token block pool 中解耦，
   每个 group 使用独立的 `BlockPool` 和独立的 block 数量。

最终在 `gpu_memory_utilization=0.95`、`N=820`、`max_num_seqs=1` 下，1M
上下文服务已实际启动成功：

```text
group_blocks=[4096, 4096, 2, 896, 896, ...]
total KV = 29.25 GiB
KDA = 15.75 GiB
GPU KV cache size = 1,048,576 tokens
Maximum concurrency = 1.00x
```

其中 `4096` 个 sparse MLA block 正好对应 sparse MLA kernel 的
`4096 × 256 = 1M token` 上限；KPool 和 KDA 不再共享/放大这个上限。

## 2. 解耦前的问题

之前只解耦了 KDA/Mamba state pool。sparse MLA、KPool pool、KPool tail 仍然：

- 共用同一个 `BlockPool`；
- 共用同一个 `num_blocks`；
- 在 worker 端按同一个 block 数分配物理 tensor。

1M 请求下，sparse MLA 约需要 4096 blocks，KPool 约需要 4096 blocks，
tail 1 block，KDA 约 896 blocks。旧的全局记账需要约 9000 个全局 block，
并且每个 token group 的物理 tensor 都按这个全局数放大，容量估算被推到
`43+ GiB`，在 0.95 的 `36.32 GiB` 下无法启动。

## 3. 已落地改动

### 3.1 vLLM 核心

- `KVCacheConfig.group_num_blocks`：记录每个 group 的独立 block 数；
- `KVCacheCoordinator`：每个 group 建独立 `BlockPool`；
- `KVCacheManager`：admission 改为逐 group 检查，不再先求和再对单个全局 pool 比较；
- `get_max_concurrency_for_kv_cache_config`：按每 group `blocks / required` 计算容量；
- `MambaManager`：引入每请求 checkpoint 上限，默认 4；
- `MambaSpec` / `CacheConfig` / CLI：新增
  `--mamba-prefix-checkpoint-max-per-request`。

关键位置：

- `vllm/vllm/v1/kv_cache_interface.py:1450`
- `vllm/vllm/v1/core/kv_cache_coordinator.py:103`
- `vllm/vllm/v1/core/kv_cache_manager.py:198`
- `vllm/vllm/v1/core/single_type_kv_cache_manager.py:2038`

### 3.2 vllm-cl / DLC

- `_get_kv_cache_config_from_groups()` 为 GLM5 识别四类 group：
  sparse MLA、KPool pool、KPool tail、KDA；
- 分别计算 sparse/KPool/tail/KDA 的 block 数和内存预算；
- worker 按 group 独立的 block 数分配 cache 形状；
- 修复 KPool tail 池的 null-block bug：tail 池至少需要
  `max_num_seqs + 1` 个 block（null block + 每请求 scratch）。

关键位置：

- `vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py:613`
- `vllm-cl/vllm_cl/patch/patch_kv_cache_utils.py:689`
- `vllm-cl/vllm_cl/worker/dlc_model_runner.py:7447`

## 4. N=820 的由来

1M 输入、80% prefix-cache 命中时，需要覆盖最近 20%：

```text
tail = 1,048,576 × 20% = 209,715.2 tokens
N = ceil(tail / 256) = 820
```

因此最终长上下文验证使用：

```text
--mamba-prefix-checkpoint-max-per-request 820
--prefix-cache-retention-interval 256
```

`N=820` 加上 pinned/baseline 余量并按 128-block 对齐后，KDA 实际为
`896 blocks/层`，占 `15.75 GiB`。

## 5. 功能与性能结果

### 5.1 短请求

```text
1+1 短请求：1.09 s 返回
```

### 5.2 32K cold/hot

| 负载 | TTFT | TPOT | MTP acceptance |
|---|---:|---:|---:|
| 32K cold | 79.77 s | 55.16 ms | 68.52% |
| 32K hot | 1.109 s | 64.41 ms | 48.44% |

32K hot 命中约 31.7K token，TTFT 从约 `79.8 s` 降到 `1.11 s`，说明独立
sparse/KPool/tail/KDA pool 与 prefix cache 路径均可工作。

### 5.3 random 1K / 128 out

| 指标 | 值 |
|---|---:|
| TTFT | 854.71 ms |
| TPOT | 51.12 ms |
| acceptance | 74.04% |
| acceptance length | 2.48 |
| output throughput | 17.42 tok/s |

## 6. 吞吐判读

按 `target_step ≈ TPOT × acceptance_length` 折算：

| 场景 | acceptance length | TPOT | target step |
|---|---:|---:|---:|
| 160K 32K hot（历史 100% acceptance） | 3.00 | 41.06 ms | ≈123.2 ms |
| 1M random 1K | 2.48 | 51.12 ms | ≈126.8 ms |
| 1M 32K hot | 1.97 | 64.41 ms | ≈126.9 ms |

1M/N=820 的 target step 只比 160K 慢约 3%。输出吞吐差异主要来自
acceptance length 从 3.0 降到 2.0–2.5，不是 decode kernel 本身变慢。
历史上 `prefix_repetition` 的 100% acceptance 是重复前缀负载特性，不能作为
真实吞吐基线。

## 7. 验证与测试状态

- vLLM 定向测试：`55 passed`
- vllm-cl 定向测试：`11 passed, 10 subtests passed`
- `ruff check`：通过
- 1M 服务：启动成功，短请求、32K cold/hot 正常
- 服务验证后已停止，硬件已 soft reset

本次未完成：

- 完整 1M 生成请求；
- C8 长上下文（当前 N=820/FP32 只适合 C1）；
- AIME26 回归；
- KDA recurrent BF16；
- 512K/768K 在最终解耦版本下的独立复测（容量估算已满足，但未单独跑）。

## 8. 当前限制

- 1M 仅支持 `max_num_seqs=1`；
- KDA 仍占 `15.75 GiB`，C8 会按并发成倍放大；
- sparse MLA kernel 仍限制单个 sparse MLA tensor 不超过 1M token；
- 代码改动尚未提交 commit。

## 9. 关联文档

- `work-docs/glm53flash/GLM-5.3-Flash_缓存容量问题研究_2026-11-23.md`
- `work-docs/glm53flash/GLM-5.3-Flash_后续优化工作计划_2026-11-21.md`
- `work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_模型服务使用指南_2026-10-23.md`
