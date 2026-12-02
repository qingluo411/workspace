# GLM-5.3-Flash 三算子优化接入与验证

日期：2026-11-21  
范围：`DLC_Custom_Kernel`、`pytorch`、GLM-5.3-Flash 模型服务  
目标：接入并验证 `kda_recurrent_decode`、`mhc_pre` 和 GLM5 sparse attention 的
远端优化分支

## 1. 结论摘要

- 三个远端优化已完成定向接入，未整分支 merge，避免带入数百个无关提交。
- 算子级验证全部通过：KDA **18/18**、`mhc_pre` **2/2**、sparse attention
  相关 **8 组 / 106 cases** 全部 PASS。
- 新增 sparse 4,096 specialization 已通过真实 PyTorch dispatch 验证；kernel log
  确认实际启动
  `custom_sparse_attention_kv_cache_nope_bf16_h8_topk2176_n1048576_s4096`，
  对 CPU 参考最大误差 `5.89e-4`，xys0/xys1 cycle 均为 **81,700**。
- 发布候选配置 `MTP=2 + FULL_DECODE_ONLY graph + prefix-cache +
  async-scheduling` 启动和请求正常；4,345-token prompt 首次约 **10.93 s**，
  相同前缀第二次约 **1.70 s**。
- prefix cache 指标确认命中：累计 `prefix_cache_queries=3418`、
  `prefix_cache_hits=1280`；1,578-token 重复请求时延从 **4.32 s** 降到 **1.22 s**。
- 8 并发随机负载 **8/8 成功**，无 NaN、无卡死；结束后 8 卡均为
  `Halted/PASS`。
- 重要限制：当前 `max-model-len=131072`、`gpu-memory-utilization=0.85` 下
  KV cache 为 **156,847 tokens**，模型会选 `_n204800` sparse kernel，不会触发
  新增的 `_n1048576_s4096` 分支。后者本次通过 direct-op 测试覆盖，未通过真实服务
  KV pool 触发。

## 2. 接入分支与提交

### 2.1 `DLC_Custom_Kernel`

分支：`feat/operator-perf-20261121`  
基线：`release-glm53flash-3` `a276dc22e`

| 本地提交 | 来源 | 内容 |
|---|---|---|
| `6997b9868` | `jinxing_perf_8553_261120` | KDA recurrent decode QKV 预取、Dv=128 8-subcore fast path |
| `c13a91839` | `jinxing_perf_8560_261120` | `mhc_pre` vector mul + reduce-sum、DMA 优化 |
| `563853b93` | `sparse_decode` `3b9c6f33b` | staging decode batched source-map attention |
| `5936b8021` | `sparse_decode` `feebfba0d` | 新增 `h8/topk2176/n1048576/s4096` sparse decode kernel |

### 2.2 `pytorch`

分支：`feat/operator-perf-20261121`  
基线：`fix/async-h2d-caller-stream` `9cef9432de`

| 本地提交 | 来源 | 内容 |
|---|---|---|
| `d1633bd36f` | `sparse_decode` `174075e669` | 增加 GLM5 sparse attention 的 `use_sort4096` dispatch 条件 |

## 3. 构建与环境

- LLVM 已重建，`DLC_TPU_VERSION=2`，目标为 TYD。
- `DLC_Custom_Kernel` 已重建并安装
  `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`。
- kernel library 加载计数为 **2771 kernels**。
- `pytorch` 已重建 `libtorch_dlc.so` / `libtorch_cpu.so`。
- `syntests` 已重建，定向用例可执行。

## 4. 算子级验证

统一执行方式：

```bash
cd /root/workspace/DLC_Custom_Kernel
export LD_LIBRARY_PATH=/usr/local/chipltech/dlccl/lib:/usr/local/chipltech/simulator/lib:/usr/local/chipltech/synapse/lib:/root/workspace/DLC_Custom_Kernel/build:$LD_LIBRARY_PATH
export CUSTOM_KERNEL_PATH=/usr/local/chipltech/synapse/lib
export DLC_TPU_VERSION=2
./build/syntests/syntests -t <test_name>
```

### 4.1 KDA `dlc_kda_recurrent_decode`

结果：**18/18 cases PASS**。

覆盖：

- `Dv=128` 与 `Dv=64`；
- `B/N/H = 1/1/1、2/4/2、2/6/2、1/8/4` 等形状；
- 无 accepted token、MTP snapshot/accepted-token 路径；
- 新增 token-state-pages 路径，包含 `B=2/num_tokens=2`、`B=4/num_tokens=4`；
- out 与 recurrent state 均对 CPU reference 检查通过。

新增的 token-state-pages 测试同时验证了：

- 初始 state 从 `state_indices[accepted-1]` 指定页加载；
- 每个 token 后按 page map 写回 checkpoint state；
- `Dv=128` 和 `Dv=64` 两条路径。

观察：kernel 当前用 `state_indices.shape[1] == B` 判定 token-state-pages，而 vLLM
侧文档形状为 `[batch, num_spec]`。因此只有 `num_spec == batch` 时该分支才会命中，
其他常见组合走 snapshot 路径。本次两条路径均已验证，但建议后续确认该触发条件是否
符合设计意图。

### 4.2 mHC `mhc_pre`

结果：**2/2 cases PASS**。

- `T=1, H=4096`、`T=20, H=4096`；
- `post_mix`、`comb_mix`、`layer_input` 三路输出均通过阈值检查。

### 4.3 Sparse attention

执行了 8 个相关测试入口，共 **106 cases PASS**：

| 测试 | 结果 |
|---|---:|
| `sparse_attention_kv_cache_bf16` | 63 PASS |
| `sparse_attention_kv_cache_nope_bf16` | 30 PASS |
| `sparse_attention_stage_decode_bf16_batched` | PASS |
| `sparse_attention_stage_decode_bf16_large_cache` | PASS |
| `sparse_attention_stage_decode_bf16_topk2048` | 2 PASS |
| `sparse_attention_stage_decode_bf16_topk256` | 5 PASS |
| `sparse_attention_stage_prefill_bf16_selection` | 2 PASS |
| `sparse_attention_stage_prefill_bf16_max_chunk` | 2 PASS |

其中 `kv_cache_nope_bf16` 覆盖 `head_dim=512`、`h8`、`topk2176` 和
`n1048576` 专项组合。

### 4.4 新增 sparse kernel 的真实 dispatch 验证

测试脚本：`/tmp/test_sparse_dispatch2.py`（临时验收脚本）

输入：

- `query=[1,8,512]` BF16；
- `kv_cache=[1048576,512]` BF16；
- `topk_indices=[1,2176]` INT32；
- `kv_lora_rank=512`；
- `return_softmax_lse=True`，LSE dtype FP32。

结果：

- CPU reference 对比 PASS；
- out 最大绝对误差 **5.8946e-4**；
- kernel log 确认启动
  `custom_sparse_attention_kv_cache_nope_bf16_h8_topk2176_n1048576_s4096`；
- `xys0_cycle=81,700`、`xys1_cycle=81,676`，约 **54.5 us**（按 1.5 GHz）。

## 5. 模型级验证

### 5.1 启动配置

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

vllm serve /data/models/GLM-5.3-Flash-Mix \
  --served-model-name GLM-5.3-Flash-Mix \
  --language-model-only --dtype bfloat16 \
  --max-model-len 131072 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --block-size 256 --tensor-parallel-size 8 --gpu-memory-utilization 0.85 \
  --trust-remote-code --port 18005 \
  --enable-prefix-caching --mamba-cache-mode align --async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kernel-config '{"enable_jit_warmup": false}'
```

服务启动日志：

- `Application startup complete`；
- KV cache **156,847 tokens / 1,430 blocks**；
- `FULL_DECODE_ONLY` graph capture 完成；
- MTP drafter / proposer cache 初始化正常。

### 5.2 正确性与 prefix cache

| 场景 | 结果 |
|---|---|
| 基础问答 greedy 请求 | 正常返回；数学题最终答案为 `18`，与题目一致 |
| 1,578-token 相同前缀重复 | 首次 4.317 s，第二次 1.217 s；输出一致 |
| 4,345-token prompt 首次 | 10.926 s |
| 4,345-token prompt 相同前缀第二次 | 1.703 s；输出一致 |
| prefix cache 指标 | `queries=3418`、`hits=1280`，命中率约 37.4% |

说明：重复请求的 `usage.prompt_tokens_details` 为 `null`，但服务端指标和时延下降
均确认 prefix cache 已命中。

### 5.3 并发与 MTP

8 并发随机负载，`256 input / 32 output`：

| 指标 | 结果 |
|---|---:|
| 成功请求 | **8/8** |
| Benchmark duration | 11.36 s |
| Output throughput | 22.54 tok/s |
| Mean TTFT | 4.765 s |
| Mean TPOT | 183.85 ms |
| MTP acceptance rate | 60.43% |
| MTP acceptance length | 2.21 |

自然语言短请求的 MTP 指标为 acceptance rate **81.2%–98.1%**、mean acceptance
length **2.62–2.96**。

另执行了 `1024 input / 128 output` 单请求随机负载 smoke：请求成功，但随机 token
序列导致 MTP acceptance rate 仅 **0.40%**、TPOT 约 **531 ms**，不代表自然语言
发布性能，仅用于确认不崩溃和长 decode 可完成。

## 6. 关键发现

### 6.1 新增 sparse 1048576 specialization 未被真实服务触发

当前发布配置下 KV cache 仅 **156,847 tokens**。PyTorch dispatch 会将
`sparse_attention_max_tokens` 解析为 `204800`，因此模型实际走
`_h8_topk2176_n204800`，不会满足新 kernel 的
`sparse_attention_max_tokens == 1048576` 条件。

本次通过 direct-op 测试已完整验证新 kernel 的数值和 dispatch，但“真实模型 KV
pool 触发新 specialization”仍未覆盖。若后续要在模型服务中验证，需要把 KV cache
规模提升到 **>262,144 tokens**；按当前 `131072 / 0.85` 的内存余量无法达到。

### 6.2 性能结论需要区分自然语言与随机 token

随机 token 请求会让 MTP 接受率显著下降，使 TPOT 大幅变差。发布性能对比应使用固定
自然语言数据集或固定的真实 prompt 集，不能使用纯随机 token 的 acceptance/TPOT
作为结论。

## 7. 证据文件

- KDA：`/tmp/syntest_kda_final.log`
- mHC：`/tmp/syntest_mhc_pre.log`
- sparse syntests：`/tmp/syntest_sparse_attention.log`
- sparse direct-op：`/tmp/test_sparse_dispatch2.log`
- sparse kernel log：`/tmp/synops_test2/syn_2180171.ansi`
- 模型服务日志：`/tmp/glm53_three_ops_service.log`
- 基础请求：`/tmp/test_glm53_ops.out`
- 4K 长 prompt：`/tmp/test_glm53_long.out`
- 8 并发 benchmark：`/tmp/glm53_three_ops_c8.log`、`/tmp/glm53_three_ops_c8.json`
- 单请求随机 benchmark：`/tmp/glm53_three_ops_c1.log`、`/tmp/glm53_three_ops_c1.json`

## 8. 当前状态与后续

- 三个算子的 kernel 改动已接入 kernel `feat/operator-perf-20261121` 分支。
- sparse 的 pytorch dispatch 改动已接入 pytorch
  `feat/operator-perf-20261121` 分支。
- KDA syntest 已新增 token-state-pages 覆盖，当前为未提交工作区改动。
- 模型级发布候选配置通过启动、基础请求、prefix cache、4K prompt、8 并发和
  MTP=2 回归，无 NaN、无卡死。
- 待确认事项：sparse `1048576_s4096` 在真实服务中的可达配置，以及 KDA
  token-state-pages 的触发条件是否符合框架设计。

