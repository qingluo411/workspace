# [Operator Request] GLM-5.3-Flash KDA chunk prefill 长上下文优化

## 需求类型

已有算子性能优化

## 优先级

P1

## 算子名称

- Python/ATen：`torch.dlc_kda_chunk_prefill`
- Kernel：`custom_dlc_kda_chunk_prefill`

## 背景

GLM-5.3-Flash 有 34 个 KDA linear-attention 层。64K prompt、TP8、MTP=2、
prefix cache 开启时，`custom_dlc_kda_chunk_prefill` 是 prefill 的第二热点。

## 实测性能

### A：冷 prefill，prefix 0%，suffix 64K

- KDA chunk prefill 累计时间：**48.87 s**
- prefill 总时间：约 **189.5 s**
- cycles 占比：**25.79%**
- kernel 次数：**544**
- 单次平均耗时约 **89.8 ms**

### B：热 prefill，prefix 90%，suffix 6.4K

- KDA chunk prefill 累计时间：**5.09 s**
- prefill 总时间：约 **22.6 s**
- cycles 占比：**22.54%**
- kernel 次数：**68**
- 单次平均耗时约 **74.8 ms**

prefix cache 已将 token 数降低约 10x，但单次 kernel 耗时只下降约 17%，需要进一步优化
长上下文下的内部循环、状态读写和 checkpoint 处理。

## 典型调用形状

64K prefill、TP8、单卡本地 head 数 8 时观测到：

```text
q/k/v/raw_g: BF16 [128, 8, 4096]
beta_logits: BF16 [8, 4096]
a_log:       FP32 [8]
g_bias:      FP32 [128, 8]
initial_state: FP32 [128, 128, 8]
query_start_loc: INT32 [2]
out:         BF16 [128, 8, 4096]
chunk_size:  64
```

## 建议优化方向

1. 减少长序列 chunk 循环中的重复 state load/store；
2. 优化 DMA/预取，使 q/k/v/raw_g/beta 在 chunk 内连续消费；
3. 对 checkpoint 写回做异步/分块处理，避免在每个 chunk 末尾引入同步；
4. 保持 Dv=128 的 subcore 并行路径，并评估 Dv=64 的长上下文分支；
5. 评估将短 causal conv 阶段与 chunk recurrence 的边界处理进一步融合；
6. 避免为 beta sigmoid 等操作生成额外大 tensor；可在 kernel 内直接消费 raw beta。

## 约束

- 不改变 KDA 数值公式、checkpoint offset 语义和 final state 结果；
- 不改变现有接口；checkpoint 可选参数继续兼容；
- batch 内不同 sequence length、混合 checkpoint offset 必须正确；
- 不增加额外 host sync。

## 验收标准

- 与当前 kernel 对拍，out/final_state/checkpoint_state 误差满足现有阈值；
- 64K 冷 prefill 中 KDA chunk prefill 占比从约 **26%** 降到 **≤15%**；
- 单次平均耗时至少改善 **1.5x**；
- 热 90% prefix 场景不退化；
- MTP=2 + graph + prefix cache 路径正确、无卡死。

