# [Operator Request] GLM-5.3-Flash KPool select_topk 长上下文性能优化

> 本 issue 为自包含版本，可直接粘贴到 GitHub。接口、shape、性能数据和验收标准均在正文中。

## 需求类型

已有算子性能优化

## 优先级

P0

## 算子名称

- Python/ATen：`torch.dlc_vllm_kpool_select_topk`
- Kernel：`custom_vllm_kpool_select_topk`

## 背景

GLM-5.3-Flash 使用 KPool 对长上下文中的 KV/page 候选做压缩和 top-k 选择。
在 64K prompt、TP8、MTP=2、prefix cache 开启的发布路径中，
`custom_vllm_kpool_select_topk` 已经成为 prefill 的第一热点。

实测配置：

- 64K prompt，output=32，单请求；
- `MTP=2`、`FULL_DECODE_ONLY` graph、prefix cache、async scheduling；
- TP8，block size 256。

## 实测性能

### A：冷 prefill，prefix 0%，suffix 64K

- KPool 累计时间：**55.07 s**
- prefill 总时间：约 **189.5 s**
- KPool cycles 占比：**29.06%**
- kernel 次数：**192**
- 单次平均耗时约 **287 ms**

### B：热 prefill，prefix 90%，suffix 6.4K

- KPool 累计时间：**7.80 s**
- prefill 总时间：约 **22.6 s**
- KPool cycles 占比：**34.56%**
- kernel 次数：**24**
- 单次平均耗时约 **325 ms**

结论：prefix cache 已将实际 prefill token 从 64K 降到 6.4K，但 KPool 单次耗时
并未同比下降，说明其成本仍与完整上下文长度或完整 pool 扫描强相关。

## 典型调用形状

64K prefill 单请求下，kernel log 中观测到的参数为：

```text
query:          BF16 [128, 32, 4096]
head_weights:   FP32 [32, 4096]
pool_cache:     BF16 [128, 64, 1430]
block_table:    INT32 [625, 1]
query_start_loc:INT32 [2]
seq_lens:       INT32 [1]
out:            INT32 [2176, 4096]

scalars:
  topk_tokens = 2048
  pool_size   = 4
  dot_scale   = 0.0883883
  weight_scale= 0.176777
```

对应 GLM-5.3-Flash 的真实参数：`D=128`、`H=32`、`pool_size=4`、
`topk_tokens=2048`、输出宽度 `topk + pool_size - 1 = 2051/2176`。

## 当前性能问题

1. KPool 随上下文长度增长显著变慢；
2. prefix cache 命中后，仍需对完整 pool/上下文做 top-k 选择，导致热前缀收益被削弱；
3. 单次 kernel 在 64K context 下约 0.29–0.33 s，长上下文 prefill 会被该算子主导；
4. 需要避免因优化改变 top-k 语义、tie-break 或输出顺序。

## 建议优化方向

以下方向可组合使用，具体以算子实现和 profile 为准：

1. **分层/分块 top-k**
   - 先对 block/page 级候选做 representative score，选出候选块；
   - 再在候选块内部做精确 top-k；
   - 减少对完整 pool 的全量比较和排序。

2. **prefix-aware 选择复用**
   - 对已有 prefix 的 query，复用已缓存的候选块/上界；
   - 仅对 suffix 产生的新 query 做增量选择；
   - 如果框架侧需要传递 prefix 候选摘要，可新增可选输入，但必须保持旧接口兼容。

3. **避免全排序**
   - 使用 partial selection / heap / radix select；
   - 只维护 top-k 和必要的 tail 信息；
   - 确保 tie-break 规则与现有实现一致。

4. **更好的并行**
   - 利用双 XYS 并行处理 query/head/block；
   - 减少单核串行扫描；
   - 复用 persistent workspace，避免每次 launch 重新分配。

5. **向量化评分**
   - 批量计算 head-weighted dot score；
   - 减少标量循环和重复 HBM 读取；
   - 对 pool cache 的布局做合并访问优化。

## 功能与精度约束

- 输出必须与当前 `custom_vllm_kpool_select_topk` 语义一致；
- top-k 选择结果、tie-break 顺序、非法/空候选处理和 tail 展开必须一致；
- 不得引入 GPU→CPU 同步或依赖 host 侧 `.item()`；
- 不改变 Python/ATen 接口；如需新增可选参数，必须默认保持旧行为；
- 必须支持 prefill 和 decode 路径，至少覆盖：
  - `T=1` decode；
  - `T=4096` chunked prefill；
  - context 64K / 128K；
  - `topk_tokens=2048`、`pool_size=4`、`D=128`、`H=32`。

## 验收标准

### 正确性

- 与当前 kernel 输出逐元素一致；
- 随机/固定 seed 下 top-k 结果完全一致；
- 覆盖空候选、重复 score、边界 tail、非连续 block table；
- 不出现 NaN/Inf、越界写或同步错误。

### 性能

以 64K prefill 为基准：

- KPool cycles 占比从当前 **29%–35%** 降到 **≤10%**；
- 冷 64K prefill 中 KPool 累计时间从 **55 s** 降到 **≤18 s**；
- 热 90% prefix 场景中 KPool 累计时间从 **7.8 s** 降到 **≤2.5 s**；
- 单次 kernel 平均耗时至少改善 **3x**；
- 不增加额外 host sync，不增加超过 1 个辅助 kernel launch。

### 回归

- 64K 冷/热 prefix 输出与优化前一致；
- MTP=2 + graph + prefix cache 路径无卡死、无 NaN；
- decode TPOT 不退化；
- `short prompt` 和 `4K/16K/32K/64K` context 均需回归。

## 交付物

- kernel 分支与 commit；
- 新旧 kernel 对拍脚本或测试；
- 64K 冷/热 prefill 的 cycles、耗时和占比对比；
- 回归结论与回滚点。

