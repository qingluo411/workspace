# GLM-5.3-Flash 当前算子优化重点（2026-11-28，优化后基线）

数据来源：`log/klog_perf_apply_20261128/phase_reports/`（mhc_pre + KDA chunk
优化已应用；MTP=3、2K 输入、C1/C2/C4/C8）。
目标：**最大化总吞吐** → 以 mixed/prefill 段为主，decode 段单独看。

---

## 1. 每 token 成本（prefill / mixed）

按“单次调用耗时 ÷ 该调用的 token 数”折算（kernel-log 放大口径，只看相对量级）：

| 算子 | C1 prefill (T=2060) | C8 mixed (T≈3872) | 说明 |
|---|---:|---:|---|
| sparse attention (topk2176) | **15.5 µs/tok** | **14.4 µs/tok** | 11 层 × 每层 1 次 |
| KPool select_topk | **16.6 µs/tok** | **13.2 µs/tok** | 11 层 × 每层 1 次 |
| MoE W4A16 | 5.7 µs/tok | 4.7 µs/tok | 42 次/批（288 experts） |
| KDA chunk prefill | 4.2 µs/tok | 3.9 µs/tok | 34 层 |
| mhc_pre_prefill | 1.0 µs/tok | 0.9 µs/tok | 90 次/批 |
| mhc_post | 0.9 µs/tok | 0.8 µs/tok | 90 次/批 |
| **合计（前 6 项）** | **≈44 µs/tok** | **≈38 µs/tok** | 占 prefill/mixed 的 ~89% |

结论：**sparse attention + KPool select_topk 合计 ~28–31 µs/token，占
prefill/mixed 每 token 成本的 60% 以上**；MoE 次之（~5 µs/tok），KDA ~4 µs/tok，
mhc 两项合计已降到 ~1.9 µs/tok（优化前 mhc_pre 是 37.7%）。

## 2. 纯 decode（每 iteration = 1 verify + 3 drafter）

| 算子 | C8（32 token/步） | C1（4 token/步） |
|---|---:|---:|
| MoE W4A16 | 29.3 ms（26.5%，35.8 次） | 9.0 ms（20.4%，42 次，`_decode` 变体） |
| mhc_pre_decode | 16.1 ms（14.6%，90 次） | 3.1 ms（7.0%） |
| allreduce | 12.4 ms（11.1%，100 次） | 7.4 ms（16.8%，100 次） |
| KDA recurrent | 10.4 ms（9.4%，34 次） | 1.7 ms（3.8%） |
| sparse attention | 5.7 ms（5.1%，13.8 次） | — |
| mhc_post | 3.8 ms（3.4%） | 1.8 ms（4.2%） |
| index_copy | 3.6 ms（3.2%） | 1.6 ms（3.7%） |
| mm_ah_32 / mm_ah_8 | 3.0 ms（160 次） | 5.4 ms（298 次） |
| reshape_offset | — | 2.2 ms（562 次） |

- C8 decode 的 MoE 走的是非 `_decode` 变体（32 token），单次 ~0.82 ms；
  这正是 MoE 分支 `decode32` 特化的目标场景。
- C1 decode 的固定开销明显：allreduce 7.4 ms + mm_ah 5.4 ms + reshape 2.2 ms
  （合计 ~15 ms / 44 ms），与之前“低并发下固定开销占一半”的结论一致。

---

## 3. 优化优先级

### P0：sparse attention + KPool select_topk（mixed 31.5% / prefill 33%）

- 现状：每 token ~28–31 µs，C8 mixed 合计 4.7 s / 14.9 s。
- 方向：
  1. 两者是同一 indexer 流程的两段（选 top-k → 稀疏 attention）。评估能否
     合并成一次 pass，或让 select_topk 只产出压缩候选（topk_512 裁剪已在
     kernel 里，确认 4K chunk / 64K context 是否走的是同一条路径）。
  2. 检查 topk=2176 的候选裁剪比例：`index_topk=2048/2176` 下每 token 要
     score 的候选数随上下文线性增长，长上下文是主要放大项。
  3. 评估 chunk 大小（4096 vs 2048 vs 8192）对这两个算子的每 token 成本
     影响——它们都按 T×context 工作，chunk 越小单次越快但调用更多。
- 预期：C8 mixed 段这两个算子合计 ~4.7 s；若每 token 降 30%，约省 1.4 s
  （占 C8 非 preamble 工作量 ~7%）。

### P1：MoE W4A16（mixed 20.4% / prefill 22% / decode 26.5%）

- 现状：mixed 18.2 ms/call（3872 token）、prefill 11.7 ms/call（2060 token）、
  decode 0.82 ms/call（32 token）。
- 方向：
  1. **decode32 特化**：MoE 分支 `lanta_perf_8546_decode32_refactor` 正是为
     32 token（C8 verify）做的；需先把它 rebase 到含
     `6392cff37 fix(moe): keep W4A16 expert split deterministic` 的 release，
     否则会回退 T=1/T=2 数值一致性。
  2. prefill/mixed：288 expert 的分组、权重预取（#8546 已做 prefetch）、
     2K/4K token 下的 tile 划分。
- 预期：decode 段 MoE 占 26.5%，若 decode32 特化降 20%，C8 decode 每 iteration
  约省 6 ms；mixed 段降 10% 约省 0.3 s。

### P2：KDA chunk prefill（mixed 13.7% / prefill 13.3%）

- 刚合入向量化 + FP32 solve 流水（−15%）；剩余空间主要是 chunk 大小与
  NWS 划分。建议先做 32/64/128 chunk 的 A/B，再决定是否继续。
- 注意 chunk=128 目前会把设备打挂（PC=4803、trf 下溢），先修或禁用。

### P3：mhc_pre + mhc_post（prefill 合计 16.2%，decode mhc_pre 14.6%）

- prefill 侧已从 48.8% 降到 16.2%（本次优化），继续压的收益变小。
- decode 侧 mhc_pre 90 次/iteration、0.165 ms/次，属调用数/延迟型开销；
  可评估 pre/post 融合或按层合并。

### P4：allreduce 与小算子

- allreduce：100 次/iteration、7.4–12.4 ms，且不随 batch 变；减少次数/合并
  相邻 reduction 比提高带宽更直接。
- reshape_offset（562 次/iteration）、mm_ah_8（298 次/iteration）：launch 型
  开销，适合与生产者合并。

---

## 4. 建议的下一步实验

1. **chunk 大小 A/B**（4096 / 2048 / 8192）：看 mixed 段 sparse+topk 的每 token
   成本与端到端 tok/s，决定 prefill 调度参数。
2. **MoE decode32 合并**：让 MoE 同学 rebase 分支；本地先在 `perf-apply-20261128`
   上验证 `decode_32` 变体在 C8 decode 的收益。
3. **sparse+topk 合并可行性**：抓一组 4K chunk、64K context 的真实输入，
   分别跑两个算子，看是否有一半以上时间花在重复的候选/索引计算上。
4. 门禁：每次优化后用同一 2K/256 no-MTP C1..C8 + kernel-log 三段报告复测，
   记录 prefill/mixed/decode 每 token 成本。
