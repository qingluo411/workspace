# GLM-5.3-Flash 并发扩展性初测（2026-11-25）

## 1. 测试口径

- 模型：`GLM-5.3-Flash-Mix`，TP=8，`FULL_DECODE_ONLY` graph，async scheduling，prefix cache 每轮 reset。
- 负载：`random` dataset，2K/10K/32K 输入 + 512 输出，0 cache，并发 1/2/4/8。
- MTP 分别测试 `num_speculative_tokens=5` 和 `3`。

## 2. MTP=3 结果

| 输入 | 并发 | TTFT | TPOT | TPOT/C1 | Acc. length |
|---:|---:|---:|---:|---:|---:|
| 2K | 1 | 3.62 s | 33.57 ms | 1.00x | 2.30 |
| 2K | 2 | 5.68 s | 42.30 ms | 1.26x | 2.49 |
| 2K | 4 | 11.32 s | 60.39 ms | 1.80x | 2.40 |
| 2K | 8 | 20.03 s | 128.77 ms | 3.84x | 2.45 |
| 10K | 1 | 16.80 s | 33.81 ms | 1.00x | 2.27 |
| 10K | 2 | 27.50 s | 55.39 ms | 1.64x | 2.42 |
| 10K | 4 | 46.65 s | 102.04 ms | 3.02x | 2.46 |
| 10K | 8 | 84.63 s | 234.53 ms | 6.94x | 2.30 |
| 32K | 1 | 55.28 s | 35.41 ms | 1.00x | 2.18 |
| 32K | 2 | 89.02 s | 96.05 ms | 2.71x | 2.28 |
| 32K | 4 | 151.34 s | 197.27 ms | 不具可比性 | 3.89* |
| 32K | 8 | 274.71 s | 449.38 ms | 不具可比性 | 4.00* |

## 3. 已记录问题：32K C4/C8 的 MTP 全接受

`random` dataset 在 32K 输入时生成的合成 token 序列（`(offset + index + arange) % vocab_size`）会让 MTP 接近 100% 接受：

- MTP=5：32K C4 acceptance length 5.72、C8 6.00；
- MTP=3：32K C4 3.89、C8 4.00；
- 同 seed 的 32K C1 也能复现 6.00（MTP=5），说明不是并发本身；
- 因此 32K C4/C8 的 TPOT/吞吐不能用于并发扩展性判断。

**待办**：换真实长文本数据集（或固定真实 prompt 集）重测 32K C4/C8；在此之前不把这两组纳入结论。

## 4. 初步结论

- MTP=3 在 2K/10K 并发场景整体优于 MTP=5，尤其 C4：2K TPOT `106.47 → 60.39 ms`，10K `143.95 → 102.04 ms`。
- 但并发扩展性仍明显不足：2K C8 为 C1 的 3.84x，10K C8 为 6.94x；32K 正常 sample 的 C2 已达 2.71x。
- TTFT 随并发快速上升，prefill 调度是另一个独立瓶颈。

原始结果：`log/concurrency_matrix_mtp3_20261125/summary.md`、`log/concurrency_matrix_20261125/summary.md`。

## 5. 后续复现（2026-11-27）

已按同口径复现并扩展到 256K/C2：`random` 数据在 32K/C4 seed 20261112 与
256K/C2 seed 20261112 都是 `acceptance length 4.00`、`100%`；同 seed 256K/C1
也是 `4.00`，确认与并发无关。根因仍是 `random` 数据集生成的连续递增 token
被长上下文模型学会。长上下文 graph 初始化另有 DLC CQE 超时问题。

详见 `GLM-5.3-Flash_MTP_长上下文并发100%接受率复现_2026-11-27.md`。
