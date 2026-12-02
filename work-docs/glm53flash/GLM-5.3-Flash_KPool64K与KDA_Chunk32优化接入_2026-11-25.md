# GLM-5.3-Flash KPool 64K 与 KDA Chunk32 优化接入

日期：2026-11-25  
范围：`DLC_Custom_Kernel`、`vllm-cl`、GLM-5.3-Flash

## 1. 远端来源与本地落点

| 优化 | 远端分支 | 本地提交 | 说明 |
|---|---|---|---|
| sort scratch 前置 | `origin/main`（#8549） | `6e8a8f9ef` | KPool 新 topk_512 依赖 `sort_line_scratch_len` 等新接口 |
| KPool select_topk 64K | `qingshan-perf-kpool64k-261124` | `ff89cb468` | M-batch pool DMA、token-batched matmul、topk_512 候选裁剪 |
| KDA chunk prefill | `baidiao_perf_8565_261124` | `8eaa58a9b` | 复用 gate exp、dual-NWS squeeze、C=32/64 specialization |

本地 `DLC_Custom_Kernel` 已在 `release-glm53flash-3` 上 fast-forward 到：

```text
8eaa58a9b perf: #8565 reuse gate exp results and optimize dual-NWS squeeze in KDA chunk prefill
ff89cb468 perf: vllm_kpool_select_topk 64K prefill optimization (M-batch + topk_512)
6e8a8f9ef perf: #8549 reduce stable sort scratch padding
8c9be4415 test(kda): cover recurrent decode token state pages
```

`vllm-cl/vllm_cl/patch/patch_kda.py`：

```python
_CHUNK_SIZE = 32   # was 64
```

## 2. 编译与安装

```bash
cd /root/workspace/DLC_Custom_Kernel/build
ninja install
```

结果：`libcustom_dlc_perf_lib.so` 已更新并安装到
`/usr/local/chipltech/synapse/lib/`（约 1.62 GB）。

## 3. 验证结果

### 3.1 KPool select_topk

syntests 通过：

```text
vllm_kpool_select_topk_64k_decode          PASS
vllm_kpool_select_topk_64k_decode3         PASS
vllm_kpool_select_topk_64k_decode_r        PASS
vllm_kpool_select_topk_64k_decode_batch8   PASS
vllm_kpool_select_topk_64k_chunk8          PASS
vllm_kpool_select_topk_64k_chunk32         PASS
vllm_kpool_select_topk_smallctx            PASS
```

真实 64K 抓取数据 replay（A/kpool，单 layer）：

| case | 优化前 | 优化后 | 加速 |
|---|---:|---:|---:|
| T=4096, context=61440 | 369.81 ms | **110.49 ms** | **3.35×** |
| T=2560, context=64000 | 235.92 ms | **71.40 ms** | **3.30×** |
| T=3 decode, context≈64K | 0.705 ms | **0.279 ms** | **2.53×** |

输出逐元素 `mismatch=0`。

### 3.2 KDA chunk prefill

syntests `dlc_kda_chunk_prefill` 5/5 PASS（chunk=32，覆盖 1/3/32/33/68 token）。

用抓取的真实 chunk 数据对比 chunk=64（旧）与 chunk=32（新）：

| T | chunk64 | chunk32 | 加速 | 输出最大误差 | state 最大误差 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 86.04 ms | **41.84 ms** | **2.06×** | 7.63e-6 | 4.4e-5 |
| 2560 | 53.83 ms | **26.21 ms** | **2.05×** | 7.63e-6 | 5.0e-5 |

chunk32 与 chunk64 **不是逐位一致**，差异来自不同 chunk 划分下的 FP32 累加顺序；
数值在 BF16/FP32 容差内，但长 greedy 生成可能发生 token 翻转，发布前需要
AIME 和长上下文冷热一致性回归。

### 3.3 模型 smoke

用新 kernel + `_CHUNK_SIZE=32` 启动
`32K / MTP=2 / FULL_DECODE_ONLY graph / prefix-cache` 服务：

| 请求 | 结果 |
|---|---|
| 4K prompt / 32 output | 成功，8.28 s（冷）；第二次命中 2.67 s |
| 32K prompt / 8 output | 成功，46.13 s |
| SpecDecoding | 60.7% / 79.2% / 100% 三组，无 NaN |
| 日志 | 无 ERROR/Traceback/synError/bad_vld_base |

## 4. 已知问题

1. `topk_512` 独立 syntest 失败：当前分支的自动注册没有生成
   `custom_topk_512`，测试报 `unknown kernel name: custom_topk_512`。
   KPool 内部通过 `topk_512.hpp` 使用该逻辑，KPool 的 64K 测试全部通过，
   因此不影响本次 KPool 优化；如需独立 kernel，需要补 `kernel_info.yaml` 条目。
2. chunk32 非逐位一致，需做发布级精度/冷热回归。
3. `vllm-cl` 的 `_CHUNK_SIZE=32` 以及之前的 capture 改动尚未 commit。

## 5. A/B 复测

新 kernel + chunk32 + GDN metadata 优化后，A/B 64K 复测：

| 指标 | 旧基线 | 本次 | 变化 |
|---|---:|---:|---:|
| A 冷 64K TTFT | 177.45 s | 112.15 s | −36.80% |
| A TPOT | 93.66 ms | 34.78 ms | −62.86% |
| A E2E | 180.35 s | 113.23 s | −37.22% |
| B 90% TTFT | 21.28 s | 13.78 s | −35.22% |
| B TPOT | 91.33 ms | 36.00 ms | −60.58% |
| B E2E | 24.11 s | 14.90 s | −38.20% |

详细结果与产物见
`work-docs/glm53flash/GLM-5.3-Flash_A-B负载复测_2026-11-25.md`。

## 6. 后续

1. 用新 kernel 跑 A/B 64K 冷/热端到端性能（TTFT/TPOT/E2E）。
2. 跑 AIME26、32K/64K prefix cold/hot、MTP 接受率回归。
3. 决定是否把 chunk32 的微小差异纳入可接受范围；若不可接受，回退 64 或让
   算子同事提供逐位一致的 32 分块。
4. 如有需要，补 `custom_topk_512` 的 YAML 注册并跑独立 syntest。
5. 提交 `vllm-cl` 的 chunk32 改动（建议与 capture 调试改动拆开）。
