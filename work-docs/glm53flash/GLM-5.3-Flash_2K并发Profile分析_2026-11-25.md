# GLM-5.3-Flash 2K 并发 Profile 分析（2026-11-25）

## 1. 口径

- 模型：`GLM-5.3-Flash-Mix`，TP=8，MTP=3，`FULL_DECODE_ONLY` graph，async scheduling。
- 负载：2K 输入 + 512 输出，0 cache，并发 1/2/4/8。
- 每个 case 单独启动服务，同时采集 kernel-log 和 torch host profile；profile 按最后一个
  `custom_dlc_kda_chunk_prefill` 事件切分为 prefill / decode。
- 原始数据：`log/profile_2k_concurrency_20261125/c{2,4,8}`、
  `log/profile_2k_c1_retry_20261125/c1`。

## 2. Kernel-log：device kernel 不是 TPOT 退化的主因

### 2.1 Prefill

| kernel（每输入 token） | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| `custom_mhc_pre` | 0.439 ms | 0.439 | 0.439 | 0.440 |
| `custom_vllm_fused_moe...align` | 0.246 | 0.246 | 0.230 | 0.233 |
| `custom_sparse_attention...` | 0.177 | 0.175 | 0.174 | 0.174 |
| `custom_vllm_kpool_select_topk` | 0.183 | 0.183 | 0.166 | 0.162 |
| `custom_allreduce...blockcyclic` | 0.158 | 0.153 | 0.172 | 0.141 |

Prefill kernel 的每 token 成本基本持平；prefill 总时间从 3.72s 增到 29.70s，主要是并发
请求被拆成更多 4096-token chunk（C1 1 个、C8 6 个），不是单 token kernel 变慢。

### 2.2 Decode

| 指标 | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| decode kernel 总时间 | 13.84 s | 19.03 s | 30.19 s | 59.02 s |
| decode kernel / round | 18.33 ms | 21.67 ms | 31.82 ms | 62.39 ms |
| decode kernel / output token | 27.02 ms | 18.58 ms | 14.74 ms | 14.41 ms |

Decode 的 **每 step kernel 时间**确实从 18.3ms 增到 62.4ms，但每输出 token 的 device
kernel 时间反而下降，说明 batching 对 kernel 本身是有效的；TPOT 的大幅上升主要来自
host/同步路径，而不是 device 计算。

## 3. Host profile：增长集中在采样/同步与 C8 的 MoE dispatch

Decode 阶段 host CPU total：`170.4s → 630.8s`（3.70x）；decode wall
`22.9s → 67.8s`（2.96x）。以下 CPU total 来自 profiler 的累加口径，存在父子嵌套，
不能直接相加。

| host op | C1 | C2 | C4 | C8 | C8/C1 | C1→C8 每 call |
|---|---:|---:|---:|---:|---:|---:|
| `aten::copy_` | 15.09 s | 20.53 s | 29.84 s | 55.96 s | 3.71x | 0.292→0.820 ms |
| `batch` | 13.59 s | 18.46 s | 28.72 s | 55.09 s | 4.05x | 0.430→1.266 ms |
| `dlcStreamSynchronize` | 12.19 s | 16.83 s | 26.21 s | 52.54 s | 4.31x | 10.68→36.49 ms |
| `aten::argmax` | 11.91 s | 16.58 s | 25.68 s | 51.75 s | 4.35x | 15.77→51.54 ms |
| `aten::to` | 12.34 s | 17.19 s | 26.26 s | 52.32 s | 4.24x | 1.09→3.58 ms |
| `aten::_to_copy` | 12.33 s | 17.18 s | 26.25 s | 52.31 s | 4.24x | 2.11→6.79 ms |
| `custom_dlc_kda_recurrent_decode` | 1.07 s | 2.17 s | 5.01 s | 9.15 s | 8.55x | 0.168→1.161 ms |
| `custom_vllm_fused_moe...align` | 0.01 s | 0.01 s | 0.01 s | 25.69 s | 大 | 1 call → 8317 calls |
| `custom_vllm_fused_moe...align_decode` | 2.06 s | 3.74 s | 6.99 s | 0.74 s | 0.36x | C8 基本不再走该路径 |
| `custom_sparse_attention...` | 0.28 s | 0.50 s | 0.84 s | 1.45 s | 5.25x | 0.104→0.445 ms |
| `custom_mhc_pre` | 1.72 s | 2.22 s | 3.04 s | 4.21 s | 2.44x | 0.102→0.202 ms |
| `custom_allreduce...simple` | 2.82 s | 2.90 s | 4.31 s | 4.19 s | 1.48x | 0.150→0.180 ms |

### 3.1 采样路径是“同步观察点”，不是根因

`argmax` / `to` / `_to_copy` / `dlcStreamSynchronize` 在 C8 的 CPU total 都达到约 52s，
但 Self CPU 很小：`aten::argmax` 的 Self CPU 中位数只有约 **57 µs**，`aten::to` 约
7 µs；C8 的 p90 才升到约 244 ms，且每个 decode step 大约只有一次慢事件。说明这些
时间主要是 host 在等待设备队列排空，而不是 argmax/copy 自身在计算。

因此 `argmax → to(cpu) → sync` 是同步观察点，真正要优化的是 **它前面已经排队的设备
工作**，以及是否能把 host 采样与设备计算做流水重叠。相关代码入口仍是
`vllm_cl/patch/patch_rejection_sampler.py` 的 `target_logits.argmax(dim=-1)`，但优化
目标应是 device-side sampling / 异步回传 / 延后一拍消费，而不是单纯把 argmax 写快。

### 3.2 C8 的 MoE decode 落到通用 kernel

`pytorch/aten/src/ATen/native/dlc/FusedOps.cpp` 的 MoE 选择逻辑：

```cpp
if (hidden_size % 256 == 0 && hidden_size >= 512) {
  kernel_name += "_align";
  if (num_tokens <= 16 && scatter_on_cmem) {
    kernel_name += "_decode";
  }
}
```

C4/MTP3 的 `num_tokens = 4 × (1 + 3) = 16`，还能走 `_decode`；C8 变成
`8 × 4 = 32 > 16`，切到通用 `_align`。host profile 里 C8 通用 MoE 调用 8317 次、
累计 25.69s，同时还出现 `custom_mm_ah_32_rhsT` 55k 次、1.03s。C1–C4 的
`_decode` 路径只有 2–7s。这是 C8 的第二个明确增量，且直接由 MTP=3 + 并发 8 触发。

### 3.3 KDA recurrent decode 的 host 单次开销

`custom_dlc_kda_recurrent_decode` 的 device 每 token 时间基本持平，但 host CPU total
从 1.07s 增到 9.15s，每 call 从 0.168ms 增到 1.161ms（6.9x）。这不是 kernel
compute 变慢，而是 batch 下的 host launch/同步/参数准备开销。

## 4. 结论与下一步

1. **先降低 decode 的设备 step time**：kernel-log 的 decode kernel/round 已从 18.3 ms
   增到 62.4 ms。重点看 C8 的 MoE 通用路径、KDA recurrent decode、sparse attention；
   `argmax` 的等待只是这个 step time 的投影。
2. **处理 MoE 的 `num_tokens <= 16` 阈值**：MTP=3 + C8 已经越过阈值，C8 通用
   `_align` 路径 host 累计 25.69 s。可选方向：扩展 `_decode` 支持 17–32 token、增加
   中间 tile，或调整 MTP/批调度避免落入通用路径；需要和算子同事评估。
3. **减少同步点/做流水重叠**：把 argmax、rejection、sampled-token 回传 device 化，
   或异步 D2H 后延后一拍消费；这是隐藏 host 等待的手段，不能替代第 1 项。
4. **真实 host 开销单独看 Self CPU**：`custom_mhc_pre` Self CPU 2.56→10.97 s、
   `custom_mhc_post` 0.54→2.54 s，是确实增长的 host 工作；KDA recurrent decode 的
   CPU total 含等待，需要结合 Self CPU/trace 继续拆。
5. Prefill 的单 token kernel 成本没有明显退化；TTFT 上升主要来自 chunk 数和调度，
   与 TPOT 优化分开处理。
