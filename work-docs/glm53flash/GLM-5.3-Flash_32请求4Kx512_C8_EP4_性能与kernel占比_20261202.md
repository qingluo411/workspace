# GLM-5.3-Flash：32 请求 × 4K 输入 / 512 输出、C8、MTP3 + EP4 的性能与 kernel 占比

日期：2026-12-02
配置：`--enable-expert-parallel --moe-ep-size 4`，MTP3，`MAX_MODEL_LEN=32768`，
`--max-num-seqs 8`，`gpu_memory_utilization=0.85`，kernel `perf-apply-20261128`（`905f6c942`）
负载：`--random-input-len 4096 --random-output-len 512 --num-prompts 32 --max-concurrency 8`

> 口径说明：按"32 请求 × 4K = 128K 总输入"执行（每请求 4096 / 512）。
> 若按"每请求 128K"理解，32 个不同 prompt 的前缀缓存工作集是 32×128K ≈ 4.1M token，
> 而 KV 池只有 **1,048,576 token**（= `max_num_seqs × max_model_len` = 8×131072），
> 第二遍不可能 100% 命中；单波 8 请求 ×128K 也只剩 ~2% 余量。详见 §5。

## 1. 性能（无 kernel-log）

| 轮次 | 完成/失败 | TTFT | TPOT | ITL | 输出吞吐 | MTP 接受率 | 时长 |
|---|---|---:|---:|---:|---:|---:|---:|
| run 1（冷） | 32/0 | 6,075 ms | 83.2 ms | ~215 ms | 83.4 tok/s | 53.4% | 196 s |
| **run 2（缓存命中）** | 32/0 | **995 ms** | **57.7 ms** | — | **130.8 tok/s** | 56.3% | 125 s |

缓存命中：服务端累计 `Prefix cache hit rate 46.7%` → **run2 ≈ 93.4%**，
即 4096-token prompt（block=256）的理论上限（最后一个非整块不缓存，3840/4096=93.75%）。

## 2. kernel-log（仅第二遍 = 缓存命中）

- 启动额外加：`--kernel-log=<dir>` + `VLLM_DLC_KERNEL_LOG_DIR=<dir>`
- 两遍同 seed；运行前记录各 rank `.ansi` 字节偏移，第二遍结束后 `tail -c +偏移` 截取，
  并丢弃首个不完整块 → `log/ep_20261202/klog_run2_only/syn_<pid>.ansi`（8 个 rank）
- 解析：`python helper/tool.py log/ep_20261202/klog_run2_rank0`
  → **`log/ep_20261202/klog_run2_rank0/syn_499503_kernels.txt`**（5.5 MB，2,372,568 个 launch 事件）

日志自检：截取片段里 `dim0,1=4096,32`（decode 32 token）出现 540,612 次，
`dim0,1=4096,4096`（4K prefill 主块）出现 **0** 次 → 确认是第二遍（缓存命中、纯 decode）。

带 kernel-log 时该场景的性能（仅参考，`DLC_SYN_DEBUG=1` + `DLCCL_SYNC_ALL_MACHINE=1`
会放大开销）：run1 TTFT 7017 ms / TPOT 94.3 / 72.6 tok/s；run2 TTFT 1228 ms / TPOT 69.7 / 109.8 tok/s。

## 3. 算子占比（rank0，两 XYS 合并后归一化）

| 占比 | launch 数 | 次/launch | kernel |
|---:|---:|---:|---|
| **28.4%** | 63,252 | 981 µs | `custom_vllm_fused_moe_w4a16_col_major_g128_align_decode_32` |
| **13.6%** | 138,960 | 213 µs | `custom_mhc_pre_decode` |
| **12.9%** | 158,812 | 177 µs | `custom_allreduce_2x4tpu4root_simple_bf16_rdma` |
| **10.3%** | 53,992 | 415 µs | `custom_dlc_kda_recurrent_decode` |
| 4.5% | 22,260 | 438 µs | `custom_sparse_attention_kv_cache_nope_bf16_h8_topk2176_n262144` |
| 3.7% | 429,696 | 19 µs | `custom_mm_ah_32_rhsT_bf16_col_major` |
| 2.2% | 143,100 | 34 µs | `custom_mhc_post` |
| 2.0% | 4,770 | 938 µs | `custom_vllm_fused_moe_bf16_col_major_index_shuffle`（MTP 草稿层） |
| 1.8% | 1,932 | 2,068 µs | `custom_vllm_fused_moe_w4a16_col_major_g128_align`（非 decode 变体） |
| 1.5% | 22,260 | 150 µs | `custom_convert_req_index_to_global_index` |
| 1.4% | 7,264 | 456 µs | `custom_sync_all_machine`（kernel-log 模式强制开启，仅参考） |
| 1.3% | 71,550 | 39 µs | `custom_matmul_t_pingpong_col_major` |

观察：
1. 该负载（4K 上下文、C8、MTP3）**MoE decode 是绝对大头（28%）**，其中
   `..._decode_32` 每次 launch 981 µs、共 6.3 万次；
2. `mhc_pre_decode`（13.6%）+ `kda_recurrent_decode`（10.3%）合计 24%，
   这两个都是逐层、逐 step 的固定开销；
3. allreduce 12.9%（`2x4tpu4root`，EP4 下仍是 8 rank 一次集合通信/层）；
4. 形状特征：MoE 权重为 `[2048, 512, 72]` / `[4096, 128, 72]`（**72 experts/rank**，
   inter 切片 1024，符合 EP4 布局）；MoE 输入 `[4096, 32]`（8 请求 × MTP 4 token）。

## 4. 与 §5.1 短上下文decode 的对比

同一服务、同样的 C8、但上下文从 ~61 token 变成 4096 token 后：
MoE 占比从"短上下文"的 ~45% 降到 28%，而 `kda_recurrent_decode`
（10.3%）与 sparse attention（4.5%）上升 —— 长上下文 decode 的成本结构明显不同，
优化重点应从 MoE 转向 KDA 递推与稀疏注意力。

## 5. 重要运维发现：KV 池 = `max_num_seqs × max_model_len`

本轮第一次用 `MAX_MODEL_LEN=8192` 起服务，得到 `GPU KV cache size: 65,536 tokens`
（= 8×8192），32×4K=131K 的工作集放不下 → 第二遍命中率 0、TTFT 仍 6.1 s。
改用 `MAX_MODEL_LEN=32768` → 262,144 tokens，第二遍即命中。

另外，早期文档里"0.80 利用率上限 171K token"来自旧配置（`max_num_seqs 64` 等），
**不是**本模型的硬上限：`max_num_seqs 8 + max_model_len 131072` 时池是
**1,048,576 token**（≈14 GB KV）。因此：
- 单请求 1M 上下文（`MAX_MODEL_LEN=1048576`, `--max-num-seqs 1`）在容量上可行，
  这也解释了"之前有过 1M 上下文配置"；
- 但 32 个互不相同、每个 128K 的请求，其前缀缓存工作集 4.1M ≫ 1.05M 池，
  无法做到"第二遍 100% 命中"；要 100% 命中必须让工作集 ≤ 池（例如总输入 ≤ 1M token，
  或共享长前缀）。
