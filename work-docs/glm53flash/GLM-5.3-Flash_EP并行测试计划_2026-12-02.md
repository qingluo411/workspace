# GLM-5.3-Flash：EP（专家并行）测试计划

日期：2026-12-02
前置结论来源：`GLM-5.3-Flash_EP专家并行开启与性能对比_2026-12-01.md`
（TP8 / EP4 / EP8 首轮对比、`--moe-ep-size` 语义、EPLB 决策说明）

## 1. 目标与已知结论

1. 已验证：EP 可开（`expert_map` + 末尾 allreduce 链路完整），MTP3、prefix cache、
   C1/C2/C4/C8 正常，未复现 W4A16 HBM reduce 挂死。
2. 已验证（MTP3、4K、`max_num_seqs 32`、同一构建、单次运行）：

| 场景 | TP8 | EP4（ep=4+组内 TP2） | EP8（纯 EP） |
|---|---:|---:|---:|
| 短上下文 C16 吞吐 | 154.0 | **171.6** | 166.0 |
| 短上下文 C32 吞吐 | 226.3 | 250.7 | **252.7** |
| 2K 输入 C8 冷 TTFT | 7.69 s | 6.88 s | **6.86 s** |
| 2K 输入 C8 热吞吐 | 132.5 | **135.0** | 122.5 |
| MTP 接受率（短/2K） | 61.0–62.4% / 57.6–58.3% | 61.3–63.5% | 62.0–63.7% / 53.5–56.5% |

3. 待确认：①EP4 在高并发（C64）、长上下文（32K/64K）下是否保持优势；
   ②真实业务流量是否存在专家热度偏斜（决定是否需要 EPLB）；
   ③`--moe-ep-size 2` 是否比 4 更好。

## 2. 环境与前置

| 项 | 值 |
|---|---|
| 硬件 | TYD ×8，TP=8，驱动 `Driver Version_v26.0.1` |
| 模型 | `/data/models/GLM-5.3-Flash-Mix`（hidden 4096、moe_inter 2048、288 experts、topk 8） |
| 代码 | kernel `perf-apply-20261128`（`db1da46a6`）、pytorch `perf-apply-20261128`（`a3757450d8`）、vllm/vllm-cl `release-glm53flash` |
| 安装产物 | `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`（当前构建） |
| 端口 | 18005 |

四个必须记住的坑：

1. pytorch 重编必须带版本号，否则 `transformers 5.18` 会走坏路径：
   `USE_CUDA=0 PYTORCH_BUILD_VERSION=2.5.0 PYTORCH_BUILD_NUMBER=0 python setup.py develop`
2. 清理残留进程不要用 `pkill -f multiprocessing.spawn`（会杀掉自己那条 shell），用 PID 列表
   （见 §5）。
3. 服务异常后直接重启会报 `Init: device 0 has active clients but invalid initialization
   flags 0x0`，必须先 `cltechpd_clnt -s --full` 做 full soft reset。
4. 用 `stdbuf -oL -eL` 启动，worker 的 assert/错误才能立刻落盘。

## 3. 阶段计划

### P0 部署验收（0.5 天）

- 按 §4 命令起 EP4 服务，验收项：
  - `curl -s localhost:18005/health` → 200；
  - 日志出现 `[EP Rank 0/4] ... Local/global number of experts: 72/288`；
  - `Available KV cache memory` 与 TP8 相差 <2 GiB（权重总量不变）；
  - 单请求（17 只羊 / 25*4）输出正确；28K needle 能取回。
- 记录：启动耗时、可用 KV、`non-default args` 一行完整参数。

### P1 基线复测（0.5 天）

同一服务内依次跑（脚本见 §6）：

1. 短上下文 decode C16/C32（in 49 / out 64，seed 0，MTP3）；
2. 2K 输入 C8（in 2048 / out 256 ×3 次，观察冷/热）；
3. C1/C2/C4（in 2048 / out 128，seed 11，两轮）——回归 271-token 混批是否稳定。

验收：与 §1 表格偏差 <10%；0 失败。

### P2 `--moe-ep-size` 扫描（1 天）— EP2/EP4/EP8 已完成首轮

> 2026-12-02 首轮结果（详见 `…_EP专家并行开启与性能对比_2026-12-01.md` §5/§5.1）：
> EP4 短 C16 +11.4%、2K C8 +1.9%；EP8 短 C32 +11.7% 但 2K decode -7.6%；
> EP2 介于其间且未兑现逐层均衡优势（算力形状损失抵消）。
> 结论：**EP4 暂定为推荐默认**，后续只需补 C64 与 3 次中位数。


对 `N ∈ {2, 4, 8(纯EP), 不启用(TP8)}` 各起一次服务，跑 P1 的 1)、2) 两组：

- 关注：C16/C32 吞吐、2K C8 热吞吐/TPOT、MTP 接受率；
- 预期：`N=2`（ep=2、组内 TP=4）抖动更小、数值更接近 TP8；`N=8` 在短上下文占优、
  2K decode 落后；
- 产出：一张 4×3 表 + 推荐默认值。

### P3 长上下文与高并发矩阵（1–2 天）

- 高并发：`MAX_MODEL_LEN=4096 GPU_MEMORY_UTILIZATION=0.85 --max-num-seqs 64`，
  C16/C32/C64；
- 长上下文：默认 `MAX_MODEL_LEN=131072 --max-num-seqs 8`，跑 8K/32K 冷 prefill 与
  32K/64K + 80%/90% prefix cache（复用 `run_prefix_repetition_matrix.py`）；
- 关注：EP 组内 TP=2 后，长 prefill 的 `scatter_add_local` 走 hybrid（`refs<topk`），
  确认无挂死、TPOT 无异常。

### P4 EPLB 决策（按 P3 结果，0.5 天）

先只统计不重排：

```bash
--enable-eplb \
--eplb-config '{"num_redundant_experts":0,"step_interval":1000000,"log_balancedness":true}'
```

- balancedness ≈1.0 → 不做 EPLB，转为按 topk 频率做非均匀放置或维持 EP4；
- balancedness >1.2 → 用真实业务流量复测；仍偏斜才考虑
  纯 EP8 + EPLB（先 `num_redundant_experts=0` 验证重排，再逐步加冗余）。
- 注意：本栈 W4A16 monolithic kernel 目前**没有冗余专家支持**
  （`dlc_kernels/moe/` 无 redundant/eplb 代码），`num_redundant_experts>0`
  在 kernel 补齐前不要上生产。

## 4. 启动命令

### 4.1 EP4（ep=4 + 组内 TP2，推荐先测这个）

高并发版（4K 上下文，32 并发）：

```bash
cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT=18005 PYTHONUNBUFFERED=1
export MAX_MODEL_LEN=4096 GPU_MEMORY_UTILIZATION=0.85

setsid stdbuf -oL -eL bash start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 32 \
  --enable-expert-parallel \
  --moe-ep-size 4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > /root/workspace/log/ep4_$(date +%Y%m%d_%H%M).log 2>&1 &
```

长上下文版（默认 131072 上下文，8 并发，其余相同）：

```bash
export MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85
... --max-num-seqs 8 --enable-expert-parallel --moe-ep-size 4 ...
```

等价的裸 `vllm serve`（不经过 launcher，参数与上面完全一致，便于别的机器复用）：

```bash
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_COPY_ASYNC=O0
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_LOGGING_LEVEL=INFO

/root/workspace/.venv/bin/vllm serve /data/models/GLM-5.3-Flash-Mix \
  --served-model-name GLM-5.3-Flash-Mix --language-model-only --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" --block-size 256 \
  --tensor-parallel-size 8 --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --trust-remote-code --port "${PORT}" --enable-logging-iteration-details \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kernel-config '{"enable_jit_warmup": false}' \
  --max-num-batched-tokens 4096 --max-num-seqs 32 \
  --enable-expert-parallel --moe-ep-size 4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

> `--moe-ep-size` 是 vllm-cl 的兼容开关（`vllm_cl/patch/patch_legacy_adaptation.py`）：
> 必须与 `--enable-expert-parallel` 同时给；要求 `tp_size % N == 0`；
> `N<=1` 等于不启用（走上游拉平=EP8）。`vllm serve --help=all | grep moe-ep-size` 可查。

### 4.2 对照用 EP8 / TP8

```bash
# EP8：去掉 --moe-ep-size 4 即可
... --enable-expert-parallel ...
# TP8：两个 EP 参数都不给
...
```

## 5. 停止与复位

```bash
# 1) 停服务（不要用 pkill -f multiprocessing.spawn，会连自己 shell 一起杀）
ps -eo pid,cmd | awk '/spawn_main|vllm serve/ && !/awk/ {print $1}' > /tmp/kp.txt
while read p; do kill -9 "$p" 2>/dev/null; done < /tmp/kp.txt
ps -eo pid,comm | awk '/VLLM::/ {print $1}' | while read p; do kill -9 "$p" 2>/dev/null; done

# 2) 设备复位（异常退出/挂死后必须做）
cltechpd_clnt -s --full
```

## 6. 压测脚本与记录

```bash
cd /root/workspace/work-tests/glm53-flash

# 短上下文 decode（in 49 / out 64）
for c in 16 32 64; do
  /root/workspace/.venv/bin/vllm bench serve --backend openai-chat \
    --base-url http://127.0.0.1:18005 --endpoint /v1/chat/completions \
    --model GLM-5.3-Flash-Mix --tokenizer /data/models/GLM-5.3-Flash-Mix \
    --trust-remote-code --dataset-name random --random-input-len 49 \
    --random-output-len 64 --num-prompts $c --max-concurrency $c --ignore-eos \
    --temperature 0 --seed 0 --ready-check-timeout-sec 0 --disable-tqdm \
    --save-result --result-dir log/c$c --result-filename result.json
done

# 2K 输入 C8 ×3
for i in 1 2 3; do
  ... --random-input-len 2048 --random-output-len 256 --num-prompts 8 --max-concurrency 8 ...
done

# 混批回归（271-token 路径）
python repro_moe_w4a16_hang_20261201.py --rounds 2
```

每次记录：`result.json` 的 `completed/failed`、`mean_ttft_ms`、`mean_tpot_ms`、
`output_throughput`、`spec_decode_acceptance_rate`，以及服务日志里的
`[EP Rank ...]`、`Available KV cache memory`、`non-default args`。

## 7. 风险与回滚

| 风险 | 处置 |
|---|---|
| 服务挂死（RPC `sample_tokens` 超时） | 记录 `peek_stuck.sh -t N` 输出 → §5 停止 + `cltechpd_clnt -s --full` |
| EP 下长 prefill 挂死（hybrid reduce） | 立即回退到 `--moe-ep-size 4` 之外：先退 TP8 验证，再把日志交 kernel 组（参考 op_requests/21b） |
| MTP 接受率异常下降 | 对比 no-MTP 同场景；确认是否 `_decode/_decode_32` 或 EP partial 粒度导致 |
| 显存不足起不来 | 降 `max_num_seqs`（8→4）或 `MAX_MODEL_LEN`；不要把 `gpu_memory_utilization` 抬到 0.9 以上 |
| 需要回滚到生产配置 | TP8：去掉 `--enable-expert-parallel --moe-ep-size`，其余参数不变 |

## 8. 交付物

1. `GLM-5.3-Flash_EP并行测试报告_*.md`：P1–P3 的表格 + 结论 + 推荐默认配置；
2. 若有挂死/精度异常：按 `op_requests/21b` 的格式补一单；
3. 更新 `GLM-5.3-Flash_EP专家并行开启与性能对比_2026-12-01.md` 的数值与结论
   （单次运行 → 3 次中位数）。
