# GLM-5.3-Flash：W4A16 MoE HBM reduce 路径设备挂死（lanta_fix_8535）

日期：2026-12-01
涉及分支：kernel `lanta_fix_8535_261201`、pytorch `lanta_fix_8535_261130`
（#8535：W4A16 MoE 归约顺序随 batch 变化 → 同 token 不同结果）

## 1. 结论摘要

1. 该分支的 **decode32 专门化**、**bf16 走 base kernel** 修复可以保留；
2. 但分支把 W4A16 输出归约**从 CMEM scatter 改成恒走 HBM gather/reduce**，
   在 **中等 token 数（本次 271）的混合 prefill+decode 步**上会让设备**静默停住**：
   核心 `Halted`、DMA 队列 tail==head（已排空）、无 assert、无 vmem fault，
   而主机 `current_task_num` 仍 >0 并永久等待该次提交的完成。
3. 复现率 **3/3**（同 seed 的 C1→C2→C4 第三次 bench）；把归约判定恢复为分支前的
   CMEM scatter 决策后 **12/12 个 bench 全部完成**。2048-token 的 HBM 路径本身正常。
4. 已落地的稳定配置：**保留分支其余改动，恢复分支前的 `scatter_on_cmem` 判定**
   （≤1024 token 走 CMEM，>1024 token 仍走 HBM 确定性归约）；
   并把 pytorch 侧每次调用的大块 `at::empty` 换成按 device 复用的常驻 staging 缓冲。

## 2. 复现环境

| 项 | 值 |
|---|---|
| 硬件 | TYD ×8，TP=8，驱动 v26.0.1 |
| 模型 | `/data/models/GLM-5.3-Flash-Mix`（hidden 4096，moe_inter 2048，288 experts，topk 8，group 128） |
| 端口 | 18005 |
| kernel | `DLC_Custom_Kernel` 分支 `perf-apply-20261128`（含 8535） |
| pytorch | `release-glm53flash` 分支 `perf-apply-20261128`（含 8535 + staging 缓存） |

启动（关键点：`stdbuf` 让 worker 行缓冲，assert/错误能立刻落盘）：

```bash
cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT=18005 PYTHONUNBUFFERED=1
setsid stdbuf -oL -eL bash start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 \
  > /root/workspace/log/<run>/service.log 2>&1 &
```

> `MAX_MODEL_LEN` 用默认 131072、`gpu_memory_utilization` 默认 0.85；
> 0.80 或 `--max-num-seqs 64` 会因 KDA state pool 容量不足起不来
> （`Not enough KV cache memory for sparse MLA plus Mamba state`）。

## 3. 复现步骤（最短路径）

同一 seed 连跑 C1 → C2 → C4；第三次（C4）第一个请求会挂住 300 s 后
`TimeoutError: RPC call to sample_tokens timed out`。

```bash
B=http://127.0.0.1:18005; M=/data/models/GLM-5.3-Flash-Mix
for c in 1 2 4; do
  /root/workspace/.venv/bin/vllm bench serve --backend openai-chat \
    --base-url $B --endpoint /v1/chat/completions --model GLM-5.3-Flash-Mix \
    --tokenizer $M --trust-remote-code --dataset-name random \
    --random-input-len 2048 --random-output-len 128 \
    --num-prompts $c --max-concurrency $c --ignore-eos --temperature 0 \
    --seed 11 --ready-check-timeout-sec 0 --disable-tqdm
done
```

触发条件是 **prefix cache 命中后的混合 batch**：C1/C2 已把 seed 11 的 2048-token
prompt 写入 cache，C4 的首步是「3 个 decode + 1 个 268-token 续 prefill」，
模型侧 MoE `num_tokens = 271`。

失败时的 scheduler dump（`service*.log` 中 `Dumping scheduler output`）示例：

```
Continuous batch: 3 prefill (3864 tokens), 1 decode (1 tokens), 0 waiting
Iteration(260): 3 context requests, 3864 context tokens, 1 generation requests
--- 之后不再有 iteration，300s 后 EngineDeadError ---
```

## 4. 现场证据（挂住时采集）

```bash
# 每个 rank 的 batch 位置 + 当前 SMEM 中的 kernel 参数
cd /usr/local/chipltech/cl_tools/CsrAccess
for t in 0 1 2 3 4 5 6 7; do bash peek_stuck.sh -t $t; done
```

典型输出：

```
Kernel idx: 0x44 (68)   Total batch size: 0x80 (128)
custom_vllm_fused_moe_w4a16_col_major_g128_align   shape=[4096, 271]
run_state = Halted
DW  tail 0x157  complete head 0x157  PASS      # DMA 队列已排空
Scalar/Vector Errors: 空                       # 无硬件错误
```

主机侧（`gdb -p <Worker_TPn>`）：

```
# py-spy：8 个 rank 全部卡在
#   AsyncGPUModelRunnerOutput.__init__ -> _sampled_token_ids.to("cpu")
# gdb：dlcStreamSynchronize <- custom_device_memcpy <- dlc_tensor_to_cpu_storage
p *(int*)&((DriverDevice*)g_state.m_runner->GetDeviceById(0))->current_task_num
$1 = 5                     # 运行时仍认为有 5 个设备任务未完成
p ...->assertion_status_   # synSuccess
p ...->vmem_faulted_       # false
```

即：**设备侧已停住且队列干净、无任何错误位，但该次提交的完成事件没有回到主机**，
worker 卡在异步输出 D2H 的 `dlcStreamSynchronize` 上，最终 EngineCore 超时。

`DLC_SYN_VERBOSE=1` 下 8 个 rank 的最后一条 kernel 日志一致停在采样收尾
（`custom_convert_element_type_32bit`，`[4] -> [4]`），说明模型主体 kernel 都已入队，
挂点在 batch 完成/拷贝这一环。

## 5. 二分矩阵

| # | 配置 | 结果 |
|---|---|---|
| 0 | 分支原样（恒 HBM reduce + 新 CMEM 输入 gather + decode 变体） | **挂死 3/3** |
| 1 | 强制 base kernel（不用 `_decode/_decode_32`） | 仍挂（3/4 完成 1 超时） |
| 2 | `--no-async-scheduling` | 仍挂 |
| 3 | HBM reduce + **旧**输入 gather（`HBMtoVMEM2_sp_aligned`） | 仍挂 |
| 4 | HBM reduce + 关闭 `scatter_add_local`（走 hybrid DMA 归约） | 仍挂 |
| 5 | **恢复分支前 `scatter_on_cmem` 判定**（271 token → CMEM scatter） | **通过 12/12 bench** |
| 6 | 同上 + 关闭 async（对照） | 通过 |
| 7 | 2048-token 的 HBM 路径（C8 2048/256） | 通过 8/8 |

结论：
- 与 `_decode/_decode_32`、输入 gather、`scatter_add_local` 都无关；
- 与 **HBM gather/reduce 路径在中批 shape（本次 271 token）** 强相关；
- 2048-token 的 HBM 路径正常，说明不是"HBM 路径整体不可用"，更像
  该路径对特定 `num_tokens`/SMEM 布局的组合有缺陷（待算子同事定位）。

## 6. 已落地改动

### kernel（`DLC_Custom_Kernel`，分支 `perf-apply-20261128`）

`dlc_kernels/moe/vllm_fused_moe_w4a16_col_major_g_impl.hpp`：

```cpp
// 分支前判定 + 保留 #8535 的确定性归约（仅大 batch）
bool scatter_on_cmem = (2 * num_tokens * ALIGN128(hidden_size)) <= (2048 * 4096);
if constexpr (moe_wna16_config::scatter_on_cmem == 0) scatter_on_cmem = false;
else if constexpr (moe_wna16_config::scatter_on_cmem == 1) scatter_on_cmem = true;
```

其余（decode32 变体、`active_expert_ids` 划分、输入 gather、tile fallback）保留。

### pytorch（分支 `perf-apply-20261128`）

`aten/src/ATen/native/dlc/FusedOps.cpp`：W4A16 的 FP32 HBM staging
由「每次 `at::empty` 大块临时张量」改为**按 device 复用的常驻缓冲**
（`moe_w4a16_hbm_staging`）。好处：
- 不再在 kernel-launch batch 窗口里反复 malloc/free 数十 MB（host 抖动源）；
- graph capture 期间引用稳定地址；
- 显存峰值不变（vLLM 的 profile 本来就按峰值算 KV）。

### 已知取舍

- 因为 ≤1024 token 回到 CMEM scatter，**#8535 的"同 token 不同集合导致归约顺序变化"
  在小 batch（含 MTP decode）上仍然存在**：C8 同 prompt 贪心输出会出现措辞分叉
  （本次 `25*4` 8 个请求得到 3 种推理措辞，答案都是 100）。
- 需要算子同事把 HBM reduce 的中批挂死修掉后，才能把 `scatter_on_cmem=false`
  作为默认，彻底关闭 #8535。

## 7. 验证结果（stable 配置）

| 场景 | 结果 |
|---|---|
| C1/C2/C4（seed 11）×3 轮 | 9/9 bench 完成；C4 3/3 轮 4 请求全完成（7.0–9.7 s） |
| C8 2048/256 ×3 | 8/8 完成；冷 TTFT 7.22 s / TPOT 81.4 ms / 72.9 tok/s；热 TTFT 0.41 s / TPOT 67.2 ms / 116 tok/s |
| 28K 上下文（C2，needle 在中间） | 2/2 正常取回 `4815162342`，输出连贯 |
| 长上下文后普通请求 | 正常（17 羊谜题答 9） |
| op 级 | `test_glm5_mtp_rejection_and_moe.py` + `test_glm5_new_fused_ops.py` 22 passed（应用分支时验证） |

## 8. 交给算子/运行时的待办

1. **必查**：`custom_vllm_fused_moe_w4a16_col_major_g128_align` 在
   `num_tokens=271`（hidden 4096、288 experts、topk 8）时 HBM reduce 路径让设备静默停住；
   建议从 `scatter_add_mainLoopTokens` 的 `bz`/tile 分支与
   `gathered_output` 的 DMA（`src_stride=hidden`、`dst_stride=128`）边界入手，
   用 `peek_stuck.sh -t <dev>` 复现（本文第 4 节）。
2. **运行时**：一次提交的完成事件丢失后，`current_task_num` 永久 >0，
   主机在 `dlcStreamSynchronize` 上无限等待（`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
   超时才报错）。建议给 `DriverDevice::Wait` 加"设备已 Halted + 队列空 + 无错误"
   的超时诊断，把静默挂死变成明确报错，避免整机服务静默卡死。
3. **复现脚本**：`work-tests/glm53-flash/repro_moe_w4a16_hang_20261201.py`
   （服务级：同 seed 连跑 C1/C2/C4 两轮，打印每个 bench 的 completed/failed；
   有 failed 即判定挂死复现）。

## 9. 环境坑（复现时会踩到）

1. **pytorch 必须带版本号重建**：`USE_CUDA=0 PYTORCH_BUILD_VERSION=2.5.0
   PYTORCH_BUILD_NUMBER=0 python setup.py develop`。漏掉版本号会装成
   `2.5.0a0+git...`，`transformers 5.18.0` 会走另一条导入路径，
   触发 site-packages 里 `transformers/integrations/accelerate.py`
   的 `NameError: name 'nn' is not defined`，服务起不来。
2. **`pkill -f multiprocessing.spawn` 会把自己那条 shell 一起杀掉**，
   清理残留 worker 请用 PID 列表：
   `ps -eo pid,cmd | awk '/spawn_main|vllm serve/ && !/awk/ {print $1}'`。
3. 挂死之后设备状态是"假干净"：直接重启会报
   `Init: device 0 has active clients but invalid initialization flags 0x0`，
   必须 `cltechpd_clnt -s --full` 做一次 full soft reset。
4. `peek_stuck.sh` 读的是 SMEM 里**最后一次写入**的 kernel 配置，
   在 batch 流水场景下不一定等于真正卡住的那个 kernel；判断"是否真停住"
   要看 `run_state = Halted` + DMA tail==head + 主机 `current_task_num`。
