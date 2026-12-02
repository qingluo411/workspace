<!-- 目标仓库 Issue Form：op_bug.yml（算子缺陷） -->
<!-- 生成日期：2026-12-01；来源：lanta_fix_8535_261201 分支验证 -->
<!-- 关联：#21 21_dlc_fused_moe_w4a16_deterministic_expert_reduce.md（同一算子的确定性需求）、
     work-docs/glm53flash/GLM-5.3-Flash_MoE_W4A16_HBM_reduce挂死_2026-12-01.md（完整排查记录） -->
<!-- 需求类型：修复已有算子（HBM gather/reduce 路径在中等 token 批次上挂死设备） -->
<!-- 优先级：P0（阻塞 #8535 确定性修复上线） -->

# [Operator Bug] dlc_vllm_fused_moe_w4a16_awq_col_major：HBM reduce 路径在 271-token 批次上挂死设备

## 一句话

`lanta_fix_8535_261201` 把 W4A16 MoE 的输出归约从 CMEM scatter 改成**恒走 HBM
gather/reduce**后，**271 个 token 的 MoE 批次**会让设备**静默停住**：两个 XYS 都是
`run_state = Halted`、DMA 队列 tail == complete head（已排空）、Scarlar/Vector 无任何
错误位，但主机侧该次提交的完成事件永远不回，`current_task_num` 一直 >0，服务
300 s 后报 `RPC call to sample_tokens timed out`。

同形状改回 CMEM scatter（分支前行为）后 12/12 bench 全过；2048-token 的 HBM 路径本身正常。

## 影响

| 场景 | 结果 |
|---|---|
| C8 2048/256（`num_tokens=2048`，HBM reduce） | 正常；8/8 完成，热 TPOT 67 ms |
| 同 seed 连跑 C1→C2→C4，C4 首步（prefix cache 命中，3 decode + 1 个 268-token 续 prefill，MoE `num_tokens=271`） | **3/3 必挂**；bench 3/4 完成、1 个 300 s 超时 |
| 同上但 kernel 恢复分支前 `scatter_on_cmem` 判定（271 → CMEM scatter） | 12/12 bench 通过（C1/C2/C4 ×3 轮 + C8 ×3） |

严重性：**整机服务静默卡死**（不是数值错，是设备侧停住且无报错），只能靠
`cltechpd_clnt -s --full` 复位恢复；且 #8535 的确定性修复因此无法默认开启。

## 环境

- 硬件：TYD ×8，TP=8，驱动 `Driver Version_v26.0.1` / `Api_Version_26`
- kernel：`DLC_Custom_Kernel` `perf-apply-20261128`（= `lanta_fix_8535_261201` rebase + 本地 MoE prefill）
- pytorch：`release-glm53flash` `perf-apply-20261128`（含 #8535 的 python 侧改动）
- 模型：`/data/models/GLM-5.3-Flash-Mix`（hidden 4096、moe_inter 2048、288 experts、topk 8、group 128）
- 服务：`--max-num-batched-tokens 4096 --max-num-seqs 8`，`MAX_MODEL_LEN`/`gpu_memory_utilization` 用默认（131072 / 0.85）

## 复现（服务级，最省事）

```bash
cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT=18005 PYTHONUNBUFFERED=1
setsid stdbuf -oL -eL bash start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 > /root/workspace/log/moe_hang/service.log 2>&1 &

# 同 seed 连跑 C1 → C2 → C4（脚本里已封装，--rounds 2 复跑确认）
python /root/workspace/work-tests/glm53-flash/repro_moe_w4a16_hang_20261201.py --rounds 2
```

第三个请求批（C4）首个 iteration 之后不再出 iteration；300 s 后
`TimeoutError: RPC call to sample_tokens timed out`。

失败步的 scheduler dump：

```
Continuous batch: 3 prefill (3864 tokens), 1 decode (1 tokens), 0 waiting
Iteration(260): 3 context requests, 3864 context tokens, 1 generation requests
```

## 挂住时的设备/主机证据（关键，可与普通慢负载区分）

```bash
cd /usr/local/chipltech/cl_tools/CsrAccess
bash peek_stuck.sh -t 0      # 逐卡执行
```

```
Kernel idx: 0x44 (68)   Total batch size: 0x80 (128)
custom_vllm_fused_moe_w4a16_col_major_g128_align   shape=[4096, 271]
run_state = Halted
DW  tail 0x157  complete head 0x157  PASS        # DMA 队列已排空
Scalar Errors: 空   Vector Program/Fatal Errors: 空
```

```bash
py-spy dump --pid <VLLM::Worker_TPn>
# 8 个 rank 全部停在 AsyncGPUModelRunnerOutput.__init__ -> _sampled_token_ids.to("cpu")

gdb -p <VLLM::Worker_TPn>
p *(int*)&((DriverDevice*)g_state.m_runner->GetDeviceById(0))->current_task_num
$1 = 5                                   # 运行时仍认为 5 个任务未完成
p ...->assertion_status_                 # synSuccess
p ...->vmem_faulted_                     # false
```

`DLC_SYN_VERBOSE=1` 时 8 个 rank 的最后一条 kernel 日志一致停在采样收尾
（`custom_convert_element_type_32bit`，`[4] -> [4]`），说明模型主体 kernel 都已入队，
挂点在 batch 完成/D2H 这一环。

## 已做的二分（用于收窄，避免重复劳动）

| # | 配置 | 结果 |
|---|---|---|
| 0 | 分支原样（恒 HBM reduce + 新 CMEM 输入 gather + `_decode/_decode_32`） | 挂死 3/3 |
| 1 | 强制 base kernel（不用 `_decode/_decode_32`） | 仍挂（3/4 + 1 超时） |
| 2 | `--no-async-scheduling` | 仍挂 |
| 3 | HBM reduce + 旧输入 gather（`HBMtoVMEM2_sp_aligned`） | 仍挂 |
| 4 | HBM reduce + 关闭 `scatter_add_local`（走 hybrid DMA 归约） | 仍挂 |
| 5 | **分支前 `scatter_on_cmem` 判定**（271 → CMEM scatter） | **12/12 通过** |
| 6 | 2048-token 的 HBM 路径（C8 2048/256） | 通过 8/8 |

→ 与 decode 变体、输入 gather、`scatter_add_local` 都无关；问题在 **HBM
gather/reduce 路线对中等 token 批次的处理**，且不是整条路线不可用（2048 正常）。

## 补充：EP 下的表现（2026-12-02）

开启 `--enable-expert-parallel` 后（`expert_map` 把非本 rank 专家置 -1），
`token_ref_counts[t] < topk`，因此：

- **≤1024 token** 的批次仍走 CMEM scatter（`scatter_on_cmem == true`），
  与 EP 无关，实测正常；
- **>1024 token** 的 prefill 走 HBM，且 `scatter_add_local()` 必然不命中、
  退到 hybrid DMA 归约。EP8/EP4 下 2048-token prefill（C8 2048/256）各跑 3 次
  以上均未挂死。

说明 271-token 的挂死与本节的 fast/hybrid 分叉**无关**（该形状在 A/B 中
两种 reduce 都挂），问题更可能在 HBM 路线中 reduce 之前的环节
（`batch_fused_experts` 的 HBM 写出 / `gathered_output` 行范围）或
`num_tokens` 非 128 倍数时的对齐处理。

## 建议排查点（按可疑度排序）

1. **`num_tokens` 奇偶 / ALIGN 边界**：本次挂死批次 `num_tokens=271`
   （`ALIGN128(271)=384`，`token_end` 计算得 `[0,128) / [128,271)`）。
   建议先做纯 prefill 的 op 级扫描（268/269/270/271/272/384/385），
   确认是否与"奇数 token + 128 对齐"相关，而**不依赖** decode 行混批。
2. **`scatter_add_mainLoopTokens` 的 `bz`/tile 分支**
   （`dlc_kernels/moe/vllm_fused_moe.hpp:2427`）：
   `smem_max_bz = (avail_smem_size/4)/topk & ~127`，`bz < 128` 会进入本分支新增的
   tile 路径；`avail_smem_size` 是 `smem_size + smem_addr - tsps_token_offsets`
   的有符号折算，批次元数据大小变化时容易得到异常值，建议加打印确认 271 批次
   实际走的是哪条路径。
3. **`gathered_output` 的 2D DMA 边界**：`scatter_add_local_impl`
   （`dlc_kernels/moe/scatter_add_local.hpp`）里
   `dlc_dma_new(gathered + (prefetch_rows*hidden + source_offset)/32, HBM, …,
   (rows-prefetch_rows)*128, hidden, 128, …)` 与
   `output + h/64, …, tokens*128, 128, hidden/2`：
   请核对 tensor 偏移单位（32-word）与 DMA 的 `len/stride`（4-byte word）在
   `tokens` 非 128 倍数时是否仍严格落在 `num_tokens*topk*ALIGN128(hidden)` 内。
4. **CMEM 复用冲突**：`scatter_add_local_impl` 的 `prefetch` 与
   `batch_fused_experts` 的 CMEM 输入 gather 都用
   `mem->cmem_addr + get_device_id()*(cmem_size/1024*4)` 这一 16MB 切片；
   虽然逻辑上 reduce 在 gather 之后，但建议确认两者不会在同一批次内重叠使用。
5. **静默挂死而非报错**：设备 `Halted` 但主机等不到完成，怀疑 kernel 中途
   `return`（未走 CRT epilogue 的 batch 收尾）或某个 DMA 被静默丢弃。
   若短期内难定位，建议先让 runtime 在"Halted + 队列空 + 无错误"时超时报错，
   避免整机静默卡死（已在主文档第 8 节提给运行时同事）。

## 临时规避（已落地，kernel 修复后可回退）

`DLC_Custom_Kernel/dlc_kernels/moe/vllm_fused_moe_w4a16_col_major_g_impl.hpp`
（commit `db1da46a6`）：

```cpp
// 分支前判定；仅大 batch 走确定性 HBM reduce
bool scatter_on_cmem = (2 * num_tokens * ALIGN128(hidden_size)) <= (2048 * 4096);
```

即 ≤1024 token 回到 CMEM scatter（`#8535` 的小 batch 不确定性仍在），
>1024 token 继续走 HBM reduce（已实测 2048 正常）。

## 期望

修复后请保证：`num_tokens` 在 1..4096 区间扫描（纯 prefill、混批、以及
MTP decode 的 17..32 行）都不会出现设备停住；我们会用
`work-tests/glm53-flash/repro_moe_w4a16_hang_20261201.py --rounds 3`
回归，确认无挂死后把 `scatter_on_cmem` 改回恒 `false`，正式关闭 #8535。
