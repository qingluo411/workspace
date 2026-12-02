<!-- 目标仓库 Issue Form：op_bug.yml（算子缺陷） -->
<!-- 生成日期：2026-12-02；来源：MegaKDA 接入验证（heilong-megakda） -->
<!-- 关联：#04/04b KDA recurrent decode、doc/glm53_kda_megakernel_sim.md、
     work-docs/glm53flash/GLM-5.3-Flash_MegaKDA融合算子_评估与接入方案_20261202.md -->

# [Operator Bug] custom_kda_fused_chain：部分接受（accepted < tokens）时接受行与 split 链不一致

## 一句话

满接受时 megakernel 与 conv→recurrent→gate 三段链**逐值一致**（含 B=8/T=4 线上形状）；
但把 `num_accepted_tokens` 设为 **tokens/2** 后，**连"接受前缀"的行也不一致**
（98% 元素超出 rtol=2e-2/atol=3e-4）。生产 MTP 的接受率约 55%，因此这条路径不能上线。

## 影响

| 场景 | 结果 |
|---|---|
| 满接受（accept == tokens） | 与 split 链一致；op 级 11/11 通过（H=8/16/4，B=1/3/8，T=1/4/5/8/12/16/32） |
| **部分接受（accept < tokens）** | 8/11 用例失败；conv 池、输出、state 全部不一致 |
| 模型级（EP4 + MTP3，4K，C8） | 服务可启动、融合路径生效，但**输出为词序错乱**（答案语义对、句子被打散） |

## 环境

- 硬件 TYD ×8、TP=8；kernel `perf-apply-20261128` + `custom_kda_fused_chain`
  （来源 `origin/heilong-megakda`，`57d5939c2`）
- pytorch `torch.dlc_kda_fused_chain`（本地 `d3e8b8b24b`）
- 测试：`DLC_Custom_Kernel/pytorch_test/test_kernel/attention/kda/test_kda_fused_chain.py`

## 复现（op 级，30 秒）

```bash
cd /root/workspace/DLC_Custom_Kernel
DLC_FUSED_CHAIN_TEST=1 DLC_FUSED_CHAIN_ACCEPT_DIV=2 \
DLC_FUSED_CHAIN_ACCEPTED_ONLY=1 PYTHONPATH=$PWD \
/root/workspace/.venv/bin/python -m pytest \
  pytorch_test/test_kernel/attention/kda/test_kda_fused_chain.py -q
# 期望：全部通过；实际：8 failed（accept=tokens//2）
```

`ACCEPT_DIV=1`（满接受）时同一条命令 11/11 通过；`ACCEPTED_ONLY=1` 只比较接受行，
仍然失败 —— 说明不是"被拒绝 token 的垃圾值"问题。

## 我们这一侧的调用约定（与 split 链完全一致）

```
slots    = spec_state_indices_tensor[:, 0][:B]        # 每请求一个正 slot
qsl      = spec_query_start_loc[:B+1]                 # 每请求 4 token（1+num_spec）
accepted = num_accepted_tokens                        # 与传给 dlc_kda_recurrent_decode 的同一个张量
raw_g    = g1   (f_b_proj 输出, [N,H,128] bf16, 含 dt_bias 由 kernel 加)
raw_beta = beta (raw bf16, kernel 内 sigmoid)
state    = 同一 [pages,H,128,128] fp32 池；conv 池 = [pages,3,3H*128]（融合模式已收窄到 3）
```

split 链的对照调用（本树 ABI）：

```python
torch.dlc_kda_causal_conv_update(qkv, w4d, conv_pool, slots,
        query_start_loc=qsl, num_accepted_tokens=accept, max_query_len=num_spec+1)
torch.dlc_kda_recurrent_decode(q4, k4, v4, g4, beta3, A_log, dt_bias, state,
        slots, qsl, accept, lower_bound=-5.0, scale=128**-0.5)
```

## 想请算子组确认/修复的点

1. **`accepted` 的精确语义**：是"提交前缀长度（1..T）"还是"接受的 draft 数（0..T-1）"？
   分核/conv 窗口是否按 accepted 截断？我们两处都试过一致地传同一张量，
   但部分接受下仍然不一致。
2. **接受行也不一致**，请确认 megakernel 在处理 `accept < T` 时：
   - conv 的 3-tap 窗口是否使用**步进前**的历史（split 链的 conv update 会按 accepted 回滚后再算）；
   - recurrent 的初始 state 是否使用**提交前**的 state；
   - 是否存在"先按 accepted 写回池、再继续用 VMEM 计算"导致输出行与 split 不同的顺序依赖。
3. 若这是**设计上允许的差异**（例如只保证跨步最终 state 一致、不保证逐步输出逐值一致），
   也请明确 —— 那我们需要改为"每步只用融合输出做采样、但以 split 结果做校验"的方案，
   而不是直接替换。

## 附：我们已排除的可能

- 满接受时 conv 池逐位一致（`rtol=0, atol=0`）、state 误差 5e-3/2e-6 → 布局/ABI 正确；
- conv 池宽度已按 kernel 要求收窄为 `conv_kernel-1 = 3`（原为 3+num_spec=6）；
- 所有操作数已按 kernel 的 `check()` 条件在 Python 侧校验并 contiguous 化；
- 生产 warmup 的单页池已用 `S>1` 门槛排除（否则 kernel 会断言 `invalid geometry`）。
