# GLM-5.3-Flash：MegaKDA 融合算子（heilong-megakda）评估与接入方案

日期：2026-12-02
kernel 仓：`DLC_Custom_Kernel` 分支 `perf-apply-20261128`
来源分支：`origin/heilong-megakda`（最终提交 `57d5939c2 refactor: make fused chain the sole KDA megakernel`）

## 1. 结论

**可用，已在真机（TYD）验证**；但**只覆盖 decode / 短链 verify**，长上下文 chunk prefill
仍需保留现有路径。

- 已应用并编译通过：`dlc_kernels/megakernel/kda_fused_chain.cpp`（562 行）+ 注册项
  `custom_kda_fused_chain`（`dlc_src/kernel_info.yaml`），commit `11f59df17`；
- 等价性测试 **8/8 通过**（真机）：输出 `rtol=2e-2/atol=3e-4`、state `5e-3/2e-6`、
  conv 池 **bit-exact**、null slot 0 未被改写、两个"忽略输出"确实未被写
  （commit `27d8130e6`，含本树 split-op ABI 适配）；
- 预期收益：该负载下 KDA 三段合计占 decode kernel cycle **11.24%**
  （recurrent 10.27% + conv 0.76% + gate 0.21%），按分支实测 2.7–7.3×
  推算 decode step 可省 **约 6–9%**；对 prefill 无收益。

## 2. 它融合了什么

单个 kernel 内完成：

1. causal depthwise Conv1d（4 tap，无 bias）+ SiLU；
2. safe-gated KDA 递推（含 `A_log`/`dt_bias`、`lower_bound=-5`、`scale=1/sqrt(128)`）；
3. weighted RMSNorm + sigmoid 输出 gate。

QKV / gate 投影 GEMM 与 `o_proj` 仍在 kernel 外。

## 3. ABI 与限制（摘自分支文档 + 本地实测）

| 参数 | 形状（torch 视角） | 说明 |
|---|---|---|
| projected QKV `x` | `[N, 3*H*128]` bf16 | N = 所有请求 token 数之和，**必须 contiguous、无 view** |
| conv weight `w` | `[3*H*128, 4]` fp32 | tap-major |
| conv 池（in/out） | `[S+1, 3, 3*H*128]` bf16 | paged，slot 0 = null |
| raw forget gate `g` | `[N, H, 128]` bf16 | |
| raw beta | `[N, H]` bf16 | |
| `A_log` / `dt_bias` | `[H]` / `[H,128]` fp32 | |
| 递归 state（in/out） | `[S+1, H, 128, 128]` fp32 | paged，slot 0 = null，**物理行 = K**（= 我们的 `[S,H,Dv,Dk]`） |
| 输出 gate `z` / norm weight | `[N,H,128]` bf16 / `[128]` bf16 | |
| slots / query offsets / accepted | `[B]` / `[B+1]` / `[B]` int32 | 与现有 spec 语义一致 |
| gated output | `[N, H, 128]` bf16 | |
| 兼容输出（**不会被写**） | `[N, 3*H*128]`、`[N,H,128]` bf16 | 需传入，不能复用业务 tensor |
| scalars | fp32/int32 | `lower_bound, scale, use_accepted, B, eps` |

限制：

- **只支持 decode 与短链 verify**（分支 scale 用例覆盖 T≤12–16，回归含 T=32），
  **不支持长上下文 chunk prefill / tree verify**；
- 本地 head 数 H ∈ {2,4,8,16,32,64}（TP8→H=8，TP16→H=4，TP4→H=16）；
- 模型常量固定：64 global heads、Dk=Dv=128、`lower_bound=-5`、`scale=1/sqrt(128)`、
  conv 4 tap 无 bias、SiLU；
- 所有 tensor 必须是 canonical contiguous（不能传 view / storage offset）；
- 每个 live 请求的 slot 必须唯一且为正；0/-1 输出 0 且不更新池；
- 同一 live slot 的多次 launch 需调用方串行（我们单 stream 顺序执行，满足）。

## 4. 与本树现有 KDA 链的契合度（关键，决定接入成本）

| 项 | 现状 | 是否匹配 |
|---|---|---|
| conv 池分页 + `null_state_id=0` | `_conv_update_op` 已是 paged、`null_state_id=0` | ✅ 一致 |
| spec 语义 | 已有 `query_start_loc` + `num_accepted_tokens` + `max_query_len` | ✅ 一致 |
| state 布局 | `[S,H,Dv,Dk]`（#05 统一定义） | ✅ 与 `[S+1,H,128,128]` 物理行=K 一致（8/8 测试已证） |
| q/k/v view | 现有路径把 `filtered` 切成 q/k/v **view** 传给 recurrent（#04c 的隐患源） | ✅ **融合后不再需要**，天然规避 strided-view 风险 |
| 4D ABI 差异 | 本树 `dlc_kda_recurrent_decode` 需 `[1,N,H,D]` | ⚠️ 只影响测试基线，不影响融合 kernel |
| rmsnorm+sigmoid gate | 独立 op `dlc_kda_rmsnorm_sigmoid_gate` | ✅ 被融合吸收 |

## 5. 接入方案（三层，按顺序）

### 5.1 kernel 层（已完成）

- 新增 `dlc_kernels/megakernel/kda_fused_chain.cpp`；
- `dlc_src/kernel_info.yaml` 增加 `custom_kda_fused_chain: kda_fused_chain`；
- `bash build.sh -j 64` 增量 14 s 通过，已安装。
- 注意：分支里另外那些 conv3d/expand/topk/mhc_pre/scatter 变更与本主题无关，**未取**。

### 5.2 pytorch 层（已完成）

已实现并验证：

- `aten/src/ATen/native/dlc/KdaRecurrentDecode.cpp` 追加
  `dlc_kda_fused_chain_impl` + `dlc_kda_fused_chain`
  （commit `d3e8b8b24b`）：形状/dtype/contiguous/alias 校验，`use_accepted`/`B`
  由张量推导，兼容输出由调用方传入 scratch；
- `native_functions.yaml` 注册为可变 op，`autogen: dlc_kda_fused_chain.out,
  dlc_kda_fused_chain_functional`（torchgen 要求可变 op 必须成组）；
- 编译安装通过；`torch.dlc_kda_fused_chain` 可见；
- 分支自带的等价性测试改为调用**这个 aten op**后仍 **8/8 通过**
  （`pytorch_test/test_kernel/attention/kda/test_kda_fused_chain.py`）。

### 5.2b pytorch 层（原始草案，已被上面取代）

新增 aten op（与 `dlc_kda_recurrent_decode` 同风格）：

```
torch.dlc_kda_fused_chain(x, w, conv_pool, slots, starts, accept,
                          g, beta, A_log, dt_bias, state_pool,
                          z, norm_weight, dummy_a, dummy_b, out,
                          lower_bound, scale, use_accepted, B, eps)
```

- 在 `aten/src/ATen/native/dlc/` 新增 impl，注册到 `FusedOps.cpp` 与 `.pyi`；
- 参数校验按 §3（形状/dtype/contiguous/slot>0）；
- 两个"兼容输出"由 op 内部按需 broadcast 成 0-stride 视图或使用调用方 scratch，
  **避免每次分配 `N*3H*128` bf16**；
- 单测：把分支的 `test_kda_fused_chain.py` 改成本仓库的 op 级用例（已有 8/8 基线）。

### 5.3 vllm-cl 层（部分完成：封装 + 门槛已就绪，forward 改线待做）

已实现（commit `405cfd3`）：

- `kda_fused_chain_dlc(...)`：按 kernel ABI 组参，conv/state 池分页 + null slot 0，
  `slots/query_start_loc/num_accepted` 转 int32，两个兼容输出用**按形状缓存的
  scratch**（`_KDA_FUSED_CHAIN_SCRATCH`），避免热路径分配；
- `kda_fused_chain_supported(...)`：拒绝 prefill / tree 输入 / 每请求 >32 token /
  H 非 2 的幂；实测 decode 形状返回 True、512-token prefill 返回 False；
- 端到端冒烟：H=8、B=2、T=4 调 wrapper → `out (8,8,128) bf16` 有限、state 有限；
- 开关 `VLLM_DLC_KDA_FUSED_CHAIN=1`（**默认关**），保证当前路径不受影响。

**forward 改线的落点（下一步，约 1 天）**：

`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`：

1. `_forward_core_fused_norm(self, mixed_qkv, b, a, output_gate, core_attn_out)`
   —— 现在内部是 `_forward_core(...)`（conv + recurrent）+ `_rms_norm_gated_cuda(...)`，
   **这正是 conv/recurrent/norm 三件事的唯一汇合点**；
2. 在该函数入口插入：
   ```python
   if (kda_fused_chain_enabled()
       and attn_metadata.num_prefills == 0
       and attn_metadata.spec_sequence_masks is None       # 仅普通 decode
       and kda_fused_chain_supported(mixed_qkv, self.kv_cache[0], self.kv_cache[1],
                                     attn_metadata.non_spec_query_start_loc,
                                     num_prefills=attn_metadata.num_prefills)):
       out = kda_fused_chain_dlc(
           mixed_qkv, self._kda_conv_weight_4d, self.kv_cache[0], self.kv_cache[1],
           slots=attn_metadata.non_spec_state_indices_tensor,
           query_start_loc=attn_metadata.non_spec_query_start_loc,
           num_accepted_tokens=attn_metadata.num_accepted_tokens,
           raw_g=b, raw_beta=a, a_log=self.A_log, g_bias=self.dt_bias,
           gate=output_gate, norm_weight=self.norm.weight, eps=self.norm.eps)
       core_attn_out[:out.shape[0]].copy_(out)   # 或直接写 core_attn_out
       return
   ```
   （`b` 是 raw forget gate、`a` 是 raw beta；命名沿用上游 `split_ba` 的返回顺序，
   接入时需按实际语义核对——这是最容易搞反的一处）
3. spec decode（`spec_sequence_masks is not None`）与 prefill 保持现有路径，
   第一版**只开普通 decode**，spec/MTP verify 作为第二步（kernel 支持链式 verify，
   但需要把 `spec_state_indices_tensor` 与 `num_accepted_tokens` 的语义对齐）。

### 5.3b 原始接入草案（保留参考）

`vllm_cl/patch/patch_kda.py` 的 decode 分支：

```python
use_fused = (num_tokens_per_req <= 32 and heads in {2,4,8,16,32,64}
             and state_pool is paged and conv_pool is paged)
if use_fused:
    out = torch.dlc_kda_fused_chain(x, w, conv_pool, slots, qsl, accept, g, beta,
                                    A_log, dt_bias, state_pool, z, norm_weight,
                                    dummy_a, dummy_b, out, -5.0, 128**-0.5,
                                    int(accept is not None), B, eps)
else:
    ... 现有 conv → recurrent → gate 路径 ...
```

要点：

- **chunk prefill 路径完全不动**（kernel 不支持长序列）；
- 融合后不需要再构造 q/k/v view，`_rearr()` 的 contiguous 处理可保留（x 仍需 contiguous）；
- 两个 dummy 输出建议用模块级 scratch（按 `(N, 3H*128)` / `(N,H,128)` 缓存）；
- graph capture 友好：`slots/starts/accept` 都是每次 launch 的输入，和现有 op 一致；
- 保留开关（如 `VLLM_DLC_KDA_FUSED_CHAIN=1`），便于 A/B 与回退。

## 6. 验证与收益预期

| 阶段 | 方法 | 目标 |
|---|---|---|
| op 级 | `test_kda_fused_chain.py`（8 组 H/B/T）+ syntest | 已 8/8 通过 |
| 模型级正确性 | 17 只羊 / 25×4 / 28K needle / MTP 接受率 | 与现状一致（±1pp） |
| decode 性能 | C1/C8 TPOT；4K×512 C8 场景 | TPOT -6~9% |
| 回归 | C1→C2→C4 混批、graph 开/关 | 无挂死、无 NaN |

依据：今天 4K×512 C8（EP4、MTP3、100% 缓存命中）的 kernel-log 显示
`dlc_kda_recurrent_decode` 10.27% + `kda_causal_conv_update` 0.76% +
`kda_rmsnorm_sigmoid_gate_bf16` 0.21% = **11.24%**；分支实测该链
2.7–7.3× → decode step 约省 **6–9%**。
（prefill 主导的 TTFT 不受益，长 prompt 优化仍靠 sparse/kda-chunk 那几项。）

## 7. 风险清单

1. **scope 误用**：若把 chunk prefill 也送进融合 kernel 会静默错误（kernel 明确不支持）；
   必须在 dispatch 处以 tokens-per-request 设门槛；
2. **兼容输出必须未被写**：不能把业务 tensor 传进去，否则被校验/污染；
3. **slot 生命周期**：0/-1 的定义与现有 `null_state_id=0` 一致，但若将来引入
   `-1` 作为 PAD_SLOT_ID，需要确认内核语义（文档称 0 和 -1 都不更新池）；
4. **H 与 TP**：当前 TP8→H=8 满足；若切 TP16/TP4 需相应 H=4/16（kernel 支持）；
5. **数值边界**：输出在 bf16 处舍入两次（conv→bf16、KDA→bf16）与 split 链相同；
   若后续修改 split 链的舍入点，融合 kernel 需同步。

## 8. 建议的落地顺序

1. 先做 §5.2 的 aten op + op 级用例（0.5 天）；
2. 再做 §5.3 的 dispatch + 开关（1 天），先在 **C1/C8、4K×512 C8** 两个场景 A/B；
3. 若 decode TPOT 收益 ≥5% 且接受率不变，再考虑默认开启，并把 prefill 门槛写进文档；
4. 同步向算子同事反馈：融合 kernel 若要覆盖 chunk prefill，需要另立 issue。

## 9. 进度记录（2026-12-02）

| 步骤 | 状态 | 证据 |
|---|---|---|
| kernel 引入 + 注册 + 编译 | ✅ | commit `11f59df17`，增量编译 14 s |
| op 级等价性（KernelDesc 路径） | ✅ 8/8 | commit `27d8130e6` |
| pytorch aten op + 注册 + 安装 | ✅ | commit `d3e8b8b24b` |
| op 级等价性（aten 路径） | ✅ 8/8 | 测试已改用 `torch.dlc_kda_fused_chain` |
| vllm-cl 封装 + 门槛 + 冒烟 | ✅ | commit `405cfd3`，默认关闭 |
| forward 改线 + A/B | ⬜ 待做 | 落点与代码骨架见 §5.3 |

## 10. forward 改线与验证结果（2026-12-02 续）

### 10.1 已接线并跑通启动

- `vllm/models/glm5next/common/kda.py`（commit `8fea389cec`，默认关）：
  在 **spec-verify（MTP decode）** 分支调用 `torch.dlc_kda_fused_chain`，
  成功后跳过 `o_norm`；`get_state_shape()` 在融合模式下把 conv 池收窄为
  `conv_kernel-1`（3 宽，因为 megakernel 自己维护 accepted-prefix 历史）。
- vllm-cl wrapper（commit `b41c123`）：按 kernel 的 `check()` 逐项校验 + 按需 contiguous 化。
- 服务能起（EP4+MTP3，4K）：`[fused-chain] H=8 B=8 N=32 S=128 eps=1e-05`
  —— 形状/池宽/门槛全部对上。

### 10.2 但输出是错的

- op 级：**满接受 11/11 通过**（含 B=8/T=4 线上形状、conv 池逐位一致）；
- op 级：**部分接受（accept=tokens/2）8/11 失败**，且只比较"接受行"仍然失败；
- 模型级：答案语义对但**词序错乱**（如 `for user 4 = 4 100 asking 100. 25 * 4 25`）。

结论：megakernel 的 `accepted` 语义与本树 split 链（conv update + recurrent decode）
在 `accept < T` 时不一致。生产接受率 ~55%，因此**该路径默认保持关闭**，
已按 `op_requests/04d_dlc_kda_fused_chain_partial_accept.md` 提交给算子组。

### 10.3 下一步

1. 算子组确认/修复 part-accept 语义（issue 04d）；
2. 修复后先跑 `ACCEPT_DIV=2 ACCEPTED_ONLY=1` 的 op 级回归，再开 `VLLM_DLC_KDA_FUSED_CHAIN=1`
   做 C1/C8 与 4Kx512 场景 A/B（目标：KDA 三段 11.24% → decode 省 6~9%）；
3. 若最终确认"只保证跨步 state 一致、逐步输出可不同"，则改为采样/校验分离方案。

## 11. 纯性能测量（不看精度，2026-12-02）

方法：`work-tests/glm53-flash/bench_kda_fused_chain_20261202.py`
（无精度断言，只计时；每次 reset 两个池，warmup 5 + 20 次取中位数，含一次同步）。
另用分支自带 `DLC_FUSED_CHAIN_BENCH=1` 交叉验证。

| 形状 | fused | conv+recurrent+gate | 加速 |
|---|---:|---:|---:|
| **B=8, T=4**（线上 MTP verify） | **334 µs** | 1000 µs | **3.0×** |
| B=1, T=4 | 148 µs | 703 µs | **4.75×** |
| B=8, T=1（plain decode） | 224 µs | 608 µs | **2.7×** |

折算：4K×512 C8 的 kernel 占比里 KDA 三段合计 11.24%
（recurrent 10.27% + conv 0.76% + gate 0.21%），子链快 ~3× →
decode kernel 时间约省 7.5%，叠加 launch 数 3→1 的 host 开销，
预期 **TPOT 改善 6–9%**。

限制：
1. **端到端数字尚未测**：错误输出会改变 MTP 接受率，吞吐/TPOT 会被"每 token 步数"污染，
   公平的端到端 A/B 必须等 part-accept 语义修好之后再做（见 §10.3）；
2. 上表 3-op 基线用 `accept=T`（满接受），生产的部分接受下绝对值可能略有差异，
   但 3× 量级应保持。

## 12. 分支对齐状态（2026-12-02 收尾）

四个工作分支已与各自 release 对齐（工作区干净）：

| 仓库 | 工作分支 | HEAD | 与远端 |
|---|---|---|---|
| `DLC_Custom_Kernel` | `rel3-pick-20261202` | `bad01eb02` | = `origin/release-glm53flash-3`（本日已推送） |
| `pytorch` | `release-glm53-flash` | `563d776895` | = `origin/release-glm53-flash` |
| `vllm` | `release-glm53flash` | `b7b7a5990d` | = `origin/release-glm53flash` |
| `vllm-cl` | `release-glm53flash` | `c3be0f8` | = `origin/release-glm53flash` |

本地未推送的工作保存在独立分支，未丢失：

- `pytorch`：`wip-moe-megakda-20261202`（= 原 `perf-apply-20261128`，5 笔：MoE ×4 + MegaKDA aten op）
- `vllm`：`wip-megakda-20261202`（`8fea389cec` MegaKDA 接线）
- `vllm-cl`：`wip-megakda-20261202`（`b41c123`/`405cfd3` wrapper + `f19ef84` routing-dump 透传）
- `DLC_Custom_Kernel`：`perf-apply-20261128`（MoE + megakda 全量）

### 12.1 顺带结论：>1M sparse 的"隐患"只是本地混搭

- `_n2097152` 命名只存在于本地 wip 分支（来自 `e01dfd80df`），两个远端都已回退该套专用变体；
- release pytorch 对 `max_tokens==2097152` 走**无页数后缀**的通用变体，配合 kernel 侧
  `fcae2edcd`（去断言/去 `MAX_PAGES` 截断）即可工作；
- pytorch 重编到 release 后，`test_sparse_attention_kv_cache --static` **13Pass/0Fail**
  （之前 11/13 的失败确认为本地构建 skew，无需提缺陷）。

### 12.2 后续若要继续 MegaKDA

在 `vllm` 的 `wip-megakda-20261202` 上 rebase 到 `b7b7a5990d` 时，预计在
`vllm/models/glm5next/common/kda.py` 有冲突（上游 revert 删除了 `_rearr` 的 dense 拷贝，
与 megakda 的 `_forward` 改动位于同文件）。此外仍需先解决
`op_requests/04d` 的 part-accept 语义分歧。

## 13. 算子更新：serving partial-accept ABI 修复（2026-12-03）

`origin/heilong-megakda` 新增：

| commit | 内容 |
|---|---|
| `35dfca23f` | 对齐 serving partial-accept ABI：宽 conv 池（3+num_spec）、`use_accepted=0` 覆盖非空 accepted、token-page 槽选择（conv 列 0 / recurrent `accepted-1`） |
| `9fe4ab114` | 测试：变长 spec conv 窗口 |
| `0e1a81121` | 测试：accepted=1/2 与 B=8 部分接受 |

我方复核（TYD，aten op 直调）：**6 宽池 + T=4 + B=8、accepted=1..4 全部与 split 链一致**
（out ≤0.001、conv 池 0.0000、state ≤3e-5）。3 宽 legacy 池 + 部分接受仍按文档保留差异；
`B=8,T=1,6宽` 的 conv 池仍差 1.81（非线上形状，已记录待确认）。

因此接入侧要做两处调整（尚未做）：

1. 撤销 `get_state_shape()` 在融合模式下把 conv 池收窄为 3 的改动（kernel 现在直接吃 6 宽池）；
2. vllm/vllm-cl 的 megakda 分支 rebase 到当前 release（`b7b7a5990d` / `c3be0f8`），
   vllm-cl wrapper 里 `_need("conv_pool", ..., 3, width)` 的 3 行假设要放宽为 `>=3`。

## 14. 整模验证：修复后（2026-12-03，32×4K / 512 / C8，EP4 + MTP3）

接入改动（均在本地 wip 分支，未推送）：

- `vllm` `wip-megakda-20261202` rebase 到 `b7b7a5990d`，并**撤销** conv 池收窄
  （kernel 现在直接吃 6 宽 serving 池），commit `390c8b2677`；
- `vllm-cl` `wip-megakda-20261202` rebase 到 `c3be0f8`，wrapper 的 conv 池校验
  从"恰好 3 行"放宽为 `>=3`，commit `6c18ce0`；
- kernel `megakda-20261203`（`9762f56f5`）、pytorch `megakda-20261203`（release + aten op）。

启动确认融合路径生效：`[fused-chain] H=8 B=8 N=32 S=128 conv=(128, 6, 3072)`。

### 14.1 正确性（全过）

| 检查 | 结果 |
|---|---|
| 17 只羊 | "all except 9 run away, meaning 9 remain" ✅ |
| 25×4 | 100 ✅ |
| C8 同 prompt 12×12 | 8/8 含 **144** ✅ |
| 1.6K needle | 取回 `4815162342` ✅ |
| bench 失败 | 0/32 ×4 轮 ✅ |

### 14.2 性能（warm 轮，同一服务）

| 构建 | run | TTFT | TPOT | 输出吞吐 | 接受率 |
|---|---|---:|---:|---:|---:|
| release（无 megakda） | 2 | 941 ms | 48.7 ms | 155.3 tok/s | 54.0% |
| megakda | 2 | 922 ms | 48.2 ms | 153.7 tok/s | 56.6% |
| megakda | 3 | 930 ms | **45.1 ms** | **158.8 tok/s** | 61.5% |
| megakda | 4 | 941 ms | 46.5 ms | **159.2 tok/s** | 58.4% |

**结论：端到端收益只有约 1–3%，且被接受率波动（54–62%）掩盖**，远低于之前
按"KDA 占 decode cycle 11.24%、子链 3×"推算的 6–9%。

原因分析：

1. 微基准里的 3× 含**每次调用的 host 同步开销**（3 次 launch+sync vs 1 次），
   而整模里三个 KDA 算子是**异步入队、与后续算子重叠**的，host 开销本来就不在关键路径上；
2. 融合 kernel 在 serving ABI（6 宽候选窗口 + 部分接受）下比微基准的
   `acc=T`/3 宽路径更重；
3. 该场景下 KDA 子链占每步 decode 时间的比例可能明显低于 11.24%（那是旧构建的 4K 剖面）。

因此：**megakda 在当前场景不划算**（收益 ~1–3%，且引入维护成本与新 ABI）；
若后续要重估，应在 KDA 占比更高的场景（例如更长上下文 decode、或 KDA 层数/head 更多）
先做 kernel-log 剖面，再决定是否继续。

## 15. 只看 KDA 子链：快多少（2026-12-03）

### 15.1 op 级（amortized：连续 100 次调用、只在末尾同步一次）

生产形状 H=8 / B=8 / T=4 / 6 宽池：

| 接受数 | conv+recurrent+gate | fused | 加速 |
|---|---:|---:|---:|
| accept=4（满） | 514.5 µs/call | **226.2 µs/call** | **2.27×** |
| accept=2（部分） | 513.3 µs/call | **233.9 µs/call** | **2.19×** |

### 15.2 整模（32×4K / 512 / C8，warm 轮）

| 构建 | TTFT | TPOT | 吞吐 | 接受率 |
|---|---:|---:|---:|---:|
| release（无 megakda） | 941 ms | 48.7 ms | 155.3 tok/s | 54.0% |
| megakda（去掉每层同步后） run2 | 935 ms | **45.1 ms** | **163.8 tok/s** | 57.0% |
| megakda run3 | 923 ms | **45.5 ms** | **159.6 tok/s** | 55.6% |

→ **TPOT −6.6%~−7.4%**，吞吐 +2.8%~+5.5%（吞吐受接受率 54→56-57% 影响）。

### 15.3 之前只有 1–3% 的原因（已修）

vllm-cl wrapper 里有一段 per-layer 的偏移校验：

```python
if int(starts[0].item()) != 0 or int(starts[-1].item()) != tokens: ...
```

`tensor.item()` 是 **D2H 同步**，34 层 × 2 次/步会把设备流水打断，正好吃掉 megakernel
在子链上的 2.2×。改为只在 `VLLM_DLC_KDA_FUSED_CHAIN_DEBUG=1` 时校验
（commit `5950bcf`）后，整模收益恢复到 ~6–7%，与"KDA 占 decode 约 11%、子链 2.2×"的
推算一致。

### 15.4 小结

- **单独看 KDA：设备时间约 2.2×**（514 → 226 µs / 层调用，部分接受也一样）；
- 整模对应 **TPOT −6.6%~−7.4%**；
- 结论从 §14 的"1–3% 不值得"更正为：**megakda 在 KDA 占比 ~11% 的 decode 场景值得上**，
  前提是 wrapper 不做任何 per-layer 主机同步。
