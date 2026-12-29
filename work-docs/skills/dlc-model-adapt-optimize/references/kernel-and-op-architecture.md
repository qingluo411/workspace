# DLC/TYD 算子分层架构、硬件编写法则与 ABI 协同指南

## 1. 四仓分层架构与职责边界

在 Chipltech DLC/TYD 平台上适配与优化新模型时，严禁把模型私有逻辑直接堆入 `pytorch`（`torch-cl`）核心仓。推荐遵循以下分层：

| 仓库 | 分支策略 | 职责 | 编译产物与位置 |
|---|---|---|---|
| `DLC_Custom_Kernel` | `<model>-release`（定期 rebase `origin/main`） | 设备端 C++/汇编内核源码（`dlc_kernels/...`） | `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so` |
| `vllm-cl` | `<model>-release`（定期 rebase `origin/main`） | 平台插件、模型补丁、图/调度适配，以及 `csrc/<model>_ops.cpp`（通过 `TORCH_LIBRARY_FRAGMENT(_C_dlc, ...)` 注册为 `torch.ops._C_dlc.*`） | `vllm_cl/vllm_cl_C*.so` |
| `vllm` | `<model>-release`（尽量最小侵入） | 模型架构注册、Processor、极少量调度放行改动 | Python 源码 / wheel |
| `pytorch`（`torch-cl`） | **直接跟随 `origin/main`**（不建模型私有分支） | 通用 ATen/DLC 基础算子与上游共享 ABI | `torch/lib/libtorch_{cpu,python}.so` |

### 为什么优先用 `TORCH_LIBRARY_FRAGMENT(_C_dlc, ...)` 注册新算子？
- `vllm-cl/CMakeLists.txt` 会自动 glob 编译 `csrc/*.cpp`，将新算子封装在 `vllm_cl_C*.so` 中，通过 `KernelDesc` 直接 `launch("custom_...")`；
- 迭代一个新算子只需重编 `DLC_Custom_Kernel`（秒级增量）+ `vllm-cl`（几秒），完全不需要重编庞大的 PyTorch，且不会产生 `pytorch` 私有分支维护债。

### 上游 Rebase 时的四仓 ABI 协同规则（真实踩坑记录）
- **教训**：当 `DLC_Custom_Kernel` 与 `vllm-cl` rebase 到最新 `origin/main` 时，二者可能引入依赖新版 `pytorch` `origin/main` 的公共改动（例如 `vllm-cl` `#268` 调用了 `pytorch` `#2346` 新增的 5 参 `convert_req_index_to_global_index`，以及 `#2403` 的 padded W4A16 MoE buffer）。若 `pytorch` 停留在旧 commit（如 `17c895e853`），运行时立即报 `RuntimeError: convert_req_index_to_global_index() takes from 3 to 4 positional arguments but 5 were given`。
- **正确重编顺序**（全程确保无运行中的 vLLM worker 进程）：
  1. `DLC_Custom_Kernel`：`cd build && ninja -j $(nproc) install`
  2. `pytorch`（仅在 `origin/main` 有更新时）：`git merge --ff-only origin/main && cd build && ninja -j $(nproc) install`
     - **致命避坑**：**切勿直接运行 `/root/workspace/pytorch/build.sh`**！该脚本默认设置 `DEBUG=1`，会触发漫长的全量 Debug 重编并拖垮推理性能。先用 `grep CMAKE_BUILD_TYPE build/CMakeCache.txt` 确认为 `Release`，再直接 `ninja install`。
  3. `vllm-cl`：`CMAKE_BUILD_TYPE=Release COMPILE_CUSTOM_KERNELS=1 VLLM_DLC_MODE=legacy python setup.py build_ext --inplace`
- **发布分支洁净与同步原则**：
  - **每次推送前先 rebase 最新 `origin/main`**：推送发布分支前必须先执行 `git fetch origin && git rebase origin/main` 同步上游最新主干（若 rebase 后涉及新增/修改算子，需增量重编验证后再 `git push --force-with-lease`），避免发布分支滞后主干产生大面积冲突；
  - 提交前用 `git status` 检查工作区，切勿把机器上遗留的其它模型未跟踪文件（如 GLM-5.3 的 `kda_fused_chain.cpp` 等）混入目标模型分支；
  - 用 `nm -D /usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so | grep ...` 验证新核符号已导出，并与备份库核对既有算子 blob 无意外修改。

---

## 2. TYD 硬件特征与 DLC 算子设计黄金法则

Chipltech TYD 关键硬件参数（设计核前必须先算账）：
- **双 XYS 核**（XYS0 / XYS1），每核 **128×128 MXU**、**16 MB VMEM**、**~1 MB SMEM**，**64 GiB HBM**（3.20 GHz），DMA 对齐粒度 **512B**（256 BF16 / 128 FP32）。

### 法则 1：先算访存比（Arithmetic Intensity），优先用“多 Query 共享 KV”打满 MXU
- 稀疏注意力与投机校验（Verify）在 64K 场景下是典型的 HBM 带宽受限算子（BF16 576 维 KV = `1,152 B/tok`）。
- **成功案例（P2-1A `hy4_dsa_shared_kv_q6_576`）**：DFly-5 草稿解码每步 6 个 Query 共享同一份 `topk=2176` KV。原核逐 Query 独立加载 KV（读 6 遍），改写为单核一次加载 KV、同时服务 6 个 Query 后，KV 访存直接降为 1/6，使 `N=5` 在全并发档位反超 `N=3`。
- **成功案例（P2-1B `hy4_dsa_prefill_group_union_576`）**：Prefill 阶段按 `Bq=32`（32 个连续 Query 组成一组）先求组内 `topk` 索引并集，再统一加载并集 KV，一举把 MXU 利用率拉满（在 32K–64K 实现 `1.34×–2.37×` 加速）。

### 法则 2：带固定开销的重算子必须设“分段路由门限”
- **教训**：`hy4_dsa_prefill_group_union_576` 在每组内需做一次 VPU 双调排序 + SMEM 标量去重，带来约 ~30 ms/层的固定开销。在短上下文（`4K–16K`）下，这笔固定开销大于 KV 共享节省，导致短序列反慢于原核（`0.49×–0.84×`）；而在 `≥24K` 时收益陡增。
- **工程铁律**：任何引入预处理/排序/归约固定成本的核，**必须在多档长度（4K/8K/16K/24K/32K/64K）跑交叉点扫描**，在 Python/C++ 分派层设置显式门限（如 `max_seq_len >= 20480`），确保全长度区间零退化。

### 法则 3：避开设备端标量循环，善用 SMEM 查表/位图与线性代数等价化简
- **反例 1（标量位循环灾难）**：`hy4_engram_ngram_hashes_dlc` 在设备端使用 32 轮逐位标量移位取模 `mod_u64_u32`。在 `T=4092 × 4 层 × 16 头` 时触发 **840 万次标量循环**，单次 64K Cold Prefill 暴增 `+1.6~1.7 s`！同类整数哈希/查表运算应优先用 x86 C++ 异步预计算，或在设备端改用 Barrett/乘移位向量化实现。
- **正例 1（代数化简降维，P2-2 `hy4_indexpool_select_topk_v2`）**：压缩索引打分中 16 个头的线性加权可在 GEMM 前先沿 head 维线性折叠，直接把 GEMM 计算量砍掉 **16×**。
- **正例 2（P3 实测修正 —— 必须坚持“VPU 压榨而非标量替代”）**：TYD 为 **1-wide 标量核 + 1024-wide VPU**，任何试图用 SMEM 内 $O(N)$ 标量循环（如 16K 标量块位图去重、每 token 标量 7-Pivot 阈值剪枝）替代 VPU 批处理排序/筛选的做法，实测均会倒退 **2×–6×**！正确解法是把去重与筛选留在 VPU 中完成——例如 P3-3 `hy4_dsa_bitmap_union_576` 采用 **1024-wide VPU 7 轮 Segmented-OR + 32-bit Run-End 位图压缩**，仅让标量稀疏遍历 run-ends，一举实现 4K–64K 全程 **1.82×–2.63×**（较 P2 标量去重 **2.30×–3.30×**）提速。

### 法则 4：警惕“伪融合”负收益（`dlc_gated_mla_epilogue` 复盘）
并非所有相邻算子融合都能提速！P1 阶段曾尝试将 Gated MLA 尾部的门控乘法与后续处理融合为 `dlc_gated_mla_epilogue`，实测端到端反而变慢，最终回退。典型负收益根因包括：
1. **破坏了已有高度优化的列主序 GEMM / 汇编微内核路径**：把简单逐元素 op 强塞进自定义 C++ 核，若未手工做到双缓冲 DMA + XYS0/XYS1 均衡切分 + 512B 向量满宽，其带宽利用率反而低于原库内置高度调优的逐元素核；
2. **打破 Synapse 图缓存 / 内存布局连续性**：引入额外转置、非 512B 对齐的 stride 或额外的临时张量重排；
3. **Host/Launch 收益过小但核内算力损失更大**：当单步已被 `FULL_DECODE_ONLY` 图捕获时，图内消除 1–2 个极轻量小核省下的 launch 开销接近 0，此时唯一决定成败的是**设备端真实访存字节数与 DMA/VPU 流水效率**。
4. **P3 新增典型伪融合案例**：
   - **Router+Down 合并列主序 GEMM**：合并输出 `[T, 2048]` 沿末维 `split` 需额外 2 次 `.contiguous()` 拷贝，小 `T` 下净核数从 2 增至 3，反而变慢（除非在单核 epilogue 直接分路写出，如 `hy4_mla_qkv_split_norm`）；
   - **2D 残差 `dlc_addmm_col_major_`**：PyTorch 中 2D 残差走 `_FULL_BIAS` 变体，强行缩窄分块（`aw=256, bw<=1024`）并打断 MXU 流水，反而不如「新版 `custom_mm_ah_*_rhsT_bf16_col_major` + 轻量 `out.add_`」（`T=24` `0.76×`、`T=4092` `0.92×`）。

### 法则 5：小算子单核合并最适合“图外热路径”
与图内相反，**位于 DLCGraph 之外的 Host/Device 交互小核**（如异步投机每步的十余次 slot/position/M-RoPE/draft_token 纠偏小核）每次都要付完整的 Host 调度 + 队列下发 + 同步延迟。将它们合并成单核（如 P2-3d `hy4_async_spec_prepare`）往往能立刻省下数毫秒/步，收益极高且风险可控。


### 法则 6：TYD 底层 ISA 与模拟器门禁红线（P3 实战总结）
1. **标量 32 位加减法有符号饱和**：TYD 标量 `add.s32`/`sub.s32` 在溢出/下溢时会饱和（`0x80000000 - 1 == 0x80000000`），因此经典 `w &= (w - 1u)` 与裸 `__builtin_ctz(w)` 在 bit 31 为 1 时会**死循环挂卡**！必须改用无减法位扫描：
   ```c
   unsigned int w31 = w & 0x7fffffffu;
   int bit = w31 ? __builtin_ctz(w31) : 31;
   w &= ~(1u << bit);
   ```
   同理，构造 `cur_bq` 位全 1 掩码应写 `(cur_bq == 32) ? -1 : (int)(0xffffffffu >> (32 - cur_bq))`，避免 `(1 << 31) - 1` 饱和异常。
2. **VPU 写 VMEM 后接 VMEM→SMEM/HBM DMA 必插硬件栅栏**：先执行 `vstore_wait(v_f32_ld_tnsr_st_msk(0, vmem_buf, 1, 1))` 再插入 `asm volatile("{ S0@(pr0) Nah = fence; MISC@(pr0) Nah = cfence; }" ::: "memory");`——注意 `DLCsim` 可能掩盖缺失 fence，真卡必炸数据一致性。
3. **偶步长 VMEM 写（如 stride=2/4/6）存在 8-bank 冲突**：当 `cur > 4` 时不得用 `v_f32_st_tnsr_st_msk`，须改用 `store8_128_stride_with_stmask`（奇步长如 `1/7/9` 原生无冲突）。
4. **禁止在 DLC 核内使用 `[&]` 捕获 C++ lambda**（触发 LLVM stack store pseudo 断言崩溃）。
5. **新核上真卡前必须先过 `DLC_SYN_USE_SIM=1 DLC_SYN_BLOCKING=1` 零告警验证**（覆盖奇数 `T`、满 32-bit 掩码、跨 128-lane 边界等极端用例），杜绝挂卡风险。


## P4 新增 TYD 底层硬件与 ISA 黄金铁律（2026-12-29 实机踩坑固化）

1. **DLC 256-BF16 VMEM 物理布局是 128-Split 交错而非相邻配对**：在 128 个 32-bit word（256 个 BF16 元素）中，lane `0..127` 的低 16 位（`unpack_16b(..., 0)`）存放元素 `0..127`，高 16 位（`unpack_16b(..., 1)`）存放元素 `128..255`；手工做向量切片/拼接（如 `hy4_mla_q_absorb_cat_576` 拆分 `192+64`）必须按 128-split 索引提取。
2. **`gemm::Gemm_vmem` 非 256 倍数 `aw` 会尾部越界读（`DLCsim` 零初始化会掩盖真卡 NaN！）**：当 `aw=192` 等非 256 倍数时，`push_bw256_aw128_bf16` 在 `iaw=128` 仍会读取右矩阵 VMEM 的 `128..255` 行，若未为 B 分配 `ALIGN256(aw)` 行并对尾部 `[aw, ALIGN256(aw))` 显式清零，`0.0 * stale_NaN = NaN` 仅在真实 TYD 硬件（脏 VMEM）上爆发；同样需将 `ah` 补齐 `ALIGN8` 并清零尾行。
3. **小 `T` 瘦矩阵（如 `[8, 12288] @ [12288, 3..12]`）优先用 `stride=0` 广播向量 FMA 替代反复 `m_fakemul` MXU**：当每轮 MXU 仅填充少量有效行且 K 方向需数十次 `push_gstf + m_fakemul + m_pop_mrf` 串行停顿时，将权重预转置为 `[K/128, 8, 128]` FP32 并用 `v_f32_ld_tnsr_st_msk(..., stride=0, mask=255)` 广播 token 向量做纯 VPU FMA，可将计算周期压缩 **2.5×–25×** 且提升至真 FP32 精度。
4. **同步 `O2` 小张量 H2D 固定延迟与 6 KB 随机 DMA 阈值**：
   - `DLC_SYN_COPY_ASYNC=O2` 下每次独立小张量 `.copy_()` H2D 均有 `0.5–1.1 ms` 同步往返开销，应将同一步的元数据打包为单次 int32 H2D + 1 个设备端解包核（如 `hy4_sync_spec_prepare`）；
   - TYD 单次 HBM DMA 描述符固定开销约 `~0.58 µs`，超过数百次 6 KB 随机页内小 DMA 会慢于 3 MB 顺序流式读，此时优先用 **双 XYS Split-KV + CMEM 在线合并** 折半 HBM 流量。
5. **融合小包 `AllReduce + 后处理` 2-hop CMEM 范式**：利用 `[28 MiB, 31 MiB)` 独立 CMEM 槽与 `340..419` 独占同步标志（绕开 DLCCL `[0, 28 MiB)` 与 31 MiB `GARBAGE`），通过 `c10::dlc::GetDeviceMinorById` 传递 `device_ids_vec`（零 `pytorch` 改动）；由 XYS0 发起 3 路组内 `rdma_h2c_raw` 并与双 XYS 的 HBM 权重/残差预取 100% 重叠，组内按固定物理序 `0,1,2,3` FP32 累加、组间 `selfPhys ^ 4` 对称相加，无需退出 `sync_all_devices` 即可满足严格因果无竞态且跨 8 卡 **0 比特差**；注意在 PyTorch `nn.Module` 上缓存跨层目标模块引用时必须用 1-tuple（如 `_dlc_ar_consumer_ref = (boundary,)`），避免触发 `_modules` 子模块循环导致权重加载 `named_parameters` 漏参。

> 完整通算融合三层范式、CMEM/SyncFlag 隔离表、因果无竞态证明与 5 级验证漏斗详见：[`work-docs/hy4-flash/TYD通算融合开发指南与AR_iHC实践_2026-12-29.md`](../../../hy4-flash/TYD通算融合开发指南与AR_iHC实践_2026-12-29.md)。
## FP8 专题新增 TYD 底层硬件与工程铁律（2026-12-29 实机沉淀）

1. **`v_row_rotate(x, 0)` 方向与纯 VPU 二叉树打包**：
   - `v_row_rotate(x, 0)` 方向为 `sublane (s+1) mod 8 → sublane s`（即 `dst[0] = src[1]`），`v_row_rotate(x, 1)` 相反（`dst[0] = src[7]`）。
   - 借助 `v_row_rotate(x, 0)` + 2~3 层二叉树 `v_f32_sel`，可在纯 VPU 寄存器内完成多 token Scale/RoPE 紧缩打包（如 `hy4_concat_and_cache_mla_fp8` 连续快路径，消除标量循环与碎 DMA，提速 **3.64×**）。
2. **严禁核内 64-bit 移位掩码**：
   - `uint64_t` 移位（如 `1ULL << prow`）在 TYD LLVM 后端会生成未定义符号 `__ashldi3`/`__lshrdi3` 导致链接失败；须拆成两个 32-bit 掩码（`lo` / `hi`）。
3. **VMEM 生命周期互斥别名复用**：
   - 在 VMEM 紧张（16 MB/XYS）的核内，将时间上严格互斥的阶段缓冲（如排序草稿 `sort_keys_vmem` 复用 `page_vmem_a`、FP8 Ping-Pong 缓冲复用 `vmem_dots + vmem_rowdots`）直接做地址别名复用，可实现 **0 额外 VMEM 开销**。
4. **KV 压缩扩容后的 `MAX_PAGES` 与 SMEM 上限同步审计**：
   - 当 FP8 将单机物理块数扩大 3× 以上（如 `1,513 → 4,721+` blocks = `>1.21M` slots），必须同步放大稀疏注意力核中的 `MAX_PAGES`（如 `512 → 1024`，覆盖 `2.09M` slots），否则高容量场景下 SMEM 页表越界。
5. **复杂核注释沉淀与“零代码变更”自动校验**：
   - 对通算融合、FP8 位运算/DMA 等高难度核补充详细中文架构/位推导注释后，使用 C++ 去注释脚本比对 `HEAD` 与工作区代码，确保 **0 代码 token 差异**，杜绝因补注释引入隐蔽语法/行为回归。

> 无原生 FP8 指令芯片上的完整 FP8 位推导、布局设计与 `vllm-cl` 集成细节详见：[`fp8-without-native-isa-guide.md`](./fp8-without-native-isa-guide.md)。
