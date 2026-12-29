# FULL DLC 图捕获、Sync/Async 调度（`O2`/`O3`）与投机解码调优手册

## 1. 生产必选性能环境变量基线

部署或压测任何 DLC/TYD 大模型，先确认以下核心环境变量已生效（缺任一项都可能造成 2×–5× 吞吐退化）：

| 环境变量 | 推荐值 | 作用与原理 |
|---|---|---|
| `VLLM_USE_DLC_COL_MAJOR_MATMUL` | `1` | 启用列主序 BF16/FP32 GEMM，显著压低线性层与 `lm_head` 延迟 |
| `DLC_SYN_GRAPH_CACHE` | `1` | 启用 Synapse 运行时图缓存，消除重复构图 Host 瓶颈 |
| `DLC_SYN_COPY_ASYNC` | `O2` 或 `O3` | `O2`=多线程 H2D + 同步 D2H；`O3`=`O2` + 真正的 pinned/512B 对齐异步 D2H（异步模式**必用 `O3`**） |
| `DLC_SYN_URING` | `0` | 关闭 io_uring，避免多卡并发下的尾延迟抖动 |
| `DLCCL_ORDERED_BF16_ALLREDUCE` | `1` | 保证 8 卡 TP/EP BF16 AllReduce 确定性归约顺序 |
| `VLLM_PLUGINS` | `dlc,dlc_patches` | 显式激活 DLC 平台插件与模型补丁 |
| `DLC_TPU_VERSION` | `2` | 指定 TYD 芯片架构 |
| `DLC_DFLY_STATS` / `BENCH_PROF` | **`0`（生产/跑分必关）** | 开启会在每步强制触发 D2H 同步，严重扭曲延迟 |

---

## 2. FULL DLCGraph 捕获最佳实践

1. **同时捕获 Target 与 Draft 的 FULL 图**：
   - 使用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`，并确认日志中同时出现 Target 的 `Graph capturing finished` 与 Draft 的 `Captured ... FULL DLC graphs`；
   - 捕获时预先按静态并发桶（如 `[1, 2, 3, 4]` 或 `[1, 2, 4, 8, 16]`）构建固定地址输入缓冲，避免推理中图回退 eager。
2. **慎用上游“动态投机深度”开关**：
   - 上游 vLLM V1 的 `num_speculative_tokens_per_batch_size` 会迫使编译模式降级为 `PIECEWISE` 分段图，在 DLC 上重新引入大量图间打断与 launch 开销；
   - **更优解**：通过共享 KV 核（如 `hy4_dsa_shared_kv_q6_576`）降低高 `N` 的访存成本，直接维持静态 FULL 图（如固定 `N=5`）。
3. **预分配可复用 Workspace**：
   - 将 MoE permute buffer、SWA 滑窗索引表、Draft 准备元数据等改为模型/Runner 级持久化静态缓冲，既可在图捕获内复用固定地址，又能消灭 Prefill/Decode 阶段每步 `torch.empty` 与显存碎片。

---

## 3. Sync vs Async 调度与 `DLC_SYN_COPY_ASYNC=O2/O3` 深度选型

这是 Hy4-flash-Mix 优化中最具普适价值的系统级结论——**不能机械套用 GPU 经验认为“开启 `--async-scheduling` 一定更快”**：

### 3.1 为什么非投机模式异步 + `O3` 更快，而裸投机异步却反慢 11%–19%？

| 维度 | 非投机模式（No Spec） | 裸投机模式（如 DFly 异步未融合） | 融合异步投机（单核纠偏 + `O3`） |
|---|---|---|---|
| **异步步间需修正的元数据** | 仅 1 个 `input_ids` + `positions`（极轻） | 需在设备端动态回填上一步实际接受数、重算 `slot_mapping` / `seq_lens` / `positions` / **3D M-RoPE** / draft mask / hidden indices（十余个图外小核） | **单个融合核**（如 `hy4_async_spec_prepare`）一次完成所有设备端纠偏 |
| **`O2` 下的 D2H 行为** | 同步 D2H 仅拷贝极少 token | 异步调度每步依赖非阻塞 D2H 读回采样/接受计数，`O2` 的同步 D2H 直接把流水线打回串行 | **`O3`** 启用 pinned + 512B 对齐真正异步 D2H，实现设备执行与 Host 调度重叠 |
| **隐藏收益 vs 额外开销** | 隐藏 Host 调度收益 >> 额外开销（净赚） | 十余个图外小核 + `O2` 同步阻塞 + M-RoPE 竞态 >> 隐藏收益（净亏 11%–19%） | Warm C=1 净赚（曾创最快 `11.52s`）；但仍需解决下述 4 项残余瓶颈才能在全并发全面反超同步 |

### 3.2 让异步 `O3` 在多并发全档位全面反超同步的 4 项必备条件（P3 蓝图）
在 Hy4-flash-Mix 实测中，即便落地了单核纠偏 + `O3`，同步 `O2` 仍在 Cold 64K 和 C=2/C=4 小幅领先（`31.33s / 12.88s / 23.05s` vs 异步 `33.37s / 14.83s / 23.43s`），根因极具代表性：
1. **切勿在异步模式“一刀切禁用 CPU 快路径”**：例如异步分支简单置空 CPU 预计算 Engram Hash，迫使全流程退回慢速设备端标量核，仅 Cold 64K 就凭空多耗 `+1.6~1.7 s`。正确做法是：对已知 Prefill token 仍走 CPU 预计算，仅对未知的最后 1 个异步采样 token 在设备端补算（或向量化设备核）。
2. **输入缓冲必须双缓冲（Ping-Pong）**：单份 `CpuGpuBuffer` 会迫使每拍准备前调用 `prepare_inputs_event.synchronize()` 等上一拍 H2D 结束，形成半同步屏障。改为 A/B 两套缓冲交替写入即可解除屏障。
3. **合并 D2H 回传流与事件**：同时维护多条 D2H 拷贝流（采样结果流 + 有效 token 计数流）会增加多事件同步开销；将小回传合并到同一条 pinned/512B 对齐 D2H 块与单流单事件中。
4. **注意多并发入批/退批的 1-step 管线滞后**：低并发（如 C=2）下异步调度的 1-step 滞后会多打出孤立 `B=1` decode 拍并晚 1 拍释放 slot，需结合具体并发分布实测选型。

### 3.3 P4 后的最终实测结论与分场景生产选型表

P4 落地 `hy4_sync_spec_prepare`（同步 `O2` 5 次小 H2D 打包为 1 次）、Target Greedy Local Argmax 与 79× `AR + iHC` 融合后，**投机解码模式下同步 `O2`（`--no-async-scheduling` + `N=5`）已在 C=1 / C=2 / C=4 全档位全面反超异步 `O3`**（`53.3 / 92.4 / 102.9 tok/s` vs 异步 `O3` `52.2 / 87.8 / 99.6 tok/s`）。结合 FP8 专题后，生产选型按「调度/投机 × 精度/显存」两维组合决策：

| 业务场景 | 推荐调度与拷贝模式 | 精度档位（`ENGRAM/KV/INDEXPOOL`） | 核心理由 |
|---|---|---|---|
| **短/中上下文交互对话、VL 多模态（C=1–8）** | DFly-5 + **同步 `O2`** + 静态 FULL 图 | `0/0/0`（BF16） | 单路最快（较非投机 C=1 +75%），支持 VL 与概率采样 |
| **64K 极速低延迟（C=1–2 / 共享前缀 C=1–4）** | DFly-5 + **同步 `O2`** + `chunk=4096` | `0/0/0`（BF16） | 同并发单速最快（C=1 `53.3` / C=2 `92.4 tok/s`） |
| **64K 均衡扩容 + 严格前缀安全（C=1–4）** | DFly-5 + **同步 `O2`** + `chunk=4096` | **`1/0/1`（A+C）** 或 `1/0/0`（A） | 省 `7.73 GiB/卡`，Prefill 零降速，`1/0/1` 消除 IndexPool 前缀覆盖隐患；`1/0/0` C=4 达 `105.0 tok/s` 反超 BF16 |
| **64K–128K 高并发峰值吞吐（C=4–8+）** | DFly-5 + **同步 `O2`** + `chunk=4096` | **`1/1/1`（A+B+C 全开）** | **3.12× 总 KV 容量（`8.17×` 64K）**，8 路 64K 零排队 **`174.0 tok/s`（+69.1%）** |
| **高并发批处理 / 高随机熵（C≥16）** | **非投机 + 异步 `O3`** + FULL 图 | 短文 `0/0/0` / 长文 `1/1/1` | 无投机验证与纠偏开销，释放超高并发极限吞吐 |

---

## 4. 长上下文（64K）+ 95% 共享前缀显存与 Chunk 策略

1. **共享前缀只占 1 份 KV 显存**：开启 `--enable-prefix-caching` 后，若多并发请求的 95% 前缀完全相同（如长系统提示/代码库/文档问答），KV Cache 仅保存 **1 份** `~62,208` tokens 的前缀物理块，其余并发请求仅消耗各自 `~3,306` 独立后缀 + 输出长度的块。合理评估显存后可将 `gpu_memory_utilization` 设为 `0.90`，无需为多并发线性放大前缀预算。
2. **`max_num_batched_tokens` 与投机预算**：
   - 将 chunk 从 `512` 提升至 `4096` 可大幅减少 64K Prefill 的总 chunk 次数（128 次 → 16 次），显著摊薄 42 层权重 HBM 读与调度开销；
   - 注意开启 `N` 步投机时，scheduler 会从 `max_num_batched_tokens` 中扣除 `draft_slots`（如 `4096 -> 4092`），导致不同 chunk 大小下因 BF16 归约顺序细微变化出现近 tie token 漂移，做严格对照时需保持 `chunk` 与 `N` 一致。
3. **3D M-RoPE 异步竞态防护**：在多模态 + 投机 + 异步组合中，M-RoPE 位置增量与序列偏移必须由同一设备端单核原子更新并写回固定图输入缓冲，并用包含图片+视频+概率采样混合批的 `smoke_dfly_vl_prob.py`（`DFLY_ASYNC=1` + `O3`）做必过门禁。
---

## 5. 环境变量生命周期治理（防止部署配置膨胀）

在多阶段优化（P0→P4）期间，常会累计几十个临时消融开关（如 `DLC_HY4_*`）。**进入发布收口阶段时必须执行环境变量清扫**：
1. **移除全部已验证稳定、永久默认开启（`"1"`）与已证伪负收益（`"0"`）的开关**：将优化路径固化为默认代码行为（同时保留 `hasattr(torch.ops._C_dlc, ...)` 运行时能力兜底与 `--enforce-eager` 对图捕获的统一控制）；
2. **仅保留两类真正有用户价值的 opt-in 开关（默认全 `0`）**：
   - **业务场景切换开关**：如 `DLC_HY4_FP8_ENGRAM` / `DLC_HY4_FP8_KV` / `DLC_HY4_FP8_INDEXPOOL`（低延迟 BF16 vs 高并发 FP8 权衡）；
   - **按需诊断开关**：如 `DLC_DFLY_STATS`、`DLC_PROFILE_DECODE`（开启会触发同步，正式服务默认关闭）。
3. **同步收口文档**：从部署指南与启动命令中彻底删除已下线环境变量，并用 8 卡综合 Smoke 验证零多余配置即可开箱跑出满血性能。
