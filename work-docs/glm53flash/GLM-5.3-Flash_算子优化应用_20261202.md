# GLM-5.3-Flash：2026-12-02 算子优化应用记录

日期：2026-12-02
仓库：`DLC_Custom_Kernel` 分支 `perf-apply-20261128`
（HEAD `905f6c942`；工作区干净；kernel 已重编并安装）

## 1. 本轮应用的三项

| # | 优化 | 来源 | 本地 commit | 涉及文件 |
|---|---|---|---|---|
| 1 | `mhc_post` 残差配对加载 + gain 流水 / DMA 合并（#8611） | `origin/feat/mhc-post-gain-pair`（`dc43254c5`、`4a3b42aad`） | `db7a14de5` | `dlc_kernels/vllm/mhc_post.cpp`、`syntests/mhc_post_test.cpp`、`doc/context.md` |
| 2 | sparse attention KV cache 支持 >1M token + 只统计有效索引范围内的页（`da63a3cd2`、`50cf77f80`） | `origin/sparse_attn_opt` | `49c0054f8` | `sparse_attention_kv_cache_bf16.cpp`、`..._specialized.hpp`、两个测试 |
| 3 | KDA chunk prefill C32 矩阵构建流水（#8565） | `origin/baidiao_perf_8565_261201`（`0eeb83ecd`） | `0726f5442` | `dlc_kernels/attention/kda/dlc_kda_chunk_prefill_c32.cpp` |

另有一条测试侧修正：`905f6c942`（sparse 静态用例的 >1M 守卫）。

## 2. 应用时的判断

### 2.1 mhc_post：与本地是同一祖先的两套并行实现

- 本地 `eed91a44c perf: isolate MHC Post gains when batching tokens`（11-26）
  与远端 `perf/mhc-post-gain-pair` 的两个 commit（同日）都基于 `9b1b2b4b7`，
  实现同一个"pair/pipeline"思路但代码不同（本地新增 `bmm_LHST_token_pair`，
  远端用 `bw` 参数 + 流水 + DMA 合并）。
- 按需求采用远端 **#8611** 版本（整文件覆盖），本地 `eed91a44c` 被取代；
  已用 `test_mhc_post --static` 验证通过（1/1 PASS）。

### 2.2 sparse attention：两个 commit 干净应用，但测试守卫过时

- 两个 commit 涉及的文件与本地完全一致（`git diff HEAD <commit>^` 为空），
  cherry-pick 无冲突。
- `da63a3cd2` 在**放宽 kernel 限制**（去掉 `total_kv_tokens <= MaxTokens` 断言与
  `min(MAX_PAGES, …)` 截断）的同时，往静态用例表里加了两个 >1M 的用例，
  但 `sparse_attention_kv_cache_variant_name()` 里仍保留
  `head_dim==512 && total_kv_tokens>1048576 → ValueError`，导致整轮静态测试直接中止。
- 实际上 `enabled_kernels.hpp` 中 nope 的 `_n2097152` 桶是注册的
  （如 `custom_sparse_attention_kv_cache_nope_bf16_h16_topk256_n2097152`），
  所以是**测试守卫过时**。移除该守卫后静态套件 **13/13 PASS**，含两个 >1M 用例
  —— 也就验证了 da63a3cd2 的新能力。

### 2.3 KDA chunk prefill：只需要增量那一个 commit

- `baidiao_perf_8565_261201` 上与本主题相关的增量是 `0eeb83ecd`
  （C32 矩阵构建流水，仅动 `dlc_kda_chunk_prefill_c32.cpp`）；
- 其余 commit 在本分支已有或不在本次范围：
  `85c8e77a4`(#8652 KDA NaN，本地已有 `177afb05c`)、
  `d6e059ec8`(#8618 mhc_pre_prefill，本地已有 `ca5a8a285`)、
  `1f3a3fe64/22f369f33/61a0a126a`(#8553 recurrent decode)、
  `5cf5b79c2`(conv3d)、`ffacd8be6`(scatter num accepted)、`d6e059ec8` 等。

## 3. 验证

### 3.1 op 级（`pytorch_test/main.py --static`）

| 测试类 | 结果 |
|---|---|
| `test_mhc_post` | PASS（1/1） |
| `test_sparse_attention_kv_cache` | **13/13 PASS**（含 `t=2057152`、`t=2097152` 两个 >1M 用例） |
| `test_kda_chunk_prefill` | PASS |

### 3.2 整模（EP4，`--moe-ep-size 4`，MTP3，4K，`max_num_seqs 32`）

- 2K 输入 / 256 输出 C8 ×3：8/8 完成、0 失败；
  冷 TTFT `6.88 s → 6.66 s`（-3.2%），热 TTFT `1.53 → 1.49 s`，
  热 TPOT 51–53 ms（与优化前持平），输出正确（17 只羊 → 9）。

### 3.3 prefill 专项 A/B（干净对比）

同一服务配置，只切换 kernel 构建（`db1da46a6` 旧 vs 本轮新），
用单请求 3600-token prompt + 8 token 输出近似纯 prefill，3 个 seed：

| 构建 | TTFT (ms) | 均值 |
|---|---|---:|
| 旧（`db1da46a6`） | 2128 / 2064 / 2044 | **2078.7** |
| 新（本轮） | 1945 / 1960 / 1943 | **1949.3** |

**prefill 改善 -6.2%**（-129 ms / 3.6K prompt），与三项算子合计占 4K prefill
kernel cycle 的 ~43%（mhc_post 11.8% + sparse 21.3% + kda c32 10.1%）量纲一致。

## 4. 备注 / 后续

1. `mhc_post` 采用远端 #8611 后，本地那套 `bmm_LHST_token_pair` 实现被移除；
   如果后续发现 #8611 在其它 shape 上有回归，可回到 `eed91a44c` 对比。
2. sparse 的 >1M 能力目前只做了 op 级验证；模型侧 `max_model_len` 仍受
   KV 容量限制（0.85 利用率、8 并发下约 131K），要到长上下文服务再实测。
3. KDA chunk prefill 的 C32 流水优化主要影响长 prompt prefill，
   建议在 P3 的 8K/32K 冷 prefill 矩阵里复测确认。
4. 三项都在 kernel 仓 `perf-apply-20261128` 上，未推送远端。

## 5. 第二批（2026-12-02 下午）

基于 `release-glm53flash-3`（`bad01eb02`）追加两笔：

| # | 优化 | 来源 | 本地 commit | 改动 |
|---|---|---|---|---|
| 4 | `mhc_pre_decode` 重写（1..100 token，四 head mHC decode） | `origin/jinmang-mhc_pre_decode-261202`（`e89f3bfe5`） | `ac815a76f` | `dlc_kernels/vllm/mhc_pre_decode.cpp`（重写 93%，+409/−452） |
| 5 | sparse attention：去掉 attn 内 flash 路径 + 隐藏首页 DMA | `origin/sparse_attn_opt`（`a0a8fe429`，基于 `50cf77f80`） | `feda51f67` | 新增 `sparse_attn.hpp`（607 行），`sparse_attention_kv_cache_bf16.cpp` −518 行，specialized/common/local_gemm 小改 |

应用时确认：

- release 已有 `#8587` 的 mhc_pre decode/prefill 基线，`e89f3bfe5` 干净应用（无冲突）；
- `a0a8fe429` 干净应用；kernel 名称/ABI 未变（用现有 release pytorch 即可，无需配套改动）。

### 5.1 op 级验证（release 组合：kernel `feda51f67` + pytorch `563d776895`）

| 测试类 | 结果 |
|---|---|
| `test_mhc_pre --static` | **8Pass/0Fail** |
| `test_sparse_attention_kv_cache --static` | **13Pass/0Fail**（含两个 >1M 用例） |

### 5.2 预期收益（未做整模 A/B）

按 4K×512 C8 的 kernel 占比参考：`mhc_pre_decode` 13.6% / sparse attn 4.5%（decode 侧），
两项都是 decode 热路径，具体幅度待整模 A/B。

## 6. 第三批（2026-12-03）：convert_req_index #8693

| # | 优化 | 来源 | commit | 改动 |
|---|---|---|---|---|
| 6 | `convert_req_index_to_global_index`：`max_num_blocks_per_req ≤ 128` 时整行 block_table 一次 permute 取回，TRF 软件流水，block_size 为 2 的幂时用移位代替除法 | `origin/qingshan-perf-8693-261202`（`1181bc007`） | `6dc3faf38` | `fused_op/convert_req_index_to_global_index.cpp`（+102） |

op 级：`test_convert_req_index_to_global_index --static` → **2Pass/0Fail**。
已推送 `release-glm53flash-3`（`feda51f67` → `6dc3faf38`）。

## 7. release 组合整模验证（2026-12-03，32×4K / 512 输出 / C8）

栈：kernel `6dc3faf38` + pytorch `563d776895` + vllm `b7b7a5990d` + vllm-cl `c3be0f8`；
`--enable-expert-parallel --moe-ep-size 4`、MTP3、`MAX_MODEL_LEN=32768`（KV 池 262,144 token）、
`--max-num-seqs 8`、`gpu_memory_utilization=0.85`；**未启用 megakda**（release 不含）。

| 轮次 | 完成/失败 | TTFT | TPOT | ITL | 输出吞吐 | MTP 接受率 | 时长 |
|---|---|---:|---:|---:|---:|---:|---:|
| run1（冷） | 32/0 | 5,992 ms | 70.3 ms | 184.5 ms | 96.9 tok/s | 54.8% | 169 s |
| **run2（缓存命中）** | 32/0 | **941 ms** | **48.7 ms** | 126.8 ms | **155.3 tok/s** | 54.0% | 105 s |

缓存命中：服务端累计 46.7% → run2 ≈ 93.4%（4096-token prompt 在 block=256 下的上限）。

### 7.1 与 12-02 同场景基线对比

基线（12-02 03:30，kernel = 首批 3 项 + **MoE #8535**）：run1 6,075 ms / 83.2 ms / 83.4 tok/s；
run2 995 ms / 57.7 ms / 130.8 tok/s。

| 指标 | 基线 | 现在 | Δ |
|---|---:|---:|---:|
| run1 TTFT | 6,075 ms | 5,992 ms | −1.4% |
| run1 TPOT | 83.2 ms | 70.3 ms | **−15.5%** |
| run1 吞吐 | 83.4 tok/s | 96.9 tok/s | **+16.2%** |
| run2 TTFT | 995 ms | 941 ms | −5.4% |
| run2 TPOT | 57.7 ms | 48.7 ms | **−15.6%** |
| run2 吞吐 | 130.8 tok/s | 155.3 tok/s | **+18.7%** |
| MTP 接受率 | 54.0–56.3% | 54.0–54.8% | 持平 |

⚠️ 这个对比混了两个变量：**新增 3 笔优化**（mhc_pre_decode 重写、sparse attn 重构、#8693）
**与移除 MoE #8535**（≤1024 token 回到 CMEM scatter）。#8693 自身只占 decode cycle 1.5% 左右，
主要收益应来自 mhc_pre_decode（13.6%）与 sparse attn（4.5%），以及 MoE 路径回退。

### 7.2 正确性

| 检查 | 结果 |
|---|---|
| 17 只羊 | 答 9 ✅ |
| 25×4 | 答 100 ✅ |
| C8 同 prompt 12×12 | 8/8 输出含 **144** ✅ |
| 1.6K 文本 needle（C1） | 取回 `4815162342` ✅ |
| bench 失败数 | 0/32（两轮） |
| MTP 接受率 | 54.0–54.8%（健康，非 100%） |
