# GLM-5.3-Flash 远端性能分支选择性应用记录（2026-11-28）

分支：`DLC_Custom_Kernel/perf-apply-20261128`（基于 `release-glm53flash-3` @ 116ba6227）

## 1. 应用结果

| 优化 | 来源分支 | 提交 | 处理 |
|---|---|---|---|
| mhc_pre prefill | `jinmang-mhc_pre-decode_and_prefill-261126` | `c5e62c45c` | **已应用**（取分支版 `mhc_pre_prefill.cpp`，含 `mix_reduce4` 分组/流水化） |
| mhc_pre decode | 同上 | `ea83c2dac` | **已应用**（`mhc_pre_decode.cpp` 本地已有，净变更 +50/−25） |
| W4A16 MoE prefetch | `lanta_perf_8546_decode32_refactor` | `122653e4f` | **暂缓**：按 active 列表对半切分，与本地 `6392cff37 fix(moe): keep W4A16 expert split deterministic` 冲突 |
| W4A16 decode32 特化 | 同上 | `c8bf94b9d` | **暂缓**：建立在上一条重构之上（依赖 begin/end/active_expert_ids） |
| KDA chunk 向量化 | `baidiao_perf_8565_261124` | `b0cfbd959` | **已应用**（8-head 向量化 + FP32 solve 流水） |
| KDA chunk dlc exp | 同上 | `edd41e985` | **已应用** |
| mhc_pre pytorch dispatch | `pytorch:jinmang-mhc_pre-decode_and_prefill-261126` | `25a045f155`、`653482cd6e` | **已应用**（decode 1..100 token、prefill >100 token，与新 kernel 配套） |
| （已在本地）| 同上 | `9df9fd721`、`9f78bccfa` | 跳过（patch 等价） |

### 为什么暂缓 MoE

`6392cff37`（2026-11-20）把 expert→XYS 的切分从“按 active 专家对半”改成
“按 expert id 固定 `num_experts/2`”，原因是：token 相关的切分会改变同一
token 在 T=1 / T=2（spec decode）下的 FP32 CMEM 累加分组，破坏数值一致性。
MoE 分支仍使用 active 列表切分（`half_experts = active_experts/2`），
直接 cherry-pick 会回退该修复。

建议：MoE 同学把 `lanta_perf_8546_decode32_refactor` rebase 到当前
release HEAD，并在重构中保留“按 expert id 固定切分”；之后可以只拿
`decode32` 特化。

## 2. 构建与单测

- `ninja install`：通过，`libcustom_dlc_perf_lib.so` 重新生成（05:46）。
- syntests（`ninja syntests` 前需修一个上游重复符号：
  `topk_512_tests()` 同时定义在 `syntests/sort/topk_512_test.cpp` 与
  `topk_test.cpp`；本地把前者改名为 `topk_512_standalone_tests`）：

| 测试 | 结果 |
|---|---|
| `mhc_pre` | PASS |
| `mhc_pre_decode_token_counts` | PASS |
| `dlc_kda_chunk_prefill` | PASS |

## 3. 模型级效果（2K 输入 / 256 输出，生产 graph）

### no-MTP（有效口径）

| 指标 | 应用前 | 应用后 | 变化 |
|---|---:|---:|---:|
| C1 TTFT（冷） | 2.62 s | **2.23 s** | **−15%** |
| C1 TPOT | 36.00 ms | 36.79 ms | +2%（噪声） |
| C8 TPOT | 83.10 ms | 80.78 ms | −3% |
| C8 吞吐 | 75.22 tok/s | **79.71 tok/s** | **+6%** |
| C4 吞吐 | 55.72 tok/s | 57.96 tok/s | +4% |
| C2 吞吐 | 37.37 tok/s | 38.61 tok/s | +3% |

### MTP=3（C1 有效；C>1 输出仍损坏，仅参考）

| 指标 | 应用前 | 应用后 |
|---|---:|---:|
| C1 TTFT | 2.74 s | **2.31 s（−16%）** |
| C1 TPOT | 22.84 ms | 22.87 ms（持平） |
| C1 吞吐 | 29.90 tok/s | 31.45 tok/s（+5%） |

正确性探针（7 条短请求）全部正常：算术 907、人数 6 等；
MTP C2 仍 2/2 HTTP 400（已知 spec 混批 NaN 缺陷，未变化）。

### 3.1 pytorch 重建注意

- `setup.py develop` 因 torch 要求 `sympy==1.13.1`、环境是 1.14.0 而失败，
  降级 sympy 后成功；
- 必须在 `/root/workspace/pytorch` 目录下执行 `python3 setup.py develop`
  （在 workspace 根目录执行会触发 `mirror_files_into_torchgen()` 路径错误）。

应用 pytorch dispatch 后复测（MTP=3）：

| 指标 | 应用前 | 应用后 |
|---|---:|---:|
| C1 TTFT | 2.31 s | 2.30 s |
| C1 TPOT | 22.87 ms | 22.94 ms |
| C1 吞吐 | 31.45 tok/s | 31.43 tok/s |

说明 dispatch 调整未引入回退，模型输出正常。

## 4. 结论

- mhc_pre + KDA chunk 的这两组优化主要改善 **prefill（冷 TTFT −15~16%）**，
  对 decode TPOT 基本无影响；C8 总吞吐 +6%。
- 与 kernel-log 结论一致：prefill/mixed 段的 `mhc_pre_prefill`（37.7%/21.6%）
  和 `kda_chunk_prefill`（7.7%/13.2%）是这两组优化的直接对象。
- MoE 的 decode32 特化是 C8 decode 第一热点（25.6%），但需要先解决
  确定性切分冲突，收益留待后续。

## 5. 复现

```bash
cd /root/workspace/DLC_Custom_Kernel
git switch perf-apply-20261128
cd build && ninja install && ninja syntests
./syntests/syntests -t mhc_pre
./syntests/syntests -t dlc_kda_chunk_prefill
```

回滚：`git switch release-glm53flash-3` + 重新 `ninja install`。
