# GLM-5.3-Flash AIME 2026 评测与精度回归二分

> 最后更新：2026-12-03
> 背景：CI 反馈 aime2026 数据集准确率下降。已知 vllm / vllm-cl release 无问题；
> pytorch 最近两个 commit 不确定；kernel 好点 `177afb05c`、坏点 `6dc3faf38`，
> 中间 9 个 commit 待二分。

## 1. 数据集

- 来源：HuggingFace `MathArena/aime_2026`（hf-mirror 镜像）。
- 本地：`/root/workspace/data/aime2026/train.parquet`，30 题，字段
  `problem_idx / answer / problem`，答案均为整数（0–999）。
- 下载注意：容器内 Python urllib 走 IPv6 访问 hf 会失败，需 `curl -4` 或走
  `hf-mirror.com`；读取用 `pyarrow`（已安装到 `/root/workspace/.venv`）。
- CI 侧同源：`/work/arsenal/opencompass_tests/run_compass_0910.sh` 的
  `ensure_aime2026_data()`，同一 `MathArena/aime_2026`。

## 2. 评测脚本

`work-tests/glm53-flash/eval_aime2026_20261203.py`

- 逐题请求 `/v1/chat/completions`，prompt 为 `problem + "\n\nPlease reason step by
  step, and put your final answer within \boxed{}."`（与 CI 模板一致）。
- 并发 `--c`（默认 8），贪心 `--temperature 0`，`--max-tokens` 可调。
- 提取最后一个 `\boxed{...}`（花括号配平），失败则取全文最后一个整数；
  归一化支持 `1{,}234`、`$`、`\,` 等写法。
- 输出 JSON：每题 `want/got/boxed/correct/finish_reason/completion_tokens/latency_s`，
  便于跨 build 做配对比较；`--compare` 会列出 correct→wrong 的翻转。

快速用法：

```bash
.venv/bin/python work-tests/glm53-flash/eval_aime2026_20261203.py \
  --max-tokens 16384 --tag <build> --out log/bisect_20261203/<name>.json
```

## 3. 两种服务配置

CI 实际配置（读自 `/work/arsenal/opencompass_tests/run_compass_0910.sh`）：

- `vllm.entrypoints.openai.api_server`，`--enforce-eager`，TP=8，
  **无 MTP、无 EP**，block 256，`gpu_util 0.90`，`max_num_seqs = prompts`；
- OpenCompass `GenInferencer`，aime2026 推理模式 `max_out_len=21248`，temperature/
  top_p 取自模型 `generation_config.json`（1.0 / 0.95），即 **随机采样**。

本地两套配置：

| 配置 | 脚本 | 参数 |
|---|---|---|
| CI 对齐 | `work-tests/glm53-flash/bisect_restart_ci_20261203.sh <commit>` | `--eager --max-num-seqs 16 --max-num-batched-tokens 8192`，max_model_len 24576，gpu 0.90 |
| 生产式（此前用） | `work-tests/glm53-flash/bisect_restart_20261203.sh <commit>` | EP4 + MTP3 + decode graph，max_model_len 32768，gpu 0.85 |

## 4. 评测结果（EP4+MTP3，greedy，c=8）

| kernel | max_tokens | 正确 | 备注 |
|---|---|---|---|
| `177afb05c`（好） | 8192 | 14/30 | 18/30 被 8192 截断，截断是主要错因 |
| `177afb05c`（好） | 16384 | **19/30** | 13/30 仍触及 16384 |
| `6dc3faf38`（坏） | 16384 | **20/30** | 翻转：好→坏 1 题（#18），坏→好 2 题（#12/#13） |

结论：端点之间没有可测的准确率下降；30 题样本 stderr ≈ 9%，±1 题属噪声。

## 5. 关键发现：输出不可复现（token 级对比不可用）

同一 kernel、同一服务、连续两次相同请求（eager、无 MTP、TP8、c1）：

- c1 两次运行仅 3/6 prompt 的 token 序列完全一致；
- logprob 漂移 0.10–0.18，且出现早期 token 分叉（第 12 个 token）。

因此：

- `check_accuracy_regression_20261203.py` 的 token/logprob 对比在本栈上**不能**
  作为二分信号（之前观察到的 “好/坏 12 处 mismatch” 大部分是运行噪声）；
- c8 更不稳定（同 build 两次 2–8 处 mismatch），符合 batch 组成影响归约顺序的预期。
- 任何精度结论必须用**配对统计**（多题/多次运行的准确率），单个样本的输出差异
  没有意义。

## 6. 算子级验证（在坏点 `6dc3faf38` 上执行，全部通过）

| 算子 | 用例/脚本 | 结果 |
|---|---|---|
| sparse_attention_kv_cache | 新增 `check_sparse_attn_pages_20261203.py`：`all_invalid`/`skip_first_block`/`skip_last_block`/`half_invalid`，topk 256/2048/2176，池 66048/263144/1048576/2097152，nv 对比 CPU 参考 | 全 PASS（maxabs ≤ 3e-4） |
| convert_req_index_to_global_index | 新增 `check_convert_req_index_20261203.py`：真实 decode 形状 32×8×128 blocks×topk2176，128/129 边界，非 1024 整倍数 topk，-1/越界索引 | 位精确 PASS |
| mhc_pre / mhc_post | `main.py test_mhc_pre --static`、`test_mhc_post --static` | PASS |
| KDA chunk prefill（C32） | `main.py test_kda_chunk_prefill --static`（含 33/68/70/90/100/225/257 等非 32 倍数尾块） | 20/20 PASS |

`main.py ... --dynamic` 会触发全量变体重编译（>`~200` 个 kernel、数十分钟），
不要在服务运行时并行执行，否则会与服务抢设备，表现为 “timed out waiting for CQE”
或引擎 `sample_tokens` 超时（12-03 曾误判为内核挂死，实为并发抢占）。

## 7. 当前结论与待办

1. aime2026 评测链路已就绪，可作为 CI 对齐的本地回归工具；
2. 坏点相对好点**未复现**准确率下降（20/30 vs 19/30），且 4 类相关算子单测全部通过；
3. 需要先测“噪声底”：同一 build 连跑两次 AIME（8K），统计题目级翻转率；
   若同 build 翻转数 ≥ 端点间翻转数，则 CI 报告的掉点很可能来自随机采样 + 小样本；
4. 若噪声底显著更低，再按 commit 二分，并只在**同配置多次运行取均值**下判定；
5. CI 使用 temperature 1.0 / top_p 0.95，本地 greedy 与之不同；后续若要严格对齐，
   应在本地复刻随机采样并多采样平均（n≥4）。

## 8. 复现命令

```bash
# 1) 数据
ls /root/workspace/data/aime2026/train.parquet

# 2) 服务（CI 对齐）
./work-tests/glm53-flash/bisect_restart_ci_20261203.sh 177afb05c

# 3) 评测
.venv/bin/python work-tests/glm53-flash/eval_aime2026_20261203.py \
  --max-tokens 16384 --out log/bisect_20261203/aime_ci_ref.json

# 4) 算子级回归
.venv/bin/python work-tests/glm53-flash/check_sparse_attn_pages_20261203.py
.venv/bin/python work-tests/glm53-flash/check_convert_req_index_20261203.py
cd DLC_Custom_Kernel/pytorch_test && python main.py test_mhc_pre --static
```

## 9. 12-03 后续：前缀缓存是“不可复现”的根因（重要）

- 之前观察到同一 build 连跑 c1 输出不一致（3/6 相同、logprob 漂移 0.1–0.18）。
- 关闭 `--enable-prefix-caching` 后，同一 build 连续 3 次 c1 **6/6 完全一致**，
  c1+c8 两次对比 **6/6、6/6 一致** → 本栈在同一计算路径下是确定性的。
- 结论：跨请求的 prefix cache 命中会改变 prefill 的切块/状态恢复路径，
  从而产生数值差异；token 级对比必须关前缀缓存（或固定缓存状态）才有意义。
- 在“关前缀缓存 + eager + 无 MTP + TP8”的确定性条件下：
  - 好内核 `177afb05c` vs 坏内核 `6dc3faf38`：c1+c8 **12/12 全部不同**，
    c1#5 在第 2 个 token 就分叉，c8#4 logprob 漂移 0.32；
  - 坏内核自检：c1 6/6 一致、c8 5/6 一致（c8 仍有 1 处残余噪声）。
- 故 `177afb05c → 6dc3faf38` 之间存在**真实的数值行为变化**，可用该探针二分：
  每次仅需 `bisect_restart_ci_20261203.sh <commit>`（已含 `--no-enable-prefix-caching`）
  编译重启 → 跑 `check_accuracy_regression_20261203.py --compare golden_nopc_ref_177afb05c.json --c8`。
- 已跑通的算子级验证（坏点）：sparse_attention_kv_cache（含 2M 池/跨页/无效索引）、
  convert_req_index（真实 decode 形状位精确）、mhc_pre（含 1/2/3/100/101/2572/4096）、
  mhc_post（真实 hc=4/hidden=4096，N=1..4096，误差 ≤1 bf16 ulp）、KDA chunk prefill C32。
  即：数值变化尚未在算子单测中表现为错误，需要按 commit 二分后再针对该 commit 做形状扩展测试。
