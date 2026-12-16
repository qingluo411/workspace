# Qwen4 TYD 全词表精度与专家选择复核

## 验收口径

使用本机官方权重，TP4、BF16、同步 eager、512 预填充预算、4 条一组。以 64 条冻结输入的原始 R1 作为标准，每条 32 个续写位置。`forced_decode.py` 在采样前获取完整 logits，再把该步的指定目标作为下步输入。`score_decode.py` 只计强制选择之前的分数。贪心输出完全一致、前五命中和逐步精度分别统计。详见[阶段记录](适配进展.md)。

**首版仍暂停发布。** 原始整模参考下，top-1 为 94.9707%，目标 token 的 logprob MAE 为 0.088271，尚未达到 99% 和 0.05。23 个位置的参考前两名差值至少为 1 且选出的 token 不同。额外 CPU 对照和强制专家实验保留在单独目录，不替换正式参考。

| 运行 | 样本 | top-1 | top-5 | logprob MAE | 中心化相对 L2 | 高分差错误 |
|---|---:|---:|---:|---:|---:|---:|
| 源码 `M5-gdn2-incremental-00` | 2,048 | 94.9707% | 99.7559% | 0.088271 | 0.202001 | 23 |
| 测试包 `M11-wheel-incremental-00` | 2,048 | 94.9707% | 99.7559% | 0.088271 | 0.202001 | 23 |
| 测试包短输入 | 1,536 | 95.1172% | 99.7396% | 0.074054 | 0.194618 | 12 |
| 测试包长输入 | 512 | 94.5312% | 99.8047% | 0.130924 | 0.224149 | 11 |

测试包与源码对应的 64 个完整 logits 张量逐位相同。`R1-margin-00` 在独立 CPU 上按相同请求的切分记录启用采集，64 条与 `R1-decode-matched` 对应的 logits 最大差均为 0。对照表见[构建验证与回退](构建验证与回退.md)。

## 23 个高分差位置的逐层归因

在 `M5-margin-00` 上保留发生高分差的请求、位置及同批邻居，分层采集注意力、MoE 输入输出、路由 logits 和残差。在 rank 0 用同一输入重复发射原生 MoE，880 次镜像调用覆盖 920 个层样本，每次输出都与原始调用按位相同，模型继续使用第一次的输出。`route_binding.py` 从实际 PyTorch 版本 `7e97a4a4e130` 导出原始发射函数，在私有扩展额外返回已选专家及权重。观测到当前 kernel 在 FP32 暂存槽低 16 位写 BF16 权重，解析后逐行检查归一性，复算最大绝对偏差 0.001676 以内。该布局仅适用于本轮已验证的库。

| 核验 | 结果 |
|---|---|
| 设备与独立 CPU 各自自然前向的专家集合 | 486/920 不同，最多替换 5 个专家。前层输入已经不同的情况包含在内 |
| 直接对设备路由 logits 用 HF 的 FP32 softmax 与 topk | 145/920 不同，全部落在第 8、9 名并列的 255 个样本中，低于入选门槛的专家数为 0 |
| 同分优先较小专家 ID | 920/920 集合与真实设备选择相同 |
| HF 重算设备输入的路由 logits | 最差相对 L2 为 0.0003807，最低余弦为 0.9999999 |
| HF 用同一 MoE 输入自行选专家 | 145/920 相对 L2 超过 0.02，与并列选择差异逐项对应，最大 0.6449014 |
| HF 用同一输入及设备选中的专家，自行归一、计算专家与共享分支 | 920/920 相对 L2 不超过 0.02，最大 0.0085735，最低余弦 0.9999696 |

23 个位置中，14 个的首个专家集合分歧与首个层输出相对 L2 超过 2% 同层，7 个先出现路由分歧，另外 2 个先出现残差偏移。`3-07` 第 29 步在第 6 层先越线，第 7 层首次换专家。`3-12` 第 23 步分别在第 7、12 层。逐层自然前向包含历史状态和上游误差，不能把所有输出分歧只归因于并列策略。

## 重放数据

命令从 `/root/workspace` 的独立 shell 执行。先按手册准备同一组 R1 输入和测试工作树。以下命令读取已有结果并重新计算报告。`--full` 加载独立官方模型，重新按设备输入计算 MoE 分支。

```bash
source work-tests/qwen4/env.sh
cd "$Q"
python -B "$WS/work-tests/qwen4/score_decode.py" runs/M11-wheel-incremental-00
python -B "$WS/work-tests/qwen4/reference_report.py" runs/M5-gdn2-incremental-00
(
  unset PYTHONPATH VLLM_PLUGINS
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  ../glm53-integration/plugin-env/bin/python -B "$WS/work-tests/qwen4/margin_report.py" runs/M5-margin-00 runs/R1-margin-00 --full
)
```

采集顺序为 `ssm_reference.py` 生成同切分 CPU 参考，`margin_trace.py --all` 记录每步各层的选择和高分差位置，`route_binding.py <独立构建目录>` 编译诊断扩展。在 `run.sh` 中设置 `Q_FORCED=1 Q_MARGIN_TRACE=1`，`Q_TRACE_SOURCE` 指向原始设备固定续写目录，`Q_TRACE_BINDING` 指向私有的 `qwen4_diagnostic.so`。移除 `Q_WHEEL`，设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。诊断副本继承相同的插件树，不修改共享安装。校验 `margin/mirror.jsonl` 和 `margin-results.json`，完整分析要求 23 个位置和 40 层全部出现。
