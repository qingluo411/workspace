# Qwen4-35B-A3B 官方指标与首轮 GPQA Diamond 评测

2026-12-18 UTC · TYD TP4 · P25 · [任务质量验收规则](功能性能与任务质量验收.md)

**首选 GPQA Diamond 的 198 道闭卷单选题。** 它可以用本地文本服务完成，判分不依赖其他模型或外部工具。覆盖研究生级科学推理，适合检查完整推理和生成路径。该任务不覆盖视觉、编程、工具执行或通用对话质量。

**公开参照为 GPQA 86.9。** Qwen 的图中只给出 GPQA 名称，未注明具体子集，也未注明提示、思考档位、生成上限、重复次数和评分协议。本次选择 Diamond 是工程决定。正式任务质量验收仍需可比的官方协议和事先约定的判定区间。

## 一、官方来源

- [QwenLM/Qwen4 官方仓库](https://github.com/QwenLM/Qwen4#benchmarks)于 2026-12-04 宣布 Qwen4-35B-A3B 开放权重。仓库 Benchmarks 和 [Qwen 的 ModelScope 模型卡](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)引用同一份[官方成绩图](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png)。模型卡披露 12 月 7 日更新 MTP，主模型权重保持不变。此次网络获取的 ModelScope README 与本机模型目录中的 README 逐字节相同。未能直接连接 [Hugging Face 原始模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)。
- [官方仓库的 tech_report.pdf](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf)题为 *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*，Qwen Team，2026-08-26。第 8 页有 35B-A3B 规模的架构消融。第 22 页第 4 节和表 11 评测的是 Qwen3.8-Flash-Next-Base 等基础模型。文中 GPQA 的 5-shot CoT 设置不能据此归给 Qwen4-35B-A3B。未检索到单独披露该后训练模型 GPQA 协议的官方论文。
- [GPQA 原论文第 2.3 节及表 2](https://arxiv.org/html/2311.12022v1)区分主集 448 题与 Diamond 198 题。Diamond 入选条件为两位专家都同意答案，且三位非专家中最多一位答对。[作者仓库](https://github.com/idavidrein/gpqa/tree/56686c06f5e19865c153de0fdb11be3890014df7)提供数据包、解压说明和基线代码。数据署名 Irving David Rein，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

下表只摘录官方成绩图中 Qwen4-35B-A3B 的深蓝色柱。各任务计分单位不同，不能对这些数值取平均。

| 任务 | 公布值 | 选择时的考虑 |
|---|---:|---|
| GPQA | **86.9** | 纯文本、固定选项、可离线计分，首轮选用同系列 Diamond |
| HealthBench Professional | 47.4 | 专业医疗回答，依赖评分细则 |
| DeepSWE v1.1 / NL2Repo | 61.8 / 51.7 | 软件工程与仓库开发，环境和测试链路更长 |
| Terminal Bench 4.1 / FrontierCode-AA 2.0 | 21.2 / 16.1 | 模型卡标明引自 Artificial Analysis |
| AA-Briefcase v1.1 / AutomationBench-AA | 1486 Elo / 57.9 | 模型卡标明引自 Artificial Analysis |
| APEX Agents v1.1 / Work360 | 59.0 / 42.9 | 分别引自 Mercor 排行榜和 Qwen 内部评测 |
| Chartography / VideoIndex | 27.8 / 52.9 | 涉及图表与视频预处理，适合单独验证视觉链路 |

## 二、固定数据及本地评测口径

本机工作目录为 `data/qwen4-integration/benchmarks/gpqa-diamond/`。原始题目、参考答案与运行时产物保留在本机。核对了固定提交和首次下载的压缩包，二者散列相同。

| 文件 | SHA-256 |
|---|---|
| `sources/modelscope.raw` | `eed00fb5a379276532f6441312e56ef0d80d1c51d429e72a1438cec40048db42` |
| `sources/tech_report.pdf` | `04f263446d74a35cb7cea368574e0c561f3b05c133be2c777ac884404063655d` |
| `qwen4-official-score.png` | `2c404443325ece895145c0bddb38be88a1fb4772a3ab94412693e2711a22c663` |
| `dataset.zip` | `461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc` |
| `extracted/dataset/gpqa_diamond.csv` | `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305` |

- 全集有 198 个不同的 Record ID，化学 93、物理 86、生物 19。原表第 90、127 题各有两个错误选项文本相同，正确选项仍然唯一。保留这两题及其原始选项。题号从 1 开始，脚本下标从 0 开始。
- 仅使用 `Question` 和四个答案字段。去除首尾空白，以正确项及三项干扰项为初始顺序，用 Python 3.10 的 `random.Random(20261218 + index).shuffle` 按行打乱。答案字母随选项移动。模型未收到解析、标签和验证者信息。每题用独立英文单轮提示，零示例、无检索、无工具，要求最后一行标明 `FINAL: A` 至 `FINAL: D`。
- 采用 P25 的 `61b3a477549d` 插件树、`d9af2e9ffaf3` 引擎、`inject02` 私有库、BF16、TP4、MTP3、异步调度、解码图和原生聊天解析，关闭前缀复用。每次只发送一题。服务参数和轮次限制见下文。
- 本地选用 `reasoning_effort=high`、`preserve_thinking=false`、`include_reasoning=false`、`temperature=0`。隐藏思考字段仍消耗生成预算。上限 2,048 个输出 token，单次贪心，按第一份成功响应计分。模型卡推荐思考模式采样为温度 1.0、top-p 0.95、top-k 20，未说明成绩图是否使用这些设置。
- 按模型可见正文中最后一个 `FINAL` 标记后的 A–D 字母判分，兼容大小写、全角冒号和 Markdown 加粗。以全部 198 道为分母，未给出选项的题记 0，区分截断与自然停止。单列选错、请求错误和分学科结果。只对交付成功的全部题目汇总分数。统计区间采用 95% Wilson 区间，仅说明题目抽样的不确定性，不包含换模板、换随机种子或换服务配置的影响。

## 三、首轮结果与限制

**TYD 本地 2,048 输出预算下为 85/198，准确率 42.93%，95% Wilson 区间 36.23%–49.89%。** 113 道未得分题中，108 道在给出选项前达到输出上限，另 5 道明确地选错。所有 90 个有效答案在末行都有标记，包含 Markdown 加粗的情况。没有遇到自然停止后无法提取选项的情况。

| 学科 | 题数 | 正确 | 选错 | 截断且无选项 | 其中全部预算用于思考 | 全题准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 物理 | 86 | 59 | 1 | 26 | 24 | 68.60% |
| 化学 | 93 | 20 | 1 | 72 | 67 | 21.51% |
| 生物 | 19 | 6 | 3 | 10 | 9 | 31.58% |
| 合计 | 198 | 85 | 5 | 108 | 100 | 42.93% |

全题作答完成率为 90/198，即 45.45%。100 题的 usage 记录显示思考消耗了全部 2,048 个 token，其余 8 道截断题有可见正文，但没有最终选项。化学题中有 72/93 被截断，当前分科差异混有明显的生成长度影响。仅在已完成作答的 90 题上，85/90 即 94.44% 正确，不能用这个条件准确率与官方 86.9 比较。合计生成 305,787 个 token，成功请求的耗时合计约 2 小时 25 分钟，不含服务启动、中断和故障恢复。

### 请求恢复与证据

1. `results/P25-gpqa-diamond-mtp3-04` 使用 0–3 卡的 4K 服务 `runs/P25-gpqa-diamond-mtp3-01`。原客户端记录了 148 条成功响应、1 条 HTTP 400 和 49 条连接错误。服务在第 150 题期间断连，日志未能确定退出原因。原脚本将请求失败算入错误答案，自动生成的 65/198 不作成绩使用。中途进度曾将无标记题和选错题混淆，以上汇总已按逐题停止原因、usage 和正文重新核算。
2. 第 128 题的输入为 2,827 个 token，加上输出预留需要 4,875，超过 4,096。其余 197 题均符合 4K 限制。该题由 `P25-gpqa-recovery-overflow-19173` 使用 4–7 卡的 8K 服务补跑。49 条连接错误由 `P25-gpqa-recovery-connection-19172` 使用原卡组、原 4K 配置顺序补跑。共 50 题，仅补无响应的请求，保留全部已返回的选错和截断。补跑的题目、选项、输出上限和评分规则保持不变。该结果合并了不同进程及一题不同卡组、上下文容量的记录。
3. 实际服务使用的九个动态库和扩展散列一致。合并后核实了 198 个唯一响应 ID、Record ID、提示散列、答案和用量。已通过模型原生模板复算全部输入长度，与服务端计数一致。题目正文、原始回答、数据集和运行日志均保留在本地。服务和工作进程已退出，8 张卡均已释放。
4. 最终结果目录为 `results/P25-gpqa-diamond-high-2048/`，其中 `summary.json` 的 SHA-256 为 `81d94ed5e562a2f3b02d924b8faa9034db1f29ea2f24d78ef3de725805d97817`，`records.jsonl` 为 `52472a78626770cc2295712035c7d05b40411a975bde68ad3538b3d8295f1463`。工作目录中的 `audit.log` 记录复算结果。

### 截断与输出预算

为诊断生成上限，在最早因长度终止且没有最终选项的四题上单独扩展到 16,384 上下文、8,192 输出。使用另一组 TYD 卡 4–7，保留 `high`、贪心、模型、提示、选项排序和其余解码设置。只选已截断的题且卡组有变化，此实验用于确认风险，既不推算全量增益，也不将答案写回首轮。

| 题号 | 生成 token | 其中思考 token | 结果 |
|---:|---:|---:|---|
| 2 | 6,071 | 5,956 | 自然停止，正确 |
| 4 | 8,192 | 8,192 | 到达上限，没有最终选项 |
| 9 | 8,192 | 8,192 | 到达上限，没有最终选项 |
| 11 | 8,192 | 8,192 | 到达上限，没有最终选项 |

同一输入在两种预算下会出现不同的作答完成情况。仅统计已作答样本会排除耗时更多的问题，存在明显选择偏差。后续若要评估充分思考下的任务准确率，建议先固定原生模板，在独立校准题上测出思考和回答的长度分布，再冻结统一预算并从头跑全量。可在已验证的 32K 实例上试验更长预算。若官方补充协议，优先对齐其子集、提示、思考和采样设置。

## 四、后续评测的采样与思考记录

2026-12-18 更新。[固定输出上限的评测](../../work-tests/qwen4/gpqa_eval.py)和 [64K 评测](../../work-tests/qwen4/gpqa_context.py)共用 [Qwen 官方模型卡](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)中 API Usage 的 Thinking Mode 推荐参数。上面的首轮成绩和已暂停的 19 题沿用原贪心口径。模型卡没有说明 GPQA 86.9 的具体采样协议。

| 参数 | 新请求 |
|---|---|
| 思考 | `reasoning_effort=high`，`preserve_thinking=true`，`include_reasoning=true` |
| 随机采样 | `temperature=1.0`，`top_p=0.95`，`top_k=20`，`min_p=0.0` |
| 惩罚 | `presence_penalty=0.0`，`repetition_penalty=1.0` |
| 采样种子 | 本地为复测选用 `--sampling-seed 20261218` 加 CSV 零基下标。与选项洗牌的种子分开，分片、恢复时仍按原题下标取值 |
| 预算 | 常规入口沿用 `--max-tokens`，64K 入口为 65,536 减去实际输入长度。思考与最终回答共用预算 |

本机 vLLM 的推测解码不执行 min-p 过滤，推荐值 0 本身就关闭了这项过滤。采样结果可能随运行环境变化。固定种子用来追溯实验，不保证跨批次或不同设备逐 token 相同。原生 tokenizer 已离线核对 198 个单轮输入，切换 `preserve_thinking` 前后的 ID 全部相同。

**保存和评分。** 评测服务需启用 `--native-chat`。常规入口逐题写入 `records.jsonl`，64K 入口逐题写入分片目录的 `000.json` 等文件，合并后保留 `records.jsonl`。每条记录的 `response.reasoning` 保存模型返回的思考正文，兼容 `reasoning_content` 字段。`response.content` 和 `output` 保存最终回答，提取选项时只读取最终回答。`response.token_ids` 保存服务返回的生成 ID，`response.seed` 保存逐题种子。服务报告有思考用量却没有返回正文时，脚本报错并保留该响应。思考计数为零时允许直接回答。正常返回的 `length` 截断样本同样保存思考内容。请求为非流式，在收到响应前断开的请求没有可归档的正文。

**实验隔离。** 新采样使用新的输出目录。旧的 2K 贪心结果可作为 64K 的 `--reference`，参考的生成参数单独记录在 `reference_generation` 中。旧 64K 分片不能接续写入新采样结果。旧客户端保存在本机 `official-sampling-20261218/legacy/`，其散列与暂停时的分片清单一致。历史记录未返回的思考正文无法补回。新旧两轮同时改变采样和预算时，准确率变化不能单独归因于某一项。

**真机短测。** `runs/P27-sampling-smoke-00` 使用 64K 服务、TP4、MTP3 和两个合成问题。常规和 64K 入口分别生成 79 个 token，其中 5 个是思考。一次额外的 8 token 截断测试全部为思考，最终回答为空。三次均用原生 tokenizer 重新解码思考片段，与保存的正文逐字相同。没有重新生成 GPQA 题目。

## 五、复核方法

使用[评测脚本](../../work-tests/qwen4/gpqa_eval.py)对本机归档进行离线复算。以下命令无需设备，不会覆盖原目录。脚本会核对固定 CSV、题号、Record ID、题目和选项组成的提示散列、答案字母、停止原因、用量和每条记录的判分。合并时要求补跑指向原始记录散列，拒绝覆盖已返回的答案和截断记录、重复行、漏题及预算变化。

```bash
cd /root/workspace
PY=$PWD/.venv/bin/python
T=$PWD/work-tests/qwen4
Q=$PWD/data/qwen4-integration
B=$Q/benchmarks/gpqa-diamond
G=$B/results
CSV=$B/extracted/dataset/gpqa_diamond.csv
tmpdir=$(mktemp -d "$B/audit.XXXXXX")
"$PY" -B "$T/gpqa_eval.py" --dataset "$CSV" --output "$tmpdir/result" --merge \
    "$G/P25-gpqa-diamond-mtp3-04" \
    "$G/P25-gpqa-recovery-overflow-19173" \
    "$G/P25-gpqa-recovery-connection-19172"
cmp "$tmpdir/result/summary.json" "$G/P25-gpqa-diamond-high-2048/summary.json"
```

以下生成命令使用新的推荐采样设置。按[启动手册](构建验证与回退.md)检查卡、端口和加载库。建议用同一个 8K 以上的实例完成全部请求。脚本先通过本机服务的 `/tokenize` 检查每题的上下文余量。已实测 4K 入口会在生成前被拦截，16K 入口能为 198 题预留 8,192 个输出 token。通过容量检查只说明请求可以提交。

```bash
# 终端一，使用新运行名和空闲端口
W=$Q/wheels/61b3a477549db524b288ee88a8e1a987a648ac41
"$PY" -Bu "$T/profile_run.py" q4-gpqa-recheck-01 mtp3 serve \
    --devices 0,1,2,3 --wheel "$W" --native-chat --async-scheduling \
    --static-indices --tile-gather --batched-qsa --compact-sparse-draft \
    --sparse-capacity 8192 --port 19170

# 终端二，沿用上面的变量，在服务就绪后执行
"$PY" -Bu "$T/gpqa_eval.py" --dataset "$CSV" --output "$G/recheck-01" \
    --url http://127.0.0.1:19170 --seed 20261218 --sampling-seed 20261218 --max-tokens 2048
```

已完成的首轮保留原版客户端及原始记录。新版脚本增加请求前的容量校验、异常停止、恢复和独立复算。发生连接错误时保留已完成的行并中止，不输出全量成绩。可在核对服务配置后使用相同参数和新输出目录，追加 `--resume-from` 指向中断的目录，只补齐剩余行。恢复时核对客户端、数据、输入长度及已保存的请求身份。服务日志、配置及库清单仍需与原轮比对。出现设备断言、非有限值、异常连续感叹号、明显乱码或污染时优先隔离故障。
