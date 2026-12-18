# Qwen4-35B-A3B · GPQA Diamond 64K 周末运行手册

适用于本机 `/root/workspace` 的 TYD 环境。运行[周末启动器](../../work-tests/qwen4/gpqa_weekend.py)会使用 8 张卡，两组 TP4 各处理 99 题。无需激活虚拟环境、加载临时脚本或另开服务。命令中的 Python 路径固定为工作区的 CPython 3.10。

## 启动

```bash
cd /root/workspace
.venv/bin/python -B work-tests/qwen4/gpqa_weekend.py check &&
.venv/bin/python -B work-tests/qwen4/gpqa_weekend.py start
```

`check` 为只读预检。它检查 wheel、私有算子、引擎版本、数据和参考记录、待用卡及端口。`start` 创建后台 tmux 会话 `q4-gpqa`，启动后再次预检。看到会话已创建，只说明启动器已进入后台。先确认两组服务就绪、两个分片日志出现 `preflight 198` 和 `start`，再断开 SSH。机器重启、容器退出或 tmux 会话被杀会中止任务。

| 进程 | TYD 设备 | 仅本机监听 | CSV 下标 |
|---|---|---|---|
| shard0 | 0–3 | 127.0.0.1:19175 | 0、2、…、196 |
| shard1 | 4–7 | 127.0.0.1:19176 | 1、3、…、197 |

两套服务错开初始化，避免同时竞争本机 TCPStore 端口 13774。启动器逐组检查健康接口、模型名称、65,536 上下文及四个 worker 的实际加载库。运行中的服务应专用于本轮评测。不要另行并发启动相同 TP4 配置。每组内部一次只发送一道题，启动器在分片完成后停止对应服务。

## 查看进度和结果

```bash
cd /root/workspace
.venv/bin/python -B work-tests/qwen4/gpqa_weekend.py status
J=$PWD/data/qwen4-integration/benchmarks/gpqa-diamond/weekend-64k-official-01
tail -n 10 -F "$J/control.log" "$J/shard0.log" "$J/shard1.log"
```

按 Ctrl+C 退出 `tail` 不影响任务。`control.log` 列出每次启动对应的服务日志路径，位于 `data/qwen4-integration/runs/gpqa64-*/log`。模型加载或预填充阶段可看该日志。分片日志中的 `start` 记录时间戳、零基题号和本题输出预算，`completed` 记录题号、停止原因、生成量和耗时。每题返回后才写入 `shard0/000.json`、`shard1/001.json` 等文件。长题可持续几十分钟，此时服务日志的 `Avg generation throughput` 和 `Running` 有助于判断是否仍在生成。

以 `control.log` 的 `Complete` 和以下文件为完成依据。分片文件计数仅表示磁盘进度，合并阶段还要检查题目、协议、停止原因、用量、采样种子和请求 ID。

```bash
cd /root/workspace
J=$PWD/data/qwen4-integration/benchmarks/gpqa-diamond/weekend-64k-official-01
cat "$J/final/summary.json"
wc -l "$J/final/records.jsonl"
```

应有 198 条记录，`rows=198`、`errors=0`。查看 `correct`、`accuracy`、`wrong_choice`、`truncated_no_final`、`by_domain` 和 `generated_tokens`。`gained`、`lost` 是相对 2K 贪心基线的逐题变化。每题的 `response.reasoning` 和 `response.content` 分开保存，仅后者参与判分，`response.token_ids` 记录服务返回的生成 ID。非流式请求断开时无法恢复尚未返回的文字。

## 暂停、排障和续跑

```bash
cd /root/workspace
.venv/bin/python -B work-tests/qwen4/gpqa_weekend.py stop
.venv/bin/python -B work-tests/qwen4/gpqa_weekend.py status
```

`stop` 提交停止请求，等待状态变为 `session offline` 并用 `cltech_smi` 确认卡释放。之后重新执行启动命令，保持原目录、端口、脚本和参数。每次重启会建立新的服务日志目录，已落盘且校验通过的题跳过，未返回的题从头生成。已有最终结果时启动器拒绝覆盖。

服务或客户端异常退出、设备断言、缺失思考内容、版本不一致等故障会中断本轮。检查 `control.log`、`launch0.log`、`launch1.log`、分片和服务日志，排除故障后手动重新启动。发现损坏或异常的题目文件时保留原件用于诊断。启动器不会自动重置设备或改写既有题目。启动器和机器都没有设置两天的自动停止时间。

## 评测口径与耗时

采用本机已验证的 64K wheel `6304bff66fa1a30f60619714f9916ae7c22a6902`、`native/inject02`、BF16、MTP3、异步调度、解码图与原生聊天解析，关闭前缀缓存。模型在 `/data/models/Qwen4-35B-A3B`。使用[评测脚本](../../work-tests/qwen4/gpqa_context.py)的 high 档和[模型卡推荐的思考模式采样](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，温度 1.0，top-p 0.95，top-k 20，min-p 0，存在惩罚 0，重复惩罚 1。生成种子为 20261218 加 CSV 下标。每题输出上限为 65,536 减实际输入长度，包含思考和最终回答。

新轮使用 198 道题，不混入旧的 19 道贪心记录。`P25-gpqa-diamond-high-2048` 只用于验证输入和结果对照。官方 GPQA 86.9 的子集及协议未完全明确，不能据此直接判定对齐。详见[首轮结果与采样说明](Qwen4-35B-A3B官方Benchmark调研与GPQA首轮评测方案_2026-12-18.md)。

每组 99 题，48 小时对应每组平均每题约 29 分钟，实际还需扣除启动和收尾时间。旧贪心轮有单题耗时约 45 分钟。新采样策略下长题比例未知，无法保证两天内完成。
