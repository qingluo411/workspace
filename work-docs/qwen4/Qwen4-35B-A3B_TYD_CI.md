# Qwen4-35B-A3B 在 TYD 四卡上的 CI 准确率与性能监控

**交付给 CI 团队 · 2026-12-23 修订版 · 单实例 4 张 TYD · BF16 · V1 · TP4 / DP1 / PP1**

本文包含版本选择、数据校验、服务启动和回收、GPQA Diamond 评测、HTTP 性能测试、回归比较以及全部 CI 脚本。只需交付本 Markdown 文件。使用原始文件执行第 2 节的提取命令，无需个人工作区、旧评测结果、补丁或另一个测试仓库。运行还需要团队源码读取权限、匹配的 TYD 基础镜像、模型权重和 GPQA 数据，获取与校验方式见下文。

## 1. 监控对象与任务安排

**新基线选用 `team`，由同一轮构建生成完整 TYD 算子库、PyTorch 和内置 HC 的插件 wheel。** 首次接入先做稀疏算子检查和四卡冒烟，随后运行性能与 GPQA 基本检查。完整 198 题作为单独的长任务，独占同一组四卡。各档按顺序执行，不同时占卡。告警值与运行频率为建议。

| 任务 | 触发建议 | 固定工作量 | 成功依据 |
|---|---|---|---|
| HC 注册与分发 | 每次重建 PyTorch、插件或算子库 | 在新进程中导入插件并确认 3 个算子已注册，再执行设备用例 | 3 个 DLC 分发均存在，真机数值与隔离检查通过 |
| 服务冒烟 | 每次代码或镜像变化 | 4K、单请求、关闭 MTP | 模型名称与容量正确，4 个 worker 加载预期库，算术应答、退出、回收成功 |
| 性能 | 每夜及性能相关变更 | 3 档配置 × 并发 1、2、4，每档 96 个正式请求 | 9 份汇总、864 条正式请求、图重放及 MTP 计数可核验 |
| GPQA 基本检查 | 依赖或代码变更 | 三道短题及一条 2,827 token 的长提示 | 校验接口、输入模板、思考和回答字段，单列基本检查结果 |
| 全量准确率 | 周末、发布候选、关键算子变更 | GPQA Diamond 198 道，每实例一次 1 题，64K、MTP3 | 198 个唯一响应、0 请求错误、逐题记录及全量汇总 |
| 回归对比 | 每个正式任务完成后 | 对比同配置已批准基线 | 分开标记任务失败与指标告警，保留新旧版本和结果 |

### 1.1 代码选择

| 仓库 | 分支 | 首次接入锁定提交 |
|---|---|---|
| `ChipLTech/pytorch` | `main` 的固定提交 | `08ae21d5abc2862e24a8881c47bdaf693b001634` |
| `ChipLTech/vllm` | `main` 的固定提交 | `d9af2e9ffaf306ccaeaa501430009634eeb9ed96` |
| `ChipLTech/vllm-cl` | `qingluo_feat_qwen4_261221` | `2ca49db8` |
| `ChipLTech/DLC_Custom_Kernel` | `qingluo_feat_qwen4_261221` | `c0be3b439cab6bea5c91d605d03459825445411f` |

`prepare.sh` 包含 SSH 克隆地址。首次不设置 `TORCH_REV`、`PLUGIN_REV` 和 `KERNEL_REV`。之后可由 CI 传入已审核的完整提交号，或将相应变量设为 `tip` 取该分支本次拉取的 HEAD。实际提交写入 `build/revisions`。一次只升级一个变量便于归因。引擎保持固定。默认矩阵使用 TP4、BF16、V1 和传统 DLC 模式。EP4 只在第 5.4 节单独启用。

### 1.2 三种运行环境

| `LANE` | 实际加载内容 | 用途 |
|---|---|---|
| `team` | 从团队源码全量构建，插件 wheel 已内置 HC 注册代码，部署时不再携带模型专用独立绑定。优化档启用固定分界、混合提议和稀疏草稿压紧 | 四卡 CI 主路径。首次迁入先校验算子和库路径 |
| `system` | 镜像中的传统 DLC PyTorch 与配套系统库 | 仅用于普通图冒烟和 `perf --mode target` |
| `ref` | 镜像中的历史 PyTorch。普通图使用历史系统库，优化档通过 `REF_NATIVE` 挂载已验收的完整库 `libcustom_dlc_perf_lib.so` | 仅用于旧设备库兼容性对照。插件沿用内置 HC 版本，缺少旧制品时省略 |

### 1.3 兼容性和分发依据

`team` 固定的 PyTorch 在 `aten/src/ATen/native/dlc/FusedOps.cpp` 中按 KV 行数选择容量上限 67,584、204,800、262,144 或 1,048,576。TP4 打包注意力为 4 个查询头、宽度 512、TopK 2,176，使用 `custom_sparse_attention_kv_cache_nope_bf16_h4_topk2176` 及其容量变体，不依赖旧分发的 `_s16384`。旧镜像的绑定在 56 个查询行及以上可能请求缺失的旧名称。不要混搭旧 PyTorch 和团队新库。

构建时使用完整库生成的 `enabled_kernels.hpp` 配置 PyTorch。仅更换动态库会遗漏编译期注册声明。新构建写在本任务目录。插件在显式开启固定分界时核对 TP4、行主序、专家规格及实际加载路径。**算子库、PyTorch 和绑定均不使用 SHA-256 白名单。** 运行库指纹用于记录版本和防止断点续跑时混用构建。模型、数据集、提示与输入长度校验独立保留。

### 1.4 HC 随插件注册和部署

三个 HyperConnection 算子由 `vllm-cl/csrc/qwen4_hc.cpp` 注册。该文件与其他 C++ 源码一起编译进现有的 `vllm_cl_C` 扩展。**部署时使用插件 wheel 和配套的完整 TYD 算子库。移除旧独立绑定构建、挂载和环境变量，重启所有 worker。** 同一进程不能重复注册同名算子。

| 阶段 | 调用或产物 | 预期证据 |
|---|---|---|
| 设备内核 | `DLC_Custom_Kernel/dlc_kernels/vllm/qwen4_hc_{norm,mix,inject}.cpp` 编入 `libcustom_dlc_perf_lib.so` | `team` 检查三个 `custom_qwen4_hc_*` 名称及设备输出 |
| 注册 | 导入 `vllm_cl` 时加载 wheel 中的 `vllm_cl_C`，执行 `TORCH_LIBRARY(qwen4_hc, m)` 和 DLC 分发注册 | `verify_hc.py` 在同一进程核对导入前后、wheel 内的扩展及实际加载路径 |
| 调用 | `vllm_cl/qwen4/hyperconnection.py` 选择执行路径，`KernelDesc.launch` 调用内核 | `ci.py` 检查四个 worker 使用本次扩展且没有加载旧独立绑定，再按 PID 核对调用日志 |

| 接口 | 设备内核 | 本次优化档配置 |
|---|---|---|
| `torch.ops.qwen4_hc.norm` | `custom_qwen4_hc_norm` | 4 组 2,048 维 RMSNorm，1–1,024 行 |
| `torch.ops.qwen4_hc.mix` | `custom_qwen4_hc_mix` | `QWEN4_HC_MIX_LIMIT=1024` |
| `torch.ops.qwen4_hc.inject` | `custom_qwen4_hc_inject` | `QWEN4_HC_INJECT_LIMIT=256` |

导入插件即注册，是否调用由配置和输入决定。两个行数上限默认均为 0，任一为正时同时启用归一化。若只需归一化，保持两个上限为 0 并设置 `QWEN4_HC_NORM=1`。行数指单次调用的输入行数。非适用形状走分段计算。普通图对照关闭三个开关。

## 2. 从单文件生成可执行脚本

将本文保存为 `Qwen4-35B-A3B_TYD_CI.md`，在其所在目录执行。每次独立构建使用新目录。断点续跑直接回到原来的 `q4-ci`，跳过提取和构建。

```bash
set -euo pipefail
umask 077
python - Qwen4-35B-A3B_TYD_CI.md <<'PY'
from pathlib import Path
import sys, re
text = Path(sys.argv[1]).read_text(encoding="utf-8")
blocks = re.findall(r"^<!-- file: ([a-z_.]+) -->\n```(?:python|bash)\n(.*?)^```$", text, re.M|re.S)
names = {"prepare.sh","materials.py","ci.py","serve.py","chat_parser.py","gpqa.py","perf.py","compare.py","verify_sparse.py","verify_hc.py"}
if len(blocks)!=len(names) or {n for n,_ in blocks}!=names:
    raise SystemExit("Incomplete document or altered code fences")
folder = Path("q4-ci")
folder.mkdir()
for name, source in blocks:
    (folder/name).write_text(source, encoding="utf-8")
print("Extracted", len(blocks), "files")
PY
cd q4-ci
bash -n prepare.sh
python -m py_compile *.py
```

### 2.1 Runner 物料

- 使用已具备传统 DLC vLLM 构建和服务依赖的 Linux TYD 镜像。已测环境为 Python 3.10.12、DLC PyTorch 2.5.0（团队路径使用 `08ae21d5abc2`，历史环境版本文件曾报告 `7e97a4a4e130`）、Transformers 5.18.0、tiktoken 0.14.0、safetensors 0.8.0、numpy 1.26.4、requests 2.34.2、psutil 7.2.2。镜像应包含适配 DLC 的媒体依赖、C++ 工具链、Git、curl、CMake、Ninja、setuptools、setuptools-scm、wheel 和 pip。构建使用 `--no-deps`，避免替换已安装的 DLC PyTorch。
- 基础环境参照驱动 v26.3.7 / API 26、TYD RT ABI 4.0.0、DLCSynapse `0dd51cda8cd7`、DLC_CL `38c004e89828`、CLsim `59a6ea77d564`、DLC LLVM `5365a2947db6`。使用预构建镜像，不随每轮拉取其 main。保存镜像摘要和实际库散列。
- 模型使用 `Qwen/Qwen4-35B-A3B` 的含 MTP 后训练 BF16 权重，含 33 片 safetensors、原生 tokenizer 和编码代码。挂载受信任的只读快照。无缓存时可在联网备料机上用 `modelscope download --model Qwen/Qwen4-35B-A3B --local_dir "$MODEL"` 获取，再经 `materials.py` 核对 51 个运行文件的组合指纹。完整权重约 106 GiB。首次校验需顺序读完整个模型。服务将使用 `--trust-remote-code`，不要跳过来源审核。
- GPQA 由 Irving David Rein 等提供，原始发布包来自 `idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7`，CC BY 4.0。下载地址、作者公开的解压口令、ZIP 和 CSV 校验均在 `materials.py`。离线节点将原始 `dataset.zip` 预置在当前目录。不得把题库正文、逐题答案或思考正文上传到公开看板。

### 2.2 环境设置与构建

以下路径为 Runner 的挂载示例，按 CI 镜像修改。工作目录需可写，建议把构建产物和断点结果保存在同一持久卷。后续命令均在同一工作目录执行。新 shell 重新导出卡序和动态库路径。`LANE` 在构建时固定，修改环境变量不会改变已有构建。

```bash
set -euo pipefail
export MODEL=/models/Qwen4-35B-A3B
export CARDS=0,1,2,3
export LANE=team
export MAX_JOBS=32
export LLVM_PATH=/opt/dlc/LLVM
export SYSTEM_KERNEL_DIR=/usr/local/chipltech/synapse/lib
export LD_LIBRARY_PATH=/usr/local/chipltech/dlccl/lib:/usr/local/chipltech/simulator/lib:/usr/local/chipltech/synapse/lib:/usr/local/chipltech/kernel:/usr/local/chipltech/bluejay/build
# 仅做基础冒烟和普通图检查时，可在构建前改为 export LANE=system
# 需要历史对照时可改成 export LANE=ref REF_NATIVE=/artifacts/inject02
python - <<'PY'
import torch, transformers, requests, psutil, numpy, sys
print(sys.version, torch.__version__, torch.version.git_version, transformers.__version__)
assert hasattr(torch, "dlc") and hasattr(torch, "dlc_vllm_kpool_select_topk")
assert hasattr(torch, "dlc_sparse_attention_kv_cache")
PY
bash prepare.sh 2>&1 | tee prepare.log
cat build/revisions build/wheels.sha256
```

`team` 的构建顺序为完整算子库 → 配套头文件与 PyTorch → 含内置 HC 注册的引擎插件 wheel。构建结束自动在新的 Python 进程运行 `verify_hc.py`。将 `build/hc-registration.json` 与构建记录共同归档。只想复查注册时，在 `q4-ci` 下运行下面的命令，无需占用设备。

```bash
(
  set -eu
  export PYTHONPATH="$PWD/pytorch:$PWD/build/site"
  export CUSTOM_KERNEL_PATH="$PWD/build/kernels/dlc_src"
  export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$PWD/pytorch/torch/lib:$LD_LIBRARY_PATH"
  python -B verify_hc.py
)
```

预期 `before` 为空，`after` 中 `qwen4_hc::norm`、`qwen4_hc::mix`、`qwen4_hc::inject` 均为 `true`，`extension` 指向 `build/site/vllm_cl/vllm_cl_C*.so`。该测试只确认注册和导出清单。数值正确性由第 3.1 节的设备测试验证，实际服务调用由第 3.2 节核对。

在专用四卡 Runner 执行 `cltech_smi`、`ss -ltn`，确认目标卡空闲、HTTP 端口及通信初始化端口 13774 无冲突。禁止在同一节点同时启动两套任务。每次构建导出 `build/revisions`、`build/wheels.sha256`、`build/model.json`、`build/lane`、`prepare.log` 和 CI 镜像摘要。

## 3. 启动服务和运行任务

**推荐 CI 直接执行第 3.1、4.1、5 节的命令。** 每个命令自动启动独立服务、探测就绪、执行测试、清理进程并输出 JSON。任务独占回环地址，禁止混入其他流量。默认端口 19175，参数 `--port` 可修改。`--dry-run` 只生成启动计划。

### 3.1 首次冒烟

使用 team 时先在空闲单卡检查 PyTorch 分发和算子功能。运行下列脚本前先确认卡组空闲，`CARDS` 的首张卡会用于单算子复测。构建和下列验证都必须在仓库父目录 `q4-ci` 下执行。

```bash
(
 set -euo pipefail
 if [[ $(cat build/lane) == team ]]; then
   export PYTHONPATH="$PWD/pytorch:$PWD/build/site"
   export CUSTOM_KERNEL_PATH="$PWD/build/kernels/dlc_src"
   export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$PWD/pytorch/torch/lib:$LD_LIBRARY_PATH"
   export DLC_VISIBLE_DEVICES="${CARDS%%,*}" DLC_SYN_USE_SIM=0 DLC_SKIP_VERSION_CHECK=0 DLC_TPU_VERSION=2
   export OMP_NUM_THREADS=4
   DLC_SYN_VERBOSE=3 python verify_sparse.py >build/sparse.log 2>&1
   grep -E '^Sparse OK|^Masked padding OK' build/sparse.log
   python DLC_Custom_Kernel/tools/qwen4/check_hc.py build --mix --inject
   python DLC_Custom_Kernel/tools/qwen4/check_fixed_moe.py "$CUSTOM_KERNEL_PATH/libcustom_dlc_perf_lib.so" build/moe.json --rows 256 --fixed
 fi
)
```

确认稀疏调用、填充隔离、四路 HC、专家扰动均通过后，进行服务检查。

```bash
set -euo pipefail
mkdir -p results
cltech_smi > results/devices-before.txt
python ci.py smoke results/smoke --dry-run > results/smoke-plan.json
python ci.py smoke results/smoke
cat results/smoke/summary.json
cltech_smi > results/devices-after.txt
```

服务检查 `/health`、`/v1/models`、四个 worker 的动态库路径与插件扩展、一次文本问答及退出状态。默认启动超时 20 分钟。CI 取消时先向 `ci.py` 发送 SIGTERM，并给排空和清理预留至少 180 秒。保留 CI 容器或作业级超时兜底，退出后复核显存和端口。不要在共享机器按进程名批量终止或重置设备。

### 3.2 如何确认四个 worker 使用了 HC

`ci.py` 先从 worker 映射中核对实际库路径，再在服务退出后按进程号检查 `Qwen4 HC norm active`、`mix active`、`inject active` 和固定分界日志，把结果写入 `summary.json` 的 `hc` 字段。保留服务的 worker PID 日志前缀，缺少证据时检查原始日志。

| 作业 | 预期 HC 执行 | 判定依据 |
|---|---|---|
| `smoke`、`perf --mode target` | 关闭 | 已注册，四个 worker 无 HC 调用记录 |
| `perf --mode fast`、`perf --mode mtp1/mtp2/mtp3`、`gpqa-basic`、`gpqa` | 开启 | 四个 PID 均加载本次插件扩展且记录三项 HC 与固定分界入口 |

这些日志证明对应实现已被调用，实际解码图是否重放需另查第 5 节的重放证据。2026-12-22 的普通图冒烟和 GPQA 基本检查均已按新规则验证。二进制交付方式变更后，性能基线应在新组合上复测并单独批准。

### 3.3 仅启动服务供人工联调

此模式占用前台终端，不运行监控客户端。下列命令任选一条，结束时先排空请求并按 Ctrl+C。切换配置须重启。不要把自动测试命令指向已占用的端口。

```bash
python ci.py gpqa results/manual --serve-only
# 或运行性能服务
# python ci.py perf results/manual --mode mtp3 --c 1 --serve-only
```

在另一终端验证接口。就绪后应返回 `Qwen4-35B-A3B`，GPQA 服务总长为 65,536，性能服务为 4,096。

```bash
curl -fsS http://127.0.0.1:19175/health
curl -fsS http://127.0.0.1:19175/v1/models
curl -fsS http://127.0.0.1:19175/metrics | grep 'spec_decode_num_' || true
```

## 4. GPQA Diamond 质量检查

### 4.1 默认基本检查

```bash
python -u ci.py gpqa-basic results/gpqa-basic --port 19179
cat results/gpqa-basic/summary.json
```

按原 CSV 从 1 计数，物理 142、化学 40、生物 157 各取一题，按历史生成较短的样本选择，每题最多生成 2,048 个 token。第 128 题使用 2,827 token 输入，最多生成 32 个 token，仅检查长输入跨越稀疏预填充边界。沿用 64K 服务、相同采样和原始索引种子。检查 `scope=basic`、`scored=3`、`requests=4`、`prefill_2827=true` 以及逐题答案，单列选错和截断。基本检查不能估算全量准确率，禁止与完整基线直接比较。

本次团队组合的四个请求均正常返回。计分题自然停止，长题按指定上限结束。基本检查的退出码反映任务执行状态，CI 应另读取 `correct`、`valid_answers` 和 `truncated` 做质量告警。

| 原题号 | 学科 | 输入 token | 生成 token | 本次判定 |
|---:|---|---:|---:|---|
| 142 | 物理 | 193 | 240 | 正确 |
| 40 | 化学 | 215 | 435 | 正确 |
| 157 | 生物 | 248 | 373 | 正确 |
| 128 | 生物 | 2,827 | 32 | 通过长提示预填充检查，未计分 |

#### 可选的异步与长文图验证

使用团队插件 `0e7c13935cf8a5dd4a47e0e02d4af67bc6d1dcd8` 或含该改动的后续版本。`--async-input-readback` 及 `--sparse-buckets` 仅在 `team` 的 `gpqa-basic` 生效，常规监控保持关闭。异步模式可选的通用框架组仅限 `layout`、`sparse`、`routing`，同步 MTP 专用组不能用于此处。异步输入合并回读需要四个 worker 都打出命中记录。指定额外容量时仍保留最大的 65,536 桶。额外图会增加捕获耗时和常驻内存，实际选择以服务日志的 `Qwen4 sparse graph replay` 和 `bucket` 为准。2,827 输入只验证首个稀疏桶，不能证明其他桶的重放或长文吞吐。

```bash
python ci.py gpqa-basic results/async-graph --async-input-readback --sparse-buckets 4096,16384 --framework layout --framework sparse --framework routing --dry-run
python ci.py gpqa-basic results/async-graph --async-input-readback --sparse-buckets 4096,16384 --framework layout --framework sparse --framework routing
```

### 4.2 仅按需执行全量评测

在 `team` 或已备齐历史库的 `ref` 环境下运行，首次运行使用空目录。历史样本逐题耗时合计约 28.33 小时，来自两套独立四卡服务的合并结果。本方案在一套四卡服务上串行执行，建议初次预留 48–72 小时并允许续跑。按实际产能调整超时。

```bash
set -euo pipefail
python ci.py gpqa results/gpqa --dry-run > gpqa-plan.json
python -u ci.py gpqa results/gpqa 2>&1 | tee -a gpqa-client.log
cat results/gpqa/summary.json
```

- **服务**　最大总长度 65,536，分块预算 512，配置 4 个槽位，客户端始终只有一个请求在途。开启 MTP3、异步调度、解码图、原生聊天解析，关闭前缀缓存。调用 `/tokenize` 预检全部 198 条提示，核对输入长度向量与历史指纹。每题最大生成数为 65,536 减实际输入长度，思考和最终回答共享预算。
- **试题**　保持 CSV 行序。索引 i 从 0 开始，先放正确答案及 3 个干扰项，再用 Python `Random(20261218+i)` 洗牌位置。重复干扰项保留。使用英文单轮、零样例、闭卷提示，完整文本内嵌于 `gpqa.py`。
- **采样**　`temperature=1.0`、`top_p=0.95`、`top_k=20`、`min_p=0`、`presence_penalty=0`、`repetition_penalty=1`。模板设 `reasoning_effort=high`、`preserve_thinking=true`。请求设 `include_reasoning=true`、`return_token_ids=true`，生成种子为 20261218+i。
- **判分**　只在最终正文中按内嵌正则提取最后一个 FINAL 选项。无有效选项按错误计，截断不从分母剔除。遇到 `length` 必须核对总 token 恰为 65,536。思考字段只存档，不计分。准确率是 `correct/198`，JSON 采用 0–1 小数。
- **续跑**　每题校验通过后原子写入 `000.json` 至 `197.json`。同一构建和工作目录重跑原命令会比对 manifest、加载库、题目、种子、预算和判分，跳过合格记录。未返回的请求从题首重跑。缺题、重复响应、提前截断、协议错误、HTTP 错误均不给出有效汇总。已完成目录禁止覆盖。更换版本、路径、卡序或端口请另开目录。

**历史质量参照**　172/198，准确率 **86.87%**，95% Wilson 区间 81.46%–90.88%，190 份有效答案、18 题选错、8 题到上限未给出答案、0 请求错误。生成 2,037,405 个 token，其中思考 1,973,707 个。官方公开 GPQA 为 86.9，完整协议尚未确认。CI 使用固定的内部协议，单题变化约为 0.505 个百分点。采样有波动，单次下降先复核。

## 5. 性能 benchmark

性能采用独立的 HTTP SSE 客户端，复现历史固定输入和计时方法。`target` 为普通解码图，`fast` 为融合配置且关闭 MTP，`mtp3` 在同一融合配置上开启三步推测。单独判断推测收益时比较 `mtp3` 与 `fast`。`team` 与 `ref` 的优化路径不同，须分别建基线。

```bash
set -euo pipefail
# 单档诊断。诊断和全矩阵不要写入同一目录
python ci.py perf results/check-c4 --mode mtp3 --c 4 --port 19180 --dry-run
# 正式矩阵。每个单元均启动并停止独立服务
port=19200
for c in 1 2 4; do
    for mode in target fast mtp3; do
        port=$((port+1))
        python -u ci.py perf "results/$mode-c$c" --mode "$mode" --c "$c" --port "$port"
    done
done
python - <<'PY'
from pathlib import Path
import json
for c in (1,2,4):
    cells = [json.loads(Path(f"results/{m}-c{c}/summary.json").read_text())
             for m in ("target","fast","mtp3")]
    assert all(r["requests"]==96 and r["output_tokens"]==12288 for r in cells)
    t,f,s = [r["median_round_tok_s"] for r in cells]
    print(f"c={c} target={t:.3f} fast={f:.3f} mtp3={s:.3f} MTP delta={(s/f-1):+.2%}")
PY
```

- 4,096 总长，512 预填充预算，BF16，同步，关闭前缀缓存，`FULL_DECODE_ONLY`。普通图捕获 1/2/3/4 行，MTP3 捕获 4/8/12/16 行。历史并发 1、2 的优化档启用 `QWEN4_RESUME_PROMPT`，并发 4 关闭。必须看到对应满批的目标图重放，MTP3 还需有提议图重放和正的草稿计数。
- 使用 `/v1/completions` 和脚本内的 128 个固定 token ID，温度 0，忽略 EOS，严格生成 128 个 token。每批 c 个请求通过线程屏障一起发出，收齐整批后再发下一批。每档暖机 5 批，随后 3 轮每轮 32 条请求。每条检查 `[DONE]`、实际 ID 数和 usage。
- 每轮吞吐为 4,096 个实际输出 token 除以该轮最晚结束与最早开始之间的墙钟秒数，包含预填充和批间空隙。报告三轮中位数。TTFT 为请求发出到第一个 token ID 到达，TPOT 为首末 ID 时间差除以 127，E2E 包含结束事件。延迟分位数在每档 96 条正式请求上计算，同一 SSE 事件内的 ID 按同时到达计。MTP 接受率取预热后与正式结束时 `/metrics` 计数器之差，按已接受草稿数除以提出草稿数计算。

### 5.1 迁移前团队主线四卡实测

2026-12-21 使用插件 `4b9c98bd93b1`、算子仓库 `c0be3b439cab` 运行全部 9 档，共 864 条正式请求和 110,592 个输出 token。各格分别列出吞吐中位数（token/s）、首字 P95（ms）、TPOT P50（ms）。最后一列是同并发 mtp3 相对 fast 的变化。12 月 22 日将注册并入插件后未重跑九档，以下数据仅作迁移前参照。

| 并发 | target | fast | mtp3 | 吞吐变化 / 首字变化 |
|---:|---|---|---|---|
| 1 | 19.387 / 302.683 / 49.621 | 21.958 / 291.928 / 43.607 | 30.016 / 309.385 / 31.154 | +36.70% / +5.98% |
| 2 | 32.487 / 642.896 / 58.140 | 37.188 / 619.207 / 50.492 | 41.087 / 654.649 / 42.521 | +10.48% / +5.72% |
| 4 | 50.168 / 1085.277 / 71.912 | 57.416 / 966.433 / 62.666 | 52.416 / 993.480 / 68.825 | −8.71% / +2.80% |

MTP3 草稿接受率分别为 46.30%、46.11%、41.78%。单、双并发吞吐优先选 mtp3，首字延迟优先选 fast。四并发选 fast。CI 应将同档历史变化与切换解码方法的收益分开统计。

### 5.2 P25 历史短请求基线

每格依次为 **总输出 token/s、TTFT P95 毫秒、TPOT P50 毫秒**。以下数值只适用于该 128/128 测试，不能推算 64K 长文本的速度。

| 并发 | target | fast | mtp3 | MTP3 相对 fast |
|---:|---|---|---|---:|
| 1 | 19.065 / 347.791 / 50.146 | 21.244 / 346.816 / 44.728 | 28.778 / 353.446 / 32.268 | +35.46% |
| 2 | 32.069 / 717.100 / 59.142 | 36.019 / 690.608 / 52.691 | 39.554 / 734.082 / 44.155 | +9.81% |
| 4 | 49.626 / 1181.859 / 72.053 | 55.350 / 1121.164 / 64.616 | 50.478 / 1096.582 / 71.054 | −8.80% |

MTP3 历史接受率依次为 46.30%、46.11%、42.01%。P25 仅供趋势参考，当前选型依据见第 5.1 节。

### 5.3 可选的推测深度与候选算子对比

夜间 9 档矩阵和第 1.1 节的首个基线保持不变。额外测 `--mode mtp1` 或 `--mode mtp2` 时，脚本按实际深度捕获 `B × (深度 + 1)` 行，检查目标图与提议图、四个 worker 的 HC 和固定 MoE、草稿计数及服务退出。新脚本与旧脚本的指纹不同，配对时用同一版脚本重跑两边。

当前框架优化基线为插件 `qingluo_feat_qwen4_261221@2ca49db8`。该提交包含第三批 reference 路径复用优化，包括稳定 block table staging、proposal upper-bound 私有缓冲、同步 metadata 提交缓存、SparseReplay compact staging、异步和 MTP host snapshot 复用、延迟 QSA key scratch、QSA packed key 分片写入及 greedy 临时量削减。动态 query offsets、upper bounds、返回的 draft token IDs 和跨请求 snapshot 仍保持独立刷新与所有权。

框架实验需用包含 `fusion_dispatch.py`、`readback.py` 和相应开关的插件重新构建。使用 `PLUGIN_REV=tip` 获取团队分支，并保存 `build/revisions` 中的实际版本，复测时固定同一提交。基础配置下 `QWEN4_FUSION_MODE=reference`，已验收 HC 等保持启用。`ci.py` 启动前会清理 shell 里的 `QWEN4_*`，请用下面的参数传入。每档实验新建目录。

```bash
# A 与 B 只改变卷积权重预整理。C 与 D 只改变同步贪心回读
python ci.py perf results/fast-a --mode fast --c 4
python ci.py perf results/fast-b --mode fast --c 4 --prepack-ple-conv
python ci.py perf results/mtp2-c --mode mtp2 --c 4
python ci.py perf results/mtp2-d --mode mtp2 --c 4 --single-readback
python compare.py results/fast-a results/fast-b
python compare.py results/mtp2-c results/mtp2-d
# 下列命令仅在对应算子交付后使用。先诊断四个 worker 是否全部命中
python ci.py perf results/lookup-check --mode fast --c 4 --fuse ple_packed_lookup --trace-fusion
# 诊断通过后关闭 trace 做同版本独立计时
python ci.py perf results/lookup-ref --mode fast --c 4
python ci.py perf results/lookup-on --mode fast --c 4 --fuse ple_packed_lookup
python compare.py results/lookup-ref results/lookup-on
```

`--fuse` 每次强制一项，候选值见本文 `ci.py` 参数列表。命中时缺少符号或 kernel 抛错会直接失败。诊断档还要求四个 PID 均打印对应的成功标记。固定 128 输入、128 输出无法触发长文稀疏注意力等入口，未命中的实验不作为算子验收或加速证据。更换配置需重启服务和重新捕图。查看 `manifest.json` 中的 `flags` 确认只有预期变量不同。单次回读仅用于同步非 padded、非 align 的贪心验证。GPQA 和普通夜间矩阵不自动开启这些实验。

### 5.4 框架候选集中对照

复现 2026-12-23 框架候选时，先在新的构建目录设置 `export PLUGIN_REV=3e91e0276752918b077a3dbd5e6dfa248345bc88`，按第 2 节构建团队包，再使用 `--framework`。首次接入的固定版本没有这些开关。默认夜间和 GPQA 参数不变。先以 `--dry-run` 查看 `flags`、`args` 和 `revisions`。同包基准关闭实验组，候选按负载组合启用。默认路径本身有更新时，还要以原插件的相同参数作父提交对照。

| 可重复传入的组名 | 应用范围 |
|---|---|
| `layout` | PLE 和 GDN 卷积权重预整理、PLE 历史批量提交、稠密 QSA 仅投影索引 K、同一步复用 RoPE、图内整理延后提交的压缩键输入 |
| `mtp` | 同步 MTP1–3，单次采样回读、接受数复用、同步借用采样结果、连续前缀切片、GDN 整表视图与草稿图直接传参 |
| `sparse` | 增量压缩键、复用稀疏图计算出的键、按真实页表内容更新偏移。固定短负载只验证配置，需要长输入才能验证收益 |
| `routing` | TP4 同编号专家跳过恒等映射，保持固定双核分界 |
| `ep4` | 仅用于 `fast`，可叠加通用 `layout`、`sparse`。注意力仍 TP4，每卡 64 个专家，关闭固定 MoE，检查四个 worker 的专家范围 |
| `target-argmax`、`draft-argmax`、`gdn-2d` | 分别试验目标或草稿的分片词表选取、普通解码 QKV 二维连续化。`draft-argmax` 需 MTP，`gdn-2d` 仅用于 fast |
| `gdn-ba` | GDN 的 B/A 投影在满足连续、非复制和多行条件时一起转置。与 `gdn-2d` 独立 |
| `sync-meta` | 同步 TP4 fast 或 MTP 短批，使用调度器修正后的 CPU 长度和展开后的页表。检查四个 worker 的 `Qwen4 sync metadata active` 与 `host slots True` |
| `gdn-verify` | MTP 验证的小批量 QKV 布局和同组卷积页号复用。并发大于 1 时，检查四个 worker 的 `Qwen4 shared GDN convolution pages` |
| `direct-proposal` | 同步非 padded 的 MTP 草稿压紧直写。须同时启用 `mtp`，检查四个 worker 的 `Qwen4 direct proposal metadata active` |

```bash
python ci.py perf results/before --mode mtp2 --c 4
python ci.py perf results/after --mode mtp2 --c 4 --framework layout --framework mtp --framework routing
python compare.py results/before results/after
python ci.py perf results/tp4-combo --mode fast --c 4 --framework layout --framework sparse --framework routing
python ci.py perf results/ep4-combo --mode fast --c 4 --framework layout --framework sparse --framework ep4
# 可选的 EP4 真实题目检查。采用同步普通解码，独立留档，不并入异步 MTP3 基线
python ci.py gpqa-basic results/ep4-basic --mode fast --framework layout --framework sparse --framework ep4
```

EP4 在四卡上已核对 40 层的映射、空专家与最终归约。选择并行策略时要在两组都开启相同的 `layout` 和 `sparse`，TP4 才可以加 `routing`。跨 EP4 与固定 TP4 的比较会触发 `compare.py` 的固定分界检查，应分别保留两侧 `summary.json` 和原始日志。切换回 TP4 时去掉 `--framework ep4` 并重启。框架组和新融合算子强制验证分开执行。运行配置写入清单，仅证明请求了相应路径，实际命中以日志或单独的 profiler 为准。

### 5.5 四卡候选观测值

2026-12-23 在插件 `3e91e027` 使用 `team`、合成 128 输入与 128 输出、C4、正式三轮各 32 请求。正式预热前额外做过边界请求，以下数据供有相同开关的实验定位使用。夜间九档仍使用各自批准的基线。

| 模式 | `--framework` 组合 | 吞吐中位数 token/s | TTFT P95 毫秒 | TPOT P50 毫秒 |
|---|---|---:|---:|---:|
| TP4 fast | layout、sparse、routing | 63.159 | 931.207 | 56.552 |
| TP4 mtp2 | layout、sparse、routing、mtp | 61.596 | 950.872 | 57.780 |
| EP4 fast | ep4 | 59.001 | 922.966 | 61.076 |
| EP4 fast | layout、sparse、ep4 | 64.679 | 888.122 | 55.372 |

优化组合下 EP4 比 TP4 吞吐高 2.41%。24 个正式批次的输出集合均随并行方式变化，EP4 合成重复提示出现连续数字。两套独立基本检查均为三题全对、长提示通过，分别为 `0e7c1393` 的异步 TP4 MTP3 组合和 `3e91e027` 的同步 EP4 fast 组合。不得把这两组当成同一配置做全量正确率比较。默认仍为 TP4。

### 5.6 同步 MTP2 第二批对照

配置选型不设最低收益百分比。在功能、状态隔离和任务质量无退化的前提下，可复现的小幅收益也按负载采用。吞吐与首字延迟方向不一致时，按目标负载说明取舍。第 6 节的 5% 仅用于同配置退化告警。

复现这一批时先设置 `export PLUGIN_REV=cd7e8d178ccfb24c66faf892d0593dc301fd98be`，按第 2 节在新目录构建。第 5.4 节表末三组是这一版新增的可选实验。保持同一构建、TP4 和 `reference`，依次执行以下命令。

```bash
python ci.py perf results/mtp2-reference --mode mtp2 --c 4 --framework layout --framework sparse --framework routing --framework mtp
python ci.py perf results/mtp2-direct --mode mtp2 --c 4 --framework layout --framework sparse --framework routing --framework mtp --framework sync-meta --framework gdn-verify --framework direct-proposal
python compare.py results/mtp2-reference results/mtp2-direct
```

上述命令用于同包开关对照。2026-12-23 的历史数据为跨提交对照，基线为 `0e7c13935cf8a5dd4a47e0e02d4af67bc6d1dcd8`，候选为 `cd7e8d17`。两版均在正式预热前额外执行过短批、稀疏边界和槽位复用探针。C4、128 输入和 128 输出、每档 96 条正式请求，吞吐中位数从 61.573 增至 63.659 token/s，TPOT P50 从 57.916 降至 55.801 ms，TTFT P95 从 953.869 降至 948.060 ms。接受数为 6,558/11,360 和 6,591/11,296。同步 TP4 MTP2 短文本档采用上面的 `mtp2-direct` 组合，`mtp2-reference` 保留作对照。常规夜间同档回归基准独立维护。

对照时保留每批输入次序和服务日志。重复合成提示可出现连续数字，历史两版都曾连续输出 108 个 ID 15。遇此情况应结合相同入批方式、不同提示及质量样本复核。出现连续异常感叹号、非有限值、设备断言或状态串扰，立即停止该档并排查。

## 6. 结果采集、告警与排障

首次在新环境完成全矩阵后，人工检查版本、卡序、能力开关、输入协议和服务回收情况，将批准的 `results` 快照复制到只读制品区，后续挂载为 `BASELINE`。建议比较时固定机器型号、固件、镜像、运行库、输入和调度，仅改变待测版本。脚本校验配置和客户端指纹，版本、镜像及硬件变动需要 CI 看板额外分组。

```bash
export BASELINE=/ci-artifacts/qwen4/approved/team
# 以下质量比较仅适用于完整 198 题，基本检查请直接读对应 summary.json
python compare.py "$BASELINE/gpqa" results/gpqa
# 性能比较按档分别执行，建议每档作为单独的 CI 比较步骤
python compare.py "$BASELINE/mtp3-c4" results/mtp3-c4
```

| 状态 | 处理办法 |
|---|---|
| `ci.py` 退出 0 且产生 `summary.json` | 完整运行，允许纳入同环境趋势。`worker_grace_warning=true` 时单列退出告警，检查日志、端口和占用 |
| `ci.py` 非零、进程超时、缺最终汇总 | 基础设施或测试失败，保留原始数据，不记为 0 分或 0 吞吐 |
| `compare.py` 退出 0 | 指标未触发本节建议告警 |
| `compare.py` 退出 2 | 同环境正确题数减少或无答案截断增加，或吞吐下降超过 5%、TTFT P95 或 TPOT P50 上升超过 5%。建议复测并打开逐题或逐轮差异 |
| 比较时异常、版本条件不符 | 标为不可比，排查输入或重新批准独立基线 |
| NaN、Inf、异常连续感叹号、设备断言、越界、跨请求污染 | 立即停用相关配置，隔离日志并排查。脚本只能检测可见输出和部分日志特征，CI 还应接入设备监控 |

**产物清单**　每个任务保存 `manifest.json`（实际命令、环境开关、模型和构建指纹）、`workers.json`、`server-*.log` 及 `summary.json`。准确率另存 `input_lengths.json`、逐题 JSON 和 `records.jsonl`，含思考正文、最终回答、输出 ID、种子、请求 ID、停止原因和评分。性能另存 `workload.json`、含预热记录的 `sse.jsonl`，汇总包含三轮吞吐、延迟和推测计数。只在受限存储保留原始输出及日志，公开看板仅使用汇总值。显存峰值由 CI 设备采集器按卡每秒采样，任务前后快照不能代替峰值。

**HC 排障**　如果出现 `undefined symbol` 或 `libtorch_dlc.so` 找不到，检查 `PYTHONPATH`、`LD_LIBRARY_PATH` 和构建插件时使用的 torch，使用同一套库重新构建插件 wheel。注册成功但报 `unknown kernel name` 时核查 `CUSTOM_KERNEL_PATH`、完整库的导出清单和实际 worker 映射。优化档缺少 `active` 记录时，查看插件扩展路径、行数上限、输入布局和日志前缀。可重启 `target` 对照隔离问题。不要在存活进程中热换绑定或底层库。

**排障顺序**　先确认读取的是哪套 `build/site` 和库，再查端口、显存、模型与数据指纹。缺思考字段或模板长度漂移时核对原生解析器和 tokenizer。性能数据无效时查图重放、前缀和异步是否误开、是否混入其他请求。若服务异常结束，检查本任务的 PID 和后代，避免误停同机其他服务。不要为跳过检查而修改散列、降低题数或更改采样。

### 6.1 本版交接验证范围

12 月 22 日内置版通过 344 项 CPU 回归、14 种行数的单卡 HC 检查、四卡普通图冒烟和 GPQA 基本检查。四条样本的输出 ID、思考正文、最终回答和停止原因与迁移前一致。12 月 21 日验证了设备稀疏分发、KPool、GDN、专家扰动、拒绝尾部隔离、4K 及 64K 文本检索。第 5.2 节保留旧包性能作为历史参照。主线 GPQA 仅做基本检查，三道短题均答对，长提示按预期返回 32 个 token。172/198 仅属于原 64K 全量验收配置。

## 7. 可执行脚本全文

本文可提取 10 个文件，包括构建、插件内置 HC 注册检查、稀疏验证、服务、评测和比较脚本。HC 及固定分界的设备测试随上表算子仓库一同检出。

### 7.1 `prepare.sh`

<!-- file: prepare.sh -->
```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
: "${MODEL:?point MODEL at the trusted Qwen4 checkpoint}"
: "${LANE:=team}"
case "$LANE" in team|system|ref) ;; *) exit 2;; esac
export LANE
mkdir build
BR=qingluo_feat_qwen4_261221
checkout() {
    local repo=$1 branch=$2 rev=$3
    git clone --single-branch --branch "$branch" "git@github.com:ChipLTech/$repo.git" "$repo"
    if [[ "$rev" != tip ]]; then
        git -C "$repo" checkout --detach "$rev"
        test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
    fi
    printf '%s %s\n' "$repo" "$(git -C "$repo" rev-parse HEAD)" >>build/revisions
}
checkout vllm main d9af2e9ffaf306ccaeaa501430009634eeb9ed96
checkout vllm-cl "$BR" "${PLUGIN_REV:-2ca49db8}"
checkout DLC_Custom_Kernel "$BR" "${KERNEL_REV:-c0be3b439cab6bea5c91d605d03459825445411f}"
unset PYTHONPATH LD_PRELOAD DLC_KERNEL_MAKE_FILTER DLC_KERNEL_FILTER
export DLC_TPU_VERSION=2 MAX_JOBS=${MAX_JOBS:-8}
out="$PWD/build"
mkdir "$out/wheels"
if [[ "$LANE" == team ]]; then
    : "${LLVM_PATH:?set LLVM_PATH to the DLC LLVM tree}"
    export LLVM_PATH
    cmake -S DLC_Custom_Kernel -B "$out/kernels" -G Ninja \
      -DBUILD_TARGET=LIB -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$out/prefix"
    ninja -C "$out/kernels" -j "$MAX_JOBS" custom_dlc_perf_lib
    checkout pytorch main "${TORCH_REV:-08ae21d5abc2862e24a8881c47bdaf693b001634}"
    git -C pytorch submodule sync --recursive
    git -C pytorch submodule update --init --recursive --jobs 8
    # Stage matching dispatch declarations without modifying the shared runtime.
    mkdir -p "$out/synapse/include"
    cp -as /usr/local/chipltech/synapse/include/. "$out/synapse/include/"
    rm -f "$out/synapse/include/enabled_kernels.hpp"
    cp "$out/kernels/dlc_src/enabled_kernels.hpp" "$out/synapse/include/"
    ( cd pytorch
      export PYTORCH_BUILD_VERSION=2.5.0 PYTORCH_BUILD_NUMBER=0
      export USE_CUDA=0 USE_DLC=1 BUILD_TEST=0 DEBUG=0
      python setup.py build_ext --cmake-only
      cmake -S . -B build -DDLCSYN_INCLUDE_DIR="$out/synapse/include"
      python setup.py build_ext --inplace )
    export PYTHONPATH="$PWD/pytorch"
    export CUSTOM_KERNEL_PATH="$out/kernels/dlc_src"
    export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$PWD/pytorch/torch/lib:$LD_LIBRARY_PATH"
    python -c 'import torch; print(torch.__file__, torch.version.git_version)'
    test -s "$out/kernels/dlc_src/libcustom_dlc_perf_lib.so"
fi
( cd vllm
  VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.1rc0+dlc VLLM_SKIP_VERSION_SUFFIX=1 \
    python setup.py bdist_wheel --dist-dir "$out/wheels" )
( cd vllm-cl
  export SETUPTOOLS_SCM_PRETEND_VERSION="0.30.1rc0+dlc.qwen4.$(git rev-parse --short HEAD)"
  VLLM_DLC_MODE=legacy CMAKE_BUILD_TYPE=Release COMPILE_CUSTOM_KERNELS=1 \
    python setup.py bdist_wheel --dist-dir "$out/wheels" )
python -m pip install --no-index --no-deps --target "$out/site" "$out"/wheels/*.whl
sha256sum build/wheels/*.whl >build/wheels.sha256
printf '%s\n' "$LANE" >build/lane
export PYTHONPATH="$out/site${PYTHONPATH:+:$PYTHONPATH}"
python -B verify_hc.py
python materials.py
```

### 7.2 `materials.py`

<!-- file: materials.py -->
```python
"""Prepare and check the public GPQA distribution and trusted checkpoint."""
import hashlib, json, os, subprocess, zipfile
from pathlib import Path

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check(ok, message):
    if not ok:
        raise ValueError(message)

if __name__ == "__main__":
    b = Path("build")
    pack = Path("dataset.zip")
    if not pack.exists():
        url = "https://raw.githubusercontent.com/idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/dataset.zip"
        subprocess.run(["curl", "-fLSs", "--retry", "3", "--max-time", "180",
                        url, "-o", "dataset.part"], check=True)
        Path("dataset.part").replace(pack)
    check(sha(pack) == "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc", "GPQA ZIP")
    with zipfile.ZipFile(pack) as z:
        csv = z.read("dataset/gpqa_diamond.csv", pwd=b"deserted-untie-orchid")
    check(hashlib.sha256(csv).hexdigest() == "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305", "GPQA CSV")
    (b / "diamond.csv").write_bytes(csv)
    model = Path(os.environ["MODEL"]).resolve(strict=True)
    files = """config.json configuration.json encoding_qwen4.py generation_config.json
    model.safetensors.index.json preprocessor_config.json processing_qwen4.py
    processor_config.json qwen4_detector.py tiktoken.model tokenization_qwen4.py
    tokenizer-compat/chat_template.jinja tokenizer-compat/merges.txt
    tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json
    tokenizer-compat/vocab.json tokenizer_config.json video_preprocessor_config.json""".split()
    files += [f"model-{n:05}-of-00033.safetensors" for n in range(1, 34)]
    hashes = {s: sha(model / s) for s in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    check(digest == "9f5ace02f4aad7b5c19d402aa482bdc446af19c5e9476e164646b6283e08ee4a", "model differs from approved snapshot")
    (b / "model.json").write_text(json.dumps(dict(path=str(model), digest=digest, files=hashes)))
    print("Model and GPQA verified", digest)
```

### 7.3 `ci.py`

<!-- file: ci.py -->
```python
import argparse, fcntl, json, os, re, signal, socket, subprocess, sys, time
from pathlib import Path
import psutil, requests
import gpqa, perf
from materials import check, sha
from gpqa import put

ROOT = Path(__file__).resolve().parent
BUILD = ROOT/"build"
NAME = "Qwen4-35B-A3B"
KNAME = "libcustom_dlc_perf_lib.so"
BAD = re.compile(r"device[- ]side assert|device assertion|illegal memory access|"
                 r"EngineDeadError|EngineCore encountered a fatal error|"
                 r"non[- ]finite (?:logits|logprobs)|NaN (?:detected|in logits)", re.I)

def make_job(job, mode, c, port, cards):
    lane = (BUILD/"lane").read_text().strip()
    check(lane in ("team","system","ref"),"lane")
    check(lane!="system" or mode=="target","system only checks the ordinary graph")
    model = json.loads((BUILD/"model.json").read_text())
    check(Path(model["path"]).is_dir(),"model mount")
    chat = job!="perf"
    depth = int(mode[-1]) if mode.startswith("mtp") else 0
    context = 65536 if job in ("gpqa","gpqa-basic") else 4096
    opt = mode!="target"
    site = BUILD/"site"
    kernel = Path(os.getenv("SYSTEM_KERNEL_DIR","/usr/local/chipltech/synapse/lib"))
    if lane=="team":
        kernel = BUILD/"kernels/dlc_src"
    if lane=="ref" and opt:
        kernel = Path(os.environ["REF_NATIVE"]).resolve()
    kernel = kernel.resolve()
    env = {k:v for k,v in os.environ.items() if not k.startswith(
           ("QWEN4_","VLLM_","DLC_","DLCCL_","PYTORCH_DLC_","Q_"))
           and k not in ("LD_PRELOAD","PYTHONPATH")}
    flags = dict(QWEN4_FUSION_MODE="reference", DLC_VISIBLE_DEVICES=cards, DLC_TPU_VERSION="2", DLC_SYN_USE_SIM="0",
        DLC_SKIP_VERSION_CHECK="0", DLCCL_ALGO="Ring", DLC_SYN_COPY_ASYNC="O3",
        DLC_SYN_GRAPH_CACHE="1", CUSTOM_KERNEL_PATH=str(kernel),
        VLLM_PLUGINS="dlc,dlc_patches", VLLM_DLC_MODE="legacy", VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_ENABLE_V1_MULTIPROCESSING="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
        TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
        OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([str(ROOT/"pytorch"),str(site)]) if lane=="team" else str(site), QWEN4_GRAPH_STATS="0",
        PYTHONDONTWRITEBYTECODE="1", Q_NATIVE_CHAT=str(int(chat)),
        LD_LIBRARY_PATH=str(kernel)+":"+os.environ["LD_LIBRARY_PATH"])
    if opt:
        flags.update(QWEN4_HC_MIX_LIMIT="1024",
                     QWEN4_HC_INJECT_LIMIT="256",QWEN4_FUSED_GREEDY="1",
                     QWEN4_DEFER_QSA="1",QWEN4_SPARSE_GRAPH="1",
                     QWEN4_BATCHED_QSA="1",QWEN4_TILE_GATHER="1")
        if lane in ("team","ref"):
            flags["QWEN4_FIXED_MOE"]="1"
        if chat or c<4:
            flags["QWEN4_RESUME_PROMPT"]="1"
    if depth:
        for k in ("VERIFY_GRAPH","DRAFT_GRAPH","PROPOSER_GRAPH","COMPACT_GRAPH",
                  "DEFER_DRAFT","STATIC_INDICES"):
            flags["QWEN4_"+k]="1"
        if lane in ("team","ref"):
            flags.update(QWEN4_MIXED_PROPOSALS="1", QWEN4_COMPACT_SPARSE_DRAFT="1")
    if job in ("gpqa","gpqa-basic"):
        flags["QWEN4_SPARSE_GRAPH_MAX"]="65536"
    if lane=="team":
        torchlib = ROOT/"pytorch/torch/lib"
        flags["LD_LIBRARY_PATH"] = str(kernel)+":"+str(torchlib)+":"+os.environ["LD_LIBRARY_PATH"]
    args=[sys.executable,"-B",str(ROOT/"serve.py"),"serve",model["path"],
          "--served-model-name",NAME,"--host","127.0.0.1","--port",str(port),
          "--tensor-parallel-size","4","--dtype","bfloat16","--max-model-len",str(context),
          "--max-num-batched-tokens","512","--max-num-seqs","4","--block-size","256",
          "--no-enable-prefix-caching","--mamba-ssm-cache-dtype","bfloat16",
          "--gpu-memory-utilization","0.8","--trust-remote-code","--chat-template-content-format","string",
          "--kernel-config",'{"enable_jit_warmup":false}',"--shutdown-timeout","20"]
    if chat:
        args+=["--enable-auto-tool-choice","--tool-call-parser","qwen4_tyd",
               "--reasoning-parser","qwen4_tyd","--reasoning-parser-plugin",str(ROOT/"chat_parser.py")]
    if depth:
        args+=["--speculative-config",json.dumps(dict(method="mtp",num_speculative_tokens=depth,
                                                     disable_padded_drafter_batch=not chat))]
    args+=["--async-scheduling" if chat and depth else "--no-async-scheduling",
           "--compilation-config",json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[i*(depth+1) for i in range(1,5)],custom_ops=["none"]))]
    files=[kernel/KNAME,*sorted((BUILD/"wheels").glob("*.whl")),
           *sorted(ROOT.glob("*.py")),BUILD/"diamond.csv"]
    check(len(list((BUILD/"wheels").glob("*.whl")))==2,"wheels")
    check((site/"vllm_cl/qwen4/text.py").is_file() and (site/"vllm/__init__.py").is_file(),"site")
    meta=dict(lane=lane,job=job,mode=mode,concurrency=c,depth=depth,context=context,
              model=model["digest"],args=args,flags=flags,files={str(f):sha(f) for f in files},
              revisions=(BUILD/"revisions").read_text())
    return args,{**env,**flags},meta

def workers(pid,meta):
    expected = {KNAME:Path(meta["flags"]["CUSTOM_KERNEL_PATH"])/KNAME}
    found=[]
    for child in psutil.Process(pid).children(recursive=True):
        try:
            paths={p.path for p in child.memory_maps(grouped=True) if p.path.startswith("/")}
        except psutil.NoSuchProcess:
            continue
        if not any(Path(x).name==KNAME for x in paths):
            continue
        for name,want in expected.items():
            check({Path(x).resolve() for x in paths if Path(x).name==name}=={want.resolve()}, name)
        check(not any(Path(x).name=="qwen4_hc.so" for x in paths),
              f"unexpected standalone HC library in worker {child.pid}")
        used=[x for x in paths if Path(x).name in (*expected,"libtorch_dlc.so","libc10_dlc.so",
            "libsynapse_core.so","libdlc_runtime.so","libhl-thunk.so","libdlccl.so")
            or Path(x).name.startswith("vllm_cl_C.")]
        native = {Path(x).resolve() for x in used if Path(x).name.startswith("vllm_cl_C.")}
        check(len(native)==1 and next(iter(native)).is_relative_to((BUILD/"site/vllm_cl").resolve()),
              f"unexpected plugin extension in worker {child.pid}: {native}")
        found.append((child.pid,sorted(used)))
    check(len(found)==4,"expected four workers with kernel library")
    if meta["lane"]=="team":
        want=(ROOT/"pytorch/torch/lib/libtorch_dlc.so").resolve(strict=True)
        for pid, used in found:
            check({Path(x).resolve() for x in used if Path(x).name=="libtorch_dlc.so"}=={want},
                  f"worker {pid} loaded a different PyTorch")

    return dict(pids=[p for p,u in found],libraries={x:sha(Path(x)) for x in
                sorted({x for _,used in found for x in used})})

def stop(p):
    # Wait for the server to drain. Resource trackers can outlive it briefly.
    def live():
        result=[]
        for proc in psutil.process_iter(["pid","status"]):
            try:
                if os.getsid(proc.pid)==p.pid and proc.status()!=psutil.STATUS_ZOMBIE:
                    result.append(proc)
            except (ProcessLookupError,psutil.NoSuchProcess):
                pass
        return result
    if p.poll() is None:
        p.terminate()
    try:
        code=p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        code=None
    for _ in range(30):
        if not live():
            return code
        time.sleep(1)
    for proc in live():
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    time.sleep(5)
    for proc in live():
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    p.wait(timeout=20)
    raise RuntimeError("service session did not drain")

def verify_activation(log, runtime, mode, ep4=False):
    expected = set(runtime["pids"])
    check(len(expected) == 4, "four distinct worker PIDs required")
    enabled = mode in ("fast", "mtp1", "mtp2", "mtp3")
    markers = {op: f"Qwen4 HC {op} active" for op in ("norm", "mix", "inject")}
    if ep4:
        markers["ep4"] = "Qwen4 EP4 local expert range"
        check("Qwen4 fixed MoE active" not in log, "fixed TP4 MoE in EP4 mode")
        mapped=re.findall(r"\bpid=(\d+)\)[^\n]*?Qwen4 EP4 local expert range (\d+) (\d+) layers (\d+)",log)
        ranges={(int(pid),int(lo),int(hi),int(layers)) for pid,lo,hi,layers in mapped}
        check(len(ranges)==4 and {r[0] for r in ranges}==expected and
              {r[1:] for r in ranges}=={(i,i+64,40) for i in range(0,256,64)}, "EP4 expert placement")
    else:
        markers["fixed_moe"] = "Qwen4 fixed MoE active"
    evidence = {}
    for name, marker in markers.items():
        seen = {int(pid) for pid in re.findall(
            r"\bpid=(\d+)\)[^\n]*?" + re.escape(marker) + r"\b", log)}
        if enabled:
            check(seen == expected, f"{name} PID mismatch: {seen} vs {expected}")
        else:
            check(marker not in log, f"unexpected {name} in target")
        evidence[name] = sorted(seen)
    return dict(enabled=enabled, worker_pids=evidence)

def validate_graph(log,c,depth):
    check(re.search(fr"Qwen4 graph replay {c*(depth+1)} [1-9]\d* live {c}\b",log),
          "no full batch target replay")
    if depth:
        check(re.search(fr"Qwen4 proposer replay \d+ {c} {depth} [1-9]\d*",log),
              "no full batch proposal replay")

FRAMEWORK = {
    "layout": ("PREPACK_PLE_CONV", "PREPACK_GDN_CONV", "BATCH_PLE_HISTORY",
               "DENSE_INDEX_K", "SHARED_ROPE", "PACK_GRAPH_KEYS"),
    "mtp": ("SINGLE_READBACK", "BORROW_SAMPLES", "REUSE_ACCEPTED", "COMPACT_MTP_INPUTS",
            "GDN_TABLE_VIEW", "PROPOSAL_STAGING"),
    "sparse": ("REUSE_SPARSE_KEYS", "INCREMENTAL_KEYS", "REUSE_PAGE_OFFSETS"),
    "routing": ("SKIP_IDENTITY_MAP",), "ep4": ("EP4",),
    "target-argmax": ("TARGET_LOCAL_ARGMAX",), "draft-argmax": ("DRAFT_LOCAL_ARGMAX",),
    "gdn-2d": ("GDN_CONTIGUOUS",), "gdn-ba": ("GDN_PACK_BA",),
    "sync-meta": ("SYNC_METADATA",), "gdn-verify": ("GDN_VERIFY_LAYOUT",),
    "direct-proposal": ("DIRECT_PROPOSAL",),
}

def execute(a):
    os.chdir(ROOT)
    os.umask(0o077)
    os.environ.update(no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
    cards=os.getenv("CARDS","0,1,2,3")
    check(re.fullmatch(r"\d+,\d+,\d+,\d+",cards) and len(set(map(int,cards.split(","))))==4,"four cards")
    mode=a.mode or ("mtp3" if a.job in ("gpqa","gpqa-basic") else "target")
    basic_fast=(a.job=="gpqa-basic" and mode=="fast" and a.c==1 and "ep4" in a.framework)
    check(a.job=="perf" or basic_fast or (a.c==1 and mode==("mtp3" if a.job in ("gpqa","gpqa-basic") else "target")), "invalid mode")
    check(a.job!="perf" or a.mode, "specify --mode for perf")
    args,env,meta=make_job(a.job,mode,a.c,a.port,cards)
    if a.framework or a.fuse or a.trace_fusion or a.single_readback or a.prepack_ple_conv:
        basic_groups = (a.job=="gpqa-basic" and bool(a.framework)
                        and (set(a.framework)<={"layout","sparse","routing"} or basic_fast)
                        and not (a.fuse or a.trace_fusion or a.single_readback or a.prepack_ple_conv))
        check(meta["lane"]=="team" and ((a.job=="perf" and mode!="target") or basic_groups),
              "experiments require team perf or compatible team basic groups")
        src=BUILD/"site/vllm_cl/qwen4"
        check((src/"fusion_dispatch.py").is_file() and (src/"readback.py").is_file(), "build the Qwen4 dispatch plugin first")
        flags=meta["flags"]
        if a.framework:
            groups=set(a.framework)
            check(not a.fuse, "measure framework and required kernels separately")
            check(meta["depth"] or not groups.intersection({"mtp", "draft-argmax", "gdn-verify", "direct-proposal"}), "MTP required")
            check(mode=="fast" or "gdn-2d" not in groups, "GDN 2D requires fast")
            check("direct-proposal" not in groups or "mtp" in groups, "direct-proposal requires mtp")
            code="".join(f.read_text() for f in [*src.glob("*.py"),src.parent/"worker/dlc_model_runner.py"])
            for group in sorted(groups):
                for name in FRAMEWORK[group]:
                    check("QWEN4_"+name in code, "plugin lacks "+name)
                    flags["QWEN4_"+name]="1"
            if "ep4" in groups:
                check(groups<={"ep4", "layout", "sparse"} and mode=="fast" and not a.prepack_ple_conv, "EP4 requires fast with optional layout or sparse")
                flags["QWEN4_FIXED_MOE"]="0"
                args.append("--enable-expert-parallel")
        if a.single_readback:
            check(meta["depth"]>0 and a.fuse!="mtp_readback", "single readback needs MTP and a separate comparison")
            flags["QWEN4_SINGLE_READBACK"]="1"
        if a.prepack_ple_conv:
            check("QWEN4_PREPACK_PLE_CONV" in (src/"text.py").read_text(), "plugin lacks prepack support")
            flags["QWEN4_PREPACK_PLE_CONV"]="1"
        if a.trace_fusion:
            flags["QWEN4_FUSION_TRACE"]="1"
        if a.fuse:
            flags["QWEN4_FUSION_MODE"]="auto"
            flags["QWEN4_FUSE_"+a.fuse.upper()]="required"
        env.update(flags)
    if a.async_input_readback or a.sparse_buckets is not None:
        check(a.job=="gpqa-basic" and mode=="mtp3" and meta["lane"]=="team", "async and graph experiments require team gpqa-basic mtp3")
        src=BUILD/"site/vllm_cl/qwen4"
        if a.async_input_readback:
            check("QWEN4_ASYNC_INPUT_READBACK" in (src.parent/"worker/dlc_model_runner.py").read_text(), "plugin lacks async readback")
            meta["flags"]["QWEN4_ASYNC_INPUT_READBACK"]="1"
        if a.sparse_buckets is not None:
            check("QWEN4_SPARSE_GRAPH_BUCKETS" in (src/"sparse_replay.py").read_text(), "plugin lacks sparse buckets")
            values=a.sparse_buckets.split(",")
            check(set(values)<={"4096","8192","16384","32768"} and len(values)==len(set(values)), "invalid extra sparse buckets")
            meta["flags"]["QWEN4_SPARSE_GRAPH_BUCKETS"]=",".join(sorted(values,key=int))
        env.update(meta["flags"])
    if a.serve_only:
        os.execve(args[0],args,env)
    if a.dry_run:
        print(json.dumps(meta,indent=2))
        return
    folder=a.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock=(folder/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=folder/"manifest.json"
    if path.exists():
        check(a.job=="gpqa" and json.loads(path.read_text())==meta
              and not (folder/"summary.json").exists(),"different or finished job")
    else:
        check(set(folder.iterdir())=={folder/"lock"},"nonempty result directory")
        put(path,meta)
    log=folder/f"server-{time.time_ns()}.log"
    url=f"http://127.0.0.1:{a.port}"
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1",a.port))
        s.listen(1)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with log.open("xb") as out:
        p=subprocess.Popen(args,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            end=time.monotonic()+1200
            while True:
                check(p.poll() is None and time.monotonic()<end, "server start failed")
                try:
                    if requests.get(url+"/health",timeout=5).status_code==200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(3)
            models=requests.get(url+"/v1/models",timeout=15)
            models.raise_for_status()
            check(any(x["id"]==NAME and x.get("max_model_len")==meta["context"]
                      for x in models.json()["data"]),"model or context")
            runtime=workers(p.pid,meta)
            prior=folder/"workers.json"
            if prior.exists():
                check(runtime["libraries"]==json.loads(prior.read_text())["libraries"],"changed libraries")
            put(prior,runtime)
            print("ready",url,flush=True)
            if a.job=="gpqa-basic":
                result=gpqa.basic(folder,url,NAME)
            elif a.job=="gpqa":
                result=gpqa.evaluate(folder,url,NAME)
            elif a.job=="perf":
                result=perf.run(folder,url,NAME,a.c,meta["depth"])
            else:
                response=requests.post(url+"/v1/chat/completions",json=dict(model=NAME,
                    messages=[dict(role="user",content="Return just the number 1+1.")],
                    temperature=0,max_tokens=64,chat_template_kwargs=dict(reasoning_effort="off")),
                    timeout=300)
                response.raise_for_status()
                result=response.json()
                put(folder/"smoke.json",result)
                answer=result["choices"][0]["message"]["content"]
                check(re.search(r"\b2\b",answer) and not re.search(r"[!！]{5}|\ufffd",answer),"smoke output")
                result=dict(smoke=True)
            check(p.poll() is None and requests.get(url+"/health",timeout=10).status_code==200,"lost server")
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            code=stop(p)
    text=log.read_text(errors="replace")
    clean = "all workers exited gracefully" in text
    drained = "MPClient: complete" in text and "Application shutdown complete" in text
    check(code in (0,-signal.SIGTERM) and (clean or drained) and not BAD.search(text),
          f"server error, inspect {log}")
    result["worker_grace_warning"] = not clean
    result["hc"] = verify_activation(text, runtime, mode, "ep4" in a.framework)
    if a.async_input_readback:
        seen=set(map(int,re.findall(r"\bpid=(\d+)\)[^\n]*?Qwen4 async input readback active",text)))
        check(seen==set(runtime["pids"]), "async input readback missing on some workers")
        result["async_input_workers"]=sorted(seen)
    with socket.socket() as probe:
        check(probe.connect_ex(("127.0.0.1",a.port)) != 0, "port still busy")
    if a.job=="perf":
        validate_graph(text,a.c,meta["depth"])
    if a.job=="perf" or (a.job=="gpqa-basic" and a.framework):
        expected=set(runtime["pids"])
        def check_workers(marker):
            seen=set(map(int,re.findall(r"\bpid=(\d+)\)[^\n]*?"+re.escape(marker),text)))
            check(seen==expected, f"missing worker evidence for {marker}: {seen} vs {expected}")
        if "layout" in a.framework:
            check_workers("Qwen4 GDN convolution weights prepacked")
        if a.prepack_ple_conv or "layout" in a.framework:
            check_workers("Qwen4 PLE convolution weights prepacked")
        if a.single_readback or "mtp" in a.framework:
            check_workers("Qwen4 single readback active")
        if "sync-meta" in a.framework:
            check_workers("Qwen4 sync metadata active")
        if "direct-proposal" in a.framework:
            check_workers("Qwen4 direct proposal metadata active")
        if "gdn-verify" in a.framework and a.c>1:
            check_workers("Qwen4 shared GDN convolution pages")
        if a.fuse and a.trace_fusion:
            check_workers("[qwen4-fusion] "+a.fuse+": fused ")
    result.update(job=a.job,mode=mode,concurrency=a.c,lane=meta["lane"])
    put(folder/"summary.json",result)
    print(json.dumps(result))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=["smoke","gpqa","gpqa-basic","perf"])
    p.add_argument("output",type=Path)
    p.add_argument("--mode",choices=["target","fast","mtp1","mtp2","mtp3"])
    p.add_argument("--framework", action="append", choices=sorted(FRAMEWORK), default=[])
    p.add_argument("--async-input-readback",action="store_true")
    p.add_argument("--sparse-buckets")
    p.add_argument("--single-readback", action="store_true")
    p.add_argument("--prepack-ple-conv", action="store_true")
    p.add_argument("--trace-fusion", action="store_true")
    p.add_argument("--fuse",choices=["ple_ngram_index","ple_packed_lookup","qsa_append_groups",
        "qsa_page_gather","qsa_sparse_attention","kpool_speculative_commit","mtp_decode_metadata",
        "gdn_state_metadata","gdn_conv_recurrent","mtp_readback","step_metadata_pack"])
    p.add_argument("--c",type=int,choices=[1,2,4],default=1)
    p.add_argument("--port",type=int,default=19175)
    run=p.add_mutually_exclusive_group()
    run.add_argument("--dry-run",action="store_true")
    run.add_argument("--serve-only",action="store_true")
    execute(p.parse_args())
```

### 7.4 `serve.py`

<!-- file: serve.py -->
```python
"""Run the loopback API. Stop the idle output reader before closing IPC."""

from functools import wraps


def before_shutdown(original, cancel):
    @wraps(original)
    def shutdown(client, timeout=None):
        # Once all requests have drained the output reader can stop.
        # The stock drain path tears IPC down before cancelling
        # the reader, which can report EngineDeadError after a clean worker exit.
        # Never cancel an output reader needed to drain an active request.
        handler = getattr(client, "output_handler", None)
        if (
            timeout is not None
            and timeout > 0
            and handler is not None
            and not handler.done()
            and client.get_num_unfinished_requests() == 0
        ):
            cancel(handler)
            print("Qwen4 idle output reader cancelled before shutdown", flush=True)
        return original(client, timeout=timeout)

    return shutdown


if __name__ == "__main__":
    import os

    if os.getenv("Q_NATIVE_CHAT") == "1":
        from vllm_cl.qwen4.native_chat import install

        install()

    from vllm.entrypoints.cli.main import main
    from vllm.utils.async_utils import cancel_task_threadsafe
    from vllm.v1.engine.async_llm import AsyncLLM

    AsyncLLM.shutdown = before_shutdown(AsyncLLM.shutdown, cancel_task_threadsafe)
    main()
```

### 7.5 `chat_parser.py`

<!-- file: chat_parser.py -->
```python
"""vLLM imports this opt-in plugin in both the API process and EngineCore."""

from vllm_cl.qwen4.native_chat import install

install()
```

### 7.6 `gpqa.py`

<!-- file: gpqa.py -->
```python
import hashlib, json, csv, random, re, time, math
from pathlib import Path
import requests
from materials import check, sha as digest

DIAMOND_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
CHOICES = ("A", "B", "C", "D")
FINAL = re.compile(r"(?im)\bFINAL\s*[:：]\s*([ABCD])\b")

# Qwen/Qwen4-35B-A3B model card, API Usage, Thinking Mode.
THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
TEMPLATE = {"reasoning_effort": "high", "preserve_thinking": True}
CAPTURE = {"include_reasoning": True, "return_token_ids": True}
DEFAULT_SAMPLING_SEED = 20261218


def load_cases(path, seed):
    if digest(path) != DIAMOND_SHA256:
        raise ValueError("unexpected GPQA Diamond CSV checksum")
    with path.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != 198:
        raise ValueError(f"GPQA Diamond must contain 198 rows, found {len(rows)}")
    if len({r["Record ID"] for r in rows}) != len(rows):
        raise ValueError("duplicate record ID")
    cases = []
    for index, row in enumerate(rows):
        correct = row["Correct Answer"].strip()
        original = [
            correct,
            row["Incorrect Answer 1"].strip(),
            row["Incorrect Answer 2"].strip(),
            row["Incorrect Answer 3"].strip(),
        ]
        # Two source rows have duplicate distractors. Preserve their positions.
        if not all(original) or correct in original[1:] or not row["Question"].strip():
            raise ValueError(f"invalid choices at row {index}")
        order = list(range(4))
        random.Random(seed + index).shuffle(order)
        choices = [original[i] for i in order]
        answer = CHOICES[order.index(0)]
        cases.append(
            {
                "index": index,
                "record_id": row["Record ID"],
                "domain": row["High-level domain"],
                "subdomain": row["Subdomain"],
                "question": row["Question"].strip(),
                "choices": dict(zip(CHOICES, choices, strict=True)),
                "answer": answer,
            }
        )
    return cases


def prompt(case):
    options = "\n".join(f"{key}. {value}" for key, value in case["choices"].items())
    return (
        "Answer the following graduate-level multiple-choice question. "
        "Reason carefully and use only the information in the question. "
        "On the final line, output exactly `FINAL: A`, `FINAL: B`, `FINAL: C`, "
        "or `FINAL: D`. Do not put anything after that line.\n\n"
        f"Question:\n{case['question']}\n\nChoices:\n{options}"
    )


def parse_answer(text):
    matches = FINAL.findall(text)
    return matches[-1] if matches else None


def endpoint(url, path):
    base = url.rstrip("/").removesuffix("/v1")
    return base + path


def chat_input(model, text):
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": dict(TEMPLATE),
    }


def request(session, url, model, text, max_tokens, *, seed=DEFAULT_SAMPLING_SEED):
    response = session.post(
        endpoint(url, "/v1/chat/completions"),
        json={
            **chat_input(model, text),
            **THINKING_SAMPLING,
            **CAPTURE,
            "seed": seed,
            "max_tokens": max_tokens,
            "stream": False,
        },
        timeout=(10, max(600, max_tokens / 5)),
    )
    response.raise_for_status()
    data = response.json()
    (choice,) = data["choices"]
    message = choice["message"]
    content = message.get("content") or ""
    return {
        "content": content,
        "reasoning": message.get("reasoning") or message.get("reasoning_content"),
        "token_ids": choice.get("token_ids"),
        "seed": seed,
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
        "id": data.get("id"),
    }


def identity(case):
    return {
        **{k: case[k] for k in ("index", "record_id", "domain", "subdomain", "answer")},
        "prompt_sha256": hashlib.sha256(prompt(case).encode()).hexdigest(),
    }


def check_response(result, max_tokens, expected_prompt=None, *, expected_seed=None):
    content = result["content"]
    if not isinstance(content, str) or re.search(r"[!！]{5}|\ufffd", content):
        raise ValueError("abnormal generated text")
    usage = result["usage"]
    if expected_prompt is not None and usage["prompt_tokens"] != expected_prompt:
        raise ValueError("prompt length mismatch")
    if (
        not 0 < usage["completion_tokens"] <= max_tokens
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise ValueError("inconsistent token counts")
    if result["finish_reason"] not in ("stop", "length"):
        raise ValueError("unexpected stop reason")
    if expected_seed is not None:
        if result.get("seed") != expected_seed:
            raise ValueError("sampling seed mismatch")
        reasoning = result.get("reasoning")
        count = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if count is not None and not 0 <= count <= usage["completion_tokens"]:
            raise ValueError("invalid reasoning token count")
        if not reasoning and count != 0:
            raise ValueError("missing reasoning text, check the native chat parser")
        if reasoning is not None and (
            not isinstance(reasoning, str) or re.search(r"[!！]{5}|\ufffd", reasoning)
        ):
            raise ValueError("abnormal reasoning text")
        ids = result.get("token_ids")
        if (
            not isinstance(ids, list) or len(ids) != usage["completion_tokens"]
        ):
            raise ValueError("incomplete output token IDs")



def put(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)

def signature(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()

def score(rows):
    n = len(rows)
    check(n == 198 and [r["index"] for r in rows] == list(range(198)), "missing rows")
    check(len({r["response"]["id"] for r in rows}) == n, "duplicate response ID")
    k = sum(r["correct"] for r in rows)
    valid = sum(r["predicted"] in CHOICES for r in rows)
    trunc = sum(r["response"]["finish_reason"] == "length" and
                r["predicted"] is None for r in rows)
    z = 1.95996398454
    p = k/n
    delta = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return dict(rows=n, correct=k, accuracy=p, errors=0, valid_answers=valid,
                wrong_choice=valid-k, truncated_no_final=trunc, other_no_final=n-valid-trunc,
                length_stops=sum(r["response"]["finish_reason"]=="length" for r in rows),
                generated_tokens=sum(r["response"]["usage"]["completion_tokens"] for r in rows),
                reasoning_tokens=sum((r["response"]["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens",0) for r in rows),
                wilson95=[(p+z*z/(2*n)+t*delta)/(1+z*z/n) for t in (-1,1)])

def evaluate(folder, url, model):
    cases = load_cases(Path("build/diamond.csv"), DEFAULT_SAMPLING_SEED)
    check(signature([identity(x)["prompt_sha256"] for x in cases]) ==
          "8968c79ad7f9d1b6d4675add6b3b7968f077fc76eda8d1bf2b2253cf1ff5a2f9", "prompt drift")
    rows, sizes = [], []
    with requests.Session() as client:
        client.trust_env = False
        for x in cases:
            reply = client.post(url+"/tokenize", json={**chat_input(model,prompt(x)),
                                "add_generation_prompt":True}, timeout=(10,60))
            reply.raise_for_status()
            obj = reply.json()
            check(obj["max_model_len"] == 65536 and 0 < obj["count"] < 65536, "capacity")
            sizes.append(obj["count"])
        check(signature(sizes) == "095f28a374ad53215276af5a8c68e5025b3fe3a0435c6d68fad7b25fa8693a6a",
              "tokenizer or chat template drift")
        put(folder/"input_lengths.json", sizes)
        for i, (case,n) in enumerate(zip(cases,sizes,strict=True)):
            dest = folder/f"{i:03}.json"
            limit, seed = 65536-n, DEFAULT_SAMPLING_SEED+i
            if dest.exists():
                row = json.loads(dest.read_text())
                check(all(row[k]==v for k,v in identity(case).items()) and
                      row["error"] is None and row["max_tokens"]==limit, "resume mismatch")
                result = row["response"]
            else:
                print("request", i, limit, flush=True)
                start = time.monotonic()
                result = request(client,url,model,prompt(case),limit,seed=seed)
                row = {**identity(case),"response":result, "error":None,
                       "max_tokens":limit, "elapsed_s":round(time.monotonic()-start,3)}
            check_response(result, limit, n, expected_seed=seed)
            check(bool(result["id"]) and (result["finish_reason"]!="length" or
                  result["usage"]["total_tokens"]==65536), "invalid response or early truncation")
            pred = parse_answer(result["content"])
            grading = dict(output=result["content"], predicted=pred, correct=pred==case["answer"])
            if dest.exists():
                check(all(row[k]==v for k,v in grading.items()), "score mismatch")
            else:
                row.update(grading)
                put(dest, row)
            rows.append(row)
    result = score(rows)
    with (folder/"records.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False,allow_nan=False), file=out)
    return result

def basic(folder, url, model):
    """Three short historical examples plus a prefill-only stress case."""
    cases=load_cases(Path("build/diamond.csv"),DEFAULT_SAMPLING_SEED)
    check(signature([identity(x)["prompt_sha256"] for x in cases]) ==
          "8968c79ad7f9d1b6d4675add6b3b7968f077fc76eda8d1bf2b2253cf1ff5a2f9","prompt drift")
    rows=[]
    with requests.Session() as client:
        client.trust_env=False
        for number, budget in ((142,2048),(40,2048),(157,2048),(128,32)):
            i=number-1
            case=cases[i]
            text=prompt(case)
            response=client.post(url+"/tokenize",json={**chat_input(model,text),
                "add_generation_prompt":True},timeout=60)
            response.raise_for_status()
            obj=response.json()
            n=obj["count"]
            check(obj["max_model_len"]==65536 and n+budget<=65536,"context")
            if number==128:
                check(n==2827,"long prompt changed")
            seed=DEFAULT_SAMPLING_SEED+i
            started=time.monotonic()
            data=request(client,url,model,text,budget,seed=seed)
            check_response(data,budget,n,expected_seed=seed)
            pred=parse_answer(data["content"])
            row={**identity(case),"max_tokens":budget,"response":data,
                 "elapsed_s":round(time.monotonic()-started,3),"predicted":pred,
                 "correct":pred==case["answer"] if number!=128 else None}
            put(folder/f"{i:03}.json",row)
            rows.append(row)
            print(number,case["domain"],n,data["usage"]["completion_tokens"],
                  data["finish_reason"],row["correct"],flush=True)
    check(len({r["response"]["id"] for r in rows})==4, "duplicate ID")
    return dict(scope="basic",requests=4,scored=3,correct=sum(r["correct"] for r in rows[:3]),
                valid_answers=sum(r["predicted"] is not None for r in rows[:3]),
                truncated=sum(r["response"]["finish_reason"]=="length" for r in rows[:3]),
                prefill_2827=True)
```

### 7.7 `perf.py`

<!-- file: perf.py -->
```python
"""Client-side, fixed-output SSE benchmarks. Preserve individual event timings."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def spec_totals(text):
    counts = {}
    for line in text.splitlines():
        for name in ("drafts", "draft_tokens", "accepted_tokens"):
            if line.startswith(f"vllm:spec_decode_num_{name}_total" + "{"):
                counts[name] = counts.get(name, 0) + int(float(line.split()[-1]))
    if set(counts) != {"drafts", "draft_tokens", "accepted_tokens"}:
        raise RuntimeError("missing speculative decoding counters")
    return counts


def get_totals(url):
    reply = requests.get(url + "/metrics", timeout=10)
    reply.raise_for_status()
    return spec_totals(reply.text)


def check_output(root, n, tokens, chunks):
    text = "".join(chunks)
    if "!!!!!" in text.replace("！", "!"):
        with (root / "abnormal.jsonl").open("a") as f:
            print(json.dumps({"n": n, "tokens": tokens, "text": text}), file=f)
        raise RuntimeError("abnormal exclamation sequence in SSE result")


import numpy as np
from statistics import median
from materials import check
from gpqa import put

IDS = ([248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,2014,4202,369,50245]
       + [13,1473,4202,369,50245]*22)[:128]

def run(root, url, model, c, depth):
    steps, reps, rounds, warm, n = 128, 32, 3, 5, 128
    ids = IDS
    put(root/"workload.json", dict(ids=ids, output=steps, reps=reps, rounds=rounds, warm=warm, c=c, depth=depth))
    def request(n, gate):
        body = {
            "model": model,
            "prompt": ids[:n],
            "temperature": 0,
            "max_tokens": steps,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            "return_token_ids": True,
        }
        gate.wait(timeout=10)
        started = time.perf_counter()
        timestamps = []
        chunks = []
        tokens = []
        usage = None
        done = False
        with requests.post(
            url + "/v1/completions", json=body, stream=True, timeout=240
        ) as response:
            if response.status_code != 200:
                raise ValueError(response.text[:600])
            for event in response.iter_lines(chunk_size=1):
                if not event.startswith(b"data: "):
                    continue
                if event == b"data: [DONE]":
                    done = True
                    break
                obj = json.loads(event[6:])
                now = time.perf_counter()
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    chunks.append(choice.get("text") or "")
                    new = choice.get("token_ids") or []
                    tokens.extend(new)
                    timestamps.extend([now] * len(new))
        end = time.perf_counter()
        check_output(root, n, tokens, chunks)
        if not done or len(tokens) != steps or usage["completion_tokens"] != steps or usage["prompt_tokens"] != n:
            raise RuntimeError((done, len(tokens), usage))
        return {
            "start": started,
            "end": end,
            "first": timestamps[0],
            "last": timestamps[-1],
            "ttft": timestamps[0] - started,
            "tpot": (timestamps[-1] - timestamps[0]) / (steps - 1),
            "e2e": end - started,
            "count": len(tokens),
            "tokens": tokens,
        }

    batches = []
    with ThreadPoolExecutor(c) as pool, (root/"sse.jsonl").open("x") as out:
        for i in range(-warm, rounds*reps//c):
            if i == 0 and depth:
                before = get_totals(url)
            gate = threading.Barrier(c)
            futures = [pool.submit(request,n,gate) for _ in range(c)]
            rows = [f.result() for f in futures]
            record = dict(n=n, parallel=c, round=i*c//reps, batch=i, rows=rows)
            print(json.dumps(record), file=out, flush=True)
            batches.append(record)
    result = summarize(batches,c)
    if depth:
        after = get_totals(url)
        delta = {k: after[k]-before[k] for k in before}
        check(0 < delta["draft_tokens"] <= depth*delta["drafts"] and
              0 <= delta["accepted_tokens"] <= delta["draft_tokens"],"MTP counters")
        result.update(delta, acceptance=delta["accepted_tokens"]/delta["draft_tokens"])
    return result

def summarize(batches,c):
    check([b["batch"] for b in batches]==list(range(-5,96//c)), "batch count")
    check(all(b["parallel"]==c and b["n"]==128 and len(b["rows"])==c and
              b["round"]==b["batch"]*c//32 for b in batches), "workload")
    rates, samples = [], []
    for j in range(3):
        rows = [r for b in batches if b["round"]==j for r in b["rows"]]
        check(len(rows)==32 and all(len(r["tokens"])==r["count"]==128 and
              r["start"]<=r["first"]<=r["last"]<=r["end"] for r in rows),"incomplete SSE")
        elapsed = max(r["end"] for r in rows)-min(r["start"] for r in rows)
        rates.append(4096/elapsed)
        samples.extend(rows)
    result = dict(rounds_tok_s=rates, median_round_tok_s=median(rates),
                  requests=len(samples), output_tokens=128*len(samples))
    for k in ("ttft","tpot","e2e"):
        for q in (50,95):
            result[f"{k}_p{q}_ms"]=float(np.percentile([r[k] for r in samples],q))*1000
    return result
```

### 7.8 `compare.py`

<!-- file: compare.py -->
```python
"""Compare one completed cell against an explicitly approved reference cell."""
import json, sys
from pathlib import Path
from materials import check

def read(path):
    return json.loads(path.read_text())

def compare(old,new):
    ref,now = [read(d/"summary.json") for d in (old,new)]
    left,right = [read(d/"manifest.json") for d in (old,new)]
    for k in ("lane","job","mode","concurrency","model","depth","context"):
        check(left[k]==right[k], "incompatible comparison: "+k)
    for k in ("DLC_VISIBLE_DEVICES","DLCCL_ALGO","QWEN4_FIXED_MOE","QWEN4_RESUME_PROMPT"):
        check(left["flags"].get(k)==right["flags"].get(k),"different "+k)
    for k in ("lane","job","mode","concurrency"):
        check(ref[k]==now[k]==right[k],"wrong summary")
    def protocol(m):
        return {Path(k).name:v for k,v in m["files"].items()
                if Path(k).suffix in (".py",".csv")}
    check(protocol(left)==protocol(right),"client or data changed")
    if now["job"]=="gpqa":
        check(all(x["rows"]==198 and x["errors"]==0 for x in (ref,now)), "incomplete")
        delta=now["correct"]-ref["correct"]
        trunc=now["truncated_no_final"]-ref["truncated_no_final"]
        print(json.dumps(dict(correct_delta=delta,truncated_delta=trunc)))
        return delta<0 or trunc>0
    check(now["job"]=="perf" and read(old/"workload.json")==read(new/"workload.json"),"workload")
    rates={k:now[k]/ref[k]-1 for k in ("median_round_tok_s","ttft_p95_ms","tpot_p50_ms")}
    print(json.dumps(rates))
    return (rates["median_round_tok_s"] < -0.05 or rates["ttft_p95_ms"] > 0.05
            or rates["tpot_p50_ms"] > 0.05)

if __name__=="__main__":
    raise SystemExit(2 if compare(Path(sys.argv[1]),Path(sys.argv[2])) else 0)
```

### 7.9 `verify_sparse.py`

<!-- file: verify_sparse.py -->
```python
# SPDX-License-Identifier: Apache-2.0
"""Test the Qwen4 sparse gather ABI, including masked indices and nonfinite padding."""

import os
from pathlib import Path

import torch


def sparse(q, kv, ids):
    out, _ = torch.dlc_sparse_attention_kv_cache(
        q.to("dlc"), kv.to("dlc"), ids.to("dlc"), 1 / 16, 512
    )
    return out.cpu().float()


def run():
    torch.manual_seed(261221)
    torch.dlc.set_device(0)
    print("Torch", torch.version.git_version, torch.__file__, flush=True)
    for tokens, capacity in (
        (4, 4096),
        (55, 4096),
        (56, 4096),
        (512, 4096),
        (4, 65536),
        (16, 262144),
    ):
        q = torch.randn(tokens, 4, 512, dtype=torch.bfloat16)
        q[..., 256:] = 0
        kv = torch.randn(capacity, 512, dtype=torch.bfloat16)
        ids = torch.arange(2176, dtype=torch.int32).repeat(tokens, 1)
        ids[:, 2048:] = -1
        actual = sparse(q, kv, ids)
        keys = kv[:2048].float()
        expected = (q.float() @ keys.T / 16).softmax(-1) @ keys
        err = float((actual - expected).norm() / expected.norm())
        if not actual.isfinite().all() or err >= 0.02:
            raise RuntimeError((tokens, capacity, err))
        print("Sparse OK", tokens, capacity, err, flush=True)

    # Each query has one valid index in a different lane. Index 0 is poisoned
    # so clamping a masked -1 to zero and multiplying by weight zero fails.
    for tokens in (2, 4, 56):
        kv = torch.full((4096, 512), float("nan"), dtype=torch.bfloat16)
        kv[263].fill_(2)
        kv[264].fill_(-1)
        ids = torch.full((tokens, 2176), -1, dtype=torch.int32)
        ids[::2, 1] = 263
        ids[1::2, 2047] = 264
        q = torch.ones(tokens, 4, 512, dtype=torch.bfloat16)
        actual = sparse(q, kv, ids)
        torch.testing.assert_close(
            actual[::2], torch.full_like(actual[::2], 2), atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual[1::2], torch.full_like(actual[1::2], -1), atol=0, rtol=0
        )
        print("Masked padding OK", tokens, flush=True)
    lib = "libcustom_dlc_perf_lib.so"
    paths = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/" + lib)
    }
    if paths != {(Path(os.environ["CUSTOM_KERNEL_PATH"]) / lib).resolve()}:
        raise RuntimeError(paths)


if __name__ == "__main__":
    run()
```

### 7.10 `verify_hc.py`

<!-- file: verify_hc.py -->
```python
"""Verify the three HC registrations in the standard vllm-cl extension."""
import json
from pathlib import Path
from zipfile import ZipFile

import torch

root = Path(__file__).resolve().parent
build = root / "build"
lane = (build / "lane").read_text().strip()
ops = ("norm", "mix", "inject")
wheel, = (build / "wheels").glob("vllm_cl-*.whl")
with ZipFile(wheel) as z:
    extensions = [x for x in z.namelist() if x.endswith(".so")]
if len(extensions) != 1 or not extensions[0].startswith("vllm_cl/vllm_cl_C."):
    raise RuntimeError(f"Unexpected plugin extension layout: {extensions}")
if lane == "team":
    if not Path(torch.__file__).resolve().is_relative_to((root / "pytorch").resolve()):
        raise RuntimeError(f"Expected the team PyTorch, found {torch.__file__}")
    manifest = json.loads((build / "kernels/dlc_src/kernel_exports.json").read_text())
    exports = {row["name"] for row in manifest["exports"]}
    missing = {"custom_qwen4_hc_" + op for op in ops} - exports
    if missing:
        raise RuntimeError(f"Missing device kernels: {sorted(missing)}")
before = sorted(name for name in torch._C._dispatch_get_all_op_names()
                if name.startswith("qwen4_hc::"))
if before:
    raise RuntimeError(f"Remove preloaded HC registrations: {before}")
import vllm_cl
from vllm_cl import vllm_cl_C

extension = (build / "site" / extensions[0]).resolve(strict=True)
if Path(vllm_cl_C.__file__).resolve() != extension:
    raise RuntimeError(f"Unexpected vllm_cl_C: {vllm_cl_C.__file__}")
if "qwen4_hc.so" in Path("/proc/self/maps").read_text():
    raise RuntimeError("Found a legacy standalone HC library")
names = ["qwen4_hc::" + op for op in ops]
after = {name: torch._C._dispatch_has_kernel_for_dispatch_key(name, "DLC")
         for name in names}
if not all(after.values()):
    raise RuntimeError(after)
record = dict(before=before, after=after, extension=str(extension),
              torch_file=torch.__file__, torch_commit=torch.version.git_version)
(build / "hc-registration.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record))
```
