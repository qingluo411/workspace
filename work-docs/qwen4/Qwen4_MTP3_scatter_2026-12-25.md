# Qwen4 MTP3 的 custom_scatter 设备停机排查记录

2026-12-25，TYD 0–3，Qwen4-35B-A3B。服务能启动，第一次异步 decode 写回采样 token 时卡住。现场 XYS0 在 `custom_scatter` 中 Halted，报告 `bad_smem_addr`。此前根据 Python 栈添加的两次全设备同步无效，已撤掉。

## 根因与验证

本机共享环境从顶层 PyTorch 的 editable 安装加载了旧的 `libtorch_dlc.so`。PyTorch 与算子库对同名 kernel 使用了不同的参数协议。运行库检查的 RT ABI 与单个 kernel 的参数协议是两层检查，前者通过仍可出现这个问题。

| 对照 | 实际调用或入口 |
|---|---|
| 旧 PyTorch 2.5.0，构建版本 `7e97a4a4e1` | `input, src, index, self_permuted, src_permuted, index_permuted, output_permuted, out, dim` |
| 新 PyTorch 2.5.0，构建版本 `08ae21d5ab` | `input, index, src, out, dim` |
| DLC_Custom_Kernel `ee16bbdf1` | `dlc_kernels/index/scatter.cpp` 的入口在运行时提供的 DLCMem 之后接收 `input, index, src, out, dim` |

现场 8 个张量的顺序、形状和类型均符合旧发射端。按新入口解读时，第二个参数是 INT32 的 token 值而入口期待 INT64 索引，第三个参数反过来，第四个参数指向临时张量，第五个槽位也无法正确读取维度。现场最后显示的标量 0 处在旧协议的末尾。仅凭这份转储无法反推出原始 index 的数值，也无法用 Python 等待行确定故障指令。

PyTorch 的变更在 `e7ea7a252d`，算子库的变更在 `553ae80f0`。顶层 PyTorch 源码 `f84b648829` 已含新协议，但实际映射的二进制仍发出八张量。排查时需要同时看实际加载路径、发射参数和 kernel 入口。系统库与顶层算子仓构建产物经 `cmp` 确认一致。

使用长度 512 的 INT32 目标、INT64 索引 `[0]` 和 INT32 数据 `[12345]`，固定系统算子库，单独运行 `scatter_(0, index, src)`。

- 旧版仅在模拟器运行。发出 8 个张量，出现 `smem address 2391060 store out of range` 和 `Insufficient VMEM for scatter panel!`，进程超时。模拟器和真机报告的具体访存错误有差别。
- 新版发出 4 个张量。模拟器及真机分别验证索引 `[0]`、`[511]` 和 `[7,121,256,511]`，完整输出与 CPU 逐元素相等。
- 启动脚本用独立模拟器进程检查单点及多点写入，失败或超时会在启动真机服务之前退出。该检查仅覆盖本故障涉及的 scatter 路径。

## 本机操作

本机已在 `data/qwen4-runtime` 安装配套 torch。共享环境的默认 torch 保持原状，直接在共享环境中另起 `vllm serve` 会绕过该修复。请用以下两条命令分别启动服务和请求。

```bash
cd /root/workspace
bash work-tests/qwen4/start_server.sh
```

```bash
cd /root/workspace
.venv/bin/python work-tests/qwen4/test.py
```

脚本使用顶层 `vllm@d9af2e9ffa`、`vllm-cl@ff37b8e` 和系统 `/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`。保留 TP4、EP4、MTP3、异步调度、前缀缓存、FULL_DECODE_ONLY，最大长度 4096，预算 512，最大并发 4。插件移除了两次设备同步，在主机侧检查写入位置和采样、草稿来源范围。只升级插件无法解决旧版 torch 发射协议问题。

配套 wheel 保存在 `wheelhouse/qwen4-release-20261225/`。如果要在同构工作区重建缺失的专用 torch 目录，可在空目录安装，无需替换共享环境。

```bash
cd /root/workspace
.venv/bin/python -m pip install --no-index --no-deps --target data/qwen4-runtime \
    wheelhouse/qwen4-release-20261225/torch-2.5.0-cp310-cp310-linux_x86_64.whl
```

## 回归记录

- 顶层插件运行原始 `test.py` 两次，输出逐字节相同。首轮 36 秒生成 1024 个 token，448 轮 MTP3 提出 1344 个草稿 token，接受 575 个。客户端设置了 1024 token 上限，服务正常返回 `length`，正文未写完。
- 四并发请求分别生成 64、96、128、160 个 token。记录到四请求同时 decode 和批次缩减。另测重复的 466 和 1234 token 提示词，后者第二次命中 512 个前缀 token。共 10 次 HTTP 200，生成 2752 个 token，0 次请求错误。
- 另用打包的 `vllm_cl-0.30.1rc0+dlc.qwen4.release.ff37b8e-cp310-cp310-linux_x86_64.whl` 独立启动四卡服务。核对四个 worker 的动态库映射后，原始请求用时 36 秒，生成 1024 个 token，与顶层插件输出逐字节相同。详见 `server2.log`、`maps2` 和 `test2.log`。
- 两次退出均出现 Python resource_tracker 对信号量和共享内存的清理警告。服务和 worker 已退出，端口释放，cltech_smi 未见残留进程。
- 23 项定向测试通过，覆盖单请求、请求重排、来源与目标越界、异步回读与前缀恢复。没有重跑 GPQA 或全套性能基准。

原始结果保存在本机 `data/qwen4-integration/scatter-261225-p79wuD/`。其中 `old/`、`new/` 和 `device/` 保存最小复现与发射参数，`server1.log`、`maps1`、`test1.log`、`repeat.log`、`*.metrics`、`case*.json` 保存顶层插件回归，`tests.log` 保存定向测试。
