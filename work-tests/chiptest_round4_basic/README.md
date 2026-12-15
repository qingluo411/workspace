# TYD 单卡 HBM D2D 测试与 BaseTest 2.2 核查

2026-12-15 核查了 `chiptest_round4_basic` 的 `main` 提交 `2396539`。目标是同一张卡上的连续大块复制。跨卡通信另测。下文的历史核查针对该提交及文中注明的配套分支。旧版结果需要核对实际提交量后才能比较。后续修订版 `3414fdd` 已改用普通 PyTorch 拷贝，并增加计时结果校验。

## 在本机只跑 D2D

在已配置 DLC 动态库路径的工作区执行。先用 `cltech_smi` 确认目标卡空闲。

```bash
cd /root/workspace
source .venv/bin/activate
export DLC_SYN_USE_SIM=0
python work-tests/chiptest_round4_basic/hbm_d2d.py --device dlc:0 \
  --size-mib 2048 --warmup 10 --iterations 500 --repeats 5
```

独立脚本使用普通 PyTorch `dst.copy_(src)`，不依赖测试专用算子。在另一台有 CUDA 的机器上，可复制同一脚本并指定 `--device cuda:0` 统一测试口径，CUDA 路径此次未实测。每次只测指定设备，2 GiB 用例的两个主要设备缓冲区合计 4 GiB，另需运行时和主机内存。

脚本在进程内设置 `DLC_TORCH_COPY_CHANNEL=default`，禁用跳过 launch 和强制 CPU copy，保留版本检查。该设置只适用于已核查的 D2D 通道选择，其他版本需单独验证。

脚本采用固定种子的连续 uint8 数组，值为 0–254。准备和预热完成后，每轮先把目标写成 255，同步后用单调时钟计量整批拷贝和末次同步。回读及逐字节校验在计时外。任一轮不一致即退出。该校验能发现完全未写、少写或写错，无法单独发现相同数据被少拷了几遍，因此还需核对提交次数与大小。

## 实测记录

本机 8 卡可见，只测了 TYD 逻辑卡 0。测试前 `cltech_smi` 显示卡上无活跃进程，TPU 1.50 GHz，HBM 2.80 GHz。驱动 v26.3.7，Synapse、CRT、kernel 的 RT ABI 均为 4.0.0。实际导入 torch 2.5.0，`torch.version.git_version` 为 `7e97a4a4e130`，与当前源码 HEAD 分开记录。安装的 `libcustom_dlc_perf_lib.so` 与本地构建产物 SHA-256 一致，为 `aa2e27fe5416abe2a79319c3abc69ef49b859a339325dcea9e75c2bc2d08c941`。

该环境直接调用原仓库 `band_d2d.prepare` 时，在 1 MiB 预热中复现 `AttributeError: module 'torch' has no attribute 'dlc_memcpy_'`。下表是**独立 copy_ 路径**复测的结果，每档预热 10 次，每轮 500 次，每档 5 轮，20 轮全量校验通过。数值单位均为十进制 GB/s。

| 每次有效数据量 | 有效复制中位数 | 读写合计中位数 | 读写合计最小–最大 |
|---:|---:|---:|---:|
| 256 MiB | 415.592 | 831.185 | 641.744–831.461 |
| 512 MiB | 417.081 | 834.162 | 834.147–834.208 |
| 1024 MiB | 417.649 | 835.298 | 835.140–835.382 |
| 2048 MiB | 417.752 | 835.504 | 835.461–835.555 |

256 MiB 第一轮较慢，保留在范围内。2 GiB 首次独立测试的五轮中位数为 835.529 GB/s，复测中位耗时为 2.570284 s。复测日志位于同目录的 `recheck_*.log` 和 `audit_2048.log`，按工作区规则仅本机保留。

### 带宽与计时口径

设每次复制 S 字节、执行 N 次，T 是整批秒数。有效复制带宽为 `S × N / T / 1e9`。按一次读源、一次写目标估算的有效读写带宽为 `2 × S × N / T / 1e9`。后者是仓库 D2D 的口径。2 GiB × 500 次复制，分子分别为 1,073,741,824,000 和 2,147,483,648,000 字节。比较其他工具前先确认是否算读写两份，以及用的是 GB/s 还是 GiB/s。

本机 PyTorch 的 [DLCKernelLaunch.cpp](https://github.com/ChipLTech/pytorch/blob/f84b648829e680928ca2b33a0ce3634030928b98/aten/src/ATen/dlc/DLCKernelLaunch.cpp#L627) 将这一维 uint8 的 2 GiB 请求按 2³⁰ 个元素分成两块。连续同类型拷贝走 `custom_copy_memory`。当前 [copy_memory.c](https://github.com/ChipLTech/DLC_Custom_Kernel/blob/e810ad0bd5293afe02acdff7f4e450e975e6ce7c/dlc_kernels/copy/copy_memory.c#L25) 中由核 0 分块执行 HBM → CMEM → HBM，每段 DMA 后同步。结果包含内核调度和同步开销，反映该实现的持续吞吐。推断控制器实际流量或峰值还需 HBM 硬件计数器和读写并行、并发度等测试。

### 独立核对提交量

开启日志单独跑一轮，正式性能轮关闭详细日志。以下预期计数仅适用于上面的本机版本和 2 GiB `copy_`，不同版本可能分块不同。

```bash
cd /root/workspace/work-tests/chiptest_round4_basic
DLC_SYN_USE_SIM=0 DLC_SYN_VERBOSE=2 /root/workspace/.venv/bin/python -u hbm_d2d.py \
  --device dlc:0 --repeats 1 > check.log 2>&1
awk '
/^TIMED_BEGIN/ {active=1}
/^TIMED_END/ {active=0}
active && /synPushHelper.*custom_copy_memory/ {launches++}
active && /reshape split chunk:.*chunk=1073741824/ {chunks++}
active && /copy_through_cpu/ {cpu++}
END {print launches, chunks, cpu+0}
' check.log
```

实测计时区间为 1,000 次 `custom_copy_memory` 提交，1,000 个 1 GiB 分块，源偏移 0 和 1 GiB 各 500 个，CPU 中转记录为 0。日志确认软件提交量，无法直接读出 HBM 总线事务数。

## 使用修订后的独立基准仓库

本机 `chiptest_round4_basic@3414fdd` 支持直接选取单卡 D2D。以下命令使用单独构建的 PyTorch 主线，运行前核对设备和 `CHIPTEST_TORCH_PATH`。原来的 `torch.dlc_memcpy_` 专用接口已退出该路径。两种工具分别报告结果，避免混用上表的实测数据。

```bash
(
  set -e
  cd /root/workspace/chiptest_round4_basic
  export PATH="/root/workspace/.venv/bin:$PATH"
  export CHIPTEST_TORCH_PATH=/root/workspace/data/chiptest-main/pytorch
  export DLC_SYN_USE_SIM=0 DLC_SKIP_VERSION_CHECK=0
  bash run_band.sh --band-type D2D --device 0 --size-mib 2048 \
    --warmup 10 --iterations 500 --repeats 5
)
```

输出中检查 `benchmark.torch_git` 和 `benchmark.torch_path`。复核修订版的工作量和统计口径请查独立仓库的 `README.md` 与 `script/check_d2d_trace.py`。

## 原始实现核查（2396539）

下面的链接固定在被核查的源码版本。原版全套测试依赖本机缺少的专用算子，以下判断限于源码检查和独立实验。

- [run_band.sh](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/run_band.sh) 还导出五个阈值，直接运行 Python 不会逐一导出它们。CLI 参数以 [base_test.py](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/base_test.py#L461) 为准。带宽输入在内存中生成，不读取离线数据。计算测试 `bash run_perf.sh` 使用 100 次迭代，需要匹配的 `general/` 和 `cltech/` workload 与 golden 文件。
- [CLTech 后端](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/backend_cltech.py#L53) 按 torch 报告的卡数逐卡运行。每卡的 `general` 和 `cltech` 两组都取自 [config.py](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/config.py#L35)，各测 H2D、D2H、同卡 D2D 和相邻卡集合通信，最后再测全卡 AllReduce。两组 D2D 使用相同大小，不应相加。原 CLI 没有只测 D2D 的选项。仅一张可见卡时，相邻卡索引会变成 `(0, 0)`，仍可能启动双 rank。
- 结果在 `log/cltech/*_band.log` 和 `*_band.json`。例如 `D2D["0"]["general"]["2048.0MB"]`，以及同层的 `cltech`。键里的 MB 是按 2²⁰ 字节换算的 MiB。JSON 在全套结束时生成。后端还会尝试改写 `backends/cltech/machine_info.yaml`，复核环境时应核对实际版本。

### 公平性核查

**最严重的风险是实际工作量与计数不符。** 需要区分测试仓库、配套 PyTorch 分支、内核库和最终镜像。以下分支证据来自本地 Git 的特定提交。仓库引用的 `chip-test-torch-internal:latest` 未固定摘要，未核实其实际二进制，不能据此判定所有历史成绩。

1. [band_d2d](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/test_bandwidth.py#L213) 在同卡分配两个缓冲区，预热后同步，计时循环末也同步，排除了准备与初始 H2D。外层 [test_bandwidth](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/base_test.py#L309) 使用主机 `time.time()`，包含 Python、下发、同步和可能的日志开销。它直接按请求次数计数，没有调用 D2D 的 `get_result()`，没有检查每轮数据或实际提交数。
2. `run_band.sh` 设置 `D2D_THRESHOLD=30`，框架把 500 写入 `TEST_ITERATIONS`。后端导入 [env_loader.py](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/env_loader.py#L48)，默认从 [cltech.env](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/cltech.env#L32) 读到 `CLTECH_D2D_WARMUP=10`。在 PyTorch 的 `origin/chip-test@41f985973a2` 中，未预设 `DLC_TORCH_COPY_CHANNEL` 且存在该预热变量时，D2D 选择 `fast`。若预先指定 `default`，可绕过已发现的 D2D 跳过分支。
3. 该版本 `FusedOps.cpp:5113–5160` 中计数周期为 511，首组预热占 0–9，计时占 10–509。满足 `160 < position < 510` 的 349 次直接返回，剩下 151 次提交。按相同耗时计算，名义字节数是提交字节数的 `500/151 ≈ 3.31` 倍，前提是每次提交完整复制。计数器跨组保留，不能统一除以 3.31 修正旧成绩。用原 C++ 分支逻辑和只计数的 `KernelDesc.launch` 替身编译验证，连续三组 `fast` 分别提交 151、152、153 次，`default` 均提交 500 次。这是控制流实验，未在本机安装该测试分支。
4. 另一个独立风险来自 `DLC_Custom_Kernel` 的 `origin/test_tyd@38e1a0904`。其 `copy_memory.c` 只为 A 段发出 DMA，长度按 `45 × floor(len/64)` 计算，未见余段复制。不能假设它与特定镜像配套。使用专用路径时应同时做全量比对和提交核对。

无需切换分支即可复查源码。

```bash
cd /root/workspace
git -C pytorch show 41f985973a2:aten/src/ATen/native/dlc/FusedOps.cpp | nl -ba | sed -n '5113,5160p'
git -C DLC_Custom_Kernel show 38e1a0904:dlc_kernels/copy/copy_memory.c | nl -ba
```

### 其他项目的可比性

- [CUDA 能力表](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cuda/backend_cuda.py#L80) 注释了 H2D、D2H、D2D，默认只暴露 NCCL。CUDA 的 [D2D 实现](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cuda/test_bandwidth.py#L124) 使用普通 `copy_`，没有与 CLTech 对齐预热。跨平台应统一有效字节、API 层级、预热、同步边界、统计方式和验证要求，并记录驱动、频率、功耗限制及并发负载。
- [base_test.py](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/base_test.py#L328) 的 AllReduce 取 `factor=1`，输出算法带宽。常用等效总线带宽需再乘 `2(P−1)/P`，P 为 rank 数。CUDA 全卡校验模式下 [run](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cuda/test_bandwidth.py#L183) 发完指令即返回，等待在计时外。CLTech 在 [run](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/test_bandwidth.py#L418) 内等待完成。两者无法直接比较。全卡验证另做一次归约，仅检查各 rank 首元素。`final_HD` 是两次分开测得的方向之和，不能代表同时双向传输。
- GEMM 外层按 `M × N × (2K−1)` 和主机耗时计算，CLTech 内部另按 `2MNK` 计算，两个结果口径不同。外层多数情况用余弦相似度校验，无法排除整体倍率错误。CLTech 的 [get_result](https://github.com/zhuyantz/chiptest_round4_basic/blob/2396539f2d0ac348337020f84b5b0a39dfb3cdae/backends/cltech/test_performance_torch.py#L130) 在计时外重新执行。上述 PyTorch 测试分支的 `Copy.cpp:39–76`、`LinearAlgebra.cpp:537–560,645–678`、`ProcessGroupDLCCL.cpp:1748,2264–2313` 也有条件提前返回。后者的计数针对 2 或 4 rank。以上为源码核查，未做 GEMM、跨卡或 CUDA 性能实测。
