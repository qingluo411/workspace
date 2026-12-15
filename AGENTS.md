# AGENTS.md — DLC / TYD 工作区开发与排障

> 2026-12-15 UTC 核对。全栈概览和 TP8 启动命令见 [README](README.md)，组件来源见 [repos.yaml](repos.yaml)。
> 本文记录本机路径和验证边界。工作树、远端引用、运行库和设备占用可能独立变化，动手前按任务复查。

## 0. 先定位仓库和工作树

`/root/workspace` 包含多个独立 Git 仓库。先看目标仓库自己的 `AGENTS.md`、分支、未提交改动和工作树。根目录的 `git status` 反映不了被忽略的嵌套仓库。

| 工作 | 编辑或检查的位置 |
|---|---|
| GLM-5.3-Flash 主线适配 | `data/glm53-integration/vllm-cl/`，分支 `qingluo_feat_306_261214`，对应 [#306](https://github.com/ChipLTech/vllm-cl/issues/306) 和 [PR #308](https://github.com/ChipLTech/vllm-cl/pull/308) |
| 对照引擎 | `data/glm53-integration/vllm/`，固定在 `vllm/main@d9af2e9ffa`。本次迁移未修改 vLLM |
| 发布版复测、回退 | 顶层 `vllm/` 和 `vllm-cl/` 共同保留在 `release-glm53flash`，不要混搭两套目录 |
| MegaKDA 绑定 | `pytorch/` 的 `feature/megakda`，对应 [#2373](https://github.com/ChipLTech/pytorch/issues/2373) 和 [PR #2374](https://github.com/ChipLTech/pytorch/pull/2374)。Sparse Attention 由 kernel 团队处理，Profiler idle gap 独立跟进 |
| 基础性能与主线 PyTorch | `chiptest_round4_basic/` 是独立仓库。主线测试使用 `data/chiptest-main/pytorch/`，不要替换 GLM 的 editable 安装 |
| 文档、复现和工具 | 根仓库的 `work-docs/`、`work-tests/`、`helper/`。根仓库是个人工作环境，直接在 `main` 上提交，见第 10 节 |

```bash
cd /root/workspace
git status -sb
bash helper/check_status.sh --offline
git -C pytorch worktree list
git -C vllm worktree list
git -C vllm-cl worktree list
git -C data/glm53-integration/vllm-cl status -sb
```

- 同一组件的工作树共享提交和分支引用，各自保留索引、检出和本地构建文件。使用 `git -C <目录>` 明确目标，避免对原发布目录执行切分支、重置或清理。
- `data/` 被根仓库忽略，其中有正在使用的工作树和本地验收产物。清理前先核对 `git worktree list`，不要整体删除。
- 做只读核查时无需构建、拉起模型或重置卡。运行真机任务前检查目标卡、端口和现有进程。结束后核对本次启动的服务、worker 及独立轮询脚本。等待测试输出的脚本应能识别测试进程提前退出、设备断言和超时。

---

## 1. 硬件层

| 项目 | 值 |
|---|---|
| 卡型号 | **TYD**（真机） |
| `hlthunk_device_name` 枚举 | `HLTHUNK_DEVICE_DLC=8`, `HLTHUNK_DEVICE_TYD=9`, `HLTHUNK_DEVICE_HHP=10`（定义在 `DLCSynapse/dlc_thunk/include/hlthunk.h`） |
| 卡数量 | 8 张，`/dev/cltech0..7`（本次主设备号 504，以 `ls -l /dev/cltech*` 为准） |
| sysfs | `/sys/devices/virtual/chipltech/cltech0..7` |
| 内核驱动 | `chipltech.ko`已加载。工作区外的 `/work/chipltech.ko` 由 `DLCKERNELDRIVER_PATH=/work/` 指向。已加载版本以 sysfs 为准 |
| 驱动版本 | `Driver Version_v26.3.7`，`Api_Version_26`（本机与 12 月整模验收相同） |
| 固件 | 本机文件 `/usr/local/chipltech/bluejay/build/dlc_init/bluejay_nrz.fw.1.2.28.bin` 及 HBM 训练序列 |
| PCI | 卡 0 为 `0000:98:00.0`，各卡读 `/sys/devices/virtual/chipltech/cltechN/pci_addr` |

### 片上计算 / 存储层级

- 每颗芯片 **2 个 XYS core**：`xys0` / `xys1`。
  XYS = "Xuan Yuan Sword"，内含标量处理器 + 向量处理器 + 矩阵单元（`CLsim/targets/dlc/src/xys/Xys.h`）。
- 存储层级（`CLsim/targets/dlc/device/lib/Veloce_Architecture.h` 与 `synapse_api.h` 的 `SynDeviceMemFlag` 一致）：

| 层级 | 容量 | xys0/xys1 各一份 |
|---|---|---|
| IMEM | 682.5 KiB (`0xAAA00`) | ✅ |
| SMEM | 1 MiB (`0x100000`) | ✅ |
| VMEM | 16 MiB (`0x1000000`) | ✅ |
| CMEM | 32 MiB (`0x2000000`) | —（共享） |
| HBM | 64 GiB (`0x1000000000`) | —（共享） |

- 命令行/调试工具位于 `/usr/local/chipltech/cl_tools/`（CSR 访问、HBM 训练序列、ICC init 等）。
- 固件初始化脚本：`/usr/local/chipltech/bluejay/dlc_init.sh`。

---

## 2. 软件栈分层（自上而下）

```
┌─────────────────────────────────────────────────────────────┐
│  应用/服务    vllm (+ vllm-cl 插件)  /  训练脚本              │
├─────────────────────────────────────────────────────────────┤
│  框架         pytorch (fork, device='dlc', torch.dlc)         │
│               aten/src/ATen/dlc/ + c10 DeviceType::DLC=21     │
├─────────────────────────────────────────────────────────────┤
│  算子库       DLC_Custom_Kernel → libcustom_dlc_perf_lib.so   │
│  通信库       DLC_CL           → libdlccl.so (类 NCCL)        │
├─────────────────────────────────────────────────────────────┤
│  运行时       DLCSynapse       → libsynapse_core.so 等        │
│               dlc_runtime      → libdlc_runtime.so            │
│               （提供 CUDA-like dlc_* API + Graph synapse_*）  │
├─────────────────────────────────────────────────────────────┤
│  模拟器       CLsim            → libsimulator.so + CRT hex    │
│  编译器       LLVM (dlc target) → clang/ld.lld/llvm-mc/elf2hex │
├─────────────────────────────────────────────────────────────┤
│  用户态驱动   libhl-thunk.so (DLCSynapse/dlc_thunk)           │
├─────────────────────────────────────────────────────────────┤
│  内核驱动     chipltech.ko  +  /dev/cltech*                   │
└─────────────────────────────────────────────────────────────┘
```

**选择真机或模拟器**

- 真机：`libhl-thunk.so → /dev/cltech*`
- 模拟：`libsimulator.so`（指令级解释器）
- 切换开关：环境变量 **`DLC_SYN_USE_SIM=1`**，运行期读取（`DLCSynapse/external_includes/dlc/utils.hpp` 的 `syn_use_sim()`）。
- `SimulatorLoader` 通过 `dlopen` 加载模拟器。显式路径优先，其次为 `DLCSIM_LIB_PATH`，默认查找 `libsimulator.so`。
- `DLC_SYN_USE_SIM=1` 会隐含 `DLC_SYN_BLOCKING=1`。

---

## 3. 源码快照与远端状态

以下是本机各工作树的检出，不能据此推断已安装二进制的构建来源。除额外注明的目录，组件路径都在工作区顶层。

| 路径 | 分支或用途 | 本地 HEAD | 责任范围 |
|---|---|---|---|
| `LLVM` | `main` | `5365a2947db6` | DLC 后端、汇编器、链接器。当前 clang 报 RT ABI 4.0.0 |
| `CLsim` | `main` | `59a6ea77d564` | TYD 模拟器、CRT。DLC/TYD 共用 `targets/dlc` |
| `DLCSynapse` | `main` | `0dd51cda8cd7` | 运行时、Graph、内存、profiler 和用户态驱动 |
| `DLC_Custom_Kernel` | `release-glm53flash-3` | `e810ad0bd529` | GLM 发布算子库，含 KDA、稀疏 MLA 和 KPool |
| `DLC_CL` | `yinxi_fix_1337_261209` | `38c004e89828` | DLCCL，含 native P2P 对齐校验。远端同名分支已变化 |
| `pytorch` | `feature/megakda` | `f84b648829e6` | 基于 `2b4b464864` 的一笔 MegaKDA 接口提交 |
| `vllm` | `release-glm53flash` | `0f1c922d72c0` | A 引擎 |
| `vllm-cl` | `release-glm53flash` | `8877152a5dbb` | A 插件。原有 `vllm_cl/_version.py` 生成改动保留 |
| `data/glm53-integration/vllm` | detached HEAD | `d9af2e9ffaf3` | B 引擎，远端 main 原样检出 |
| `data/glm53-integration/vllm-cl` | `qingluo_feat_306_261214` | `a64e08775c90` | B 插件，基于 `origin/main@de10c4bd`，18 笔提交 |
| `data/glm53-integration/torch-cl` | `main` | `81db834040de` | PyTorch 2.14 插件模式的隔离构建依赖 |
| `data/chiptest-main/pytorch` | detached HEAD | `2b4b4648647b` | 基准测试专用的 PyTorch 主线快照 |
| `chiptest_round4_basic` | `fix/pytorch-main-fair-benchmarks` | `3414fddcd4d4` | CLTech 基准、计时和正确性核查 |

- 12 月 15 日用 `git ls-remote` 核对，PR #308 和 #2374 的 head 分别与插件、PyTorch 特性分支一致。目标 main 分别在 `de10c4bd` 和 `2b4b464864`。远端引用不能说明 CI 或评审结果。
- 顶层 `vllm-cl` 的本地 `main` 仍在 `9563a8be`。比较主线时先核实 `origin/main`，不要把本地 `main` 当成本次基线。插件分支已推送，后续修改注意共享历史。
- `DLCsim` 已退出当前构建，旧目录 `/usr/local/chipltech/simulator.dlcsim-1b0504e2-20261111-092140` 仅留作回滚参考。

### 官方依赖图（`DLC_Custom_Kernel/README.md`）

```
LLVM ──┬─→ CLsim  ──┬─→ DLCSynapse ──┬─→ DLC_Custom_Kernel ──┐
       │            │               ├─→ DLC_CL              ├─→ pytorch ─→ vllm ─→ vllm-cl
       └────────────┴───────────────┘                       │
DLC-Kernel-Driver ─────────────────→ DLCSynapse              ┘
```

## 4. 构建顺序与产物布局

### 4.1 先区分构建范围

| 入口 | 行为与影响 |
|---|---|
| `bash helper/check_status.sh --offline` | 读取顶层仓库和本地引用。去掉 `--offline` 会 fetch 并 prune 远端跟踪引用。嵌套的 worktree 另查 |
| `helper/compile.sh` | 清理并重建顶层全栈，执行 PyTorch develop 及两个顶层 vLLM 仓库的 editable 安装。`CLSIM_INSTALL_PREFIX=/tmp/clsim-stage` 仅隔离 CLsim |
| `helper/get_package.sh` | 使用顶层源码重建，脚本内定义 `DLC_INC`、`WHEELHOUSE`，输出到 `wheelhouse/` 并归档到 `helper/wheelhouse.tar.gz`。当前顶层产物目录为空 |
| `helper/update.sh` | 在 LLVM、CLsim、DLCSynapse、kernel、DLC_CL、PyTorch 依次 restore、clean、pull。会丢弃修改并把 main 拉入当前分支，不能用于日常状态检查 |
| `data/glm53-integration/tools/build-wheels.sh` | 本机 B 插件专用。按当前 HEAD 用 `git archive` 导出源码，在 `wheels/<短提交号>/{legacy,plugin}/` 构建两种 wheel。先检查输出目录，分别确认构建日志、散列和扩展注册 |

使用 `/root/workspace/.venv/bin` 下的 Python 和明确的 `--dist-dir`。全栈脚本直接操作顶层目录，运行前核对各组件的实际检出。当前混合分支直接重编会改变 12 月 14 日的验收环境。

单独打包前在干净的目标工作树中准备匹配依赖。下表列出本机传统 DLC 模式常用参数，完整命令见 [打包脚本](helper/get_package.sh)。

| 组件 | 构建参数 |
|---|---|
| PyTorch | `PYTORCH_BUILD_VERSION=2.5.0 PYTORCH_BUILD_NUMBER=0 USE_CUDA=0 DEBUG=0` |
| vLLM | `VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.1rc0+dlc VLLM_SKIP_VERSION_SUFFIX=1` |
| vllm-cl | `SETUPTOOLS_SCM_PRETEND_VERSION` 指定产物版本，`CMAKE_BUILD_TYPE=Release COMPILE_CUSTOM_KERNELS=1`。集成版按解释器选择 `VLLM_DLC_MODE=legacy` 或 `plugin` |
| 媒体依赖 | `torchaudio-2.5/` 和 `torchvision/` 使用 DLC 头文件 `/usr/local/chipltech/synapse/include/external_includes`，关闭 CUDA，避免用 CUDA wheel 覆盖。旧版 torchvision 如需 `setuptools<81` 可用独立构建目录 |

搬机需携带匹配的运行时、通信库和 `libcustom_dlc_perf_lib.so`。验收插件 wheel 不包含底层 kernel 库。

### 4.2 安装前缀

| 组件 | 安装前缀 |
|---|---|
| CLsim | `/usr/local/chipltech/simulator` |
| DLCSynapse | `/usr/local/chipltech/synapse` |
| DLC_CL | `/usr/local/chipltech/dlccl` |
| DLC_Custom_Kernel | 安装到 `/usr/local/chipltech/synapse/lib` |
| bluejay / cl_tools | `/usr/local/chipltech/bluejay`、`/usr/local/chipltech/cl_tools` |

### 4.3 kernel 的编译链路（AOT，关键机制）

以下为 TYD 的主要步骤，完整参数见 `DLC_Custom_Kernel/build/build.ninja`。

```
clang -S --target=dlc -std=dc99 -mcpu=dlc-gen2 -DDLC_TPU_VERSION=2 ...
  ↓
llvm-mc --arch=dlc -filetype=obj          → <kernel>.o       （xys0）
llvm-mc --arch=dlc -filetype=obj -mattr="+core1"
                                          → <kernel>_xys1.o  （xys1）
  ↓
ld.lld --entry=main                       → 链接后的 dlc ELF
  ↓
llvm-objcopy -I binary -O elf64-x86-64    → 当作数据段嵌进 x86 .o
  ↓
链接进 libcustom_dlc_perf_lib.so
```

- 每个 kernel 都产出 **xys0 / xys1 两份**，并生成 `*.dlcasm`（`llvm-objdump` 反汇编）留档。
- 元信息：`dlc_src/kernel_info.yaml` 声明 kernel；`dlc_src/gen.py` 生成
  `dlc_src/enabled_kernels.hpp`（`DispatchType::DLC/CPU/BOTH`，决定 PyTorch 走 DLC 还是回退 CPU）。
- 运行期：`DLCSynapse/synapse_backend/utils/chip_arch.cpp` 用
  `dlopen("libcustom_dlc_perf_lib.so")` 取 `TargetArch / KernelCount / KernelVersion / RTABIVersion / KernelList` 等符号。

---

## 5. 运行时调用链

```
torch.ones(5, device='dlc')
  └─ torch.dlc / aten/src/ATen/dlc/EmptyTensor.cpp
       └─ libc10_dlc.so / libtorch_dlc.so → dlc_runtime_api.h
            └─ libsynapse_core.so (synapse_core/synapse_core.cpp)
                 ├─ 初始化：读 CRT hex → CheckCrtTargetArch() 与真实芯片比对
                 ├─ 真机：libhl-thunk.so → /dev/cltech0
                 └─ 模拟：libsimulator.so（XYS 解释器）
```

### 5.1 两套 API（`DLCSynapse/external_includes/`）

- `dlc_runtime_api.h`：CUDA 风格（`dlcMalloc` / `dlcMemcpy` / `dlcLaunchKernel` / stream / event）。
  文件头注释写着 "Wrapper over synapse api making it same as dlc runtime api"。
- `synapse_api.h`：Graph 风格（`synStream*` / `synDevice*`，类 Habana SynapseAI）。
- PyTorch 主要用前者；`synapse_api.h` 用于图/低层控件。

### 5.2 CRT 固件与 TargetArch 标记（排错必读）

- CRT = 每颗核启动时执行的引导代码，源码在 `CLsim/targets/dlc/lib-rt/`（`crt0.S`、`crt0_xys1.S`、`crt_sync.S`…），
  编出 **4 个 hex**：`dlc_crt.hex`、`dlc_crt_xys1.hex`、`dlc_crt_cmem.hex`、`dlc_crt_cmem_xys1.hex`。
- hex 头 4 字节是 **TargetArch 标记**：
  - `0DLC` → DLC（TargetArch=1）
  - `0TYD` → TYD（TargetArch=2）
  - `0HHP` → HHP（TargetArch=3）
- 标记由 `CLsim/targets/dlc/lib-rt/crt0.S` 中的 `DLC_TPU_VERSION` 宏控制：
  `DLC_TPU_VERSION=1` 生成 `0DLC`，`=2` 生成 `0TYD`，`=3` 生成 `0HHP`。
- 初始化时 `DLCSynapse/synapse_core/synapse_core.cpp` 的 `CheckCrtTargetArch()`
  会把 CRT 标记与真实芯片（`hlthunk` 返回的设备名）比对，不一致直接报错：
  ```
  CRT TargetArch mismatch: current real device chip is TYD (TargetArch=2),
  but .../dlc_crt.hex was built for DLC (TargetArch=1)
  ```
- **常见坑**：CLsim 的 CRT 只有在该仓库 CMake 配置时能看到 `LLVM_PATH`
  （`CLsim/common/cmake/CLsimCommon.cmake`）才会重新生成；否则会使用旧 prebuilt 镜像。
  在临时目录构建并安装 TYD CRT 时可使用以下命令。
  ```bash
  export LLVM_PATH=/root/workspace/LLVM
  export DLC_TPU_VERSION=2       # 目标 TYD
  stage=$(mktemp -d /tmp/clsim-tyd.XXXXXX) || exit 1
  cd /root/workspace/CLsim && ./build.sh tyd --build-dir "$stage/build" --install-prefix "$stage/install"
  ```
  下面检查系统安装版本。验证上面的临时构建时将 `/usr/local/chipltech/simulator` 换为 `$stage/install`。
  ```bash
  for f in dlc_crt.hex dlc_crt_xys1.hex dlc_crt_cmem.hex dlc_crt_cmem_xys1.hex; do
    printf '%s: ' "$f"; head -c 4 /usr/local/chipltech/simulator/lib/$f; echo
  done   # 应输出 0TYD
  ```
- 系统 `dlc_crt.rtabi` 与 clang 报告的 RT ABI 都是 `4.0.0`，
  用于编译期/运行期 ABI 对齐（`DLCSynapse/synapse_backend/utils/rtabi_version.*`）。

### 5.3 DLCSynapse 关键源码位置（`DLCSynapse/`）

| 路径 | 内容 |
|---|---|
| `synapse_core/synapse_core.cpp` | API 实现、CRT 校验、kernel 入队 |
| `synapse_core/synapse_graph*.cpp` | 图捕获 / 执行 |
| `synapse_backend/low_level_driver/runtime.cpp` | 设备发现、真机/模拟分派 |
| `synapse_backend/low_level_driver/driver_device.cpp` | 真机（hlthunk）路径 |
| `synapse_backend/low_level_driver/simulator_loader.*` | 模拟器 dlopen 与函数指针表 |
| `synapse_backend/low_level_driver/simulator_ops.hpp` | 模拟器操作封装 |
| `synapse_backend/utils/chip_arch.cpp` | TargetArch / custom kernel 库加载 |
| `dlc_runtime/dlc_runtime.cpp` | CUDA-like runtime API 实现 |
| `dlc_thunk/libhlthunk.c` | 用户态驱动（→ `libhl-thunk.so`） |
| `synapse_perf/` | profiler（`syn_perf`，Chrome Tracing JSON） |
| `cltech_python/` | Cython 绑定（`cltech`），当前未安装 |

---

## 6. 环境变量速查

| 变量 | 值 / 含义 |
|---|---|
| `DLC_TPU_VERSION` | `2` = TYD（本机）；`1`=DLC，`3`=HHP。编译期/运行期都要一致 |
| `LLVM_PATH` | `/root/workspace/LLVM`，构建时显式导出并检查 `build/bin/clang` |
| `LD_LIBRARY_PATH` | 核对 `/usr/local/chipltech/` 下的 `dlccl/lib`、`simulator/lib`、`synapse/lib`、`bluejay/build` 及顺序 |
| `CUSTOM_KERNEL_PATH` | `/usr/local/chipltech/synapse/lib` |
| `DLCKERNELDRIVER_PATH` | `/work/`（内核驱动 `chipltech.ko` 所在） |
| `DLC_SYN_USE_SIM` | `1` → 用 CLsim 而非真机（隐含 `DLC_SYN_BLOCKING=1`） |
| `DLC_SYN_BLOCKING` | 阻塞所有 `dlc_runtime_api` 调用 |
| `DLC_SYN_DEBUG` / `DLC_SYN_VERBOSE` | 日志；`VERBOSE=3` 打印算子参数 |
| `DLC_SKIP_VERSION_CHECK` | 验收和生产保持 `0`，先解决版本不匹配 |
| `DLC_SYN_GRAPH_CACHE` | `1` = 缓存 graph replay 的 kernel queue batch；默认 `0`，不是 graph capture 开关 |
| `VLLM_PLUGINS` | GLM 生产必须为 `dlc,dlc_patches` |
| `VLLM_USE_DLC_COL_MAJOR_MATMUL` | `1` = 使用适配 checkpoint 的 column-major linear 路径 |
| `PYTORCH_DLC_ALLOC_CONF` | `expandable_segments:True`；缓解 Mamba/MLA 交错分配碎片 |
| `VLLM_LOGGING_LEVEL` | 生产默认 `INFO`，避免 DEBUG 日志淹没 |
| `DLC_SIM_ENHANCED_*` / `DLC_SIM_ENABLE_*` | 模拟器各类调试打印（见 `CLsim/docs/environment.md`） |

启动脚本、交互 shell 和 worker 可能继承不同环境。复测时显式设置关键开关并记录实际值。

---

## 7. 运行环境和产物核实

### 7.1 先确认进程会加载哪一套

本机 `.venv` 为 Python 3.10.12，Transformers 5.18.0。默认 editable 路径指向顶层 `pytorch/`、`vllm/`、`vllm-cl/`、`torchaudio-2.5/` 和 `torchvision/`。从 `/tmp` 用绝对路径检查默认环境，见 [README](README.md)。在工作区根目录直接执行 `python -c`，同名目录可能遮蔽 editable 模块，表现为 `__file__` 为 `None` 或缺少 `__version__`。

集成目录的 `env.sh` 提供 `WS`、`I`、`run_python`、`run_tests` 并设置 B 源码路径、离线模式、插件和 pytest 选项。仅在子 shell 中加载，避免影响其他任务。

```bash
(
  set -e
  cd /root/workspace/data/glm53-integration
  source ./env.sh
  python -B - <<'PY'
from importlib.util import find_spec
import torch
print(torch.__version__, torch.version.git_version, torch.dlc.is_available())
print("MegaKDA", hasattr(torch, "dlc_kda_fused_chain"))
for name in ("torch", "vllm", "vllm_cl"):
    print(name, find_spec(name).origin)
PY
)
```

- **A 发布源码** 在上述子 shell 中设置 `export PYTHONPATH="$WS/vllm:$WS/vllm-cl"`。
- **B 集成源码** 使用 `source ./env.sh` 设置的 `"$I/vllm:$I/vllm-cl"`。C++ 扩展来自工作树本地构建，修改原生代码后需更新扩展。
- **B 整模验收包** 使用 `export PYTHONPATH="$I/vllm:$I/wheels/144d06c2c0/legacy/unpacked"`。实际运行还需核对 worker 的 `/proc/<pid>/maps` 和动态库散列。
- **插件模式** 位于 `$I/plugin-env`，Python 3.11、PyTorch 2.14.0+cpu、torch-cl 和 PrivateUse1。只做了构建、加载及注册验证，不能替换上述 CPython 3.10 的整模环境。

### 7.2 区分提交号、版本文件和加载库

整模使用的 `torch 2.5.0` 报告 `torch.version.git_version=7e97a4a4e1`，已提供 `torch.dlc_kda_fused_chain`。该版本的 `aten/src/ATen/native/dlc/KdaRecurrentDecode.cpp` 与 `feature/megakda@f84b648829` 一致。没有用这个特性分支整库重编后重跑整模。Sparse Attention 的实际分发还依赖 `libtorch_dlc.so` 和 kernel 导出的配套符号，单看版本文件不足以确认兼容性。

插件改名和提交信息调整前为 `integration/glm53flash@144d06c2c0`，之后为 `qingluo_feat_306_261214@a64e08775c`。18 笔提交逐一比对过文件树。旧引用保存在本地 `refs/backup/glm53flash/issue-306-before-reword`。12 月 14 日的文档、wheel 文件名和日志保留原始编号。按当前 HEAD 计算路径的 `tools/verify-wheels.py`、`tools/offline_model.sh` 和 `GLM_WHEEL=1` 会查找新目录，复用旧产物时要显式选定已验收版本。

```bash
(
  set -e
  cd /root/workspace/data/glm53-integration
  git -C vllm-cl diff --exit-code 144d06c2c0 a64e08775c
  sha256sum -c logs/loaded-sha256.txt
  sha256sum -c logs/eval-sha256.txt
  for mode in legacy plugin; do
    (cd "wheels/144d06c2c0/$mode" && sha256sum -c SHA256SUMS)
  done
)
```

核查时两套 wheel 和散列清单均通过。`logs/loaded-sha256.txt` 包含已安装的库、两套源码扩展、隔离构建的 W8 库及部分输入文件。替换库后应另存新清单，保留原记录用于对照。

## 8. GLM-5.3-Flash 迁移和验证

### 8.1 按职责找源码

模型 `/data/models/GLM-5.3-Flash-Mix` 使用 `glm5_next`，45 层、hidden 4096，34 层 KDA、11 层 sparse MLA（3、7、11 至 43，每隔 4 层）。`index_kpool=4`、`index_topk=2048`、`index_n_heads=32`。原始权重为 120 个分片，约 178.81 GiB。

B 插件基于主线按功能迁入发布版实现。发布插件 122 个文件中 92 个迁入、22 个拆分、4 个已有主线实现、4 个明确排除。无需把 release 的全部提交再次合入。下表路径相对 `data/glm53-integration/vllm-cl/vllm_cl/`。

| 功能 | 源码入口与关键约束 |
|---|---|
| 插件加载 | `platform.py`、`patch/__init__.py`、`patch_import_manifest.yaml`。避免在通用插件加载时递归解析平台 |
| 模型、投影及量化 | `patch/models/patch_glm5next.py`、`ops/awq_marlin.py`、`_custom_ops.py`。保留 AWQ MoE 主机侧布局还原和反量化回退 |
| 分组缓存 | `patch/patch_engine_core.py`、`kv_cache/glm53_layout.py`、`kv_cache/grouped.py`、`kv_cache/zeroer.py`。先协商布局再探测显存，按组和物理页号清零。普通模型保留共享池 |
| KDA 和 checkpoint | `patch/models/glm5_kda.py`、`patch/patch_kda.py`、`worker/kda_checkpoint.py`。保持重排、填充、前缀导出与候选状态页一致 |
| 稀疏 MLA 与 KPool | `attention/sparse_mla.py`、`kpool_speculative.py`、`kpool_worker_slots.py`。覆盖 append、select、槽位刷新和部分接受后的回滚 |
| MTP、图和归档 | `patch/mtp_groups.py`、`worker/dlc_model_runner.py`、`worker/fused_decode*.py`、`worker/kda_offload.py`。按层和 backend 路由，区分同步与异步调度 |

### 8.2 运行配置和回退

完整 TP8 命令见 [README](README.md)。验收服务监听 `127.0.0.1:18953`，旧发布指南示例使用 `18005`。先用 `cltech_smi` 和 `ss -ltn` 检查资源，再为本次实验选择端口和新的结果前缀。

| 场景 | 设置和验证依据 |
|---|---|
| V1、TP8 | BF16，`block_size=256`，上下文和预填充预算均为 4,096，64 个并发槽，显存比例 0.80，前缀间隔 256，`mamba_cache_mode=align`，MTP3。清除 `DLCCL_ALGO`，设置 `DLCCL_ORDERED_BF16_ALLREDUCE=1` |
| Decode 图 | `FULL_DECODE_ONLY`，预填充走 eager。`DLC_MTP_DRAFTER_CUDAGRAPH=1` 和 `DLC_MTP_PROPOSER_CUDAGRAPH=1` 管理草稿图。`DLC_FUSED_DECODE_GRAPH=1` 的 V1 整步重放要求同步调度，无 logprobs 请求检查 `Fused decode graph replay active` |
| 单层融合 | `VLLM_DLC_KDA_FUSED_CHAIN=1`，要求 PyTorch #2373 和匹配 kernel。`[fused-chain] enabled` 可在捕获时打印，不能据此判断整步图已重放。设为 0 后重启可走分段路径 |
| TP4 归档 | 另启进程，`DLCCL_ALGO=Ring`、`DLCCL_ORDERED_BF16_ALLREDUCE=0`、`DLC_KDA_STATE_OFFLOAD=1`、同步调度、前缀缓存。完整参数见插件 `docs/kda_native_offload.md`。不要让 TP4 环境进入 TP8 测试 |

**MegaKDA 页表** 设 B 为含填充的请求数，W 为每行验证宽度，N 为 B × W。卷积用第 0 列，递推按接受长度减一选列。等宽、完整的验证批才使用融合。默认传 `[B,N]`，超过 128 列提前转分段。仅在已核实支持 `[B,W]` 的 kernel 上启用 `VLLM_DLC_KDA_COMPACT_PAGES=1`。发布库 `e810ad0bd` 支持紧凑格式，隔离验证的 kernel `8a36ab1af` 只支持完整格式。更换 kernel 后需重新核实。发射后出错直接报错，避免第二次写状态。

**容量与回退** TP8 上述配置下，B 的 token 池含 1,025 块（含空页），KDA 896 块，Tail 65 块，可用 token 容量 262,144。以最紧张的物理组和当次空闲量为准，旧单池的 171K 上限不适用于当前分组布局。变更页表、调度器、缓存布局或版本组合前，排空请求、退出所有相关进程，再重建 KV、KDA 状态和图。原发布版用于恢复原业务配置，仍有共享池耗尽重试和独立池统计方面的已知问题。

### 8.3 测试选择与结论边界

- 先看 [12 月 14 日验收报告](work-docs/glm53flash/GLM-5.3-Flash_vLLM与vllm-cl迁移验收报告_2026-12-14.md)、[迁移方案](work-docs/glm53flash/GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md) 和 [逐文件核对表](work-docs/glm53flash/GLM-5.3-Flash_vllm-cl迁移核对表_2026-12-14.md)。报告中的 PR 状态和提交号以验收当天为准。
- CPU 定向回归入口为 `$I/tools/cpu-all.sh`。设备回归在设备可用时使用 `$I/tools/devtests.sh`，查看 `logs/cpu-list`、`logs/dev-list` 及报告中的追加用例。验收时 CPU 1,105 通过、8 跳过，设备 869 通过、1 跳过。不要把有交集的批次累加。
- 验证分组、填充和页表时优先看 `tests/test_glm53_grouped_cache.py`、`tests/test_group_owned_zeroing.py`、`tests/test_glm53_gdn_padding.py` 和 `tests/test_glm53_megakda.py`。主线协议与紧凑页表分别在匹配库上通过 12 项专项用例。
- [整模对照脚本](work-tests/glm53-flash/verify_glm53_migration.py) 的 `run` 需要独立进程、TP8 和 `data/aime2026/train.parquet`。`compare` 只读取已有结果，命令见 README。`inproc` 为开启 MegaKDA，`splitfull` 为关闭。每种模式 A/B 都是短请求 61/61、AIME 生成序列 30/30 相同。答对数分别为 21 和 17。不要将固定批次等价扩大到在线自由入批、不同开关或未验证的 V2 整模。
- V1 为已测整模路径。V2 本机缺少 Triton driver，只验证了组件及组合图。16K/32K 测试各生成 8 token，用于核查分块预填充。TP4 归档的前缀恢复和 Qwen3.6 共享池另有实测。
- 早期 [服务指南](work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_模型服务使用指南_2026-10-23.md)、[Graph 捕获](work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_Graph捕获验证_2026-10-22.md)、[KPool 性能量化](work-docs/glm53flash/vllm-cl/docs/glm5_flash/KPool_09_select_topk_性能量化_2026-10-22.md) 保留历史配置与性能口径。当前对照数据以迁移验收报告为准。

## 9. 常见问题排查入口

| 现象 | 先查 |
|---|---|
| `CRT TargetArch mismatch` 或 RT ABI 不匹配 | 读四份 hex 的头和 `dlc_crt.rtabi`，确认 clang、运行时、kernel 来自匹配构建。诊断真机可设 `DLC_SYN_VERBOSE=1`，检查 `RT ABI compatible`。纯模拟器会跳过该检查 |
| `import torch` 找不到动态库 | 检查所选解释器、`torch/lib/`、`LD_LIBRARY_PATH` 和实际解析的 `.so`，确认影响范围后再重编 |
| `vllm` 或 `torchvision` 缺属性 | 从 `/tmp` 复查 `find_spec(...).origin`。如报 `libcudart.so.13`，检查是否装入 CUDA 版媒体依赖 |
| 设备不可用 | 查看 `/dev/cltech*`、`lsmod`、sysfs 的 `version`、`api_version` 和 `device_init_flag`。同时检查 `DLC_SYN_USE_SIM` |
| 推理一直 running | 核实服务、worker、设备占用和日志，查 `/usr/local/chipltech/cl_tools/CsrAccess/peek.sh -s status -t N` 与 `peek_stuck.sh -t N`。不要在共享任务仍在运行时重置设备 |
| GLM 输出全 `!` 或 NaN | 见 [NaN SOP](work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_NaN问题排查总结与SOP_2026-10-22.md)。核对 `kda_state_pool.h` 的 gather/scatter 是否用 64 位地址，warmup 后 sparse MLA 的 block 0 是否清零。历史故障只修前者时首个 NaN 从第 0 层移到第 3 层 |
| 仅图模式报错 | 核对 `query_start_loc` 是否覆盖填充行、KPool 持久槽位和重放前的元数据。对照 eager 时移除图配置并加 `--enforce-eager` |
| MegaKDA 请求元数据断言 | 先检查实际 kernel、页表宽度、卷积池行数及接受长度。不要在未知 kernel 上试开紧凑格式 |
| DLCCL all-to-all 报 invalid argument | 核对每个 peer 的物理行跨度与对齐。参见 [#2361 复现记录](work-docs/pytorch/issue_dlccl_alltoall_alignment.md) |

## 10. 根仓库与协作

根仓库 `git@github.com:qingluo411/workspace.git` 是个人工作环境。日常工作统一使用本地 `main`，直接在该分支提交，不按任务另建分支。各嵌套仓库保留各自的分支和协作流程。

`repos.yaml` 只列工程职责与来源。核心组件在根 `.gitignore` 内，`torchaudio`、`torchaudio-2.5`、`torchvision` 是索引中的历史 gitlink，根目录没有 `.gitmodules`。

### 10.1 文档、测试与本地产物

- `work-docs/glm53flash/` 归档 GLM 设计、发布资料、`pr/` 草稿与验证记录。`work-tests/glm53-flash/` 存放评测、压测和回放源码。原始归档不搬回插件发布分支。插件内的 `docs/mtp_dlc_graph.md` 和 `docs/kda_native_offload.md` 是随代码维护的使用说明。
- `work-docs/` 还包含 `async-d2h`、`fp8_kvcache`、`hy4-preview`、`kimi-k3-int4` 和 `pytorch`。`work-tests/` 另有 `mtp`、`async-d2h`、`fp8_kvcache`、`kimi_k3`、`chiptest_round4_basic`。单卡 HBM 测试先读 [D2D 核查说明](work-tests/chiptest_round4_basic/README.md)，区分原基线、独立 `copy_` 和已修订的基准仓库。
- 根仓库按 [文档规则](work-docs/.gitignore) 和 [测试规则](work-tests/.gitignore) 追踪纯文档、源码及必要静态资源。日志、测量数据、trace、张量和归档包留在本机。按路径检查 `git status --short`、`git check-ignore -v` 和 `git ls-files`，避免批量添加 capture/results/reports 或嵌套仓库。
- `data/` 包含 AIME 输入、GLM 集成和 chiptest 工作树。`AstrBot/` 独立维护。根目录下的 `chiptest_round4_basic/` 是独立仓库，已按完整路径忽略。根仓库只管理 `work-tests/chiptest_round4_basic/` 下的说明和独立检查脚本。
- 迁移方案第 9 节保留验收提交与 PR #308 的编号映射。已提交的 MegaKDA 与 GLM 插件需求参见第 0 节的 GitHub Issue，旧版迁移草稿只供追溯。

### 10.2 Git 与 GitHub

以下团队规范适用于 ChipLTech 组件仓库。个人 workspace 根仓库直接使用 `main`，提交信息简要说明改动即可，无需绑定团队 Issue。

在组件仓库中按本机 [Git 与 GitHub 协作最佳实践](Git%20与%20GitHub%20协作最佳实践.md) 和目标仓库模板操作。使用真实 Issue 编号，分支格式为 `<花名>_<type>_<issue-number>_<YYMMDD>`，日期取创建日。提交首行为 `<type>: #<issue-number> <简短英文动词短语>`，建议不超过 72 字符。跨仓库引用写清仓库名，避免把 PyTorch #2373 当成插件自己的编号。

组件开发以远端最新默认分支为基线。检查本地修改、是否已推送和其他工作树后，再按协作规范同步。发布对照快照保持固定。推送前在目标仓库核查 `git status -sb`、`git diff --check origin/main...HEAD`、提交范围、工作流要求和测试结果。一个 PR 对应一个 Issue，未获明确授权时不创建 PR。
