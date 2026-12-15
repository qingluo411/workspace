# DLC / TYD 自研 AI 加速芯片软件栈

这个工作区用于开发和验证 TYD 加速卡的编译器、模拟器、运行时、算子库、集合通信、PyTorch 后端和 vLLM 插件。根仓库维护构建脚本、工程索引、测试和项目记录。各组件有独立的 Git 历史。

**2026-12-15 快照** · GLM-5.3-Flash-Mix 已在未经修改的 `vllm/main` 上通过 V1 整模对照。模型适配集中在 `vllm-cl`，原发布目录保留供复测和回退。插件和 PyTorch 的改动均已推送，尚未进入各自的 `main`。

| 任务 | 入口 |
|---|---|
| 了解硬件、软件栈和构建依赖 | [工程清单](repos.yaml) · [开发与排障速查](AGENTS.md) |
| 跟进 GLM 插件适配 | [vllm-cl Issue #306](https://github.com/ChipLTech/vllm-cl/issues/306) · [PR #308](https://github.com/ChipLTech/vllm-cl/pull/308) |
| 跟进 PyTorch MegaKDA | [PyTorch Issue #2373](https://github.com/ChipLTech/pytorch/issues/2373) · [PR #2374](https://github.com/ChipLTech/pytorch/pull/2374) |
| 查看测试与性能 | [迁移验收报告](work-docs/glm53flash/GLM-5.3-Flash_vLLM与vllm-cl迁移验收报告_2026-12-14.md) · [发布版压测方法](work-tests/glm53-flash/README.md) |
| 查找其他项目 | [设计与排障记录](work-docs/) · [测试脚本](work-tests/) |

文中的路径相对 `/root/workspace`。本机的 `data/` 包含额外工作树、wheel 和测量结果。12 月 14 日迁移材料、整模对照脚本和单卡 HBM 核查说明尚未随根仓库提交，单独克隆时这些链接可能不可用。

## 先选对工作目录

原发布组合 **A** 和主线集成组合 **B** 同时存在。修改 GLM 插件请进入 **`data/glm53-integration/vllm-cl/`**。两个仓库分别使用 Git worktree 隔离代码，切换对照环境无需在原目录执行 `git switch`。

| 用途 | 工作目录 | 分支或基线 | 提交 |
|---|---|---|---|
| A · 发布版引擎 | `vllm/` | `release-glm53flash` | `0f1c922d72` |
| A · 发布版插件 | `vllm-cl/` | `release-glm53flash` | `8877152a5d` |
| B · 主线引擎 | `data/glm53-integration/vllm/` | `origin/main` 的固定快照，detached HEAD | `d9af2e9ffa` |
| B · 集成插件 | `data/glm53-integration/vllm-cl/` | `qingluo_feat_306_261214`，基于 `origin/main@de10c4bd` | `a64e08775c` |
| PyTorch 接口 | `pytorch/` | `feature/megakda`，基于 `origin/main@2b4b464864` | `f84b648829` |

- **vLLM** 主线无需额外提交。插件分支有 18 笔提交，对应 PR #308。PyTorch 的单笔提交对应 PR #2374。PR 评审和 CI 状态以 GitHub 为准。
- **验收产物** 使用 12 月 14 日的旧分支名 `integration/glm53flash` 和提交 `144d06c2c0`。按 #306 重写提交信息后，18 个提交的文件树逐一相同。验收 wheel 和日志继续使用旧编号，不能直接用新 HEAD 拼出已有产物路径。
- **底层依赖** 整模对照使用已安装的 PyTorch 2.5.0 和发布 kernel。PyTorch PR 只包含 MegaKDA 绑定。Sparse Attention 和配套 kernel 由 kernel 团队推进，Profiler idle gap 单独跟进。更换整套主线二进制后需重新做端到端验证。

```bash
cd /root/workspace
bash helper/check_status.sh --offline
git -C vllm worktree list
git -C vllm-cl worktree list
git -C data/glm53-integration/vllm-cl status -sb
git -C data/glm53-integration/vllm-cl log --oneline origin/main..HEAD
```

## 从硬件到推理服务

| 层次 | 工程 | 用途 |
|---|---|---|
| 编译和模拟 | `LLVM/`、`CLsim/` | 编译 DLC 指令，生成 TYD CRT，提供指令级模拟。旧 `DLCsim/` 留作回滚参考 |
| 驱动和运行时 | `DLCSynapse/` | 用户态驱动、设备管理、内存、图捕获与重放、profiler。内核模块位于工作区外 |
| 算子和通信 | `DLC_Custom_Kernel/`、`DLC_CL/` | AOT 算子库 `libcustom_dlc_perf_lib.so` 和集合通信库 `libdlccl.so` |
| 框架 | `pytorch/`、`torchaudio-2.5/`、`torchvision/` | `torch.dlc`、`device="dlc"` 及匹配的媒体依赖 |
| 推理 | `vllm/`、`vllm-cl/` | 通用引擎及 DLC 平台、模型、缓存、调度和图执行插件 |

本机有 8 张 TYD，设备节点为 `/dev/cltech0` 至 `/dev/cltech7`。驱动为 `v26.3.7`，API 为 26，clang 和系统 CRT 的 RT ABI 均为 `4.0.0`，四个 CRT 镜像头均为 `0TYD`。设备占用和端口状态请在运行前实时检查。

默认虚拟环境为 `.venv`，使用 Python 3.10.12、PyTorch 2.5.0、Transformers 5.18.0、torchaudio 2.5.0+dlc 和 torchvision 0.19.0+dlc。默认 editable 安装指向顶层源码目录。当前 `torch.version.git_version` 是 `7e97a4a4e1`，与 PyTorch 工作树 HEAD 不同。定位版本问题时同时记录模块路径和实际加载的动态库。

### 只读检查

从中立目录执行，避免根目录下的 `vllm/`、`torchvision/` 被 Python 误识别为同名命名空间包。

```bash
(
  cd /tmp || exit 1
  unset PYTHONPATH
  /root/workspace/.venv/bin/python -B - <<'PY'
from importlib.util import find_spec
import torch, torchaudio, torchvision
print(torch.__version__, torch.version.git_version, torch.dlc.is_available())
print(torchaudio.__version__, torchvision.__version__)
for name in ("torch", "vllm", "vllm_cl"):
    print(name, find_spec(name).origin)
PY
)
cat /sys/devices/virtual/chipltech/cltech0/{version,api_version}
cat /usr/local/chipltech/simulator/lib/dlc_crt.rtabi
/root/workspace/LLVM/build/bin/clang --version | grep 'DLC RT ABI'
```

## GLM-5.3-Flash-Mix

模型目录为 `/data/models/GLM-5.3-Flash-Mix`。45 层中有 34 层 KDA 线性注意力和 11 层稀疏 MLA。模型使用 AWQ 混合精度权重和 KPool 索引，`index_kpool=4`、`index_topk=2048`。插件按缓存组管理物理页，在投机解码部分接受或拒绝时同步处理 KDA 状态和 KPool 回滚。

### 复现本机集成版服务

下例使用 **B 的主线引擎和已验收的 Python 3.10 wheel 解包目录**。启动前用 `fuser /dev/cltech[0-7]` 和 `ss -ltn` 确认 8 张卡和本机端口 18953 可用。命令在子 shell 以前台方式运行，不修改系统安装。仅对已信任的本地模型启用 `--trust-remote-code`。

```bash
(
  set -e
  cd /root/workspace/data/glm53-integration
  source ./env.sh
  wheel="$I/wheels/144d06c2c0/legacy/unpacked"
  test -f "$wheel/vllm_cl/kv_cache/grouped.py"
  export PYTHONPATH="$I/vllm:$wheel"
  unset DLCCL_ALGO DLC_KDA_STATE_OFFLOAD VLLM_DLC_KDA_COMPACT_PAGES
  export DLC_SYN_USE_SIM=0 DLC_SKIP_VERSION_CHECK=0
  export VLLM_PLUGINS=dlc,dlc_patches VLLM_USE_DLC_COL_MAJOR_MATMUL=1
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
  export DLC_SYN_GRAPH_CACHE=1 DLC_SYN_COPY_ASYNC=O3 DLCCL_ORDERED_BF16_ALLREDUCE=1
  export DLC_MTP_DRAFTER_CUDAGRAPH=1 DLC_MTP_PROPOSER_CUDAGRAPH=1
  export VLLM_DLC_KDA_FUSED_CHAIN=1 DLC_FUSED_DECODE_GRAPH=1
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
  "$WS/.venv/bin/vllm" serve /data/models/GLM-5.3-Flash-Mix \
    --served-model-name GLM-5.3-Flash-Mix --language-model-only --dtype bfloat16 \
    --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 64 \
    --block-size 256 --tensor-parallel-size 8 --gpu-memory-utilization 0.80 \
    --enable-prefix-caching --prefix-cache-retention-interval 256 --mamba-cache-mode align \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kernel-config '{"enable_jit_warmup":false}' \
    --trust-remote-code --host 127.0.0.1 --port 18953
)
```

在另一终端运行 `curl -fsS http://127.0.0.1:18953/health`。如需改用源码，去掉 `wheel=...` 和 `test -f ...` 两行。测试 B 时将上面的 `PYTHONPATH` 改为 `"$I/vllm:$I/vllm-cl"`，并确认本地 C++ 扩展与源码匹配。复测 A 使用 `"$WS/vllm:$WS/vllm-cl"`。切换时先排空请求，退出原服务的所有 worker，再重新建池和捕获图。

- **V1 路径** 预填充使用 eager，解码采用 `FULL_DECODE_ONLY`。`DLC_SYN_GRAPH_CACHE` 缓存重放队列。整步融合图还要求同步调度，单独验证时加 `--no-async-scheduling`，发送不带 logprobs 的请求并检查重放日志。
- **MegaKDA** 单层融合可独立关闭，设置 `VLLM_DLC_KDA_FUSED_CHAIN=0` 后重启。默认完整页表适配已测两套 kernel。切换到紧凑页表前要核实 kernel 支持，误用可能触发设备断言。
- **容量与 TP4** 上述 TP8 配置实测可用容量为 262,144 token。长提示另用 36,864 上下文、8 个并发槽做过 16K 和 32K 分块预填充。TP4 归档另用 Ring 和独立预算。各组容量由当次可用显存和布局决定，旧发布版的单池公式不适用于分组池。

### 12 月 14 日验收结果

| 场景 | A、B 对照结果 |
|---|---|
| 固定批次，MTP3 | MegaKDA 开、关分别对照。每种模式 61/61 条短请求的生成 token 和 logprob 一致 |
| AIME 2026 | 同一开关下 30/30 题生成序列一致。开启时双方均为 21/30，关闭时均为 17/30，分别有 14、16 题达到长度上限 |
| TP8 短请求，开启融合 | 单请求吞吐 A 60.28、B 61.73 tok/s。8 并发 A 160.01、B 160.41 tok/s。每档预热后测 3 次取中位数 |
| TP4 与其他模型 | KDA 归档及恢复、排空释放、Qwen3.6 共享池路径完成验证 |
| 插件定向测试 | CPU 1,105 通过、8 跳过。设备 869 通过、1 跳过。两批有重叠 |

固定批次结论适用于同一开关、相同输入和相同入批顺序。在线动态入批仍观察到序列差异。V2 只验证了组件和组合图。Python 3.11、PyTorch 2.14 的插件模式仅验证构建、扩展加载与算子注册。

复核已保存的两组输出无需启动服务或占用设备。看 `Equal sequences`、`Equal full sequences` 及每批最大 logprob 差值。

```bash
cd /root/workspace
for run in inproc splitfull; do
  .venv/bin/python work-tests/glm53-flash/verify_glm53_migration.py compare \
    "data/glm53-integration/logs/A-$run" "data/glm53-integration/logs/B-$run"
done
```

## 构建与维护

- [仓库引用](repos.yaml) 记录核心工程路径、remote 和职责，不锁定版本。个人工作区的根仓库统一在 `main` 上维护，各组件仓库按各自的协作规范管理分支。媒体目录有历史 gitlink，根目录没有 `.gitmodules`，请单独核对这些检出。
- [状态脚本](helper/check_status.sh) 默认会 fetch。使用 `--offline` 只读本地引用。额外工作树用 `git worktree list` 查看。
- [全栈构建](helper/compile.sh) 按 LLVM → CLsim → DLCSynapse → kernel → DLC_CL → PyTorch → vLLM → vllm-cl 顺序重建顶层目录，会清空构建目录并更改安装。先核对分支和目标环境。设置 `CLSIM_INSTALL_PREFIX` 仅改变 CLsim 的安装位置。
- [打包脚本](helper/get_package.sh) 也会重建并安装组件，输出目标是 `wheelhouse/` 和 `helper/wheelhouse.tar.gz`。当前顶层 `wheelhouse/` 为空。GLM 验收包在 `data/glm53-integration/wheels/144d06c2c0/{legacy,plugin}/`，每套附 `SHA256SUMS`。部署还需要匹配的运行时、通信库与独立的 kernel 动态库。
- **不要用 [update.sh](helper/update.sh) 做状态检查。** 它会对多个仓库执行 `git restore .`、`git clean -fd` 和 `git pull origin main`，可能丢失本地修改。

## 项目资料与其他工作

| 用途 | 入口 |
|---|---|
| GLM 迁移和复核 | [迁移方案](work-docs/glm53flash/GLM-5.3-Flash_vLLM与vllm-cl代码迁移及合并方案_2026-12-14.md) · [122 个文件去向](work-docs/glm53flash/GLM-5.3-Flash_vllm-cl迁移核对表_2026-12-14.md) · [整模对照脚本](work-tests/glm53-flash/verify_glm53_migration.py) |
| 发布资料与排障 | [12 月发布版性能](work-docs/glm53flash/GLM-5.3-Flash_最终性能结果_2026-12-11.md) · [原发布服务指南](work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_模型服务使用指南_2026-10-23.md) · [NaN 排查 SOP](work-docs/glm53flash/vllm-cl/docs/glm5_flash/GLM-5.3-Flash_NaN问题排查总结与SOP_2026-10-22.md) · [技术文章](work-docs/glm53flash/publication/) |
| 通信与内存 | [PyTorch #2361 的 all-to-all 对齐问题](work-docs/pytorch/issue_dlccl_alltoall_alignment.md) · [异步 D2H](work-docs/async-d2h/) |
| 单卡和多卡基准 | `chiptest_round4_basic/` 是独立仓库，使用 `data/chiptest-main/pytorch/` 隔离主线测试。[单卡 HBM D2D 核查](work-tests/chiptest_round4_basic/README.md) 区分有效复制与读写合计带宽 |
| 其他模型与缓存 | [FP8 KV cache](work-docs/fp8_kvcache/) · [Hy4-preview](work-docs/hy4-preview/) · [Kimi K3 INT4](work-docs/kimi-k3-int4/) · [MTP 测试](work-tests/mtp/) |

`work-docs/` 和 `work-tests/` 保存可复用文档及源码。模型权重、日志、张量、构建目录和测试结果留在本机。`data/` 下还包含正在使用的工作树，清理前先核对路径和分支。
