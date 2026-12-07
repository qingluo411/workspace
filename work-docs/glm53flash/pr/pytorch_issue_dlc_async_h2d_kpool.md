# [DLC] 异步 H2D 未使用调用方 stream/device，且 KPool slot 校验默认开启导致图捕获不安全

## 背景

GLM-5.3-Flash 在 DLC 上以 V1 runner + `FULL_DECODE_ONLY` 图捕获运行，decode 路径大量依赖
异步 H2D（metadata、slot mapping、KPool slots 等）。近期发现两类问题：

1. `handle_h2d_copy` 的异步分支把拷贝提交到 ATen 线程池执行，但**没有继承调用方的
   current stream / device**；
2. KPool slot mapping 的 host 侧校验（含 D2H + host 同步）**默认开启**，在 graph capture
   路径上不安全，且每步都有额外 D2H 开销。

## 问题描述

### 1. 异步 H2D 丢失调用方 stream 与 device guard

`aten/src/ATen/native/dlc/Copy_cpu.h::handle_h2d_copy`

- 线程池任务里直接在“当前线程”的 stream 上发起拷贝；调用方可能在非默认 stream 上，
  导致 H2D 与调用方后续 kernel **没有顺序关系**，偶发读到未完成的拷贝结果；
- 其中一条分支的 `DLCGuard device_guard(currentDeviceIdx)` 位于 lambda 末尾
  （工作执行完之后才构造），实际拷贝期间没有 device guard，多卡场景下可能落到错误设备；
- 表现为：异步 H2D 数据偶发不一致（元数据/KPool slot 类请求），难以稳定复现。

### 2. KPool slot mapping 校验默认开启

`aten/src/ATen/native/dlc/FusedOps.cpp::kpool_slot_mapping_checks_enabled`

- 校验逻辑需要把 slot mapping 拷回 host 并同步，属于 host-synchronizing 操作；
- 在 graph capture 期间会打断捕获（D2H + 同步不允许出现在捕获图中）；
- 正常推理时每步都产生额外 D2H 与同步开销；
- 需要保留一个显式开关，供排查 slot mapping 数值问题时临时打开。

### 3. fused EH norm 注释误导（顺带修正）

`aten/src/ATen/native/dlc/Normalization.cpp::dlc_fused_eh_norm_bf16`

原注释称“原样传递输入描述符，kernel 不写输入”，但 `KernelDesc` 的 contiguous 输入路径
在行 stride 视图不是 dlc-contiguous 时**会物化一份连续拷贝**。注释与实现不符，容易误导
后续调用方对性能/别名的预期。

## 影响面

- 异步 H2D：所有走 async copy 的 H2D（含图捕获期间的 metadata 更新）；
- KPool：所有开启 KPool 的 GLM decode 步（每步多一次 D2H + 同步），以及图捕获；
- 不影响同步 H2D、D2H 路径与纯 CPU 回退。

## 期望行为

1. 异步 H2D 在**调用方的 stream** 上执行，并在整个后台任务期间持有正确的 device guard；
2. KPool slot mapping 校验默认关闭，仅在显式设置 `DLC_KPOOL_SLOT_MAPPING_CHECK=1`
   （空字符串视为关闭）时开启，供调试使用；
3. fused EH norm 的注释与 `KernelDesc` 实际行为一致。

## 验收标准

- 非默认 stream 上连续发起 async H2D + 依赖 kernel，结果与同步路径逐元素一致（多次重复稳定）；
- `FULL_DECODE_ONLY` 图捕获在 KPool 开启时不再因 D2H/同步失败；
- 设置 `DLC_KPOOL_SLOT_MAPPING_CHECK=1` 时校验恢复生效，`=0`/空值时跳过；
- decode 步不再有额外的 KPool D2H 同步开销（对照 kernel/Host profiler）。

## 参考

- 修复分支：`fix/dlc-kpool-async-h2d`（基于 main）
- 相关提交：`f3c5f2cdbb`、`f84eb964e2`、`f7e7cb59fd`
