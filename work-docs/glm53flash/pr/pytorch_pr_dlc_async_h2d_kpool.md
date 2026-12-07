# fix(dlc): run async H2D on caller stream and disable KPool slot checks by default

## 摘要

修复 DLC 异步 H2D 未继承调用方 stream/device 的竞态，并把 KPool slot mapping 的
host 侧校验改为默认关闭（显式环境变量开启），避免其 D2H + 同步打断图捕获、增加
每步开销；同时修正 fused EH norm 的误导性注释。

## 改动明细

### `aten/src/ATen/native/dlc/Copy_cpu.h` — async H2D 使用调用方 stream

- 入队前记录 `caller_stream = getCurrentDLCStream(currentDeviceIdx)`；
- 线程池任务内统一持有 `DLCGuard` + `DLCStreamGuard(caller_stream)`，保证拷贝与
  调用方后续 kernel 在同一 stream 上保序、且在正确设备上执行；
- 修正原实现中 `DLCGuard` 位于 lambda 末尾（工作完成后才构造）的问题。

### `aten/src/ATen/native/dlc/FusedOps.cpp` — KPool 校验默认关闭

- `kpool_slot_mapping_checks_enabled()` 默认返回 `false`；
- 仅当 `DLC_KPOOL_SLOT_MAPPING_CHECK=1` 时开启；`0`/`f`/空字符串均关闭；
- 原因：校验需要 D2H + host 同步，不能出现在 graph capture 中，且每步有额外开销。

### `aten/src/ATen/native/dlc/Normalization.cpp` — 注释修正

- 说明 `KernelDesc` 的 contiguous 输入路径在行 stride 视图非 dlc-contiguous 时会
  物化连续拷贝，kernel 本身不改写输入。

## 动机

- 异步 H2D 的 stream/device 缺失会造成偶发数据不一致，且难以定位；
- KPool 校验默认开启与 `FULL_DECODE_ONLY` 图捕获冲突，并带来可观测的每步 D2H 开销。

## 测试

- 基于 main（`774a449761`）cherry-pick 三笔提交，无冲突；
- 待补：pytorch 重新编译 + 非默认 stream 的 async H2D 一致性用例；
  图捕获 + KPool 开启的 capture 回归；`DLC_KPOOL_SLOT_MAPPING_CHECK=1/0/空` 三种取值验证；
- 该组合此前已在 release 验证分支上使用，未见回归。

## 兼容性与回滚

- 行为变化：KPool 校验默认关闭（需要时用环境变量打开），无 API 变更；
- 回滚：单独 revert 本 PR 即可，无数据/权重格式影响。
