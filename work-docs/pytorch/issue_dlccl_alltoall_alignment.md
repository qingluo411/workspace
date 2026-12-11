---
name: Bug report
about: 报告可复现的问题
title: "[Bug] DLC alltoall_base 按逻辑字节切分带行填充的 tensor，导致合法分片触发 512B 对齐错误"
labels: bug
assignees: ''
---

## 背景

DLCCL 在提交 native P2P 前检查传输长度和地址对齐后，`test_alltoall_ops_with_dlcfree_race` 在原始 `(1000, 1000)` 输入上报错。将形状改为 `(world_size * 256, 1024)` 可以通过。原测试用于覆盖通信提交与 `empty_cache()` 之间的内存生命周期，本次错误在提交通信时就可以触发。

## 复现环境

- 单机 TYD，4 个 rank，每个 rank 使用一张卡。修复后另在 8 卡验证。
- PyTorch DLC 修复前基线为 `main@154a4280adce`，DLCCL 为 `38c004e89828`，内核驱动为 `v26.2.19`。
- Python 3.10，Ray 分布式测试入口为 `test_tpu/run.py`，数据类型为 FP32、BF16。

## 复现步骤

1. 在已加载上述 DLCCL 的环境中使用修复前的 PyTorch 构建。进入 PyTorch 仓库，确认 `test_tpu/test_dist/test_dlccl_ops.py` 中的竞态用例使用 `(1000, 1000)`，输入和输出 split 列表均为空。
2. 按测试文件开头的说明，在空闲的单机 4 卡上启动 Ray。将示例网卡名替换为测试机实际使用的接口。

   ```bash
   export DLCCL_SOCKET_IFNAME=ibs39f0
   export DLCCL_IB_DISABLE=0 DLCCL_IB_GID_INDEX=0 DLCCL_ALGO=Ring
   ray start --head --num-gpus=4
   ```

3. 执行定向用例。启用了 Ray token 认证的环境需为 driver 设置 `RAY_AUTH_MODE=token`。检查各 rank 的 `Failed` 计数，测试结束后用 `ray stop` 关闭本次启动的集群。

   ```bash
   python test_tpu/run.py test_alltoall_ops_with_dlcfree_race
   ```

## 期望结果

以 4 卡为例，每个源 rank 沿第 0 维切出 4 个 `(250, 1000)` 分片。目标 rank `d` 的第 `s` 个输出分片应逐元素等于源 rank `s` 的第 `d` 个输入分片。在提交后执行 `empty_cache()`，再调用 `work.wait()`，上述结果仍应成立。

## 实际结果

4 卡上调用 `pg.alltoall_base(output, input, [], [], opts)` 返回 `DLCCL Error 4: invalid argument`。当前 DLC 构建把等分 alltoall 展开为一组 `dlcclSend` 和 `dlcclRecv`。`torch/csrc/dlc/dlccl.cpp` 中的 `all2all_single_equal_split()` 以 `input.numel() / world_size` 作为每个 peer 的元素数，以 `input.nbytes() / world_size` 作为指针步长。对于该 tensor，DLC 在 HBM 中把每行 1000 个元素补齐到 1024 个。

| 类型 | 旧代码传给每个 peer 的长度 | 对 512 取余 | 250 个完整物理行的跨度 |
|---|---:|---:|---:|
| FP32 | 1,000,000 B | 64 B | 1,024,000 B |
| BF16 | 500,000 B | 288 B | 512,000 B |

旧长度违反 native P2P 的 512B 长度要求。即使 tensor 基址已经对齐，沿逻辑步长计算的 peer 1 起点也会落在错误的物理位置。改为宽度 1024 后，逻辑行宽与物理行宽相同，每个 peer 恰好取得 256 个完整行，因此绕开了问题。

## 影响范围与严重等级

建议严重等级为**高**。使用 DLCCL 后端的 `alltoall_base` 和上层 `torch.distributed.all_to_all_single` 会受到影响。已复现的影响是合法通信请求失败。显式 split 路径同样按逻辑位移切原始指针，需要覆盖短分片、非零 storage offset 和收发端物理布局不同的情况。

## 日志、堆栈或最小复现

以下为修复前 4 卡 Ray 运行的错误节选。

```text
world_size: 4  gpu_numbers: [4]
  File ".../test_tpu/test_dist/test_dlccl_ops.py", line 220, in test_alltoall_ops_with_dlcfree_race
    work = dlccl_pg.alltoall_base(output, input, [], [], opts)
RuntimeError: DLCCL Error 4: invalid argument
```

## 完成定义

- [x] 修复完成。本地 PyTorch DLC 适配层按每个 peer 的逻辑元素数和 dtype 计算对齐后的传输长度。布局匹配时直接收发，其余情况在设备上打包并仅写回有效元素。通信流覆盖临时缓冲区的生命周期，coalescing 的写回排在外层 `groupEnd` 之后。DLCCL 继续执行硬件对齐检查。
- [x] 回归测试通过。`test_alltoall_ops_with_dlcfree_race` 保留 `(1000, 1000)` 和 `empty_cache()`，对 FP32、BF16 做逐元素比较。`test_alltoall_single_split_layout` 覆盖非对齐等分、含零长度 peer 的不等分、输出 view 哨兵、混合布局及 coalescing。

2026-12-11 单机 TYD 验证结果如下。计数为两个用例在各 rank 上的检查数之和。

| 配置 | 通过 | 失败 |
|---|---:|---:|
| 4 卡，单流 | 40 | 0 |
| 8 卡，单流 | 80 | 0 |
| 8 卡，多流，editable 安装 | 80 | 0 |

验证范围为本地修复和单机通信。跨节点行为和 staging 性能开销尚未验证。
