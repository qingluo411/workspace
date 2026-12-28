# Hy4-flash-Mix DLC 验证脚本

隔离工作树：`data/hy4-flash/vllm`（`d9af2e9ffa` + 本地改动）与 `data/hy4-flash/vllm-cl`（`3b3ca94d` + 本地改动）。
运行前确认 `/dev/cltech0..7` 正常、无旧 worker：

```bash
cd /tmp
PYTHONPATH=/root/workspace/data/hy4-flash/vllm:/root/workspace/data/hy4-flash/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/python -B /root/workspace/work-tests/hy4-flash/smoke_dfly.py
```

- `smoke_dfly.py`：DFly 5-token 投机（HELLO 32 token / P64 32 token / 4K 8 token），
  设 `DLC_DFLY_STATS=1` 时在进程退出打印 `[DLC-DFLY]` 接受率统计。
- `smoke_dfly_batch.py`：DFly + 4 请求同批 + prefix cache 复测。
- `smoke_vl.py`：VL 图像 prefix cache 身份（同图 512 命中、换图不命中）、多图、结构化视频。
- `smoke_graph.py`：FULL_DECODE_ONLY 图生命周期（SHORT / prefix cache / chunked prefill / 4 并发）；`HY4_EAGER=1` 可跑 eager 对照。
- `smoke_wheel.py`：候选 wheel 的最小图 decode 冒烟（`PYTHONPATH` 指向隔离安装目录，期望 `[2152]*6`）。
- `smoke_longctx.py`：8K/16K/32K/64K 长上下文 chunked prefill 实测（默认 `max_num_batched_tokens=512`、
  `max_model_len=65536`，以 1 token 输出验证 prefill 正确性与耗时）。

文本无投机对照：`/tmp` 的历史脚本或把 `speculative_config` 去掉即可；注意 spec decode 会把
prefill chunk 从 512 缩到 506（scheduler 预算扣 `draft_slots`），4K 输出可能因 BF16 数值差异选到不同近 tie token。

依赖说明：DFly draft 的 `index_topk=2176` 需要 `DLC_Custom_Kernel` 的 576 宽 topk2176 sparse-MLA kernel
（仓库 `dlc_kernels/attention/sparse_attention/sparse_attention_kv_cache/*topk2176*.cpp` 30 个文件，
并合并 3 个 GLM kernel 与 KDA recurrent 回移；已编译安装到
`/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so`，sha `95468b07…3b18`）。
Hy4-only 旧库备份：`data/hy4-flash/backup-kernel-lib/libcustom_dlc_perf_lib.so.hy4-only.gz`。

候选 wheel 位于 `data/hy4-flash/artifacts/wheels/`。在隔离目录安装后验证：

```bash
cd /tmp
PYTHONPATH=/tmp/hy4-site VLLM_PLUGINS=dlc,dlc_patches \
  /root/workspace/.venv/bin/python -B /root/workspace/work-tests/hy4-flash/smoke_wheel.py
```

GLM 组件回归（使用当前 `data/hy4-flash/vllm-cl` 源码和共享 kernel 库）：

```bash
cd /root/workspace/data/hy4-flash/vllm-cl
PYTHONPATH=/root/workspace/data/hy4-flash/vllm:/root/workspace/data/hy4-flash/vllm-cl \
VLLM_PLUGINS=dlc,dlc_patches \
/root/workspace/.venv/bin/python -B -m pytest -q tests/test_glm5*.py tests/test_glm53*.py
```

当前结果：407 passed、11 skipped、3 failed（MHC post 1–2 BF16 ULP 逐位差异；完整 GLM-5.3-Flash
整模因本机缺少对应 checkpoint 未运行）。

长上下文实测（需要较长时间；单次加载后串行测试多档长度）：

```bash
cd /tmp
PYTHONPATH=/tmp/hy4-site VLLM_PLUGINS=dlc,dlc_patches \
  /root/workspace/.venv/bin/python -B \
  /root/workspace/work-tests/hy4-flash/smoke_longctx.py \
  --lengths 8192,16384,32768,65536 --max-num-batched-tokens 512 \
  --max-model-len 65536 --max-tokens 1
```
