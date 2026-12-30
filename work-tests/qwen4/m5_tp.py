"""Eager TP4 Qwen4 expert reduction. This module uses only live device tensors."""

import os
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F


def value(output):
    return output[0] if isinstance(output, tuple) else output


def check_tp_layout(ids, offsets):
    from vllm.distributed import tensor_model_parallel_all_gather

    # Both arrays use padded storage. Materialize a wide integer row before
    # issuing the collective, including for single-token requests.
    meta = torch.cat([ids.int(), offsets.T.contiguous()], dim=1)
    buf = meta.new_zeros((len(meta), 128))
    buf[:, :16].copy_(meta)
    all_rows = tensor_model_parallel_all_gather(buf, dim=0)
    a = all_rows.cpu().view(4, len(ids), 128)
    if not torch.equal(a[0:1].expand_as(a), a):
        raise RuntimeError("ranks disagree on unweighted expert layout")


def expert_forward(self, hidden_states, already_sequence_parallel=False):
    from vllm.distributed import tensor_model_parallel_all_reduce as reduce

    x = hidden_states
    if already_sequence_parallel or self.is_sequence_parallel or not 1 <= len(x) <= 512:
        raise ValueError("unweighted experts require 1..512 compact TP4 rows")
    local = self.experts.routed_experts
    gate = value(self.gate(x))
    if os.getenv("Q_M5_TIES") == "1":
        gate = torch.ops.qwen4_experts.ties(gate)
    ops = torch.ops.qwen4_experts
    raw, weights, ids, offsets = ops.parts(x, local.w13_weight, local.w2_weight, gate)
    if hasattr(self, "_m5_observe"):
        observer, index = self._m5_observe
        observer.choices(index, ids, weights)
    # Check ordering before the first collective of each batch type.
    key = min(len(x), 5)
    if key not in self._m5_verified:
        check_tp_layout(ids, offsets)
        self._m5_verified.add(key)
    routed = ops.finish(reduce(raw), weights, ids, offsets)
    shared = self.shared_expert
    if self._m5_full_shared:
        # Materialize replicated weights once. 256 BF16 entries per row
        # prevent physical padding from entering the all-gather.
        from vllm.distributed import tensor_model_parallel_all_gather as gather

        if not hasattr(self, "_m5_shared_weights"):
            gu = gather(shared.gate_up_proj.weight.contiguous(), dim=0)
            gu = gu.view(4, 2, 128, 2048).transpose(0, 1).contiguous().view(1024, 2048)
            down = gather(shared.down_proj.weight.T.contiguous(), dim=0)
            self._m5_shared_weights = gu, down.T.contiguous()
        up, down = self._m5_shared_weights
        g, u = F.linear(x, up).chunk(2, -1)
        common = F.linear(F.silu(g) * u, down)
        common = common * value(self.shared_expert_gate(x)).sigmoid()
    else:
        common = reduce(shared(x))
    if hasattr(self, "_m5_observe") and not observer.rank:
        observer.take(index, "shared", common)
        observer.take(index, "routed", routed)
    return routed + common


def install(model, cfg, full_shared):
    from vllm_cl.distributed.dlc_communicator import get_use_cpu_for_collect_op

    if (
        os.getenv("VLLM_USE_DLC_COL_MAJOR_MATMUL", "0") != "0"
        or get_use_cpu_for_collect_op()
        or cfg.model_config.enable_prompt_embeds
        or cfg.scheduler_config.max_num_batched_tokens > 512
        or len(model.layers) != 40
    ):
        raise ValueError("Requires row-major TP4 512-token device collectives")
    root = Path(os.getenv("Q_M5_KERNEL") or os.environ["Q_NATIVE_GDN"]).resolve()
    lib = root / "binding/qwen4_experts.so"
    torch.ops.load_library(str(lib))
    for layer in model.layers:
        mlp = layer.mlp
        if (
            mlp.replicate_shared_expert
            or mlp.is_fused_shared_expert_enabled
            or mlp.shared_expert is None
            or mlp.tp_size != 4
            or mlp.n_routed_experts != 256
            or mlp.enable_eplb
        ):
            raise ValueError(
                "Expected unquantized Qwen4 TP4 with separate shared expert"
            )
        mlp._m5_verified = set()
        mlp._m5_full_shared = full_shared
        mlp.forward = MethodType(expert_forward, mlp)
    if os.getenv("Q_M5_OBSERVE") == "1":
        from vllm.distributed import get_tensor_model_parallel_rank

        from .m5_observe import Observer

        rank = get_tensor_model_parallel_rank()
        Observer(Path(os.environ["Q_FORCED_DIR"]).parent / "observed", rank).attach(
            model
        )
    print(
        "Qwen4 expert FP32 partials",
        len(model.layers),
        "replicate_shared",
        full_shared,
        lib,
        flush=True,
    )
