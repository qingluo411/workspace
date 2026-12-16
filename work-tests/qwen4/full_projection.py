# SPDX-License-Identifier: Apache-2.0
"""Diagnostic TP4 output projection without intermediate BF16 partial sums."""

import torch
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)


class FullProjection(nn.Module):
    def __init__(self, old):
        super().__init__()
        assert old.bias is None and old.input_size == 4096 and old.output_size == 2048
        self.weight = nn.Parameter(
            old.weight.new_empty((old.output_size, old.input_size)), requires_grad=False
        )
        self.checked = False

    def forward(self, x):
        assert x.ndim == 2 and x.shape[-1] == 1024 and x.dtype == torch.bfloat16
        full = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
        assert full.shape == (len(x), self.weight.shape[1])
        if not self.checked:
            rank = get_tensor_model_parallel_rank()
            # All four ranks independently check the order of the gathered heads.
            if not torch.equal(full.chunk(4, -1)[rank].cpu(), x.cpu()):
                raise RuntimeError("Qwen4 TP4 gathered attention features out of order")
            self.checked = True
        return nn.functional.linear(full, self.weight), None


def replace_projections(model, cfg):
    if (
        get_tensor_model_parallel_world_size() != 4
        or not cfg.model_config.enforce_eager
        or cfg.scheduler_config.async_scheduling
        or cfg.speculative_config
        or cfg.cache_config.enable_prefix_caching
        or len(model.layers) != 40
    ):
        raise ValueError(
            "Full projection probe needs synchronous TP4 eager without MTP or prefix"
        )
    for layer in model.layers:
        if hasattr(layer, "linear_attn"):
            block = layer.linear_attn
            block.out_proj = FullProjection(block.out_proj)
        else:
            block = layer.self_attn
            block.o_proj = FullProjection(block.o_proj)
    print(
        "Qwen4 full attention projections",
        len(model.layers),
        get_tensor_model_parallel_rank(),
        flush=True,
    )
