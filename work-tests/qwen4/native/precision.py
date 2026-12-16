# SPDX-License-Identifier: Apache-2.0
"""Optional synchronous TYD GDN core with request-local FP32 recurrent state."""

import os
from pathlib import Path

import torch
from vllm.forward_context import get_forward_context
from vllm_cl.ops.gdn_linear_attn import (
    DLCGatedDeltaNetAttention,
    causal_conv1d_fn,
    causal_conv1d_update,
    fused_post_conv_prep,
    is_conv_state_dim_first,
)


def install(cfg):
    if (
        not cfg.model_config.enforce_eager
        or cfg.speculative_config
        or cfg.cache_config.enable_prefix_caching
        or cfg.scheduler_config.async_scheduling
        or cfg.scheduler_config.max_num_seqs > 4
        or cfg.model_config.enable_prompt_embeds
    ):
        raise ValueError(
            "FP32 GDN requires synchronous TP4/8 eager text without MTP or prefix reuse, at most 4 requests"
        )
    root = Path(os.environ["Q_NATIVE_GDN"]).resolve()
    torch.ops.load_library(str(root / "binding/qwen4_gdn.so"))
    assert torch._C._dispatch_has_kernel_for_dispatch_key("qwen4_tyd::gdn128", "DLC")


class PrecisionGDN(DLCGatedDeltaNetAttention):
    def forward(self, hidden_states, rows):
        self._records = rows
        try:
            return super().forward(hidden_states)
        finally:
            self._records = None

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return
        m = metadata[self.prefix]
        rows = self._records
        n = m.num_actual_tokens
        if (
            m.spec_sequence_masks is not None
            or not 1 <= len(rows) <= 4
            or len(rows) != m.num_prefills + m.num_decodes
            or n != sum(r.n for r in rows)
        ):
            raise ValueError("FP32 GDN received inconsistent request metadata")
        conv = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        pages = m.non_spec_state_indices_tensor[: len(rows)]
        offsets = m.non_spec_query_start_loc[: len(rows) + 1]
        if m.num_prefills:
            mixed = causal_conv1d_fn(
                mixed_qkv[:n].T,
                weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv,
                has_initial_state=m.has_initial_state,
                cache_indices=pages,
                query_start_loc=offsets,
                metadata=m,
            ).T
        else:
            mixed = causal_conv1d_update(
                mixed_qkv[:n],
                conv,
                weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=pages,
                validate_data=True,
            )
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=mixed,
            a=a[:n],
            b=b[:n],
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=self.num_k_heads // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=False,
            output_g_exp=False,
        )
        states = []
        for r in rows:
            if r.start:
                end, previous = r.state[self.prefix]
                if end != r.start:
                    raise ValueError("FP32 GDN history missing or stale")
            else:
                previous = torch.zeros(
                    v.size(1), 128, 128, device=v.device, dtype=torch.float32
                )
            states.append(previous)
        initial = torch.stack(states)
        # The model gates are BF16 sigmoid outputs. Keep the log-decay and state in FP32.
        beta = beta.bfloat16().float()
        out, final = torch.ops.qwen4_tyd.gdn128(
            q, k, v, g.float(), beta, initial, offsets.int().clone(), 128**-0.5, True
        )
        for i, r in enumerate(rows):
            r.state[self.prefix] = (r.start + r.n, final[i].clone())
        core_attn_out[:n] = out
        if not getattr(self, "_reported", False) and self.prefix.endswith(
            ".layers.0.linear_attn"
        ):
            root = Path(os.environ["Q_NATIVE_GDN"]).resolve()
            if (
                str(root / "build/dlc_src/libcustom_dlc_perf_lib.so")
                not in Path("/proc/self/maps").read_text()
            ):
                raise RuntimeError("FP32 GDN loaded an unexpected library")
            print(
                "Qwen4 native FP32 GDN",
                self.prefix,
                tuple(initial.shape),
                v.device,
                root,
                flush=True,
            )
            self._reported = True
