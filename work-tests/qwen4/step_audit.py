"""Check the first mixed speculative verification on a private model copy."""

import json
import os
from pathlib import Path

from vllm.distributed import get_tensor_model_parallel_rank


class StepAudit:
    def __init__(self, model, rows, ids, pos, buffers):
        self.path = (
            Path(os.environ["Q_STEP_AUDIT"])
            / f"rank{get_tensor_model_parallel_rank()}.jsonl"
        )
        self.hooks = []
        self.write(
            "begin",
            batch=len(rows),
            ids=ids.cpu().tolist(),
            positions=pos.cpu().tolist(),
            history=[r[4].cpu().tolist() for r in rows],
        )
        self.inspect_buffers(buffers)
        for i, layer in enumerate(model.layers):
            for name in ("linear_attn", "self_attn", "ple", "mlp"):
                module = getattr(layer, name, None)
                if module is not None:
                    self.hooks.append(
                        module.register_forward_hook(self.capture(f"{i}.{name}"))
                    )
            self.hooks.append(layer.register_forward_hook(self.capture(f"{i}.end")))

    def write(self, tag, **kw):
        with self.path.open("a") as f:
            print(json.dumps({"tag": tag, **kw}, allow_nan=False), file=f)

    def inspect_buffers(self, buffers):
        for i, (_, original, temp, hist, current, pages) in enumerate(buffers):
            self.write(
                f"cache.{i}",
                pages=pages,
                old=[(list(t.shape), list(t.stride())) for t in original],
                new=[(list(t.shape), list(t.stride())) for t in temp],
            )
            self.record(f"history.{i}", current[1:])
            self.record(f"ssm.{i}", temp[1][1:])

    def capture(self, name):
        def hook(module, inputs, out):
            self.record(name, out[0] if isinstance(out, tuple) else out)

        return hook

    def record(self, tag, t):
        cpu = t.detach().cpu().float().reshape(len(t), -1)
        self.write(
            tag,
            shape=list(t.shape),
            invalid=(~cpu.isfinite()).sum(1).tolist(),
            max=cpu.nan_to_num().abs().amax(1).tolist(),
        )

    def finish(self):
        for h in self.hooks:
            h.remove()
