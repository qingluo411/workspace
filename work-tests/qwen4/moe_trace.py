"""Compare layer-zero expert projections, native MoE and TP sums across launch modes."""

import json
import sys
from pathlib import Path

import torch


def install(model, dest):
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    rank = get_tensor_model_parallel_rank()
    mlp = model.layers[0].mlp
    state = {"index": 0, "active": False}
    current = {}

    def before(module, args, kwargs):
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        if not rows or state["index"] >= 3:
            return
        state["active"] = True
        current["ids"] = args[0].cpu().clone()

    def take(tag, value):
        if not state["active"]:
            return
        x = value[0] if isinstance(value, tuple) else value
        current[tag] = x.detach().cpu().clone()

    def save(tag):
        def record(module, args, result):
            take(tag, result)

        return record

    def start(module, args):
        take("input", args[0])

    def done(module, args, result):
        if state["active"]:
            take("output", result)
            state["active"] = False
            torch.save(current, dest / f"step{state['index']}-tp{rank}.pt")
            state["index"] += 1
            current.clear()

    old_moe = torch.dlc_vllm_fused_moe
    old_reduce = moe_runner.tensor_model_parallel_all_reduce

    def routed(*args, **kwargs):
        result = old_moe(*args, **kwargs)
        take("experts", result)
        return result

    def reduce(x):
        take("local", x)
        result = old_reduce(x)
        take("sum", result)
        return result

    model.register_forward_pre_hook(before, with_kwargs=True)
    mlp.register_forward_pre_hook(start)
    mlp.register_forward_hook(done)
    mlp.gate.register_forward_hook(save("router"))
    mlp.shared_expert_gate.register_forward_hook(save("shared_gate"))
    if mlp.shared_expert is not None:
        for key in ("gate_up_proj", "act_fn", "down_proj"):
            getattr(mlp.shared_expert, key).register_forward_hook(save(key))
        mlp.shared_expert.register_forward_hook(save("shared"))
    torch.dlc_vllm_fused_moe = routed
    moe_runner.tensor_model_parallel_all_reduce = reduce


def compare(a, b):
    output = []
    for f in sorted((a / "moe").glob("step*.pt")):
        x, y = [
            torch.load(d / "moe" / f.name, map_location="cpu", weights_only=True)
            for d in (a, b)
        ]
        assert x.keys() == y.keys() and torch.equal(x["ids"], y["ids"]), f
        diff = {}
        for name, t in x.items():
            v = y[name]
            if not torch.equal(t, v):
                diff[name] = [
                    int((t != v).sum()),
                    float(
                        (t.float() - v.float()).norm()
                        / t.float().norm().clamp_min(1e-9)
                    ),
                ]
        output.append([f.name, diff])
        print(
            f.name, list(diff), [(k, round(v[1], 6)) for k, v in list(diff.items())[:2]]
        )
    assert len(output) == 12
    (b / "moe-diff.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
