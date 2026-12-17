"""Test active-expert partition sensitivity independently of the model and rank sums."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def reference(x, scores, up, down):
    ids = scores.float().argsort(descending=True, stable=True)[:8]
    p = scores[ids].float().softmax(-1).bfloat16().float()
    result = torch.zeros_like(x, dtype=torch.float32)
    for i, w in zip(ids, p, strict=True):
        gate, u = F.linear(x, up[i]).chunk(2)
        result += F.linear(F.silu(gate.float()) * u.float(), down[i].float()) * w
    return result


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


@torch.inference_mode()
def run(args):
    torch.manual_seed(441)
    torch.set_num_threads(2)
    torch.dlc.set_device(0)
    hidden = 2048
    experts = 256
    width = 128
    rows = args.rows
    # Draw on CPU, identical activations and weights for both library builds.
    x = torch.randn(rows + 3, hidden).bfloat16()
    up = (torch.randn(experts, 2 * width, hidden) * 0.02).bfloat16()
    down = (torch.randn(experts, hidden, width) * 0.04).bfloat16()
    w1, w2 = up.to("dlc"), down.to("dlc")
    mapping = torch.arange(experts, dtype=torch.int32).to("dlc")
    scores = torch.full((rows + 3, experts), -12.0, dtype=torch.bfloat16)
    scores[:rows, 64:192] = torch.randn(rows, 128).bfloat16()
    floor = torch.arange(8, dtype=torch.bfloat16)

    def compute(input_, gate):
        y = torch.dlc_vllm_fused_moe(
            input_.to("dlc"),
            w1,
            w2,
            gate.to("dlc"),
            8,
            experts,
            mapping,
            True,
            False,
            1,
            1,
            "softmax",
            1.0,
            None,
            False,
        ).cpu()
        assert (
            y.dtype == torch.bfloat16 and y.shape == input_.shape and y.isfinite().all()
        )
        return y

    values = []
    records = []
    for i in range(rows):
        target = x[i : i + 1]
        batch = torch.cat((target, x[-3:]))
        gate = torch.cat((scores[i : i + 1], scores[-3:]))
        ref = reference(target[0], gate[0], up, down)
        alone = compute(target, gate[:1])[0]
        outs = [alone]
        for start in (0, 232):
            gate[1:].fill_(-12)
            for j in range(3):
                gate[1 + j, start + 8 * j : start + 8 * (j + 1)] = floor
            outs.append(compute(batch, gate)[0])
        values.append(torch.stack(outs))
        diff = (values[-1] != alone).sum(-1)
        error = (values[-1].float() - ref).norm(dim=-1) / ref.norm()
        assert error.max() < 0.02, (i, error)
        records.append({"row": i, "changes": diff.tolist(), "relative": error.tolist()})
    values = torch.stack(values)
    loaded = [
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libcustom_dlc_perf_lib.so" in line
    ]
    assert loaded and {Path(p).resolve() for p in loaded} == {args.library.resolve()}
    row_changed = (values[:, 1:] != values[:, :1]).any(-1).any(-1)
    results = {
        "library": loaded[0],
        "rows": rows,
        "changed_rows": int(row_changed.sum()),
        "max_abs": float((values[:, 1:] - values[:, :1]).abs().max()),
        "max_l2": max(max(r["relative"]) for r in records),
        "hash": digest(values),
        "records": records,
    }
    print(json.dumps({k: v for k, v in results.items() if k != "records"}), flush=True)
    args.output.write_text(json.dumps(results, indent=2))
    if args.fixed:
        assert not row_changed.any(), results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--fixed", action="store_true")
    run(p.parse_args())
