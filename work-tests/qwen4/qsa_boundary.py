"""Check actual selected values, causal 2051/2052/2053 transition and page permutations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from vllm_cl.qwen4.sparse import append_groups, packed_gqa, paged_gqa, select


def run(device, rank):
    torch.manual_seed(4671)
    # One deliberately excluded complete group has negative dot products.
    omitted = 151
    included = 390
    d = torch.bfloat16
    raw = torch.ones(2055, 128, dtype=d)
    raw[omitted * 4 : omitted * 4 + 4].fill_(-1)
    cs = torch.zeros(2055, 64, dtype=d)
    cs[:, :32] = 1
    iq = torch.ones(4, 4, 128, dtype=d).to(device)
    q = torch.zeros(4, 4, 256, dtype=d).to(device)
    rows = []
    for boundaries in [
        [2055],
        [2048, 2051, 2052, 2053, 2055],
        [2051, 2052, 2053, 2054, 2055],
        [511, 512, 513, 1025, 2047, 2048, 2055],
    ]:
        state = {}
        start = 0
        for end in boundaries:
            append_groups(
                raw[start:end].to(device),
                cs[start:end].to(device),
                state,
                lambda x: x,
                start,
            )
            assert (
                len(state["keys"]) == end // 4 and len(state.get("raw", [])) == end % 4
            )
            start = end
        assert torch.equal(state["keys"].cpu(), raw[:2052:4])
        selected = select(iq, state["keys"], 2055)
        live = []
        for length, row in enumerate(selected.cpu(), 2052):
            logical = row[row >= 0].long().sort().values
            assert logical.tolist() == [i for i in range(length) if i // 4 != omitted]
            live.append(logical.tolist())
        rows.append(
            {
                "ends": boundaries,
                "counts": [2051, *map(len, live)],
                "digest": hashlib.sha256(json.dumps(live).encode()).hexdigest(),
            }
        )
    assert len({r["digest"] for r in rows}) == 1
    layouts = []
    for permuted in (False, True):
        generator = torch.Generator().manual_seed(7890 + rank)
        table = (
            1 + torch.randperm(12, generator=generator)[:9]
            if permuted
            else torch.arange(1, 10)
        ).int()
        matrix = torch.zeros((13, 2, 1, 256, 256), dtype=d)
        matrix[0] = torch.nan
        results = []
        for touched in (None, omitted, included):
            if touched is not None:
                for pos in range(touched * 4, touched * 4 + 4):
                    matrix[int(table[pos // 256]), 1, 0, pos % 256] = 1024
            cache = matrix.to(device).transpose(0, 1)
            pages = table.to(device)
            y = paged_gqa(q, cache, pages, selected)
            if device == "cpu":
                packed = y
            else:
                packed = packed_gqa(q, cache, pages, selected, 2055)
            for candidate in (y.cpu().float(), packed.cpu().float()):
                assert torch.isfinite(candidate).all()
                if touched != included:
                    assert candidate.count_nonzero() == 0
                else:
                    ref = (4096 / torch.arange(2048, 2052, dtype=torch.float32))[
                        :, None, None
                    ]
                    assert (candidate - ref).abs().max() < 0.02
            results.append(packed.cpu())
        assert torch.equal(results[0], results[1]) and not torch.equal(
            results[1], results[2]
        )
        # The row immediately before sparse selection must still see the omitted value.
        dense = torch.arange(2051, dtype=torch.int32)[None, :].to(device)
        before = paged_gqa(q[:1], cache, pages, dense).float().cpu()
        assert (before - (8192 / 2051)).abs().max() < 0.02
        layouts.append(
            {
                "pages": table.tolist(),
                "dense": before[0, 0, 0].item(),
                "sparse": results[-1][:, 0, 0].float().tolist(),
            }
        )
    assert layouts[0]["sparse"] == layouts[1]["sparse"]
    return {"rank": rank, "device": device, "groups": rows, "layouts": layouts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    args = p.parse_args()
    if not args.cpu:
        torch.dlc.set_device(0)
    with torch.inference_mode():
        data = run("cpu" if args.cpu else "dlc:0", args.rank)
        print(data["rank"], data["groups"][0], data["layouts"][0], flush=True)
        args.dest.write_text(json.dumps(data, indent=2, allow_nan=False))
