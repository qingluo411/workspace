"""Exercise real Qwen4 mixed draft group completion, top-k and GQA in a DLC graph."""

import json
import sys
from pathlib import Path

import torch
from vllm_cl.qwen4.sparse import append_groups, packed_gqa, select
from vllm_cl.qwen4.sparse_replay import (
    SparseReplay,
    cache_layout,
    packed_batch_ids,
    page_offsets,
    replay_gqa,
)


def identity(x):
    return x


def probe(root, capacity, widths):
    batch, count = len(widths), sum(widths)
    device = "dlc:0"
    pages = capacity // 256
    blocks = batch * pages + 1
    graph = SparseReplay(
        [40], batch, device, 4, capacity=capacity, compact_tokens=count
    )

    def random(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16).to(device)

    cache = random(blocks, 2, 1, 256, 256).transpose(0, 1)
    original = torch.arange(1, blocks, dtype=torch.int32).view(batch, pages)
    q = random(count, 4, 256)
    iq = random(count, 4, 128)
    raw = random(count, 128)
    cs = random(count, 64)

    def replay():
        keys = graph.complete(40, raw, identity, cs)
        ids = torch.dlc_vllm_kpool_select_topk(
            iq,
            graph.weights,
            keys.reshape(-1, 64, 128),
            graph.table,
            graph.bounds,
            graph.lengths,
            2048,
            4,
            128**-0.5,
            1.0,
        )
        out = replay_gqa(
            q,
            cache,
            graph.offsets[40],
            packed_batch_ids(ids, graph.bases, graph.limits),
        )
        return keys, ids, out

    for step in range(8):
        current = widths[step % batch :] + widths[: step % batch]
        table = original.roll(shifts=(step, -step), dims=(0, 1))
        rows, states, groups, selected, output, ends = [], [], [], [], [], []
        a = 0
        for i, size in enumerate(current):
            b = a + size
            start = (capacity - 7 if i == 0 else 2052 + 255 * (i - 1)) + step % 4
            ends.append(start + size)
            entry = {}
            append_groups(random(start, 128), random(start, 64), entry, identity, 0)
            rows.append((str(i), a, b, start, None, None))
            states.append(({40: entry}, None))
            keys = append_groups(
                raw[a:b].clone(), cs[a:b].clone(), dict(entry), identity, start
            )
            groups.append(keys.cpu())
            ids = select(iq[a:b].clone(), keys, ends[-1])
            selected.append(ids.cpu())
            output.append(
                packed_gqa(
                    q[a:b].clone(), cache, table[i].to(device), ids, ends[-1]
                ).cpu()
            )
            a = b
        graph.prepare(rows, states)
        addresses = page_offsets(
            table,
            torch.tensor(ends, dtype=torch.int32),
            blocks,
            *cache_layout(cache),
            tiles=True,
            capacity=capacity,
        )
        graph.offsets[40].copy_(addresses)
        if step == 0:
            replay()
            capture = torch.dlc.DLCGraph()
            with torch.dlc.graph(capture):
                live_keys, live_ids, live_result = replay()
        capture.replay()
        got = live_keys.cpu()
        commits = 0
        for i, (_, a, b, start, _, _) in enumerate(rows):
            saved_group = dict(states[i][0][40])
            if graph.completed is not None:
                used = graph.commit_group(40, i, saved_group, start, raw[a:b], cs[a:b])
                assert used == (start // 4 != ends[i] // 4)
                commits += used
                if not used:
                    append_groups(raw[a:b], cs[a:b], saved_group, identity, start)
                assert torch.equal(saved_group["keys"].cpu(), groups[i])
                if used and ends[i] % 4:
                    for name, values in (("raw", raw), ("cs", cs)):
                        assert torch.equal(
                            saved_group[name].cpu(), values[b - ends[i] % 4 : b].cpu()
                        )
        for i, ref in enumerate(groups):
            assert torch.equal(got[i, : len(ref)], ref), (
                capacity,
                current,
                step,
                i,
                "group",
            )
        assert torch.equal(live_ids.cpu(), torch.cat(selected)), (
            capacity,
            current,
            step,
            "selection",
        )
        actual = live_result.cpu()
        assert torch.isfinite(actual).all() and torch.equal(
            actual, torch.cat(output)
        ), (capacity, current, step, "result")
        # Poison only the physical pages of request zero. Other queries must
        # stay bit-identical, including for reordered physical and logical rows.
        page = int(table[0, int(selected[0][0, 0]) // 256])
        saved = cache[:, page].clone()
        cache[:, page].fill_(10)
        capture.replay()
        changed = live_result.cpu()
        cache[:, page].copy_(saved)
        assert torch.equal(actual[current[0] :], changed[current[0] :])
        assert not torch.equal(actual[: current[0]], changed[: current[0]])
        result = {
            "capacity": capacity,
            "widths": current,
            "ends": ends,
            "step": step,
            "exact": True,
            "isolated": True,
            "graph_key_commits": commits,
        }
        print(result, flush=True)
        with (root / "compact.jsonl").open("a") as stream:
            print(json.dumps(result), file=stream)


if __name__ == "__main__":
    torch.manual_seed(20261217)
    torch.dlc.set_device(0)
    for capacity, widths in (
        (4096, [1, 2]),
        (4096, [2, 4, 1]),
        (4096, [1, 2, 3, 4]),
        (4096, [4, 3, 3, 2]),
        (8192, [3, 4, 1, 2]),
        (16384, [1, 4, 3, 2]),
        (32768, [4, 1]),
    ):
        probe(Path(sys.argv[1]), capacity, widths)
