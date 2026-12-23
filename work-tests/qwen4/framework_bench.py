"""CPU-only timing of Qwen4 graph input preparation using the selected plugin."""

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from vllm_cl.qwen4 import graph
from vllm_cl.qwen4.sparse_replay import SparseReplay


def bench(fn, rounds, loops):
    for _ in range(50):
        fn()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        for _ in range(loops):
            fn()
        samples.append((perf_counter_ns() - start) / loops / 1000)
    return {"median_us": median(samples), "rounds_us": samples}


def ple(batch, width):
    table = SimpleNamespace(
        layer_multipliers=torch.tensor([17, 19, 2**60 + 3]),
        ngram_heads_offsets=torch.arange(16) * 10_000_000,
        ngram_heads_vocab_sizes=torch.full((16,), 10_000_019),
        start=40_000_896,
        rows=40_000_896,
    )
    model = SimpleNamespace(
        depth=width - 1,
        prefixes=SimpleNamespace(layers=[]),
        requests={},
        layers=[None, SimpleNamespace(ple=table)],
        async_ids=False,
    )
    buf = graph.DecodeBuffers(model, width * batch, "cpu")
    rows = []
    ids = torch.arange(width * batch)
    for i in range(batch):
        model.requests[i] = {"length": 130, "ple": torch.zeros_like(buf.history[i])}
        rows.append(
            (
                i,
                i * width,
                (i + 1) * width,
                130,
                torch.arange(width + 2) + 101 * i,
                None,
            )
        )
    return lambda: buf.prepare(model, rows, ids)


def sparse(capacity, compact):
    widths = [1, 2, 3, 4] if compact else [4] * 4
    buf = SparseReplay(
        [3],
        4,
        "cpu",
        width=4,
        capacity=capacity,
        compact_tokens=sum(widths) if compact else None,
    )
    rows, states, offset = [], [], 0
    for i, width in enumerate(widths):
        start = 3000 + i
        rows.append((i, offset, offset + width, start, None, None))
        offset += width
        group = {
            "keys": torch.zeros(start // 4, 128, dtype=torch.bfloat16),
            "raw": torch.zeros(i, 128, dtype=torch.bfloat16),
            "cs": torch.zeros(i, 64, dtype=torch.bfloat16),
        }
        states.append(({3: group}, None))
    return lambda: buf.prepare(rows, states)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--loops", type=int, default=300)
    args = p.parse_args()
    torch.set_num_threads(1)
    os.environ.update(
        QWEN4_TILE_GATHER="1", QWEN4_BATCHED_QSA="1", QWEN4_FUSION_MODE="reference"
    )
    cases = {f"ple_b{b}_w{w}": ple(b, w) for b in (1, 2, 4) for w in (1, 4)}
    cases.update(
        sparse_4k=sparse(4096, False),
        sparse_64k=sparse(65536, False),
        compact_4k=sparse(4096, True),
    )
    results = {name: bench(fn, args.rounds, args.loops) for name, fn in cases.items()}
    print(
        json.dumps(
            {
                "plugin": graph.__file__,
                "torch": torch.version.git_version,
                "config": vars(args),
                "results": results,
            }
        )
    )


if __name__ == "__main__":
    main()
