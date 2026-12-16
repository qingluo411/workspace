"""Load each rank independently and check row addresses directly against disk."""

import json
import os
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp
from safetensors import safe_open


def check(rank, root):
    torch.dlc.set_device(rank)
    from vllm_cl.qwen4.ple import SHARD_ROWS, PairedTable

    p = Path(os.environ["Q_MODEL"])
    names = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    with torch.device(f"dlc:{rank}"):
        mod = PairedTable(rank, 4)
    print(
        "allocated",
        rank,
        mod.packed.shape,
        mod.packed.stride(),
        torch.dlc.memory_allocated(),
        flush=True,
    )
    ids = []
    expect = []
    for i in range(32 * rank, 32 * (rank + 1)):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        with safe_open(p / names[name], framework="pt") as f:
            w = f.get_tensor(name)
            mod.load_shard(i, w)
            indices = [0, 1, SHARD_ROWS // 2, SHARD_ROWS - 2, SHARD_ROWS - 1]
            if i == 127:
                indices += [SHARD_ROWS - 499, SHARD_ROWS - 498]
            ids.extend([i * SHARD_ROWS + k for k in indices])
            expect.extend(w[indices].clone())
    ids.append(((rank + 1) % 4) * mod.rows)
    expect.append(torch.zeros(128, dtype=torch.bfloat16))
    result = mod.local_rows(torch.tensor(ids)).cpu()
    expected = torch.stack(expect)
    wrong = (result != expected).any(1).nonzero().flatten().tolist()
    report = {
        "rank": rank,
        "rows": len(ids),
        "wrong": wrong,
        "peak": torch.dlc.max_memory_allocated(),
        "allocated": torch.dlc.memory_allocated(),
        "stride": mod.packed.stride(),
    }
    (root / f"{rank}.json").write_text(json.dumps(report))
    print(report, flush=True)
    assert not wrong, wrong[:5]


if __name__ == "__main__":
    mp.spawn(check, args=(Path(sys.argv[1]),), nprocs=4)
