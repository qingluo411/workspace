"""Account for every raw tensor before loading the first TP rank."""

import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


def placement(key, shape):
    if key.startswith(("model.visual.", "mtp.")):
        return (
            "vision" if key.startswith("model.") else "mtp",
            "-",
            "excluded from text",
        )
    dest = key.replace("model.language_model.", "model.")
    if match := re.search(r"ngram_embedding.shard_(\d+).weight$", key):
        assert shape == [1250028, 128]
        n = int(match[1])
        assert 0 <= n < 128
        return (
            "text",
            dest.split("ple_embedding.")[0] + "packed",
            f"rank={n // 32} offset={n % 32 * 625014} packed [625014,256]",
        )
    if ".ple.ple_embedding." in key:
        return "text", dest.replace("ple.ple_embedding.", "ple."), "replicate CPU int64"
    for src, target, spec in [
        ("in_proj_qkv.", "in_proj_qkvz.", "Q,K,V output per rank 512+512+1024"),
        ("in_proj_z.", "in_proj_qkvz.", "Z output per rank 1024"),
        ("in_proj_b.", "in_proj_ba.", "B output per rank 8"),
        ("in_proj_a.", "in_proj_ba.", "A output per rank 8"),
        (
            "self_attn.q_proj.",
            "self_attn.qkv_proj.",
            "Q+gate interleaved 4x512 per rank",
        ),
        ("self_attn.k_proj.", "self_attn.qkv_proj.", "K head rank//2 [256,2048]"),
        ("self_attn.v_proj.", "self_attn.qkv_proj.", "V head rank//2 [256,2048]"),
        ("shared_expert.gate_proj.", "shared_expert.gate_up_proj.", "gate dim0/4"),
        ("shared_expert.up_proj.", "shared_expert.gate_up_proj.", "up dim0/4"),
        ("experts.gate_up_proj", "experts.w13_weight", "gate,up each dim1/4"),
        ("experts.down_proj", "experts.w2_weight", "dim2/4"),
    ]:
        if src in dest:
            return "text", dest.replace(src, target), spec
    spec = "replicate BF16"
    if key.endswith(("embed_tokens.weight", "lm_head.weight", "A_log", "dt_bias")):
        spec = "dim0/4"
    if key.endswith(
        ("out_proj.weight", "o_proj.weight", "shared_expert.down_proj.weight")
    ):
        spec = "dim1/4"
    if "linear_attn.conv1d" in key:
        spec = "Q,K,V dim0 per rank 512+512+1024"
    return "text", dest, spec


def inventory(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rows = {}
    for p in sorted(model.glob("*.safetensors")):
        with p.open("rb") as f:
            hdr = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for key, t in hdr.items():
            if key == "__metadata__":
                continue
            assert key not in rows and index[key] == p.name
            group, target, spec = placement(key, t["shape"])
            rows[key] = (key, p.name, t["dtype"], t["shape"], group, target, spec)
    assert rows.keys() == index.keys()
    counts = Counter(r[4] for r in rows.values())
    assert counts == {"text": 1102, "vision": 333, "mtp": 31}, counts
    print(counts)
    return rows


if __name__ == "__main__":
    rows = inventory(Path(os.environ["Q_MODEL"]))
    with open(sys.argv[1], "x") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["source", "file", "dtype", "shape", "scope", "target", "tp4"])
        writer.writerows(rows[k] for k in sorted(rows))
