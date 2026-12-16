"""Compare the two pinned Python references on CPU in the DLC workspace.

Run with /root/workspace/.venv/bin/python -B qwen4_qsa_probe.py
No model, network, plugin initialization or accelerator is required.
"""

import argparse
import ast
import hashlib
import math
import subprocess
from collections import Counter
from pathlib import Path

import torch


def reference_functions(repo, revision, path, digest, names):
    """Isolate the specified CPU helpers from their GPU test imports."""
    src = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{path}"]
    )
    if hashlib.sha256(src).hexdigest() != digest:
        raise RuntimeError(f"Unexpected revision of {path}")
    nodes = [
        node
        for node in ast.parse(src).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Reference helpers missing in {path}")
    scope = {"torch": torch, "math": math}
    # Only run the four QSA helpers and KPool reference after SHA-256 validation.
    exec(compile(ast.Module(nodes, []), path, "exec"), scope)  # noqa: S102
    return scope


def run(workspace):
    torch.set_num_threads(1)
    qsa = reference_functions(
        workspace / "vllm",
        "d9af2e9ffaf306ccaeaa501430009634eeb9ed96",
        "tests/models/qwen4_exp/test_qsa_reference.py",
        "8953da9943cf68a5f9fb160954e7c2d50112d1d986c04dcc8485d15c7ad781d2",
        [
            "_qsa_mqa_paged_reference",
            "_qsa_relative_topk_reference",
            "_qsa_select_paged_reference",
            "_expand_qsa_indices_reference",
        ],
    )
    # The test file is identical at remote main e759df862 and local 8a36ab1af.
    kpool = reference_functions(
        workspace / "DLC_Custom_Kernel",
        "8a36ab1af74404cbe2d13913aedebeff3dadf88f",
        "pytorch_test/test_kernel/vllm/test_vllm_kpool_select_topk.py",
        "d3be2e013f0cebc447f9f7f9783bd3bab7825eaa150ad937ca44dc8cc35e9235",
        ["kpool_select_topk_native_ref"],
    )["kpool_select_topk_native_ref"]
    lengths = [
        1,
        2,
        3,
        4,
        5,
        255,
        256,
        257,
        2047,
        2048,
        2049,
        2050,
        2051,
        2052,
        2053,
        4096,
        4099,
        8192,
    ]
    n = len(lengths)
    sl = torch.tensor(lengths, dtype=torch.int32)
    req = torch.arange(n)
    qsl = torch.arange(n + 1, dtype=torch.int32)
    ratio, budget, per_page = 4, 2048, 64
    columns = math.ceil(max(lengths) / (ratio * per_page))
    differences = Counter()
    untied = Counter()
    for seed in range(8):
        torch.manual_seed(seed)
        table = torch.randperm(n * columns, dtype=torch.int32).view(n, columns)
        k = torch.randn(n * columns, per_page, 1, 128, dtype=torch.bfloat16)
        q = torch.randn(n, 4, 128, dtype=torch.bfloat16)
        logits = qsa["_qsa_mqa_paged_reference"](q, k, table, req, sl // ratio)
        selected = qsa["_qsa_select_paged_reference"](
            q, k, table, req, sl - 1, sl, budget, ratio
        )
        want = qsa["_expand_qsa_indices_reference"](selected, sl - 1, sl, ratio, budget)
        got = torch.empty_like(want)
        kpool(
            q,
            torch.ones(n, 4),
            k.squeeze(2),
            table,
            qsl,
            sl,
            got,
            budget,
            ratio,
            128**-0.5,
            1.0,
        )
        for row, length in enumerate(lengths):
            count = min(length // ratio, budget // ratio) * ratio + length % ratio
            sets = []
            for indices in (want[row], got[row]):
                valid = indices[indices >= 0]
                assert valid.numel() == valid.unique().numel() == count
                assert valid.max().item() < length
                sets.append(set(valid.tolist()))
            if seed == 0 and length == 5:
                print("length=5 QSA first 6", want[row, :6].tolist())
                print(
                    "length=5 KPool first 6",
                    got[row, :6].tolist(),
                    "last 3",
                    got[row, -3:].tolist(),
                )
            changed = sets[0] ^ sets[1]
            if changed:
                differences[length] += 1
                scores = {logits[row, token // ratio].item() for token in changed}
                if len(scores) != 1:
                    untied[length] += 1
                print("seed", seed, "length", length, "changed scores", sorted(scores))
    print("torch", torch.__version__, "rows", n * 8)
    print("different token sets by length", dict(differences))
    print("different sets with unequal scores", dict(untied))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/root/workspace"))
    run(parser.parse_args().workspace)
