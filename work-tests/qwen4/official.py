"""Independent, local Transformers CPU reference. Never import vllm or DLC."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


def load(model):
    assert not any(k.startswith("vllm") for k in sys.modules)
    print(
        "HF",
        transformers.__version__,
        "torch",
        torch.__version__,
        hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest(),
        flush=True,
    )
    network, info = hf.Qwen4MoeForCausalLM.from_pretrained(
        model,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    print("load info", {k: str(v)[:500] for k, v in info.items()}, flush=True)
    assert not any(
        info.get(k)
        for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")
    )
    return network.eval()


@torch.inference_mode()
def evaluate(network, ids, steps, output, budget=None):
    start = time.monotonic()
    x = torch.tensor([ids])
    cache = None
    if budget is not None:
        if budget <= 0:
            raise ValueError("the HF prefill budget must be positive")
        offset = 0
        while x.shape[1] - offset > budget:
            part = x[:, offset : offset + budget]
            cache = network(
                input_ids=part, cache=cache, use_cache=True, logits_to_keep=1
            ).cache
            offset += budget
            print("prefill", offset, len(ids), flush=True)
        x = x[:, offset:]
    records, values = [], []
    for i in range(steps):
        result = network(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1)
        logits = result.logits[0, -1].float()
        assert torch.isfinite(logits).all()
        cache = result.cache
        scores, indices = logits.log_softmax(-1).topk(5)
        x = indices[:1].view(1, 1)
        records.append({"top5": indices.tolist(), "logp": scores.tolist()})
        values.append(logits)
        print(i, x.item(), round(time.monotonic() - start, 3), flush=True)
    output.with_suffix(".json").write_text(
        json.dumps({"input_ids": ids, "tokens": records})
    )
    torch.save(torch.stack(values), output.with_suffix(".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--budget", type=int)
    parser.add_argument(
        "--ids", type=json.loads, default=[16, 11, 220, 17, 11, 220, 18, 11]
    )
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    network = load(args.model)
    if args.cases:
        rows = json.loads(args.cases.read_text())
        for row in rows:
            out = args.output / row["id"]
            if out.with_suffix(".pt").exists():
                raise FileExistsError(out)
            print("case", row["id"], len(row["ids"]), flush=True)
            evaluate(network, row["ids"], args.steps, out, args.budget)
    else:
        evaluate(network, args.ids, args.steps, args.output, args.budget)
