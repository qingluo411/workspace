"""Inspect state before the first step after partial acceptance, on every TP rank."""

import json
import os
from pathlib import Path

import torch


def install(wrapper, root):
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm_cl.qwen4.proposer import Qwen4Proposer

    rank = get_tensor_model_parallel_rank()
    model = wrapper.model
    depth = model.depth
    current = {}
    traces = []
    if os.getenv("Q_ROLLBACK_LAYERS") == "1":
        from margin_trace import instrument

        instrument(model, traces)

        def write_layers(module, args, result):
            if traces:
                torch.save(
                    [r for r, _ in traces],
                    root / f"{current['name']}-tp{rank}-layers.pt",
                )
                traces.clear()

        model.register_forward_hook(write_layers)
    old_logits = wrapper.compute_logits
    old_propose = Qwen4Proposer.propose

    def propose(self, *args, **kwargs):
        result = old_propose(self, *args, **kwargs)
        if current and current.get("proposal") is not None:
            # First candidate vector controls the rejected tail. On the next step
            # use identical candidates to compare next logits as well as the cache.
            assert tuple(result.shape) == (1, depth), result.shape
            result = result.new_tensor([current.pop("proposal")])
        return result

    def before(layer, args):
        rows = args[2]
        if not rows or rows[0].tokens is None or not (root / "control.json").exists():
            return
        (row,) = rows
        if not row.start:
            current.clear()
            current.update(json.loads((root / "control.json").read_text()))
            if depth:
                current["proposal"] = current["forced"]
        if not current:
            return
        if row.start == current["n"] and os.getenv("Q_ROLLBACK_LAYERS") == "1":
            traces.extend(({}, i) for i in range(row.n))
        if row.start == current["n"] and depth:
            current["proposal"] = [50] * depth
        if row.start not in current["watch"]:
            return
        base = root / f"{current['name']}-{row.start}-tp{rank}"
        assert row.state["length"] == row.start + row.n
        record = {
            "tokens": row.tokens[:2].long().cpu().clone(),
            "ple": row.state["ple"].cpu().clone(),
        }
        attention = get_forward_context().attn_metadata
        for i, block in enumerate(model.layers):
            if hasattr(block, "linear_attn"):
                gdn = block.linear_attn
                meta = attention[gdn.prefix]
                conv, ssm = gdn.kv_cache
                if meta.spec_state_indices_tensor is not None and meta.num_spec_decodes:
                    accepted = int(meta.num_accepted_tokens[0])
                    pages = meta.spec_state_indices_tensor[0].cpu().flatten().long()
                    col = accepted - 1
                else:
                    pages = meta.non_spec_state_indices_tensor[0].cpu().flatten().long()
                    col = 0
                assert (
                    0 <= col < len(pages) and min(int(pages[0]), int(pages[col])) >= 0
                )
                history = conv[int(pages[0])].cpu()
                if history.shape[0] > history.shape[1]:
                    history = history.T
                assert history.shape[0] >= col + 3
                record[f"conv-{i}"] = history[col : col + 3].clone()
                record[f"ssm-{i}"] = ssm[int(pages[col])].cpu().clone()
                if i == 0:
                    state_col = col
                continue
            qsa = block.self_attn
            meta, _, cache, _ = get_attention_context(qsa.attn.layer_name)
            size = cache.size(3)
            table = meta.block_table[0, : (row.start + size - 1) // size].cpu().long()
            kv = (
                cache.transpose(0, 1)
                .index_select(0, table.to(cache.device))
                .cpu()
                .transpose(1, 3)
                .reshape(-1, 2, 256)
            )
            record[f"kv-{i}"] = kv[: row.start].clone()
            group = row.state[i]
            assert len(group["keys"]) == row.start // 4
            for key in ["keys", "raw", "cs"]:
                if key in group:
                    record[f"{key}-{i}"] = group[key].cpu().clone()
        assert all(t.isfinite().all() for t in record.values())
        torch.save(record, base.with_suffix(".pt"))
        current["save_scores"] = base
        base.with_suffix(".json").write_text(
            json.dumps(
                {
                    "col": state_col,
                    "n": row.n,
                    "start": row.start,
                    "name": current["name"],
                    "history": row.tokens.tolist(),
                }
            )
        )

    def logits(*args, **kwargs):
        result = old_logits(*args, **kwargs)
        if current.get("save_scores") is not None:
            dest = current.pop("save_scores")
            if rank == 0:
                assert result is not None and result[0].isfinite().all()
                torch.save(
                    result[0].detach().cpu().clone(), dest.with_suffix(".logits")
                )
        return result

    model.layers[0].register_forward_pre_hook(before)
    wrapper.compute_logits = logits
    if depth:
        Qwen4Proposer.propose = propose


def run(model, args):
    from vllm import SamplingParams

    root = Path(os.environ["Q_ROLLBACK_DIR"])
    depth = int(os.getenv("Q_MTP", "0"))
    ids = args.inputs[0]
    n = len(ids)
    expected = [220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11]
    for k in range(depth + 1):
        for variant in [0, 1] if k < depth else [0]:
            name = f"s{depth}k{k}v{variant}"
            plan = {
                "n": n,
                "name": name,
                "forced": expected[1 : k + 1] + [45 + variant] * (depth - k),
                "watch": [n + 1 + k] if depth else list(range(n + 1, n + 5)),
            }
            (root / "control.json").write_text(json.dumps(plan))
            params = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)
            out = model.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[
                0
            ].outputs[0]
            answer = list(out.token_ids)
            print("rollback", name, plan, answer, flush=True)
            assert answer[: k + 2] == expected[: k + 2], (name, answer)
            for start in plan["watch"]:
                for rank in range(4):
                    file = root / f"{name}-{start}-tp{rank}.json"
                    meta = json.loads(file.read_text())
                    assert (
                        meta["col"] == k
                        and meta["history"][:2] == (ids + expected)[start - 2 : start]
                    ), meta
                assert (root / f"{name}-{start}-tp0.logits").exists()
            with (root / "cases.jsonl").open("a") as f:
                print(json.dumps([plan, answer]), file=f)
    (root / "control.json").unlink()
