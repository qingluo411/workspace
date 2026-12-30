"""Feed frozen R1 continuations through actual decode steps and save pre-sampling scores."""

import json
import os
from pathlib import Path

import torch
from vllm.v1.sample.logits_processor.interface import (
    LogitsProcessor,
    MoveDirectionality,
)


class Teacher(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.active = {}
        self.root = Path(os.environ["Q_FORCED_DIR"])

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        for i in batch_update.removed:
            self.active.pop(i, None)
        for i, params, _, generated in batch_update.added:
            spec = (params.extra_args or {}).get("frozen_teacher")
            self.active[i] = (spec, generated)
        for a, b, mode in batch_update.moved:
            if mode == MoveDirectionality.SWAP:
                self.active[a], self.active[b] = self.active[b], self.active[a]
            else:
                self.active[b] = self.active.pop(a)

    def apply(self, logits):
        from vllm.distributed import get_tensor_model_parallel_rank

        save = get_tensor_model_parallel_rank() == 0
        for i, (spec, generated) in self.active.items():
            if spec is None:
                continue
            name, targets = spec
            k = len(generated)
            assert generated == targets[:k] and k < len(targets)
            # Partial prefill logits are discarded by the scheduler. The actual
            # final prefill step replaces this same zero-index row before decode.
            if save:
                torch.save(
                    logits[i].detach().float().cpu().clone(),
                    self.root / f"{name}_{k:02}.pt",
                )
            logits[i].fill_(float("-inf"))
            logits[i, targets[k]] = 0
        return logits


def flush_observations(model):
    observer = model.model._m5_observer
    pending = sorted(observer.history)
    for ident in pending:
        observer.flush(ident)
    return observer.rank, pending


def run(model, args):
    from vllm import SamplingParams

    base = args.run.parent / "R1-T2"
    refs = sorted(base.glob("?-??.json"))
    selected = args.indices or list(range(64))
    width = int(os.getenv("Q_WIDTH", "4"))
    for offset in range(0, len(selected), width):
        prompts = []
        parameters = []
        plans = []
        for i in selected[offset : offset + width]:
            r = json.loads(refs[i].read_text())
            targets = [t["top5"][0] for t in r["tokens"]]
            plans.append((refs[i].stem, targets))
            prompts.append({"prompt_token_ids": r["input_ids"]})
            parameters.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=32,
                    ignore_eos=True,
                    extra_args={"frozen_teacher": plans[-1]},
                )
            )
        outs = model.generate(prompts, parameters, use_tqdm=False)
        if os.getenv("Q_M5_OBSERVE") == "1":
            seen = dict(model.apply_model(flush_observations))
            if seen != {r: selected[offset : offset + width] for r in range(4)}:
                raise ValueError(f"wrong observer rows {seen}")
        for row, (name, targets) in zip(outs, plans, strict=True):
            assert list(row.outputs[0].token_ids) == targets, name
            path = Path(os.environ["Q_FORCED_DIR"])
            scores = torch.stack(
                [
                    torch.load(
                        path / f"{name}_{i:02}.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                    for i in range(32)
                ]
            )
            assert torch.isfinite(scores).all()
            torch.save(scores, args.run / f"{name}.pt")
            print(
                "teacher",
                name,
                int((scores.argmax(1) == torch.tensor(targets)).sum()),
                flush=True,
            )
