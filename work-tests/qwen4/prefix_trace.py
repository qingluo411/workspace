"""Optional eager-only GDN page checks for the one-token prefill tail."""


def install(worker, folder):
    import json
    from hashlib import sha256
    from pathlib import Path

    import torch
    from vllm.forward_context import get_forward_context

    model = worker.model_runner.get_model().model
    dest = Path(folder) / f"state-{worker.rank}.jsonl"
    active = {}

    def mark(module, args, kwargs):
        if kwargs.get("segments") or len(args) >= 5 and args[4]:
            row = (kwargs.get("segments") or args[4])[0]
            active["row"] = [row[0], row[3], row[2] - row[1]]

    model.register_forward_pre_hook(mark, with_kwargs=True)

    def sig(x):
        x = x.detach().cpu().contiguous()
        return sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()[:14]

    def capture(layer, args, kwargs, out=None):
        row = active.get("row")
        if not row or row[1] > 520:
            return
        meta = get_forward_context().attn_metadata[layer.prefix]
        idx = (
            meta.spec_state_indices_tensor
            if meta.num_spec_decodes
            else meta.non_spec_state_indices_tensor
        )
        pages = idx.flatten().tolist()
        conv, rec = layer.kv_cache
        record = {
            "row": row,
            "layer": layer.prefix,
            "pages": pages,
            "accepted": meta.num_accepted_tokens.tolist()
            if meta.num_accepted_tokens is not None
            else None,
            "conv": [sig(t) for t in conv[pages[0]]],
            "ssm": [sig(rec[p]) for p in pages],
            "phase": "in" if out is None else "out",
            "hidden": sig(kwargs["hidden_states"] if out is None else out),
        }
        with dest.open("a") as f:
            print(json.dumps(record), file=f)

    for index in (0, 1, 2, 4, 38):
        layer = model.layers[index].linear_attn
        layer.register_forward_pre_hook(capture, with_kwargs=True)
        layer.register_forward_hook(capture, with_kwargs=True)
