"""Record live Qwen4 TP4 layer outputs for offline attribution.

This hook never opens a reference, plan, ID list or model output. It takes
the last 32 rows of each request and all expert choices. Run offline scoring
on the uninstrumented twin before using these numbers.
"""

from collections import defaultdict

import torch


class Observer:
    def __init__(self, root, rank):
        self.root = root
        self.rank = rank
        self.rows = []
        self.history = defaultdict(dict)
        self.ends = {}

    def start(self, module, args, kwargs):
        if self.rows:
            raise ValueError("unfinished observed forward")
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        if not rows:
            return
        for req, a, b, start, _, _ in rows:
            if a == b:
                continue
            ident = int(req.partition("-")[0])
            if self.ends.get(ident, 0) != start or b <= a:
                raise ValueError("nonconsecutive input in TP4 trace")
            self.ends[ident] = start + b - a
            self.rows.append((ident, a, b))
        if not self.rows or self.rows[-1][2] != len(args[0]):
            raise ValueError("non-compact input")
        if not self.rank:
            self.take(0, "tokens", args[0][:, None], full=True)

    def take(self, i, k, v, full=False):
        if not self.rows:
            return
        raw = v[0] if isinstance(v, tuple) else v
        y = raw.detach().cpu()
        if y.ndim != 2 or len(y) != self.rows[-1][2]:
            raise ValueError(f"invalid {i} {k} shape {tuple(y.shape)}")
        for ident, a, b in self.rows:
            key = f"{i:02}-{k}"
            entry = self.history[ident]
            item = y[a:b]
            if key in entry:
                item = torch.cat([entry[key], item])
            entry[key] = item.clone() if full else item[-32:].clone()

    def finish(self, module, args, out):
        if self.rows:
            if not self.rank:
                self.take(40, "mixer", out)
            self.rows.clear()

    def flush(self, ident):
        data = self.history.pop(ident)
        if len(data["00-indices"]) != self.ends[ident]:
            raise ValueError("missing choices")
        path = self.root / f"{ident:02}.rank{self.rank}.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save(data, path)

    def choices(self, layer, ids, probs):
        self.take(layer, "indices", ids, full=True)
        if not self.rank:
            self.take(layer, "weights", probs)

    def attach(self, model):
        def before(i, key):
            def hook(mod, args, kwargs):
                if self.rows:
                    x = kwargs.get("hidden_states")
                    if x is None:
                        x = args[1 if key == "attn" and i % 4 == 3 else 0]
                    self.take(i, key + "_in", x)

            return hook

        def after(i, key):
            def hook(mod, args, out):
                self.take(i, key, out)

            return hook

        for i, layer in enumerate(model.layers):
            layer.mlp._m5_observe = (self, i)
            if not self.rank:
                att = getattr(layer, "linear_attn", None) or layer.self_attn
                for k, m in (("attn", att), ("mlp", layer.mlp)):
                    m.register_forward_pre_hook(before(i, k), with_kwargs=True)
                    m.register_forward_hook(after(i, k))
                layer.mlp.gate.register_forward_hook(after(i, "router"), prepend=True)
                layer.register_forward_hook(after(i, "out"))
                if layer.ple is not None:
                    layer.ple.register_forward_hook(after(i, "ple"))
        model.register_forward_pre_hook(self.start, with_kwargs=True)
        model.register_forward_hook(self.finish)
        # Flush the last batch explicitly through a worker RPC before exit.
        model._m5_observer = self
