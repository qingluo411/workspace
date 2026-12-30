"""Instrument an isolated TP4 worker. No production registration."""

import json
import os
from collections import defaultdict
from pathlib import Path

import torch


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


class Study:
    def __init__(self, model, rank, dest, mode):
        self.model = model
        self.rank = rank
        self.root = dest
        self.mode = mode
        self.sequence = json.loads((dest.parent / "R1-margin-00/plan.json").read_text())
        self.rows = []
        self.data = defaultdict(lambda: defaultdict(list))
        self.qsa = None
        self.layer = None
        self.experts = 0
        self.groups = 0
        self.positions = 0
        self.examined = 0

    def start(self, module, args, kwargs):
        if self.rows:
            raise RuntimeError("incomplete forward")
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        if not rows:
            return
        ids = args[0].cpu().tolist()
        for req, a, b, start, _, _ in rows:
            i = int(req.split("-")[0])
            entry = self.sequence[i]
            seq = entry["ids"] + entry["labels"][:-1]
            assert b > a and ids[a:b] == seq[start : start + b - a], (i, a, b, start)
            self.rows.append((i, a, b, start, len(entry["ids"])))
            self.positions += b - a
        assert sum(b - a for _, a, b, _, _ in self.rows) == len(ids)

    def take(self, i, tag, value):
        if not self.rows or (self.rank and tag not in ("router", "indices", "qsa")):
            return
        raw = value[0] if isinstance(value, tuple) else value
        x = raw.detach().cpu()
        assert x.ndim == 2 and x.shape[0] == self.rows[-1][2]
        for req, a, b, start, n in self.rows:
            begin = (
                a
                if tag in ("router", "indices", "weights")
                else a + max(0, n - 1 - start)
            )
            if begin < b:
                self.data[req][f"{i:02}-{tag}"].append(x[begin:b].clone())

    def finish(self, module, args, output):
        if self.rows:
            self.take(40, "mixer", output)
            for req, a, b, start, n in self.rows:
                if start + b - a != n + 31:
                    continue
                trace = {k: torch.cat(v) for k, v in self.data.pop(req).items()}
                assert trace["00-router"].shape == (n + 31, 256)
                if not self.rank:
                    assert trace["40-mixer"].shape == (32, 2048)
                    if n >= 2052:
                        assert trace["03-qsa"].shape == (n + 31 - 2051, 512)
                name = self.sequence[req]["name"]
                path = self.root / f"{name}.rank{self.rank}.pt"
                assert not path.exists()
                torch.save(trace, path)
        self.rows.clear()
        self.layer = None
        self.qsa = None

    def instrument(self):
        from . import qsa

        old_select = qsa.select

        def select(q, keys, end):
            ids = old_select(q, keys, end)
            if self.rows:
                req, i = self.qsa.pop(0)
                group = ids.cpu()[:, :2048:4].long() // 4
                assert end <= 4096 and group.min() >= 0 and group.max() < end // 4
                self.data[req][f"{i:02}-qsa"].append(group.short())
                self.groups += len(q)
            return ids

        qsa.select = select

        def inputs(i, tag):
            def pre(module, args, kwargs):
                if not self.rows:
                    return
                if tag == "attn" and i % 4 == 3:
                    assert not self.qsa
                    self.qsa = [
                        (req, i)
                        for req, a, b, start, _ in self.rows
                        if start + b - a >= 2052
                    ]
                if tag == "mlp":
                    self.layer = i
                if not self.rank:
                    x = kwargs.get("hidden_states")
                    if x is None:
                        x = args[1 if tag == "attn" and i % 4 == 3 else 0]
                    self.take(i, tag + "_in", x)

            return pre

        def outputs(i, tag):
            def post(module, args, result):
                self.take(i, tag, result)

            return post

        for i, layer in enumerate(self.model.layers):
            attn = getattr(layer, "linear_attn", None) or layer.self_attn
            for tag, block in (("attn", attn), ("mlp", layer.mlp)):
                block.register_forward_pre_hook(inputs(i, tag), with_kwargs=True)
                block.register_forward_hook(outputs(i, tag))
            # In route audits observe the original scores before masking.
            layer.mlp.gate.register_forward_hook(outputs(i, "router"), prepend=True)
            layer.register_forward_hook(outputs(i, "out"))
        torch.ops.load_library(os.environ["Q_TRACE_BINDING"])
        old = torch.dlc_vllm_fused_moe

        def traced(*args):
            result = old(*args)
            if not self.rows:
                return result
            check, ids, weights = torch.ops.qwen4_diagnostic.traced(*args)
            if not torch.equal(result.cpu(), check.cpu()):
                raise RuntimeError(
                    f"MoE mirror changed output on TP{self.rank}, layer {self.layer}"
                )
            self.take(self.layer, "indices", ids)
            self.take(self.layer, "weights", weights)
            self.experts += len(result)
            return result

        torch.dlc_vllm_fused_moe = traced
        self.model.register_forward_pre_hook(self.start, with_kwargs=True)
        self.model.register_forward_hook(self.finish)

    def intervene(self):
        """Causal controls. Reading external choices is forbidden outside diagnostics."""
        from . import qsa

        ref = Path(os.environ["Q_M5_REF"])
        traces = {}
        phase = os.getenv("Q_M5_PHASE", "all")
        lo, hi = map(int, os.getenv("Q_M5_LAYERS", "0,40").split(","))
        sites = set(filter(None, os.getenv("Q_M5_SITE", "").split(",")))
        if sites and (
            self.mode != "route" or phase != "all" or sites - {"attn", "mlp"}
        ):
            raise ValueError("branch replay requires the full route control")
        site_counts = {tag: 0 for tag in sorted(sites)}
        if not 0 <= lo < hi <= 40 or phase not in (
            "all",
            "prompt",
            "decode",
            "past",
            "scored",
        ):
            raise ValueError((lo, hi, phase))
        trace_root = ref

        def get(req):
            if req not in traces:
                name = self.sequence[req]["name"]
                data = load(trace_root / f"{name}.trace.pt")
                traces[req] = {
                    k: v
                    for k, v in data.items()
                    if k.split("-")[1] in {"indices", "router", "qsa"} | sites
                }
            return traces[req]

        def before(module, args, kwargs):
            self.start(module, args, kwargs)
            for req, *_ in self.rows:
                get(req)

        def after(module, args, result):
            if self.rows:
                assert not self.qsa
                for req, a, b, start, n in self.rows:
                    if start + b - a == n + 31:
                        traces.pop(req, None)
            self.rows.clear()

        def restrict(i):
            def mask(module, args, result):
                if not self.rows:
                    return
                raw = result[0] if isinstance(result, tuple) else result
                device = raw.cpu()
                masked = device.clone()
                for req, a, b, start, n in self.rows:
                    left, right = window(start, start + b - a, n, phase)
                    if right <= left:
                        continue
                    ref_data = get(req)
                    target = masked[a + left - start : a + right - start]
                    original = ref_data[f"{i:02}-router"][left:right]
                    self.examined += right - left
                    if self.mode == "gate":
                        target.copy_(original)
                    else:
                        ids = ref_data[f"{i:02}-indices"][left:right].long()
                        if self.mode == "scores":
                            target.copy_(original)
                        if self.mode in ("tie", "cross"):
                            affected = eligible(target, ids, self.mode)
                            target[affected] = forced(target[affected], ids[affected])
                            self.experts += int(affected.sum())
                            continue
                        choose = target.gather(1, ids)
                        target.fill_(-1e4).scatter_(1, ids, choose)
                    self.experts += right - left
                masked = masked.to(raw.device)
                return (masked, *result[1:]) if isinstance(result, tuple) else masked

            return mask

        def enter(i):
            def attention(module, args, kwargs):
                assert not self.qsa
                self.qsa = [
                    (req, i)
                    for req, a, b, start, _ in self.rows
                    if start + b - a >= 2052
                ]

            return attention

        def substitute(i, tag):
            # Keep real cache updates and every earlier prompt row. Change only
            # the value injected into the residual for the 32 scored positions.
            def after_branch(module, args, result):
                if not self.rows:
                    return
                raw = result[0] if isinstance(result, tuple) else result
                x = raw.cpu().clone()
                for req, a, b, start, n in self.rows:
                    begin = a + max(0, n - 1 - start)
                    if begin >= b:
                        continue
                    step = start + begin - a - n + 1
                    reference = get(req)[f"{i:02}-{tag}"]
                    if reference.shape != (32, 2048) or x.shape[1:] != (2048,):
                        raise ValueError("branch replay requires 32 scored rows")
                    x[begin:b].copy_(reference[step : step + b - begin])
                    site_counts[tag] += b - begin
                out = x.to(raw.device)
                return (out, *result[1:]) if isinstance(result, tuple) else out

            return after_branch

        if self.mode in ("qsa", "both"):
            old = qsa.select

            def select(q, keys, end):
                ids = old(q, keys, end)
                if not self.rows:
                    return ids
                req, i = self.qsa.pop(0)
                if not lo <= i < hi:
                    return ids
                start = end - len(q)
                assert start >= 2051
                groups = get(req)[f"{i:02}-qsa"][start - 2051 : end - 2051]
                fixed = expand_groups(groups, start)
                valid = ids.cpu()
                assert fixed.shape[0] == len(q) and valid.shape[1] >= 2051
                assert torch.equal(fixed[:, 2048:], valid[:, 2048:2051])
                # Keep live tails and [-1] padding as generated by the actual device.
                valid[:, :2048] = fixed[:, :2048]
                self.groups += len(q)
                return valid.to(q.device)

            qsa.select = select
        for i, layer in enumerate(self.model.layers):
            if self.mode != "qsa" and lo <= i < hi:
                layer.mlp.gate.register_forward_hook(restrict(i))
            if self.mode in ("qsa", "both") and i % 4 == 3:
                layer.self_attn.register_forward_pre_hook(enter(i), with_kwargs=True)
            if lo <= i < hi:
                if "attn" in sites:
                    block = getattr(layer, "linear_attn", None) or layer.self_attn
                    block.register_forward_hook(substitute(i, "attn"))
                if "mlp" in sites:
                    layer.mlp.register_forward_hook(substitute(i, "mlp"))

        def complete(module, args, result):
            last = any(
                req == 63 and start + b - a == n + 31
                for req, a, b, start, n in self.rows
            )
            after(module, args, result)
            if last:
                info = {
                    "mode": self.mode,
                    "rank": self.rank,
                    "positions": self.positions,
                    "examined": self.examined,
                    "expert_rows": self.experts,
                    "sparse_rows": self.groups,
                    "phase": phase,
                    "layers": [lo, hi],
                    "sites": site_counts,
                }
                (self.root / f"intervention-{self.rank}.json").write_text(
                    json.dumps(info)
                )
                print("M5 intervention", info, flush=True)

        self.model.register_forward_pre_hook(before, with_kwargs=True)
        self.model.register_forward_hook(complete)


def eligible(scores, ids, mode):
    """Classify against live scores. A tie permits more than one legal set."""
    if mode not in ("tie", "cross"):
        raise ValueError(mode)
    values = scores.topk(9, dim=1).values
    # Equality of the minimum alone is insufficient: a set may have
    # omitted a strictly larger score and taken two tied values instead.
    legal = (
        scores.gather(1, ids).sort(dim=1, descending=True).values == values[:, :8]
    ).all(1)
    return (legal & (values[:, 7] == values[:, 8])) if mode == "tie" else ~legal


def forced(scores, ids):
    return torch.full_like(scores, -1e4).scatter_(1, ids, scores.gather(1, ids))


def window(start, end, n, phase):
    if phase == "all":
        return start, end
    if phase not in ("prompt", "decode", "past", "scored"):
        raise ValueError(phase)
    limit = n - int(phase in ("past", "scored"))
    if phase in ("prompt", "past"):
        return start, min(end, limit)
    return max(start, limit), end


def expand_groups(groups, start):
    if groups.ndim != 2 or groups.size(1) != 512 or start < 2051:
        raise ValueError("bad QSA shape or offset")
    rows = torch.arange(start + 1, start + len(groups) + 1, device="cpu")[:, None]
    ordered = groups.int().sort(-1).values
    if not (
        (ordered[:, 1:] > ordered[:, :-1]).all()
        and ordered.min() >= 0
        and (ordered < rows // 4).all()
    ):
        raise ValueError("invalid reference groups")
    selected = (groups.int()[:, :, None] * 4 + torch.arange(4, device="cpu")).flatten(1)
    tail = rows // 4 * 4 + torch.arange(3, device="cpu")
    return torch.cat((selected, torch.where(tail < rows, tail, -1)), 1).int()


def split_native(model):
    """Keep the original routing, but partition only the local fused expert call."""
    original = torch.dlc_vllm_fused_moe
    rows = []

    def prepare(module, args, kwargs):
        rows.clear()
        for _, a, b, *_ in (
            kwargs.get("segments") or (args[4] if len(args) > 4 else None) or ()
        ):
            if b > a:
                rows.append((a, b))

    def split(x, w1, w2, gate, *args):
        if len(rows) < 2:
            return original(x, w1, w2, gate, *args)
        assert rows[-1][1] == len(x) and len(gate) == len(x)
        return torch.cat(
            [
                original(x[a:b].clone(), w1, w2, gate[a:b].clone(), *args)
                for a, b in rows
            ]
        )

    torch.dlc_vllm_fused_moe = split
    model.register_forward_pre_hook(prepare, with_kwargs=True)


def gate32(module, args, result):
    """Recompute gate products directly in FP32. Do not recast BF16 logits."""
    x = args[0]
    if (
        module.bias is not None
        or x.shape[-1] != 2048
        or module.weight.shape != (256, 2048)
    ):
        raise ValueError("Unexpected Qwen4 router shape")
    if not hasattr(module, "_gate_high"):
        module._gate_high = module.weight.detach().float()
    out = torch.nn.functional.linear(x.float(), module._gate_high)
    assert out.dtype == torch.float32 and out.device.type == "dlc"
    return (out, *result[1:]) if isinstance(result, tuple) else out


def norm_hf(self, x, output_gate, out):
    if self.norm.activation != "sigmoid" or not self.norm.norm_before_gate:
        raise ValueError("Qwen4 requires a sigmoid after normalization")
    xf = x.float()
    rms = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm.eps)
    weighted = rms.to(x.dtype) * self.norm.weight.to(x.dtype)
    out.copy_((weighted.float() * output_gate.float().sigmoid()).to(x.dtype))


def separated_silu(function):
    """Expose BF16 convolution before SiLU. Preserve the original state update."""

    def apply(*args):
        if args[-1] is not True or args[0].dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 causal convolution with fused SiLU")
        result = function(*args[:-1], False)
        return torch.nn.functional.silu(result)

    return apply


def refined_norm(self, x):
    if self.group_size != 2048 or self.weight.numel() != 8192:
        raise ValueError("Expected a four-branch Qwen4 residual")
    g = x.float().unflatten(-1, (4, 2048))
    v = g.square().mean(-1, keepdim=True) + self.variance_epsilon
    z = v.rsqrt()
    z = z * (1.5 - (0.5 * v) * z * z)
    return ((g * z).flatten(-2) * (1 + self.weight.float())).to(x.dtype)


def exact_mix(self, x):
    """Use an exact reciprocal for the four-way mean, retaining BF16 products."""
    if self.hc_count != 4 or x.size(-1) != 4 * self.hidden_size:
        raise ValueError("Expected four residual branches")
    norm = self._normalize(x)
    f = torch.nn.functional
    down = f.silu(f.linear(norm, self.input_mix_weight_down.weight) / 4)
    gate = f.linear(down, self.input_mix_weight_up.weight).sigmoid()
    mixed = (gate * norm).unflatten(-1, (4, self.hidden_size))
    return (mixed.float().sum(-2) * 0.25).to(x.dtype), (x, norm)


def options(model, flags):
    from types import MethodType

    if "split" in flags:
        split_native(model)
    if "conv" in flags:
        torch._causal_conv1d = separated_silu(torch._causal_conv1d)
        torch._causal_conv1d_update = separated_silu(torch._causal_conv1d_update)
    if flags & {"mean", "rsqrt"}:
        blocks = [model.hyper_connection_mixer]
        for layer in model.layers:
            blocks.extend([layer.attn_hyper_connection, layer.mlp_hyper_connection])
        for block in blocks:
            if "mean" in flags:
                block.mix = MethodType(exact_mix, block)
            if "rsqrt" in flags:
                block.hc_norm.forward = MethodType(refined_norm, block.hc_norm)
    for layer in model.layers:
        if "gate32" in flags:
            layer.mlp.gate.register_forward_hook(gate32)
        if "norm" in flags and hasattr(layer, "linear_attn"):
            attn = layer.linear_attn
            assert attn.enable_fused_gdn_decode
            attn._rms_norm_gated_cuda = MethodType(norm_hf, attn)


def install(wrapper, cfg):
    from vllm.distributed import get_tensor_model_parallel_rank

    if (
        not cfg.model_config.enforce_eager
        or cfg.speculative_config
        or cfg.cache_config.enable_prefix_caching
        or cfg.scheduler_config.async_scheduling
        or cfg.parallel_config.tensor_parallel_size != 4
    ):
        raise ValueError("Use synchronous TP4 eager without prefix, MTP or graph")
    root = Path(os.environ["Q_FORCED_DIR"]).parent
    mode = os.environ["Q_M5_STUDY"]
    rank = get_tensor_model_parallel_rank()
    if os.getenv("Q_M5_SITE") and mode != "route":
        raise ValueError("reference branch substitution requires route diagnostics")
    if os.getenv("Q_M5_KERNEL") or os.getenv("Q_NATIVE_GDN"):
        expected = Path(os.environ["CUSTOM_KERNEL_PATH"]) / "libcustom_dlc_perf_lib.so"

        def checked(module, args, result):
            paths = {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libcustom_dlc_perf_lib.so" in line
            }
            if paths != {str(expected)}:
                raise RuntimeError(f"Unexpected mapped kernel {paths}")
            (root / f"kernel-{rank}").write_text(str(expected))
            probe.remove()

        probe = wrapper.model.layers[0].mlp.register_forward_hook(checked)
    study = Study(wrapper.model, rank, root, mode) if mode != "candidate" else None
    flags = set(filter(None, os.getenv("Q_M5_FLAGS", "").split(",")))
    invalid = flags - {
        "split",
        "gate32",
        "norm",
        "audit",
        "conv",
        "mean",
        "rsqrt",
        "parts",
        "shared",
    }
    if invalid:
        raise ValueError(invalid)
    if "shared" in flags and "parts" not in flags:
        raise ValueError("replicated shared expert needs the partial-output path")
    if "parts" in flags:
        if mode != "candidate" or flags & {"split", "gate32", "audit"}:
            raise ValueError(
                "TP4 partials require BF16 gates and independent execution"
            )
        from .m5_tp import install as install_parts

        install_parts(wrapper.model, cfg, "shared" in flags)
    if flags:
        options(wrapper.model, flags)
    if mode == "candidate":
        if not flags and not os.getenv("Q_M5_KERNEL"):
            raise ValueError("Set Q_M5_FLAGS or Q_M5_KERNEL for a candidate")
    elif mode == "trace":
        if flags:
            raise ValueError("Do not instrument a modified native call")
        study.instrument()
    elif mode in ("route", "gate", "scores", "qsa", "both", "tie", "cross"):
        study.intervene()
    else:
        raise ValueError(mode)
    if "audit" in flags:
        if mode not in ("qsa", "route", "scores", "both", "gate"):
            raise ValueError("audit requires an intervention")
        Study(wrapper.model, rank, root, "trace").instrument()
    print("Qwen4 M5 study", rank, mode, sorted(flags), flush=True)
