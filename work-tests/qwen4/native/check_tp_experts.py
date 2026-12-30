"""Four physical devices, real Qwen4 weights. Compare FP32 TP partials and finish.

Only offline arithmetic tests use captured inputs. The runtime implementation
has no dependency on this module, the trigger labels or any saved tensor.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
from check_experts import decode, finish, gather

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m5_experts import select_rows, stats, truth, weights
from m5_paths import low


def reduce(t, rank):
    torch.dlc_allreduce_sum_simple_(t, rank=rank, all_ranks=[0, 1, 2, 3])
    return t


@torch.inference_mode()
def worker(rank, args):
    torch.set_num_threads(4)
    torch.dlc.set_device(rank)
    torch.ops.load_library(str(args.kernel / "binding/qwen4_experts.so"))
    ops = torch.ops.qwen4_experts
    dev = torch.device("dlc", rank)
    mapping = torch.arange(256, dtype=torch.int32).to(dev)
    lib = str(args.kernel / "build/dlc_src/libcustom_dlc_perf_lib.so")
    for layer in args.layers:
        batch = torch.load(
            args.dest / f"inputs-{layer}.pt", map_location="cpu", weights_only=True
        )
        w1, w2 = weights(args.model, layer)
        du = (
            torch.cat([y.chunk(4, 1)[rank] for y in w1.chunk(2, 1)], 1)
            .contiguous()
            .to(dev)
        )
        dd = w2.chunk(4, 2)[rank].contiguous().to(dev)
        log = []
        for n in args.sizes:
            print("TP", layer, rank, n, flush=True)
            x = batch["x"][:n].contiguous().to(dev)
            z = batch["gate"][:n].contiguous().to(dev)

            def stock(x=x, z=z, du=du, dd=dd):
                y = torch.dlc_vllm_fused_moe(
                    x,
                    du,
                    dd,
                    z,
                    8,
                    256,
                    mapping,
                    True,
                    False,
                    1,
                    1,
                    "softmax",
                    1.0,
                    None,
                    False,
                )
                return reduce(y, rank)

            def separate(x=x, z=z, du=du, dd=dd):
                y, p, i, o = ops.parts(x, du, dd, z)
                reduce(y, rank)
                return ops.finish(y, p, i, o), y, p, i, o

            b = stock()
            actual, merged, probs, ids, offsets = separate()
            assert lib in Path("/proc/self/maps").read_text()
            torch.dlc.synchronize()
            times = {}
            for name, op in (
                ("stock", stock),
                ("separate", separate),
                ("separate2", separate),
                ("stock2", stock),
            ):
                start = time.monotonic()
                for _ in range(args.repeats):
                    op()
                torch.dlc.synchronize()
                times[name] = (time.monotonic() - start) / args.repeats
            got = {
                k: v.cpu()
                for k, v in (
                    ("stock", b),
                    ("out", actual),
                    ("raw", merged),
                    ("p", probs),
                    ("ids", ids),
                    ("off", offsets),
                )
            }
            torch.save(got, args.dest / f"layer-{layer}-n{n}-rank{rank}.pt")
            log.append({"n": n, "seconds": times, "lib": lib})
        (args.dest / f"layer-{layer}-rank{rank}.json").write_text(json.dumps(log))
        del w1, w2, du, dd


def read(p):
    return torch.load(p, map_location="cpu", weights_only=True)


@torch.inference_mode()
def main(args):
    assert os.getenv("DLC_SYN_USE_SIM") == "0"
    assert len(os.environ["DLC_VISIBLE_DEVICES"].split(",")) == 4
    args.dest.mkdir()
    for i in args.layers:
        keys, x, g = select_rows(args.root, i)
        assert max(args.sizes) == len(keys) and len(keys) == 193
        torch.save({"names": keys, "x": x, "gate": g}, args.dest / f"inputs-{i}.pt")
    mp.spawn(worker, args=(args,), nprocs=4, join=True)
    summary = {}
    for i in args.layers:
        w1, w2 = weights(args.model, i)
        data = read(args.dest / f"inputs-{i}.pt")
        for n in args.sizes:
            x, g = data["x"][:n], data["gate"][:n]
            ref = read(args.dest / f"layer-{i}-n{n}-rank0.pt")
            for r in range(1, 4):
                other = read(args.dest / f"layer-{i}-n{n}-rank{r}.pt")
                for tag, v in ref.items():
                    if not torch.equal(v, other[tag]):
                        raise RuntimeError(
                            f"TP mismatch {i} {n} {r} {tag}: {stats(v, other[tag])['max']}"
                        )
            selected = ref["ids"]
            assert torch.equal(selected, low(g.float()))
            p = decode(ref["p"])
            hf, slots = truth(x, w1, w2, selected, p)
            torch_ref = finish(ref["raw"], selected, p, ref["off"])
            assert torch.equal(ref["out"], torch_ref)
            actual = gather(ref["raw"], selected, ref["off"]).bfloat16()
            err = {label: stats(hf, ref[label]) for label in ("stock", "out")}
            err["down"] = stats(slots.flatten(0, 1), actual.flatten(0, 1))
            assert err["out"]["max"] < 0.02
            summary[f"L{i}-{n}"] = err
            print(
                i, n, [(k, v["median"], v["max"]) for k, v in err.items()], flush=True
            )
        del w1, w2
    (args.dest / "compare.json").write_text(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("kernel", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    a.add_argument(
        "--layers", nargs="+", type=int, default=[0, 1, 2, 3, 7, 9, 19, 23, 31, 39]
    )
    a.add_argument("--sizes", nargs="+", type=int, default=[1, 4, 193])
    a.add_argument("--repeats", type=int, default=8)
    main(a.parse_args())
