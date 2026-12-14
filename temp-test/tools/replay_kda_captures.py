#!/usr/bin/env python3
"""Replay captured real-model KDA recurrent-decode / chunk-prefill inputs.

Examples:
  python replay_kda_captures.py --capture-root .../A --op decode
  python replay_kda_captures.py --capture-root .../A --op chunk
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--op", choices=("decode", "chunk", "both"), default="both")
    parser.add_argument("--device", default="dlc:0")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def discover(root: Path, op: str) -> list[Path]:
    bundles = [
        path
        for path in sorted(root.glob("capture_*"))
        if (path / "metadata.json").is_file()
    ]
    result = []
    for path in bundles:
        metadata = json.loads((path / "metadata.json").read_text())
        if op == "both" or metadata.get("phase") == op:
            result.append(path)
    return result


def load(path: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    metadata = json.loads((path / "metadata.json").read_text())
    tensors = torch.load(path / "tensors.pt", map_location="cpu", weights_only=True)
    return metadata, {name: tensor.to(device) for name, tensor in tensors.items()}


def call_decode(metadata: dict[str, Any], tensors: dict[str, torch.Tensor]):
    shape = tuple(metadata["state_pool_shape"])
    state = torch.zeros(shape, dtype=torch.float32, device=tensors["q"].device)
    slots = tensors["state_slots"].to(dtype=torch.long)
    state.index_copy_(0, slots, tensors["state_selected"])
    accepted = tensors.get("num_accepted_tokens")
    out = torch.dlc_kda_recurrent_decode(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["raw_g"],
        tensors["beta_logits"],
        tensors["a_log"],
        tensors["g_bias"],
        state,
        tensors["state_indices"],
        tensors["query_start_loc"],
        accepted,
        lower_bound=float(metadata["lower_bound"]),
        scale=float(metadata["scale"]),
    )
    return out, state


def call_chunk(metadata: dict[str, Any], tensors: dict[str, torch.Tensor]):
    checkpoint_offsets = tensors.get("checkpoint_offsets")
    checkpoint_state = None
    if "checkpoint_state_after" in tensors:
        checkpoint_state = tensors["checkpoint_state_after"].clone()
        if "checkpoint_state_before" in tensors:
            checkpoint_state.copy_(tensors["checkpoint_state_before"])
        else:
            checkpoint_state.zero_()
    out, final_state = torch.dlc_kda_chunk_prefill(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["raw_g"],
        tensors["beta_logits"],
        tensors["a_log"],
        tensors["g_bias"],
        tensors["initial_state"],
        tensors["query_start_loc"],
        float(metadata["lower_bound"]),
        float(metadata["query_scale"]),
        int(metadata["chunk_size"]),
        checkpoint_offsets=checkpoint_offsets,
        checkpoint_state=checkpoint_state,
    )
    return out, final_state, checkpoint_state


def verify(metadata: dict[str, Any], tensors: dict[str, torch.Tensor], op: str):
    if op == "decode":
        out, state = call_decode(metadata, tensors)
        torch.dlc.synchronize()
        slots = tensors["state_slots"].to(dtype=torch.long)
        state_after = state.index_select(0, slots).cpu()
        expected_state = tensors["state_after_selected"].cpu()
        expected_out = tensors.get("output")
        ok = torch.equal(state_after, expected_state)
        mismatch = int((state_after != expected_state).sum().item())
        if expected_out is not None:
            out_cpu = out.cpu()
            expected_out_cpu = expected_out.cpu()
            ok = ok and torch.equal(out_cpu, expected_out_cpu)
            mismatch += int((out_cpu != expected_out_cpu).sum().item())
        return ok, mismatch
    out, final_state, checkpoint_state = call_chunk(metadata, tensors)
    torch.dlc.synchronize()
    ok = True
    mismatch = 0
    for name, got in (
        ("output", out),
        ("final_state", final_state),
        ("checkpoint_state_after", checkpoint_state),
    ):
        expected = tensors.get(name)
        if expected is None:
            continue
        got_cpu = got.cpu()
        expected_cpu = expected.cpu()
        ok = ok and torch.equal(got_cpu, expected_cpu)
        mismatch += int((got_cpu != expected_cpu).sum().item())
    return ok, mismatch


def timed_call(metadata, tensors, op):
    start = torch.dlc.Event(enable_timing=True)
    end = torch.dlc.Event(enable_timing=True)
    started = time.perf_counter()
    start.record()
    if op == "decode":
        call_decode(metadata, tensors)
    else:
        call_chunk(metadata, tensors)
    end.record()
    end.synchronize()
    return (time.perf_counter() - started) * 1000.0, start.elapsed_time(end)


def main() -> int:
    args = parse_args()
    if not torch.dlc.is_available():
        raise SystemExit("torch.dlc is not available")
    device = torch.device(args.device)
    torch.dlc.set_device(device)

    ops = ("decode", "chunk") if args.op == "both" else (args.op,)
    rows: list[dict[str, Any]] = []
    all_ok = True
    for op in ops:
        bundles = discover(args.capture_root, op)
        print(f"\n=== {op}: {len(bundles)} captures ===", flush=True)
        for bundle in bundles:
            metadata, tensors = load(bundle, device)
            for _ in range(args.warmup):
                if op == "decode":
                    call_decode(metadata, tensors)
                else:
                    call_chunk(metadata, tensors)
            torch.dlc.synchronize()

            verify_ok, mismatch = (True, 0)
            if not args.no_verify:
                verify_ok, mismatch = verify(metadata, tensors, op)
                all_ok = all_ok and verify_ok

            wall, event = [], []
            for _ in range(args.iterations):
                wall_ms, event_ms = timed_call(metadata, tensors, op)
                wall.append(wall_ms)
                event.append(event_ms)
            row = {
                "bundle": bundle.name,
                "op": op,
                "tokens": metadata["tokens"],
                "batch": metadata["batch"],
                "q_shape": metadata["q_shape"],
                "verify_exact": verify_ok,
                "mismatch_elements": mismatch,
                "wall_ms": wall,
                "wall_median_ms": statistics.median(wall),
                "device_event_ms": event,
                "device_event_median_ms": statistics.median(event),
            }
            if op == "decode":
                row["state_pool_shape"] = metadata["state_pool_shape"]
                row["state_slots"] = metadata["state_slots"]
                row["num_accepted_tokens"] = metadata.get("num_accepted_tokens")
            rows.append(row)
            print(
                f"  {bundle.name}: T={metadata['tokens']} "
                f"exact={verify_ok} mismatch={mismatch} "
                f"device_median={row['device_event_median_ms']:.3f} ms "
                f"wall_median={row['wall_median_ms']:.3f} ms",
                flush=True,
            )

    output = args.output or (args.capture_root / f"replay_{args.op}_results.json")
    output.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nwrote {output}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
