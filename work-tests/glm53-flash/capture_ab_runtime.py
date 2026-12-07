#!/usr/bin/env python3
"""Send the 64K A/B requests and trigger the opt-in operator captures."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch


def request_json(url: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("A", "B"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18005")
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-path", default="/data/models/GLM-5.3-Flash-Mix")
    parser.add_argument("--input-len", type=int, default=64000)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--prefix-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--timeout-sec", type=float, default=3600)
    parser.add_argument("--capture-root", type=Path, required=True)
    return parser.parse_args()


def vocab_size(model_path: Path) -> int:
    config = json.loads((model_path / "config.json").read_text())
    text_config = config.get("text_config", config)
    value = text_config.get("vocab_size", config.get("vocab_size"))
    if value is None:
        raise RuntimeError(f"vocab_size missing in {model_path}/config.json")
    return int(value)


def send(
    base_url: str,
    model: str,
    tokens: torch.Tensor,
    output_len: int,
    seed: int,
    timeout: float,
    label: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": tokens.tolist(),
        "max_tokens": output_len,
        "min_tokens": output_len,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "ignore_eos": True,
        "stream": False,
        "add_special_tokens": False,
    }
    print(f"[{label}] input={tokens.numel()} output={output_len}", flush=True)
    started = time.perf_counter()
    response = request_json(f"{base_url}/v1/completions", payload, timeout)
    elapsed = time.perf_counter() - started
    usage = response.get("usage") or {}
    result = {
        "label": label,
        "input_tokens": int(usage.get("prompt_tokens", -1)),
        "completion_tokens": int(usage.get("completion_tokens", -1)),
        "elapsed_sec": elapsed,
        "finish_reason": response["choices"][0].get("finish_reason"),
        "text_head": response["choices"][0].get("text", "")[:80],
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def flush_captures(root: Path, timeout: float = 30.0) -> None:
    flag = root / "FLUSH"
    root.mkdir(parents=True, exist_ok=True)
    flag.write_text(str(time.time()))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not flag.exists():
            return
        time.sleep(0.5)
    raise RuntimeError(f"capture flush did not complete: {flag}")


def summarize(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("capture_*/metadata.json")):
        metadata = json.loads(path.read_text())
        rows.append(
            {
                "dir": path.parent.name,
                "phase": metadata.get("phase"),
                "op": metadata.get("operator"),
                "tokens": metadata.get("tokens"),
                "batch": metadata.get("batch"),
                "query_tokens": metadata.get("query_tokens"),
                "max_context": metadata.get("max_context"),
                "state_slots": metadata.get("state_slots"),
            }
        )
    print(f"captures under {root}: {len(rows)}", flush=True)
    for row in rows[-20:]:
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    models = request_json(f"{base_url}/v1/models", None, 30)
    model = args.model or models["data"][0]["id"]
    args.capture_root.mkdir(parents=True, exist_ok=True)
    # Fallback for environments where DLC_* capture vars do not survive the
    # vLLM worker spawn.  kda_capture.py reads this file when the env var is
    # absent.
    capture_config = {
        "root": str(args.capture_root),
        "ops": ["decode", "chunk"],
        "devices": [0],
        "decode_limit": 4,
        "chunk_limit": 2,
        "decode_every": 1,
        "chunk_every": 1,
        "layers": 34,
        "layer_index": 0,
        "include_output": True,
        "tag": args.phase,
    }
    Path("/tmp/dlc_kda_capture.json").write_text(
        json.dumps(capture_config, indent=2) + "\n"
    )

    generator = torch.Generator().manual_seed(args.seed)
    tokens = torch.randint(
        0, vocab_size(Path(args.model_path)), (args.input_len,), generator=generator,
        dtype=torch.int32,
    )
    prefix_len = int(args.input_len * args.prefix_ratio)
    torch.save(tokens, args.capture_root / "request_tokens.pt")

    results = []
    if args.phase == "B":
        warm = tokens[:prefix_len]
        results.append(
            send(
                base_url,
                model,
                warm,
                1,
                args.seed,
                args.timeout_sec,
                "B-warm-prefix",
            )
        )
        # Do not flush the warm request: the measured request overwrites the
        # KDA ring.  KPool captures from the warm request are filtered by
        # DLC_KPOOL_CAPTURE_MIN_SEQ_LEN on the service side.

    measured_start_unix = time.time()
    results.append(
        send(
            base_url,
            model,
            tokens,
            args.output_len,
            args.seed,
            args.timeout_sec,
            f"{args.phase}-measured",
        )
    )
    flush_captures(args.capture_root)

    metadata = {
        "phase": args.phase,
        "model": model,
        "model_path": args.model_path,
        "input_len": args.input_len,
        "prefix_len": prefix_len,
        "suffix_len": args.input_len - prefix_len,
        "output_len": args.output_len,
        "seed": args.seed,
        "base_url": base_url,
        "measured_start_unix": measured_start_unix,
        "results": results,
    }
    (args.capture_root / "request.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    summarize(args.capture_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
