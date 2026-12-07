#!/usr/bin/env python3
"""Run the GLM-5.3-Flash prefix-repetition release matrix."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_URL = "http://127.0.0.1:18005"
MODEL = "GLM-5.3-Flash-Mix"
TOKENIZER = "/data/models/GLM-5.3-Flash-Mix"
SEED = 20261102
OUTPUT_LEN = 512


@dataclass(frozen=True)
class Case:
    key: str
    total_input: int
    cache_pct: int
    num_prompts: int
    concurrency: int

    @property
    def prefix_len(self) -> int:
        return self.total_input * self.cache_pct // 100

    @property
    def suffix_len(self) -> int:
        return self.total_input - self.prefix_len


CASES = [
    Case("c1_n1_32k_c0", 32000, 0, 1, 1),
    Case("c1_n1_32k_c80", 32000, 80, 1, 1),
    Case("c1_n1_32k_c90", 32000, 90, 1, 1),
    Case("c1_n4_32k_c0", 32000, 0, 4, 1),
    Case("c1_n4_32k_c80", 32000, 80, 4, 1),
    Case("c1_n4_32k_c90", 32000, 90, 4, 1),
    Case("c2_n4_32k_c0", 32000, 0, 4, 2),
    Case("c1_n1_64k_c0", 64000, 0, 1, 1),
    Case("c1_n1_64k_c80", 64000, 80, 1, 1),
    Case("c1_n1_64k_c90", 64000, 90, 1, 1),
    Case("c1_n4_64k_c0", 64000, 0, 4, 1),
    Case("c2_n4_64k_c0", 64000, 0, 4, 2),
    Case("c1_n1_128k_c0", 128000, 0, 1, 1),
    Case("c1_n1_128k_c90", 128000, 90, 1, 1),
    Case("c2_n4_128k_c0", 128000, 0, 4, 2),
]


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def http_get(path: str, timeout: float = 10) -> str:
    with urllib.request.urlopen(BASE_URL + path, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def post(path: str, timeout: float = 30) -> str:
    request = urllib.request.Request(BASE_URL + path, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def wait_for_health(timeout_sec: int) -> None:
    deadline = time.monotonic() + timeout_sec
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            http_get("/health", timeout=5)
            return
        except Exception as exc:  # noqa: BLE001 - report final health error
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"service is not healthy: {last_error}")


def reset_prefix_cache(retries: int = 30) -> None:
    for attempt in range(retries):
        body = post("/reset_prefix_cache?reset_external=true")
        if json.loads(body).get("success"):
            return
        time.sleep(1)
    raise RuntimeError(f"prefix cache reset failed after {retries} attempts")


def read_metrics() -> dict[str, float]:
    text = http_get("/metrics")
    names = {
        "prefix_cache_queries": "vllm:prefix_cache_queries_total",
        "prefix_cache_hits": "vllm:prefix_cache_hits_total",
        "prompt_tokens_cached": "vllm:prompt_tokens_cached_total",
    }
    values: dict[str, float] = {}
    for key, metric in names.items():
        match = re.search(
            rf"^{re.escape(metric)}\{{[^}}]*\}}\s+([0-9.eE+-]+)$",
            text,
            re.MULTILINE,
        )
        values[key] = float(match.group(1)) if match else 0.0
    return values


def bench_command(
    case: Case,
    *,
    prefix_len: int,
    suffix_len: int,
    output_len: int,
    num_prompts: int,
    concurrency: int,
    result_dir: Path,
    result_filename: str,
    label: str,
    timeout_sec: int,
) -> tuple[list[str], Path, Path]:
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / result_filename
    log_path = result_path.with_suffix(".log")
    cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        BASE_URL,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        MODEL,
        "--tokenizer",
        TOKENIZER,
        "--trust-remote-code",
        "--dataset-name",
        "prefix_repetition",
        "--prefix-repetition-num-prefixes",
        "1",
        "--prefix-repetition-prefix-len",
        str(prefix_len),
        "--prefix-repetition-suffix-len",
        str(suffix_len),
        "--prefix-repetition-output-len",
        str(output_len),
        "--num-prompts",
        str(num_prompts),
        "--max-concurrency",
        str(concurrency),
        "--ignore-eos",
        "--temperature",
        "0",
        "--seed",
        str(SEED),
        "--ready-check-timeout-sec",
        "0",
        "--metric-percentiles",
        "50,90,99",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--disable-tqdm",
        "--label",
        label,
        "--save-result",
        "--result-dir",
        str(result_dir),
        "--result-filename",
        result_filename,
    ]
    return cmd, result_path, log_path


def execute_bench(
    case: Case,
    *,
    prefix_len: int,
    suffix_len: int,
    output_len: int,
    num_prompts: int,
    concurrency: int,
    result_dir: Path,
    result_filename: str,
    label: str,
    timeout_sec: int,
) -> tuple[dict[str, Any], Path, Path]:
    cmd, result_path, log_path = bench_command(
        case,
        prefix_len=prefix_len,
        suffix_len=suffix_len,
        output_len=output_len,
        num_prompts=num_prompts,
        concurrency=concurrency,
        result_dir=result_dir,
        result_filename=result_filename,
        label=label,
        timeout_sec=timeout_sec,
    )
    result_path.unlink(missing_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            cmd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"benchmark failed ({completed.returncode}):\n{tail}")
    return json.loads(result_path.read_text(encoding="utf-8")), result_path, log_path


def run_case(case: Case, root: Path, timeout_sec: int) -> dict[str, Any]:
    case_dir = root / case.key
    log(
        f"{case.key}: total={case.total_input}, cache={case.cache_pct}%, "
        f"prefix={case.prefix_len}, suffix={case.suffix_len}, "
        f"n={case.num_prompts}, c={case.concurrency}"
    )
    reset_prefix_cache()

    warm: dict[str, Any] | None = None
    if case.cache_pct > 0:
        log(f"{case.key}: warming shared prefix ({case.prefix_len} tokens)")
        warm_metrics_before = read_metrics()
        warm_result, _, _ = execute_bench(
            case,
            prefix_len=case.prefix_len,
            suffix_len=1,
            output_len=1,
            num_prompts=1,
            concurrency=1,
            result_dir=case_dir,
            result_filename="warm.json",
            label=f"{case.key}-warm",
            timeout_sec=timeout_sec,
        )
        warm_metrics_after = read_metrics()
        warm = {
            "result": warm_result,
            "metrics": {
                key: warm_metrics_after[key] - warm_metrics_before[key]
                for key in warm_metrics_before
            },
        }

    metrics_before = read_metrics()
    result, result_path, log_path = execute_bench(
        case,
        prefix_len=case.prefix_len,
        suffix_len=case.suffix_len,
        output_len=OUTPUT_LEN,
        num_prompts=case.num_prompts,
        concurrency=case.concurrency,
        result_dir=case_dir,
        result_filename="measured.json",
        label=case.key,
        timeout_sec=timeout_sec,
    )
    metrics_after = read_metrics()
    metrics = {
        key: metrics_after[key] - metrics_before[key] for key in metrics_before
    }
    observed_pct = (
        100.0 * metrics["prefix_cache_hits"] / metrics["prefix_cache_queries"]
        if metrics["prefix_cache_queries"]
        else 0.0
    )
    record = {
        "case": {
            "key": case.key,
            "total_input": case.total_input,
            "cache_pct": case.cache_pct,
            "prefix_len": case.prefix_len,
            "suffix_len": case.suffix_len,
            "num_prompts": case.num_prompts,
            "concurrency": case.concurrency,
            "output_len": OUTPUT_LEN,
        },
        "warm": warm,
        "metrics": metrics,
        "observed_cache_hit_pct": observed_pct,
        "result": result,
        "result_path": str(result_path),
        "log_path": str(log_path),
    }
    log(
        f"{case.key}: completed={result.get('completed')} failed={result.get('failed')} "
        f"TTFT={result.get('median_ttft_ms')} ms "
        f"TPOT={result.get('median_tpot_ms')} ms "
        f"hit={observed_pct:.1f}%"
    )
    return record


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def write_markdown(records: list[dict[str, Any]], output: Path) -> None:
    scores = [r["result"] for r in records]
    lines = [
        "# GLM-5.3-Flash Prefix-Repetition 发布性能",
        "",
        f"> 测试时间：{datetime.now().isoformat(timespec='seconds')}",
        "> 配置：MTP=2 + FULL_DECODE_ONLY graph + prefix-cache + async-scheduling + O3",
        "> 数据口径：`vllm bench serve` 客户端实测，未启用 profiler / kernel log。",
        "",
        "## 结果",
        "",
        "| Case | 输入 | 目标缓存 | 实际命中 | C | 请求数 | TTFT P50 (ms) | TPOT P50 (ms) | E2EL P50 (ms) | 输出 tok/s | 完成/失败 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        case = record["case"]
        result = record["result"]
        lines.append(
            "| {key} | {input} | {cache}% | {hit}% | {conc} | {n} | {ttft} | "
            "{tpot} | {e2e} | {tput} | {completed}/{failed} |".format(
                key=case["key"],
                input=fmt(case["total_input"], 0),
                cache=case["cache_pct"],
                hit=fmt(record["observed_cache_hit_pct"], 1),
                conc=case["concurrency"],
                n=case["num_prompts"],
                ttft=fmt(result.get("median_ttft_ms")),
                tpot=fmt(result.get("median_tpot_ms")),
                e2e=fmt(result.get("median_e2el_ms")),
                tput=fmt(result.get("output_throughput")),
                completed=result.get("completed", 0),
                failed=result.get("failed", 0),
            )
        )
    lines.extend(
        [
            "",
            "## 口径说明",
            "",
            "- 32k/64k/128k 分别按 32,000 / 64,000 / 128,000 tokens 计。",
            "- 缓存比例为目标 prefix 占总输入 token 的比例；80%/90% 场景先以同一 seed、同一 prefix_len 预热，再运行正式请求。",
            "- 实际命中来自服务端 `prefix_cache_hits_total / prefix_cache_queries_total` 的 event 增量。",
            "- 多请求场景在预热后运行，因此各请求应共享同一 prefix；0% 场景不预热并清空 prefix cache。",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(
        "/root/workspace/work-tests/glm53-flash/results/20261122_prefix_repetition_release"
    ))
    parser.add_argument("--doc", type=Path, default=Path(
        "/root/workspace/work-docs/glm53flash/GLM-5.3-Flash_PrefixRepetition发布性能_2026-11-22.md"
    ))
    parser.add_argument("--timeout-sec", type=int, default=7200)
    parser.add_argument("--cases", default=None)
    parser.add_argument("--health-timeout-sec", type=int, default=60)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    wait_for_health(args.health_timeout_sec)
    cases = CASES
    if args.cases:
        wanted = {item.strip() for item in args.cases.split(",") if item.strip()}
        cases = [case for case in CASES if case.key in wanted]
        missing = wanted - {case.key for case in cases}
        if missing:
            raise RuntimeError(f"unknown cases: {sorted(missing)}")

    args.root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for case in cases:
        try:
            records.append(run_case(case, args.root, args.timeout_sec))
            (args.root / "summary.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001 - keep completed cases
            log(f"{case.key}: FAILED: {exc}")
            if args.fail_fast:
                raise
    write_markdown(records, args.doc)
    log(f"wrote {args.doc}")
    return 0 if len(records) == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
