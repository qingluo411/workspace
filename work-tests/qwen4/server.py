"""Launch an isolated loopback API, exercise it and tear down only this process group."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

root = Path(sys.argv[1])
port = int(os.environ.get("Q_PORT", "18844"))
url = f"http://127.0.0.1:{port}"
model = "Qwen4-35B-A3B"


def post(endpoint, payload, status=200):
    response = requests.post(
        url + endpoint, json={"model": model, **payload}, timeout=180
    )
    assert response.status_code == status, (
        endpoint,
        response.status_code,
        response.text[:450],
    )
    return response.json()


def exercise():
    rows = json.loads((root.parent / "M1-preflight/cases2/T0.json").read_text())

    def save(kind, data):
        with (root / "api.jsonl").open("a") as f:
            print(json.dumps([kind, data], ensure_ascii=False), file=f)
        print("api", kind, repr(data)[:135], flush=True)

    def capacity(label):
        stats = requests.get(url + "/metrics", timeout=10)
        stats.raise_for_status()
        metrics = {
            line.split("{", 1)[0]: float(line.split()[-1])
            for line in stats.text.splitlines()
            if line.startswith(
                (
                    "vllm:kv_cache_usage_perc{",
                    "vllm:num_requests_running{",
                    "vllm:num_requests_waiting{",
                    "vllm:num_preemptions_total{",
                )
            )
        }
        save("capacity", [label, metrics])

    capacity("start")
    for i, row in enumerate(rows):
        params = {
            "messages": row["messages"],
            "chat_template_kwargs": {
                "reasoning_effort": row["effort"],
                "preserve_thinking": True,
            },
            "add_generation_prompt": True,
        }
        try:
            tokens = post("/tokenize", params)["tokens"]
            save("encoded", [i, len(tokens), tokens == row["ids"], tokens[:55]])
        except AssertionError as e:
            save("encoding-error", [i, str(e)])
    for effort in ("off", "high"):
        row = rows[1 if effort == "off" else 2]
        params = {
            "messages": row["messages"],
            "temperature": 0,
            "max_tokens": 16,
            "chat_template_kwargs": {"reasoning_effort": effort},
        }
        plain = post("/v1/chat/completions", params)
        choice = plain["choices"][0]
        save(effort, choice)
        direct = post(
            "/v1/completions",
            {"prompt": row["ids"], "temperature": 0, "max_tokens": 16},
        )
        save(
            "direct",
            [
                direct["choices"][0]["text"],
                plain["usage"]["prompt_tokens"],
                len(row["ids"]),
            ],
        )
        with requests.post(
            url + "/v1/chat/completions",
            json=dict(params, model=model, stream=True),
            stream=True,
            timeout=120,
        ) as response:
            merged = ""
            thinking = ""
            done = False
            for raw in response.iter_lines():
                if not raw.startswith(b"data: "):
                    continue
                if raw == b"data: [DONE]":
                    done = True
                    break
                msg = json.loads(raw[6:])["choices"][0]["delta"]
                merged += msg.get("content") or ""
                thinking += msg.get("reasoning") or ""
            same = merged == (choice["message"]["content"] or "") and thinking == (
                choice["message"].get("reasoning") or ""
            )
            save("stream", [same, done, merged])
            if not same or not done:
                raise RuntimeError(f"inconsistent {effort} reasoning or content stream")
    for prompt in [[], [16] * 4097]:
        r = requests.post(
            url + "/v1/completions",
            json={"prompt": prompt, "model": model, "temperature": 0, "max_tokens": 1},
            timeout=45,
        )
        save("negative", [len(prompt), r.status_code, r.text[:180]])
    with requests.post(
        url + "/v1/completions",
        json={
            "prompt": [16, 11, 17, 11, 18, 11],
            "model": model,
            "max_tokens": 160,
            "temperature": 0,
            "stream": True,
        },
        stream=True,
        timeout=90,
    ) as response:
        save(
            "cancel",
            [
                response.status_code,
                next(response.iter_lines())[:90].decode(errors="replace"),
            ],
        )

    def complete(i):
        start = time.monotonic()
        out = post(
            "/v1/completions",
            {
                "prompt": rows[1 + i % 6]["ids"],
                "temperature": 0,
                "max_tokens": 3,
                "ignore_eos": True,
            },
        )
        return [
            i,
            out["choices"][0]["text"],
            out["usage"]["completion_tokens"],
            time.monotonic() - start,
        ]

    with ThreadPoolExecutor(4) as pool:
        for i in range(int(os.getenv("Q_API_BATCHES", "6"))):
            n = (1, 2, 4)[i % 3]
            save("mixed", list(pool.map(complete, range(i, i + n))))
            capacity(i)
    save(
        "natural",
        post(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "只输出一个数字，1+1等于几？"}
                ],
                "chat_template_kwargs": {"reasoning_effort": "off"},
                "temperature": 0,
                "max_tokens": 48,
            },
        )["choices"][0],
    )
    time.sleep(6)
    capacity("drained")
    save("final", requests.get(url + "/health", timeout=10).status_code)


def main():
    with socket.socket() as sock:
        # A previous loopback server can leave TIME_WAIT sockets. A live
        # listener still prevents binding, including when using REUSEADDR.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    args = [
        sys.executable,
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        os.environ["Q_MODEL"],
        "--served-model-name",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(len(os.environ["DLC_VISIBLE_DEVICES"].split(","))),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        os.environ.get("Q_SERVE_LENGTH", "4096")
        if os.getenv("Q_SERVE") == "1"
        else "4096",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        os.getenv("Q_MAX_SEQS", "4"),
        "--block-size",
        "256",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.8",
        "--enforce-eager",
        "--trust-remote-code",
        "--chat-template-content-format",
        "string",
        "--kernel-config",
        '{"enable_jit_warmup":false}',
    ]
    if os.getenv("Q_DRAIN_OUTPUT") == "1":
        args[2:4] = [str(Path(__file__).with_name("serve_drained.py").resolve())]
    if os.getenv("Q_NATIVE_CHAT") == "1":
        if os.getenv("Q_DRAIN_OUTPUT") != "1":
            raise ValueError("native chat needs the local API launcher")
        args.extend(
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen4_tyd",
                "--reasoning-parser",
                "qwen4_tyd",
                "--reasoning-parser-plugin",
                str(Path(__file__).with_name("qwen4_chat_plugin.py").resolve()),
            ]
        )
    if os.getenv("Q_SHUTDOWN_TIMEOUT"):
        args.extend(["--shutdown-timeout", str(int(os.environ["Q_SHUTDOWN_TIMEOUT"]))])
    depth = int(os.getenv("Q_MTP", "0"))
    if depth:
        if depth not in (1, 2, 3):
            raise ValueError("Qwen4 supports MTP1-3")
        args.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "mtp",
                        "num_speculative_tokens": depth,
                        "disable_padded_drafter_batch": os.getenv("Q_ASYNC") != "1",
                    }
                ),
            ]
        )
    if os.getenv("Q_PREFIX") == "1":
        args.remove("--no-enable-prefix-caching")
        args.extend(["--enable-prefix-caching", "--mamba-cache-mode", "align"])
    if os.getenv("Q_ASYNC") == "1":
        args.remove("--no-async-scheduling")
        args.append("--async-scheduling")
        if not os.getenv("Q_GRAPH"):
            args.remove("--enforce-eager")
            args.extend(["--compilation-config", '{"mode":0,"cudagraph_mode":"NONE"}'])
    if os.environ.get("Q_STRICT_ROWS") == "1":
        if os.getenv("Q_REPLAY_SCHEDULER") != "1" or os.getenv("Q_GRAPH"):
            raise ValueError("Strict HTTP requires the eager bounded replay schedule")
        args.extend(
            [
                "--scheduler-cls",
                "replay_scheduler.BoundedReplayScheduler",
                "--long-prefill-token-threshold",
                "508",
            ]
        )
    if os.environ.get("Q_GRAPH") == "1":
        args.remove("--enforce-eager")
        args.extend(
            [
                "--compilation-config",
                json.dumps(
                    {
                        "cudagraph_mode": "FULL_DECODE_ONLY",
                        "cudagraph_capture_sizes": [
                            i * (depth + 1)
                            for i in range(1, int(os.getenv("Q_MAX_SEQS", "4")) + 1)
                        ],
                        "custom_ops": json.loads(os.getenv("Q_CUSTOM_OPS", '["none"]')),
                    }
                ),
            ]
        )
    (root / "command.json").write_text(json.dumps(args))
    if os.getenv("Q_SERVE") == "1":
        os.execv(args[0], args)
    with (root / "server.log").open("w") as f:
        proc = subprocess.Popen(
            args, start_new_session=True, stdout=f, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 360
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    if requests.get(url + "/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("server health check expired")
            from runtime import snapshot

            snapshot(
                root,
                proc.pid,
                expected=len(os.environ["DLC_VISIBLE_DEVICES"].split(",")),
            )
            if (
                os.getenv("Q_GRAPH")
                and "FULL_DECODE_ONLY" not in (root / "server.log").read_text()
            ):
                raise RuntimeError(
                    "requested decode graph not found in engine configuration"
                )
            if os.environ.get("Q_STABILITY") == "1":
                from batch_stability import run_http

                run_http(root, post)
                return
            if not os.environ.get("Q_ONLY_BENCH"):
                exercise()
            if os.environ.get("Q_HTTP_FEATURES") == "1":
                from feature_check import run as features

                features(root, post)
            if os.environ.get("Q_PROTOCOL") == "1":
                from http_protocol import run as protocol

                protocol(root, url, model)
            if os.getenv("Q_NATIVE_CHAT") == "1":
                from chat_check import run as chat_check

                chat_check(root, url, model)
            if os.environ.get("Q_BENCH"):
                from benchmark import run

                run(root, url, model)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            print("server status", proc.returncode, flush=True)


if __name__ == "__main__":
    main()
