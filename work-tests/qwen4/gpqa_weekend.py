"""Run two staggered, resumable 64K GPQA shards on this workspace's TYD cards."""

import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from gpqa_context import CONTEXT, PROTOCOL
from gpqa_eval import digest, load_cases, read_run, stored_protocol
from profile_run import ROOT, TOOLS, WS, parse, prepare
from verify_wheel import verify

BASE = ROOT / "benchmarks/gpqa-diamond"
DATA = BASE / "extracted/dataset/gpqa_diamond.csv"
REF = BASE / "results/P25-gpqa-diamond-high-2048"
WHEEL = ROOT / "wheels/6304bff66fa1a30f60619714f9916ae7c22a6902"
JOB = BASE / "weekend-64k-official-01"
SESSION = "q4-gpqa"
PORTS = (19175, 19176)
CARDS = ("0,1,2,3", "4,5,6,7")
PY = WS / ".venv/bin/python"
FAULT = re.compile(
    r"DLC_ASSERT|Device assert|illegal memory access|NaN detected|Traceback \(most recent call last\)",
    re.IGNORECASE,
)


def profile(i, name):
    return [
        name,
        "mtp3",
        "serve",
        "--devices",
        CARDS[i],
        "--wheel",
        str(WHEEL),
        "--native-chat",
        "--async-scheduling",
        "--static-indices",
        "--tile-gather",
        "--batched-qsa",
        "--compact-sparse-draft",
        "--sparse-capacity",
        str(CONTEXT),
        "--port",
        str(PORTS[i]),
    ]


def client_command(i):
    cmd = [
        str(PY),
        "-Bu",
        str(TOOLS / "gpqa_context.py"),
        "--dataset",
        str(DATA),
        "--reference",
        str(REF),
        "--sampling-seed",
        "20261218",
    ]
    if i is None:
        return [*cmd, "--combine", str(JOB / "shard0"), str(JOB / "shard1")]
    return [
        *cmd,
        "--url",
        f"http://127.0.0.1:{PORTS[i]}",
        "--shard",
        str(i),
        "--shards",
        "2",
        "--output",
        str(JOB / f"shard{i}"),
    ]


def count(i):
    return sum((JOB / f"shard{i}" / f"{n:03}.json").is_file() for n in range(i, 198, 2))


def bind_check(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def check():
    verify(WHEEL)
    engine = subprocess.check_output(
        ["git", "-C", ROOT / "vllm", "rev-parse", "HEAD"], text=True
    )
    if engine.strip() != (WHEEL / "engine").read_text().strip():
        raise RuntimeError("unexpected engine revision")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS"],
        cwd=ROOT / "native/inject02",
        check=True,
    )
    cases = load_cases(DATA, PROTOCOL["shuffle_seed"])
    prior, _ = read_run(
        REF,
        cases,
        {
            **PROTOCOL,
            **stored_protocol(REF),
            "max_tokens": 2048,
            "dataset_sha256": digest(DATA),
        },
    )
    if len(prior) != 198 or any(r["error"] for r in prior):
        raise ValueError("incomplete GPQA reference")
    print("Verified wheel, private kernels, engine, 198 questions and baseline.")
    for i in range(2):
        args = parse(profile(i, "offline-check"))
        _, env = prepare(args, os.environ)
        if env["Q_SERVE_LENGTH"] != str(CONTEXT) or env[
            "QWEN4_SPARSE_GRAPH_MAX"
        ] != str(CONTEXT):
            raise ValueError("wrong graph capacity")
    pending = [i for i in range(2) if count(i) < 99]
    if not pending:
        return pending
    devices = subprocess.check_output(["cltech_smi"], text=True, timeout=90)
    for i in pending:
        for card in CARDS[i].split(","):
            if not re.search(rf"TPU\[{card}\].*?/0\.00 MB", devices):
                raise RuntimeError(f"TYD {card} unavailable")
        bind_check(PORTS[i])
    bind_check(13774)
    print(
        "Available groups",
        [CARDS[i] for i in pending],
        "ports",
        [PORTS[i] for i in pending],
        "TCPStore 13774",
    )
    return pending


def stop_requested():
    if (JOB / "STOP").exists():
        raise KeyboardInterrupt


@contextmanager
def owned(cmd, log):
    with log.open("a") as out:
        proc = subprocess.Popen(
            cmd, cwd=WS, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise


def check_service(server, log):
    stop_requested()
    if server.poll() is not None:
        raise RuntimeError(f"service exited {server.returncode}, inspect {log}")
    if log.exists():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            if FAULT.search(stream.read().decode(errors="replace")):
                raise RuntimeError(f"service fault, inspect {log}")


def start_server(i, name, stack):
    run = ROOT / "runs" / name
    url = f"http://127.0.0.1:{PORTS[i]}"
    opts = profile(i, name)
    bind_check(PORTS[i])
    bind_check(13774)
    print("Starting", name, CARDS[i], url, "log", run / "log")
    server = stack.enter_context(
        owned(
            [str(PY), "-Bu", str(TOOLS / "profile_run.py"), *opts],
            JOB / f"launch{i}.log",
        )
    )
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        check_service(server, run / "log")
        try:
            if requests.get(url + "/health", timeout=3).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise TimeoutError(f"service startup timeout, inspect {run}/log")
    response = requests.get(url + "/v1/models", timeout=10)
    response.raise_for_status()
    (model,) = response.json()["data"]
    if model["id"] != PROTOCOL["model"] or model["max_model_len"] != CONTEXT:
        raise RuntimeError("unexpected model or context")
    _, env = prepare(parse(opts), os.environ)
    subprocess.run(
        [str(PY), "-B", str(TOOLS / "runtime.py"), run, str(server.pid)],
        check=True,
        env=env,
        timeout=120,
    )
    hashes = (run / "loaded-sha256.txt").read_bytes()
    saved = JOB / "loaded-sha256.txt"
    if saved.exists() and saved.read_bytes() != hashes:
        raise RuntimeError("runtime libraries changed")
    saved.write_bytes(hashes)
    print(name, "ready")
    return server, run / "log"


def supervise(pending):
    with ExitStack() as jobs:
        active = {}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        for i in pending:
            stop_requested()
            stack = jobs.enter_context(ExitStack())
            server, log = start_server(i, f"gpqa64-{stamp}-{i}", stack)
            active[i] = (stack, server, log)
        clients = {}
        for i, (stack, server, log) in active.items():
            check_service(server, log)
            clients[i] = stack.enter_context(
                owned(client_command(i), JOB / f"shard{i}.log")
            )
        while active:
            for i, (stack, server, log) in list(active.items()):
                check_service(server, log)
                code = clients[i].poll()
                if code is not None:
                    if code or count(i) != 99:
                        raise RuntimeError(
                            f"shard {i} incomplete, inspect {JOB}/shard{i}.log"
                        )
                    stack.close()
                    del active[i]
                    print("Finished shard", i, "server exit", server.returncode)
                    if (
                        server.returncode
                        or "all workers exited gracefully"
                        not in log.read_text(errors="replace")
                    ):
                        raise RuntimeError(f"check shutdown in {log}")
            if active:
                time.sleep(5)


def combine():
    with TemporaryDirectory(dir=JOB) as stage:
        dest = Path(stage) / "final"
        subprocess.run([*client_command(None), "--output", dest], check=True)
        report = json.loads((dest / "summary.json").read_text())
        if report["rows"] != 198 or report["errors"]:
            raise ValueError("incomplete summary")
        dest.rename(JOB / "final")
    print("Complete", JOB / "final/summary.json")


def run():
    with (JOB / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (JOB / "final").exists():
            raise FileExistsError(JOB / "final")
        print(datetime.now(timezone.utc), "preflight")
        pending = check()
        stop_requested()
        supervise(pending)
        stop_requested()
        combine()


def running():
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=" + SESSION],
            check=False,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "start", "status", "stop", "run"])
    action = parser.parse_args().action
    os.umask(0o077)
    if action == "check":
        check()
    elif action == "status":
        print(JOB, "session active" if running() else "session offline")
        print(f"{count(0) + count(1)}/198 responses on disk")
        for name in ("control.log", "shard0.log", "shard1.log"):
            log = JOB / name
            if log.exists():
                print(
                    name,
                    *[line[:240] for line in log.read_text().splitlines()[-3:]],
                    sep="\n",
                )
        summary = JOB / "final/summary.json"
        if summary.exists():
            print(summary.read_text())
    elif action == "stop":
        if running():
            (JOB / "STOP").touch()
            print("Stop requested. Wait for the session to finish before restarting.")
        else:
            print("No active session.")
    elif action == "start":
        JOB.mkdir(parents=True, exist_ok=True)
        if (JOB / "final").exists() or running():
            raise SystemExit("Run is active or complete. Use status.")
        (JOB / "STOP").unlink(missing_ok=True)
        command = shlex.join([str(PY), "-Bu", str(Path(__file__).resolve()), "run"])
        subprocess.run(
            [
                "tmux",
                "new-session",
                "-d",
                "-s",
                SESSION,
                "-c",
                WS,
                f"exec {command} >> {shlex.quote(str(JOB / 'control.log'))} 2>&1",
            ],
            check=True,
        )
        print("Started tmux session", SESSION, "watch", JOB / "control.log")
    else:
        JOB.mkdir(parents=True, exist_ok=True)
        # Handle termination of the tmux pane while our child sessions are live.
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.default_int_handler)
        try:
            run()
        except KeyboardInterrupt:
            print("Stopped. Completed responses remain on disk.")
            raise SystemExit(130) from None


if __name__ == "__main__":
    main()
