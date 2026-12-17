"""Launch and stop one isolated loopback profile, checking live HTTP and worker exit."""

import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from profile_run import ROOT, TOOLS, parse, prepare


def wait_ready(process, url, run):
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"service exited {process.returncode}, inspect {run}/log"
            )
        if (run / "log").exists() and re.search(
            r"DLC_ASSERT|Device assert|illegal memory access", (run / "log").read_text()
        ):
            raise RuntimeError("device fault during startup")
        try:
            if requests.get(url + "/health", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError("service never became ready")


def exercise(url, run, args):
    media = args.case == "media-serve"
    endpoint = "/v1/chat/completions" if media else "/v1/completions"
    body = {"model": "Qwen4-35B-A3B", "temperature": 0, "max_tokens": 24}
    if media:
        raw = (run.parent / "M10-fixtures-00/red.png").read_bytes()
        encoded = "data:image/png;base64," + base64.b64encode(raw).decode()
        content = [
            {"type": "image_url", "image_url": {"url": encoded}},
            {"type": "text", "text": "What color is the image? Answer one word."},
        ]
        body["messages"] = [{"role": "user", "content": content}]
    else:
        length = args.sparse_capacity or 4096
        index = [4096, 8192, 16384, 32768].index(length) * 4
        from long_context import render_chat_case
        from transformers import AutoTokenizer

        case = json.loads((run.parent / "M1-preflight/cases2/T3.json").read_text())[
            index
        ]
        tok = AutoTokenizer.from_pretrained(
            "/data/models/Qwen4-35B-A3B", trust_remote_code=True, local_files_only=True
        )
        ids = render_chat_case(tok, case)
        (run / "foreground-input.json").write_text(json.dumps(ids))
        assert len(ids) == length - 128
        body.update(prompt=ids, return_token_ids=True)
    records = []
    for _ in range(2):
        begin = time.monotonic()
        reply = requests.post(url + endpoint, json=body, timeout=235)
        reply.raise_for_status()
        obj = reply.json()
        (choice,) = obj["choices"]
        text = choice["message"]["content"] if media else choice["text"]
        records.append({"seconds": round(time.monotonic() - begin, 3), "data": obj})
        (run / "foreground-http.json").write_text(
            json.dumps(records, ensure_ascii=False, allow_nan=False, indent=2)
        )
        assert (
            not re.search(r"[!！]{5}", text)
            and 0 < obj["usage"]["completion_tokens"] <= 24
        )
        if media:
            assert (
                "red" in text.lower()
                and obj["usage"]["prompt_tokens_details"]["visual_tokens"] > 0
            )
        else:
            assert re.search(
                r"(?<!\d)" + re.escape(case["key"]) + r"(?!\d)", text
            ) and obj["usage"]["prompt_tokens"] == len(ids)
        print(run.name, records[-1]["seconds"], repr(text), obj["usage"], flush=True)
    a, b = [r["data"]["choices"][0] for r in records]
    key = "message" if media else "token_ids"
    assert a[key] == b[key] and a["finish_reason"] == b["finish_reason"]
    if args.native_chat:
        from chat_check import check_history

        check_history(run, url, body["model"], tok)
    assert requests.get(url + "/health", timeout=2).ok


def main():
    args = parse()
    if args.case not in ("serve", "media-serve") or args.dry_run:
        raise ValueError("expected a live foreground profile")
    run = ROOT / "runs" / args.name
    if run.exists():
        raise FileExistsError(run)
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    url = f"http://127.0.0.1:{args.port}"
    env = prepare(args, os.environ)[1]
    process = subprocess.Popen(
        [sys.executable, "-Bu", str(TOOLS / "profile_run.py"), *sys.argv[1:]],
        start_new_session=True,
    )
    try:
        wait_ready(process, url, run)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(TOOLS / "runtime.py"),
                str(run),
                str(process.pid),
            ],
            env=env,
            check=True,
        )
        exercise(url, run, args)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=65)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    log = (run / "log").read_text()
    workers = json.loads((run / "runtime.json").read_text())["workers"]
    exited = not any(Path(f"/proc/{pid}").exists() for pid in workers)
    with socket.socket() as check:
        check.settimeout(2)
        closed = check.connect_ex(("127.0.0.1", args.port)) != 0
    status = {
        "returncode": process.returncode,
        "workers_exited": exited,
        "port_closed": closed,
    }
    (run / "foreground-status.json").write_text(json.dumps(status))
    print(run.name, status, flush=True)
    if (
        process.returncode
        or not closed
        or not exited
        or re.search(
            r"DLC_ASSERT|Device assert|Traceback \(most recent call last\)|force killing",
            log,
        )
    ):
        raise RuntimeError(f"inspect {run}/log")


if __name__ == "__main__":
    main()
