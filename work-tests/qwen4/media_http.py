"""Local multimodal chat requests. Accept inline media only and batch on one engine."""

import base64
import binascii
import io
import json
import os
import queue
import re
import signal
import tempfile
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image

MAX_BODY = 8 << 20
MAX_PIXELS = 1024 * 1024
MAX_TOKENS = 1024
MODEL = "Qwen4-35B-A3B"


def decode_url(value, video=False):
    if not isinstance(value, dict) or not isinstance(value.get("url"), str):
        raise TypeError("expected an inline media URL")
    tag, sep, data = value["url"].partition(",")
    allowed = (
        ("data:video/x-msvideo;base64", "data:video/avi;base64")
        if video
        else ("data:image/jpeg;base64", "data:image/png;base64")
    )
    if not sep or tag not in allowed or not 0 < len(data) <= MAX_BODY:
        raise ValueError("only inline PNG, JPEG or MJPEG AVI data are accepted")
    try:
        raw = base64.b64decode(data, validate=True)
    except binascii.Error as exc:
        raise ValueError("invalid base64 media") from exc
    if not video:
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as im:
                if im.width * im.height > MAX_PIXELS or getattr(im, "n_frames", 1) != 1:
                    raise ValueError("provide one image of at most one megapixel")
                return im.convert("RGB")
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("invalid image") from exc
    if raw[:4] != b"RIFF" or raw[8:12] != b"AVI " or b"MJPG" not in raw[:4096]:
        raise ValueError("video must be MJPEG AVI")
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".avi") as stream:
        stream.write(raw)
        stream.flush()
        clip = cv2.VideoCapture(stream.name, cv2.CAP_FFMPEG)
        try:
            fps = clip.get(cv2.CAP_PROP_FPS)
            area = clip.get(cv2.CAP_PROP_FRAME_WIDTH) * clip.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
            if not clip.isOpened() or not 0 < area <= MAX_PIXELS or not 0 < fps <= 240:
                raise ValueError("invalid video dimensions or frame rate")
            total = clip.get(cv2.CAP_PROP_FRAME_COUNT)
            if not 1 <= total <= 8:
                raise ValueError("provide 1-8 frames")
            frames = []
            while True:
                ok, image = clip.read()
                if not ok:
                    break
                if len(frames) >= 8 or image.size > MAX_PIXELS * 3:
                    raise ValueError("video exceeds frame or pixel limit")
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if len(frames) != total:
                raise ValueError("truncated clip")
            return np.stack(frames), fps
        finally:
            clip.release()


def parse(body):
    if not isinstance(body, dict) or body.get("model", MODEL) != MODEL:
        raise ValueError("invalid model or request")
    if body.get("temperature", 0) != 0 or type(body.get("stream", False)) is not bool:
        raise ValueError("expected greedy generation and a boolean stream flag")
    options = body.get("stream_options", {})
    if (
        not isinstance(options, dict)
        or set(options) - {"include_usage"}
        or type(options.get("include_usage", False)) is not bool
        or (options and not body.get("stream"))
    ):
        raise ValueError("invalid stream options")
    steps = body.get("max_tokens", 32)
    messages = body.get("messages")
    if type(steps) is not int or not 1 <= steps <= 512:
        raise ValueError("max_tokens must be an integer from 1 to 512")
    if (
        not isinstance(messages, list)
        or len(messages) != 1
        or not isinstance(messages[0], dict)
        or messages[0].get("role") != "user"
    ):
        raise ValueError("expected one user message")
    items = messages[0].get("content")
    if isinstance(items, str):
        items = [{"type": "text", "text": items}]
    if not isinstance(items, list) or not 1 <= len(items) <= 5:
        raise ValueError("invalid content")
    parts = []
    options = {}
    images = 0
    for item in items:
        if not isinstance(item, dict):
            raise TypeError("invalid content part")
        kind = item.get("type")
        if (
            kind == "text"
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ):
            if len(item["text"]) > 16384:
                raise ValueError("question too long")
            parts.append({"type": "text", "text": item["text"]})
        elif kind == "image_url" and not options and images < 2:
            images += 1
            parts.append({"type": "image", "image": decode_url(item.get(kind))})
        elif kind == "video_url" and not options and not images:
            from media import video_input

            part, options = video_input(*decode_url(item.get(kind), True))
            parts.append(part)
        else:
            raise ValueError("expected text with up to two images or one short video")
    if not any(p["type"] == "text" for p in parts):
        raise ValueError("missing question")
    return parts, options, steps


def conversation(body):
    """Render the whole history with one shared media budget across turns."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or not 1 <= len(messages) <= 16:
        raise ValueError("expected 1 to 16 messages")
    history = []
    options = {}
    images = 0
    expected = "user"
    for i, message in enumerate(messages):
        role = message.get("role") if isinstance(message, dict) else None
        if (
            role == "system"
            and i == 0
            or role == "assistant"
            and expected == "assistant"
        ):
            text = message.get("content")
            if not isinstance(text, str) or not text.strip() or len(text) > 16384:
                raise ValueError("expected a text history message")
            history.append({"role": role, "content": [{"type": "text", "text": text}]})
            expected = "user"
        elif role == "user" and expected == "user":
            parts, opts, steps = parse(dict(body, messages=[message]))
            images += sum(p["type"] == "image" for p in parts)
            if (opts and options) or images > 2 or (images and (opts or options)):
                raise ValueError("media limit exceeded across turns")
            options = opts or options
            history.append({"role": "user", "content": parts})
            expected = "assistant"
        else:
            raise ValueError("expected alternating user and assistant messages")
    if expected != "assistant":
        raise ValueError("last message must be a user question")
    return history, options, steps


def prepare(engine, processor, body):
    from vllm_cl.qwen4.vision import encode_on_worker, visual_prompt

    from vllm import SamplingParams

    history, options, steps = conversation(body)
    data = processor.apply_chat_template(
        history,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        reasoning_effort="off",
        processor_kwargs=options,
    )
    ids = data["input_ids"]
    if ids.shape[1] + steps > 4096:
        raise ValueError("request exceeds 4096 tokens")
    types = torch.zeros_like(ids, dtype=torch.int32)
    for i, special in enumerate((248056, 248057), 1):
        types[ids == special] = i
    count = int((types > 0).sum())
    if count > MAX_TOKENS:
        raise ValueError("request exceeds visual token limit")
    if count:
        grid_key = "video_grid_thw" if options else "image_grid_thw"
        grid = data.get(grid_key)
        if grid is None or int(grid.prod(-1).sum() // 4) != count:
            raise ValueError("visual token count does not match grid")
        pixels = data["pixel_values_videos" if options else "pixel_values"]
        outputs = engine.collective_rpc(
            encode_on_worker, timeout=120, args=(pixels, grid)
        )
        (feature,) = [f for f in outputs if f is not None]
        prompt, extra = visual_prompt(
            {"input_ids": ids, "mm_token_type_ids": types, grid_key: grid}, feature
        )
    else:
        if any(p["type"] != "text" for message in history for p in message["content"]):
            raise ValueError("missing visual embeddings")
        prompt, extra = {"prompt_token_ids": ids[0].tolist()}, {}
    return (
        prompt,
        SamplingParams(temperature=0, max_tokens=steps, extra_args=extra),
        count,
    )


class MediaRequest(Future):
    """Only the engine thread drives V1. The HTTP thread consumes deltas."""

    def __init__(self):
        super().__init__()
        self.uid = "chatcmpl-" + uuid.uuid4().hex
        self.created = int(time.time())
        self.closed = threading.Event()
        self.events = queue.SimpleQueue()
        self.text = ""
        self.stream = False
        self.usage = False

    def event(self, choices, **fields):
        self.events.put(
            {
                "id": self.uid,
                "created": self.created,
                "model": MODEL,
                "object": "chat.completion.chunk",
                "choices": choices,
                **fields,
            }
        )

    def fail(self, exc):
        if not self.done():
            self.set_exception(exc)
        elif self.stream:
            self.events.put({"error": {"message": "generation failed"}})
            self.events.put(None)

    def update(self, result, prompt, count):
        output = result.outputs[0]
        if list(result.prompt_token_ids) != prompt[
            "prompt_token_ids"
        ] or "!!!!!" in output.text.replace("！", "!"):
            raise RuntimeError("unexpected Qwen4 output or prompt ID mismatch")
        if not output.text.startswith(self.text):
            raise RuntimeError("non-monotonic Qwen4 stream")
        delta = output.text[len(self.text) :]
        self.text = output.text
        if self.stream:
            if not self.done():
                self.set_result(self.events)
                self.event(
                    [
                        {
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }
                    ]
                )
            if delta:
                self.event(
                    [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]
                )
        if not result.finished:
            return
        n = len(result.prompt_token_ids)
        k = len(output.token_ids)
        usage = {
            "prompt_tokens": n,
            "completion_tokens": k,
            "total_tokens": n + k,
            "prompt_tokens_details": {
                "visual_tokens": count,
                "cached_tokens": result.num_cached_tokens,
            },
        }
        if self.stream:
            self.event(
                [{"index": 0, "delta": {}, "finish_reason": output.finish_reason}]
            )
            if self.usage:
                self.event([], usage=usage)
            self.events.put(None)
        else:
            self.set_result(
                {
                    "id": self.uid,
                    "object": "chat.completion",
                    "created": self.created,
                    "model": MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": self.text},
                            "finish_reason": output.finish_reason,
                        }
                    ],
                    "usage": usage,
                }
            )


def process(engine, processor, batch):
    llm = engine.llm_engine
    active = {}
    try:
        prepared = []
        for body, task in batch:
            if not task.set_running_or_notify_cancel():
                continue
            try:
                prompt, params, count = prepare(engine, processor, body)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                task.fail(ValueError(str(exc)))
                continue
            task.stream = body.get("stream", False)
            task.usage = body.get("stream_options", {}).get("include_usage", False)
            prepared.append((task, prompt, params, count))
        for task, prompt, params, count in prepared:
            if task.closed.is_set():
                continue
            llm.add_request(task.uid, prompt, params)
            active[task.uid] = (task, prompt, count)
        while active:
            cancelled = [
                uid for uid, (task, _, _) in active.items() if task.closed.is_set()
            ]
            if cancelled:
                llm.abort_request(cancelled)
                for uid in cancelled:
                    del active[uid]
                print("media cancelled", len(cancelled), flush=True)
            if not active:
                break
            if not llm.has_unfinished_requests():
                raise RuntimeError("missing Qwen4 media output")
            for result in llm.step():
                task, prompt, count = active[result.request_id]
                if result.outputs:
                    task.update(result, prompt, count)
                if result.finished:
                    if not result.outputs:
                        raise RuntimeError("empty Qwen4 media output")
                    del active[result.request_id]
        if prepared:
            print("media batch", len(prepared), [p[3] for p in prepared], flush=True)
    except Exception as exc:
        for _, task in batch:
            if (
                not task.done()
                and not task.running()
                and not task.set_running_or_notify_cancel()
            ):
                continue
            if not task.cancelled():
                task.fail(exc)
        if active:
            llm.abort_request(list(active))
        raise


def handler(pending):
    class Chat(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def respond(self, code, data):
            raw = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self.respond(200, {"ready": True, "waiting": pending.qsize()})
            self.respond(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.respond(404, {"error": "unknown endpoint"})
            task = MediaRequest()
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > MAX_BODY:
                    return self.respond(413, {"error": "body too large"})
                if n <= 0:
                    raise ValueError("missing request body")
                body = json.loads(self.rfile.read(n))
                pending.put_nowait((body, task))
                result = task.result(timeout=240)
            except (ValueError, UnicodeError, RecursionError) as exc:
                return self.respond(400, {"error": str(exc)[:200]})
            except queue.Full:
                return self.respond(429, {"error": "queue full"})
            except (TimeoutError, FutureTimeout):
                task.closed.set()
                task.cancel()
                return self.respond(504, {"error": "request timeout"})
            except Exception:  # noqa: BLE001 - hide engine details at the HTTP boundary
                return self.respond(500, {"error": "generation failed"})
            if not task.stream:
                return self.respond(200, result)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    event = result.get(timeout=240)
                    payload = (
                        "[DONE]"
                        if event is None
                        else json.dumps(event, ensure_ascii=False)
                    )
                    self.wfile.write(("data: " + payload + "\n\n").encode())
                    self.wfile.flush()
                    if event is None:
                        break
            except (OSError, queue.Empty):
                task.closed.set()
            finally:
                self.close_connection = True

    return Chat


def exercise(root, url):
    import requests

    base = root.parent / "M10-fixtures-00"

    def inline(name, directory=base):
        is_vid = name.endswith(".avi")
        kind = "video_url" if is_vid else "image_url"
        mime = (
            "video/x-msvideo"
            if is_vid
            else ("image/jpeg" if name.endswith(".jpg") else "image/png")
        )
        data = base64.b64encode((directory / name).read_bytes()).decode()
        return {"type": kind, kind: {"url": f"data:{mime};base64,{data}"}}

    def check(label, media, question, expected, status=200):
        parts = media + [{"type": "text", "text": question}]
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": parts}],
            "max_tokens": 16,
            "temperature": 0,
        }
        reply = requests.post(url + "/v1/chat/completions", json=body, timeout=250)
        payload = reply.json()
        with (root / "media-http.jsonl").open("a") as dest:
            print(
                json.dumps([label, reply.status_code, payload], ensure_ascii=False),
                file=dest,
            )
        assert reply.status_code == status, (label, payload)
        if status == 200:
            answer = payload["choices"][0]["message"]["content"].lower()
            assert not re.search(r"\b(red|blue|green)(?:\s+\1){2,}\b", answer), (
                label,
                answer,
            )
            positions = [answer.index(s) for s in expected]
            assert positions == sorted(positions) and bool(
                payload["usage"]["prompt_tokens_details"]["visual_tokens"]
            ) == bool(media)
        return payload

    red, blue, clip = map(inline, ("red.png", "blue.png", "green.avi"))
    for label, media in [
        ("url", [{"type": "image_url", "image_url": {"url": "file:///invalid"}}]),
        (
            "corrupt",
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
        ),
        ("too-many", [red, blue, red]),
        ("unsupported", [red, clip]),
    ]:
        check(label, media, "What color?", [], 400)
    check("dual", [red, blue], "Name the dominant colors in order.", ["red", "blue"])
    check("video", [clip], "Name the dominant color in the clip.", ["green"])
    from media_fixtures import extended

    extended(root)
    check("video-too-long", [inline("green-9.avi", root)], "What color?", [], 400)
    check("wide-jpeg", [inline("wide.jpg", root)], "Name the dominant color.", ["blue"])
    for frames in (1, 3, 8):
        response = check(
            f"video-{frames}",
            [inline(f"green-{frames}.avi", root)],
            "Name the dominant color in the clip.",
            ["green"],
        )
        assert response["usage"]["prompt_tokens_details"]["visual_tokens"] > 0

    with ThreadPoolExecutor(3) as pool:
        tasks = [
            pool.submit(check, *row)
            for row in [
                ("red", [red], "Name the dominant color.", ["red"]),
                ("blue", [blue], "Name the dominant color.", ["blue"]),
                ("text", [], "What is 1+1? Answer with a digit.", ["2"]),
            ]
        ]
        for task in tasks:
            task.result()
    if os.getenv("Q_MEDIA_PREFIX_CHECK") == "1":
        # Identical placeholder IDs and grids. The image alone changes.
        question = (
            "Ignore the following padding. "
            + (" filler" * 1160)
            + "\nName the dominant color of the image above. Answer with just the color."
        )
        previous = {}
        for label, item, color, hot in [
            ("red-cold", red, "red", False),
            ("red-hot", red, "red", True),
            ("blue-cold", blue, "blue", False),
            ("blue-hot", blue, "blue", True),
            ("red-return", red, "red", True),
        ]:
            result = check(label, [item], question, [color])
            usage = result["usage"]
            assert usage["prompt_tokens"] > 1024
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert 0 <= cached < usage["prompt_tokens"] and (cached > 0) == hot, (
                label,
                usage,
            )
            answer = result["choices"][0]["message"]["content"]
            assert previous.setdefault(color, answer) == answer, (label, answer)
    # Ask about an earlier turn. Verify real V1 chunks, usage and final output.
    history = [
        {
            "role": "user",
            "content": [red, {"type": "text", "text": "Remember this image."}],
        },
        {"role": "assistant", "content": "OK."},
        {"role": "user", "content": "What color was the image? Give a short answer."},
    ]
    body = {"messages": history, "temperature": 0, "max_tokens": 16}
    endpoint = url + "/v1/chat/completions"
    plain = requests.post(endpoint, json=body, timeout=240)
    plain.raise_for_status()
    plain = plain.json()
    expected = plain["choices"][0]["message"]["content"]
    assert "red" in expected.lower() and "blue" not in expected.lower(), expected
    chunks = []
    done = False
    with requests.post(
        endpoint,
        json=dict(body, stream=True, stream_options={"include_usage": True}),
        stream=True,
        timeout=240,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if line == b"data: [DONE]":
                done = True
                break
            if line.startswith(b"data: "):
                chunks.append(json.loads(line[6:]))
    choices = [choice for obj in chunks for choice in obj["choices"]]
    assert done and len({obj["id"] for obj in chunks}) == 1
    assert choices[0]["delta"] == {"role": "assistant"}
    assert choices[-1]["finish_reason"] == plain["choices"][0]["finish_reason"]
    assert "".join(x["delta"].get("content", "") for x in choices) == expected
    assert (
        chunks[-1]["usage"] == plain["usage"]
        and chunks[-1]["usage"]["prompt_tokens_details"]["visual_tokens"] > 0
    )
    with requests.post(
        endpoint,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        blue,
                        {
                            "type": "text",
                            "text": "Describe this image in at least 100 words.",
                        },
                    ],
                }
            ],
            "stream": True,
            "max_tokens": 128,
        },
        stream=True,
        timeout=240,
    ) as response:
        response.raise_for_status()
        assert next(response.iter_lines(chunk_size=1)).startswith(b"data: ")
    with (root / "media-stream.json").open("w") as f:
        json.dump(
            {"history": plain, "chunks": chunks, "done": done},
            f,
            ensure_ascii=False,
            indent=2,
        )
    check("after-cancel", [red], "Answer using only the dominant color.", ["red"])
    assert requests.get(url + "/health", timeout=5).json() == {
        "ready": True,
        "waiting": 0,
    }


def run(engine, args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        os.environ["Q_MODEL"], trust_remote_code=True, local_files_only=True
    )
    pending = queue.Queue(maxsize=16)
    port = int(os.getenv("Q_PORT", "18865"))
    with ThreadingHTTPServer(("127.0.0.1", port), handler(pending)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print("Qwen4 media HTTP ready", port, flush=True)
        with ThreadPoolExecutor(1) as tests:
            check = (
                tests.submit(exercise, args.run, f"http://127.0.0.1:{port}")
                if os.environ["Q_MEDIA_HTTP"] == "check"
                else None
            )
            stopping = threading.Event()
            handlers = {}
            if check is None:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    handlers[sig] = signal.signal(sig, lambda *_: stopping.set())
            try:
                while not stopping.is_set() and (check is None or not check.done()):
                    try:
                        batch = [pending.get(timeout=0.25)]
                    except queue.Empty:
                        continue
                    deadline = time.monotonic() + 0.015
                    while len(batch) < args.max_seqs:
                        try:
                            batch.append(
                                pending.get(timeout=max(0, deadline - time.monotonic()))
                            )
                        except queue.Empty:
                            break
                    process(engine, processor, batch)
                if check is not None:
                    check.result()
            finally:
                for sig, previous in handlers.items():
                    signal.signal(sig, previous)
                server.shutdown()
                thread.join()
                while True:
                    try:
                        _, task = pending.get_nowait()
                    except queue.Empty:
                        break
                    if task.set_running_or_notify_cancel():
                        task.set_exception(RuntimeError("Qwen4 media server stopped"))
