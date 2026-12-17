"""Inline media restrictions and error handling without loading the model."""

import base64
import io

import pytest
from media_http import decode_url, parse
from PIL import Image


def inline(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return {
        "url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    }


def test_inline_images():
    arg = inline(Image.new("RGB", (8, 6), "red"))
    assert decode_url(arg).getpixel((0, 0)) == (255, 0, 0)
    one = {"type": "image_url", "image_url": arg}
    content = [one, one, {"type": "text", "text": "Answer"}]
    body = {"messages": [{"role": "user", "content": content}]}
    parts, opts, steps = parse(body)
    assert (
        [p["type"] for p in parts] == ["image", "image", "text"]
        and not opts
        and steps == 32
    )
    with pytest.raises(ValueError):
        parse(dict(body, max_tokens=True))
    with pytest.raises(ValueError):
        parse(dict(body, stream="true"))
    with pytest.raises(ValueError):
        parse(dict(body, max_tokens=0))
    with pytest.raises(ValueError):
        decode_url(inline(Image.new("RGB", (2048, 1024))))
    with pytest.raises(ValueError):
        parse({"messages": [{"role": "user", "content": [one]}]})
    content.insert(0, one)
    with pytest.raises(ValueError):
        parse(body)


@pytest.mark.parametrize(
    "url",
    [
        "https://invalid.example",
        "file:///invalid",
        "data:image/png;base64,INVALID",
        "data:image/jpeg;base64,AA==",
        "data:video/avi;base64,AA==",
    ],
)
def test_reject_invalid_media(url):
    with pytest.raises(ValueError):
        decode_url({"url": url}, url.startswith("data:video"))


def test_single_frame_jpeg():
    stream = io.BytesIO()
    Image.new("RGB", (16, 12), "blue").save(stream, format="JPEG")
    url = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()
    decoded = decode_url({"url": url})
    assert decoded.size == (16, 12) and decoded.getpixel((0, 0))[2] > 250


def test_conversation_limits():
    from media_http import conversation

    image = {"type": "image_url", "image_url": inline(Image.new("RGB", (4, 4), "red"))}
    prompt = {"role": "user", "content": [image, {"type": "text", "text": "Look"}]}
    answer = {"role": "assistant", "content": "OK"}
    question = {"role": "user", "content": "Color?"}
    history = [{"role": "system", "content": "Help"}, prompt, answer, question]
    rendered, opts, steps = conversation(
        {"messages": history, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert [m["role"] for m in rendered] == ["system", "user", "assistant", "user"]
    assert rendered[1]["content"][0]["type"] == "image" and not opts and steps == 32
    for invalid in (
        [],
        [answer],
        [prompt, prompt],
        [prompt, answer],
        [prompt, answer] * 2 + [prompt],
    ):
        with pytest.raises(ValueError):
            conversation({"messages": invalid})
    with pytest.raises(ValueError):
        conversation({"messages": history, "stream_options": {"include_usage": True}})


def test_cumulative_media_stream():
    from types import SimpleNamespace

    from media_http import MediaRequest

    task = MediaRequest()
    task.stream = task.usage = True
    assert task.set_running_or_notify_cancel()
    prompt = {"prompt_token_ids": [1, 2, 3]}

    def push(text, finished=False):
        out = SimpleNamespace(
            text=text, finish_reason="stop" if finished else None, token_ids=list(text)
        )
        task.update(
            SimpleNamespace(
                outputs=[out],
                finished=finished,
                prompt_token_ids=[1, 2, 3],
                num_cached_tokens=0,
            ),
            prompt,
            1,
        )

    push("r")
    events = task.result(timeout=0)
    assert events.get_nowait()["choices"][0]["delta"] == {"role": "assistant"}
    assert events.get_nowait()["choices"][0]["delta"] == {"content": "r"}
    with pytest.raises(RuntimeError):
        push("blue")
    push("red", True)
    assert events.get_nowait()["choices"][0]["delta"] == {"content": "ed"}
    assert events.get_nowait()["choices"][0]["finish_reason"] == "stop"
    assert events.get_nowait()["usage"]["completion_tokens"] == 3
    assert events.get_nowait() is None


def test_cancel_stops_only_disconnected_media_request(monkeypatch):
    from types import SimpleNamespace

    import media_http as media

    a, b = media.MediaRequest(), media.MediaRequest()
    prompt = {"prompt_token_ids": [1, 2]}
    monkeypatch.setattr(media, "prepare", lambda *args: (prompt, None, 0))
    aborted = []

    def enqueue(uid, *args):
        if uid == a.uid:
            a.closed.set()

    out = SimpleNamespace(text="2", token_ids=[2], finish_reason="stop")
    llm = SimpleNamespace(
        add_request=enqueue,
        abort_request=aborted.extend,
        has_unfinished_requests=lambda: True,
        step=lambda: [
            SimpleNamespace(
                request_id=b.uid,
                prompt_token_ids=[1, 2],
                num_cached_tokens=0,
                outputs=[out],
                finished=True,
            )
        ],
    )
    media.process(SimpleNamespace(llm_engine=llm), None, [({}, a), ({}, b)])
    assert (
        aborted == [a.uid]
        and b.result(timeout=0)["choices"][0]["message"]["content"] == "2"
    )


def test_odd_and_max_video_frames_keep_original_timing(tmp_path):
    from media_fixtures import extended

    extended(tmp_path)
    for frames, fps in ((1, 1), (3, 2), (8, 4), (9, 4)):
        raw = (tmp_path / f"green-{frames}.avi").read_bytes()
        url = "data:video/avi;base64," + base64.b64encode(raw).decode()
        video = {"type": "video_url", "video_url": {"url": url}}
        body = {
            "messages": [
                {"role": "user", "content": [video, {"type": "text", "text": "Color?"}]}
            ]
        }
        if frames == 9:
            with pytest.raises(ValueError, match="1-8"):
                parse(body)
            continue
        parts, options, _ = parse(body)
        assert parts[0]["video"].shape == (max(2, frames), 224, 224, 3)
        (meta,) = options["videos_kwargs"]["video_metadata"]
        assert meta.fps == fps and meta.total_num_frames == frames
        assert meta.frames_indices == ([0, 0] if frames == 1 else list(range(frames)))
        if frames == 1:
            assert (parts[0]["video"][0] == parts[0]["video"][1]).all()
            assert meta.timestamps == [0, 0]
        assert not options["videos_kwargs"]["do_sample_frames"]


def test_checkpoint_video_grid_and_time_tags(tmp_path):
    import os
    from pathlib import Path

    from media_fixtures import extended
    from media_http import conversation
    from transformers import AutoProcessor

    model = Path(os.getenv("Q_MODEL", "/data/models/Qwen4-35B-A3B"))
    if not (model / "processing_qwen4.py").is_file():
        pytest.skip("the local checkpoint processor is unavailable")
    proc = AutoProcessor.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    extended(tmp_path)
    for count in (1, 3, 8):
        raw = (tmp_path / f"green-{count}.avi").read_bytes()
        url = "data:video/avi;base64," + base64.b64encode(raw).decode()
        content = [
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "text", "text": "Color?"},
        ]
        history, options, _ = conversation(
            {"messages": [{"role": "user", "content": content}]}
        )
        data = proc.apply_chat_template(
            history,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            reasoning_effort="off",
            processor_kwargs=options,
        )
        grid = data["video_grid_thw"]
        ids = data["input_ids"]
        text = proc.tokenizer.decode(ids[0].tolist())
        assert int(grid[0, 0]) == (count + 1) // 2
        assert int((ids == 248057).sum()) == int(grid.prod(-1).sum() // 4) > 0
        assert text.count(" seconds>") == int(grid[0, 0])
        if count == 1:
            assert "<0.0 seconds>" in text
        print(
            "processed video",
            count,
            grid.tolist(),
            int((ids == 248057).sum()),
            text[:65],
        )
