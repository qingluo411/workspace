"""Use the real checkpoint encoder, including control tokens split across deltas."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm_cl.qwen4.native_chat import NAME, ParserManager, Qwen4Parser, install


@pytest.fixture(scope="module")
def tok():
    from vllm.tokenizers import get_tokenizer

    path = Path(os.getenv("Q_MODEL", "/data/models/Qwen4-35B-A3B"))
    if not (path / "encoding_qwen4.py").is_file():
        pytest.skip("native Qwen4 tokenizer is unavailable")
    return get_tokenizer(str(path), trust_remote_code=True)


def request(visible=True, choice="auto"):
    return SimpleNamespace(
        include_reasoning=visible,
        tool_choice=choice,
        tools=[SimpleNamespace(function=SimpleNamespace(name="lookup_code"))],
    )


def parse(tok, ids, req, off, width):
    parser = Qwen4Parser(
        tok, chat_template_kwargs={"reasoning_effort": "off" if off else "high"}
    )
    info = parser.parse("", req, True, ids)
    calls = [(tc.name, json.loads(tc.arguments)) for tc in info[2] or []]
    controls = "<think></think>" if off else "<think>"
    prefix = tok.tokenize_segment(controls, allow_special=True)
    assert parser.is_reasoning_end(prefix) == off
    chunks = []
    for a in range(0, len(ids), width):
        delta = parser.parse_delta(
            "", ids[a : a + width], req, prefix, finished=a + width >= len(ids)
        )
        if delta is not None:
            chunks.append(delta)
    assert ("".join(x.reasoning or "" for x in chunks) or None) == info[0]
    assert ("".join(x.content or "" for x in chunks) or None) == info[1]
    ds = [d for x in chunks for d in x.tool_calls]
    assert [d.index for d in ds] == list(range(len(calls)))
    assert all(d.id for d in ds) and len({d.id for d in ds}) == len(ds)
    assert [(d.function.name, json.loads(d.function.arguments)) for d in ds] == calls
    return info[0], info[1], calls


def tool(city):
    return f"<tool_call>\n<function=lookup_code>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>"


@pytest.mark.parametrize("width", [1, 2, 3, 4, 129])
@pytest.mark.parametrize("off", [True, False])
def test_native_chat_calls_and_unicode(tok, width, off):
    text = (
        ("" if off else "思考🛠️</think>")
        + "准备查询🏞"
        + tool("Paris")
        + tool("Rome")
        + "<|im_end|>"
    )
    ids = tok.tokenize_segment(text, allow_special=True)
    for visible in (True, False):
        reasoning, content, calls = parse(tok, ids, request(visible), off, width)
        assert reasoning == ("思考🛠️" if visible and not off else None)
        assert content == "准备查询🏞"
        assert calls == [("lookup_code", {"city": s}) for s in ("Paris", "Rome")]


@pytest.mark.parametrize(
    "text,special,choice",
    [
        (tool("Paris"), False, "auto"),
        (tool("Rome"), True, "none"),
        (tool("Paris").replace("lookup_code", "unknown"), True, "auto"),
        (tool("Paris")[:-14], True, "auto"),
        ("<tool_call>bad</tool_call>", True, "auto"),
    ],
)
def test_no_false_native_call(tok, text, special, choice):
    ids = tok.tokenize_segment(text, allow_special=special)
    assert parse(tok, ids, request(choice=choice), True, 2) == (None, text, [])


def test_native_chat_truncated_reasoning(tok):
    ids = tok.tokenize_segment("unfinished 😄")
    assert parse(tok, ids, request(False), False, 1) == (None, None, [])
    assert parse(tok, ids, request(), False, 4) == ("unfinished 😄", None, [])
    with pytest.raises(ValueError, match="auto or none"):
        Qwen4Parser(tok).adjust_request(request(choice="required"))


def test_install_keeps_other_parser_dispatch(monkeypatch):
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    monkeypatch.setattr(
        ParserManager, "get_parser", ParserManager.__dict__["get_parser"]
    )
    for cls, name in (
        (ReasoningParserManager, "reasoning_parsers"),
        (ToolParserManager, "tool_parsers"),
    ):
        monkeypatch.setattr(cls, name, dict(getattr(cls, name)))
    install()
    install()
    assert ParserManager.get_parser() is None
    assert ParserManager.get_parser(NAME, NAME, True) is Qwen4Parser
    with pytest.raises(ValueError, match="paired"):
        ParserManager.get_parser(NAME, None, True)
