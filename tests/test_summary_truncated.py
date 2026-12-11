"""The model's answer is cut off by the length limit (finish_reason=length): the summary must not lose the end of the recording."""
import contextlib
import io
import json
import re

import pytest

import app.summary.llm as llm_mod
import app.summary.summarize as summ
from test_summary import settle_llm


class FakeLLM:
    """Answers with a section holding markers from the text; more than max_marks markers — the answer is cut off."""

    def __init__(self, ws, max_marks):
        self.ws, self.max_marks, self.calls = ws, max_marks, []

    def ensure(self):
        pass

    def n_ctx(self):
        return None

    def using(self):
        return contextlib.nullcontext()

    def chat(self, messages, should_stop=None, progress=None):
        text = messages[1]["content"]
        self.calls.append(text)
        if progress:
            progress(0.9)
        if any(text.startswith(summ.SUMMARY_PROMPTS[k]["merge"]) for k in ("ru", "en")):
            return "## Обзор\n> всё\n\n## Выводы\n> итог"
        marks = re.findall(r"M\d{3}", text)
        out = "# Конспект\n\n## Раздел " + marks[0] + "\n" + "\n".join("- " + m for m in marks) + "\n\n---"
        if len(marks) > self.max_marks:
            raise self.ws.LLMTruncated("\n".join(out.split("\n")[:5]) + "\n- обор")
        return out


def transcript(n):
    return "\n\n".join(f"M{i:03d} " + "т" * 400 for i in range(n))


@pytest.mark.parametrize("n,chunk", [(40, 60000), (200, 30000)])
def test_truncated_parts_are_split_and_nothing_is_lost(ws, monkeypatch, n, chunk):
    fake = FakeLLM(ws, 20)
    monkeypatch.setattr(llm_mod, "llm", fake)
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", chunk)
    seen = []
    out = ws.summarize_md(transcript(n), "ru", progress=seen.append)
    assert re.findall(r"^- (M\d{3})", out, re.M) == [f"M{i:03d}" for i in range(n)]
    assert "обор" not in out and "# Конспект" not in out.replace("## ", "")
    assert out.startswith("## Обзор") and out.rstrip().endswith("> итог")
    assert seen == sorted(seen) and seen[-1] <= 1


def test_always_truncated_is_bounded_and_drops_broken_line(ws, monkeypatch):
    fake = FakeLLM(ws, 0)
    monkeypatch.setattr(llm_mod, "llm", fake)
    out = ws.summarize_md(transcript(100), "ru")
    assert "обор" not in out and "## Раздел" in out
    assert len(fake.calls) <= 2 + 2 * (2 ** (summ.SUMMARY_MAX_SPLITS + 1) - 1)


def test_merge_request_fits_limit(ws, monkeypatch):
    fake = FakeLLM(ws, 10 ** 6)
    monkeypatch.setattr(llm_mod, "llm", fake)
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 1000)
    out = ws.summarize_md(transcript(300), "ru")
    assert len(fake.calls[-1]) <= 1000 + len(summ.SUMMARY_PROMPTS["ru"]["merge"]) + 2
    assert "- M299" in out


def test_empty_parts_give_empty_summary(ws, monkeypatch):
    fake = FakeLLM(ws, 1)
    fake.chat = lambda *a, **k: ""
    monkeypatch.setattr(llm_mod, "llm", fake)
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 1000)
    assert ws.summarize_md(transcript(10), "ru") == ""


def test_halves_keep_text(ws):
    t = transcript(21)
    a, b = summ._halves(t)
    assert a + "\n\n" + b == t and abs(len(a) - len(b)) < 1000
    assert summ._halves("x" * 9000) == [] and summ._halves("a\n\nb") == []


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_chat_checks_finish_reason(ws, monkeypatch, finish):
    settle_llm()  # a job thread of an earlier test may still be inside chat()
    lines = [{"choices": [{"delta": {"content": "текст"}, "finish_reason": None}]},
             {"choices": [{"delta": {}, "finish_reason": finish}]},
             {"choices": [], "usage": {}}]
    raw = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(raw.encode()))
    if finish == "stop":
        assert llm_mod.llm.chat([]) == "текст"
    else:
        with pytest.raises(ws.LLMTruncated) as e:
            llm_mod.llm.chat([])
        assert e.value.text == "текст"
    assert llm_mod.llm.active == 0
