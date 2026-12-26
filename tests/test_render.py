"""app/results/render.py: the transcript .md layout — paragraphs, blocks, header, line index."""

import re
from types import SimpleNamespace

import pytest

from app import config
from app.results import render as render_mod
from app.results.render import _md_body, _md_head, _md_index_rows, _md_paragraphs, render_md
from helpers import DE_SEGS, UK_SEGS, llm_srv

ROW = re.compile(r"^\| (\d+)–(\d+) \| (.+) \|$")


def seg(start, end, text):
    return SimpleNamespace(start=float(start), end=float(end), text=text)


def info(duration, language="ru"):
    return SimpleNamespace(language=language, duration=float(duration))


def meta(**kw):
    base = {"source": "C:\\media\\урок 1.mp3", "model": "large-v3", "task": "transcribe"}
    base.update(kw)
    return base


def index_rows(text):
    """(start, end, title) of every index row in the rendered text."""
    rows = []
    for line in text.split("\n"):
        m = ROW.match(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return rows


def assert_rows_point_at_real_lines(text):
    """Each row starts on its '## title' line; each row ends on the line before the next block (or the last line)."""
    lines = text.split("\n")
    rows = index_rows(text)
    assert rows, "no index rows in the output"
    for i, (start, end, title) in enumerate(rows):
        assert lines[start - 1] == f"## {title}", (i, start, lines[start - 1])
        if i + 1 < len(rows):
            assert lines[end - 1] == "", (i, end, lines[end - 1])
            assert rows[i + 1][0] == end + 1 or lines[rows[i + 1][0] - 1].startswith("## ")
        else:
            assert end == len(lines) - 1  # the file ends with "\n" and a blank body line


def _texts(paras):
    return [[s.text for s in p] for p in paras]


# ---------------------------------------------------------------- md layout


def test_index_rows_start_on_heading_lines_for_three_blocks():
    segs = [
        seg(0, 5, "первая фраза"),
        seg(300, 305, "вторая фраза"),
        seg(650, 655, "третья фраза"),
        seg(1250, 1255, "четвёртая"),
    ]
    text = render_md(segs, info(1300), meta())
    rows = index_rows(text)
    assert [r[2] for r in rows] == ["00:00:00–00:10:00", "00:10:00–00:20:00", "00:20:00–00:21:40"]
    assert_rows_point_at_real_lines(text)


def test_index_rows_still_exact_with_optional_header_lines():
    # languages line, language_mode, prompt and hotwords lines change the head length
    segs = [seg(0, 4, "Hello there everyone"), seg(10, 14, "привет всем"), seg(700, 704, "и снова hello")]
    m = meta(
        source_url="https://example.invalid/v",
        language_mode="multi",
        prompt_source="whisper_prompt.txt",
        hotwords_source="whisper_hotwords.txt",
        title="Курс",
    )
    text = render_md(segs, info(800), m)
    assert "languages: " in text and "language_mode: multi" in text and "source_path:" not in text
    assert_rows_point_at_real_lines(text)


def test_index_row_end_is_clamped_to_duration():
    text = render_md([seg(0, 3, "коротко")], info(42.5), meta())
    assert [r[2] for r in index_rows(text)] == ["00:00:00–00:00:42"]  # hms() truncates 42.5 s
    assert_rows_point_at_real_lines(text)


def test_index_row_end_without_duration_uses_full_block():
    text = render_md([seg(0, 3, "без длительности")], info(0), meta())
    assert index_rows(text)[0][2] == "00:00:00–00:10:00"
    assert_rows_point_at_real_lines(text)


def test_empty_segments_render_header_and_end_marker_without_rows():
    text = render_md([], info(0, language="ru"), meta())
    assert index_rows(text) == []
    assert "<!-- INDEX:END -->" in text and "## Индекс" in text
    assert text.endswith("\n")


def test_segment_crossing_block_border_belongs_to_block_of_its_start():
    text = render_md([seg(590, 620, "через границу")], info(1200), meta())
    titles = [r[2] for r in index_rows(text)]
    assert titles == ["00:00:00–00:10:00"]
    assert "**[00:09:50]** через границу" in text


def test_index_rows_with_custom_block_length(monkeypatch):
    monkeypatch.setattr(config, "MD_BLOCK_MINUTES", 2)
    segs = [seg(10, 12, "a"), seg(130, 132, "b"), seg(250, 252, "c")]
    text = render_md(segs, info(300), meta())
    assert [r[2] for r in index_rows(text)] == ["00:00:00–00:02:00", "00:02:00–00:04:00", "00:04:00–00:05:00"]
    assert_rows_point_at_real_lines(text)


def test_paragraphs_empty_input_gives_empty_list():
    assert _md_paragraphs([], 600) == []


def test_pause_equal_to_gap_does_not_split(monkeypatch):
    monkeypatch.setattr(config, "MD_PARAGRAPH_GAP", 2.0)
    paras = _md_paragraphs([seg(0, 5, "a"), seg(7, 9, "b")], 600)  # gap exactly 2.0
    assert _texts(paras) == [["a", "b"]]


def test_pause_just_over_gap_splits(monkeypatch):
    monkeypatch.setattr(config, "MD_PARAGRAPH_GAP", 2.0)
    paras = _md_paragraphs([seg(0, 5, "a"), seg(7.01, 9, "b")], 600)
    assert _texts(paras) == [["a"], ["b"]]


def test_length_equal_to_max_does_not_split(monkeypatch):
    monkeypatch.setattr(config, "MD_PARAGRAPH_MAX", 10.0)
    paras = _md_paragraphs([seg(0, 4, "a"), seg(4, 10, "b")], 600)  # 10 s from the first start
    assert _texts(paras) == [["a", "b"]]


def test_length_over_max_splits(monkeypatch):
    monkeypatch.setattr(config, "MD_PARAGRAPH_MAX", 10.0)
    paras = _md_paragraphs([seg(0, 4, "a"), seg(4, 10.5, "b")], 600)
    assert _texts(paras) == [["a"], ["b"]]


def test_block_border_splits_even_without_pause(monkeypatch):
    monkeypatch.setattr(config, "MD_PARAGRAPH_GAP", 100.0)
    paras = _md_paragraphs([seg(598, 599.5, "до"), seg(600.5, 601, "после")], 600)
    assert _texts(paras) == [["до"], ["после"]]


def test_language_change_splits_paragraph():
    paras = _md_paragraphs([seg(0, 1, "привет"), seg(1.1, 2, "hello")], 600)
    assert _texts(paras) == [["привет"], ["hello"]]


def test_neutral_fragment_does_not_split_or_reset_language():
    # "123" and "..." have no letters: script_lang is None, so the paragraph keeps its language
    segs = [seg(0, 1, "привет"), seg(1.1, 2, "123"), seg(2.1, 3, "..."), seg(3.1, 4, "мир")]
    assert _texts(_md_paragraphs(segs, 600)) == [["привет", "123", "...", "мир"]]


def test_neutral_first_fragment_then_language_change_splits_after_it():
    segs = [seg(0, 1, "♪♪"), seg(1.1, 2, "привет"), seg(2.1, 3, "hello")]
    assert _texts(_md_paragraphs(segs, 600)) == [["♪♪", "привет"], ["hello"]]


def test_empty_text_segment_is_kept_in_paragraph():
    segs = [seg(0, 1, "a"), seg(1.1, 2, ""), seg(2.1, 3, "b")]
    assert _texts(_md_paragraphs(segs, 600)) == [["a", "", "b"]]


def test_md_body_inserts_blank_line_before_each_new_block_heading():
    paras = _md_paragraphs([seg(0, 1, "a"), seg(700, 701, "b")], 600)
    body, heads = _md_body(paras, 600, 800, "en")
    assert body[0] == "## 00:00:00–00:10:00"
    assert body[heads[1][0]] == "## 00:10:00–00:13:20"
    assert body[heads[1][0] - 1] == ""
    assert heads == [(0, "00:00:00–00:10:00"), (heads[1][0], "00:10:00–00:13:20")]


def test_md_body_tags_paragraph_only_when_language_differs_from_main():
    paras = _md_paragraphs([seg(0, 1, "hello"), seg(1.1, 2, "мир")], 600)
    body, _ = _md_body(paras, 600, 10, "en")
    assert "**[00:00:00]** hello" in body  # main language "en": no tag
    assert "**[00:00:01] [ru]** мир" in body  # other language: tagged


def test_md_body_timestamp_uses_first_segment_start_of_paragraph():
    paras = [[seg(65.4, 66, "раз"), seg(67, 68, "два")]]
    body, _ = _md_body(paras, 600, 100, "ru")
    assert body[0] == "## 00:00:00–00:01:40"
    assert body[2] == "**[00:01:05]** раз два"


def test_md_head_uses_source_url_instead_of_source_path():
    head = _md_head([seg(0, 1, "x")], info(1), meta(source_url="https://example.invalid/a"), {"ru": 1.0})
    assert "source_url: https://example.invalid/a" in head
    assert not any(h.startswith("source_path:") for h in head)


def test_md_head_without_source_is_upload_and_title_upload():
    head = _md_head([seg(0, 1, "x")], info(1), {"model": "m", "task": "t"}, {"ru": 1.0})
    assert "source: upload" in head
    assert "# Транскрипция: upload" in head


def test_md_head_languages_line_only_for_several_languages():
    one = _md_head([seg(0, 1, "x")], info(1), meta(), {"ru": 1.0})
    many = _md_head([seg(0, 1, "x")], info(1), meta(), {"ru": 0.6, "en": 0.4})
    assert not any(h.startswith("languages:") for h in one)
    assert "languages: ru 60%, en 40%" in many


def test_md_head_omits_optional_lines_when_metadata_missing():
    head = _md_head([seg(0, 1, "x")], info(1), {}, {"ru": 1.0})
    for prefix in ("source_url:", "source_path:", "language_mode:", "prompt:", "hotwords:"):
        assert not any(h.startswith(prefix) for h in head)
    assert "model: None" in head and "task: None" in head


def test_md_head_title_uses_meta_title_over_file_stem():
    head = _md_head([seg(0, 1, "x")], info(1), meta(title="Лекция: 2"), {"ru": 1.0})
    assert "# Транскрипция: Лекция: 2" in head


def test_md_head_duration_none_is_zero():
    head = _md_head([seg(0, 1, "x")], SimpleNamespace(language="ru", duration=None), meta(), {"ru": 1.0})
    assert "duration: 00:00:00" in head


def test_index_rows_helper_counts_head_and_body_lines():
    rows = _md_index_rows(head_len=3, heads=[(0, "A"), (4, "B")], body_len=9)
    # prefix = 3 head + 2 rows + END + blank = 7; first heading at body[0] -> line 8; second at body[4] -> line 12
    assert rows == ["| 8–11 | A |", "| 12–16 | B |"]


@pytest.mark.parametrize("duration", [1, 600, 1200.4])
def test_render_md_is_deterministic_for_same_segments(duration):
    segs = [seg(0, 2, "раз"), seg(3, 5, "two")]
    a = render_md(segs, info(duration), meta())
    b = render_md(segs, info(duration), meta())

    def strip(t):
        return "\n".join(l for l in t.split("\n") if not l.startswith("transcribed:"))

    assert strip(a) == strip(b)
    assert render_mod.render("md", segs, info(duration), meta()).startswith("---\n")


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
def test_main_language_cyrillic_other_than_ru_keeps_whisper_code(ws):
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="uk")) == "uk"
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="bg")) == "bg"
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="ru")) == "ru"
    assert ws.main_language(DE_SEGS, SimpleNamespace(language="de")) == "de"
    assert ws.main_language([], SimpleNamespace(language="fr")) == "fr"
