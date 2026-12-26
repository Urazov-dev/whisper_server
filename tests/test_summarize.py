"""app/summary/summarize.py: prompts, part splitting, truncated answers, the section index, file writing."""

import contextlib
import importlib
import json
import random
import re
import threading
import time
import unicodedata
from pathlib import Path

import pytest

import app.summary.llm as llm_mod
import app.summary.summarize as summ
from app.summary import summarize
from helpers import fine_progress, llm_srv

ws = importlib.import_module("server_facade")


ROW = re.compile(
    r"^\| \[(?P<h>.+?)\]\(#(?P<a>[^)]+)\) \| (?P<s>\d+)–(?P<e>\d+) \| (?P<about>.*) \| "
    r"\[\[#(?P<o>.+)\]\] \|$"
)


FENCE = re.compile(r"^\s*(```|~~~)")


def gh_slug(h):
    """GitHub reference (github-slugger): lower case, space -> '-', drop punctuation and symbols;
    letters, digits, diacritics (category M), '-' and '_' stay."""
    out = []
    for c in h.lower():
        if c == " ":
            out.append("-")
        elif c in "-_" or unicodedata.category(c)[0] in "LMN":
            out.append(c)
    return "".join(out)


def file_headings(lines):
    """Line numbers (1-based) of ## headings outside code blocks — from the finished file."""
    res, fence = [], False
    for n, line in enumerate(lines, 1):
        if FENCE.match(line):
            fence = not fence
            continue
        if not fence and line.startswith("## "):
            res.append(n)
    return res


def parse_rows(out):
    return [m.groupdict() for m in (ROW.match(l) for l in out.split("\n")) if m]


def check_index(out, expect_rows=None):
    """Check of the finished file: every index row leads to its heading, the line range exactly
    covers the section (first line — the heading, last — the non-empty line before the next ## or the end)."""
    lines = out.split("\n")
    rows = parse_rows(out)
    heads = file_headings(lines)
    assert rows, "индекс пуст"
    assert len(rows) == len(heads), f"строк индекса {len(rows)}, разделов в файле {len(heads)}"
    if expect_rows is not None:
        assert len(rows) == expect_rows
    for r in rows:
        s, e, h = int(r["s"]), int(r["e"]), r["h"]
        assert lines[s - 1] == f"## {h}", f"строка {s}: {lines[s - 1]!r} != ## {h!r}"
        nxt = next((n for n in heads if n > s), len(lines) + 1)
        assert s <= e < nxt, f"диапазон {s}–{e} выходит за раздел (следующий заголовок {nxt})"
        assert lines[e - 1].strip(), f"строка {e} пустая — конец раздела не на тексте"
        assert all(not lines[k].strip() for k in range(e, nxt - 1)), "в конце раздела пропущен текст"
        assert r["a"] == gh_slug(h), f"якорь {r['a']!r} != slug {gh_slug(h)!r} для {h!r}"
        assert r["o"] == h
    return rows


def run(text, title="Summary: lec.mp3", lang="en"):
    return summ.add_index(title, text, lang)


def sec(*heads_bodies):
    """Build the text: (heading, body) pairs."""
    return "\n".join(f"## {h}\n{b}" for h, b in heads_bodies)


SEPARATORS = ["\u2028", "\x0c", "\x85", "\x1c", "\x0b", "\u2029"]


@pytest.fixture
def out_dir(tmp_path):
    d = tmp_path / "папка с пробелами"
    d.mkdir()
    return d


class _FakeLLM:
    """Text model stub: answers in call order; no network and no llama-server."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def ensure(self):
        pass

    def n_ctx(self):
        return 0

    def using(self):
        return contextlib.nullcontext()

    def chat(self, messages, should_stop=None, progress=None):
        self.calls.append(messages)
        return self.answers.pop(0)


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


# ---------------------------------------------------------------- renamed helpers on plain data


@pytest.mark.parametrize(
    "text, expected",
    [
        ("---\nlanguage: ru\n---\nbody", "ru"),
        ("---\r\nlanguage: en\r\n---\r\n", "en"),
        ("---\nlanguage: he-IL\n---", "he-IL"),
        ("no frontmatter at all", None),
        ("x" * 2500 + "\nlanguage: de\n", None),
        ("", None),
    ],
)
def test_md_language_reads_frontmatter(text, expected):
    assert summarize.md_language(text) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("ru", "ru"),
        ("en", "en"),
        ("he", "en"),
        ("de", "en"),
        (None, "en"),
        ("", "en"),
    ],
)
def test_summary_prompt_lang_falls_back_to_english(value, expected):
    assert summarize.summary_prompt_lang(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("ru", "ru"),
        ("en", "en"),
        ("  RU\n", "ru"),  # stripped and lower-cased
        ("En", "en"),
        ("auto", "auto"),
        ("", "auto"),
        (None, "auto"),
        ("de", "auto"),  # not a summary language: the language of the recording
        ("ru-RU", "auto"),  # only the exact codes count
        (5, "auto"),  # not a string
    ],
)
def test_summary_target_is_ru_en_else_auto(value, expected):
    assert summarize.summary_target(value) == expected


# ---------------------------------------------------------------- summaries through the text model


def test_chunk_short_text_is_one_part(ws):
    assert summ._chunk_text("короткий текст", 100) == ["короткий текст"]


def test_chunk_empty_text_gives_no_parts(ws):
    assert summ._chunk_text("", 100) == []


def test_chunk_packs_paragraphs_under_limit_without_losing_any(ws):
    paras = [f"абзац {i} " + "я" * 21 for i in range(6)]  # 30 characters each
    chunks = summ._chunk_text("\n\n".join(paras), 100)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 2  # three paragraphs per part: 30+2+30+2+30 = 94
    assert [p for c in chunks for p in c.split("\n\n")] == paras


def test_chunk_oversized_paragraph_is_hard_split(ws):
    para = "а" * 250
    chunks = summ._chunk_text(para, 100)
    assert [len(c) for c in chunks] == [100, 100, 50]
    assert "".join(chunks) == para


def test_chunk_oversized_paragraph_flushes_previous_part_first(ws):
    big = "б" * 250
    chunks = summ._chunk_text("short\n\n" + big, 100)
    assert chunks[0] == "short"
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks[1:]) == big


def test_chunk_paragraph_exactly_at_limit_not_split(ws):
    para = "в" * 100
    assert summ._chunk_text(para, 100) == [para]
    assert summ._chunk_text(para + "\n\nx", 100) == [para, "x"]


def test_chunk_property_no_text_lost_for_many_limits(ws):
    rng = random.Random(7)
    paras = ["".join(rng.choice("абвгд ab.,") for _ in range(rng.randint(1, 300))) for _ in range(120)]
    text = "\n\n".join(paras)
    norm = re.sub(r"\s", "", text)
    for limit in (50, 97, 500, 5000):
        chunks = summ._chunk_text(text, limit)
        assert all(len(c) <= limit for c in chunks), limit
        assert re.sub(r"\s", "", "".join(chunks)) == norm, limit


def test_summarize_single_part_one_request_en(ws, llm_srv):
    out = ws.summarize_md("# Расшифровка\n\n[00:00:01] Привет", "en")
    assert out == "Тезисы готовы"
    assert len(llm_srv.requests) == 1
    msgs = llm_srv.requests[0][1]["messages"]
    assert msgs[0]["role"] == "system" and "always write the summary in English" in msgs[0]["content"]
    assert "[00:00:01] Привет" in msgs[1]["content"]


def test_summarize_ru_prompt_and_other_lang_gets_english_prompt_with_language(ws, llm_srv):
    ws.summarize_md("текст", "ru")
    assert "конспект всегда пиши по-русски" in llm_srv.requests[-1][1]["messages"][0]["content"]
    ws.summarize_md("текст", "fr")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in the transcript's language (ISO code 'fr')" in sys_msg
    assert "always write the summary in English" not in sys_msg


def test_summarize_multi_part_map_then_merge(ws, llm_srv, monkeypatch):
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 200)
    llm_srv.n_ctx = None  # the limit is SUMMARY_CHUNK_CHARS as is
    md = "\n\n".join(f"абзац {i:02d} " + "ж" * 81 for i in range(5))  # 90 characters each
    out = ws.summarize_md(md, "en")
    assert out.count("Тезисы готовы") == 4  # shared sections + three parts, nothing lost
    reqs = [b["messages"][1]["content"] for _, b in llm_srv.requests]
    assert len(reqs) == 4  # 3 parts of 2+2+1 paragraphs and a merge
    assert "This is part 1 of 3" in reqs[0] and "This is part 3 of 3" in reqs[2]
    merge = reqs[3]
    assert merge.startswith(summ.SUMMARY_PROMPTS["en"]["merge"])
    assert merge.count("Тезисы готовы") == 3


def test_summarize_limit_from_n_ctx(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 8192
    ws.summarize_md("коротко")
    assert seen == [
        int((8192 - llm_mod.LLM_MAX_TOKENS - 1500) * 2.5)
    ]  # (8192 - 4096 - 1500) * 2.5 = 6490 with the default settings


def test_summarize_small_n_ctx_has_floor_of_4000(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 2048
    ws.summarize_md("коротко")
    assert seen == [4000]


def test_summarize_huge_n_ctx_capped_by_chunk_chars(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 1_000_000
    ws.summarize_md("коротко")
    assert seen == [summ.SUMMARY_CHUNK_CHARS]


def test_summarize_missing_n_ctx_uses_default_limit(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = None
    ws.summarize_md("коротко")
    assert seen == [summ.SUMMARY_CHUNK_CHARS]


def test_summarize_ensure_failure_sends_no_chat(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 2
    with pytest.raises(RuntimeError):
        ws.summarize_md("текст")
    assert llm_srv.requests == []


def test_summarize_long_transcript_maps_every_part(ws, llm_srv):
    paras = [f"[00:{i // 60:02d}:{i % 60:02d}] маркер M{i:04d} " + "т" * 80 for i in range(2600)]
    md = "\n\n".join(paras)  # ~260k characters: several parts of 60k
    ws.summarize_md(md, "ru")
    part_reqs = [b["messages"][1]["content"] for _, b in llm_srv.requests[:-1]]
    merge_req = llm_srv.requests[-1][1]["messages"][1]["content"]
    assert len(part_reqs) >= 4
    assert all(len(p) < summ.SUMMARY_CHUNK_CHARS + 1000 for p in part_reqs)
    joined = "\n".join(part_reqs)
    missing = [i for i in range(2600) if f"M{i:04d}" not in joined]
    assert missing == []
    assert merge_req.startswith(summ.SUMMARY_PROMPTS["ru"]["merge"])


def test_summarize_empty_transcript_still_one_request(ws, llm_srv):
    assert ws.summarize_md("", "en") == "Тезисы готовы"
    assert len(llm_srv.requests) == 1


def test_write_three_formats_en(ws, tmp_path):
    paths = ws.write_summary("Тезис 1\n- пункт", tmp_path, "lec", ["md", "txt", "json"], "en", "lec.mp3")
    names = sorted(Path(p).name for p in paths)
    assert names == ["summary_lec.json", "summary_lec.md", "summary_lec.txt"]
    md = (tmp_path / "summary_lec.md").read_text(encoding="utf-8")
    assert md.startswith("# Summary: lec.mp3\n\n") and "Тезис 1" in md
    assert (tmp_path / "summary_lec.txt").read_text(encoding="utf-8") == "Тезис 1\n- пункт\n"
    data = json.loads((tmp_path / "summary_lec.json").read_text(encoding="utf-8"))
    assert data == {"source": "lec.mp3", "language": "en", "summary": "Тезис 1\n- пункт"}


def test_write_ru_title_and_raw_cyrillic_in_json(ws, tmp_path):
    ws.write_summary("Итог", tmp_path, "лекция", ["md", "json"], "ru", "Лекция.mp3")
    assert (tmp_path / "summary_лекция.md").read_text(encoding="utf-8").startswith("# Саммари: Лекция.mp3")
    raw = (tmp_path / "summary_лекция.json").read_text(encoding="utf-8")
    assert "Итог" in raw and "\\u" not in raw  # ensure_ascii=False


def test_write_srt_vtt_only_falls_back_to_md(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", ["srt", "vtt"], "en", "a.mp3")
    assert [Path(p).name for p in paths] == ["summary_a.md"]


def test_write_empty_formats_falls_back_to_md(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", [], "en", "a.mp3")
    assert [Path(p).name for p in paths] == ["summary_a.md"]


def test_write_skips_subtitle_formats_in_mixed_list(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", ["srt", "md", "json"], "en", "a.mp3")
    assert sorted(Path(p).name for p in paths) == ["summary_a.json", "summary_a.md"]


def test_write_stem_with_spaces_cyrillic_and_parentheses(ws, tmp_path):
    stem = "Лекция 1 (часть 2) final"
    paths = ws.write_summary("x", tmp_path, stem, ["md"], "en", "src")
    assert Path(paths[0]).name == f"summary_{stem}.md"
    assert Path(paths[0]).is_file()


def test_write_overwrites_previous_summary(ws, tmp_path):
    ws.write_summary("старый текст", tmp_path, "a", ["txt"], "en", "a.mp3")
    ws.write_summary("новый", tmp_path, "a", ["txt"], "en", "a.mp3")
    assert (tmp_path / "summary_a.txt").read_text(encoding="utf-8") == "новый\n"


def test_write_windows_source_path_kept_in_json(ws, tmp_path):
    src = "C:\\media\\лекции\\день 1.mp4"
    ws.write_summary("x", tmp_path, "a", ["json"], "en", src)
    assert json.loads((tmp_path / "summary_a.json").read_text(encoding="utf-8"))["source"] == src


def test_write_one_megabyte_summary(ws, tmp_path):
    text = "тезис " * 170_000  # ~1 MB
    paths = ws.write_summary(text, tmp_path, "big", ["md"], "en", "big.mp3")
    assert Path(paths[0]).stat().st_size > 1_000_000


# ---------------------------------------------------------------- summary section index


def test_basic_index_table_and_labels():
    out = run("## Overview\n> about the talk\nbody one\n\n## Key points\n- [00:01:00] point\n")
    lines = out.split("\n")
    assert lines[0] == "# Summary: lec.mp3"
    assert lines[2] == "**Index.** Read the index first, then only the lines you need."
    assert lines[4] == "| Section | Lines | About | Obsidian |"
    rows = check_index(out, expect_rows=2)
    assert rows[0]["h"] == "Overview" and rows[0]["about"] == "about the talk"
    assert rows[1]["h"] == "Key points" and rows[1]["about"] == ""
    assert "[Overview](#overview)" in out and "[[#Overview]]" in out


def test_ranges_consistent_with_trailing_blank_lines_and_subheadings():
    text = "## A\n> first\ntext\n\n\n### sub\nmore\n\n\n## B\n\n> second\n- item\n   \n\t\n## C\nlast line\n\n"
    check_index(run(text), expect_rows=3)


def test_last_section_runs_to_end_of_file():
    out = run("## A\na\n\n## B\nb1\nb2\nb3")
    rows = check_index(out, expect_rows=2)
    assert int(rows[1]["e"]) == len(out.split("\n")) - 1  # the last body line, without the trailing \n


def test_section_with_only_heading_is_single_line_range():
    out = run("## A\n## B\nbody")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["s"] == rows[0]["e"]


def test_h1_inside_section_is_not_a_section():
    out = run("# Big\n## A\na\n# Another\nmore\n## B\nb")
    rows = check_index(out, expect_rows=2)
    assert "Big" not in [r["h"] for r in rows]


@pytest.mark.parametrize(
    "text",
    [
        "## Only one\nbody",
        "no headings at all",
        "",
        "##Glued\n###Deeper\n#  Single hash\n",
    ],
)
def test_fewer_than_two_sections_keeps_old_format(text):
    out = run(text)
    assert out == f"# Summary: lec.mp3\n\n{text.strip()}\n"


def test_empty_heading_marks_do_not_count_as_section_text():
    # "##" without text is not a heading; "## " with a trailing space neither
    assert run("##\n## \nbody") == "# Summary: lec.mp3\n\n##\n## \nbody\n"


def test_output_ends_with_single_newline():
    out = run(sec(("A", "a"), ("B", "b")) + "\n\n\n")
    assert out.endswith("b\n") and not out.endswith("\n\n")


def test_large_summary_many_sections_fast_and_consistent():
    text = "\n".join(f"## Topic {i}\n> d{i}\n" + "line\n" * 3 for i in range(400))
    t0 = time.time()
    out = run(text)
    assert time.time() - t0 < 5
    check_index(out, expect_rows=400)


def test_heading_inside_backtick_fence_is_hidden():
    out = run("## A\nx\n```\n## fake\n```\n## B\ny")
    rows = check_index(out, expect_rows=2)
    assert [r["h"] for r in rows] == ["A", "B"]


def test_heading_inside_tilde_fence_is_hidden():
    out = run("## A\n~~~\n## fake\n~~~\n## B\ny")
    assert [r["h"] for r in check_index(out, expect_rows=2)] == ["A", "B"]


def test_fence_with_info_string_is_fence():
    out = run("## A\n```python\n## fake\n```\n## B\ny")
    assert [r["h"] for r in check_index(out, expect_rows=2)] == ["A", "B"]


def test_section_range_spans_fenced_block():
    out = run("## A\nx\n```\n## fake\n```\nafter fence\n## B\ny")
    rows = check_index(out, expect_rows=2)
    # section A includes the code block and the line after it; B starts right after them
    assert int(rows[0]["e"]) == int(rows[1]["s"]) - 1
    assert out.split("\n")[int(rows[0]["e"]) - 1] == "after fence"


def test_unclosed_fence_hides_later_headings():
    out = run("## A\na\n## B\n```\n## C\nc")
    rows = check_index(out, expect_rows=2)
    assert [r["h"] for r in rows] == ["A", "B"]
    assert int(rows[1]["e"]) == len(out.split("\n")) - 1


def test_only_heading_before_unclosed_fence_gives_no_index():
    out = run("## A\n```\n## B\n## C")
    assert out == "# Summary: lec.mp3\n\n## A\n```\n## B\n## C\n"


def test_indented_heading_is_not_indexed():
    out = run("## A\na\n   ## B\nb")
    assert out == "# Summary: lec.mp3\n\n## A\na\n   ## B\nb\n"  # one section — no index


def test_tilde_inside_backtick_fence_does_not_close_it():
    out = run("## A\n```\n~~~\n## Hidden\n```\nz")
    assert "Hidden" not in [r["h"] for r in parse_rows(out)]


def test_nested_shorter_fence_inside_longer_fence():
    out = run("## A\n````md\n```\n## Hidden\n```\n````\n## B\nz")
    assert [r["h"] for r in parse_rows(out)] == ["A", "B"]


def test_inline_triple_backticks_line_is_not_a_fence():
    out = run("## A\n```a``` tail\n## B\nz")
    assert [r["h"] for r in parse_rows(out)] == ["A", "B"]


def test_four_space_indented_fence_is_not_a_fence():
    out = run("## A\n    ```\n## B\nx\n    ```\n")
    assert [r["h"] for r in parse_rows(out)] == ["A", "B"]


@pytest.mark.parametrize(
    "heading, anchor",
    [
        ("Hello World", "hello-world"),
        ("Общие выводы", "общие-выводы"),
        ("Ёжик в тумане", "ёжик-в-тумане"),
        ("שלום עולם", "שלום-עולם"),
        ("Pros & Cons!", "pros-cons"),
        ("Ключевые тезисы: 2025 (итог)", "ключевые-тезисы-2025-итог"),
        ("Part-2 of 3", "part-2-of-3"),
        ("Hyphen - dash", "hyphen---dash"),
        ("Ça va? Oui!", "ça-va-oui"),
        ("Apostrophe's test", "apostrophes-test"),
        ("Curly ’quote’", "curly-quote"),
        ("Brackets (x)", "brackets-x"),
        ("Digits 2024 and 42", "digits-2024-and-42"),
        ("2–4 предложения", "2-4-предложения"),
        ("Emoji 🚀 here", "emoji-here"),
        ("Snake_case name", "snake-case-name"),
        ("Version 3.0.1 — beta", "version-301-beta"),
    ],
)
def test_slug_matches_github_algorithm(heading, anchor):
    out = run(f"## {heading}\nbody\n## Other\nbody")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["a"] == anchor


def test_cyrillic_and_hebrew_sections_link_to_their_headings():
    out = run(sec(("Тезисы по порядку", "t"), ("שלום עולם", "h"), ("Выводы", "v")))
    check_index(out, expect_rows=3)


def test_hebrew_niqqud_heading_text_is_preserved():
    out = run("## שָׁלוֹם\nbody\n## Other\nbody")
    assert "## שָׁלוֹם" in out.split("\n")


def test_duplicate_headings_get_numbered_and_stay_linkable():
    out = run(sec(("Overview", "a"), ("Overview", "b"), ("Overview", "c")))
    rows = check_index(out, expect_rows=3)
    assert [r["h"] for r in rows] == ["Overview", "Overview (2)", "Overview (3)"]
    assert [r["a"] for r in rows] == ["overview", "overview-2", "overview-3"]


def test_case_insensitive_duplicates_are_renamed():
    rows = check_index(run(sec(("Foo", "a"), ("FOO", "b"))), expect_rows=2)
    assert rows[1]["h"] == "FOO (2)"


def test_punctuation_only_difference_is_duplicate():
    rows = check_index(run(sec(("Foo!", "a"), ("Foo", "b"))), expect_rows=2)
    assert rows[1]["h"] == "Foo (2)"


def test_existing_numbered_heading_does_not_collide_with_generated_one():
    rows = check_index(run(sec(("Foo (2)", "a"), ("Foo", "b"), ("Foo", "c"))), expect_rows=3)
    assert len({r["a"] for r in rows}) == 3
    assert [r["h"] for r in rows] == ["Foo (2)", "Foo", "Foo (3)"]


def test_reserved_index_name_is_deduplicated():
    rows = check_index(run(sec(("Index", "a"), ("Other", "b"))), expect_rows=2)
    assert rows[0]["h"] == "Index (2)"


def test_emoji_only_headings_fall_back_to_numbered_sections():
    rows = check_index(run(sec(("🎉🎉", "a"), ("🚀", "b"), ("Section 1", "c"))), expect_rows=3)
    assert [r["h"] for r in rows] == ["Section 1", "Section 2", "Section 1 (2)"]


def test_punctuation_only_heading_falls_back():
    rows = check_index(run(sec(("***", "a"), ("#", "b"))), expect_rows=2)
    assert [r["h"] for r in rows] == ["Section 1", "Section 2"]


def test_repeated_overview_from_summary_parts_is_deduplicated():
    part = sec(("Overview", "o"), ("Key points", "k"))
    merged = part + "\n" + part
    rows = check_index(run(merged), expect_rows=4)
    assert len({r["a"] for r in rows}) == 4


@pytest.mark.parametrize(
    "raw",
    [
        "A | B [c] #d: `e` *f* _g_",
        "Pipe | in table",
        "[[wiki]] link",
        "[Link text](https://example.com/a?b=1)",
        "Backslash \\ here",
        "Trailing hashes ###",
        "Colon: and; semicolons",
    ],
)
def test_special_characters_in_heading_do_not_break_the_row(raw):
    out = run(sec((raw, "a"), ("Other", "b")))
    rows = check_index(out, expect_rows=2)
    row_lines = [l for l in out.split("\n") if l.startswith("| [")]
    assert all(l.count("|") == 5 for l in row_lines), row_lines  # 4 cells, no extra |
    assert "[[#" + rows[0]["h"] + "]]" in out
    for inner in re.findall(r"\[\[#(.*?)\]\]", out):  # no forbidden characters in the Obsidian link
        assert not re.search(r"[\[\]|#:]", inner), inner


def test_very_long_heading_still_linkable():
    h = "слово " * 150 + "end"
    out = run(sec((h, "a"), ("Other", "b")))
    check_index(out, expect_rows=2)


def test_heading_with_only_link_markup_gets_text():
    rows = check_index(run(sec(("[](http://x)", "a"), ("Other", "b"))), expect_rows=2)
    assert rows[0]["h"]


def test_heading_emoji_is_removed_from_file_heading():
    out = run(sec(("🚀 Start here", "a"), ("Other", "b")))
    assert "## Start here" in out.split("\n")


def test_missing_description_gives_empty_cell():
    out = run(sec(("A", "plain text"), ("B", "> desc")))
    rows = check_index(out, expect_rows=2)
    assert rows[0]["about"] == "" and rows[1]["about"] == "desc"


def test_description_after_three_text_lines_is_not_taken():
    out = run("## A\none\ntwo\nthree\n> too late\n## B\n> ok")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["about"] == ""


def test_description_after_blank_lines_is_taken():
    out = run("## A\n\n\n> found\nx\n## B\nb")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["about"] == "found"


def test_empty_quote_line_gives_empty_description():
    rows = check_index(run("## A\n>\nx\n## B\nb"), expect_rows=2)
    assert rows[0]["about"] == ""


def test_pipe_in_description_is_escaped_and_row_keeps_four_cells():
    out = run("## A\n> a | b | c\nx\n## B\nb")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["about"] == "a \\| b \\| c"
    row = next(l for l in out.split("\n") if l.startswith("| [A]"))
    assert row.count("|") - row.count("\\|") == 5


def test_description_with_markdown_and_brackets_kept_verbatim():
    out = run("## A\n> **bold** `code` [x](y)\nx\n## B\nb")
    rows = check_index(out, expect_rows=2)
    assert rows[0]["about"] == "**bold** `code` [x](y)"


def test_description_with_u2028_does_not_leak_into_the_file():
    out = run("## A\n> first\u2028second\nx\n## B\nb")
    check_index(out, expect_rows=2)
    assert "\u2028" not in out


def test_crlf_text_is_normalised():
    out = run("## A\r\n> d\r\nx\r\n\r\n## B\r\ny\r\n")
    assert "\r" not in out
    check_index(out, expect_rows=2)


def test_bare_cr_separators_are_normalised():
    out = run("## A\r> d\rx\r## B\rz")
    assert "\r" not in out
    check_index(out, expect_rows=2)


@pytest.mark.parametrize("sep", SEPARATORS)
def test_unusual_separators_do_not_shift_line_numbers(sep):
    out = run(f"## A{sep}> d{sep}body{sep}{sep}## B{sep}more")
    assert len(out.splitlines()) == out.count("\n")
    check_index(out, expect_rows=2)


@pytest.mark.parametrize("sep", SEPARATORS)
def test_unusual_separators_do_not_merge_sections(sep):
    out = run(f"## A{sep}body{sep}## B{sep}more")
    assert [r["h"] for r in parse_rows(out)] == ["A", "B"]


def test_title_with_special_characters_is_not_in_index_rows():
    out = run("## A\na\n## B\nb", title="Summary: a | b [c] #d `e` *f*")
    check_index(out, expect_rows=2)
    assert out.split("\n")[0] == "# Summary: a | b [c] #d `e` *f*"


def test_title_with_newline_keeps_line_ranges_exact():
    out = run("## A\na\n## B\nb", title="Summary: line1\nline2")
    check_index(out, expect_rows=2)


def test_ru_labels_and_note():
    out = run("## Тезисы\nx\n## Выводы\ny", title="Саммари: лекция", lang="ru")
    lines = out.split("\n")
    assert lines[2] == "**Индекс.** Сначала прочитай индекс, затем только нужные строки."
    assert lines[4] == "| Раздел | Строки | О чём | Obsidian |"
    check_index(out, expect_rows=2)


def test_he_falls_back_to_english_labels():
    out = run("## A\na\n## B\nb", lang="he")
    assert "**Index.**" in out and "| Section | Lines | About | Obsidian |" in out


@pytest.mark.parametrize("lang", [None, "", "xx", "EN", "de"])
def test_unknown_or_missing_language_uses_english(lang):
    out = run("## A\na\n## B\nb", lang=lang)
    assert "**Index.**" in out


def test_ru_index_on_en_text_still_links():
    out = run("## Overview\na\n## Key points\nb", lang="ru")
    check_index(out, expect_rows=2)


def test_write_summary_md_has_index_txt_and_json_do_not(out_dir):
    text = sec(("Overview", "a"), ("Key points", "b"))
    paths = ws.write_summary(text, out_dir, "lec", ["md", "txt", "json"], "en", "lec.mp3")
    assert len(paths) == 3
    md = (out_dir / "summary_lec.md").read_text(encoding="utf-8")
    txt = (out_dir / "summary_lec.txt").read_text(encoding="utf-8")
    js = json.loads((out_dir / "summary_lec.json").read_text(encoding="utf-8"))
    assert "**Index.**" in md
    check_index(md, expect_rows=2)
    assert txt == text + "\n"
    assert "Index" not in txt
    assert js == {"source": "lec.mp3", "language": "en", "summary": text}


def test_write_summary_md_single_section_is_old_format(out_dir):
    text = sec(("Only", "a"))
    ws.write_summary(text, out_dir, "one", ["md"], "en", "one.mp3")
    assert (out_dir / "summary_one.md").read_text(encoding="utf-8") == f"# Summary: one.mp3\n\n{text}\n"


def test_write_summary_no_suitable_format_falls_back_to_md_with_index(out_dir):
    text = sec(("A", "a"), ("B", "b"))
    paths = ws.write_summary(text, out_dir, "x", ["srt", "vtt"], "en", "x.mp3")
    assert len(paths) == 1 and paths[0].endswith("summary_x.md")
    assert "**Index.**" in (out_dir / "summary_x.md").read_text(encoding="utf-8")


def test_write_summary_ru_uses_ru_title_and_labels(out_dir):
    ws.write_summary(sec(("Тезисы", "a"), ("Выводы", "b")), out_dir, "ru", ["md"], "ru", "лекция.mp3")
    md = (out_dir / "summary_ru.md").read_text(encoding="utf-8")
    assert md.startswith("# Саммари: лекция.mp3\n")
    assert "| Раздел | Строки | О чём | Obsidian |" in md
    check_index(md, expect_rows=2)


def test_write_summary_index_failure_falls_back_to_old_format(out_dir, monkeypatch, caplog):
    def boom(*a, **k):
        raise ValueError("boom")

    monkeypatch.setattr(summ, "add_index", boom)
    text = sec(("A", "a"), ("B", "b"))
    with caplog.at_level("ERROR"):
        ws.write_summary(text, out_dir, "f", ["md"], "en", "f.mp3")
    assert (out_dir / "summary_f.md").read_text(encoding="utf-8") == f"# Summary: f.mp3\n\n{text}\n"
    assert "summary index failed" in caplog.text


def test_write_summary_source_with_markdown_chars(out_dir):
    ws.write_summary(sec(("A", "a"), ("B", "b")), out_dir, "m", ["md"], "en", "Lecture | [v2] #1.mp3")
    md = (out_dir / "summary_m.md").read_text(encoding="utf-8")
    assert md.startswith("# Summary: Lecture | [v2] #1.mp3\n")
    check_index(md, expect_rows=2)


def test_write_summary_repeated_same_stem_overwrites(out_dir):
    ws.write_summary(sec(("A", "a"), ("B", "b")), out_dir, "dup", ["md"], "en", "d")
    ws.write_summary(sec(("C", "c")), out_dir, "dup", ["md"], "en", "d")
    md = (out_dir / "summary_dup.md").read_text(encoding="utf-8")
    assert "| C" not in md and "**Index.**" not in md


def test_concurrent_add_index_calls_are_independent():
    text = sec(("Overview", "a"), ("Overview", "b"), ("Тезисы", "c"))
    expected = run(text)
    results, errors = [], []

    def worker():
        try:
            for _ in range(30):
                results.append(run(text))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors
    assert results and all(r == expected for r in results)


def test_parts_then_merge_produce_one_consistent_index(out_dir, monkeypatch):
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 4000)
    md = "\n\n".join(f"Абзац {i} " + "слово " * 120 for i in range(12))
    part1 = sec(("Начало", "p1 тезис [00:01:00]"))
    part2 = sec(("Середина", "p2 тезис [00:20:00]"))
    part3 = sec(("Конец", "p3 тезис [00:40:00]"))
    merged = sec(("Overview", "итог"), ("Выводы", "все выводы"))
    fake = _FakeLLM([part1, part2, part3, merged])
    monkeypatch.setattr(llm_mod, "llm", fake)
    result = ws.summarize_md(md, "ru")
    assert len(fake.calls) == 4  # three parts and a merge
    paths = ws.write_summary(result, out_dir, "parts", ["md"], "ru", "лекция.mp3")
    text = open(paths[0], encoding="utf-8").read()
    rows = check_index(text, expect_rows=5)
    assert [r["h"] for r in rows] == ["Overview", "Начало", "Середина", "Конец", "Выводы"]
    assert all(f"p{k} тезис" in text for k in (1, 2, 3))


def test_parts_with_concatenated_duplicates_are_numbered(out_dir):
    # if the merge failed and parts stuck together: repeated headings get numbers instead of breaking links
    joined = "\n---\n".join([sec(("Overview", "p1"), ("Тезисы", "t1")), sec(("Overview", "p2"), ("Тезисы", "t2"))])
    rows = check_index(run(joined, lang="ru"), expect_rows=4)
    assert len({r["a"] for r in rows}) == 4


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
def test_summarize_single_part_progress_monotonic_in_unit_range(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    seen = []
    ws.summarize_md("короткий текст", "ru", progress=seen.append)
    assert seen and seen == sorted(seen)
    assert all(0 < f <= 0.95 for f in seen)


@pytest.mark.usefixtures("llm_srv")
def test_summarize_multi_part_progress_spreads_over_calls_monotonic(ws, llm_srv, monkeypatch):
    """3 parts + merge = 4 requests; each request gets a quarter, no jumps back."""
    fine_progress(ws, monkeypatch)
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 4000)
    llm_srv.reply = ["w"] * 60
    para = "а" * 3000
    seen = []
    ws.summarize_md(f"{para}\n\n{para}\n\n{para}", "ru", progress=seen.append)
    assert len(llm_srv.requests) == 4
    assert len(seen) == 4 * 3  # 3 reports per request (20, 40, 60 chunks)
    assert seen == sorted(seen)  # monotonic across request boundaries
    assert all(0 < f < 1 for f in seen)
    assert seen[-1] > 0.75  # the last request (merge) — the top quarter


@pytest.mark.usefixtures("llm_srv")
def test_summarize_without_progress_callback_unchanged(ws, llm_srv):
    llm_srv.reply = ["Тезисы", " готовы"]
    assert ws.summarize_md("текст", "ru") == "Тезисы готовы"


@pytest.mark.usefixtures("llm_srv")
@pytest.mark.parametrize("lang", ["de", "fr", "zh", "he"])
def test_summarize_other_language_asks_model_for_that_language(ws, llm_srv, lang):
    ws.summarize_md("text", lang)
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert f"(ISO code '{lang}')" in sys_msg
    assert "You write thesis-style summaries" in sys_msg  # the prompt set — English


@pytest.mark.usefixtures("llm_srv")
def test_summarize_russian_has_no_iso_hint(ws, llm_srv):
    ws.summarize_md("text", "ru")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "ISO code" not in sys_msg and "по-русски" in sys_msg


# ---------------------------------------------------------------- truncated model answers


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
    fake = FakeLLM(ws, 10**6)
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
