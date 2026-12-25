"""Bullet summary of a transcript: prompts, splitting into parts, assembling and writing files.
Layer: service (prompts, splitting, assembling); write_summary writes through app.results.result_files.

Main: summarize_md (text -> summary), add_index (title and section index), write_summary
(summary_<name>.<format>), md_language. SUMMARY_* settings are read from the environment at import
(app is imported after whisper.env is loaded). Depends on: app.summary.llm (model client),
app.results.formats (extensions), app.results.result_files, the "whisper" logger. Jobs (JOBS) do not belong here: they are in app/jobs/store.py.
Easy to break: take the LLM and its settings only through the llm_mod module (patched in tests),
the prompt text (the model copies instruction words into headings), the _halves logic and the "##" parsing.
"""
import json
import logging
import os
import re
import unicodedata
from pathlib import Path

import app.summary.llm as llm_mod
from app.results import result_files
from app.results.formats import OUTPUT_FORMATS
from app.summary.llm import LLMTruncated

log = logging.getLogger("whisper")

SUMMARY_CHUNK_CHARS = int(os.getenv("SUMMARY_CHUNK_CHARS", "60000"))  # longer — split into parts
SUMMARY_LANGS = ("en", "ru")


SUMMARY_PROMPTS = {
    "en": {
        "system": "You write thesis-style summaries of transcripts of lectures, talks, meetings and videos. "
                  "Use only the transcript, invent nothing. The transcript may be in any language; "
                  "always write the summary in English. Keep terms, names, products, code and commands as in the "
                  "transcript, untranslated; quote speakers word for word in the language they spoke.",
        "task": "Write a complete thesis-style summary of the transcript below in Markdown:\n"
                "First section: the heading \"## Overview\" (exactly this) with 2–4 sentences under it: "
                "what it is about, who speaks, the purpose.\n"
                "Then 2–8 thematic sections in the order of the recording, each with its own short specific "
                "## heading (2–6 words, not \"Key points\"): every substantial thesis as one bullet with the "
                "timecode [hh:mm:ss] from the transcript; cover the whole recording, do not skip parts.\n"
                "Then the heading \"## Terms and definitions\" (exactly this) with the terms; write this section "
                "only if there are any.\n"
                "Last the heading \"## Conclusions and action items\" (exactly this) with the conclusions; write "
                "this section only if there are any.\n"
                "Right under every ## heading put one line starting with \"> \": what exactly this section "
                "says, at most 15 words, so that the reader can decide whether to read it.\n"
                "Reply with the summary only.",
        "part": "This is part {i} of {n} of one transcript. Summarise only this part, the whole of it up to its "
                "last timecode. Instead of the structure above write only 1–5 thematic ## sections: no Overview, no Terms, no Conclusions "
                "(they are written later for the whole recording).",
        "merge": "Below are the thematic sections of a summary of one recording; they are already in the final "
                 "document, do not repeat them. Write only the missing sections:\n"
                 "First the heading \"## Overview\" (exactly this) with 2–4 sentences under it: what the whole "
                 "recording is about, who speaks, the purpose.\n"
                 "Then the heading \"## Terms and definitions\" (exactly this) with the terms; write this section "
                 "only if there are any.\n"
                 "Last the heading \"## Conclusions and action items\" (exactly this) with the conclusions; write "
                 "this section only if there are any.\n"
                 "Be brief. Right under every ## heading put one line starting with \"> \": what the section "
                 "says, at most 15 words. Reply with these sections only.",
        "index": ("Index", "Section", "Lines", "About", "Obsidian",
                  "Read the index first, then only the lines you need."),
        "title": "Summary",
    },
    "ru": {
        "system": "Ты делаешь тезисные конспекты расшифровок лекций, докладов, созвонов и видео. "
                  "Пиши только по тексту, ничего не выдумывай. Расшифровка может быть на любом языке; "
                  "конспект всегда пиши по-русски. Термины, имена, названия продуктов, код и команды оставляй как в "
                  "расшифровке, без перевода; цитаты приводи дословно, на языке, на котором их сказали.",
        "task": "Сделай полный тезисный конспект расшифровки ниже в Markdown:\n"
                "Первый раздел — с заголовком «## О чём» (ровно так): под ним 2–4 предложения: тема, кто говорит, "
                "цель.\n"
                "Затем 2–8 тематических разделов в порядке записи, у каждого свой короткий конкретный "
                "заголовок ## (2–6 слов, не «Тезисы»): все существенные тезисы, по пункту на тезис, с таймкодом "
                "[чч:мм:сс] из текста; охвати всю запись, не пропускай части.\n"
                "Затем раздел с заголовком «## Термины и определения» (ровно так): сами термины; раздел пиши, "
                "только если термины есть.\n"
                "Последним раздел с заголовком «## Выводы и задачи» (ровно так): сами выводы; раздел пиши, "
                "только если выводы есть.\n"
                "Сразу под каждым заголовком ## — одна строка, начинающаяся с «> »: что именно в этом разделе, "
                "не больше 15 слов, чтобы читатель решил, нужен ли он ему.\n"
                "Ответь только конспектом.",
        "part": "Это часть {i} из {n} одной расшифровки. Сделай конспект только этой части, всей, до последнего "
                "таймкода. Вместо структуры выше напиши только 1–5 тематических разделов ##: без «О чём», терминов и выводов "
                "(они пишутся потом для всей записи).",
        "merge": "Ниже тематические разделы конспекта одной записи; они уже в готовом документе, не повторяй их. "
                 "Напиши только недостающие разделы:\n"
                 "Первым раздел с заголовком «## О чём» (ровно так): под ним 2–4 предложения: тема всей записи, "
                 "кто говорит, цель.\n"
                 "Затем раздел с заголовком «## Термины и определения» (ровно так): сами термины; раздел пиши, "
                 "только если термины есть.\n"
                 "Последним раздел с заголовком «## Выводы и задачи» (ровно так): сами выводы; раздел пиши, "
                 "только если выводы есть.\n"
                 "Пиши кратко. Сразу под каждым заголовком ## — одна строка с «> »: что в разделе, не больше "
                 "15 слов. Ответь только этими разделами.",
        "index": ("Индекс", "Раздел", "Строки", "О чём", "Obsidian",
                  "Сначала прочитай индекс, затем только нужные строки."),
        "title": "Саммари",
    },
}


def summary_prompt_lang(v):
    """Prompt set: ru — Russian, other languages — English with the answer language stated."""
    return v if v in SUMMARY_LANGS else "en"


def summary_target(v):
    """Summary language asked by the client: "ru" or "en"; anything else (None, "auto", junk) is "auto",
    i.e. the language of the recording."""
    v = (v or "").strip().lower() if isinstance(v, str) else ""
    return v if v in SUMMARY_LANGS else "auto"


def _summary_system(lang):
    P = SUMMARY_PROMPTS[summary_prompt_lang(lang)]
    if lang in SUMMARY_LANGS:
        return P["system"]
    return P["system"].replace("always write the summary in English.",
                               f"always write the summary in the transcript's language (ISO code '{lang}').")


def _chunk_text(text, limit):
    """Splits md by paragraphs into parts of at most limit characters (a paragraph longer than limit is cut)."""
    parts, cur = [], ""
    for para in text.split("\n\n"):
        while len(para) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(para[:limit])
            para = para[limit:]
        if cur and len(cur) + len(para) + 2 > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


def summarize_md(md_text, lang="en", should_stop=None, progress=None):
    """Bullet summary of a transcript (.md). A long one in parts: the code joins their sections,
    the shared sections (about, terms, conclusions) come from the last request."""
    with llm_mod.llm.using():  # an unload will not stop the model between the start and the request
        return _summarize(md_text, lang, should_stop, progress)


def _summarize(md_text, lang, should_stop, progress=None):
    P = SUMMARY_PROMPTS[summary_prompt_lang(lang)]
    llm_mod.llm.ensure()
    limit = SUMMARY_CHUNK_CHARS
    ctx = llm_mod.llm.n_ctx()
    if ctx:  # ~2.5 characters per token (Cyrillic), margin for the instruction and the answer
        limit = max(4000, min(limit, int((ctx - llm_mod.LLM_MAX_TOKENS - 1500) * 2.5)))
    chunks = _chunk_text(md_text, limit)
    sys_msg = {"role": "system", "content": _summary_system(lang)}
    calls = 1 if len(chunks) <= 1 else len(chunks) + 1  # parts + merge, progress shared equally

    best = 0.0

    def report(v):  # a retry of a cut-off part does not move progress back
        nonlocal best
        best = max(best, v)
        progress(best)

    def step(k):
        return (lambda f: report((k + f) / calls)) if progress else None
    if len(chunks) <= 1:
        try:
            return llm_mod.llm.chat([sys_msg, {"role": "user", "content": P["task"] + "\n\n" + md_text}], should_stop,
                            progress=step(0))
        except LLMTruncated as e:  # the answer did not fit: the same path as a long recording
            chunks = _halves(md_text)
            if not chunks:
                return _whole_lines(e.text)
            log.info("summary: answer truncated, splitting the transcript")
            calls = len(chunks) + 1

    def part(i, text, depth=0):
        try:
            return [_sections(llm_mod.llm.chat([sys_msg, {"role": "user", "content": P["task"] + "\n"
                                        + P["part"].format(i=i + 1, n=len(chunks)) + "\n\n" + text}],
                                       should_stop, progress=step(i)))]
        except LLMTruncated as e:
            halves = _halves(text) if depth < SUMMARY_MAX_SPLITS else []
            if not halves:
                log.warning("summary: part %d/%d is truncated", i + 1, len(chunks))
                return [_sections(_whole_lines(e.text))]
            log.info("summary: part %d/%d truncated, splitting it", i + 1, len(chunks))
            return [x for h in halves for x in part(i, h, depth + 1)]

    body = "\n\n".join(x for i, c in enumerate(chunks) for x in part(i, c) if x)
    if not body:
        return ""  # job_summary reports the error
    src = body
    if len(src) > limit:  # a very long recording: headings and "> " lines are enough for the shared sections
        src = "\n".join(x for x in body.split("\n") if x.startswith(("## ", ">")))[:limit]
    try:
        common = llm_mod.llm.chat([sys_msg, {"role": "user", "content": P["merge"] + "\n\n" + src}], should_stop,
                          progress=step(len(chunks)))
    except LLMTruncated as e:
        log.warning("summary: overview is truncated")
        common = _whole_lines(e.text)
    heads = re.split(r"(?m)^(?=##\s)", _sections(common))  # ["", "About", "Terms", "Conclusions"]
    heads = [h.strip() for h in heads if h.strip()]
    return "\n\n".join(heads[:1] + [body] + heads[1:])


SUMMARY_MAX_SPLITS = 3  # how many times to halve a part whose answer was cut off


def _halves(text):
    """The text as two halves split at the paragraph boundary nearest the middle; short or single-paragraph — []."""
    paras = text.strip().split("\n\n")
    if len(text) < 4000 or len(paras) < 2:
        return []
    pos, cuts = 0, []
    for k, x in enumerate(paras[:-1], 1):
        pos += len(x) + 2
        cuts.append((abs(pos - len(text) / 2), k))
    k = min(cuts)[1]
    return ["\n\n".join(paras[:k]), "\n\n".join(paras[k:])]


def _whole_lines(text):
    """A cut-off answer without its last, unfinished line."""
    return text.rpartition("\n")[0].rstrip() or text


def _sections(text):
    """The answer from the first ## section (without a # title before it) and without --- lines at the edges."""
    m = re.search(r"(?m)^##\s", text)
    return re.sub(r"(?:\s*^-{3,}\s*)+\Z", "", text[m.start():] if m else text, flags=re.M).strip()


def _keep(h, extra):
    """Letters, digits and extra characters; everything else becomes a space. Diacritics (Hebrew etc.) are part of the letter."""
    return "".join(c if c.isalnum() or c in extra or unicodedata.category(c)[0] == "M" else " " for c in h)


def _clean_heading(h):
    """A heading that GitHub/VS Code (slug) and Obsidian (text) both link to reliably."""
    return " ".join(_keep(h.replace("\ufe0f", ""), ".,'’()+?!-").split())


def _slug(h):
    return "".join(c for c in h.lower().strip() if c.isalnum() or c in " -_"
                   or unicodedata.category(c)[0] == "M").replace(" ", "-")


def add_index(title, text, lang):
    """Summary md: title, index of ## sections (link, lines, about — from the "> " line under
    the heading), text. Line numbers and links are computed by code. Fewer than two sections — no index."""
    name, col_s, col_l, col_a, col_o, note = SUMMARY_PROMPTS[summary_prompt_lang(lang)]["index"]
    title = " ".join(title.split())
    text = "\n".join(text.splitlines()).strip()  # \r\n, U+2028 etc. — into a plain newline
    lines, secs = text.split("\n"), []
    seen, fence = {_slug(title), _slug(name)}, ""
    for i, line in enumerate(lines):
        f = re.match(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)", line)
        if f and not fence:
            fence = f.group(1)
        elif f and f.group(1).startswith(fence) and not f.group(2).strip():
            fence = ""  # closed by the same character, no shorter than the opening run
        m = None if fence else re.match(r"##\s+(.+?)\s*#*$", line)
        if not m:
            continue
        h = base = _clean_heading(m.group(1))
        if not _slug(h):  # only symbols or emoji
            h = base = f"{col_s} {len(secs) + 1}"
        k = 2
        while _slug(h) in seen:
            h, k = f"{base} ({k})", k + 1
        seen.add(_slug(h))
        lines[i] = f"## {h}"
        nxt = next((x.strip() for x in lines[i + 1:i + 4] if x.strip()), "")
        secs.append((i, h, nxt.lstrip("> ") if nxt.startswith(">") else ""))
    if len(secs) < 2:
        return f"# {title}\n\n{text}\n"
    head = [f"# {title}", "", f"**{name}.** {note}", "",
            f"| {col_s} | {col_l} | {col_a} | {col_o} |", "|---|---|---|---|"]
    off = len(head) + len(secs) + 1  # lines before the text: header, table rows, blank line
    ends = [s[0] for s in secs[1:]] + [len(lines)]
    for (i, h, about), end in zip(secs, ends, strict=False):
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        about = about.replace("|", "\\|")
        head.append(f"| [{h}](#{_slug(h)}) | {off + i + 1}–{off + end} | {about} | [[#{h}]] |")
    return "\n".join(head + [""] + lines) + "\n"


def write_summary(text, out_dir, stem, formats, lang, source):
    """summary_<name>.<format>: md and txt — text, json — {source, language, summary}; srt/vtt
    have no summary. No suitable format — md. Returns the paths."""
    P = SUMMARY_PROMPTS[summary_prompt_lang(lang)]
    paths = []
    for f in [f for f in formats if f in ("md", "txt", "json")] or ["md"]:
        p = Path(out_dir) / f"summary_{stem}{OUTPUT_FORMATS[f]}"
        if f == "json":
            body = json.dumps({"source": source, "language": lang, "summary": text}, ensure_ascii=False, indent=2)
        elif f == "md":
            try:
                body = add_index(f"{P['title']}: {source}", text, lang)
            except Exception:  # no index, but do not lose the summary
                log.exception("summary index failed for %s", source)
                body = f"# {P['title']}: {source}\n\n{text}\n"
        else:
            body = text + "\n"
        result_files.write_text(p, body)
        paths.append(str(p))
    return paths


def md_language(md_text):
    """language: from the frontmatter of a ready .md — for finishing a summary when Whisper is not run again."""
    m = re.search(r"^language:\s*([A-Za-z-]+)\s*$", md_text[:2000], re.M)
    return m.group(1) if m else None
