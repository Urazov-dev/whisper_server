"""Тезисное саммари расшифровки: промпты, разбиение на части, сборка и запись файлов.

Главное: summarize_md (текст -> саммари), add_index (заголовок и индекс разделов), write_summary
(summary_<имя>.<формат>), _md_lang. Настройки SUMMARY_* читаются из окружения при импорте
(app импортируется после загрузки whisper.env). Зависимости: app.summary.llm (клиент модели),
app.formats (расширения), логгер "whisper". Задачи (JOBS) сюда не относятся: они в whisper_server.py.
Легко сломать: LLM и его настройки брать только через модуль llm_mod (подмена в тестах),
текст промптов (модель копирует слова инструкции в заголовки), логику _halves и разбор «##».
"""
import json
import logging
import os
import re
import unicodedata
from pathlib import Path

import app.summary.llm as llm_mod
from app.formats import OUTPUT_FORMATS
from app.summary.llm import LLMTruncated

log = logging.getLogger("whisper")

SUMMARY_CHUNK_CHARS = int(os.getenv("SUMMARY_CHUNK_CHARS", "60000"))  # длиннее — делим на части
SUMMARY_LANGS = ("en", "ru")


SUMMARY_PROMPTS = {
    "en": {
        "system": "You write thesis-style summaries of transcripts of lectures, talks, meetings and videos. "
                  "Use only the transcript, invent nothing. The transcript may be in any language; "
                  "always write the summary in English.",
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
                  "конспект всегда пиши по-русски.",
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


def _summary_lang(v):
    """Набор подсказок: ru — русский, остальные языки — английский с указанием языка ответа."""
    return v if v in SUMMARY_LANGS else "en"


def _summary_system(lang):
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    if lang in SUMMARY_LANGS:
        return P["system"]
    return P["system"].replace("always write the summary in English.",
                               f"always write the summary in the transcript's language (ISO code '{lang}').")


def _chunk_text(text, limit):
    """Делит md по абзацам на части не длиннее limit символов (абзац длиннее limit режется)."""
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
    """Тезисное саммари расшифровки (.md). Длинную — частями: их разделы склеивает код,
    общие разделы (о чём, термины, выводы) — последним запросом."""
    with llm_mod.llm.using():  # выгрузка не погасит модель между запуском и запросом
        return _summarize(md_text, lang, should_stop, progress)


def _summarize(md_text, lang, should_stop, progress=None):
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    llm_mod.llm.ensure()
    limit = SUMMARY_CHUNK_CHARS
    ctx = llm_mod.llm.n_ctx()
    if ctx:  # ~2.5 символа на токен (кириллица), запас на инструкцию и ответ
        limit = max(4000, min(limit, int((ctx - llm_mod.LLM_MAX_TOKENS - 1500) * 2.5)))
    chunks = _chunk_text(md_text, limit)
    sys_msg = {"role": "system", "content": _summary_system(lang)}
    calls = 1 if len(chunks) <= 1 else len(chunks) + 1  # части + склейка, доля прогресса поровну

    best = 0.0

    def report(v):  # повтор оборванной части не отматывает прогресс назад
        nonlocal best
        best = max(best, v)
        progress(best)

    def step(k):
        return (lambda f: report((k + f) / calls)) if progress else None
    if len(chunks) <= 1:
        try:
            return llm_mod.llm.chat([sys_msg, {"role": "user", "content": P["task"] + "\n\n" + md_text}], should_stop,
                            progress=step(0))
        except LLMTruncated as e:  # ответ не поместился: тем же путём, что длинная запись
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
        return ""  # job_summary сообщит об ошибке
    src = body
    if len(src) > limit:  # очень длинная запись: для общих разделов хватит заголовков и строк «> »
        src = "\n".join(x for x in body.split("\n") if x.startswith(("## ", ">")))[:limit]
    try:
        common = llm_mod.llm.chat([sys_msg, {"role": "user", "content": P["merge"] + "\n\n" + src}], should_stop,
                          progress=step(len(chunks)))
    except LLMTruncated as e:
        log.warning("summary: overview is truncated")
        common = _whole_lines(e.text)
    heads = re.split(r"(?m)^(?=##\s)", _sections(common))  # ["", «О чём», «Термины», «Выводы»]
    heads = [h.strip() for h in heads if h.strip()]
    return "\n\n".join(heads[:1] + [body] + heads[1:])


SUMMARY_MAX_SPLITS = 3  # сколько раз делить пополам часть, ответ на которую оборван


def _halves(text):
    """Текст двумя половинами по границе абзаца, ближайшей к середине; короткий или из одного абзаца — []."""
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
    """Оборванный ответ без последней, недописанной строки."""
    return text.rpartition("\n")[0].rstrip() or text


def _sections(text):
    """Ответ с первого раздела ## (без общего заголовка # перед ним) и без линий --- по краям."""
    m = re.search(r"(?m)^##\s", text)
    return re.sub(r"(?:\s*^-{3,}\s*)+\Z", "", text[m.start():] if m else text, flags=re.M).strip()


def _keep(h, extra):
    """Буквы, цифры и знаки extra; остальное — пробел. Огласовки (иврит и др.) — часть буквы."""
    return "".join(c if c.isalnum() or c in extra or unicodedata.category(c)[0] == "M" else " " for c in h)


def _clean_heading(h):
    """Заголовок, на который одинаково надёжно ссылаются GitHub/VS Code (slug) и Obsidian (текст)."""
    return " ".join(_keep(h.replace("\ufe0f", ""), ".,'’()+?!-").split())


def _slug(h):
    return "".join(c for c in h.lower().strip() if c.isalnum() or c in " -_"
                   or unicodedata.category(c)[0] == "M").replace(" ", "-")


def add_index(title, text, lang):
    """md саммари: заголовок, индекс разделов ## (ссылка, строки, о чём — из строки «> » под
    заголовком), текст. Номера строк и ссылки считает код. Меньше двух разделов — без индекса."""
    name, col_s, col_l, col_a, col_o, note = SUMMARY_PROMPTS[_summary_lang(lang)]["index"]
    title = " ".join(title.split())
    text = "\n".join(text.splitlines()).strip()  # \r\n, U+2028 и т. п. — в обычный перевод строки
    lines, secs = text.split("\n"), []
    seen, fence = {_slug(title), _slug(name)}, ""
    for i, line in enumerate(lines):
        f = re.match(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)", line)
        if f and not fence:
            fence = f.group(1)
        elif f and f.group(1).startswith(fence) and not f.group(2).strip():
            fence = ""  # закрывает такой же знак не короче открывающего
        m = None if fence else re.match(r"##\s+(.+?)\s*#*$", line)
        if not m:
            continue
        h = base = _clean_heading(m.group(1))
        if not _slug(h):  # одни знаки или эмодзи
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
    off = len(head) + len(secs) + 1  # строк перед текстом: шапка, строки таблицы, пустая
    ends = [s[0] for s in secs[1:]] + [len(lines)]
    for (i, h, about), end in zip(secs, ends):
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        about = about.replace("|", "\\|")
        head.append(f"| [{h}](#{_slug(h)}) | {off + i + 1}–{off + end} | {about} | [[#{h}]] |")
    return "\n".join(head + [""] + lines) + "\n"


def write_summary(text, out_dir, stem, formats, lang, source):
    """summary_<имя>.<формат>: md и txt — текст, json — {source, language, summary}; для srt/vtt
    саммари нет. Ни одного подходящего формата — md. Возвращает пути."""
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    paths = []
    for f in [f for f in formats if f in ("md", "txt", "json")] or ["md"]:
        p = Path(out_dir) / f"summary_{stem}{OUTPUT_FORMATS[f]}"
        if f == "json":
            body = json.dumps({"source": source, "language": lang, "summary": text}, ensure_ascii=False, indent=2)
        elif f == "md":
            try:
                body = add_index(f"{P['title']}: {source}", text, lang)
            except Exception:  # без индекса, но саммари не терять
                log.exception("summary index failed for %s", source)
                body = f"# {P['title']}: {source}\n\n{text}\n"
        else:
            body = text + "\n"
        p.write_text(body, encoding="utf-8")
        paths.append(str(p))
    return paths


def _md_lang(md_text):
    """language: из frontmatter готового .md — для досчёта саммари, когда Whisper уже не запускали."""
    m = re.search(r"^language:\s*([A-Za-z-]+)\s*$", md_text[:2000], re.M)
    return m.group(1) if m else None
