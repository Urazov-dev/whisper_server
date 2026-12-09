"""Сборка текста результата: md / txt / srt / vtt / json, таймкоды, язык фрагментов по алфавиту.

Главное: render(fmt, segs, info, meta), render_md, ts (srt/vtt), hms, main_language, language_shares,
script_lang, now_iso.
Зависимости: app.config (MD_BLOCK_MINUTES, MD_PARAGRAPH_GAP, MD_PARAGRAPH_MAX); segs — объекты с
start / end / text, info — с language / duration (как у faster-whisper).
Легко сломать: формат .md (строки индекса считаются по числу строк заголовка и тела — разбирается
саммари и LLM), набор форматов должен совпадать с app.formats.OUTPUT_FORMATS.
"""
import json
from datetime import datetime
from pathlib import Path

from app import config

def ts(sec, sep):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def script_lang(text):
    """Язык фрагмента по алфавиту: кириллица -> ru, иврит -> he, латиница -> en."""
    cyr = sum("\u0400" <= c <= "\u04ff" for c in text)
    heb = sum("\u0590" <= c <= "\u05ff" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    m = max(cyr, heb, lat)
    if m == 0:
        return None
    return "ru" if m == cyr else ("he" if m == heb else "en")


CYRILLIC_LANGS = {"uk", "be", "bg", "sr", "mk", "kk", "ky", "tg", "mn", "ba", "tt"}


def main_language(segs, info):
    """Основной язык записи для саммари. Доли по алфавиту различают только ru/he/латиницу («en»),
    поэтому для латиницы берётся язык, который определил Whisper (de, fr, ...)."""
    top = next(iter(language_shares(segs)), None)
    wl = getattr(info, "language", None)
    if top in (None, "en") and wl and wl not in {"ru", "he"} | CYRILLIC_LANGS:
        return wl
    if top == "ru" and wl in CYRILLIC_LANGS:  # кириллица: uk, bg, sr... — не обязательно русский
        return wl
    return top or wl


def language_shares(segs):
    """{lang: доля длительности}, по убыванию."""
    tot = {}
    for s in segs:
        l = script_lang(s.text)
        if l:
            tot[l] = tot.get(l, 0) + (s.end - s.start)
    total = sum(tot.values()) or 1
    return dict(sorted(((l, v / total) for l, v in tot.items()), key=lambda x: -x[1]))


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def render_md(segs, info, meta):
    """Markdown для чтения людьми и LLM: frontmatter, индекс блоков по строкам, абзацы с таймкодами."""
    block = config.MD_BLOCK_MINUTES * 60
    shares = language_shares(segs)
    main_lang = next(iter(shares), info.language)
    # абзацы; новый абзац также при смене языка (по алфавиту)
    paras, cur, cur_lang = [], [], None
    for s in segs:
        sl = script_lang(s.text)
        lang_changed = sl is not None and cur_lang is not None and sl != cur_lang
        if cur and (lang_changed or s.start - cur[-1].end > config.MD_PARAGRAPH_GAP
                    or s.end - cur[0].start > config.MD_PARAGRAPH_MAX
                    or int(s.start // block) != int(cur[0].start // block)):
            paras.append(cur)
            cur, cur_lang = [], None
        cur.append(s)
        cur_lang = cur_lang or sl
    if cur:
        paras.append(cur)
    # тело по блокам
    body, heads = [], []  # heads: (индекс строки в body, заголовок)
    current_block = None
    for p in paras:
        b = int(p[0].start // block)
        if b != current_block:
            current_block = b
            end = min((b + 1) * block, info.duration or (b + 1) * block)
            title = f"{hms(b * block)}–{hms(end)}"
            if body:
                body.append("")
            heads.append((len(body), title))
            body += [f"## {title}", ""]
        text = " ".join(s.text.strip() for s in p)
        pl = script_lang(text)
        tag = f" [{pl}]" if pl and pl != main_lang else ""
        body += [f"**[{hms(p[0].start)}]{tag}** " + text, ""]
    src = meta.get("source") or ""
    head = [
        "---",
        f"source: {Path(src).name}" if src else "source: upload",
        f"source_path: {src}" if src and not meta.get("source_url") else None,
        f"source_url: {meta['source_url']}" if meta.get("source_url") else None,
        f"transcribed: {now_iso()}",
        f"duration: {hms(info.duration or 0)}",
        f"language: {main_language(segs, info)}",  # настоящий язык, не «латиница» (de, а не en)
        ("languages: " + ", ".join(f"{l} {v:.0%}" for l, v in shares.items())) if len(shares) > 1 else None,
        f"language_mode: {meta.get('language_mode')}" if meta.get("language_mode") else None,
        f"model: {meta.get('model')}",
        f"task: {meta.get('task')}",
        f"prompt: {meta['prompt_source']}" if meta.get("prompt_source") else None,
        f"hotwords: {meta['hotwords_source']}" if meta.get("hotwords_source") else None,
        "---",
        "",
        f"# Транскрипция: {meta.get('title') or (Path(src).stem if src else 'upload')}",
        "",
        "<!-- INDEX:START -->",
        "## Индекс",
        "",
        f"Блоки по {config.MD_BLOCK_MINUTES} мин. Читай только нужные строки, не весь файл.",
        "Абзацы на языке, отличном от основного, помечены `[en]` / `[he]` / `[ru]`.",
        "",
        "| Строки | Время |",
        "|---|---|",
    ]
    head = [h for h in head if h is not None]
    prefix_len = len(head) + len(heads) + 2  # строки индекса + END + пустая
    total = prefix_len + len(body)
    rows = []
    for i, (pos, title) in enumerate(heads):
        start = prefix_len + pos + 1
        end = (prefix_len + heads[i + 1][0]) if i + 1 < len(heads) else total
        rows.append(f"| {start}–{end} | {title} |")
    return "\n".join(head + rows + ["<!-- INDEX:END -->", ""] + body) + "\n"


def render(fmt, segs, info, meta):
    model_name, task = meta.get("model"), meta.get("task")
    if fmt == "md":
        return render_md(segs, info, meta)
    if fmt == "txt":
        return "\n".join(s.text.strip() for s in segs) + "\n"
    if fmt == "srt":
        return "\n".join(f"{i}\n{ts(s.start, ',')} --> {ts(s.end, ',')}\n{s.text.strip()}\n"
                         for i, s in enumerate(segs, 1))
    if fmt == "vtt":
        return "WEBVTT\n\n" + "\n".join(f"{ts(s.start, '.')} --> {ts(s.end, '.')}\n{s.text.strip()}\n"
                                        for s in segs)
    if fmt == "json":
        return json.dumps({
            "task": task, "language": info.language, "duration": info.duration,
            "model": model_name, "text": " ".join(s.text.strip() for s in segs),
            "languages": {l: round(v, 3) for l, v in language_shares(segs).items()},
            "segments": [{"id": i, "start": round(s.start, 2), "end": round(s.end, 2),
                          "lang": script_lang(s.text), "text": s.text.strip()}
                         for i, s in enumerate(segs)],
        }, ensure_ascii=False, indent=2)
    raise ValueError(fmt)


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ---- очередь на диске (STATE_FILE): переживает перезапуск службы и отключение питания
