"""Building result text: md / txt / srt / vtt / json, timecodes, fragment language by alphabet.
Layer: service (pure formatting, no I/O).
Main: render(fmt, segs, info, meta), render_md, ts (srt/vtt), hms, main_language, language_shares, script_lang.
Depends on: app.clock.timestamps (now_iso), app.config (MD_BLOCK_MINUTES, MD_PARAGRAPH_GAP, MD_PARAGRAPH_MAX);
segs have start / end / text, info has language / duration (as in faster-whisper).
Easy to break: the .md format (index rows come from header and body line counts — parsed by the summary and LLMs);
the set of formats must match app.results.formats.OUTPUT_FORMATS.
"""

import json
from pathlib import Path

from app import config
from app.clock.timestamps import now_iso


def ts(sec, sep):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def script_lang(text):
    """Fragment language by alphabet: Cyrillic -> ru, Hebrew -> he, Latin -> en."""
    cyr = sum("\u0400" <= c <= "\u04ff" for c in text)
    heb = sum("\u0590" <= c <= "\u05ff" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    m = max(cyr, heb, lat)
    if m == 0:
        return None
    return "ru" if m == cyr else ("he" if m == heb else "en")


CYRILLIC_LANGS = {"uk", "be", "bg", "sr", "mk", "kk", "ky", "tg", "mn", "ba", "tt"}


def main_language(segs, info):
    """Main recording language for the summary. Alphabet shares only tell ru/he/Latin ("en") apart,
    so for Latin the language Whisper detected is used (de, fr, ...)."""
    top = next(iter(language_shares(segs)), None)
    wl = getattr(info, "language", None)
    if top in (None, "en") and wl and wl not in {"ru", "he"} | CYRILLIC_LANGS:
        return wl
    if top == "ru" and wl in CYRILLIC_LANGS:  # Cyrillic: uk, bg, sr... — not necessarily Russian
        return wl
    return top or wl


def language_shares(segs):
    """{lang: share of duration}, descending."""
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
    """Markdown for people and LLMs: frontmatter, block index by lines, paragraphs with timecodes."""
    block = config.MD_BLOCK_MINUTES * 60
    shares = language_shares(segs)
    main_lang = next(iter(shares), info.language)
    body, heads = _md_body(_md_paragraphs(segs, block), block, info.duration, main_lang)
    head = _md_head(segs, info, meta, shares)
    return "\n".join(head + _md_index_rows(len(head), heads, len(body)) + ["<!-- INDEX:END -->", ""] + body) + "\n"


def _md_paragraphs(segs, block):
    """Segments grouped into paragraphs: a new one after a pause, at the length limit, at a block border,
    or when the language (alphabet) changes."""
    paras, cur, cur_lang = [], [], None
    for s in segs:
        sl = script_lang(s.text)
        lang_changed = sl is not None and cur_lang is not None and sl != cur_lang
        if cur and (
            lang_changed
            or s.start - cur[-1].end > config.MD_PARAGRAPH_GAP
            or s.end - cur[0].start > config.MD_PARAGRAPH_MAX
            or int(s.start // block) != int(cur[0].start // block)
        ):
            paras.append(cur)
            cur, cur_lang = [], None
        cur.append(s)
        cur_lang = cur_lang or sl
    if cur:
        paras.append(cur)
    return paras


def _md_body(paras, block, duration, main_lang):
    """Body lines by time blocks. Returns (body, heads); heads: (line index in body, block title)."""
    body, heads = [], []
    current_block = None
    for p in paras:
        b = int(p[0].start // block)
        if b != current_block:
            current_block = b
            end = min((b + 1) * block, duration or (b + 1) * block)
            title = f"{hms(b * block)}–{hms(end)}"
            if body:
                body.append("")
            heads.append((len(body), title))
            body += [f"## {title}", ""]
        text = " ".join(s.text.strip() for s in p)
        pl = script_lang(text)
        tag = f" [{pl}]" if pl and pl != main_lang else ""
        body += [f"**[{hms(p[0].start)}]{tag}** " + text, ""]
    return body, heads


def _md_head(segs, info, meta, shares):
    """Frontmatter, title and the index table header (rows follow)."""
    src = meta.get("source") or ""
    head = [
        "---",
        f"source: {Path(src).name}" if src else "source: upload",
        f"source_path: {src}" if src and not meta.get("source_url") else None,
        f"source_url: {meta['source_url']}" if meta.get("source_url") else None,
        f"transcribed: {now_iso()}",
        f"duration: {hms(info.duration or 0)}",
        f"language: {main_language(segs, info)}",  # the real language, not "Latin" (de, not en)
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
    return [h for h in head if h is not None]


def _md_index_rows(head_len, heads, body_len):
    """Index rows "| start–end | title |" with 1-based line numbers of the whole file."""
    prefix_len = head_len + len(heads) + 2  # index rows + END + blank line
    total = prefix_len + body_len
    rows = []
    for i, (pos, title) in enumerate(heads):
        start = prefix_len + pos + 1
        end = (prefix_len + heads[i + 1][0]) if i + 1 < len(heads) else total
        rows.append(f"| {start}–{end} | {title} |")
    return rows


def render(fmt, segs, info, meta):
    model_name, task = meta.get("model"), meta.get("task")
    if fmt == "md":
        return render_md(segs, info, meta)
    if fmt == "txt":
        return "\n".join(s.text.strip() for s in segs) + "\n"
    if fmt == "srt":
        return "\n".join(
            f"{i}\n{ts(s.start, ',')} --> {ts(s.end, ',')}\n{s.text.strip()}\n" for i, s in enumerate(segs, 1)
        )
    if fmt == "vtt":
        return "WEBVTT\n\n" + "\n".join(f"{ts(s.start, '.')} --> {ts(s.end, '.')}\n{s.text.strip()}\n" for s in segs)
    if fmt == "json":
        return json.dumps(
            {
                "task": task,
                "language": info.language,
                "duration": info.duration,
                "model": model_name,
                "text": " ".join(s.text.strip() for s in segs),
                "languages": {l: round(v, 3) for l, v in language_shares(segs).items()},
                "segments": [
                    {
                        "id": i,
                        "start": round(s.start, 2),
                        "end": round(s.end, 2),
                        "lang": script_lang(s.text),
                        "text": s.text.strip(),
                    }
                    for i, s in enumerate(segs)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    raise ValueError(fmt)


# ---- queue on disk (STATE_FILE): survives a service restart and a power loss
