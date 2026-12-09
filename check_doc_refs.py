"""
Finds stale references in Markdown docs: names in `backticks` that look like code (file paths, snake_case,
UPPER_CASE settings, CamelCase classes, name()) and no longer exist in the repo. Files are checked by path or
by file name among git-tracked files, on disk, or as a name the code uses (runtime files); identifiers by a whole-word search in tracked code files.
Skipped: fenced code blocks, absolute or external paths, text between <!-- docrefs:off --> and <!-- docrefs:on -->
(e.g. history), names listed in .docrefs-ignore (one per line, # comments).
Output is JSON ({ok, checked, missing}); exit code 1 if something is missing.
Run: python check_doc_refs.py [doc.md ...] [--root <repo>]   (default: MANUAL.md README.md PROJECT_CONTEXT.md)
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_DOCS = ["MANUAL.md", "README.md", "PROJECT_CONTEXT.md"]  # missing defaults are skipped quietly
CODE_EXT = {".py", ".js", ".html", ".css", ".ps1", ".bat", ".json", ".example", ".txt", ".toml", ".cfg"}
FILE_EXT = r"(?:py|ps1|js|html|css|bat|json|md|txt|toml|cfg|yml|yaml|env|example)"
FILE_RE = re.compile(rf"^[\w.\-/]+\.{FILE_EXT}$")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SPAN_RE = re.compile(r"`([^`\n]+)`")


def tracked(root):
    """Git-tracked files of the repo (falls back to all files when git is unavailable)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout
        return [l for l in out.splitlines() if l]
    except (OSError, subprocess.CalledProcessError):
        return [str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()]


def kind_of(span):
    """'file', 'ident' or None (not a code reference worth checking)."""
    s = span.strip()
    if "\\" in s and ":" not in s and not s.startswith("\\"):  # relative Windows path app\x.py
        s = s.replace("\\", "/")
    if s.endswith("()"):
        s = s[:-2]
    if any(c in s for c in ' :\\<>*{}$"\'=,') or s.startswith(("~", "/", "-", ".")):
        return None, s
    if FILE_RE.match(s):
        return "file", s
    if not IDENT_RE.match(s):
        return None, s
    if span.strip().endswith("()") or ("_" in s.strip("_") and len(s) >= 4):
        return "ident", s
    if re.match(r"^[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+$", s):  # CamelCase: ModelManager, TextLLM
        return "ident", s
    return None, s


def refs(text):
    """[(line_no, span)] of backtick spans outside code fences and docrefs:off blocks."""
    out, fence, off = [], False, False
    for n, line in enumerate(text.splitlines(), 1):
        st = line.strip()
        if st.startswith(("```", "~~~")):
            fence = not fence
            continue
        if "<!-- docrefs:off -->" in st:
            off = True
        if "<!-- docrefs:on -->" in st:
            off = False
            continue
        if fence or off:
            continue
        out += [(n, m.group(1)) for m in SPAN_RE.finditer(line)]
    return out


def check(docs, root):
    root = Path(root).resolve()
    files = tracked(root)
    names = {Path(f).name for f in files} | set(files)
    code = "\n".join((root / f).read_text(encoding="utf-8", errors="replace")
                     for f in files if Path(f).suffix in CODE_EXT and (root / f).is_file())
    ignore_file = root / ".docrefs-ignore"
    ignore = set()
    if ignore_file.is_file():
        ignore = {l.split("#")[0].strip() for l in ignore_file.read_text(encoding="utf-8").splitlines()} - {""}
    missing, checked, seen, absent = [], 0, {}, []
    for doc in docs:
        p = root / doc
        if not p.is_file():
            absent.append(doc)
            continue
        for n, span in refs(p.read_text(encoding="utf-8")):
            kind, name = kind_of(span)
            if not kind or name in ignore:
                continue
            checked += 1
            if name not in seen:
                if kind == "file":  # tracked, present on disk (untracked) or named in code (runtime files)
                    seen[name] = (name in names or Path(name).name in names or (root / name).exists()
                                  or re.search(rf"(?<![\w.-]){re.escape(Path(name).name)}(?![\w-])", code) is not None)
                else:
                    seen[name] = re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", code) is not None
            if not seen[name]:
                missing.append({"doc": doc, "line": n, "ref": name, "kind": kind})
    return {"ok": not missing and not absent, "checked": checked, "missing": missing,
            **({"docs_not_found": absent} if absent else {}),
            **({"hint": "fix or remove the reference; history: wrap in <!-- docrefs:off/on -->; "
                        "external names: add to .docrefs-ignore"} if missing else {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    docs = a.docs or [d for d in DEFAULT_DOCS if (Path(a.root) / d).is_file()]
    res = check(docs, a.root)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
