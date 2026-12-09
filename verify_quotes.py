"""
Checks that every finding in a review cites real code: each `Quote: <path> | <text>` line must name
a file in the repo whose content contains <text> verbatim (like `grep -F`, leading/trailing spaces ignored).
Findings are numbered lines `1. [...]`; a finding without a Quote line fails too.
Output is always JSON ({ok, checked, failed, unquoted}); on a miss it adds a hint (the closest line in the file)
so the reviewer can fix the quote or drop the finding. Exit code 1 if anything failed.
Run: python verify_quotes.py [REVIEW.md] [--root <repo>]
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

QUOTE = re.compile(r"^\s*(?:[-*]\s*)?Quote:\s*(?P<path>[^|]+?)\s*\|\s?(?P<text>.*)$")
FINDING = re.compile(r"^\s*(\d+)\.\s+\[")


def parse(review):
    """[(finding_no or None, line_no, path, text)] and [finding numbers] from the review text."""
    quotes, findings, current = [], [], None
    for n, line in enumerate(review.splitlines(), 1):
        m = FINDING.match(line)
        if m:
            current = int(m.group(1))
            findings.append(current)
            continue
        if line.startswith("#"):  # a new section ends the findings list
            current = None
        q = QUOTE.match(line)
        if q:
            quotes.append((current, n, q.group("path"), q.group("text").strip()))
    return quotes, findings


def check(review_path, root):
    root = Path(root).resolve()
    quotes, findings = parse(Path(review_path).read_text(encoding="utf-8"))
    failed = []
    for finding, line_no, rel, text in quotes:
        item = {"finding": finding, "review_line": line_no, "path": rel, "quote": text}
        path = (root / rel).resolve()
        if root not in path.parents and path != root:
            failed.append({**item, "reason": "path outside the repo",
                           "hint": "use a path relative to the repo root"})
            continue
        if not path.is_file():
            failed.append({**item, "reason": "file not found",
                           "hint": "use a path relative to the repo root, e.g. app/jobs/worker.py"})
            continue
        if not text:
            failed.append({**item, "reason": "empty quote", "hint": "copy one line of code verbatim after '|'"})
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if text in content:
            continue
        lines = [l.strip() for l in content.splitlines() if l.strip()]
        close = difflib.get_close_matches(text, lines, n=1, cutoff=0.5)
        failed.append({**item, "reason": "text not found in file",
                       "hint": f"closest line: {close[0]}" if close
                       else "no similar line: the finding may be wrong, re-read the code"})
    quoted = {q[0] for q in quotes}
    unquoted = [f for f in findings if f not in quoted]
    return {"ok": not failed and not unquoted, "checked": len(quotes), "failed": failed,
            "unquoted": unquoted,
            **({"expected": "each finding: a line 'Quote: <path> | <one verbatim code line>'"}
               if unquoted else {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("review", nargs="?", default="REVIEW.md")
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: quotes may hold Cyrillic
    if not Path(a.review).is_file():
        print(json.dumps({"ok": False, "error": f"review file not found: {a.review}"}))
        return 1
    res = check(a.review, a.root)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
