"""
Rebuilds the index at the top of MANUAL.md (or another .md given as an argument): for every "## ..." section,
its line range and a short summary (the section's first line that starts with "> ").
An existing index block (any language) between the INDEX markers is replaced.
Run: python update_manual_index.py [path_to_MANUAL.md]
"""
import sys
from pathlib import Path

START, END = "<!-- INDEX:START -->", "<!-- INDEX:END -->"
HEADER = [
    START,
    "## Index",
    "",
    "For AI agents and people: do not read the whole file. Find the section in the table and read only",
    "its lines (e.g. `Read {name} offset=<start> limit=<count>`",
    "or `Get-Content {name} | Select-Object -Skip <start-1> -First <count>`).",
    "Rebuild the index with `python update_manual_index.py {name}` after edits.",
    "",
    "| Lines | Section | About |",
    "|---|---|---|",
]


def sections(lines):
    """[(title, start_idx, summary)] for '## ' headings outside the index block and ``` fences."""
    res, in_index, in_code = [], False, False
    for i, line in enumerate(lines):
        s = line.strip()
        if s == START:
            in_index = True
        elif s == END:
            in_index = False
            continue
        if in_index:
            continue
        if s.startswith("```"):
            in_code = not in_code
        if in_code or not line.startswith("## "):
            continue
        summary = ""
        for nxt in lines[i + 1:i + 6]:
            if nxt.startswith("> "):
                summary = nxt[2:].strip()
                break
        res.append((line[3:].strip(), i, summary))  # title stripped: trailing spaces are not part of it
    return res


def markers(lines, marker):
    """Line indexes of marker lines outside ``` fences (an example index inside a code block is not ours)."""
    res, fence = [], False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            fence = not fence
        elif not fence and line.strip() == marker:
            res.append(i)
    return res


def build(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    starts, ends = markers(lines, START), markers(lines, END)
    if starts or ends:
        if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
            raise ValueError(f"{path}: expected one {START} followed by one {END}; file left unchanged")
        a, b = starts[0], ends[0]
        lines = lines[:a] + lines[b + 1:]
        insert_at = a
    else:
        if lines and lines[0].startswith("# "):  # after the "# ..." title
            lines.insert(1, "")
            insert_at = 2
        else:
            insert_at = 0

    secs = sections(lines)
    block_len = len(HEADER) + len(secs) + 1  # + END
    shift = block_len
    total = len(lines) + block_len
    rows = []
    for n, (title, start, summary) in enumerate(secs):
        s = start + (shift if start >= insert_at else 0) + 1  # 1-based; sections above the block do not move
        nxt = secs[n + 1][1] if n + 1 < len(secs) else None
        e = (nxt + (shift if nxt >= insert_at else 0)) if nxt is not None else total
        cell = lambda t: t.replace("|", "\\|")  # a '|' would add a table column
        rows.append(f"| {s}–{e} | {cell(title)} | {cell(summary)} |")
    name = Path(path).name
    block = [h.format(name=name) for h in HEADER] + rows + [END]
    out = lines[:insert_at] + block + lines[insert_at:]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")

    # self-check: the headings really are on the listed lines
    check = Path(path).read_text(encoding="utf-8").splitlines()
    for row, (title, _, _) in zip(rows, secs):
        start = int(row.split("|")[1].split("–")[0])
        assert check[start - 1].rstrip() == f"## {title}", (row, check[start - 1])
    print(f"Index updated: {len(secs)} sections, {len(check)} lines")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("MANUAL.md"))
