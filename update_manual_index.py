"""
Пересобирает индекс в начале MANUAL.md (или другого .md, путь аргументом): для каждого раздела "## ..." — диапазон строк
и краткое описание (первая строка раздела, начинающаяся с "> ").
Запуск: python update_manual_index.py [путь_к_MANUAL.md]
"""
import sys
from pathlib import Path

START, END = "<!-- INDEX:START -->", "<!-- INDEX:END -->"
HEADER = [
    START,
    "## Индекс",
    "",
    "Для нейросетей и людей: не читай весь файл. Найди раздел в таблице и прочитай только",
    "его строки (например `Read {name} offset=<начало> limit=<кол-во>`",
    "или `Get-Content {name} | Select-Object -Skip <начало-1> -First <кол-во>`).",
    "Индекс пересобирается командой `python update_manual_index.py {name}` после правок.",
    "",
    "| Строки | Раздел | О чём |",
    "|---|---|---|",
]


def sections(lines):
    """[(title, start_idx, summary)] для заголовков '## ' вне блока индекса и вне ```-блоков."""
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
        res.append((line[3:].strip(), i, summary))
    return res


def build(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if START in lines:
        a, b = lines.index(START), lines.index(END)
        lines = lines[:a] + lines[b + 1:]
        insert_at = a
    else:
        insert_at = 1  # после заголовка "# ..."
        lines.insert(1, "")
        insert_at = 2

    secs = sections(lines)
    block_len = len(HEADER) + len(secs) + 1  # + END
    shift = block_len
    total = len(lines) + block_len
    rows = []
    for n, (title, start, summary) in enumerate(secs):
        s = start + shift + 1  # 1-based
        e = (secs[n + 1][1] + shift) if n + 1 < len(secs) else total
        rows.append(f"| {s}–{e} | {title} | {summary} |")
    name = Path(path).name
    block = [h.format(name=name) for h in HEADER] + rows + [END]
    out = lines[:insert_at] + block + lines[insert_at:]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")

    # самопроверка: заголовки действительно на указанных строках
    check = Path(path).read_text(encoding="utf-8").splitlines()
    for row, (title, _, _) in zip(rows, secs):
        start = int(row.split("|")[1].split("–")[0])
        assert check[start - 1] == f"## {title}", (row, check[start - 1])
    print(f"Index updated: {len(secs)} sections, {len(check)} lines")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("MANUAL.md"))
