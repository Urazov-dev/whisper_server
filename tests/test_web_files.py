"""The page is assembled from web/index.html + web/style.css + web/app.js into one document."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLACEHOLDERS = ("{{INLINE_STYLE_CSS}}", "{{INLINE_APP_JS}}")


def test_placeholders_replaced_and_single_blocks(ws):
    for ph in PLACEHOLDERS:
        assert ph not in ws.WEB_PAGE
        assert (REPO / "web" / "index.html").read_text(encoding="utf-8").count(ph) == 1
    assert ws.WEB_PAGE.count("<script>") == 1 and ws.WEB_PAGE.count("</script>") == 1
    assert ws.WEB_PAGE.count("<style>") == 1 and ws.WEB_PAGE.count("</style>") == 1
    assert (REPO / "web" / "app.js").read_text(encoding="utf-8") in ws.WEB_PAGE
    assert (REPO / "web" / "style.css").read_text(encoding="utf-8") in ws.WEB_PAGE


def test_page_independent_of_cwd(tmp_path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import whisper_server; whisper_server.prepare(); import app.api as w; "
        "assert w.WEB_PAGE.startswith('<!DOCTYPE html>') and '{{INLINE' not in w.WEB_PAGE; print('ok')"
    )
    env = dict(os.environ, INBOX_DIR=str(tmp_path / "inbox"), LOG_FILE=str(tmp_path / "t.log"),
               STATE_FILE=str(tmp_path / "s.json"), WHISPER_ENV_FILE=str(tmp_path / "no.env"),
               DEVICE="cpu", COMPUTE_TYPE="int8", API_KEY="", LLM_URL="http://127.0.0.1:0")
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr
