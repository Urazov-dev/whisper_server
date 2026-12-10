"""Transport file I/O (refactor step 4a): uploads.temp_upload and uploads.discard, the temp file of
/v1/audio/transcriptions (400 on decode error, no leftovers), and the web page built by app.files.web_page.
Offline: audio decoding and transcription are stubs; temp files go to tmp_path. The md-summary cleanup
on a bad file is already covered in test_md_summary_edge.py (test_second_file_too_large_keeps_nothing,
test_non_utf8_second_file_removes_first), so it is not repeated here."""
import importlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import config
from app.files import uploads, web_page
from test_summary import asgi_call, multipart


@pytest.fixture
def tmp_dir(monkeypatch, tmp_path):
    """TMP_DIR of the test: a folder that does NOT exist yet (temp_upload must create it)."""
    d = tmp_path / "inbox" / "_tmp"
    monkeypatch.setattr(config, "TMP_DIR", d)
    return d


def _upload(filename, data=b"ID3 test bytes"):
    return SimpleNamespace(filename=filename, file=io.BytesIO(data))


def _listing(d):
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


class _BrokenFile:
    """Returns a first chunk, then fails: a copy that dies halfway."""

    def __init__(self):
        self.calls = 0

    def read(self, n=-1):
        self.calls += 1
        if self.calls == 1:
            return b"partial"
        raise OSError("disk went away")


# ------------------------------------------------------------ uploads.temp_upload

def test_temp_upload_deleted_after_success(tmp_dir):
    with uploads.temp_upload(_upload("a.mp3", b"abc")) as p:
        assert Path(p).read_bytes() == b"abc"              # the copy holds the uploaded bytes
        seen = p
    assert not Path(seen).exists()
    assert _listing(tmp_dir) == []


def test_temp_upload_deleted_when_block_raises(tmp_dir):
    with pytest.raises(ValueError, match="inside"):
        with uploads.temp_upload(_upload("a.wav")) as p:
            seen = p
            assert Path(p).exists()
            raise ValueError("inside the block")
    assert not Path(seen).exists()
    assert _listing(tmp_dir) == []


def test_temp_upload_deleted_when_copy_fails(tmp_dir):
    uf = SimpleNamespace(filename="broken.mp3", file=_BrokenFile())
    with pytest.raises(OSError, match="disk went away"):
        with uploads.temp_upload(uf):
            pass                                            # never reached: the copy fails before yield
    assert _listing(tmp_dir) == []                         # the half-written file is removed too


def test_temp_upload_creates_missing_tmp_dir_and_keeps_it(tmp_dir):
    assert not tmp_dir.exists()
    with uploads.temp_upload(_upload("a.mp3")) as p:
        assert Path(p).parent == tmp_dir and Path(p).exists()
    assert tmp_dir.is_dir()                                # the folder stays, only the file goes


@pytest.mark.parametrize("filename, suffix", [
    ("Лекция 1.MP3", ".MP3"),                              # Cyrillic name with a space, case kept
    ("Мой файл (1).wav", ".wav"),
    ("clip.tar.gz", ".gz"),                                # last suffix only
    ("..%2Fevil.mp3", ".mp3"),                             # percent-encoded traversal is only a name
])
def test_temp_upload_keeps_suffix(tmp_dir, filename, suffix):
    with uploads.temp_upload(_upload(filename)) as p:
        assert Path(p).suffix == suffix
        assert Path(p).parent == tmp_dir                   # the client name never sets the folder


@pytest.mark.parametrize("filename", [
    "x.mp3:stream",                                        # NTFS alternate stream: the base file would stay behind
    "x.mp3::$DATA",
    "a.<>",                                                # characters Windows forbids
    "a.mp3 ",                                              # trailing space
    "a.\u043c\u043f3",                                   # non-Latin extension
    "a.abcdefghijk",                                       # longer than 10
])
def test_temp_upload_unsafe_suffix_falls_back_to_bin_and_leaves_nothing(tmp_dir, filename):
    with uploads.temp_upload(_upload(filename)) as p:
        assert Path(p).suffix == ".bin" and Path(p).parent == tmp_dir
        assert Path(p).is_file()
    assert _listing(tmp_dir) == []


def test_temp_upload_traversal_name_stays_in_tmp_dir(tmp_dir):
    with uploads.temp_upload(_upload("../../outside/evil.wav")) as p:
        assert Path(p).parent == tmp_dir
        assert Path(p).suffix == ".wav"


@pytest.mark.parametrize("filename", [None, "", "noext", ".hidden"])
def test_temp_upload_falls_back_to_bin(tmp_dir, filename):
    with uploads.temp_upload(_upload(filename)) as p:
        assert Path(p).suffix == ".bin"


def test_temp_upload_two_nested_copies_are_distinct(tmp_dir):
    with uploads.temp_upload(_upload("a.mp3", b"one")) as p1:
        with uploads.temp_upload(_upload("b.mp3", b"two")) as p2:
            assert p1 != p2
            assert Path(p1).read_bytes() == b"one" and Path(p2).read_bytes() == b"two"
            assert len(_listing(tmp_dir)) == 2
        assert Path(p1).exists() and not Path(p2).exists()  # inner removal leaves the outer file alone
    assert _listing(tmp_dir) == []


# ------------------------------------------------------------ uploads.discard

def test_discard_removes_files_and_ignores_missing(tmp_path):
    a = tmp_path / "Лекция 1.md"
    b = tmp_path / "my notes.md"
    a.write_bytes(b"#")
    b.write_bytes(b"#")
    missing = tmp_path / "never-saved.md"
    uploads.discard([a, str(b), missing])                   # Path and str both accepted, a missing one is fine
    assert not a.exists() and not b.exists()


def test_discard_empty_list_is_noop(tmp_path):
    keep = tmp_path / "keep.md"
    keep.write_bytes(b"#")
    uploads.discard([])
    assert keep.exists()


def test_discard_twice_is_safe(tmp_path):
    f = tmp_path / "once.md"
    f.write_bytes(b"#")
    uploads.discard([f])
    uploads.discard([f])                                   # second call: already gone, no error
    assert not f.exists()


# ------------------------------------------------------------ /v1/audio/transcriptions

@pytest.fixture
def transcribe_stubs(ws, monkeypatch):
    """Decoding and Whisper are stubs; records what load_audio saw."""
    audio_mod = importlib.import_module("app.transcription.audio")
    transcribe_mod = importlib.import_module("app.transcription.transcribe")
    seen = SimpleNamespace(paths=[], existed=[], suffixes=[], transcribed=[])

    def fake_load(path):
        seen.paths.append(path)
        seen.existed.append(Path(path).exists())
        seen.suffixes.append(Path(path).suffix)
        return "AUDIO"

    def fake_transcribe(audio, model_name, *a, **kw):
        seen.transcribed.append(audio)
        return [SimpleNamespace(start=0.0, end=1.0, text="тест")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", fake_load)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe)
    return seen


def _post_audio(ws, filename, data=b"ID3"):
    body = multipart({}, [("file", filename, data)])
    return asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)


def test_transcriptions_success_leaves_tmp_dir_empty(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "clip.mp3")
    assert r["status"] == 200 and r["json"] == {"text": "тест"}
    assert transcribe_stubs.transcribed == ["AUDIO"]
    assert transcribe_stubs.existed == [True]              # the file existed while decoding
    assert transcribe_stubs.suffixes == [".mp3"]
    assert not Path(transcribe_stubs.paths[0]).exists()
    assert _listing(tmp_dir) == []


def test_transcriptions_decode_error_is_400_and_tmp_empty(ws, tmp_dir, transcribe_stubs, monkeypatch):
    audio_mod = importlib.import_module("app.transcription.audio")

    def bad_load(path):
        raise ValueError("bad header")

    monkeypatch.setattr(audio_mod, "load_audio", bad_load)
    r = _post_audio(ws, "clip.mp3", b"not audio")
    assert r["status"] == 400
    assert "Cannot decode audio: bad header" in r["body"].decode("utf-8")
    assert transcribe_stubs.transcribed == []              # Whisper never starts
    assert _listing(tmp_dir) == []


def test_transcriptions_unusable_tmp_dir_is_server_error_not_400(ws, tmp_dir, transcribe_stubs):
    # TMP_DIR is a file: creating the temp file fails before the upload is read. As on main this is a
    # server error (500 / the exception), not 400 "Cannot decode audio" blamed on the client's file.
    tmp_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.write_bytes(b"not a folder")
    try:
        r = _post_audio(ws, "clip.mp3", b"ID3")
    except OSError:
        return
    assert r["status"] == 500
    assert transcribe_stubs.transcribed == []


def test_temp_upload_setup_error_raises_on_creation(tmp_dir):
    tmp_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.write_bytes(b"not a folder")
    with pytest.raises(OSError):
        uploads.temp_upload(_upload("a.mp3"))


def test_transcriptions_cyrillic_name_keeps_suffix(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "Лекция 1.wav")
    assert r["status"] == 200
    assert transcribe_stubs.suffixes == [".wav"]
    assert _listing(tmp_dir) == []


def test_transcriptions_no_extension_uses_bin(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "recording")
    assert r["status"] == 200
    assert transcribe_stubs.suffixes == [".bin"]
    assert _listing(tmp_dir) == []


def test_transcriptions_no_file_part_is_422_and_no_tmp_created(ws, tmp_dir, transcribe_stubs):
    r = asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=multipart({"model": "large-v3"}))
    assert r["status"] == 422
    assert not tmp_dir.exists()                            # validation fails before temp_upload runs


def test_transcriptions_bad_key_is_401_and_no_tmp_created(ws, tmp_dir, transcribe_stubs, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    r = _post_audio(ws, "clip.mp3")
    assert r["status"] == 401
    assert not tmp_dir.exists() and transcribe_stubs.paths == []


# ------------------------------------------------------------ app.files.web_page and the api attribute

def test_build_equals_api_web_page_constant(ws):
    api = importlib.import_module("app.api")
    assert web_page.build() == api.WEB_PAGE == ws.WEB_PAGE


def test_build_is_independent_of_cwd(tmp_path, monkeypatch):
    expected = web_page.build()
    monkeypatch.chdir(tmp_path)                            # no web/ folder here: paths come from BASE_DIR
    assert web_page.build() == expected


def test_build_inlines_css_and_js_and_no_placeholders_left():
    page = web_page.build()
    base = Path(config.BASE_DIR) / "web"
    assert (base / "style.css").read_text(encoding="utf-8") in page
    assert (base / "app.js").read_text(encoding="utf-8") in page
    assert "{{INLINE_STYLE_CSS}}" not in page and "{{INLINE_APP_JS}}" not in page


def test_api_web_page_attribute_is_still_the_endpoint(ws):
    api = importlib.import_module("app.api")
    assert callable(api.web_page) and api.web_page.__name__ == "web_page"
    assert api.web_page_mod.build is web_page.build
