"""app/files/uploads.py: save_upload, temp_upload and discard — names, limits, cleanup."""
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.files import uploads
from helpers import MD, _listing, tmp_dir


def _upload(filename, data=b"ID3 test bytes"):
    return SimpleNamespace(filename=filename, file=io.BytesIO(data))


class _BrokenFile:
    """Returns a first chunk, then fails: a copy that dies halfway."""

    def __init__(self):
        self.calls = 0

    def read(self, n=-1):
        self.calls += 1
        if self.calls == 1:
            return b"partial"
        raise OSError("disk went away")


# ---------------------------------------------------------------- summary from a ready .md

def test_save_upload_unique_name_and_size_limit(tmp_path):
    uf = SimpleNamespace(filename="../x/Лекция.md", file=io.BytesIO(MD))
    a = uploads.save_upload(uf, tmp_path)
    assert a.parent == tmp_path and a.read_bytes() == MD          # the path in the name is dropped
    b = uploads.save_upload(SimpleNamespace(filename="Лекция.md", file=io.BytesIO(MD)), tmp_path)
    assert b != a and b.is_file()                                 # a same-named one gets a time suffix
    with pytest.raises(uploads.UploadTooLarge):
        uploads.save_upload(SimpleNamespace(filename="big.md", file=io.BytesIO(b"x" * 50)), tmp_path, max_bytes=10)
    assert not (tmp_path / "big.md").exists()                     # the partially uploaded file is deleted


# ---------------------------------------------------------------- temp uploads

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


def test_temp_upload_setup_error_raises_on_creation(tmp_dir):
    tmp_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.write_bytes(b"not a folder")
    with pytest.raises(OSError):
        uploads.temp_upload(_upload("a.mp3"))
