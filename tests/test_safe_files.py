"""app/safe_files.py: nothing under data/ is opened through a link, and nothing blocks on a FIFO."""
import json
import os
import threading
import time
from pathlib import Path

import pytest

import safe_files
from safe_files import UnsafePath


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = Path("data/1001")
    (ws / "images").mkdir(parents=True)
    other = Path("data/2002")
    other.mkdir()
    (other / "settings.json").write_text('{"secret": "other user"}')
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/host.txt").write_text("host file")
    return ws


def test_reads_and_writes_ordinary_files(workspace):
    safe_files.write_json(workspace / "a.json", {"x": "ü"})
    assert safe_files.read_json(workspace / "a.json") == {"x": "ü"}
    assert json.loads((workspace / "a.json").read_text(encoding="utf-8")) == {"x": "ü"}
    safe_files.write_text(workspace / "a.json", "one\r\ntwo\rthree")
    assert safe_files.read_text(workspace / "a.json") == "one\ntwo\nthree"
    assert (workspace / "a.json").read_bytes() == b"one\r\ntwo\rthree"  # nothing translated on the way in
    assert oct((workspace / "a.json").stat().st_mode & 0o777) == "0o644"
    assert [p.name for p in workspace.iterdir()] == ["images", "a.json"] or {p.name for p in workspace.iterdir()} == {"images", "a.json"}


def test_every_spelling_of_the_data_folder_is_checked(workspace, tmp_path):
    os.symlink(Path("../2002").as_posix(), workspace / "friend")
    for spelling in ("data/1001/friend/settings.json", "./data/1001/friend/settings.json",
                     tmp_path / "data/1001/friend/settings.json", "data/1001/images/../friend/settings.json"):
        with pytest.raises(UnsafePath):
            safe_files.read_bytes(spelling)


def test_a_data_folder_that_is_itself_a_link_still_works(tmp_path, monkeypatch):
    (tmp_path / "disk/1001").mkdir(parents=True)
    os.symlink(tmp_path / "disk", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    safe_files.write_text("data/1001/a.txt", "hi")
    assert safe_files.read_text((tmp_path / "data/1001/a.txt").resolve()) == "hi"
    os.symlink("/etc", tmp_path / "disk/1001/etc")
    with pytest.raises(UnsafePath):
        safe_files.read_bytes(tmp_path / "disk/1001/etc/hostname")  # the resolved spelling is walked too


@pytest.mark.parametrize("read", [safe_files.read_bytes, safe_files.open_read, safe_files.stat,
                                  lambda p: safe_files.copy_out(p, "copy")])
def test_a_link_is_never_read(workspace, read):
    os.symlink("../2002/settings.json", workspace / "settings.json")
    with pytest.raises(UnsafePath):
        read(workspace / "settings.json")
    assert not safe_files.is_file(workspace / "settings.json")


def test_a_write_replaces_a_link_instead_of_following_it(workspace, tmp_path):
    os.symlink(tmp_path / "outside/host.txt", workspace / "settings.json")
    safe_files.write_text(workspace / "settings.json", "mine")
    assert (tmp_path / "outside/host.txt").read_text() == "host file"
    assert not (workspace / "settings.json").is_symlink() and (workspace / "settings.json").read_text() == "mine"


def test_a_folder_that_is_a_link_is_refused_and_ensure_dir_makes_it_real(workspace, tmp_path):
    (workspace / "images").rmdir()
    os.symlink(tmp_path / "outside", workspace / "images")
    with pytest.raises(UnsafePath):
        safe_files.write_text(workspace / "images/new.txt", "x")
    with pytest.raises(UnsafePath):
        safe_files.unlink(workspace / "images/host.txt")
    assert safe_files.files(workspace / "images") == []
    safe_files.ensure_dir(workspace / "images/deep", mode=0o777)
    safe_files.write_text(workspace / "images/deep/new.txt", "x")
    assert sorted(os.listdir(tmp_path / "outside")) == ["host.txt"]
    assert not (workspace / "images").is_symlink()
    assert oct((workspace / "images/deep").stat().st_mode & 0o777) == "0o777"


def test_a_fifo_never_blocks(workspace):
    os.mkfifo(workspace / "settings.json")
    done = []

    def read():
        try:
            safe_files.read_bytes(workspace / "settings.json")
        except UnsafePath as e:
            done.append(e)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(5)
    assert done, "reading a FIFO blocked"
    safe_files.write_text(workspace / "settings.json", "{}")  # and a write takes its place
    assert safe_files.read_text(workspace / "settings.json") == "{}"


def test_a_failed_write_leaves_the_old_file_and_no_leftovers(workspace):
    safe_files.write_text(workspace / "a.txt", "old")
    with pytest.raises(RuntimeError):
        with safe_files.open_write(workspace / "a.txt") as f:
            f.write(b"half")
            raise RuntimeError
    assert safe_files.read_text(workspace / "a.txt") == "old"
    assert sorted(os.listdir(workspace)) == ["a.txt", "images"]


def test_the_longest_name_a_file_system_takes(workspace):
    for name in ("отчёт" * 25 + ".pdf", "报" * 83 + ".pdf", "🎬" * 62 + ".mp4", "a" * 251 + ".txt"):
        assert 200 < len(name.encode()) <= 255
        safe_files.write_bytes(workspace / name, b"x")
        assert safe_files.read_bytes(workspace / name) == b"x"


def test_missing_files_and_limits(workspace):
    with pytest.raises(FileNotFoundError):
        safe_files.read_bytes(workspace / "none.txt")
    with pytest.raises(FileNotFoundError):
        safe_files.write_text(workspace / "nowhere/none.txt", "x")
    safe_files.unlink(workspace / "none.txt")
    with pytest.raises(FileNotFoundError):
        safe_files.unlink(workspace / "none.txt", missing_ok=False)
    safe_files.write_text(workspace / "big.txt", "12345")
    assert safe_files.read_bytes(workspace / "big.txt", limit=5) == b"12345"
    with pytest.raises(OSError, match="larger than 4"):
        safe_files.read_bytes(workspace / "big.txt", limit=4)
    with pytest.raises(UnsafePath):
        safe_files.read_bytes(workspace / "images")
    with pytest.raises(UnsafePath):
        safe_files.read_bytes("data/2002/settings.json", root=workspace)


def test_files_lists_regular_files_only(workspace):
    for name in ("b.json", "a.json", "c.txt"):
        safe_files.write_text(workspace / name, name)
    os.symlink("a.json", workspace / "link.json")
    os.mkfifo(workspace / "pipe.json")
    assert [(e.name, e.size) for e in safe_files.files(workspace, "*.json")] == [("a.json", 6), ("b.json", 6)]
    assert safe_files.files(workspace / "missing") == []


def test_local_copy_and_output_file(workspace):
    safe_files.write_text(workspace / "images/in.wav", "sound")
    with safe_files.local_copy(workspace / "images/in.wav") as copy:
        assert copy.name == "in.wav" and copy.read_text() == "sound" and not str(copy).startswith(str(Path.cwd()))
    assert not copy.exists()
    with safe_files.output_file(workspace / "images/out.mp3") as out:
        out.write_text("music")
        assert not (workspace / "images/out.mp3").exists()
    assert safe_files.read_text(workspace / "images/out.mp3") == "music" and not out.exists()
    with pytest.raises(FileNotFoundError):  # the program wrote nothing
        with safe_files.output_file(workspace / "images/none.mp3"):
            pass


def test_paths_outside_the_data_folder_check_the_last_component(tmp_path):
    (tmp_path / "f").write_text("x")
    os.symlink(tmp_path / "f", tmp_path / "l")
    assert safe_files.read_text(tmp_path / "f") == "x"
    with pytest.raises(UnsafePath):
        safe_files.read_text(tmp_path / "l")


def test_a_folder_swapped_for_a_link_while_writing(workspace, tmp_path):
    """The write is relative to the folder that was opened, wherever its name points by the end."""
    with safe_files.open_write(workspace / "images/x.txt") as f:
        os.rename(workspace / "images", workspace / "moved")
        os.symlink(tmp_path / "outside", workspace / "images")
        f.write(b"x")
    assert sorted(os.listdir(tmp_path / "outside")) == ["host.txt"]
    assert (workspace / "moved/x.txt").read_bytes() == b"x"


def test_without_descriptors_links_are_still_refused(workspace, tmp_path, monkeypatch):
    """Windows has no O_NOFOLLOW: the checks run by path there."""
    monkeypatch.setattr(safe_files, "_BY_DESCRIPTOR", False)
    safe_files.ensure_dir(workspace / "docs/deep")
    safe_files.write_text(workspace / "docs/deep/a.txt", "x")
    assert safe_files.read_text(workspace / "docs/deep/a.txt") == "x"
    assert [e.name for e in safe_files.files(workspace / "docs/deep")] == ["a.txt"]
    os.symlink(tmp_path / "outside", workspace / "out")
    os.symlink(tmp_path / "outside/host.txt", workspace / "host.txt")
    for path in (workspace / "out/host.txt", workspace / "host.txt"):
        with pytest.raises(UnsafePath):
            safe_files.read_text(path)


def test_a_file_that_only_claims_its_size_is_never_read_or_copied_whole(workspace, monkeypatch):
    """A sparse file takes no disk space: ``truncate -s 1T x`` would fill the memory or the temp folder."""
    huge = Path("data/1001/huge.bin")
    with open(huge, "wb") as f:
        f.truncate(3 << 30)
    started = time.monotonic()
    for read in (safe_files.read_bytes, safe_files.read_text, safe_files.read_json):
        with pytest.raises(OSError, match="larger than"):
            read(huge)
    monkeypatch.setattr(safe_files.shutil, "copyfileobj", None)
    with pytest.raises(OSError, match="larger than"):
        with safe_files.local_copy(huge):
            pass
    assert time.monotonic() - started < 1
    Path("data/1001/small.bin").write_bytes(b"12345")
    with pytest.raises(OSError, match="larger than 4 bytes"):
        with safe_files.local_copy("data/1001/small.bin", limit=4):
            pass
    with safe_files.local_copy("data/1001/small.bin", limit=5) as copy:
        assert copy.read_bytes() == b"12345"


def test_usage_counts_without_entering_links(workspace, tmp_path):
    outside = tmp_path / "outside-usage"
    outside.mkdir()
    (outside / "big").write_bytes(b"x" * 5000)
    base = tmp_path / "data" / "5"
    (base / "a" / "b").mkdir(parents=True)
    (base / "one").write_bytes(b"123")
    (base / "a" / "b" / "two").write_bytes(b"4567")
    assert safe_files.usage("data/5") == (2, 7)
    (base / "link").symlink_to(outside)
    (base / "a" / "file-link").symlink_to(outside / "big")
    count, size = safe_files.usage("data/5")
    assert count == 3 and size < 300  # a linked file by its own size
    (tmp_path / "data" / "6").symlink_to(outside)
    assert safe_files.usage("data/6") == (0, 0) and safe_files.usage("data/nobody") == (0, 0)


def test_usage_ends_at_a_depth(workspace):
    """Each level keeps a descriptor open, and Python 3.12 one level of its own stack."""
    fd = os.open("data/1001", os.O_RDONLY)
    try:
        for level in range(1500):  # one at a time: the whole path would be too long
            os.close(os.open(f"at-{level}", os.O_CREAT | os.O_WRONLY, dir_fd=fd))
            os.mkdir("d", dir_fd=fd)
            below = os.open("d", os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = below
    finally:
        os.close(fd)
    before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    assert safe_files.usage("data/1001")[0] == safe_files.MAX_DEPTH + 1
    assert before is None or len(os.listdir("/proc/self/fd")) == before
