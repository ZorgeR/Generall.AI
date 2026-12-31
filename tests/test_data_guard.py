"""app/data_guard.py: the data mount is remounted so that links under it are not followed."""
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

import data_guard

APP = Path(__file__).resolve().parent.parent / "app"


def mountinfo(tmp_path, *lines):
    path = tmp_path / "mountinfo"
    path.write_text("".join(f"{line}\n" for line in lines))
    return str(path)


def test_mount_options_are_those_of_the_topmost_mount_at_the_path(tmp_path):
    info = mountinfo(
        tmp_path,
        "1 0 8:1 / / rw,relatime - ext4 /dev/sda rw",
        "2 1 8:1 /srv/data /app/data rw,relatime - ext4 /dev/sda rw",
        "3 2 8:1 /srv/data /app/data rw,nosymfollow - ext4 /dev/sda rw",
        r"4 1 8:1 /x /with\040space ro - ext4 /dev/sda rw",
    )
    assert data_guard.mount_options("/app/data", info) == {"rw", "nosymfollow"}
    assert data_guard.mount_options("/with space", info) == {"ro"}
    assert data_guard.mount_options("/app", info) is None


@pytest.fixture
def fake_mount(tmp_path, monkeypatch):
    """A data folder that looks like a mount; ``state["options"]`` is what a remount leaves behind."""
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    state = {"options": {"rw", "noexec", "relatime"}, "after": {"rw", "nosymfollow"}, "calls": []}
    monkeypatch.setattr(data_guard, "mount_options", lambda path: state["options"])

    def remount(path, flags):
        state["calls"].append((path, flags))
        state["options"] = state["after"]

    monkeypatch.setattr(data_guard, "_remount", remount)
    return state


def test_protect_keeps_the_flags_that_were_set(fake_mount, tmp_path):
    assert data_guard.protect() is True
    (path, flags), = fake_mount["calls"]
    assert path == os.path.realpath(tmp_path / "data")
    for flag in (data_guard.MS_REMOUNT, data_guard.MS_BIND, data_guard.MS_NOSYMFOLLOW, data_guard.MS_NODEV,
                 data_guard.MS_NOSUID, data_guard.MS_NOEXEC, data_guard.MS_RELATIME):
        assert flags & flag
    assert not flags & data_guard.MS_RDONLY
    assert data_guard.protect() is True and len(fake_mount["calls"]) == 1  # already set


def test_an_old_kernel_or_a_refusal_is_a_warning_not_a_crash(fake_mount, monkeypatch, caplog):
    fake_mount["after"] = {"rw"}
    with caplog.at_level(logging.INFO):
        assert data_guard.protect() is False
    assert "cannot protect" in caplog.text
    caplog.clear()

    def refuse(path, flags):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(data_guard, "_remount", refuse)
    assert data_guard.protect() is False
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "not permitted" in caplog.text


def test_an_ordinary_folder_is_left_alone(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_guard, "_remount", lambda *a: pytest.fail("not a mount of its own"))
    assert data_guard.protect() is False


def test_links_the_operator_made_are_reported(fake_mount, tmp_path, caplog):
    os.symlink("/etc/hostname", tmp_path / "data/mcp_servers.json")
    data_guard.protect()
    assert "data/mcp_servers.json is a link" in caplog.text


def run_in_mount_namespace(tmp_path, body):
    """``body`` with data/ being a mount, in a private mount namespace (root only, as the bot's container is)."""
    script = textwrap.dedent(f"""
        import ctypes, os, sys
        sys.path.insert(0, {str(APP)!r})
        import data_guard
        os.chdir({str(tmp_path)!r})
        os.makedirs("data/1/real"); open("data/1/real/f", "w").write("ok"); open("secret", "w").write("s")
        os.symlink("../../secret", "data/1/link"); os.symlink("real", "data/1/dir")
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mount(b"data", b"data", None, data_guard.MS_BIND, None):
            sys.exit(77)
        assert open("data/1/link").read() == "s"
        if not data_guard.protect():
            sys.exit(77)
    """) + textwrap.dedent(body)
    try:
        run = subprocess.run(["unshare", "-m", sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        pytest.skip("no unshare on this system")
    if run.returncode == 77 or "unshare" in run.stderr:
        pytest.skip("mounting is not possible here")
    assert run.returncode == 0, run.stderr


def test_links_really_stop_working_in_a_mount_namespace(tmp_path):
    run_in_mount_namespace(tmp_path, """
        for path in ("data/1/link", "data/1/dir/f"):
            try:
                open(path)
            except OSError:
                continue
            sys.exit(path + " was followed")
        assert open("data/1/real/f").read() == "ok"
        open("data/1/new", "w").write("still writable")
        os.symlink("real", "data/1/later"); assert os.readlink("data/1/later") == "real"
        os.unlink("data/1/later")
    """)


@pytest.mark.parametrize("with_o_path", [True, False])
def test_what_the_bot_does_under_data_still_works(with_o_path):
    """The browser's control socket (reached through /proc/self/fd, links of another mount) and SQLite's WAL."""
    base = Path(tempfile.mkdtemp(prefix="dg"))  # short: a unix socket path has ~100 bytes
    try:
        run_in_mount_namespace(base, f"""
            import socket, sqlite3, threading
            from pathlib import Path
            from secure_container import sessions
            path = Path("data/_sandbox/7/browser/ctl/browser.sock"); path.parent.mkdir(parents=True)
            server = socket.socket(socket.AF_UNIX); server.bind(str(path)); server.listen()
            def answer():
                conn, _ = server.accept(); conn.recv(999); conn.sendall(b'{{"ok": true}}' + bytes([10])); conn.close()
            threading.Thread(target=answer, daemon=True).start()
            if not {with_o_path}:
                del os.O_PATH
            assert sessions.socket_request(path, {{"id": "1", "action": "_ping"}}, 5) == {{"ok": True}}

            first, second = sqlite3.connect("data/stats.db"), sqlite3.connect("data/stats.db")
            assert first.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
            first.execute("CREATE TABLE t(x)"); first.execute("INSERT INTO t VALUES (1)"); first.commit()
            assert second.execute("SELECT count(*) FROM t").fetchone() == (1,)
        """)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_the_bot_protects_data_before_anything_uses_it():
    source = (APP / "main_bot.py").read_text()
    main = source[source.index("def main()"):]
    steps = ["config.validate()", "content_log.warn_if_enabled()", "data_guard.protect()", "initialize_secure_containers():",
             "import agents.main", "from bot.app import run"]
    assert sorted(steps, key=main.index) == steps
