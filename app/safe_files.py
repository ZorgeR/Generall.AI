"""Files under ``data/``, opened without ever following a link.

``data/<uid>`` is the sandbox's workspace: whatever runs there can replace any file or folder in it
with a symbolic link (to another user's files, to the bot's own) or with a FIFO that blocks whoever
opens it. The bot works in the same folders as root, so every host-side access goes through this
module: each folder below the data root is opened with ``O_NOFOLLOW`` relative to its parent, only
regular files are read, and a write creates a new file and renames it into place (which replaces a
link instead of writing through it). ``data_guard`` adds a second layer in production: links under
``data/`` are not followed by the kernel either.

Paths are taken as the rest of the bot spells them (``data/<uid>/...``, ``./data/...`` or absolute).
The data root and everything above it are trusted. For a path outside the data root its folder is
trusted and only the last component is checked; pass ``root`` to name another trusted folder.

Libraries that insist on a path get ``local_copy`` (reading) or ``output_file`` (writing): both use a
private temporary folder outside the workspace. Everything here blocks: big files belong in
``asyncio.to_thread``. Errors are ``OSError`` (``FileNotFoundError``, or ``UnsafePath`` for a link, a
FIFO or a folder where a file is expected). Stdlib only.
"""
from __future__ import annotations

import errno
import fnmatch
import json
import os
import shutil
import stat as statmod
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator

DATA_DIR = "data"
FILE_MODE = 0o644
CHUNK = 1 << 20
# A file can claim any size without taking disk space (a sparse one), so nothing is read whole or
# copied without a limit. A caller that knows better passes its own; larger files are refused.
MAX_READ = 100 << 20
MAX_COPY = 2 << 30  # the largest file Telegram takes
MAX_DEPTH = 100  # folders ``usage`` goes down

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_BINARY = getattr(os, "O_BINARY", 0)
# Without these (Windows) links are looked for before each step instead: good enough to develop on.
_BY_DESCRIPTOR = bool(_NOFOLLOW and _DIRECTORY and os.open in os.supports_dir_fd and os.listdir in os.supports_fd)

StrPath = str | os.PathLike


class UnsafePath(OSError):
    """The path leads through a link, or names something that is not a regular file (or folder)."""

    def __init__(self, path: StrPath, reason: str) -> None:
        super().__init__(errno.ELOOP, f"not opened: {reason}", os.fspath(path))


@dataclass(frozen=True)
class Entry:
    """A regular file found by ``files``."""

    path: Path
    size: int
    mtime: float

    @property
    def name(self) -> str:
        return self.path.name


# ---- walking to a folder -------------------------------------------------------------------------
class _Folder:
    """An open folder: calls on its entries are relative to the descriptor (or its path, Windows)."""

    def __init__(self, path: str, fd: int | None) -> None:
        self.path, self.fd = path, fd

    def at(self, name: str) -> tuple[str, dict[str, int]]:
        return (name, {"dir_fd": self.fd}) if self.fd is not None else (os.path.join(self.path, name), {})

    def lstat(self, name: str) -> os.stat_result:
        target, kw = self.at(name)
        return os.stat(target, follow_symlinks=False, **kw)

    def names(self) -> list[str]:
        return os.listdir(self.fd if self.fd is not None else self.path)

    def unlink(self, name: str) -> None:
        target, kw = self.at(name)
        os.unlink(target, **kw)

    def replace(self, src: str, dst: str) -> None:
        if self.fd is not None:
            os.replace(src, dst, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        else:
            os.replace(os.path.join(self.path, src), os.path.join(self.path, dst))

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _split(path: StrPath, root: StrPath | None) -> tuple[str, list[str]]:
    """The trusted folder ``path`` is under, and the components below it (all checked)."""
    full = os.path.abspath(os.fspath(path))
    roots = [os.path.abspath(os.fspath(root))] if root is not None else [os.path.abspath(DATA_DIR)]
    roots.append(os.path.realpath(roots[0]))  # a path that was resolved, under a data root that is a link
    for base in roots:
        if full == base:
            return base, []
        prefix = base.rstrip(os.sep) + os.sep
        if full.startswith(prefix):
            return base, full[len(prefix):].split(os.sep)
    if root is not None:
        raise UnsafePath(path, f"outside {os.fspath(root)}")
    parent, name = os.path.split(full)
    return parent, [name] if name else []


def _enter(folder: _Folder, name: str, create: bool, shown: StrPath) -> _Folder:
    """The folder ``name`` in ``folder``. With ``create`` a missing one is made and a link or a file
    in its place is removed first (``unlink`` never follows)."""
    target, kw = folder.at(name)
    if create:
        try:
            if not statmod.S_ISDIR(folder.lstat(name).st_mode):
                folder.unlink(name)
        except FileNotFoundError:
            pass
        try:
            os.mkdir(target, **kw)
        except FileExistsError:
            pass
    path = os.path.join(folder.path, name)
    if folder.fd is None:
        if not statmod.S_ISDIR(folder.lstat(name).st_mode):
            raise UnsafePath(shown, f"{name} is not a real folder")
        return _Folder(path, None)
    try:
        return _Folder(path, os.open(target, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC, **kw))
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):  # a link gives ENOTDIR with O_DIRECTORY on Linux
            raise UnsafePath(shown, f"{name} is not a real folder") from e
        raise


@contextmanager
def _folder(root: str, parts: list[str], shown: StrPath, create: bool = False) -> Iterator[_Folder]:
    if create:
        os.makedirs(root, exist_ok=True)
    current = _Folder(root, os.open(root, os.O_RDONLY | _DIRECTORY | _CLOEXEC) if _BY_DESCRIPTOR else None)
    try:
        for part in parts:
            below = _enter(current, part, create, shown)
            current.close()
            current = below
        yield current
    finally:
        current.close()


@contextmanager
def _parent(path: StrPath, root: StrPath | None) -> Iterator[tuple[_Folder, str]]:
    base, parts = _split(path, root)
    if not parts:
        raise UnsafePath(path, "a folder, not a file")
    with _folder(base, parts[:-1], path) as folder:
        yield folder, parts[-1]


# ---- folders -------------------------------------------------------------------------------------
def ensure_dir(path: StrPath, mode: int | None = None, root: StrPath | None = None) -> Path:
    """Make ``path`` (and what is missing above it) a real folder; a link or file in the way is
    removed. ``mode`` is set through the open descriptor, on the last folder only."""
    base, parts = _split(path, root)
    with _folder(base, parts, path, create=True) as folder:
        if mode is not None:
            if folder.fd is not None:
                os.fchmod(folder.fd, mode)
            else:
                os.chmod(folder.path, mode)
    return Path(path)


def files(path: StrPath, pattern: str = "*", root: StrPath | None = None) -> list[Entry]:
    """The regular files directly in ``path`` whose name matches, by name. A missing folder, or a
    link in its place, has none."""
    base, parts = _split(path, root)
    found: list[Entry] = []
    try:
        with _folder(base, parts, path) as folder:
            for name in sorted(folder.names()):
                if not fnmatch.fnmatchcase(name, pattern):
                    continue
                try:
                    st = folder.lstat(name)
                except OSError:
                    continue
                if statmod.S_ISREG(st.st_mode):
                    found.append(Entry(Path(path) / name, st.st_size, st.st_mtime))
    except OSError:
        return []
    return found


def list_folder(path: StrPath, root: StrPath | None = None) -> list[tuple[str, str, int]]:
    """``(name, kind, size)`` of what lies directly in ``path``, folders and links first, by name.

    ``kind`` is "file" (size in bytes), "folder" (size = the number of its entries) or "link", which
    is named but never followed; FIFOs and sockets are left out. ``OSError`` when it is no real folder."""
    base, parts = _split(path, root)
    found: list[tuple[str, str, int]] = []
    with _folder(base, parts, path) as folder:
        for name in folder.names():
            try:
                st = folder.lstat(name)
                if statmod.S_ISREG(st.st_mode):
                    found.append((name, "file", st.st_size))
                elif statmod.S_ISLNK(st.st_mode):
                    found.append((name, "link", 0))
                elif statmod.S_ISDIR(st.st_mode):
                    with _folder(base, [*parts, name], path) as below:
                        found.append((name, "folder", len(below.names())))
            except OSError:
                continue  # gone or replaced meanwhile
    return sorted(found, key=lambda e: (e[1] == "file", e[0]))


def usage(path: StrPath, root: StrPath | None = None) -> tuple[int, int]:
    """The number of files below ``path`` and their total size, links counted by their own; no link is
    entered, also when a folder is swapped for one meanwhile. ``(0, 0)`` when it is no real folder."""
    base, parts = _split(path, root)
    count = size = 0
    try:
        with _folder(base, parts, path) as top:
            if top.fd is None:  # Windows has no os.fwalk
                walk = ((folder, folders, names, None) for folder, folders, names in os.walk(top.path))
            else:
                walk = os.fwalk(".", dir_fd=top.fd, follow_symlinks=False)
            for folder, folders, names, fd in walk:
                if folder.count(os.sep) >= MAX_DEPTH:
                    folders.clear()  # each level keeps a descriptor open
                for name in names:
                    count += 1
                    try:
                        at = os.path.join(folder, name) if fd is None else name
                        size += os.stat(at, dir_fd=fd, follow_symlinks=False).st_size
                    except OSError:
                        pass  # gone meanwhile: counted, size unknown
    except OSError:
        pass
    return count, size


# ---- one file ------------------------------------------------------------------------------------
def stat(path: StrPath, root: StrPath | None = None) -> os.stat_result:
    """``lstat`` of a regular file; ``UnsafePath`` for anything else, ``FileNotFoundError`` when missing."""
    with _parent(path, root) as (folder, name):
        st = folder.lstat(name)
    if not statmod.S_ISREG(st.st_mode):
        raise UnsafePath(path, "not a regular file")
    return st


def is_file(path: StrPath, root: StrPath | None = None) -> bool:
    """A regular file reached without a link."""
    try:
        stat(path, root)
    except OSError:
        return False
    return True


def open_read(path: StrPath, root: StrPath | None = None) -> BinaryIO:
    """The regular file opened for reading (binary). Never blocks on a FIFO, never follows a link."""
    with _parent(path, root) as (folder, name):
        target, kw = folder.at(name)
        if folder.fd is None and not statmod.S_ISREG(folder.lstat(name).st_mode):
            raise UnsafePath(path, "not a regular file")
        try:
            fd = os.open(target, os.O_RDONLY | _NOFOLLOW | _NONBLOCK | _CLOEXEC | _BINARY, **kw)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise UnsafePath(path, "a link") from e
            raise
    if not statmod.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise UnsafePath(path, "not a regular file")
    return os.fdopen(fd, "rb")


def _too_large(path: StrPath, limit: int) -> OSError:
    return OSError(errno.EFBIG, f"larger than {limit} bytes", os.fspath(path))


def read_bytes(path: StrPath, limit: int = MAX_READ, root: StrPath | None = None) -> bytes:
    """The content; a file larger than ``limit`` is refused (``OSError`` EFBIG), not cut."""
    with open_read(path, root) as f:
        if os.fstat(f.fileno()).st_size > limit:
            raise _too_large(path, limit)
        data = f.read(limit + 1)
    if len(data) > limit:  # it grew meanwhile
        raise _too_large(path, limit)
    return data


def read_text(path: StrPath, encoding: str = "utf-8", errors: str = "strict", limit: int = MAX_READ,
              root: StrPath | None = None) -> str:
    """The content as text, line ends as ``open(path)`` gives them."""
    text = read_bytes(path, limit, root).decode(encoding, errors)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_json(path: StrPath, limit: int = MAX_READ, root: StrPath | None = None) -> Any:
    """Parsed JSON; ``ValueError`` when it is not JSON."""
    return json.loads(read_bytes(path, limit, root))


@contextmanager
def open_write(path: StrPath, mode: int = FILE_MODE, root: StrPath | None = None) -> Iterator[BinaryIO]:
    """A new file for writing (binary, readable and seekable) that takes the place of ``path`` when
    the block ends. If the block raises, ``path`` stays as it was. The folder must exist
    (``ensure_dir``); a link at ``path`` is replaced, never written through."""
    with _parent(path, root) as (folder, name):
        temporary = f".{os.fsencode(name)[:80].decode('utf-8', 'ignore')}.{uuid.uuid4().hex[:12]}.tmp"  # 255 bytes at most, not characters
        target, kw = folder.at(temporary)
        fd = os.open(target, os.O_RDWR | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC | _BINARY, 0o600, **kw)
        try:
            with os.fdopen(fd, "w+b") as f:
                yield f
                f.flush()
                if hasattr(os, "fchmod"):
                    os.fchmod(f.fileno(), mode)
            folder.replace(temporary, name)
        except BaseException:
            try:
                folder.unlink(temporary)
            except OSError:
                pass
            raise


def write_bytes(path: StrPath, data: bytes, mode: int = FILE_MODE, root: StrPath | None = None) -> None:
    with open_write(path, mode, root) as f:
        f.write(data)


def write_text(path: StrPath, text: str, encoding: str = "utf-8", mode: int = FILE_MODE, root: StrPath | None = None) -> None:
    write_bytes(path, text.encode(encoding), mode, root)


def write_json(path: StrPath, value: Any, mode: int = FILE_MODE, root: StrPath | None = None, indent: int | None = 2) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=indent), mode=mode, root=root)


def unlink(path: StrPath, missing_ok: bool = True, root: StrPath | None = None) -> None:
    """Remove a file, or the link in its place (never what it points at)."""
    try:
        with _parent(path, root) as (folder, name):
            folder.unlink(name)
    except FileNotFoundError:
        if not missing_ok:
            raise


# ---- copies, and libraries that need a path --------------------------------------------------------
def copy_out(path: StrPath, destination: StrPath, root: StrPath | None = None, limit: int = MAX_COPY) -> None:
    """Copy a workspace file to a place outside the workspace (which is trusted); one larger than
    ``limit`` is refused (``OSError`` EFBIG)."""
    with open_read(path, root) as src:
        if os.fstat(src.fileno()).st_size > limit:
            raise _too_large(path, limit)
        with open(destination, "wb") as dst:
            copied = 0
            while chunk := src.read(CHUNK):
                copied += len(chunk)
                if copied > limit:  # it grew meanwhile
                    raise _too_large(path, limit)
                dst.write(chunk)


def copy_in(source: StrPath, path: StrPath, mode: int = FILE_MODE, root: StrPath | None = None) -> None:
    """Copy a file from outside the workspace (trusted) to ``path``."""
    with open(source, "rb") as src, open_write(path, mode, root) as dst:
        shutil.copyfileobj(src, dst, CHUNK)


@contextmanager
def local_copy(path: StrPath, root: StrPath | None = None, limit: int = MAX_COPY) -> Iterator[Path]:
    """A private copy outside the workspace, same file name, for a library or program that needs a
    path (ffmpeg, FAISS, an SDK's upload); at most ``limit`` bytes. Gone when the block ends."""
    folder = tempfile.mkdtemp(prefix="gall-")
    try:
        copy = Path(folder) / Path(path).name
        copy_out(path, copy, root, limit)
        yield copy
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextmanager
def output_file(path: StrPath, mode: int = FILE_MODE, root: StrPath | None = None) -> Iterator[Path]:
    """A path outside the workspace, same file name, for a program that writes its result to one;
    moved to ``path`` when the block ends without an error. The folder of ``path`` must exist."""
    folder = tempfile.mkdtemp(prefix="gall-")
    try:
        result = Path(folder) / Path(path).name
        yield result
        copy_in(result, path, mode, root)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
