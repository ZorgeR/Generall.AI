"""The bot opens files only through ``app/safe_files.py``.

Everything under ``data/<uid>`` can be replaced by a link or a FIFO from inside the sandbox, so a
plain ``open(path)`` there reads or writes whatever the link names, as root. This test finds such
calls in the source. A call on a path the sandbox cannot touch (the bot's own temporary folder, a
file next to the code) carries a comment on one of its lines: ``# trusted path: <why>``.
"""
import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"

# Modules with their own link-safe code, or that never touch data/<uid>.
OWN_RULES = {
    "safe_files.py", "data_guard.py", "stats.py", "models.py", "main_bot.py",
    "agents/paths.py", "agents/system_tools.py", "bot/auth.py", "bot/mcp_store.py",
    "bot/oauth_web.py", "bot/widgets.py", "voice/__init__.py", "voice/voice_manager.py",
}
SKIPPED_FOLDERS = ("secure_container",)  # sessions.py has its own helpers; scripts/ run inside the sandbox

MARK = "# trusted path:"
HANDLES = {"f", "src", "dst", "out", "stream", "buffer", "buf", "handle", "handles"}  # names for open files

FUNCTIONS = {"open", "FSInputFile", "ZipFile", "copy", "copy2", "copyfile", "copytree", "move"}
MODULE_CALLS = {
    ("os", n) for n in ("open", "replace", "rename", "remove", "unlink", "listdir", "scandir", "walk", "makedirs", "mkdir", "chmod")
} | {
    ("shutil", n) for n in ("copy", "copy2", "copyfile", "copytree", "move", "rmtree", "make_archive")
} | {
    ("io", "open"), ("aiofiles", "open"), ("zipfile", "ZipFile"), ("tarfile", "open"), ("fitz", "open"),
    ("faiss", "read_index"), ("faiss", "write_index"), ("pd", "read_excel"), ("pd", "ExcelFile"), ("pd", "read_csv"),
}
METHODS = {
    "read_text", "write_text", "read_bytes", "write_bytes", "mkdir", "unlink", "rename", "rmdir", "touch", "iterdir", "rglob",
    "upload_file", "upload_fileobj", "from_file", "download_file", "download_fileobj",
}
OPENERS = {"Image", "PdfReader", "Document", "AudioSegment"}  # given a path they open it themselves


def modules():
    for path in sorted(APP.rglob("*.py")):
        name = path.relative_to(APP).as_posix()
        if name not in OWN_RULES and not name.startswith(SKIPPED_FOLDERS) and "__pycache__" not in name:
            yield name


def is_handle(node) -> bool:
    """An open file or bytes in memory, by the look of it."""
    if isinstance(node, ast.Name):
        return node.id in HANDLES
    return isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("BytesIO", "StringIO", "open_read")


def problem(node: ast.Call) -> str | None:
    func, first = node.func, node.args[0] if node.args else None
    if isinstance(func, ast.Name):
        if func.id in FUNCTIONS and not is_handle(first):
            return func.id
        return func.id if func.id in OPENERS and first is not None and not is_handle(first) else None
    if not isinstance(func, ast.Attribute):
        return None
    owner = func.value.id if isinstance(func.value, ast.Name) else getattr(func.value, "attr", "")
    if owner in ("safe_files", "self", "cls"):
        return None
    if (owner, func.attr) in MODULE_CALLS and not is_handle(first):
        return f"{owner}.{func.attr}"
    if owner == "Image" and func.attr == "open" and not is_handle(first):
        return "Image.open"
    if func.attr in METHODS and not is_handle(first):
        return f".{func.attr}"
    if func.attr == "download":  # aiogram's bot.download(file, destination=...)
        target = next((k.value for k in node.keywords if k.arg == "destination"), None)
        return ".download" if target is not None and not is_handle(target) else None
    if func.attr == "glob" and first is not None:
        return ".glob"
    if func.attr in ("save", "export") and first is not None and not is_handle(first):
        return f".{func.attr}"
    return None


@pytest.mark.parametrize("module", list(modules()))
def test_no_plain_file_access(module):
    source = (APP / module).read_text(encoding="utf-8")
    lines = source.splitlines()
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and (what := problem(node)):
            if not any(MARK in line for line in lines[node.lineno - 1: node.end_lineno]):
                found.append(f"app/{module}:{node.lineno} {what}: {lines[node.lineno - 1].strip()[:110]}")
    assert not found, "use safe_files, or say why the path is trusted:\n" + "\n".join(found)


def test_the_exempt_modules_exist():
    """A renamed module must not take its exemption along unnoticed."""
    assert [name for name in OWN_RULES if not (APP / name).is_file()] == []


def test_the_guard_finds_what_it_is_for():
    def found(code):
        return [problem(n) for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call) and problem(n)]

    assert found("open(p)") == ["open"] and found("Image.open(p)") == ["Image.open"] and found("img.save(p)") == [".save"]
    assert found("Path(p).write_text(x)") == [".write_text"] and found("FSInputFile(p)") == ["FSInputFile"]
    assert found("safe_files.read_text(p)") == found("Image.open(f)") == found("Image.open(io.BytesIO(b))") == []
    assert found("bot.download(x, destination=p)") == [".download"] and found("bot.download(x, destination=f)") == []
    assert found("safe_files.unlink(p)") == found("settings.save()") == []
