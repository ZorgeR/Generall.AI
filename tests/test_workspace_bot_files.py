"""Links and FIFOs planted in ``data/<uid>`` at each place where the Telegram layer reads or writes
a file there (``safe_files``): nothing outside is read or written, nothing blocks, a write takes the
place of what was planted. Plus how a failed job is logged without quoting the user's file.
"""
import io
import json
import logging
import os
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.types import Audio, Document, File
from PIL import Image

import image_utils
import safe_files
from bot import media, rich, turn_actions
from bot.handlers import messages
from bot.profile import ProfileStore
from bot.sender import ChatSender
from bot.settings import DEFAULT_SETTINGS, UserSettings
from bot.topics import TopicStore
from reminders_store import RemindersStore

USER = "42"
SECRET = "another user's file"


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / USER).mkdir(parents=True)
    (tmp_path / "data" / "7").mkdir()
    stats = ModuleType("stats")
    stats.stats_tracker = SimpleNamespace(track_describe_used=lambda *a: None)
    monkeypatch.setitem(sys.modules, "stats", stats)
    return tmp_path


@pytest.fixture
def secret(workdir) -> Path:
    path = workdir / "data" / "7" / "secret.txt"
    path.write_text(SECRET)
    return path


def plant(planted: Path, what: str, secret: Path) -> Path:
    """A link to ``secret`` (``link``), a FIFO (``fifo``), or the file's folder as a link (``folder``)."""
    path = planted
    if what == "folder":
        path.parent.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(secret.parent, path.parent)
        path = secret.parent / path.name  # what the linked folder shows under the same name
    path.parent.mkdir(parents=True, exist_ok=True)
    if what == "fifo":
        os.mkfifo(path)
    else:
        os.symlink(secret, path)
    return planted


def is_plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and not path.parent.is_symlink()


PLANTED = pytest.mark.parametrize("what", ["link", "fifo"])
PLANTED_IN_A_FOLDER = pytest.mark.parametrize("what", ["link", "fifo", "folder"])


# ---- settings.json -----------------------------------------------------------------------
@PLANTED
def test_settings_planted(what, secret, caplog):
    secret.write_text('{"mode": {"type": "speed"}}')
    path = plant(Path("data", USER, "settings.json"), what, secret)
    settings = UserSettings(USER)
    assert settings.settings == DEFAULT_SETTINGS and "using the defaults" in caplog.text
    settings.set("mode", "intelligence", "type")
    assert is_plain(path) and UserSettings(USER).get("mode", "type") == "intelligence"
    assert secret.read_text() == '{"mode": {"type": "speed"}}'


@pytest.mark.parametrize("content", [b"{nope", b"[1, 2]", b"\xff\xfe", b"[" * 200_000, b'{"a": "' + b"x" * 1024 * 1024 + b'"}'])
def test_settings_broken_fall_back_to_the_defaults(content, caplog):
    Path("data", USER, "settings.json").write_bytes(content)
    assert UserSettings(USER).settings == DEFAULT_SETTINGS and "using the defaults" in caplog.text


def test_settings_save_is_atomic_and_makes_the_folder(monkeypatch):
    UserSettings("99").save()
    path = Path("data", "99", "settings.json")
    before = path.read_text()
    assert json.loads(before) == DEFAULT_SETTINGS and [p.name for p in path.parent.iterdir()] == ["settings.json"]
    settings = UserSettings("99")
    settings.settings["mode"] = object()  # cannot be written
    with pytest.raises(TypeError):
        settings.save()
    assert path.read_text() == before and [p.name for p in path.parent.iterdir()] == ["settings.json"]


# ---- reminders.json ------------------------------------------------------------------------
REMINDER = {"text": "call mom", "status": "pending", "type": "user"}


@PLANTED_IN_A_FOLDER
async def test_reminders_planted(what, secret):
    secret.write_text(json.dumps([{**REMINDER, "id": "theirs"}]))
    store = RemindersStore()
    path = plant(store.path(USER), what, secret)
    assert not store.exists(USER) and list(store.user_ids()) == [] and await store.load(USER) == []
    await store.add(USER, {**REMINDER, "id": "mine"})
    assert is_plain(path) and [r["id"] for r in await store.load(USER)] == ["mine"]
    assert json.loads(secret.read_text())[0]["id"] == "theirs" and list(store.user_ids()) == [USER]
    assert not list(path.parent.glob("*.broken-*"))  # nothing of ours was lost


async def test_a_user_folder_that_is_a_link_has_no_reminders(workdir):
    store = RemindersStore()
    await store.add("7", dict(REMINDER))
    os.symlink(workdir / "data" / "7", workdir / "data" / "8")
    assert list(store.user_ids()) == ["7"]


@pytest.mark.parametrize("content", [b'[{"id": "aaaaaaaa", "text": "half wri', b'{"reminders": []}', b"\xff\xff"])
async def test_an_unreadable_reminders_file_is_kept_before_it_is_replaced(content, caplog):
    store = RemindersStore()
    path = store.path(USER)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    for _ in range(3):  # the scheduler's scan, every 10 seconds
        assert await store.update(USER, lambda reminders: None) is None
    assert path.read_bytes() == content and len(list(path.parent.iterdir())) == 1
    assert caplog.text.count("Error reading reminders for 42") == 1  # said once, not every 10 seconds
    await store.add(USER, dict(REMINDER))
    (kept,) = path.parent.glob("reminders.json.broken-*")
    assert kept.read_bytes() == content and [r["text"] for r in await store.load(USER)] == ["call mom"]


async def test_a_reminders_file_that_is_too_large_is_never_written_over(monkeypatch):
    store = RemindersStore()
    await store.add(USER, dict(REMINDER))
    monkeypatch.setattr("reminders_store.MAX_FILE_BYTES", 10)
    before = store.path(USER).read_bytes()
    with pytest.raises(OSError):
        await store.add(USER, dict(REMINDER))
    assert await store.load(USER) == [] and store.path(USER).read_bytes() == before


async def test_junk_entries_do_not_break_the_scan():
    store = RemindersStore()
    store.path(USER).parent.mkdir(parents=True)
    store.path(USER).write_text(json.dumps([1, "x", None, {**REMINDER, "id": "ok"}]))
    assert [r["id"] for r in await store.load(USER)] == ["ok"]


# ---- turn records ----------------------------------------------------------------------------
def record(turn_id: str = "0123456789ab") -> turn_actions.TurnRecord:
    return turn_actions.TurnRecord(id=turn_id, prompt="p", response="r", created="")


@PLANTED_IN_A_FOLDER
async def test_turn_records_planted(what, secret):
    theirs = json.dumps({**record().to_dict(), "prompt": "theirs"})
    secret.write_text(theirs)
    folder = Path("data", USER, "turns")
    path = plant(folder / "0123456789ab.json", what, secret)
    if what != "folder":
        plant(folder / "0123456789ab.reasoning.txt", what, secret)
    assert turn_actions.load(USER, "0123456789ab") is None and turn_actions.load_reasoning(USER, "0123456789ab") is None
    await turn_actions.save(USER, record(), "why")
    assert is_plain(path) and turn_actions.load(USER, "0123456789ab").prompt == "p"
    assert turn_actions.load_reasoning(USER, "0123456789ab") == "why" and secret.read_text() == theirs


async def test_pruning_never_leaves_the_folder(workdir):
    theirs = workdir / "data" / "7" / "turns"
    theirs.mkdir()
    for i in range(3):
        (theirs / f"{i:012x}.json").write_text("{}")
    os.symlink(theirs, workdir / "data" / USER / "turns")
    assert turn_actions.prune(USER, keep=0) == 0 and len(list(theirs.iterdir())) == 3


# ---- profile.md, topics.json -------------------------------------------------------------------
def test_profile_and_topics_in_a_linked_user_folder(workdir, secret):
    os.symlink(secret.parent, workdir / "data" / "8")
    (secret.parent / "profile.md").write_text("## About\n- theirs\n")
    store, topics = ProfileStore(), TopicStore()
    assert store.text("8") == ""
    store.add("8", "About", "mine")
    assert topics.set("8", 5, "Travel") and topics.get("8", 5).name == "Travel"
    assert not (workdir / "data" / "8").is_symlink() and "mine" in store.text("8")
    assert (secret.parent / "profile.md").read_text() == "## About\n- theirs\n" and not (secret.parent / "topics.json").exists()


# ---- files sent to Telegram ----------------------------------------------------------------------
async def read(file) -> bytes:
    return b"".join([chunk async for chunk in file.read(None)])


class Sending:
    """A bot that reads each upload the way aiogram does, while the request is sent."""

    def __init__(self):
        self.sent: list[bytes] = []

    async def _take(self, source):
        self.sent.append(await read(source))
        return SimpleNamespace(message_id=1)

    async def send_document(self, *, document, **kw):
        return await self._take(document)

    async def send_photo(self, *, photo, **kw):
        return await self._take(photo)


async def test_a_sent_file_is_read_without_following_links(secret):
    path = Path("data", USER, "report.pdf")
    path.write_bytes(b"x" * (rich.UPLOAD_CHUNK + 5))
    bot = Sending()
    sender = ChatSender(bot, 42)
    await sender.send_document(path, filename="Report.pdf")
    assert bot.sent == [b"x" * (rich.UPLOAD_CHUNK + 5)]
    for what in ("link", "fifo"):
        path.unlink()
        plant(path, what, secret)
        with pytest.raises(safe_files.UnsafePath):
            await sender.send_document(path)
    assert len(bot.sent) == 1


async def test_a_picture_swapped_for_a_link_after_it_was_found_is_not_sent(secret, workdir, caplog):
    root = workdir / "data" / USER
    (root / "images").mkdir()
    (root / "images" / "a.jpg").write_bytes(b"picture")
    found = rich.extract_media("![A cat](images/a.jpg)", root)
    assert await read(found.items[0].input_media().media) == b"picture"
    (root / "images" / "a.jpg").unlink()
    os.symlink(secret, root / "images" / "a.jpg")
    bot = Sending()
    assert await ChatSender(bot, 42)._send_media_items(found.items) == [] and bot.sent == []
    assert "Could not send an inline photo" in caplog.text and "a.jpg" not in caplog.text


@PLANTED_IN_A_FOLDER
def test_a_planted_picture_is_not_embedded(what, secret, workdir):
    root = workdir / "data" / USER
    plant(root / "images" / "a.jpg", what, secret)
    found = rich.extract_media("Look: ![A cat](images/a.jpg)", root)
    assert found.items == [] and found.rich_text == "Look: A cat"


# ---- pictures ------------------------------------------------------------------------------------
def picture(path: Path, fmt: str = "JPEG", size=(40, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path, format=fmt)
    return path


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_pictures_are_written_in_place_of_a_link(fmt, secret):
    source = picture(Path("temp_photos", "up.img"), fmt)
    full, copy = (plant(Path("data", USER, "images", name), "link", secret) for name in ("i.jpg", "i_v.jpg"))
    media.prepare_downloaded_image_for_vision(str(source), str(full))
    assert media.save_vision_copy(str(full), str(copy), 20) == (20, 15)
    assert is_plain(full) and is_plain(copy) and image_utils.is_jpeg_image(full) and secret.read_text() == SECRET
    data, media_type, original, sent = media.image_for_vision(str(copy), 100)
    assert (data, media_type, original, sent) == (copy.read_bytes(), "image/jpeg", (20, 15), (20, 15))


@PLANTED
def test_a_planted_picture_is_not_read(what, secret):
    picture(secret)
    path = plant(Path("data", USER, "images", "i.jpg"), what, secret)
    for reader in (media.image_for_vision, media.encode_image, image_utils.is_jpeg_image,
                   lambda p: media.save_vision_copy(p, "data/42/images/o.jpg"), lambda p: image_utils.save_image_as_jpeg(p, "out.jpg")):
        with pytest.raises(safe_files.UnsafePath):
            reader(str(path))


# ---- documents -------------------------------------------------------------------------------------
def pdf_bytes() -> bytes:
    from pypdf import PdfWriter

    writer, buffer = PdfWriter(), io.BytesIO()
    writer.add_blank_page(100, 100)
    writer.write(buffer)
    return buffer.getvalue()


def docx_bytes(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                                        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>")
    return buffer.getvalue()


def test_documents_are_read_from_the_opened_file(workdir):
    import pandas as pd

    folder = workdir / "data" / USER
    (folder / "a.pdf").write_bytes(pdf_bytes())
    (folder / "a.docx").write_bytes(docx_bytes("quarterly"))
    (folder / "a.txt").write_bytes("caf\u00e9\r\nx".encode("latin-1"))
    with pd.ExcelWriter(folder / "a.xlsx") as writer:
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="One", index=False)
        pd.DataFrame({"y": [2]}).to_excel(writer, sheet_name="Two", index=False)
    assert media.pdf_page_count("data/42/a.pdf") == 1 and media.pdf_fits_as_block("data/42/a.pdf", 1)
    assert media.extract_document_text("data/42/a.pdf") == "--- page 1 --- (no extractable text)"
    assert "quarterly" in media.extract_document_text("data/42/a.docx")
    assert media.extract_document_text("data/42/a.txt") == "caf\u00e9\nx"
    sheets = media.extract_document_text("data/42/a.xlsx")
    assert "Sheet: One" in sheets and "Sheet: Two" in sheets and "y" in sheets


@PLANTED
@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.xlsx", "a.txt", "a.json"])
async def test_a_planted_document_is_not_read(what, name, secret):
    path = str(plant(Path("data", USER, "documents", name), what, secret))
    with pytest.raises(safe_files.UnsafePath):
        media.extract_document_text(path)
    try:
        answer = await media.describe_document("what is it?", path)  # no client is built: nothing was read
    except safe_files.UnsafePath:
        answer = "Error"
    assert answer.startswith("Error") and SECRET not in answer


# ---- uploads ------------------------------------------------------------------------------------------
class Uploads:
    """``bot.download`` into an open file, as the workspace uploads ask for it."""

    id = 777

    def __init__(self, data: bytes, fail: bool = False):
        self.data, self.fail = data, fail

    async def download(self, file, destination=None, **kw):
        destination.write(self.data)
        if self.fail:
            raise OSError("connection lost")


def upload(kind: str, name: str):
    base = {"file_id": "f", "file_unique_id": "u", "file_name": name}
    parts = {"audio": None, "document": None, kind: Audio(duration=5, **base) if kind == "audio" else Document(**base)}
    return SimpleNamespace(caption=None, reply_to_message=None, external_reply=None, quote=None, forward_origin=None,
                           from_user=None, message_id=5, message_thread_id=None, **parts)


@PLANTED_IN_A_FOLDER
@pytest.mark.parametrize("kind", ["audio", "document"])
async def test_an_upload_replaces_what_was_planted(kind, what, secret, monkeypatch):
    monkeypatch.setattr(messages, "with_reference", lambda prompt, message, bot_id: prompt)
    path = plant(Path("data", USER, "audio" if kind == "audio" else "documents", "notes.txt"), what, secret)
    prepare = messages.prepare_audio if kind == "audio" else messages.prepare_document
    prepared = await prepare(Uploads(b"my words"), upload(kind, "notes.txt"), USER)
    assert prepared.ok and is_plain(path) and path.read_bytes() == b"my words" and secret.read_text() == SECRET


async def test_a_failed_upload_leaves_the_earlier_file(monkeypatch):
    path = Path("data", USER, "documents", "notes.txt")
    path.parent.mkdir()
    path.write_text("earlier")
    with pytest.raises(OSError):
        await messages.prepare_document(Uploads(b"half", fail=True), upload("document", "notes.txt"), USER)
    assert path.read_text() == "earlier" and [p.name for p in path.parent.iterdir()] == ["notes.txt"]


async def test_aiogram_downloads_into_an_open_file_from_the_local_api_server(workdir, monkeypatch):
    """Local mode copies the server's file (an absolute path) in chunks into the handle it is given."""
    served = workdir / "server" / "file.bin"
    served.parent.mkdir()
    served.write_bytes(os.urandom(200_000))
    bot = Bot("1:x", session=AiohttpSession(api=TelegramAPIServer.from_base("http://localhost:8081", is_local=True)))

    async def get_file(file_id):
        return File(file_id=file_id, file_unique_id="u", file_path=str(served))

    object.__setattr__(bot, "get_file", get_file)
    with safe_files.open_write("data/42/file.bin") as f:
        await bot.download("f", destination=f)
    assert Path("data/42/file.bin").read_bytes() == served.read_bytes()


def test_user_dir_makes_real_folders(secret, workdir):
    os.symlink(secret.parent, workdir / "data" / USER / "images")
    assert media.user_dir(USER, "images") == Path("data", USER, "images")
    assert not Path("data", USER, "images").is_symlink() and secret.exists()


# ---- what the log says --------------------------------------------------------------------------------
async def test_a_failed_job_is_logged_without_the_exceptions_text(caplog):
    words = "Dear Anna, my salary is"

    async def prepare():
        raise ValueError(words)

    with caplog.at_level(logging.DEBUG):
        prepared = await messages._prepare_for_inbox(prepare, kind="document", label="document", error_text="x", echo=None, user_id=USER)
    assert not prepared.ok
    assert "Could not prepare a document for the running turn: ValueError" in caplog.text
    assert "in prepare" in caplog.text and words not in caplog.text  # where it happened, not what it said
