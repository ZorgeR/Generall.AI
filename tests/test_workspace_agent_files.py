"""Links and FIFOs planted in a workspace, at every place where the agent's tools touch files there.

``data/<uid>`` is the sandbox's workspace, so what lies in it may point anywhere. For each tool: what
a link names is neither read nor written nor changed, a FIFO does not block, and a link swapped in
after the path was resolved is refused by the open itself.
"""
import asyncio
import json
import os
import threading
import zipfile
from pathlib import Path

import faiss
import numpy as np
import pytest

import safe_files
from agents import content, document_tools, embeddings, file_ops, paths, transcript, web_tools
from agents.document_tools import DocumentTools
from agents.embeddings import ConversationEmbeddings
from agents.file_ops import FileOperations
from agents.vision_tools import VisionTools
from agents.web_tools import WebTools
from agents.widget_tools import WidgetTools
from bot import mcp_store

USER = "7"
SECRET = "someone else's words"


class Env:
    def __init__(self, root: Path):
        self.root = root
        self.base = root / "data" / USER
        self.outside = root / "data" / "8"
        self.secret = self.outside / "secret.txt"

    def untouched(self) -> bool:
        return sorted(p.name for p in self.outside.iterdir()) == ["secret.txt"] and self.secret.read_text() == SECRET

    def link(self, rel: str, target: Path | None = None) -> Path:
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target or self.secret)
        return path

    def fifo(self, rel: str) -> Path:
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(path)
        return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = Env(tmp_path)
    made.base.mkdir(parents=True)
    made.outside.mkdir()
    made.secret.write_text(SECRET)
    return made


class Sender:
    chat_id, thread_id = int(USER), None

    def __init__(self):
        self.sent = []

    async def send_document(self, path, **kw):
        self.sent.append((Path(path).name, kw))


class S3:
    def __init__(self):
        self.stored = {}

    def upload_fileobj(self, f, bucket, key):
        self.stored[bucket, key] = f.read()

    def generate_presigned_url(self, *a, **kw):
        return "https://s3.example/x"


# ---- file_ops --------------------------------------------------------------------------------------
def test_the_folders_of_a_turn_are_made_real(env):
    env.link("downloads", env.outside)
    FileOperations(USER)
    assert (env.base / "downloads").is_dir() and not (env.base / "downloads").is_symlink() and env.untouched()


def test_list_files_names_links_and_stays_out_of_them(env):
    ops = FileOperations(USER)
    (env.base / "a.txt").write_text("abc")
    (env.base / "sub").mkdir()
    (env.base / "sub" / "b.txt").write_text("b")
    env.link("theirs", env.outside)
    env.link("theirs.txt")
    env.fifo("pipe")
    assert ops.list_directory() == ("Files found (5 total): ['downloads/ (0 items)', 'sub/ (1 items)', 'theirs (link)', "
                                    "'theirs.txt (link)', 'a.txt (3 bytes)']")
    assert ops.list_directory("sub") == "Files found (1 total): ['sub/b.txt (1 bytes)']"
    assert ops.list_directory("theirs").startswith("Error") and ops.list_directory("a.txt").startswith("Error")
    with pytest.raises(OSError):
        safe_files.list_folder(env.base / "theirs")  # swapped in after the path was resolved


def test_read_file_links_fifos_and_size(env, monkeypatch):
    ops = FileOperations(USER)
    (env.base / "a.txt").write_text("mine\r\nand more", newline="")
    env.link("own", env.base / "a.txt")
    env.link("theirs")
    env.fifo("pipe")
    assert ops.read_text_file("a.txt") == ops.read_text_file("own") == "mine\nand more"  # a link of the user's own
    for name in ("theirs", "pipe", "downloads", "missing"):
        result = ops.read_text_file(name)
        assert result.startswith("Error reading file: ") and SECRET not in result
    with open(env.base / "big.log", "wb") as f:
        f.truncate(file_ops.MAX_READ_BYTES + 1)
    monkeypatch.setattr(file_ops.safe_files, "read_text", lambda *a, **kw: pytest.fail("read a huge file"))
    assert "it is 10.0 MB and read_file takes up to 10 MB" in ops.read_text_file("big.log")


def test_create_file_writes_real_files_and_keeps_what_is_in_the_way(env):
    ops = FileOperations(USER)
    assert ops.create_text_file("notes/deep/a.txt", "one\\ntwo").startswith("File notes/deep/a.txt created")
    made = env.base / "notes" / "deep" / "a.txt"
    assert made.read_bytes() == b"one\ntwo" and made.stat().st_mode & 0o777 == 0o666
    env.link("theirs")
    env.link("folder", env.outside)
    assert ops.create_text_file("theirs", "x").startswith("Error") and ops.create_text_file("folder/x.txt", "x").startswith("Error")
    assert ops.create_text_file("notes/deep/a.txt/b.txt", "x") == "Error creating file: 'a.txt' is a file, not a folder"
    assert made.read_bytes() == b"one\ntwo" and env.untouched()


def test_a_rewritten_script_stays_executable(env):
    ops = FileOperations(USER)
    ops.create_text_file("run.sh", "echo 1")
    script = env.base / "run.sh"
    assert script.stat().st_mode & 0o777 == 0o666
    script.chmod(0o755)
    ops.create_text_file("run.sh", "echo 2")
    assert script.read_text() == "echo 2" and script.stat().st_mode & 0o777 == 0o777


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() != 0, reason="only root can give files away")
def test_a_rewritten_file_stays_the_sandbox_users(env):
    ops = FileOperations(USER)
    script = env.base / "mine.sh"
    script.write_text("echo 1")
    os.chown(script, 1000, 1000)
    ops.create_text_file("mine.sh", "echo 2")
    assert script.read_text() == "echo 2" and (script.stat().st_uid, script.stat().st_gid) == (1000, 1000)


def test_create_directory_and_delete_file_without_the_sandbox(env):
    ops = FileOperations(USER)  # both run in the sandbox once tool_integrator has patched them
    (env.base / "a.txt").write_text("a")
    link = env.link("theirs")
    assert ops.create_directory("x/y") == "Directory x/y created successfully" and (env.base / "x" / "y").is_dir()
    assert ops.create_directory("a.txt").startswith("Error") and ops.create_directory("../8/new").startswith("Error")
    assert ops.delete_file("theirs") == "File theirs deleted successfully" and not link.is_symlink()
    assert ops.delete_file("a.txt").endswith("deleted successfully") and ops.delete_file("a.txt").endswith("does not exist")
    assert ops.delete_file("x") == "x is not a file" and ops.delete_file("../8/secret.txt").startswith("Error")
    assert env.untouched()


def test_zip_takes_regular_files_only(env):
    ops = FileOperations(USER)
    (env.base / "docs").mkdir()
    (env.base / "docs" / "a.txt").write_text("hello " * 1000)
    os.utime(env.base / "docs" / "a.txt", (0, 0))  # before 1980, which ZIP cannot name
    env.link("theirs")
    env.fifo("pipe")
    assert ops.create_zip_archive(["pipe"]) == "pipe is not a file"
    assert ops.create_zip_archive(["docs"]) == "docs is not a file"
    assert ops.create_zip_archive(["theirs"]).startswith("Error")
    assert list((env.base / "downloads").iterdir()) == []
    result = ops.create_zip_archive(["docs/a.txt"], "bundle")
    assert "Path: downloads/bundle.zip" in result and "- docs/a.txt" in result
    with zipfile.ZipFile(env.base / "downloads" / "bundle.zip") as made:
        assert made.testzip() is None and made.namelist() == ["docs/a.txt"]
        entry = made.getinfo("docs/a.txt")
        assert made.read(entry) == b"hello " * 1000 and entry.compress_size < 1000 and entry.date_time[0] == 1980


def test_s3_uploads_the_opened_file(env, monkeypatch):
    monkeypatch.setenv("S3_BUCKET_NAME", "bucket")
    ops = FileOperations(USER)
    ops.s3_client = S3()
    (env.base / "a.txt").write_text("mine")
    env.link("theirs")
    env.fifo("pipe")
    assert ops.upload_to_s3("a.txt", "shared/").startswith("File uploaded successfully")
    assert ops.s3_client.stored == {("bucket", "shared/a.txt"): b"mine"}
    assert ops.upload_to_s3("theirs").startswith("Error") and ops.upload_to_s3("pipe") == "pipe is not a file"
    assert len(ops.s3_client.stored) == 1


async def test_send_file_hands_over_regular_files_only(env):
    ops = FileOperations(USER, Sender())
    (env.base / "a.gif").write_bytes(b"GIF89a")
    env.link("theirs")
    env.fifo("pipe")
    assert (await ops.send_file_to_user("a.gif")).startswith("Successfully sent")
    assert await ops.send_file_to_user("theirs") == "File theirs not found"
    assert await ops.send_file_to_user("pipe") == "Error: pipe is not a file"
    assert [name for name, _ in ops.sender.sent] == ["a.gif"]


async def test_a_link_swapped_in_after_the_path_was_resolved(env, monkeypatch):
    """Whatever resolve_under said a moment ago, the open does not follow the link that is there now."""
    ops = FileOperations(USER, Sender())
    ops.s3_client = S3()
    monkeypatch.setenv("S3_BUCKET_NAME", "bucket")
    monkeypatch.setattr(file_ops.safe_fetch, "fetch", lambda url, out, **kw: out.write(b"fetched"))
    monkeypatch.setattr(file_ops.safe_fetch, "fetch_text", lambda url, **kw: "<p>page</p>")
    env.link("theirs.txt")
    env.link("folder", env.outside)
    monkeypatch.setattr(ops, "_path", lambda path, **kw: env.base / path)
    for name in ("theirs.txt", "folder/secret.txt"):
        assert SECRET not in ops.read_text_file(name)
        assert "not a file" in ops.create_zip_archive([name]) and "not a file" in ops.upload_to_s3(name)
        assert "not a file" in await ops.send_file_to_user(name)
    assert ops.s3_client.stored == {} and ops.sender.sent == []
    ops.create_text_file("theirs.txt", "x")  # the link itself is replaced
    ops.create_text_file("folder/secret.txt", "x")
    assert (env.base / "theirs.txt").read_text() == "x" and not (env.base / "theirs.txt").is_symlink() and env.untouched()
    for i, write in enumerate((lambda n: ops.download_file("https://x.example/f", n), lambda n: ops.create_zip_archive([], n),
                               lambda n: ops.download_webpage("https://x.example/f", True, n))):
        env.link(f"downloads/{i}.zip")
        write(f"{i}.zip")
        assert not (env.base / "downloads" / f"{i}.zip").is_symlink() and env.untouched()


# ---- downloads ---------------------------------------------------------------------------------------
def test_downloads_stay_off_private_addresses(env, monkeypatch):
    monkeypatch.setattr(mcp_store, "_resolve", lambda host, port: [host if host[0] in "1:" else "10.0.0.5"])
    ops = FileOperations(USER)
    for url in ("http://127.0.0.1:8081/file", "http://[::1]/file", "http://169.254.169.254/latest/meta-data", "https://intranet.example/file"):
        assert ops.download_file(url) == "Error downloading file: this address is on a private network, which the bot does not reach"
        assert ops.download_webpage(url, save_to_file=True).startswith("Error downloading webpage: this address is on a private network")
    assert "only http:// and https://" in ops.download_file("file:///etc/hostname")
    assert list((env.base / "downloads").iterdir()) == []  # not even the unfinished file


def test_download_file_name_and_limits(env, monkeypatch):
    seen = []

    def fetch(url, out, **kw):
        seen.append(kw)
        out.write(b"payload")

    monkeypatch.setattr(file_ops.safe_fetch, "fetch", fetch)
    ops = FileOperations(USER)
    assert ops.download_file("https://x.example/files/my%20report.pdf?token=abc/def#top") == "File downloaded successfully to downloads/my report.pdf"
    assert (env.base / "downloads" / "my report.pdf").read_bytes() == b"payload"
    assert ops.download_file("https://x.example/?file=a.txt") == "Could not determine filename from URL"
    assert seen == [{"max_bytes": file_ops.safe_fetch.MAX_FILE_BYTES}]

    def too_big(url, out, **kw):
        out.write(b"half")
        raise file_ops.safe_fetch.FetchRefused("it is larger than 200 MB")

    monkeypatch.setattr(file_ops.safe_fetch, "fetch", too_big)
    assert ops.download_file("https://x.example/my%20report.pdf") == "Error downloading file: it is larger than 200 MB"
    assert [p.name for p in (env.base / "downloads").iterdir()] == ["my report.pdf"]  # the earlier one is intact
    assert (env.base / "downloads" / "my report.pdf").read_bytes() == b"payload"


async def test_downloads_that_differ_only_in_the_query_do_not_replace_each_other(env, monkeypatch):
    """.../download?id=1 and ?id=2 are different files with one name, usually asked for in one message."""
    together = threading.Barrier(3)

    def fetch(url, out, **kw):
        if "id=" in url:
            together.wait(5)
        out.write(url.encode())

    monkeypatch.setattr(file_ops.safe_fetch, "fetch", fetch)
    ops = FileOperations(USER)
    urls = [f"https://x.example/get/file.zip?id={i}" for i in range(3)]
    answers = await asyncio.gather(*(ops.execute_tool("download_file", {"url": url}) for url in urls))
    names = [answer.rpartition("/")[2] for answer in answers]
    assert sorted(names) == ["file-2.zip", "file-3.zip", "file.zip"]
    assert [(env.base / "downloads" / name).read_text() for name in names] == urls
    for _ in range(2):  # the same address again, or a name the agent chose, still replaces the file
        assert ops.download_file("https://x.example/file.zip").endswith("downloads/file.zip")
        assert ops.download_file("https://x.example/get?v=1", "mine.zip").endswith("downloads/mine.zip")


# ---- pictures and documents for the model --------------------------------------------------------------
def test_materialize_never_follows_or_blocks(env, monkeypatch):
    env.link("images/theirs.jpg")
    env.fifo("images/pipe.jpg")
    env.fifo("documents/pipe.pdf")
    refs = [content.image_ref(env.base / "images" / "theirs.jpg"), content.image_ref(env.base / "images" / "pipe.jpg"),
            content.document_ref(env.base / "documents" / "pipe.pdf")]
    for base in (env.base, None):
        assert all("not found" in block["text"] for block in content.materialize(refs, base))
    monkeypatch.setattr(content, "resolve_under", lambda base, path, **kw: Path(path))  # swapped in since
    assert "not found" in content.materialize(refs[:1], env.base)[0]["text"]


async def test_vision_tools_take_regular_files_only(env):
    env.link("images/theirs.png")
    env.fifo("images/pipe.png")
    env.fifo("documents/pipe.pdf")
    tools = VisionTools(USER)
    for path in ("images/theirs.png", "images/pipe.png"):
        for tool in ("view_image", "describe_image"):
            assert (await tools.execute_tool(tool, {"path": path})).startswith(f"Error: '{path}' is not a file")
    assert (await tools.execute_tool("read_document", {"path": "documents/pipe.pdf"})).startswith("Error: 'documents/pipe.pdf' is not a file")


# ---- transcript -----------------------------------------------------------------------------------------
def stored(user: str = USER) -> transcript.Transcript:
    return transcript.Transcript(user_id=user, thread_id=None, messages=[{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("plant", ["link", "fifo", "linked folder"])
def test_a_planted_transcript_reads_as_absent_and_is_replaced(env, plant):
    store = transcript.TranscriptStore()
    env.secret.write_text(json.dumps({"messages": [{"role": "user", "content": SECRET}]}))
    before = env.secret.read_bytes()
    if plant == "link":
        env.link("transcripts/transcript.json")
    elif plant == "fifo":
        env.fifo("transcripts/transcript.json")
    else:
        (env.outside / "transcript.json").write_bytes(before)
        env.link("transcripts", env.outside)
    assert not store.exists(USER, None) and store.load(USER, None).messages == []
    store.save(stored())
    assert store.load(USER, None).messages == [{"role": "user", "content": "hi"}]
    assert env.secret.read_bytes() == before and all(p.read_bytes() == before for p in env.outside.iterdir())
    assert [p.name for p in store.path(USER, None).parent.iterdir()] == ["transcript.json"]  # no temporary file left


def test_a_broken_transcript_is_kept_aside(env, monkeypatch):
    store = transcript.TranscriptStore()
    store.save(stored())
    path = store.path(USER, None)
    broken = path.read_text()[:-20]
    path.write_text(broken)
    assert store.load(USER, None).messages == []
    store.save(stored())
    assert path.with_name("transcript.json.broken").read_text() == broken
    assert store.load(USER, None).messages == [{"role": "user", "content": "hi"}]

    def failing(*a, **kw):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(transcript.safe_files, "read_bytes", failing)
    with pytest.raises(OSError):  # not an empty transcript, which the turn would save over the real one
        store.load(USER, None)


def test_a_transcript_too_large_to_be_ours_is_not_read(env, monkeypatch):
    store = transcript.TranscriptStore()
    store.save(stored())
    monkeypatch.setattr(transcript, "MAX_TEXT_BYTES", 10)
    assert store.load(USER, None).messages == []


# ---- embeddings -------------------------------------------------------------------------------------------
def vectors(n: int, dimension: int = 4) -> np.ndarray:
    return np.random.default_rng(1).random((n, dimension), dtype=np.float32)


def test_the_index_is_read_without_faiss():
    for n in (0, 1, 5):
        index = faiss.IndexFlatIP(4)
        index.add(vectors(n))
        again = embeddings._index_from_bytes(faiss.serialize_index(index).tobytes())
        assert again.ntotal == n and again.d == 4 and again.metric_type == faiss.METRIC_INNER_PRODUCT
        assert n == 0 or np.array_equal(again.reconstruct_n(0, n), vectors(n))
    data = faiss.serialize_index(index).tobytes()
    l2 = faiss.IndexFlatL2(4)
    for bad in (b"", b"IxFI", data[:-3], data[:-4], faiss.serialize_index(l2).tobytes()):
        with pytest.raises(ValueError):
            embeddings._index_from_bytes(bad)
    claims = data[:37] + (1 << 38).to_bytes(8, "little") + data[45:]  # a header that asks for a terabyte
    assert embeddings._index_from_bytes(claims).ntotal == 5


@pytest.mark.parametrize("plant", ["link", "fifo"])
def test_embeddings_files_are_never_followed(env, plant, monkeypatch):
    monkeypatch.setattr(embeddings, "AUTO_REINDEX", False)
    embeddings.reset()
    for name in ("faiss_index.bin", "metadata.json"):
        (env.link if plant == "link" else env.fifo)(f"embeddings/{name}")
    emb = ConversationEmbeddings(USER, client=object(), dimension=4)
    emb._ensure_loaded()
    assert emb.index.ntotal == 0 and emb.items == [] and not emb.stale
    emb.clear()
    assert env.untouched() and not emb.index_path.is_symlink() and json.loads(emb.metadata_path.read_text())["items"] == []
    assert sorted(p.name for p in emb.embeddings_dir.iterdir()) == ["faiss_index.bin", "metadata.json"]


# ---- pages, documents, widgets ------------------------------------------------------------------------------
def test_a_screenshot_that_is_a_link_was_not_saved(env):
    env.link("downloads/shot.png")
    (env.base / "downloads" / "real.png").write_bytes(b"png")
    tools = WebTools(USER)
    assert "not saved" in tools._format({"text": "x"}, "downloads/shot.png", 100)
    assert "Screenshot: downloads/real.png" in tools._format({"text": "x"}, "downloads/real.png", 100)


def test_documents_are_written_as_new_files(env, monkeypatch):
    env.link("documents/report.md")
    env.link("documents/report-2.md", env.root / "nowhere")
    tools = DocumentTools(USER)
    assert tools.create_document("md", "report", "text").startswith("Document saved to documents/report-3.md")
    (env.base / "documents").rename(env.base / "old")
    env.link("documents", env.outside)
    assert tools.create_document("html", "page", "text").startswith("Document saved to documents/page.html")
    assert not (env.base / "documents").is_symlink() and env.untouched()

    class Renderer:
        def run_script(self, user_id, name, args, **kw):  # what a container could leave as its output
            (env.base / args[args.index("--output") + 1]).symlink_to(env.secret)
            return '{"output": "x", "bytes": 1, "error": null}'

    monkeypatch.setattr(web_tools, "_container_manager", Renderer())
    assert tools.create_document("docx", "letter", "text") == "Error: the docx renderer produced no file"
    assert [p.name for p in (env.base / "documents").iterdir() if p.name.startswith(".render_")] == []
    assert document_tools._reserved == set() and env.untouched()


def test_widget_html_is_read_and_saved_link_safe(env, monkeypatch):
    tools = WidgetTools(USER, Sender())
    env.fifo("pipe.html")
    env.link("theirs.html")
    assert tools._read_html_file("pipe.html") == (None, "Error: html_file is not a regular file: pipe.html")
    assert tools._read_html_file("theirs.html")[0] is None
    env.link("widgets", env.outside)
    saved = tools._save_html("My card", "<p>x</p>")
    assert saved.startswith("widgets/my-card-") and (env.base / saved).read_text() == "<p>x</p>"
    assert tools._read_html_file(saved) == ("<p>x</p>", None)
    monkeypatch.setattr("bot.widgets.MAX_HTML_BYTES", 3)
    assert "over 3 bytes" in tools._read_html_file(saved)[1]
    assert not (env.base / "widgets").is_symlink() and env.untouched()
