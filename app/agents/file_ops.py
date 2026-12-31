import asyncio
import contextlib
import logging
import os
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import List, Dict, Any
from urllib.parse import unquote, urlsplit

import boto3
from bs4 import BeautifulSoup
from dotenv import load_dotenv

import safe_fetch
import safe_files
from agents.document_tools import release_path, unique_path

load_dotenv()

logger = logging.getLogger(__name__)

# trafilatura is imported on first use (it is heavy and optional): _TRAFILATURA caches the
# module, or None when it is not installed. Tests set it to None to exercise the fallback.
_UNSET = object()
_TRAFILATURA = _UNSET
# Below this many characters trafilatura's "main content" is distrusted (a cookie wall, a
# teaser, an empty article shell) and the whole page text is returned instead.
MIN_EXTRACTED_CHARS = 200
MAX_READ_BYTES = 10 * 1024 * 1024  # read_file: the agent sees far less of it anyway (max_tool_result_chars)
SANDBOX_WRITABLE = 0o666  # a file the agent writes and then edits from the sandbox, where it is not the owner


def _trafilatura():
    global _TRAFILATURA
    if _TRAFILATURA is _UNSET:
        try:
            import trafilatura  # noqa: WPS433 - optional dependency

            _TRAFILATURA = trafilatura
        except Exception:  # noqa: BLE001 - missing or broken install: fall back to BeautifulSoup
            _TRAFILATURA = None
    return _TRAFILATURA


def soup_text(html: str) -> str:
    """The page's visible text, scripts and styles removed, blank lines dropped."""
    soup = BeautifulSoup(html, 'html.parser')
    for element in soup(["script", "style", "noscript"]):
        element.decompose()
    lines = (line.strip() for line in soup.get_text().splitlines())
    return '\n'.join(line for line in lines if line)


def extract_readable_text(html: str) -> str:
    """Main content via trafilatura (tables kept) when it finds enough, else the whole page text."""
    module = _trafilatura()
    if module is not None:
        try:
            extracted = module.extract(html, include_tables=True)
        except Exception:  # noqa: BLE001 - an extractor crash must not lose the page
            extracted = None
        if extracted and len(extracted.strip()) >= MIN_EXTRACTED_CHARS:
            return extracted.strip()
    return soup_text(html)


def _zip_entry(src, name: str) -> zipfile.ZipInfo:
    """What ``ZipFile.write(path, name)`` records about a file, taken from the open one."""
    st = os.fstat(src.fileno())
    modified = max(time.localtime(st.st_mtime)[:6], (1980, 1, 1, 0, 0, 0))  # ZIP knows no earlier time
    entry = zipfile.ZipInfo(os.path.normpath(name).lstrip("/"), modified)
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = (st.st_mode & 0xFFFF) << 16
    entry.file_size = st.st_size  # over 2 GB the entry must be started as ZIP64
    return entry


class FileOperations:
    def __init__(self, user_id: str, sender=None):
        """
        Args:
            user_id: chat id of the user as a string
            sender: bot.sender.ChatSender bound to the user's chat (used to send files)
        """
        self.user_id = user_id
        self.sender = sender
        self.base_path = Path("./data") / str(user_id)
        # Create base directory if it doesn't exist
        safe_files.ensure_dir(self.base_path)
        # Create downloads directory
        self.downloads_path = self.base_path / "downloads"
        safe_files.ensure_dir(self.downloads_path)
        # Initialize S3 client
        self.s3_client = self._init_s3_client()

    def _path(self, user_path: str, *, must_exist: bool = False, fallback_dirs=()) -> Path:
        """Resolve a model-supplied path inside the user's workspace or raise ValueError.

        Accepts workspace-relative paths, the sandbox spelling (/home/runner/workspace/...)
        and the host spelling (data/<uid>/...); ``..`` and absolute paths elsewhere are refused.
        """
        from agents.paths import resolve_under

        resolved = resolve_under(self.base_path, user_path, must_exist=must_exist, fallback_dirs=fallback_dirs)
        if resolved is None:
            what = "does not exist or is outside your workspace" if must_exist else "is outside your workspace"
            raise ValueError(f"Path '{user_path}' {what}")
        return resolved

    def _download_target(self, name: str) -> Path:
        """``downloads/<name>`` for a file the tool writes: the base name only, so a ``..`` or
        absolute name cannot leave the workspace, resolved like every path (a planted link that
        points outside is refused before anything is opened). Raises ValueError."""
        base = Path(str(name or "").replace("\\", "/")).name
        if base in ("", ".", ".."):
            raise ValueError(f"Invalid file name '{name}'")
        target = self._path(f"downloads/{base}")
        self._make_folder(target.parent)
        return target

    @staticmethod
    def _make_folder(folder: Path) -> None:
        """``folder`` (a resolved path) as a real folder. ``ensure_dir`` puts a folder in place of a
        file; a file of the user's is not ours to replace, so that is an error here."""
        for part in (folder, *folder.parents):
            if part.is_file():
                raise ValueError(f"'{part.name}' is a file, not a folder")
        safe_files.ensure_dir(folder)

    def _init_s3_client(self):
        """Initialize S3 client with environment variables"""
        try:
            s3_client = boto3.client(
                's3',
                endpoint_url=os.getenv('S3_HOST'),
                aws_access_key_id=os.getenv('S3_ACCESS_KEY'),
                aws_secret_access_key=os.getenv('S3_SECRET_KEY')
            )
            return s3_client
        except Exception as e:
            logger.warning("Failed to initialize the S3 client: %s", e)
            return None

    @property
    def tools_schema(self) -> List[Dict[str, Any]]:
        """Return the schema for all file operation tools"""
        return [
            {
                "name": "list_files",
                "description": "List files in the user's data directory. Returns total item count, current page, and total pages. Results are paginated at 200 items per page — use the page parameter to navigate.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Subdirectory path to list (default: root of user data directory)",
                        },
                        "page": {
                            "type": "integer",
                            "description": "Page number for pagination (default: 1, 200 items per page)",
                            "default": 1
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "create_file",
                "description": "Create a new text file with given content. Use \\n for line breaks in content.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Name of the file to create",
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write to the file. Use \\n for line breaks.",
                        },
                    },
                    "required": ["filename", "content"],
                },
            },
            {
                "name": "read_file",
                "description": "Read content from a text file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Name of the file to read",
                        },
                    },
                    "required": ["filename"],
                },
            },
            {
                "name": "create_directory",
                "description": "Create a new directory in the user's data space",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "dirname": {
                            "type": "string",
                            "description": "Name of the directory to create",
                        },
                    },
                    "required": ["dirname"],
                },
            },
            {
                "name": "delete_file",
                "description": "Delete a file from the user's data space",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Name of the file to delete",
                        },
                    },
                    "required": ["filename"],
                },
            },
            {
                "name": "download_file",
                "description": "Download a file from a URL and save it to the downloads directory",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "URL of the file to download",
                        },
                        "filename": {
                            "type": "string",
                            "description": "Name to save the file as (optional - will use URL filename if not provided)",
                        }
                    },
                    "required": ["url"],
                },
            },
            {
                "name": "download_webpage",
                "description": "Download a webpage and extract its readable text content (main article and tables; navigation and boilerplate removed). For pages that need JavaScript use browse_webpage.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "URL of the webpage to download",
                        },
                        "save_to_file": {
                            "type": "boolean",
                            "description": "Whether to save the content to a file (optional, defaults to False). The whole content will be saved to a file if this is True, and the preview will be returned in the response limited by max_chars parameter.",
                        },
                        "filename": {
                            "type": "string",
                            "description": "Name of the file to save content to (optional, only used if save_to_file is True)",
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "Maximum number of characters to return in the preview, defaults to 5000",
                            "default": 5000
                        }
                    },
                    "required": ["url"],
                },
            },
            {
                "name": "upload_to_s3",
                "description": "Upload a file to S3 storage using configured credentials",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to upload, relative to user's data directory",
                        },
                        "s3_path": {
                            "type": "string",
                            "description": "Path in S3 where to save the file (optional, will use aibot/files/ by default)",
                        }
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "create_zip_archive",
                "description": "Create a ZIP archive from one or multiple files",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "files": {
                            "type": "array",
                            "items": {
                                "type": "string"
                            },
                            "description": "List of file paths to include in the archive, relative to user's data directory",
                        },
                        "archive_name": {
                            "type": "string",
                            "description": "Name for the ZIP archive (optional, will generate automatically if not provided)",
                        }
                    },
                    "required": ["files"],
                },
            },
            {
                "name": "send_file_path_to_user_via_telegram",
                "description": "Send a file to a user via Telegram using filepath",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to send, relative to user's data directory. If you want to send file to user via telegram, use this tool with file path like this: data/user_id/folder_name/filename.jpg",
                        },
                        "caption": {
                            "type": "string",
                            "description": "Optional caption for the file, when you send it to user via telegram",
                            "default": "Here is your file"
                        }
                    },
                    "required": ["file_path"],
                },
            }
        ]

    async def execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> str:
        """Execute a tool by name with given arguments.

        Every file/network operation below is synchronous (and create_directory/delete_file
        are patched at startup to run a Docker container), so they are executed in a worker
        thread to keep the bot's event loop free for other users.
        """
        if tool_name == "list_files":
            return await asyncio.to_thread(
                self.list_directory,
                tool_args.get("path", "."),
                tool_args.get("page", 1)
            )
        elif tool_name == "create_file":
            return await asyncio.to_thread(self.create_text_file, tool_args["filename"], tool_args["content"])
        elif tool_name == "read_file":
            return await asyncio.to_thread(self.read_text_file, tool_args["filename"])
        elif tool_name == "create_directory":
            return await asyncio.to_thread(self.create_directory, tool_args["dirname"])
        elif tool_name == "delete_file":
            return await asyncio.to_thread(self.delete_file, tool_args["filename"])
        elif tool_name == "download_file":
            return await asyncio.to_thread(self.download_file, tool_args["url"], tool_args.get("filename"))
        elif tool_name == "download_webpage":
            return await asyncio.to_thread(
                self.download_webpage,
                tool_args["url"],
                tool_args.get("save_to_file", False),
                tool_args.get("filename"),
                tool_args.get("max_chars", 5000)
            )
        elif tool_name == "upload_to_s3":
            return await asyncio.to_thread(
                self.upload_to_s3,
                tool_args["file_path"],
                tool_args.get("s3_path")
            )
        elif tool_name == "create_zip_archive":
            return await asyncio.to_thread(
                self.create_zip_archive,
                tool_args["files"],
                tool_args.get("archive_name")
            )
        elif tool_name == "send_file_path_to_user_via_telegram":
            return await self.send_file_to_user(
                tool_args["file_path"],
                tool_args.get("caption")
            )
        else:
            return f"Unknown tool: {tool_name}"

    def list_directory(self, path: str = ".", page: int = 1) -> str:
        """List files in the user's data directory with pagination"""
        MAX_FILES = 200
        try:
            target = self._path(path, must_exist=True) if path != "." else self.base_path.resolve()

            all_items = []
            for name, kind, size in safe_files.list_folder(target):
                rel = str((target / name).relative_to(self.base_path.resolve()))
                all_items.append({"file": f"{rel} ({size} bytes)", "folder": f"{rel}/ ({size} items)"}.get(kind, f"{rel} (link)"))
            
            total = len(all_items)
            start = (page - 1) * MAX_FILES
            end = start + MAX_FILES
            page_items = all_items[start:end]
            total_pages = (total + MAX_FILES - 1) // MAX_FILES if total > 0 else 1
            
            result = f"Files found ({total} total"
            if total > MAX_FILES:
                result += f", page {page}/{total_pages}"
            result += f"): {page_items}"
            
            if page < total_pages:
                result += f"\n\nMore files available. Use page={page + 1} to see next page."
            
            return result
        except Exception as e:
            return f"Error listing directory: {str(e)}"

    def create_text_file(self, filename: str, content: str) -> str:
        """Create a text file with given content"""
        try:
            file_path = self._path(filename)
            # Ensure the parent directories exist
            self._make_folder(file_path.parent)
            
            # Replace literal \n with actual newlines and write
            content = content.replace('\\n', '\n')
            
            old = safe_files.stat(file_path) if safe_files.is_file(file_path) else None
            mode = SANDBOX_WRITABLE | (old.st_mode & 0o111 if old else 0)  # a script that was made executable stays so
            with safe_files.open_write(file_path, mode) as f:
                f.write(content.encode("utf-8"))
                if old and hasattr(os, "fchown"):  # and stays the sandbox user's, who can then still chmod it
                    with contextlib.suppress(PermissionError):  # a bot that is not root
                        os.fchown(f.fileno(), old.st_uid, old.st_gid)
            return f"File {filename} created successfully. Path: {file_path}. Content: {content}"
        except Exception as e:
            return f"Error creating file: {str(e)}"

    def read_text_file(self, filename: str) -> str:
        """Read content from a text file"""
        try:
            file_path = self._path(filename, must_exist=True, fallback_dirs=("downloads", "documents"))
            size = safe_files.stat(file_path).st_size
            if size > MAX_READ_BYTES:
                return (f"Error reading file: it is {size / 1024 / 1024:.1f} MB and read_file takes up to "
                        f"{MAX_READ_BYTES // 1024 // 1024} MB; read the part you need with run_command (head, tail, grep)")
            return safe_files.read_text(file_path, limit=MAX_READ_BYTES)
        except Exception as e:
            return f"Error reading file: {str(e)}"

    def create_directory(self, dirname: str) -> str:
        """Create a new directory in the user's data space"""
        try:
            self._make_folder(self._path(dirname))
            return f"Directory {dirname} created successfully"
        except Exception as e:
            return f"Error creating directory: {str(e)}"

    def delete_file(self, filename: str) -> str:
        """Delete a file from the user's data space"""
        try:
            safe_files.unlink(self.base_path / filename, missing_ok=False, root=self.base_path)
            return f"File {filename} deleted successfully"
        except FileNotFoundError:
            return f"File {filename} does not exist"
        except IsADirectoryError:
            return f"{filename} is not a file"
        except Exception as e:
            return f"Error deleting file: {str(e)}"

    def download_file(self, url: str, filename: str = None) -> str:
        """Download a file from a URL and save it to the downloads directory"""
        try:
            # Get the filename from the URL if not provided (its path: a query may hold a key)
            parts = urlsplit(url)
            shared_name = not filename and bool(parts.query)  # .../download?id=1 and ?id=2 are different files
            if not filename:
                filename = PurePosixPath(unquote(parts.path)).name

            if not Path(filename).name:
                return "Could not determine filename from URL"
            file_path = self._download_target(filename)  # no directories: everything lands in downloads/
            if shared_name:
                file_path = unique_path(file_path.parent, file_path.stem, file_path.suffix)

            # Download the file
            try:
                with safe_files.open_write(file_path) as out:
                    safe_fetch.fetch(url, out, max_bytes=safe_fetch.MAX_FILE_BYTES)
            finally:
                if shared_name:
                    release_path(file_path)

            rel_path = str(file_path.relative_to(self.base_path.resolve()))

            return f"File downloaded successfully to {rel_path}"
        except Exception as e:
            return f"Error downloading file: {str(e)}"

    def download_webpage(self, url: str, save_to_file: bool = False, filename: str = None, max_chars: int = 5000) -> str:
        """Download a webpage and extract its text content"""
        try:
            # Download the webpage
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            # Readable main content (trafilatura) with the plain page text as fallback
            text = extract_readable_text(safe_fetch.fetch_text(url, headers=headers))

            if save_to_file:
                if not filename:
                    # Create filename from URL
                    parsed_url = urlsplit(url)
                    filename = f"{parsed_url.netloc.replace('.', '_')}_{parsed_url.path.replace('/', '_')}.txt"
                    if len(filename) > 100:  # Truncate if too long
                        filename = filename[:100] + ".txt"
                
                file_path = self._download_target(filename)
                safe_files.write_text(file_path, text)

                rel_path = str(file_path.relative_to(self.base_path.resolve()))

                return f"Webpage content saved to {rel_path}\n\n. You can read full content of a file using it path. First {max_chars} characters of content for preview:\n{text[:max_chars]}..."
            
            # If not saving to file, also limit the returned text to max_chars
            if len(text) > max_chars:
                return f"{text[:max_chars]}..."
            return text

        except Exception as e:
            return f"Error downloading webpage: {str(e)}"

    def upload_to_s3(self, file_path: str, s3_path: str = None) -> str:
        """Upload a file to S3 storage"""
        try:
            if not self.s3_client:
                return "S3 client not initialized. Check your S3 credentials in environment variables."

            # Get the full local file path
            local_file_path = self._path(file_path, must_exist=True, fallback_dirs=("downloads",))
            
            if not safe_files.is_file(local_file_path):
                return f"{file_path} is not a file"

            # Get bucket name from env
            bucket_name = os.getenv('S3_BUCKET_NAME')
            if not bucket_name:
                return "S3_BUCKET_NAME environment variable not set"

            # Get S3 path
            if not s3_path:
                s3_path = os.getenv('S3_PATH_TO_STORE', '')
            
            # Combine S3 path with filename
            s3_key = f"{s3_path.rstrip('/')}/{local_file_path.name}"

            # Upload file
            with safe_files.open_read(local_file_path) as f:
                self.s3_client.upload_fileobj(f, bucket_name, s3_key)

            # Generate a pre-signed URL for temporary access
            url = self.s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': bucket_name, 'Key': s3_key},
                ExpiresIn=3600  # URL valid for 1 hour
            )

            return f"File uploaded successfully to S3\nBucket: {bucket_name}\nPath: {s3_key}\nTemporary access URL (valid for 1 hour): {url}"

        except Exception as e:
            return f"Error uploading file to S3: {str(e)}"

    def create_zip_archive(self, files: List[str], archive_name: str = None) -> str:
        """Create a ZIP archive from one or multiple files"""
        try:
            # Generate archive name if not provided
            if not archive_name:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                archive_name = f"archive_{timestamp}.zip"
            
            # Ensure archive has .zip extension
            if not archive_name.lower().endswith('.zip'):
                archive_name += '.zip'

            # Create archive in downloads directory (base name only, never outside the workspace)
            archive_path = self._download_target(archive_name)

            # Check if all files exist first
            files_to_zip = []
            for file_path in files:
                full_path = self._path(file_path, must_exist=True, fallback_dirs=("downloads",))
                if not safe_files.is_file(full_path):
                    return f"{file_path} is not a file"
                files_to_zip.append((full_path, file_path))  # Store both full path and relative path

            # Create ZIP archive
            with safe_files.open_write(archive_path) as out, zipfile.ZipFile(out, 'w') as zipf:
                for full_path, rel_path in files_to_zip:
                    # Add file to archive using relative path as name in archive
                    with safe_files.open_read(full_path) as src, zipf.open(_zip_entry(src, rel_path), 'w') as dst:
                        shutil.copyfileobj(src, dst, safe_files.CHUNK)

            # Get archive size
            archive_size = safe_files.stat(archive_path).st_size
            size_mb = archive_size / (1024 * 1024)  # Convert to MB

            # List files included in archive
            included_files = "\n".join([f"- {rel_path}" for _, rel_path in files_to_zip])

            archive_rel_path = str(archive_path.relative_to(self.base_path.resolve()))

            return f"""ZIP archive created successfully
Path: {archive_rel_path}
Size: {size_mb:.2f} MB
Files included:
{included_files}"""

        except Exception as e:
            return f"Error creating ZIP archive: {str(e)}"

    async def send_file_to_user(self, file_path: str, caption: str = "Here is your file") -> str:
        """Send a file to a user via Telegram"""
        try:

            try:
                full_path = str(self._path(file_path, must_exist=True, fallback_dirs=("downloads", "images", "videos", "documents")))
            except ValueError:
                return f"File {file_path} not found"

            if not safe_files.is_file(full_path):
                return f"Error: {file_path} is not a file"

            if self.sender is None:
                return "Error: no chat sender available in this context"
            # A GIF sent as a plain document becomes a Telegram animation (an MP4): when the user
            # asks for the file, they get the GIF itself.
            extra = {"keep_format": True} if Path(full_path).suffix.lower() == ".gif" else {}
            await self.sender.send_document(full_path, caption=caption or "Here is your file", **extra)

            return f"Successfully sent file {file_path} to chat ID {self.user_id}.\n"
            
        except Exception as e:
            return f"Error sending file: {str(e)}"
