"""Links under ``data/`` are not followed: a mount flag set once at startup.

The sandbox can plant a symbolic link anywhere in a user's workspace (``data/<uid>``), and the bot
works there as root. ``safe_files`` keeps the bot's own code from following one; this is the second
layer, in one place and for every library as well: in production ``data/`` is a mount of its own
(the bind mount in docker-compose.yml), and the bot remounts it, inside its container only, with
``nosymfollow`` (Linux 5.10+), ``nodev`` and ``nosuid``. Opening a path that leads through a link
then fails with ELOOP. Links can still be made and used inside the sandbox, which has its own mount.

Nothing happens when ``data`` is an ordinary folder (a local run) or the system cannot do it; the
outcome is one log line, a warning when the container should have been able to.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_NOSYMFOLLOW, MS_NOATIME, MS_NODIRATIME, MS_BIND, MS_RELATIME = 32, 256, 1024, 2048, 4096, 1 << 21
_FLAGS = {  # what is already set on the mount is kept: a remount replaces all of them
    "ro": MS_RDONLY, "nosuid": MS_NOSUID, "nodev": MS_NODEV, "noexec": MS_NOEXEC,
    "noatime": MS_NOATIME, "nodiratime": MS_NODIRATIME, "relatime": MS_RELATIME,
}


def mount_options(path: str, mountinfo: str = "/proc/self/mountinfo") -> set[str] | None:
    """The options of the mount at exactly ``path``, or None when it is not a mount point."""
    options = None
    with open(mountinfo, encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.split(" ")
            if len(fields) > 5 and re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]) == path:
                options = set(fields[5].split(","))  # the last one is on top
    return options


def _remount(path: str, flags: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mount(b"none", os.fsencode(path), None, ctypes.c_ulong(flags), None) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), path)


def protect(data_dir: str = "data") -> bool:
    """Set the flags; True when links under ``data_dir`` are no longer followed. Never raises."""
    path = os.path.realpath(data_dir)
    try:
        options = mount_options(path) if sys.platform == "linux" else None
        if options is None:
            logger.info("Links in workspaces: %s is not a mount of its own, only the bot's own checks apply", data_dir)
            return False
        if "nosymfollow" not in options:
            kept = 0
            for name, flag in _FLAGS.items():
                kept |= flag if name in options else 0
            _remount(path, MS_REMOUNT | MS_BIND | kept | MS_NOSYMFOLLOW | MS_NODEV | MS_NOSUID)
            options = mount_options(path) or set()
    except Exception as e:  # noqa: BLE001 - the bot's own checks still apply
        logger.warning("Links in workspaces: could not protect %s (%s), only the bot's own checks apply", data_dir, e)
        return False
    if "nosymfollow" not in options:  # an older kernel ignores the flag
        logger.warning("Links in workspaces: this kernel cannot protect %s (Linux 5.10+), only the bot's own checks apply", data_dir)
        return False
    logger.info("Links in workspaces: not followed (%s is mounted nosymfollow)", data_dir)
    _report_own_links(Path(data_dir))
    return True


def _report_own_links(data_dir: Path) -> None:
    """A link the operator made on purpose (an MCP servers file, a certificate) stops working: say so."""
    for folder in (data_dir, data_dir / "tls"):
        try:
            links = [entry.name for entry in os.scandir(folder) if entry.is_symlink()]
        except OSError:
            continue
        for name in links:
            logger.warning("Links in workspaces: %s is a link and cannot be read any more; put the file itself there", folder / name)
