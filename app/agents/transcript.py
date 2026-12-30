"""One real Messages API transcript per chat (or forum topic), replayed as is.

This replaces the summaries + dialog-history + reasoning-context triad that used
to be rebuilt into a fake conversation every turn. The file holds the exact API
blocks of every turn (``text``, ``tool_use``, ``tool_result``, ``thinking`` with
its signature), so the next turn sees what tools returned and what the model
thought, and the request prefix stays byte-stable for prompt caching.

Append-only. A thinking block is bound to the conversation that produced it: the
API rejects (or, with the drop policy, drops) a block whose system prompt, tools
or earlier messages changed since. So every turn stores exactly what was sent,
the per-turn ``<context>`` block included, and the stored history is never
edited in place, with two deliberate exceptions, both of which strip every
thinking block (``strip_thinking``) because the old blocks no longer match:

* a compaction boundary (``prune``): only when the estimated size exceeds
  ``max_context_tokens`` or the transcript holds more than ``MAX_TRANSCRIPT_IMAGES``
  pictures (browser screenshots pile up fast), tool results older than the last
  ``keep_tool_results_turns`` user turns are cleared to a short marker (a browser
  result keeps its ``browser_state``), image and document blocks of those turns become
  a marker naming how to get the file back (``clear_old_media``), the oldest pictures
  beyond ``IMAGE_PRUNE_TARGET`` follow (``clear_images_down_to``) and, if
  still above the target, the oldest half is summarized by the caller-supplied
  ``summarize`` coroutine into one user message, until the transcript is below
  ``PRUNE_TARGET_RATIO`` of the budget (so the next boundary is many turns away);
* a prefix change (``prefix_fingerprint``): the model, the system prompt or the
  tool definitions differ from the ones the transcript was built with (a settings
  change or a deploy).

Tool results are capped at ``max_tool_result_chars`` when the tool returns
(``cap_text`` in the agent loop), before the model sees them.

Files: ``data/<uid>/transcripts/[topic_<thread>_]transcript.json`` written
atomically (``safe_files``). Per-user turns never overlap (per-user queue), so no
lock is needed here. A file that is not a transcript any more is copied to
``<name>.broken`` before the next turn writes a fresh one over it.
"""
from __future__ import annotations

import copy
import errno
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

import content_log
import safe_files
from agents.content import estimate_block_tokens, is_media_block
from agents.paths import MAX_TEXT_BYTES

logger = logging.getLogger(__name__)

TRANSCRIPT_VERSION = 1
CLEARED_MARKER = "[tool result cleared to save context; call the tool again if you need it]"
# A finished background task's result as live turns delivered it before the results moved into
# get_task_result's tool results (transcripts written then still hold them): one text block
# '<task_notification id="t3" tool="..." status="..." elapsed="...">\n<result>…</result>\n</task_notification>'.
TASK_NOTIFICATION_OPEN = "<task_notification"
IMAGE_CLEARED_MARKER = (
    "[image removed from the context to save space; it is still in the workspace: "
    "use view_image with the path named in the message]"
)
DOCUMENT_CLEARED_MARKER = (
    "[document '{title}' removed from the context to save space; it is still in the workspace: "
    "use read_document with its path]"
)
SCREENSHOT_CLEARED_MARKER = (
    "[browser screenshot removed from the context to save space; take a new screenshot if you need to see the page]"
)
# More pictures than this in a transcript (photos, view_image results, browser screenshots, top
# level and inside tool results) is a compaction boundary too: each one costs ~1600 tokens and
# the API caps the images of one request. Old turns lose theirs first; if the kept turns alone
# still hold more, older ones among them follow, the newest turn never.
MAX_TRANSCRIPT_IMAGES = 40
# A compaction leaves at most this many pictures (oldest cleared first, the newest turn never),
# well under the cap: clearing to just under it made the next browsing turn cross it again, and
# every crossing is a full cache miss that strips every thinking block.
IMAGE_PRUNE_TARGET = MAX_TRANSCRIPT_IMAGES // 2
SUMMARY_TAG = "earlier_conversation_summary"
CONTEXT_OPEN = "<context>\n"  # the per-turn context block stored first in each user turn
MEMORY_BULLET = "• "  # one memory line (summary or semantic hit) inside a context block
CHARS_PER_TOKEN = 3.2  # conservative for the Sonnet 5.x tokenizer and non-Latin scripts
PRUNE_TARGET_RATIO = 0.7  # a compaction brings the transcript down to this share of the budget
THINKING_TYPES = ("thinking", "redacted_thinking")


@dataclass
class Transcript:
    user_id: str
    thread_id: int | None = None
    messages: list[dict] = field(default_factory=list)
    created: str = ""
    updated: str = ""
    model: str = ""
    seeded_from: str | None = None
    fingerprint: str = ""  # prefix_fingerprint of the model/system/tools the stored blocks were made with

    def to_json(self) -> dict:
        return {
            "version": TRANSCRIPT_VERSION,
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "created": self.created,
            "updated": self.updated,
            "model": self.model,
            "seeded_from": self.seeded_from,
            "fingerprint": self.fingerprint,
            "messages": self.messages,
        }

    @classmethod
    def from_json(cls, data: dict, user_id: str, thread_id: int | None) -> "Transcript":
        messages = data.get("messages")
        return cls(
            user_id=user_id,
            thread_id=thread_id,
            messages=messages if isinstance(messages, list) else [],
            created=data.get("created", ""),
            updated=data.get("updated", ""),
            model=data.get("model", ""),
            seeded_from=data.get("seeded_from"),
            fingerprint=data.get("fingerprint") or "",
        )


# ---- message helpers ---------------------------------------------------------
def is_tool_result_message(message: dict) -> bool:
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, list)
        and bool(content)
        and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    )


def answers_tool_call(message: dict) -> bool:
    """A user message that carries tool results: its content starts with a tool_result block. In a
    live turn the user's messages and task notifications ride behind them (bot/inbox.py), so
    unlike ``is_tool_result_message`` the rest of the content may be text, images or documents."""
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, list)
        and bool(content)
        and isinstance(content[0], dict)
        and content[0].get("type") == "tool_result"
    )


def is_user_turn(message: dict) -> bool:
    """A real user message (the start of a turn), as opposed to one that carries tool results
    (with or without what a live turn injected behind them)."""
    return message.get("role") == "user" and not answers_tool_call(message)


def is_context_block(block) -> bool:
    """The per-turn ``<context>`` block (time and memory) stored at the start of a user turn."""
    return isinstance(block, dict) and block.get("type") == "text" and str(block.get("text", "")).startswith(CONTEXT_OPEN)


def message_text(message: dict) -> str:
    """The message's own text: text blocks without the per-turn context block."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text" and not is_context_block(b)
        )
    return ""


def shown_memory_lines(messages: list[dict]) -> set[str]:
    """Memory lines already shown in this transcript's context blocks. A new turn repeats
    none of them: the earlier context blocks stay in the history, so the model still has
    them, and the transcript does not grow by the same summaries every turn."""
    shown: set[str] = set()
    for m in messages:
        content = m.get("content")
        if m.get("role") != "user" or not isinstance(content, list):
            continue
        for block in content:
            if is_context_block(block):
                shown.update(line for line in block["text"].splitlines() if line.startswith(MEMORY_BULLET))
    return shown


def strip_thinking(messages: list[dict]) -> int:
    """Remove every thinking / redacted_thinking block in place (for a history that was
    edited, where they would no longer match). An assistant message left empty is
    dropped. Returns the number of blocks removed."""
    removed = 0
    kept: list[dict] = []
    for m in messages:
        content = m.get("content")
        if m.get("role") == "assistant" and isinstance(content, list):
            rest = [b for b in content if not (isinstance(b, dict) and b.get("type") in THINKING_TYPES)]
            removed += len(content) - len(rest)
            if not rest:
                continue
            if len(rest) != len(content):
                m = {**m, "content": rest}
        kept.append(m)
    messages[:] = kept
    return removed


def prefix_fingerprint(model: str, system: str, tools: list[dict]) -> str:
    """Hash of what a thinking block is bound to besides the messages: the model, the
    system prompt and the tool definitions (as a name-sorted set)."""
    ordered = sorted(tools or [], key=lambda t: str(t.get("name", "")))
    payload = json.dumps({"model": model, "system": system, "tools": ordered}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def text_only_view(messages: list[dict]) -> list[dict]:
    """User/assistant text turns only (for models or paths that cannot take tool blocks). The bot's
    ``system`` notices are left out: without the tool results around them they would sit where the
    API refuses a system message (after an assistant message)."""
    out: list[dict] = []
    for m in messages:
        if m.get("role") not in ("user", "assistant") or is_tool_result_message(m):
            continue
        text = message_text(m).strip()
        if not text:
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + text}
        else:
            out.append({"role": m["role"], "content": text})
    if out and out[0]["role"] != "user":
        out = out[1:]
    return out


def estimate_tokens(messages: list[dict]) -> int:
    """Rough size of the transcript in tokens. Image and document blocks count by kind
    (agents.content), never by their base64 text, which would overstate a photo 40-fold."""
    total = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            total += sum(estimate_block_tokens(b) for b in content) + 4
        else:
            total += int(len(json.dumps(m, ensure_ascii=False, default=str)) / CHARS_PER_TOKEN)
    return total


def sanitize_turn(messages: list[dict], final_text: str) -> list[dict]:
    """Make one turn's messages safe to store: no empty text blocks or empty messages, no
    tool_use block without its tool_result (budget exhausted mid-batch), a leading user
    message, and the final answer as the last assistant message."""
    cleaned: list[dict] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = [b for b in content if not (isinstance(b, dict) and b.get("type") == "text" and not (b.get("text") or "").strip())]
            if not content:
                continue
            m = {**m, "content": content}
        elif isinstance(content, str):
            if not content.strip():
                continue
        else:
            continue
        cleaned.append(m)
    answered = {b.get("tool_use_id") for m in cleaned if isinstance(m.get("content"), list)
                for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
    out: list[dict] = []
    for m in cleaned:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            content = [b for b in m["content"] if not (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in answered)]
            if not content:
                continue
            m = {**m, "content": content}
        out.append(m)
    while out and out[0].get("role") != "user":
        out.pop(0)
    final = (final_text or "").strip()
    last_text = message_text(out[-1]).strip() if out and out[-1].get("role") == "assistant" else None
    if not out or out[-1].get("role") != "assistant" or (final and last_text != final):
        out.append({"role": "assistant", "content": [{"type": "text", "text": final or "(no answer)"}]})
    return out


def strip_private_keys(messages: list[dict]) -> list[dict]:
    """Copy without the keys the API must not see (``_ephemeral`` markers and the like)."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


# ---- size control ------------------------------------------------------------
def cap_text(text: str, max_chars: int | None) -> str:
    """A tool result cut to ``max_chars`` (with a note), applied before the model sees it."""
    if not max_chars or len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n…[truncated {len(text) - max_chars} characters]"


def _cleared_result_content(block: dict) -> str | list[dict]:
    """What a cleared tool result holds: the marker, plus the result's ``browser_state`` blocks.

    A browser toolset result must keep its ``browser_state``: a tab member (new_tab, list_tabs,
    switch_tab, close_tab) answers with exactly one such block and nothing else, which the API
    requires, so a result made of state blocks only stays as it is (there is nothing to clear);
    any other member's result becomes ``[marker, state]``."""
    content = block.get("content")
    states = [b for b in content if isinstance(b, dict) and b.get("type") == "browser_state"] if isinstance(content, list) else []
    if not states:
        return CLEARED_MARKER
    if len(states) == len(content):
        return content
    return [{"type": "text", "text": CLEARED_MARKER}, *states]


def _cleared_notification(text: str) -> str:
    """A ``<task_notification>`` block with its result cleared: the opening tag (id, tool, status)
    stays, so the model still knows which task it was."""
    head = text.lstrip().split("\n", 1)[0]
    return f"{head}\n{CLEARED_MARKER}\n</task_notification>"


def _clear_notifications(content: list) -> int:
    """Clear the ``<task_notification>`` text blocks of one user message in place; how many changed."""
    cleared = 0
    for i, block in enumerate(content):
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = str(block.get("text") or "")
        if not text.lstrip().startswith(TASK_NOTIFICATION_OPEN):
            continue
        new_text = _cleared_notification(text)
        if new_text != text:
            content[i] = {**block, "text": new_text}
            cleared += 1
    return cleared


def clear_old_tool_results(messages: list[dict], keep_turns: int) -> int:
    """Replace tool results older than the last ``keep_turns`` user turns with a marker (a browser
    result keeps its ``browser_state`` blocks and its ``is_error`` flag, so it stays a valid toolset
    result: see ``_cleared_result_content``). A finished background task's result delivered the old
    way is a tool result too: its ``<task_notification>`` text block (behind tool results, or in a
    "background task finished" turn) keeps only its opening tag (``_cleared_notification``); its
    pictures are left to ``clear_old_media``. Today's results come back as get_task_result's tool
    results, and its notices are short system messages, which stay."""
    turn_starts = [i for i, m in enumerate(messages) if is_user_turn(m)]
    if len(turn_starts) <= keep_turns:
        return 0
    cutoff = turn_starts[-keep_turns] if keep_turns > 0 else len(messages)
    cleared = 0
    for m in messages[:cutoff]:
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        cleared += _clear_notifications(m["content"])
        if not answers_tool_call(m):
            continue
        for block in m["content"]:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue  # what a live turn injected behind the results (notifications: above; media: clear_old_media)
            cleared_content = _cleared_result_content(block)
            if block.get("content") != cleared_content:
                block["content"] = cleared_content
                if not block.get("toolset_name"):  # a failed tab member without is_error would lack its state
                    block.pop("is_error", None)
                cleared += 1
    return cleared


def _media_cleared_block(block: dict, screenshot: bool = False) -> dict:
    if block.get("type") == "document":
        return {"type": "text", "text": DOCUMENT_CLEARED_MARKER.format(title=block.get("title") or "document")}
    return {"type": "text", "text": SCREENSHOT_CLEARED_MARKER if screenshot else IMAGE_CLEARED_MARKER}


def count_images(messages: list[dict]) -> int:
    """Image blocks in the transcript: user message content and inside tool_result content lists."""
    total = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "image":
                total += 1
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                total += sum(1 for part in block["content"] if isinstance(part, dict) and part.get("type") == "image")
    return total


def clear_old_media(messages: list[dict], keep_turns: int) -> int:
    """Replace image / document blocks in user messages older than the last ``keep_turns`` user
    turns (tool results included) with a text marker that names how to get the file back
    (``view_image`` / ``read_document``). A photo costs ~1600 tokens for as long as it stays in
    the transcript; the file itself stays in the workspace. Never touches the last ``keep_turns``
    turns. Returns the number of blocks replaced."""
    turn_starts = [i for i, m in enumerate(messages) if is_user_turn(m)]
    if len(turn_starts) <= keep_turns:
        return 0
    cutoff = turn_starts[-keep_turns] if keep_turns > 0 else len(messages)
    cleared = 0
    for m in messages[:cutoff]:
        content = m.get("content")
        if m.get("role") != "user" or not isinstance(content, list):
            continue
        for i, block in enumerate(content):
            if is_media_block(block):
                content[i] = _media_cleared_block(block)
                cleared += 1
            elif isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                inner = block["content"]
                screenshot = bool(block.get("toolset_name"))  # a browser result: no file to reopen
                for j, part in enumerate(inner):
                    if is_media_block(part):
                        inner[j] = _media_cleared_block(part, screenshot)
                        cleared += 1
    return cleared


def clear_images_down_to(messages: list[dict], target: int) -> int:
    """Replace the oldest image blocks (top level and inside tool results) with their marker until
    at most ``target`` remain; the newest user turn keeps all of its own. Returns the number replaced."""
    excess = count_images(messages) - target
    turn_starts = [i for i, m in enumerate(messages) if is_user_turn(m)]
    if excess <= 0 or not turn_starts:
        return 0
    cleared = 0
    for m in messages[:turn_starts[-1]]:
        content = m.get("content")
        if m.get("role") != "user" or not isinstance(content, list):
            continue
        for i, block in enumerate(content):
            if cleared >= excess:
                return cleared
            if isinstance(block, dict) and block.get("type") == "image":
                content[i] = _media_cleared_block(block)
                cleared += 1
            elif isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                inner = block["content"]
                screenshot = bool(block.get("toolset_name"))  # a browser result: no file to reopen
                for j, part in enumerate(inner):
                    if cleared >= excess:
                        return cleared
                    if isinstance(part, dict) and part.get("type") == "image":
                        inner[j] = _media_cleared_block(part, screenshot)
                        cleared += 1
    return cleared


def split_for_summary(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Oldest part (to summarize) and the rest, cut at a user-turn boundary near the middle."""
    turn_starts = [i for i, m in enumerate(messages) if is_user_turn(m)]
    if len(turn_starts) < 3:
        return [], messages
    mid = turn_starts[len(turn_starts) // 2]
    if mid <= 0:
        return [], messages
    return messages[:mid], messages[mid:]


def summary_message(summary: str) -> dict:
    return {
        "role": "user",
        "content": [{"type": "text", "text": f"<{SUMMARY_TAG}>\n{summary.strip()}\n</{SUMMARY_TAG}>"}],
    }


async def prune(
    messages: list[dict],
    *,
    max_context_tokens: int,
    keep_tool_results_turns: int,
    summarize: Callable[[list[dict]], Awaitable[str]] | None = None,
) -> dict:
    """Compaction boundary, in place. Below ``max_context_tokens`` and with at most
    ``MAX_TRANSCRIPT_IMAGES`` pictures nothing changes (the history stays append-only).
    Otherwise: clear old tool results and old media; then, while more than
    ``IMAGE_PRUNE_TARGET`` pictures are left, the oldest of the more recent turns' pictures too
    (never the newest turn's), so the next boundary is several turns away; then, when the size
    was above ``max_context_tokens`` and is still above the target, summarize the oldest
    half until under ``PRUNE_TARGET_RATIO`` of the budget (a boundary set off by the
    pictures alone summarizes nothing). If anything was edited, strip every thinking block.
    Returns counters for logging."""
    stats = {"cleared": 0, "cleared_media": 0, "summarized": 0, "thinking_stripped": 0}
    over_budget = estimate_tokens(messages) > max_context_tokens
    if not over_budget and count_images(messages) <= MAX_TRANSCRIPT_IMAGES:
        return stats
    target = int(max_context_tokens * PRUNE_TARGET_RATIO)
    stats["cleared"] = clear_old_tool_results(messages, keep_tool_results_turns)
    stats["cleared_media"] = clear_old_media(messages, keep_tool_results_turns)
    # the boundary is paid for already (cache miss, thinking stripped): leave room for many turns
    stats["cleared_media"] += clear_images_down_to(messages, IMAGE_PRUNE_TARGET)
    if over_budget and estimate_tokens(messages) > target and summarize is not None:
        for _ in range(4):  # a few rounds at most; each halves the transcript
            old, rest = split_for_summary(messages)
            if not old:
                break
            try:
                summary = await summarize(old)
            except Exception as e:  # noqa: BLE001 - keep the transcript rather than lose it
                logger.error("Transcript summarization failed, keeping full history: %s", content_log.error(e))
                break
            messages[:] = [summary_message(summary)] + rest
            stats["summarized"] += len(old)
            if estimate_tokens(messages) <= target:
                break
    if stats["cleared"] or stats["cleared_media"] or stats["summarized"]:
        stats["thinking_stripped"] = strip_thinking(messages)
    return stats


# ---- store -------------------------------------------------------------------
class TranscriptStore:
    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)

    def path(self, user_id: str, thread_id: int | None) -> Path:
        name = f"topic_{thread_id}_transcript.json" if thread_id else "transcript.json"
        return self.base_dir / str(user_id) / "transcripts" / name

    def exists(self, user_id: str, thread_id: int | None) -> bool:
        return safe_files.is_file(self.path(user_id, thread_id))

    def load(self, user_id: str, thread_id: int | None) -> Transcript:
        """The stored transcript, or an empty one. A read error (disk, too many open files) is
        raised: carrying on would replace the whole history with this turn."""
        path = self.path(user_id, thread_id)
        fresh = Transcript(user_id=str(user_id), thread_id=thread_id)
        try:
            raw = safe_files.read_bytes(path, limit=MAX_TEXT_BYTES)
        except (FileNotFoundError, safe_files.UnsafePath):
            return fresh
        except OSError as e:
            if e.errno != errno.EFBIG:
                raise
            logger.error("Transcript %s is over %d MB, not one the bot wrote; starting a fresh one", path, MAX_TEXT_BYTES >> 20)
            return fresh
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("not an object")
            return Transcript.from_json(data, str(user_id), thread_id)
        except Exception as e:  # noqa: BLE001 - a corrupt file must not lock the user out
            aside = path.with_name(path.name + ".broken")
            logger.error("Unreadable transcript %s (%s); starting a fresh one, the old file is kept as %s",
                         path, content_log.error(e), aside.name)
            safe_files.write_bytes(aside, raw)
            return fresh

    def save(self, transcript: Transcript) -> None:
        path = self.path(transcript.user_id, transcript.thread_id)
        safe_files.ensure_dir(path.parent)
        now = datetime.now(timezone.utc).isoformat()
        transcript.created = transcript.created or now
        transcript.updated = now
        safe_files.write_json(path, transcript.to_json(), indent=1)

    def seed_from_dialog_history(self, user_id: str, thread_id: int | None, dialog_history: list[dict]) -> Transcript:
        """First transcript for a user: start it from the legacy question/answer pairs."""
        transcript = Transcript(user_id=str(user_id), thread_id=thread_id, seeded_from="dialog_history")
        for m in dialog_history:
            role = m.get("role")
            text = message_text(m).strip() if isinstance(m, dict) else ""
            if role in ("user", "assistant") and text:
                transcript.messages.append({"role": role, "content": [{"type": "text", "text": text}]})
        # the API wants the conversation to start with a user turn
        while transcript.messages and transcript.messages[0]["role"] != "user":
            transcript.messages.pop(0)
        return transcript


def clone(messages: list[dict]) -> list[dict]:
    return copy.deepcopy(messages)


transcript_store = TranscriptStore()
