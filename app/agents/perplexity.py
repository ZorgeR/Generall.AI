"""Perplexity's Agent API, the replacement of Sonar Chat Completions (support ended 2026-09-27).

One research run, for ``SearchTools.deep_research``. A run can take minutes, so it is started in the
background and asked about until it ends: a dropped connection then loses neither the answer nor its
price, and a run that takes too long can be cancelled, which stops its bill. Blocking: it is called in
a worker thread.

    POST /v1/agent               {"effort", "input", "background": true}  -> the response object
    GET  /v1/agent/{id}          the same object, until its status is no longer queued / in_progress
    POST /v1/agent/{id}/cancel   -> {"status": "cancelling"}; the run ends as "cancelled" shortly after

The response object: ``output`` holds ``message`` items (the text, with [1] or [web:1] markers), one
``search_results`` item per search (id, title, url: what the markers point at, one numbering for all) and
``fetch_url_results`` items (the pages it opened); ``usage.cost.total_cost`` is what the run cost in USD.
Documentation: https://docs.perplexity.ai/docs/agent-api/background-mode.md
"""
from __future__ import annotations

import logging
import random
import re
import threading
import time
from typing import Any
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError, MaxRetryError

from bot.spend import abandoned
from models import PERPLEXITY_VERSIONS

logger = logging.getLogger(__name__)

API_URL = "https://api.perplexity.ai/v1/agent"
REQUEST_TIMEOUT = (10, 60)  # seconds to connect, and to wait for an answer: no request waits for the research itself
RUN_TIMEOUT = 900.0  # a whole run; TURN_TIMEOUT_SECONDS is 1800
POLL_SECONDS = (2.0, 10.0)  # between two questions: the first wait, and the longest one
MAX_FAILED_POLLS = 12  # in a row (about two minutes) before the run is given up: it goes on over there meanwhile
CANCEL_TRIES = 4
BUSY_TRIES = 10  # "too many requests" did nothing: all requests of an account share a limit (a new one: 1 per second)
MAX_RETRY_AFTER = 30.0
MAX_SOURCES = 50
RUNNING = ("queued", "in_progress", "cancelling")

_MARKER_RE = re.compile(r"\[((?:[a-z_]+:)?\d+(?:\s*,\s*(?:[a-z_]+:)?\d+)*)\]")  # [1], [1, 2], [web:3], [page:1]
_NUMBER_RE = re.compile(r"(?:([a-z_]+):)?(\d+)")
_closing = threading.Event()


def shutdown() -> None:
    """The bot stops: the runs under way are cancelled by their threads, or Perplexity would finish and bill them."""
    _closing.set()


class PerplexityError(Exception):
    """Why there is no answer, readable. ``kind``: the same without the provider's words, for the log.
    ``billed``: the run may have started, so it may cost something. ``status``: of an HTTP refusal."""

    def __init__(self, message: str, kind: str = "", billed: bool = False, status: int = 0, retry_after: float = 1.0) -> None:
        super().__init__(message)
        self.kind, self.billed, self.status, self.retry_after = kind or message, billed, status, retry_after


def run(api_key: str | None, effort: str, question: str) -> dict:
    """One research run: the response object it ended with (``answer``, ``sources``, ``failure``). A run
    that is given up is cancelled, and ``given_up`` says why; raises ``PerplexityError`` when none started."""
    if not (api_key or "").strip():
        raise PerplexityError("PERPLEXITY_API_KEY is not set")
    if _closing.is_set():
        raise PerplexityError("the bot is restarting")
    deadline = time.monotonic() + RUN_TIMEOUT
    result = _start(api_key, effort, question)
    run_id = result.get("id")
    if result.get("status") not in RUNNING:
        return result
    if not isinstance(run_id, str) or not run_id:
        raise PerplexityError("the answer names no run to ask about", billed=True)
    path, wait, failed = "/" + quote(run_id, safe=""), POLL_SECONDS[0], 0
    while True:
        if _closing.wait(wait + random.random()):  # the random part: runs of the same moment do not stay in step
            return _give_up(api_key, path, result, "the bot is restarting")
        if abandoned():
            return _give_up(api_key, path, result, "nobody waits for it any more")
        wait = min(wait * 1.5, POLL_SECONDS[1])
        try:
            result, failed = _request(api_key, "GET", path), 0
        except PerplexityError as e:
            failed += 1
            logger.warning("Could not ask about a research run (%s in a row): %s", failed, e.kind)
        if result.get("status") not in RUNNING:
            return result
        if failed >= MAX_FAILED_POLLS:
            return _give_up(api_key, path, result, "Perplexity stopped answering while it ran")
        if time.monotonic() >= deadline:
            return _give_up(api_key, path, result, f"it took longer than {RUN_TIMEOUT / 60:g} minutes")


def _start(api_key: str, effort: str, question: str) -> dict:
    body = {"effort": PERPLEXITY_VERSIONS.get(effort, effort), "input": question, "background": True}
    try:
        return _request(api_key, "POST", "", body)
    except PerplexityError as e:
        if body["effort"] == effort or e.status not in (400, 404, 422):
            raise
    return _request(api_key, "POST", "", body | {"effort": effort})  # that version may be gone: the level's newest one


def _give_up(api_key: str, path: str, last: dict, why: str) -> dict:
    """Cancel a run nobody waits for any more; what it cost until then is in the object it ends with."""
    result, cancelled = last, False
    for tries_left in reversed(range(CANCEL_TRIES)):
        try:
            if not cancelled:
                _request(api_key, "POST", path + "/cancel")
                cancelled = True
        except PerplexityError as e:
            cancelled = e.status in (400, 404)  # nothing to cancel: it has just ended
            logger.warning("Could not cancel a research run: %s", e.kind)
        try:
            result = _request(api_key, "GET", path)
        except PerplexityError as e:
            logger.warning("Could not ask about a cancelled research run: %s", e.kind)
        if result.get("status") not in RUNNING:
            break
        if tries_left:
            time.sleep(POLL_SECONDS[0])
    if result.get("status") == "completed":
        return result  # it ended at the last moment
    over = cancelled or result.get("status") not in RUNNING  # the answer to an accepted cancel may be lost
    return {**result, "given_up": f"{why}, so it was cancelled" if over else f"{why}, and it could not be cancelled"}


def _request(api_key: str, method: str, path: str, body: dict | None = None) -> dict:
    """One request, sent again while the answer is "too many requests". When the bot stops, only a cancel is, and
    quickly: the run is billed until it is accepted. A start (``body``) not after the end of its call either."""
    for tries in range(BUSY_TRIES):
        try:
            return _send(api_key, method, path, body)
        except PerplexityError as e:
            if e.status != 429 or tries == BUSY_TRIES - 1:
                raise
            stopping = _closing.wait(e.retry_after + random.random() * min(2 ** tries, 8))
            if stopping and path.endswith("/cancel"):
                time.sleep(0.5 + random.random())
            elif stopping or (body is not None and abandoned()):
                raise
    raise AssertionError("unreachable")


def _send(api_key: str, method: str, path: str, body: dict | None) -> dict:
    try:
        response = requests.request(method, API_URL + path, json=body, timeout=REQUEST_TIMEOUT,
                                    headers={"Authorization": f"Bearer {api_key.strip()}"})
    except requests.RequestException as e:
        cause = e.args[0] if e.args else None  # MaxRetryError: no connection was made, so nothing was sent
        if isinstance(cause, HTTPError) and not isinstance(cause, MaxRetryError):
            raise PerplexityError(f"the connection to Perplexity was lost ({type(e).__name__}); the research may have started", billed=True) from None
        raise PerplexityError(f"Perplexity could not be reached ({type(e).__name__})") from None
    try:
        data = response.json()
    except ValueError:
        data = None
    if not response.ok:
        reason = _reason(data).replace(api_key.strip(), "…")
        kind = f"HTTP {response.status_code}"
        try:
            wait = min(max(float(response.headers.get("Retry-After", 1)), 0.0), MAX_RETRY_AFTER)
        except ValueError:
            wait = 1.0
        raise PerplexityError(f"{kind}: {reason}" if reason else kind, kind, status=response.status_code, retry_after=wait)
    if not isinstance(data, dict):
        raise PerplexityError("Perplexity sent an answer that is not JSON", billed=True)
    return data


def _reason(data: Any) -> str:
    """The message of an error body: {"error": {"message"}}, {"error": "..."} or {"detail": ...}."""
    error = data.get("error") or data.get("detail") if isinstance(data, dict) else None
    if isinstance(error, dict):
        error = error.get("message") or error.get("code") or error.get("type")
    return " ".join(str(error or "").split())[:300]


# ---- reading the response object ----------------------------------------------------------------------
def cost_usd(result: dict) -> float | None:
    """What the run cost, None when it does not say, or has not ended."""
    usage = result.get("usage") if result.get("status") not in RUNNING else None
    cost = usage.get("cost") if isinstance(usage, dict) else None
    total = cost.get("total_cost") if isinstance(cost, dict) else None
    return float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None


def failure(result: dict) -> str:
    """Why a run that did not complete has no answer (or only a part of one); "" for one that completed."""
    if result.get("given_up"):
        return result["given_up"]
    details = result.get("incomplete_details")
    if isinstance(details, dict) and details.get("reason"):
        return f"it was cut off ({details['reason']})"
    if result.get("status") == "completed":
        return ""
    return _reason(result) or f"it ended as {result.get('status') or 'unknown'}"


def _items(result: dict, kind: str) -> list[dict]:
    output = result.get("output")
    return [item for item in output if isinstance(item, dict) and item.get("type") == kind] if isinstance(output, list) else []


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def answer(result: dict) -> str:
    """The text of the answer, "" when there is none."""
    parts = [part for item in _items(result, "message") for part in _dicts(item.get("content")) if part.get("type") == "output_text"]
    return "".join(part["text"] for part in parts if isinstance(part.get("text"), str)).strip()


def _line(source: dict) -> str:
    title, url = " ".join(str(source.get("title") or "").split())[:150], str(source.get("url")).strip()
    return f"{title}: {url}" if title and title != url else url


def sources(result: dict, text: str) -> list[str]:
    """The pages behind ``text``, a line each: those its markers point at, by marker ([3] or [web:3]: the
    search result with that id), then, when it cites pages it opened ([page:1]: they carry no id), those.
    Without such markers, or when a number means more than one page, all pages found, unnumbered."""
    found = [r for item in _items(result, "search_results") for r in _dicts(item.get("results")) if r.get("url")]
    fetched = [c for item in _items(result, "fetch_url_results") for c in _dicts(item.get("contents")) if c.get("url")]
    pages: dict[int, dict[str, dict]] = {}
    for r in found:
        if isinstance(r.get("id"), int):
            pages.setdefault(r["id"], {}).setdefault(str(r["url"]), r)
    markers = [(kind, int(n)) for marker in _MARKER_RE.findall(text) for kind, n in _NUMBER_RE.findall(marker)]
    cited = {n: f"[{kind}:{n}]" if kind else f"[{n}]" for kind, n in reversed(markers) if kind in ("", "web") and n in pages}
    if cited and all(len(pages[n]) == 1 for n in cited):
        lines = [f"{cited[n]} {_line(next(iter(pages[n].values())))}" for n in sorted(cited)]
        opened = dict.fromkeys(f"- {_line(page)}" for page in fetched) if any(kind == "page" for kind, _ in markers) else ()
        return [*lines, *opened][:MAX_SOURCES]
    noted = [a for item in _items(result, "message") for part in _dicts(item.get("content")) for a in _dicts(part.get("annotations"))]
    unique: dict[str, dict] = {}
    for page in (*noted, *found, *fetched):
        url = str(page.get("url") or "").strip()
        if url and not unique.get(url, {}).get("title"):
            unique[url] = page  # the place of the first mention, the title of whichever has one
    return [f"- {_line(page)}" for page in unique.values()][:MAX_SOURCES]
