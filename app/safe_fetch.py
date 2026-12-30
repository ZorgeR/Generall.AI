"""Fetch a URL a user or the model named, without reaching the bot's own network.

The bot runs on the host's network, so "download http://127.0.0.1:8081/..." would read services
that only the server itself may reach. Every request here goes to a public address: the host is
resolved once, refused when any of its addresses is private, loopback, link-local or otherwise not
public (``bot.mcp_store.public_addresses``, the rules of the users' MCP servers), and the
connection is made to exactly the address that was checked, so a name that resolves differently a
moment later gains nothing. Redirects are followed one by one with the same check. Only the body of
the last answer is read, up to a size limit, and one time limit covers everything from the first
connection on: the other side can be slow on purpose, and a worker thread cannot be stopped.

With a proxy in the environment (``HTTPS_PROXY``) the proxy makes the connection: the host is
checked all the same, but the address is the proxy's to choose. Blocking: run in a worker thread.
"""
from __future__ import annotations

import codecs
import io
import ipaddress
import socket
import threading
import time
from typing import BinaryIO
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.utils import select_proxy

MAX_PAGE_BYTES = 10 * 1024 * 1024
MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_REDIRECTS = 5
TIMEOUT = (10, 120)  # seconds to connect, and between two reads (a file made on request takes a while to start)
DEADLINE = 600.0  # for a whole fetch
CHUNK = 64 * 1024


class FetchRefused(ValueError):
    """The URL is not one we fetch, or its content is over a limit; the text is for the user."""


class _PinnedAdapter(HTTPAdapter):
    """Connects to ``address`` whatever the URL's host resolves to now; TLS still checks the host."""

    def __init__(self, address: str, limit: "_Deadline") -> None:
        self.address, self.limit = address, limit
        super().__init__()

    def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
        pool = self._pool(request, verify, proxies, cert)
        pool.ConnectionCls = self.limit.connections(pool.ConnectionCls)  # the pool lives as long as this request
        return pool

    def _pool(self, request, verify, proxies, cert):
        if select_proxy(request.url, proxies):
            return super().get_connection_with_tls_context(request, verify, proxies=proxies, cert=cert)
        where, options = self.build_connection_pool_key_attributes(request, verify, cert)
        if where["scheme"] == "https" and where["host"] != self.address:
            options.update(server_hostname=where["host"], assert_hostname=where["host"].rstrip("."))
        where["host"] = self.address
        return self.poolmanager.connection_from_host(**where, pool_kwargs=options)


def _size(n: int) -> str:
    return f"{n // (1024 * 1024)} MB" if n >= 1024 * 1024 else f"{n} bytes"


def _addresses(url: str) -> list[str]:
    """Where to connect for ``url``; ``FetchRefused`` when it is not a public http(s) address."""
    from bot import mcp_store  # the address rules live there; no import cycle at module level

    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchRefused("only http:// and https:// addresses can be downloaded")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise FetchRefused("the address has an invalid port") from None
    try:
        addresses = mcp_store.public_addresses(parts.hostname, port)
    except UnicodeError:
        raise FetchRefused("the address has an invalid host name") from None
    except ValueError:
        raise FetchRefused("this address is on a private network, which the bot does not reach") from None
    if any(_is_this_machine(address) for address in addresses):
        raise FetchRefused("this address is the server the bot itself runs on")
    return addresses


def _is_this_machine(address: str) -> bool:
    """One of this host's own addresses. Its public one is not private, but connecting to it from here
    stays inside the machine, behind the firewall that closes a service to everybody else."""
    try:
        with socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((address, 9))  # sends nothing; the system picks the address it would send from
            return ipaddress.ip_address(probe.getsockname()[0]) == ipaddress.ip_address(address)
    except (OSError, ValueError):
        return False  # no route to it


class _Session(requests.Session):
    """One request at a time. ``send`` prepares the next step of a redirect even when it is not to
    follow it, and reads the redirect's whole body into memory for that: here there is no next step."""

    def resolve_redirects(self, *args, **kwargs):
        return iter(())


class _Deadline:
    """Ends a fetch after ``seconds``, whatever it waits for. The read timeout alone does not: a server
    that sends one byte of a header now and then never runs into it, and nothing else can end a worker
    thread. So the connection in use is shut down from a timer, which ends the read."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._until = time.monotonic() + seconds
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True

    def __enter__(self) -> "_Deadline":
        self._timer.start()
        return self

    def __exit__(self, *exc) -> None:
        self._timer.cancel()

    @property
    def passed(self) -> bool:
        return time.monotonic() >= self._until

    def check(self) -> None:
        if self.passed:
            raise FetchRefused(f"it took longer than {self.seconds:g} seconds")

    def watch(self, connected: socket.socket) -> None:
        with self._lock:
            self._socket = getattr(connected, "socket", connected)  # TLS inside a TLS proxy hides the real one
        if self.passed:  # the timer may have looked before
            self._shut_down()

    def _expire(self) -> None:
        self._shut_down()

    def _shut_down(self) -> None:
        with self._lock:
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except (OSError, ValueError):
                    pass  # it ended by itself just now

    def connections(self, kind: type) -> type:
        """The connection class ``kind``, whose sockets this deadline watches."""

        class Watched(kind):
            def connect(connection) -> None:
                super().connect()
                self.watch(connection.sock)

        return Watched


def _send(session: requests.Session, url: str, headers: dict[str, str], limit: _Deadline) -> requests.Response:
    request = session.prepare_request(requests.Request("GET", url, headers=headers))
    settings = session.merge_environment_settings(request.url, {}, stream=True, verify=None, cert=None)
    proxied = select_proxy(request.url, settings["proxies"])
    try:
        addresses = _addresses(request.url)
    except OSError:
        if not proxied:  # a proxy may resolve names that this machine cannot
            raise FetchRefused(f"the host {urlsplit(url).hostname} was not found") from None
        addresses = [""]
    if not addresses:
        raise FetchRefused(f"the host {urlsplit(url).hostname} was not found")
    parts = urlsplit(request.url)
    default_port = ":80" if parts.scheme == "http" else ":443"
    request.headers["Host"] = parts.netloc.rpartition("@")[2].removesuffix(default_port)
    error: Exception | None = None
    for address in dict.fromkeys(addresses):
        limit.check()
        adapter = _PinnedAdapter(address, limit)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        try:
            response = session.send(request, allow_redirects=False, timeout=TIMEOUT, **settings)
        except requests.ConnectionError as e:  # e.g. an IPv6 address this server has no route to
            error = e
            adapter.close()
            continue
        limit.check()  # headers that were cut off look like complete ones
        return response
    assert error is not None
    raise error


def _next_hop(session: requests.Session, response: requests.Response, headers: dict[str, str]) -> tuple[str, dict[str, str]] | None:
    """Where a redirect leads and what to send there, or None when ``response`` is the answer. The
    credentials of a URL go along only as far as requests itself would take them (the same server)."""
    target = session.get_redirect_target(response)
    if not target:
        return None
    url = urljoin(response.url, target)
    credentials = response.request.headers.get("Authorization")
    if credentials and not session.should_strip_auth(response.url, url):
        headers = {**headers, "Authorization": credentials}
    return url, headers


def fetch(url: str, out: BinaryIO, *, max_bytes: int, headers: dict[str, str] | None = None,
          deadline: float = DEADLINE) -> requests.Response:
    """GET ``url`` into ``out`` and return the (closed) response for its headers and final URL.

    Raises ``FetchRefused`` (a readable reason) or a ``requests`` error, an HTTP error status included.
    """
    with _Deadline(deadline) as limit, _Session() as session:
        try:
            hop: tuple[str, dict[str, str]] | None = (url, headers or {})
            for _ in range(MAX_REDIRECTS + 1):
                response = _send(session, *hop, limit)
                hop = _next_hop(session, response, headers or {})
                if hop is None:
                    break
                response.close()  # without reading it
            else:
                raise FetchRefused(f"more than {MAX_REDIRECTS} redirects")
            with response:
                response.raise_for_status()
                _read_body(response, out, max_bytes)
        except requests.RequestException:
            limit.check()  # it was cut off because the time was up
            raise
        limit.check()
    return response


def _read_body(response: requests.Response, out: BinaryIO, max_bytes: int) -> None:
    if "," in response.headers.get("Content-Encoding", ""):
        # A few KB in several layers can unpack for hours without giving one byte, so neither limit would end it.
        raise FetchRefused("it is compressed more than once")
    length = response.headers.get("Content-Length", "")
    if length.isdigit() and int(length) > max_bytes:
        raise FetchRefused(f"it is larger than {_size(max_bytes)}")
    total = 0
    for chunk in response.iter_content(CHUNK):
        total += len(chunk)
        if total > max_bytes:
            raise FetchRefused(f"it is larger than {_size(max_bytes)}")
        out.write(chunk)


def _charset(name: str | None) -> str | None:
    """The charset a server names, unless it is one of Python's codecs for host names: no page is written
    in those, and decoding a large one takes hours."""
    try:
        return None if name and codecs.lookup(name).name in ("punycode", "idna") else name
    except LookupError:
        return name  # requests copes with unknown names


def fetch_text(url: str, *, headers: dict[str, str] | None = None, max_bytes: int = MAX_PAGE_BYTES,
               deadline: float = 120.0) -> str:
    """The body of ``url`` as text, in the charset the server names or the one it looks like."""
    body = io.BytesIO()
    response = fetch(url, body, max_bytes=max_bytes, headers=headers, deadline=deadline)
    page = requests.Response()
    page.raw = io.BytesIO(body.getvalue())
    page.encoding = _charset(response.encoding)
    return page.text
