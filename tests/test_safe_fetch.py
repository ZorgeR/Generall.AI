"""app/safe_fetch.py: downloads reach public addresses only, whatever a name or a redirect says."""
import gzip
import io
import socket
import threading
import time
import tracemalloc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import safe_fetch
from bot import mcp_store
from safe_fetch import FetchRefused


BOMB = gzip.compress(bytes(60_000_000))


class Handler(BaseHTTPRequestHandler):
    seen: list = []
    credentials: list = []

    def do_GET(self):  # noqa: N802
        Handler.seen.append((self.path, self.headers.get("Host")))
        Handler.credentials.append(self.headers.get("Authorization"))
        if self.path == "/bomb-redirect":
            return self._send(302, BOMB, Location="/page", **{"Content-Encoding": "gzip"})
        if self.path == "/slow-redirect":
            self.send_response(302)
            self.send_header("Location", "/page")
            self.end_headers()
            return self._drip(b"")
        if self.path == "/slow-headers":
            return self._drip(b"HTTP/1.1 200 OK\r\nX-Slow: ")
        if self.path == "/cyrillic":
            self.send_response(302)
            self.wfile.write(b"".join(self._headers_buffer) + "Location: /файл\r\nContent-Length: 0\r\n\r\n".encode())
            self._headers_buffer = []
            return None
        if self.path == "/no-target":
            return self._send(302, b"nothing there", Location="")
        if self.path in ("/same-host", "/other-host"):
            host = self.headers["Host"] if self.path == "/same-host" else self.headers["Host"].replace("public", "other")
            return self._send(302, b"", Location=f"http://{host}/page")
        if self.path == "/punycode":
            return self._send(200, b"abc-" + b"a" * 400_000, **{"Content-Type": "text/html; charset=punycode"})
        if self.path == "/private-redirect":
            return self._send(302, b"", Location="http://private.example/secret")
        if self.path == "/loop":
            return self._send(302, b"", Location="/loop")
        if self.path == "/hop":
            return self._send(302, b"", Location="/page")
        if self.path == "/big":
            return self._send(200, b"x" * 3000)
        if self.path == "/unsized":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * 3000)
            return None
        if self.path == "/slow":
            self.send_response(200)
            self.end_headers()
            return self._drip(b"")
        if self.path == "/gone":
            return self._send(404, b"no")
        if self.path == "/twice":
            return self._send(200, gzip.compress(gzip.compress(b"x")), **{"Content-Encoding": "gzip, gzip"})
        if self.path == "/twice-in-two-lines":
            self.send_response(200)
            for _ in range(2):
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(gzip.compress(gzip.compress(b"x")))
            return None
        if self.path == "/gzip":
            return self._send(200, gzip.compress("Grüße".encode("latin-1")), **{
                "Content-Encoding": "gzip", "Content-Type": "text/html; charset=latin-1"})
        return self._send(200, b"<p>hello</p>", **{"Content-Type": "text/html"})

    def _drip(self, start):
        try:
            self.wfile.write(start)
            for _ in range(100):
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass

    def _send(self, status, body, **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def web(monkeypatch):
    """A local server that plays the public host ``public.example``; ``private.example`` is a private name."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.handle_error = lambda *args: None  # connections we cut off
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Handler.seen, Handler.credentials = [], []
    names = {"public.example": ["127.0.0.1"], "other.example": ["127.0.0.1"], "private.example": ["10.0.0.5"], "mixed.example": ["127.0.0.1", "169.254.169.254"]}

    def resolve(host, port):
        if host not in names:
            raise socket.gaierror("unknown name")
        return names[host]

    monkeypatch.setattr(mcp_store, "_resolve", resolve)
    real = mcp_store._is_public_address
    monkeypatch.setattr(mcp_store, "_is_public_address", lambda a: a == "127.0.0.1" or real(a))
    monkeypatch.setattr(safe_fetch, "_is_this_machine", lambda a: False)
    yield f"http://public.example:{server.server_port}"
    server.shutdown()
    server.server_close()


def get(url, **kw):
    out = io.BytesIO()
    safe_fetch.fetch(url, out, **{"max_bytes": 10_000, **kw})
    return out.getvalue()


def test_fetches_a_page_at_the_checked_address(web):
    assert get(f"{web}/page") == b"<p>hello</p>"
    assert Handler.seen == [("/page", web.removeprefix("http://"))]  # the name was never resolved by anyone else
    assert get(f"{web}/hop") == b"<p>hello</p>"
    assert safe_fetch.fetch_text(f"{web}/gzip") == "Grüße"


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost:8081/bot", "http://[::1]/", "http://169.254.169.254/latest/meta-data",
    "http://10.1.2.3/", "http://private.example/", "http://mixed.example/", "https://[::ffff:127.0.0.1]/", "http://0.0.0.0/",
])
def test_private_addresses_are_refused(url, monkeypatch):
    monkeypatch.setattr(mcp_store, "_resolve", lambda host, port: {
        "private.example": ["10.0.0.5"], "mixed.example": ["93.184.216.34", "169.254.169.254"]}.get(host, [host]))
    with pytest.raises(FetchRefused, match="private network"):
        get(url)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://public.example/x", "public.example/x", "http://"])
def test_only_http_urls(url):
    with pytest.raises((FetchRefused, safe_fetch.requests.RequestException)):
        get(url)


def test_a_redirect_to_a_private_address_is_not_followed(web):
    with pytest.raises(FetchRefused, match="private network"):
        get(f"{web}/private-redirect")
    with pytest.raises(FetchRefused, match="redirects"):
        get(f"{web}/loop")
    assert len([p for p, _ in Handler.seen if p == "/loop"]) == safe_fetch.MAX_REDIRECTS + 1


def test_a_name_that_changes_its_address_after_the_check_gains_nothing(web, monkeypatch):
    """DNS rebinding: the connection goes to the address that was checked, not to a second lookup."""
    monkeypatch.setattr(socket, "getaddrinfo", _only_literals(socket.getaddrinfo))
    assert get(f"{web}/page") == b"<p>hello</p>"


def _only_literals(real):
    def lookup(host, *args, **kw):
        assert host == "127.0.0.1", f"{host} was looked up again"
        return real(host, *args, **kw)

    return lookup


def test_size_and_time_limits(web):
    for path in ("/big", "/unsized"):
        with pytest.raises(FetchRefused, match="larger than 2000 bytes"):
            get(f"{web}{path}", max_bytes=2000)
        assert len(get(f"{web}{path}", max_bytes=3000)) == 3000
    started = time.monotonic()
    with pytest.raises(FetchRefused, match="longer than 0.3 seconds"):
        get(f"{web}/slow", deadline=0.3)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("path", ["/slow", "/slow-headers", "/slow-redirect"])
def test_a_slow_server_is_cut_off_wherever_it_is_slow(web, path):
    started = time.monotonic()
    if path == "/slow-redirect":  # its body does not matter, so there is nothing to wait for
        assert get(f"{web}{path}", deadline=2) == b"<p>hello</p>"
    else:
        with pytest.raises(FetchRefused, match="longer than 0.3 seconds"):
            get(f"{web}{path}", deadline=0.3)
    assert time.monotonic() - started < 1.5


def test_the_body_of_a_redirect_is_not_read(web):
    tracemalloc.start()
    try:
        assert get(f"{web}/bomb-redirect") == b"<p>hello</p>"
        assert tracemalloc.get_traced_memory()[1] < 5_000_000
    finally:
        tracemalloc.stop()


def test_redirects_lead_where_a_browser_would_go(web):
    assert get(f"{web}/cyrillic") == b"<p>hello</p>"
    assert Handler.seen[-1][0] == "/%D1%84%D0%B0%D0%B9%D0%BB"
    assert get(f"{web}/no-target") == b"nothing there"


def test_credentials_of_the_url_stay_with_their_server(web):
    with_login = web.replace("http://", "http://user:pass@")
    get(f"{with_login}/same-host")
    get(f"{with_login}/other-host")
    first, second, third, fourth = Handler.credentials
    assert first == second == third and first.startswith("Basic ") and fourth is None


def test_the_servers_own_address_is_refused(monkeypatch):
    """Its public address is not private, but a request to it from here never passes the firewall."""
    monkeypatch.setattr(mcp_store, "_resolve", lambda host, port: ["127.0.0.1"])
    monkeypatch.setattr(mcp_store, "_is_public_address", lambda a: True)
    with pytest.raises(FetchRefused, match="the server the bot itself runs on"):
        get("http://public.example/")
    assert not safe_fetch._is_this_machine("93.184.216.34") and not safe_fetch._is_this_machine("2606:4700::1111")


def test_a_page_cannot_name_a_codec_that_takes_hours(web):
    started = time.monotonic()
    assert safe_fetch.fetch_text(f"{web}/punycode").startswith("abc-aaa")
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize("path", ["/twice", "/twice-in-two-lines"])
def test_a_page_compressed_more_than_once_is_refused(web, path):
    """Unpacking layers inside layers can take hours without one byte coming out, so no limit would end it."""
    with pytest.raises(FetchRefused, match="compressed more than once"):
        get(f"{web}{path}")


@pytest.mark.parametrize("url, host", [
    ("http://public.example:80/a", "public.example"), ("http://user:pw@public.example:80/a", "public.example"),
    ("https://public.example:443/a", "public.example"), ("https://public.example:80/a", "public.example:80"),
    ("http://public.example/a", "public.example"), ("http://[2606:4700::1111]:80/a", "[2606:4700::1111]"),
])
def test_the_host_header_is_the_one_a_browser_sends(monkeypatch, url, host):
    sent = []

    def send(self, request, **kw):
        sent.append(request.headers["Host"])
        response = safe_fetch.requests.Response()
        response.status_code, response.raw, response.request, response.url = 200, io.BytesIO(b"ok"), request, request.url
        return response

    monkeypatch.setattr(safe_fetch._Session, "send", send)
    monkeypatch.setattr(mcp_store, "_resolve", lambda name, port: ["93.184.216.34"])
    assert get(url) == b"ok" and sent == [host]


def test_the_time_limit_reaches_through_tls_to_a_proxy():
    """TLS inside TLS is urllib3's own object without a shutdown(): the socket below it is the one to end."""
    ours, theirs = socket.socketpair()
    with ours, theirs, safe_fetch._Deadline(0.05) as limit:
        limit.watch(type("SSLTransport", (), {"socket": ours})())
        theirs.settimeout(5)
        assert theirs.recv(1) == b""  # shut down by the timer


def test_errors_are_reported(web):
    with pytest.raises(safe_fetch.requests.HTTPError):
        get(f"{web}/gone")
    with pytest.raises(FetchRefused, match="not found"):
        get("http://nowhere.example/")


def test_tls_checks_the_name_not_the_address(monkeypatch, tmp_path):
    """The certificate must be for the host in the URL although the connection goes to an address."""
    import datetime as dt
    import ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "public.example")])
    now = dt.datetime.now(dt.timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
        .serial_number(1).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("public.example")]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, True, False, False, False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256()))
    pem = tmp_path / "cert.pem"
    pem.write_bytes(certificate.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(pem))
    monkeypatch.setattr(mcp_store, "_resolve", lambda host, port: ["127.0.0.1"])
    monkeypatch.setattr(mcp_store, "_is_public_address", lambda a: a == "127.0.0.1")
    monkeypatch.setattr(safe_fetch, "_is_this_machine", lambda a: False)
    try:
        assert get(f"https://public.example:{server.server_port}/page") == b"<p>hello</p>"
        assert get(f"https://public.example.:{server.server_port}/page") == b"<p>hello</p>"  # the full form of the name
        with pytest.raises(safe_fetch.requests.exceptions.SSLError):
            get(f"https://other.example:{server.server_port}/page")
    finally:
        server.shutdown()
        server.server_close()
