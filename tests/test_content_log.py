"""app/content_log.py: the log says how much was written, not what."""
import asyncio
import gc
import io
import json
import logging
import sqlite3
import warnings

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import GetMe

import content_log


@pytest.fixture(autouse=True)
def content_off(monkeypatch):
    monkeypatch.delenv("LOG_CONTENT", raising=False)


def raised(error, cause=None):
    try:
        raise error from cause
    except BaseException as e:  # noqa: BLE001
        return e


def with_status(name, **attributes):
    return type(name, (Exception,), attributes)("secret")


def test_show_gives_sizes_and_with_the_switch_the_text(monkeypatch):
    assert content_log.show("secret") == "<6 chars>"
    assert content_log.show({"text": "secret"}) == "<18 chars>"
    assert content_log.show(b"abc") == "<3 bytes>" and content_log.show(None) == "nothing"
    monkeypatch.setenv("LOG_CONTENT", "true")
    assert content_log.show("secret") == "secret" and content_log.show({"a": 1}) == '{"a": 1}'
    assert content_log.error(ValueError("secret")) == "ValueError: secret"


@pytest.mark.parametrize("error, text", [
    (ValueError("secret"), "ValueError"),
    (with_status("APIStatusError", status_code=529), "APIStatusError 529"),
    (with_status("ClientError", code=404), "ClientError 404"),  # google-genai
    (with_status("BadRequestError", status_code=400, code="secret_code"), "BadRequestError 400"),  # openai: code is a text
    (with_status("OtherError", code="secret_code"), "OtherError"),
    (FileNotFoundError(2, "No such file or directory", "/data/7/secret.txt"), "FileNotFoundError: No such file or directory"),
    (OSError("secret"), "OSError"),
    (sqlite3.OperationalError("database is locked"), "OperationalError: database is locked"),
    (TelegramBadRequest(GetMe(), "Bad Request: can't parse entities: Unsupported start tag \"secret\" at 4"),
     "TelegramBadRequest: Bad Request: can't parse entities: Unsupported start tag"),
    (TelegramBadRequest(GetMe(), "Bad Request: button URL 'https://secret/it's' is invalid"),
     "TelegramBadRequest: Bad Request: button URL"),
    (TelegramNetworkError(GetMe(), "Connection timeout to host http://localhost:8081/bot1:secret/getMe"),
     "TelegramNetworkError: Connection timeout to host"),
])
def test_error_keeps_what_cannot_be_private(error, text):
    assert content_log.error(error) == text


def provider_error(sdk, status, body, request_id):
    """The real SDK's exception for this response of the API."""
    import httpx2

    header = "request-id" if sdk.__name__ == "anthropic" else "x-request-id"
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api/x"), json=body, headers={header: request_id})
    client = sdk.Anthropic(api_key="x") if sdk.__name__ == "anthropic" else sdk.OpenAI(api_key="x")
    return client._make_status_error_from_response(response)


@pytest.mark.parametrize("name, status, body, text", [
    ("anthropic", 400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages.0: secret"}},
     "BadRequestError 400 invalid_request_error [req_011CSHoEeqs5C35K]"),
    ("anthropic", 400, {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}},
     "BadRequestError 400 invalid_request_error (credit balance too low) [req_011CSHoEeqs5C35K]"),
    ("anthropic", 403, {"type": "error", "error": {
        "type": "permission_error", "message": "secret", "details": {"error_code": "ramp_limit_exceeded"}}},
     "PermissionDeniedError 403 permission_error ramp_limit_exceeded [req_011CSHoEeqs5C35K]"),
    ("openai", 429, {"error": {"message": "secret", "type": "insufficient_quota", "code": "insufficient_quota"}},
     "RateLimitError 429 insufficient_quota [req_011CSHoEeqs5C35K]"),
    ("openai", 400, {"error": {"message": "secret", "type": "invalid_request_error", "code": "context_length_exceeded"}},
     "BadRequestError 400 invalid_request_error context_length_exceeded [req_011CSHoEeqs5C35K]"),
    ("openai", 400, {"error": {"message": "secret", "type": "a secret sentence", "code": "Secret"}},
     "BadRequestError 400 [req_011CSHoEeqs5C35K]"),
    ("openai", 502, "secret page", "InternalServerError 502 [req_011CSHoEeqs5C35K]"),
])
def test_a_provider_error_says_which_kind_and_where_to_look(name, status, body, text):
    error = provider_error(pytest.importorskip(name), status, body, "req_011CSHoEeqs5C35K")
    assert content_log.error(error) == text


def test_provider_errors_without_a_usable_id_or_response():
    import anthropic
    import httpx2

    body = {"error": {"type": "overloaded_error", "message": "secret"}}
    assert content_log.error(provider_error(anthropic, 529, body, "a secret id")) == "OverloadedError 529 overloaded_error"
    refused = anthropic.APIConnectionError(message="secret", request=httpx2.Request("POST", "https://api/x"))
    assert content_log.error(refused) == "APIConnectionError"


def test_a_real_google_error_shows_its_status():
    from google.genai.errors import ClientError

    assert content_log.error(ClientError(429, {"error": {"message": "secret", "status": "RESOURCE_EXHAUSTED"}})) == "ClientError 429"


def test_error_of_a_broken_json_file_says_where():
    with pytest.raises(ValueError) as caught:
        json.loads('{"secret": secret}')
    assert content_log.error(caught.value) == "JSONDecodeError: Expecting value: line 1 column 12 (char 11)"


def test_trace_has_the_places_and_classes_of_the_whole_chain():
    group = ExceptionGroup("secret", [ValueError("secret"), with_status("APIStatusError", status_code=529)])
    text = content_log.trace(raised(RuntimeError("secret"), raised(group)))
    assert "secret" not in text
    assert text.count("Traceback (most recent call last):") == 2 and text.count('test_content_log.py", line ') == 2
    assert text.index("ExceptionGroup\n  + ValueError\n  + APIStatusError 529") < text.index("RuntimeError")


def logged(call):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(content_log.Formatter("%(levelname)s - %(message)s"))
    logger = logging.Logger("library")
    logger.addHandler(handler)
    call(logger)
    return stream.getvalue()


def test_the_formatter_covers_loggers_that_know_nothing_of_it(monkeypatch):
    error = raised(ValueError("secret"))

    def log(logger):
        logger.error("update %d failed: %s: %s", 7, "ValueError", error)
        logger.error("again", exc_info=error)
        logger.info("%(a)s", {"a": 1})
        logger.info("100%")

    text = logged(log)
    assert text.startswith("ERROR - update 7 failed: ValueError: ValueError\nERROR - again\nTraceback (most")
    assert "secret" not in text and text.endswith("INFO - 1\nINFO - 100%\n")
    monkeypatch.setenv("LOG_CONTENT", "1")
    assert logged(log).count("ValueError: secret") == 2


@pytest.mark.parametrize("args, text", [
    ((ValueError("secret 100%"),), "ValueError"),  # the exception is the message
    ((ValueError("secret %s"), "secret"), "ValueError"),
    (("%(name)s: %(error)s", {"name": "job", "error": ValueError("secret")}), "job: ValueError"),
    (("failed: %s", {"error": ValueError("secret"), "n": 2}), "failed: {'error': 'ValueError', 'n': 2}"),
    (("%d failed: %s", 2, [ValueError("secret"), {"why": (KeyError("secret"), 1)}]),
     "2 failed: ['ValueError', {'why': ('KeyError', 1)}]"),
    (("%r", ValueError("secret")), "'ValueError'"),
])
def test_an_exception_is_found_wherever_the_call_put_it(args, text):
    assert logged(lambda logger: logger.error(*args)) == f"ERROR - {text}\n"


def test_the_record_itself_is_left_alone(caplog):
    error = ValueError("secret")
    record = logging.LogRecord("x", logging.ERROR, "f", 1, "failed: %s", (error,), None)
    assert content_log.Formatter("%(message)s").format(record) == "failed: ValueError"
    assert record.args == (error,) and record.msg == "failed: %s"  # other handlers see what was logged


async def test_errors_nobody_awaited_are_logged_without_their_text(caplog):
    from bot.app import _loop_error

    async def fail():
        raise ValueError("secret")

    asyncio.get_running_loop().set_exception_handler(_loop_error)
    task = asyncio.create_task(fail(), name="job-7")
    await asyncio.sleep(0.01)
    del task
    gc.collect()
    assert "Task exception was never retrieved (job-7)\nTraceback" in caplog.text and "ValueError" in caplog.text
    assert "secret" not in caplog.text
    _loop_error(None, {"message": "Unclosed client session", "client_session": object()})
    assert "Unclosed client session (-)" in caplog.text


def test_the_switch_is_announced_at_startup(monkeypatch, caplog):
    content_log.warn_if_enabled()
    assert not caplog.records
    monkeypatch.setenv("LOG_CONTENT", "yes")
    content_log.warn_if_enabled()
    assert [r.levelname for r in caplog.records] == ["WARNING"]


def test_models_without_a_price_are_named_at_startup(monkeypatch, caplog):
    from bot import app

    monkeypatch.setattr(app.models, "unpriced_models", lambda: [])
    app.warn_unpriced_models()
    assert not caplog.records
    monkeypatch.setattr(app.models, "unpriced_models", lambda: ["new-model", "other-model"])
    app.warn_unpriced_models()
    (record,) = caplog.records
    assert record.levelname == "WARNING" and "No price known for new-model, other-model: the budgets" in record.getMessage()


def test_libraries_that_quote_a_chat_are_quiet(monkeypatch):
    """An MCP server's address can hold its password, and a PDF library quotes the page it stumbles over."""
    names = ("httpx", "httpx2", "mcp", "urllib3", "pypdf")
    levels = {name: logging.getLogger(name).level for name in names}
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: None)
    try:
        with warnings.catch_warnings(record=True) as shown:
            content_log.setup()
            quiet = {
                "httpx": logging.INFO, "httpx2": logging.INFO, "mcp.client.streamable_http": logging.ERROR,
                "urllib3.connection": logging.WARNING, "pypdf.generic._data_structures": logging.ERROR,
            }
            for name, level in quiet.items():
                assert not logging.getLogger(name).isEnabledFor(level), name
            warnings.warn_explicit("Cell A2: secret", UserWarning, "x.py", 1, module="openpyxl.worksheet._reader")
            assert shown == []
    finally:
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)
