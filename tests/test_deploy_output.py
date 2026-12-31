"""What a deploy prints: the repository and its Actions logs are public, the bot's log is not.

``bot_report`` of deploy/remote_deploy.sh runs for real, in bash, with a fake ``docker`` whose log
holds private text in every shape the bot (an older version included) has written it."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy" / "remote_deploy.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"

pytestmark = pytest.mark.skipif(not shutil.which("bash") or not shutil.which("git"), reason="needs bash and git")

STARTUP = """\
2026-12-30 03:00:00,001 - data_guard - INFO - Links in workspaces: not followed (data is mounted nosymfollow)
2026-12-30 03:00:01,002 - secure_container.main - INFO - Initializing secure container system...
2026-12-30 03:00:02,003 - secure_container.sessions - WARNING - Sandbox egress filter NOT active (no iptables): sandboxes can reach private networks
2026-12-30 03:00:03,004 - __main__ - INFO - Secure container system initialized successfully!
2026-12-30 03:00:04,005 - bot.app - INFO - Bot @gall_bot is running (streaming=True, local_api=True)
2026-12-30 03:00:05,006 - aiogram.dispatcher - INFO - Start polling
"""

PRIVATE = """\

Response: Message(content=[TextBlock(text='SECRET diagnosis for Anna', type='text')])
Question: SECRET how do I tell my boss
that I am leaving - SECRET second line
Tool result: {"card": "SECRET 4111"}
    SECRET indented line
2026-12-30 03:10:00,001 - secure_container.container_manager - INFO - Running command in container secure-container-777-ab: cat SECRET.txt
2026-12-30 03:10:00,002 - secure_container.sessions - INFO - Replaying saved packages in sandbox-777-ab: {'apt': ['SECRET']}
2026-12-30 03:10:00,003 - secure_container.container_manager - ERROR - Container error: Command 'SECRET' returned non-zero exit status 1
2026-12-30 03:10:00,004 - bot.oauth_web - INFO - OAuth callback for SECRET-server of 777
2026-12-30 03:10:00,005 - bot.app - ERROR - Could not notify 777 about timeout: SECRET
2026-12-30 03:10:00,006 - bot.agent_runner - ERROR - Turn failed: SECRET
and its SECRET continuation
2026-12-30 03:10:00,007 - aiogram.event - ERROR - Cause exception while process update id=1 by bot id=2
ValueError: SECRET
Traceback (most recent call last):
  File "/app/bot/agent_runner.py", line 10, in run_turn
    raise ValueError("SECRET")
ValueError: SECRET
2026-12-30 03:10:01,007 - aiogram.dispatcher - ERROR - Failed to fetch updates - TelegramNetworkError: timeout https://x/bot123:SECRET/getUpdates
2026-12-30 03:10:02,001 - __main__ - INFO - SECRET line of a user's own script
2026-12-30 03:10:02,002 - data_guard - WARNING - SECRET
2026-12-30 03:10:02,003 - content_log - WARNING - SECRET
print of my traceback:
Traceback (most recent call last):
  File "/home/runner/workspace/SECRET.py", line 3, in SECRET_function
  File "/usr/local/lib/python3.12/json/decoder.py", line 5, in decode
SECRET.CustomError: SECRET
Traceback (most recent call last):
  File "/app/models.py", line 3, in SECRET_function
SECRETError
"""

CRASH = """\
Traceback (most recent call last):
  File "/app/main_bot.py", line 60, in <module>
    main()
  File "/app/bot/app.py", line 33, in create_bot
    return Bot(token="SECRET")
           ^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/aiogram/client/bot.py", line 9, in __init__
aiogram.utils.token.TokenValidationError: Token is invalid! SECRET
SECRET second line of the message

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/app/main_bot.py", line 62, in <module>
RuntimeError: SECRET
"""


@pytest.fixture
def server(tmp_path):
    """Runs the script the way the workflow does, on a server with this log and container state."""
    root = tmp_path / "check out"
    (root / "app" / "bot").mkdir(parents=True)
    for name in ("main_bot.py", "models.py", "bot/app.py", "bot/agent_runner.py"):
        (root / "app" / name).write_text("")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(git + args, check=True, capture_output=True)
    fake = tmp_path / "bin" / "docker"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/bash\necho "$*" >> "$FAKE/calls"\n'
        'case "$1 $2" in\n'
        '  "compose ps") if [ "$3" = -q ]; then cat "$FAKE/cid"; else echo "NAME STATUS"; fi ;;\n'
        '  "inspect -f") case "$3" in *RestartCount*) cat "$FAKE/state" ;; *StartedAt*) echo t0 ;; *) echo running ;; esac ;;\n'
        '  logs\\ *) cat "$FAKE/log" >&2 ;;\n'
        'esac\n'
    )
    fake.chmod(0o755)

    def run(log, state="state=running exit_code=0 out_of_memory=false restarts=0 started=t0", cid="abc\n", script=None):
        for name, text in (("log", log), ("state", state + "\n"), ("cid", cid), ("calls", "")):
            (tmp_path / name).write_text(text)
        env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", "FAKE": str(tmp_path),
               "ROOT": str(root), "DIAGNOSTICS": "1"}
        done = subprocess.run(["bash", "-s"], input=script or SCRIPT.read_text(), env=env, capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stderr
        return done.stdout + done.stderr

    run.calls = lambda: (tmp_path / "calls").read_text().splitlines()
    return run


def test_startup_lines_are_shown_and_chats_are_not(server):
    out = server(STARTUP + PRIVATE)
    assert "SECRET" not in out and "777" not in out
    for line in STARTUP.splitlines():
        assert line in out
    assert "2026-12-30 03:10:01,007 - aiogram.dispatcher - ERROR - Failed to fetch updates - TelegramNetworkError\n" in out
    assert "bot: state=running exit_code=0" in out
    left_out = len(PRIVATE.splitlines()) - 1
    assert f"({left_out} other line(s) of the log left out" in out
    assert "docker compose logs --tail 200 bot" in out  # where the operator reads the rest


def test_a_crash_shows_where_not_what(server):
    crashes = STARTUP + PRIVATE + CRASH + STARTUP + CRASH
    out = server(crashes, state="state=restarting exit_code=1 out_of_memory=false restarts=4 started=t0")
    assert "SECRET" not in out
    assert "exit_code=1" in out and "restarts=4" in out
    crash = [
        'Traceback (most recent call last):',
        '  File "/app/main_bot.py", line 60, in <module>',
        '  File "/app/bot/app.py", line 33, in create_bot',
        '  File "/usr/local/lib/python3.12/site-packages/aiogram/client/bot.py", line 9, in __init__',
        'aiogram.utils.token.TokenValidationError',
        'Traceback (most recent call last):',
        '  File "/app/main_bot.py", line 62, in <module>',
        'RuntimeError',
    ]
    assert out.count("\n".join(crash) + "\n") == 2  # both starts
    assert "agent_runner.py" not in out and "models.py" not in out  # logged or quoted, not a crash


def test_a_file_that_cannot_be_compiled_is_named(server):
    out = server('Traceback (most recent call last):\n  File "/app/main_bot.py", line 60, in <module>\n'
                 '  File "/app/bot/app.py", line 3\n    x = = "SECRET"\n        ^\nSyntaxError: invalid SECRET\n')
    assert '  File "/app/bot/app.py", line 3\nSyntaxError\n' in out and "SECRET" not in out


def test_a_token_in_a_startup_line_is_masked_and_a_long_line_is_cut(server):
    line = "2026-12-30 03:00:04,005 - bot.app - WARNING - Could not register the command menu: http://x/bot123:AbC-d_9/set"
    out = server(f"{line} {'x' * 5000}\n")
    assert "bot<token>/set" in out and "AbC-d_9" not in out and "x" * 400 not in out


def test_no_container_and_an_empty_log(server):
    assert "There is no bot container." in server("SECRET\n", cid="")
    assert not any(call.startswith("logs") for call in server.calls())
    assert "(0 other line(s)" in server("")


def test_diagnostics_change_nothing(server):
    server(STARTUP)
    assert {" ".join(c.split()[:2]) for c in server.calls()} == {"compose ps", "inspect -f", "logs --tail"}


def test_the_health_check_reads_the_log_without_printing_it(server):
    script = SCRIPT.read_text()
    assert script.rstrip().endswith('main "$@" </dev/null')
    check = script.rstrip().removesuffix('main "$@" </dev/null') + 'sleep() { :; }\nwait_for_bot 5 </dev/null && echo healthy\n'
    assert server(STARTUP + PRIVATE, script=check) == "healthy\n"


def test_nothing_else_in_a_deploy_reads_the_log():
    script, workflow = SCRIPT.read_text(), WORKFLOW.read_text()
    code = [line for line in script.splitlines() if not re.match(r"\s*(#|echo )", line)]
    assert [line.strip() for line in code if re.search(r"\blogs (?!==)", line) and "docker" in line] == [
        'logs=$(docker logs --since "$started" "$cid" 2>&1 || true)',
        '{ docker logs --tail 5000 "$cid" 2>&1 || true; } | safe_log_lines',
    ]
    assert "echo \"$logs" not in script
    assert not re.search(r"\b(docker|compose)\b[^\n]*\blogs\b", workflow)
    assert "DIAGNOSTICS=1" in workflow and "ref: ${{ inputs.ref }}" not in workflow  # never an older ref's script


def test_the_container_logs_are_rotated():
    compose = (ROOT / "docker-compose.yml").read_text()
    services = re.findall(r"^  ([a-z-]+):.*\n((?:^    .*\n|\n)+)", compose.split("services:\n")[1], re.M)
    assert [name for name, _ in services] == ["telegram-bot-api", "bot", "cloudflared"]
    assert all("logging: *logging" in body for _, body in services)
    assert 'max-size: "' in compose and 'max-file: "' in compose
