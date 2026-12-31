#!/usr/bin/env bash
# Production deploy script. Runs ON THE SERVER, streamed over SSH by
# .github/workflows/deploy.yml:
#
#   ssh prod 'REF=<git ref> ROOT=<checkout path> bash -s' < deploy/remote_deploy.sh
#
# Required environment: REF (branch, tag or full commit SHA to deploy) and ROOT (the
# git checkout holding docker-compose.yml, .env and data/). Optional: HEALTH_TIMEOUT,
# seconds to wait for the bot to come up (default 90), and SANDBOX_BUILD_TIMEOUT, the
# wait used instead when the deploy changes the sandbox image's build files (default
# 1200: the bot builds that image before it starts, apt layers plus Chromium).
# With DIAGNOSTICS=1 it changes nothing and only prints the state of the stack (REF is
# not needed); the workflow runs it that way after a failed deploy.
#
# The output of a deploy is public (so are the repository's Actions logs) and the bot's
# log is not: it can hold private chats, whichever version wrote it. Nothing here
# prints that log; bot_report shows the container's state and the few lines it knows.
#
# What it does: refuses to run over locally modified tracked files, updates the
# checkout to REF, installs the .env the workflow uploaded as .env.new (the old one is
# kept as .env.bak), rebuilds and restarts the compose stack and waits until the bot
# container is running and has logged "is running". Nothing here touches data/.
# Compose reads COMPOSE_PROFILES from that .env: with COMPOSE_PROFILES=tunnel the
# cloudflared service is pulled and started too (`up --remove-orphans` keeps a
# service of a disabled profile; stop it with `docker compose --profile tunnel stop`).
#
# Everything lives in functions and the last line calls main: the script arrives on
# stdin, and bash reads a function definition completely before running anything, so
# no command can swallow the rest of the script by reading stdin. main also gets
# stdin redirected from /dev/null for the same reason.
set -euo pipefail

log() { printf '\n==> %s\n' "$*"; }

bot_container() { docker compose ps -q -a bot 2>/dev/null | head -n 1; }

container_status() { docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || echo missing; }

container_started_at() { docker inspect -f '{{.State.StartedAt}}' "$1" 2>/dev/null || echo unknown; }

# Wait up to $1 seconds until the bot container is running and logged "is running"
# since its current start (aiogram logs "Bot @name is running" on startup), then
# make sure it is still the same running container 5 s later, so a crash right after
# the start line is not reported as success.
wait_for_bot() {  # reads the log, never prints it
  local timeout=$1 deadline cid started logs
  deadline=$((SECONDS + timeout))
  while [ "$SECONDS" -lt "$deadline" ]; do
    cid=$(bot_container)
    if [ -n "$cid" ] && [ "$(container_status "$cid")" = running ]; then
      started=$(container_started_at "$cid")
      logs=$(docker logs --since "$started" "$cid" 2>&1 || true)
      if [[ "$logs" == *"is running"* ]]; then
        sleep 5
        if [ "$(container_status "$cid")" = running ] && [ "$(container_started_at "$cid")" = "$started" ]; then
          return 0
        fi
      fi
    fi
    sleep 5
  done
  return 1
}

# The lines of the bot's log (stdin) that are safe to publish: known startup messages of
# the bot, and where it crashed (files, lines and the class of the error, not its message).
# Everything else is only counted. A traceback is a crash when it goes through main_bot.py:
# one that was logged by a bot that ran on, or quoted in a chat, does not and is left out.
# awk first reads the list of the bot's files, then the log.
safe_log_lines() {
  LC_ALL=C awk '
    function known(logger, text) {
      if (logger == "__main__") return text ~ /^(Secure container system initiali[sz]|TELEGRAM_BOT_TOKEN is not set|No one can talk to the bot)/
      if (logger == "data_guard") return text ~ /^Links in workspaces: /
      if (logger == "content_log") return text ~ /^LOG_CONTENT is on/
      if (logger == "bot.app") return text ~ /^(Bot @[A-Za-z0-9_]+ is running|Using local Telegram Bot API at |Could not register the command menu|No price known for |Shutting down)/
      if (logger == "bot.widgets") return text ~ /^(Widgets: |Widgets are not supported |Could not tell whether the Bot API server supports widgets)/
      if (logger == "bot.oauth_web") return text ~ /^(PUBLIC_BASE_URL is not set|OAuth callback endpoint |Could not start the OAuth callback endpoint|OAUTH_TLS_CERT)/
      if (logger == "secure_container.main") return text ~ /^(Initializing secure|Using WORKSPACE_ROOT|Host data path|WORKSPACE_ROOT not set|Docker is available|Docker initialization failed|Continuing without|Successfully patched|Failed to patch|Error initializing)/
      if (logger == "secure_container.container_manager") return text ~ /^(Building image|Successfully built image|Failed to build image|Could not build |Persistent sandbox sessions are unavailable|Failed to initialize Docker client|Dockerfile not found|entrypoint.sh not found|Image )/
      if (logger == "secure_container.sessions") return text ~ /^(Sandbox sessions ready|Sandbox egress filter|Sandbox network |Creating sandbox network|SANDBOX_)/
      if (logger == "aiogram.dispatcher") return text ~ /^(Start polling|Run polling for bot|Polling stopped|Connection established|Received [A-Z]+ signal)/
      return 0
    }
    function keep(line) { gsub(/bot[0-9]+:[A-Za-z0-9_-]+/, "bot<token>", line); kept[++n] = substr(line, 1, 300) }
    function end_trace(   i) {
      for (i = 1; crash && i <= lines; i++) keep(trace[i])
      lines = crash = in_trace = chained = 0
    }
    files_list { own["/app/" substr($0, 5)] = 1; next }
    { total++ }
    /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]:[0-9][0-9],[0-9][0-9][0-9] - [A-Za-z0-9_.]+ - [A-Z]+ - / {
      end_trace()
      rest = substr($0, 27)
      logger = rest; sub(/ - .*/, "", logger); rest = substr(rest, length(logger) + 4)
      level = rest; sub(/ - .*/, "", level); text = substr(rest, length(level) + 4)
      if (known(logger, text)) keep($0)
      else if (logger == "aiogram.dispatcher" && text ~ /^Failed to fetch updates - [A-Za-z0-9_]+:/) {
        sub(/^Failed to fetch updates - /, "", text); sub(/:.*/, "", text)
        keep(substr($0, 1, 23) " - aiogram.dispatcher - " level " - Failed to fetch updates - " text)
      }
      next
    }
    /^(During handling of the above exception, another exception occurred|The above exception was the direct cause of the following exception):$/ { chained = 1; next }
    /^Traceback \(most recent call last\):$/ {
      if (!chained) end_trace()  # else one crash with the error that led to it
      in_trace = 1; frames = chained = 0; head = $0
      next
    }
    in_trace && /^  File "[^"]+", line [0-9]+(, in [A-Za-z0-9_.<>]+)?$/ {
      path = $0; sub(/^  File "/, "", path); sub(/".*/, "", path)
      library = path ~ /^\/usr\/local\/lib\/python[0-9.]+\//
      if (!(path in own) && !library) { if (!frames) in_trace = 0; next }  # not the bot: code of a user
      if (!frames++) trace[++lines] = head
      trace[++lines] = $0
      if (path == "/app/main_bot.py") crash = 1
      next
    }
    in_trace && /^[ \t]/ { next }
    in_trace && frames && /^[A-Za-z_][A-Za-z0-9_.]*(:|$)/ { sub(/:.*/, ""); trace[++lines] = $0; in_trace = 0; next }
    { in_trace = 0 }
    END {
      end_trace()
      first = n > 80 ? n - 79 : 1
      for (i = first; i <= n; i++) print kept[i]
      printf "(%d other line(s) of the log left out: they can hold private chats)\n", total - (n - first + 1)
    }
  ' files_list=1 <(git ls-files app 2>/dev/null) files_list=0 -
}

# The state of the stack and of the bot, safe to print into a public log.
bot_report() {
  local cid state
  docker compose ps || true
  cid=$(bot_container)
  if [ -z "$cid" ]; then
    echo "There is no bot container."
    return 0
  fi
  echo
  state=$(docker inspect -f 'state={{.State.Status}} exit_code={{.State.ExitCode}} out_of_memory={{.State.OOMKilled}} restarts={{.RestartCount}} started={{.State.StartedAt}}' "$cid" 2>/dev/null || echo "state=unknown")
  echo "bot: $state"
  { docker logs --tail 5000 "$cid" 2>&1 || true; } | safe_log_lines
  echo "To read it on the server: cd $ROOT && docker compose logs --tail 200 bot"
}

refuse_if_dirty() {
  local dirty
  dirty=$(git status --porcelain --untracked-files=no)
  [ -z "$dirty" ] && return 0
  {
    echo "ERROR: tracked files are modified on the server; refusing to deploy over them:"
    echo "$dirty"
    echo
    echo "Fix it on the server first, then re-run the workflow:"
    echo "  cd $ROOT && git diff          # see what changed"
    echo "  git stash                     # set the change aside, or"
    echo "  git checkout -- <file>        # drop it, or commit and push it"
    echo "(.env and data/ are ignored by git and never part of this check.)"
  } >&2
  exit 1
}

checkout_ref() {
  git fetch --prune --tags origin
  if git show-ref --verify --quiet "refs/remotes/origin/$REF"; then
    # A branch: move (or create) the local branch to the remote tip.
    if git show-ref --verify --quiet "refs/heads/$REF"; then
      local ahead
      ahead=$(git rev-list --count "origin/$REF..$REF")
      if [ "$ahead" -gt 0 ]; then
        echo "WARNING: local branch $REF had $ahead unpushed commit(s) at $(git rev-parse --short "$REF"); they are left behind."
      fi
    fi
    git checkout -q -B "$REF" "origin/$REF"
  else
    # A tag or a commit SHA: fetch it explicitly when unknown, then check it out detached.
    git rev-parse --verify --quiet "${REF}^{commit}" >/dev/null || git fetch origin "$REF"
    git checkout -q --detach "$REF"
  fi
}

install_env_file() {
  if [ ! -f .env.new ]; then
    log "No .env.new was uploaded; keeping the current .env"
    return 0
  fi
  if [ -f .env ]; then
    cp -p .env .env.bak
    chmod 600 .env.bak
  fi
  mv -f .env.new .env
  chmod 600 .env
  log "Installed the new .env ($(wc -l < .env) lines); the previous one is kept as .env.bak"
}

main() {
  : "${ROOT:?ROOT (checkout path on the server) is not set}"
  if [ -n "${DIAGNOSTICS:-}" ]; then
    cd "$ROOT"
    bot_report
    return 0
  fi
  : "${REF:?REF (git ref to deploy) is not set}"
  local health_timeout="${HEALTH_TIMEOUT:-90}" build_timeout="${SANDBOX_BUILD_TIMEOUT:-1200}" previous

  export BUILDKIT_PROGRESS=plain DOCKER_CLI_HINTS=false GIT_TERMINAL_PROMPT=0

  cd "$ROOT"
  previous=$(git rev-parse --short HEAD)
  log "Deploying '$REF' in $ROOT (currently at $(git log -1 --oneline))"

  refuse_if_dirty

  log "Fetching and checking out '$REF'"
  checkout_ref
  log "Checked out $(git log -1 --oneline)"

  install_env_file

  # The bot builds secure-container:<hash of these files> at startup, before it logs "is running".
  if ! git diff --quiet "$previous" HEAD -- app/secure_container/Dockerfile \
      app/secure_container/entrypoint.sh app/secure_container/requirements.txt; then
    if (( build_timeout > health_timeout )); then
      log "The sandbox image changed and is rebuilt at startup: waiting up to ${build_timeout}s instead of ${health_timeout}s"
      health_timeout=$build_timeout
    fi
  fi

  log "Pulling the telegram-bot-api image (best effort; rich messages need Bot API >= 10.1, widgets >= 10.4)"
  docker compose pull --quiet telegram-bot-api || echo "WARNING: pull failed, keeping the current image"

  # Profile services (cloudflared with COMPOSE_PROFILES=tunnel in .env) are started by the "up" below;
  # `config --services` lists only the active ones, so nothing is pulled for a disabled profile.
  if docker compose config --services 2>/dev/null | grep -qx cloudflared; then
    log "Pulling the cloudflared image (best effort; COMPOSE_PROFILES=tunnel)"
    docker compose pull --quiet cloudflared || echo "WARNING: pull failed, keeping the current image"
  fi

  log "Building the bot image"
  docker compose build --pull bot

  log "Starting the stack"
  docker compose up -d --remove-orphans

  log "Waiting up to ${health_timeout}s for the bot to start"
  if ! wait_for_bot "$health_timeout"; then
    {
      echo "ERROR: the bot container is not running or did not log 'is running' within ${health_timeout}s."
      echo "The previous commit was $previous and the previous .env is .env.bak (manual rollback:"
      echo "git checkout $previous && mv .env.bak .env && docker compose up -d --build)."
      echo "Note: the first start on a fresh server also builds the sandbox image, which takes longer."
    } >&2
    bot_report
    exit 1
  fi

  log "Bot is running"
  bot_report
  log "Deployed $(git log -1 --oneline)"

  docker image prune -f >/dev/null || true
}

main "$@" </dev/null
