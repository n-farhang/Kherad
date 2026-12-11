#!/usr/bin/env bash
#
# Start the KHERAD review workspace.
#
#   ./run-workspace.sh                            # serves every review, on :8080
#   ./run-workspace.sh readmission-ml-demo        # open on a particular review
#   PORT=8090 ./run-workspace.sh                  # a different port
#
# Every review under $DATA_DIR is served whichever one is named; the name only
# decides which the printed link opens. With no name it opens the review most
# recently written to.
#
# The workspace runs in the background. The script reports what it started and
# whether it came up, prints the link, and hands the terminal back; from then on
# everything the server prints goes only to logs/workspace.log, so a refused
# request or a failed gate can be read after the fact. Closing the terminal does
# not stop it. This does, for the workspace on this port:
#
#   fuser -k 8080/tcp                                  # Linux
#   lsof -ti tcp:8080 -sTCP:LISTEN | xargs kill        # macOS
#
# (`pkill -f 'kherad.interfaces.cli serve'` stops every workspace on the machine.)
# The script prints the one for this machine when it has started.
#
# It runs on Linux and macOS with the bash each ships (3.2 on macOS), and uses
# nothing a stock install lacks: no ss, no setsid, no GNU date. On Windows, run
# it inside WSL, or use Docker (README).
#
# Before it starts anything it says what is missing and how to get it: the
# virtualenv, a review, a free port; then `kherad doctor` says whether the
# model in .env can be reached -- Ollama not running, a model never pulled --
# with the command that fixes each. A missing model does not stop the start.
#
# The review is safe to stop at any point: state and provenance are committed
# per action, so nothing is lost and it resumes where it left off.
#
# 9router, the model gateway served beside Ollama, is started too when .env
# gives it a key and nothing is listening on its port yet; it is stopped again
# when the workspace stops. It is bound to 127.0.0.1 -- 9router's own default is every
# interface, which puts the gateway and its keys on the network -- and asked not
# to open a browser, without which it exits when started in the background.
# NINEROUTER_CMD replaces the whole command; NINEROUTER_AUTOSTART=0 leaves it
# alone. Its output goes to logs/9router.log. A restart takes over the 9router
# the stopped workspace started, so it stays up and is stopped with this one.
# If it cannot be started the workspace runs anyway, with its models shown off.
#
# The workspace access token is generated once into .workspace-token and reused,
# so the URL stays the same across restarts and an open browser tab keeps
# working. That file is the only credential the workspace has — it is chmod 600
# and gitignored, and anyone holding it can record decisions under --reviewer.
# Delete it to roll the token.
set -euo pipefail
cd "$(dirname "$0")"

REVIEW="${1:-}"
PORT="${PORT:-8080}"
REVIEWER="${REVIEWER:-local-reviewer}"
DATA_DIR="${DATA_DIR:-data/reviews}"
TOKEN_FILE=".workspace-token"
LOG_FILE="${LOG_FILE:-logs/workspace.log}"

# The script backgrounds the server itself, so `nohup ./run-workspace.sh` is
# never needed -- but when it is used, nohup points stdout at ./nohup.out in
# the repository root. Everything this script prints then goes to the log
# instead, and the empty nohup.out is removed, so the one place to read is
# logs/.
if [ -e nohup.out ] && [ /proc/$$/fd/1 -ef nohup.out ]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  exec >> "$LOG_FILE" 2>&1
  [ -s nohup.out ] || rm -f nohup.out
fi
PYTHON="./.venv/bin/python"
PID_FILE="$(dirname "$LOG_FILE")/workspace-$PORT.pid"

# What stops whatever listens on a port. macOS has a /usr/bin/fuser too, but it
# is another program: it lists who has a file open and knows nothing of ports.
if [ "$(uname)" = Linux ] && command -v fuser >/dev/null; then
  STOP="fuser -k $PORT/tcp"
  kill_port() { fuser -k "$1/tcp" >/dev/null 2>&1 || true; }
elif command -v lsof >/dev/null; then
  STOP="lsof -ti tcp:$PORT -sTCP:LISTEN | xargs kill"
  kill_port() { lsof -ti "tcp:$1" -sTCP:LISTEN 2>/dev/null | xargs kill 2>/dev/null || true; }
else
  # A minimal Linux (a container, a fresh server) has neither. The process id
  # this script records at start is always enough for the workspace itself.
  STOP="kill \$(cat $PID_FILE)"
  kill_port() { :; }
fi
export -f kill_port
# Whether anything accepts a connection on a local port. bash's own /dev/tcp,
# so it needs neither ss (Linux only) nor nc.
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
# Its own session where the system can give it one, so Ctrl-C in this terminal
# does not reach it. macOS has no setsid; nohup is the nearest thing there.
detach() { if command -v setsid >/dev/null; then setsid "$@"; else nohup "$@"; fi; }
now() { date '+%Y-%m-%dT%H:%M:%S%z'; }

if [ ! -x "$PYTHON" ]; then
  echo "no virtualenv at $PYTHON, so nothing is installed yet. From this directory:" >&2
  if ! command -v uv >/dev/null; then
    echo "  1. install uv:  curl -LsSf https://astral.sh/uv/install.sh | sh   (then open a new terminal)" >&2
    echo "  2. uv sync --extra dev" >&2
  else
    echo "  uv sync --extra dev" >&2
  fi
  echo "uv downloads Python 3.12 itself if this machine has none. Then run ./run-workspace.sh again." >&2
  exit 1
fi
if ! "$PYTHON" -c 'import kherad' 2>/dev/null; then
  echo "the virtualenv at .venv does not have kherad installed (an interrupted or older install)." >&2
  echo "  uv sync --extra dev" >&2
  exit 1
fi
if [ -z "$REVIEW" ]; then
  # shellcheck disable=SC2012  # review ids are directory names we created
  latest="$(ls -t "$DATA_DIR"/*/review.sqlite3 2>/dev/null | head -n 1 || true)"
  [ -n "$latest" ] || {
    echo "no reviews under $DATA_DIR yet. Create one from a protocol first:" >&2
    echo "  .venv/bin/kherad init --config examples/readmission_ml_review.json --data-dir $DATA_DIR" >&2
    echo "(that one is a complete example; examples/research_config.json is the template for your own)" >&2
    exit 1
  }
  REVIEW="$(basename "$(dirname "$latest")")"
fi
[ -d "$DATA_DIR/$REVIEW" ] || {
  echo "no review '$REVIEW' under $DATA_DIR. Available:" >&2
  ls "$DATA_DIR" 2>/dev/null | sed 's/^/  /' >&2
  exit 1
}

if [ ! -f "$TOKEN_FILE" ]; then
  "$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  echo "created $TOKEN_FILE (a new access token)"
fi
TOKEN="$(cat "$TOKEN_FILE")"

# Starting a second server on the same port fails obscurely inside Python;
# say so here instead.
if port_open "$PORT"; then
  echo "port $PORT is already in use — the workspace may already be running, here or in Docker." >&2
  echo "  open  http://127.0.0.1:$PORT/?t=$TOKEN" >&2
  echo "  or stop it:  $STOP      (the container: docker compose down)" >&2
  echo "  or use another port:  PORT=8090 ./run-workspace.sh" >&2
  exit 1
fi

# ------------------------------------------------------------------ 9router
env_value() {  # the value .env gives a variable; an exported one wins
  local name="$1"
  if [ -n "${!name:-}" ]; then printf '%s' "${!name}"; return; fi
  [ -f .env ] && sed -n "s/^${name}=//p" .env | tail -n 1 | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
  return 0
}

ROUTER_PID=""
ROUTER_PORT=""
ROUTER_LOG="logs/9router.log"
running() {  # a live process, not a zombie: kill -0 succeeds on both
  local stat
  stat="$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null)" || return 1
  [ -n "$stat" ] && [ "${stat%% *}" != Z ]
}
# The watcher an earlier start left on this 9router (see the end of the script)
# whose workspace has since stopped, as "watcher-pid router-pgid", one per line.
# It is found by its exact arguments -- argv[3] is stop-9router, then the server
# pid, the router pgid and the router port -- not by a pattern, so the search
# cannot match itself.
orphaned_watchers() {
  local dir args
  for dir in /proc/[0-9]*; do
    mapfile -d '' -t args 2>/dev/null < "$dir/cmdline" || continue
    [ "${#args[@]}" -ge 7 ] && [ "${args[3]}" = stop-9router ] && [ "${args[6]}" = "$1" ] || continue
    running "${args[4]}" && continue
    echo "${dir#/proc/} ${args[5]}"
  done
}
# A restart (`fuser -k 8080/tcp; ./run-workspace.sh`) finds 9router still up,
# but the watcher of the workspace that started it is about to stop it. Stop
# that watcher instead and take 9router over, so this workspace stops it in turn.
adopt_9router() {
  local port="$1" watcher pgid adopted=""
  while read -r watcher pgid; do
    kill -- "-$watcher" 2>/dev/null || true   # setsid made it a group leader
    adopted="$pgid"
  done < <(orphaned_watchers "$port")
  [ -n "$adopted" ] || return 1
  # A watcher that had already fired has closed the port by now, or is about to.
  sleep 0.5
  port_open "$port" || return 1
  ROUTER_PID="$adopted"
  ROUTER_PORT="$port"
}
start_9router() {
  [ "$(env_value NINEROUTER_AUTOSTART)" = "0" ] && { echo "9router   : left alone (NINEROUTER_AUTOSTART=0)"; return; }
  local key url port cmd
  key="$(env_value NINEROUTER_API_KEY)"
  [ -n "$key" ] || { echo "9router   : not configured (no NINEROUTER_API_KEY)"; return; }
  url="$(env_value NINEROUTER_BASE_URL)"; url="${url:-http://localhost:20128/v1}"
  port="$(printf '%s' "$url" | sed -nE 's#^[a-z]+://[^/:]+:([0-9]+).*#\1#p')"; port="${port:-20128}"
  if adopt_9router "$port"; then
    echo "9router   : already running on :$port (taken over from the stopped workspace)"; return
  fi
  if port_open "$port"; then
    echo "9router   : already running on :$port"; return
  fi
  cmd="$(env_value NINEROUTER_CMD)"
  cmd="${cmd:-9router --host 127.0.0.1 --port $port --no-browser --skip-update --log}"
  if ! command -v "${cmd%% *}" >/dev/null; then
    echo "9router   : not started -- '${cmd%% *}' is not on PATH; its models will show as off."
    echo "            Install it (needs Node.js):  npm install -g 9router"
    echo "            or set NINEROUTER_CMD in .env to the command that starts it"
    return
  fi
  mkdir -p "$(dirname "$ROUTER_LOG")"
  printf '\n=== %s  %s ===\n' "$(now)" "$cmd" >> "$ROUTER_LOG"
  # Its own session, so Ctrl-C reaches the workspace and the trap below stops it.
  detach bash -c "exec $cmd" >> "$ROUTER_LOG" 2>&1 < /dev/null &
  ROUTER_PID=$!
  ROUTER_PORT="$port"
  for _ in $(seq 1 30); do
    port_open "$port" && { echo "9router   : started on :$port (pid $ROUTER_PID, log $ROUTER_LOG)"; return; }
    kill -0 "$ROUTER_PID" 2>/dev/null || break
    sleep 0.5
  done
  echo "9router   : did not come up on :$port -- see $ROUTER_LOG; its models will show as off"
}
stop_9router() {
  [ -n "$ROUTER_PID" ] || return 0
  # A group where setsid made it a leader, the process alone where it could not.
  kill -- "-$ROUTER_PID" 2>/dev/null || kill "$ROUTER_PID" 2>/dev/null || true
  # Its server detaches into a session of its own, so the process group is not
  # all of it: whatever this script's 9router left listening on its port goes too.
  kill_port "$ROUTER_PORT"
}
echo "review    : $REVIEW"
echo "reviewer  : $REVIEWER"
start_9router
# Whether the model .env names can be reached, and the command that fixes it
# when not. It reports; the workspace starts either way, on placeholders or
# with that model shown off.
"$PYTHON" -m kherad.interfaces.cli doctor || true

# Request logging is off by design -- a per-request line for every poll would
# bury everything -- but refusals, failures and start-up belong somewhere a
# person can read later. Append rather than truncate, with a banner, so a
# problem that appeared two restarts ago is still there.
mkdir -p "$(dirname "$LOG_FILE")"
printf '\n=== %s  review=%s  port=%s ===\n' "$(now)" "$REVIEW" "$PORT" >> "$LOG_FILE"
LOG_START=$(wc -l < "$LOG_FILE")

# In the background and deaf to the terminal closing; nohup execs the server
# itself, so $! is the process the pkill pattern above matches.
KHERAD_TOKEN="$TOKEN" nohup "$PYTHON" -m kherad.interfaces.cli serve "$REVIEW" \
  --data-dir "$DATA_DIR" --reviewer "$REVIEWER" --port "$PORT" >> "$LOG_FILE" 2>&1 < /dev/null &
SERVER_PID=$!

for _ in $(seq 1 60); do
  port_open "$PORT" && break
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 0.5
done
if ! { port_open "$PORT" && kill -0 "$SERVER_PID" 2>/dev/null; }; then
  echo "workspace : failed to start. What it printed, from $LOG_FILE:" >&2
  tail -n +"$((LOG_START + 1))" "$LOG_FILE" | tail -n 15 | sed 's/^/  /' >&2
  echo "The last line is usually the reason. The common ones:" >&2
  echo "  ModuleNotFoundError         the install is incomplete:  uv sync --extra dev" >&2
  echo "  ConfigError: <VARIABLE>     that variable in .env has a value that does not fit; fix or remove it" >&2
  echo "  port ... is already in use  another workspace is there:  $STOP" >&2
  kill "$SERVER_PID" 2>/dev/null || true
  stop_9router
  exit 1
fi
echo "$SERVER_PID" > "$PID_FILE"
echo "workspace : running on :$PORT (pid $SERVER_PID)"

# The server composes the named review after the port opens and prints which
# evaluators it runs on; say that here too. (That no model is configured at
# all, the doctor has already said above, with what to do about it.)
for _ in $(seq 1 40); do
  tail -n +"$((LOG_START + 1))" "$LOG_FILE" | grep -qE '^evaluators: |could not compose' && break
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 0.5
done
tail -n +"$((LOG_START + 1))" "$LOG_FILE" \
  | grep -E '^evaluators: |could not compose' || true

# The 9router this script started goes when the workspace does, however that
# happens. The watcher's command line does not contain the pkill pattern, so
# stopping the workspace does not take the watcher down before it has done this.
if [ -n "$ROUTER_PID" ]; then
  # (A loop, not GNU's `tail --pid`, which macOS does not have.)
  detach bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 2; done
    kill -- "-$2" 2>/dev/null || kill "$2" 2>/dev/null
    kill_port "$3"' \
    stop-9router "$SERVER_PID" "$ROUTER_PID" "$ROUTER_PORT" > /dev/null 2>&1 < /dev/null &
fi

# Ollama's own log beside the workspace's, so a slow or failing model call can
# be read next to the request that made it: which model loaded, on the GPU or
# the CPU, and how long each request took. A systemd-installed Ollama logs to
# the journal, which another user can read only from the systemd-journal group.
# The cursor file makes each follower start where the last one stopped, so a
# restart neither repeats lines nor loses any; the first one starts with the
# Ollama service's own start, which is where it says what hardware it found.
OLLAMA_LOG="logs/ollama.log"
OLLAMA_LOG_STATE=""
if command -v journalctl >/dev/null 2>&1 && systemctl cat ollama >/dev/null 2>&1; then
  if [ -n "$(journalctl -u ollama -n 1 -q --no-pager -o cat 2>/dev/null)" ]; then
    since="$(systemctl show ollama -p ActiveEnterTimestamp --value 2>/dev/null)"
    detach bash -c 'journalctl -u ollama -f -q -o short-iso --no-pager --cursor-file="$3" ${4:+--since "$4"} >> "$2" 2>&1 &
      follower=$!
      while kill -0 "$1" 2>/dev/null; do sleep 2; done
      kill "$follower" 2>/dev/null' \
      follow-ollama "$SERVER_PID" "$OLLAMA_LOG" "logs/.ollama.cursor" "$since" > /dev/null 2>&1 < /dev/null &
    OLLAMA_LOG_STATE="follow"
  else
    OLLAMA_LOG_STATE="unreadable"
  fi
fi

echo
# Once accounts exist (`kherad user add`), each reviewer logs in as themselves
# and the token link no longer opens the page; it still serves scripts.
if [ -s "$DATA_DIR/accounts.json" ]; then
  echo "open      : http://127.0.0.1:$PORT/login"
else
  echo "open      : http://127.0.0.1:$PORT/?t=$TOKEN"
fi
echo "log       : $LOG_FILE"
case "$OLLAMA_LOG_STATE" in
  follow) echo "ollama log: $OLLAMA_LOG (follows the Ollama service while the workspace runs)" ;;
  unreadable) echo "ollama log: not readable by $(id -un); once, run: sudo usermod -aG systemd-journal $(id -un) -- then log in again" ;;
esac
echo
echo "The workspace keeps running in the background: closing this terminal or"
echo "pressing Ctrl-C does not stop it. To stop it:"
echo "    $STOP"
if [ -n "$ROUTER_PID" ]; then
  echo "(that also stops the 9router this script started)"
fi
