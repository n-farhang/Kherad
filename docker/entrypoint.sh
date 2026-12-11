#!/bin/sh
# Start the workspace on the review under /data/reviews.
#
# Which review the printed link opens: KHERAD_REVIEW if set, else the review
# most recently written to under the data directory (every review there is
# served regardless, exactly as run-workspace.sh does), else a new one created
# from KHERAD_PROTOCOL (default: the readmission demo protocol shipped in the image). The access token comes from
# KHERAD_TOKEN; without it the server generates one and prints the URL,
# which `docker compose logs workspace` shows.
#
# KHERAD_HOST is the bind address, 127.0.0.1 unless set: with host
# networking (compose.host.yaml) the workspace is then as private as the bare
# launcher. With a bridged network (compose.yaml) it has to be set to 0.0.0.0
# for a published port to reach it, and then --insecure-allow-remote is passed;
# that is safe only while the port is published on the host's loopback address. The default
# used to be 0.0.0.0, so a plain `docker run -p 8080:8080` served the access
# token in clear on every interface of the host. Binding every interface is
# now something a deployment says, not something it gets. Put TLS in front
# before exposing it on a real interface.
set -eu

DATA_DIR="${KHERAD_DATA_DIR:-/data/reviews}"
REVIEW="${KHERAD_REVIEW:-}"
PROTOCOL="${KHERAD_PROTOCOL:-/app/examples/readmission_ml_review.json}"
REVIEWER="${KHERAD_REVIEWER:-reviewer}"
HOST="${KHERAD_HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
case "$HOST" in
  127.0.0.1|localhost|::1) REMOTE="" ;;
  *) REMOTE="--insecure-allow-remote" ;;
esac

# The bind mount keeps the host's ownership. A container running as another
# user cannot write there, and without this the first sign is sqlite failing.
if ! mkdir -p "$DATA_DIR" 2>/dev/null || ! [ -w "$DATA_DIR" ]; then
  echo "cannot write to $DATA_DIR as user $(id -u):$(id -g)." >&2
  echo "  ./data on the host belongs to someone else. Start the container as yourself:" >&2
  echo "    KHERAD_UID=\$(id -u) KHERAD_GID=\$(id -g) docker compose up -d" >&2
  echo "  or give the directory to that user:  sudo chown -R $(id -u):$(id -g) data" >&2
  exit 1
fi

# On a bridged network 127.0.0.1 is this container, not the machine the model
# server runs on. An address from .env that says loopback is rewritten to the
# name Docker gives the host, so one .env serves the launcher and the container.
if [ -n "$REMOTE" ]; then
  to_host() { printf '%s' "$1" | sed -E 's#^(https?://)(127\.0\.0\.1|localhost)([:/]|$)#\1host.docker.internal\3#'; }
  for name in KHERAD_LLM_BASE_URL OPENAI_BASE_URL NINEROUTER_BASE_URL KHERAD_VISION_LLM_BASE_URL KHERAD_PLANNER_BASE_URL; do
    eval "value=\${$name:-}"
    [ -n "$value" ] || continue
    moved=$(to_host "$value")
    [ "$moved" = "$value" ] && continue
    export "$name=$moved"
    echo "$name: $value is this container; using $moved (the host)"
  done
  # 9router's address has a loopback default of its own when the variable is unset.
  if [ -n "${NINEROUTER_API_KEY:-}" ] && [ -z "${NINEROUTER_BASE_URL:-}" ]; then
    export NINEROUTER_BASE_URL="http://host.docker.internal:20128/v1"
  fi
fi

if [ -z "$REVIEW" ]; then
  # The reviews are the directories; _deleted.jsonl is the tombstone log. With
  # several, the link opens the one most recently written to, as the launcher
  # does; refusing here made the container exit and restart forever under
  # compose's restart policy.
  found=$(for dir in "$DATA_DIR"/*/; do [ -d "$dir" ] && basename "$dir"; done | grep -v '^_' | sort || true)
  count=$(printf '%s\n' "$found" | grep -c . || true)
  if [ "$count" -eq 1 ]; then
    REVIEW="$found"
  elif [ "$count" -gt 1 ]; then
    # shellcheck disable=SC2012  # review ids are directory names kherad created
    latest=$(ls -t "$DATA_DIR"/*/review.sqlite3 2>/dev/null | head -n 1 || true)
    REVIEW=$( [ -n "$latest" ] && basename "$(dirname "$latest")" || printf '%s\n' "$found" | head -n 1 )
    echo "$count reviews under $DATA_DIR; the link opens $REVIEW (set KHERAD_REVIEW to open another; all are served)"
  fi
fi

if [ -z "$REVIEW" ] || [ ! -d "$DATA_DIR/$REVIEW" ]; then
  [ -f "$PROTOCOL" ] || { echo "no review under $DATA_DIR and no protocol at $PROTOCOL" >&2; exit 1; }
  echo "creating a review from $PROTOCOL"
  if [ -n "$REVIEW" ]; then
    created=$(kherad init --config "$PROTOCOL" --data-dir "$DATA_DIR" --review-id "$REVIEW")
  else
    created=$(kherad init --config "$PROTOCOL" --data-dir "$DATA_DIR")
  fi
  echo "$created"
  REVIEW=$(printf '%s\n' "$created" | sed -n 's/^created review //p' | head -1)
fi

echo "review    : $REVIEW"
echo "reviewer  : $REVIEWER"
echo "data      : $DATA_DIR"
echo "model     : ${KHERAD_LLM_MODEL:-<none: heuristic placeholders>} at ${KHERAD_LLM_BASE_URL:-<default endpoint>}"

# What the configured models need, before the link: a server that is not
# running or a model that was never pulled is said here, with the command that
# fixes it. It reports only; the workspace starts either way.
kherad doctor --container || true

# shellcheck disable=SC2086  # REMOTE is empty or one flag
exec kherad serve "$REVIEW" \
  --data-dir "$DATA_DIR" --reviewer "$REVIEWER" \
  --host "$HOST" --port "$PORT" $REMOTE "$@"
