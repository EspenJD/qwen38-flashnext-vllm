#!/usr/bin/env bash
# Block until the server answers /health, or report why it never will.
#
#   ./wait-healthy.sh <container> [timeout_seconds] [port]
#
# Boot is slow, and it gets slower with deeper speculation: the draft depth
# widens the CUDA-graph capture set, and every size is captured before the
# server binds its port. The default timeout is generous on purpose — a short
# one here reads as a crash when it is really just patience.
set -uo pipefail

NAME="${1:?usage: wait-healthy.sh <container> [timeout_seconds] [port]}"
TIMEOUT="${2:-900}"
PORT="${3:-8000}"
DEADLINE=$(( $(date +%s) + TIMEOUT ))

fail() {
  echo "FAILED: $1" >&2
  docker logs --tail 40 "$NAME" 2>&1 | tail -40 >&2
  exit 1
}

while :; do
  # Check the container before the port, not after. A previous server still
  # bound to the port answers /health perfectly well, so testing the port first
  # reports success for a launch that actually failed — and you then benchmark
  # the old process without noticing.
  # tail -1 because docker inspect leaves a blank line on stdout when the
  # container is absent, which would otherwise land inside the message.
  status=$(docker inspect "$NAME" --format '{{.State.Status}}' 2>/dev/null | tail -1)
  [[ "$status" == "running" ]] || fail "$NAME is '${status:-missing}'"

  if curl -fsS -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "healthy: $NAME"
    exit 0
  fi

  (( $(date +%s) <= DEADLINE )) || fail "$NAME still not healthy after ${TIMEOUT}s"

  sleep 10
done
