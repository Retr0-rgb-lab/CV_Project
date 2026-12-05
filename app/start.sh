#!/usr/bin/env bash
# Start the DeskCheck local application (backend + frontend).
#
# The frontend is served from a working copy on the ext4 home directory on purpose:
# /mnt/e is a Windows mount whose read speed is ~7.6 MB/s, and Next.js reads tens of
# thousands of small files. Running it in place makes the first page load take minutes;
# on ext4 it takes seconds. The source of truth stays in this repository and is copied
# on every start, so editing the repo files is enough.
#
# Usage: bash app/start.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${VENV_PY:-$HOME/venvs/deskcheck/bin/python}"
WORK="${WORK:-$HOME/deskcheck_app/frontend}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

if [ ! -x "$VENV_PY" ]; then
  echo "error: python with torch not found at $VENV_PY" >&2
  echo "       create it with: python3 -m venv ~/venvs/deskcheck &&" >&2
  echo "       ~/venvs/deskcheck/bin/pip install torch torchvision ultralytics fastapi uvicorn python-multipart" >&2
  exit 1
fi

echo "==> syncing the frontend source to $WORK"
mkdir -p "$(dirname "$WORK")"
rm -rf "$WORK/app" "$WORK/components" "$WORK/lib"
cp -r "$REPO/app/frontend/." "$WORK/"
if [ ! -d "$WORK/node_modules" ]; then
  echo "==> installing frontend dependencies (first run only)"
  (cd "$WORK" && npm install --no-audit --no-fund)
fi

echo "==> starting the backend on :$BACKEND_PORT"
(cd "$REPO" && nohup "$VENV_PY" app/backend/server.py --port "$BACKEND_PORT" \
  > /tmp/deskcheck_backend.log 2>&1 &)

for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$BACKEND_PORT/api/health" > /dev/null 2>&1; then break; fi
  sleep 1
done
curl -sf "http://127.0.0.1:$BACKEND_PORT/api/health" > /dev/null 2>&1 || {
  echo "error: backend did not come up, see /tmp/deskcheck_backend.log" >&2
  tail -20 /tmp/deskcheck_backend.log >&2
  exit 1
}
echo "    backend ready"

echo "==> starting the frontend on :$FRONTEND_PORT"
(cd "$WORK" && nohup node node_modules/next/dist/bin/next dev -p "$FRONTEND_PORT" \
  > /tmp/deskcheck_frontend.log 2>&1 &)

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$FRONTEND_PORT/" > /dev/null 2>&1; then break; fi
  sleep 1
done

echo
echo "DeskCheck is up:"
echo "  frontend  http://127.0.0.1:$FRONTEND_PORT"
echo "  backend   http://127.0.0.1:$BACKEND_PORT/api/config"
echo
echo "logs: /tmp/deskcheck_backend.log  /tmp/deskcheck_frontend.log"
