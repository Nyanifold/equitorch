#!/usr/bin/env bash
# Build bilingual (/zh and /en) equitorch documentation into site/ and serve on port 9997.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOG="$ROOT/docs-server.log"
PID_FILE="$ROOT/docs-server.pid"

echo "=== Building Chinese docs (/zh/) ... ==="
uv run --no-sync mkdocs build --strict --clean -f "$ROOT/mkdocs.yml" 2>&1 | tail -5

echo "=== Building English docs (/en/) ... ==="
uv run --no-sync mkdocs build --strict --clean -f "$ROOT/mkdocs.en.yml" 2>&1 | tail -5

# Kill any existing server on port 9997
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "=== Stopping old server (pid $OLD_PID) ==="
        kill "$OLD_PID"
        sleep 0.5
    fi
fi

echo "=== Serving unified site on http://localhost:9997 (/en/ and /zh/) ==="
cd "$ROOT/site"
nohup uv run --no-sync --project "$ROOT" python -m http.server 9997 > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "  PID: $PID"
echo "  Log: $LOG"
echo "  Stop: kill $PID"
