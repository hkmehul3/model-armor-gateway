#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REDIS_PORT=6399
API_PORT=18080
REDIS_BIN="/opt/homebrew/bin/redis-server"
REDIS_CLI="/opt/homebrew/bin/redis-cli"

cleanup() {
  if [[ -n "${UVICORN_PID:-}" ]]; then
    kill "$UVICORN_PID" 2>/dev/null || true
    wait "$UVICORN_PID" 2>/dev/null || true
  fi
  "$REDIS_CLI" -p "$REDIS_PORT" shutdown nosave 2>/dev/null || true
}
trap cleanup EXIT

echo ">>> Starting ephemeral Redis server on 127.0.0.1:${REDIS_PORT}..."
"$REDIS_BIN" --port "$REDIS_PORT" --bind 127.0.0.1 --save "" --appendonly no --daemonize yes --loglevel warning
for _ in $(seq 1 20); do
  if "$REDIS_CLI" -p "$REDIS_PORT" ping >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done
"$REDIS_CLI" -p "$REDIS_PORT" ping

echo ">>> Running full pytest suite against LIVE Redis..."
ARMOR_TEST_REDIS_URL="redis://127.0.0.1:${REDIS_PORT}/15" .venv/bin/pytest -q

echo ">>> Flushing Redis DB 0 before benchmark..."
"$REDIS_CLI" -p "$REDIS_PORT" -n 0 FLUSHDB >/dev/null

echo ">>> Starting live Uvicorn FastAPI gateway on 127.0.0.1:${API_PORT}..."
ARMOR_REDIS_URL="redis://127.0.0.1:${REDIS_PORT}/0" \
ARMOR_REDIS_FALLBACK_TO_MEMORY=false \
ARMOR_RATE_LIMIT_ENABLED=true \
ARMOR_RATE_LIMIT_REQUESTS_PER_WINDOW=50000 \
ARMOR_STRIKE_LOCKOUT_ENABLED=false \
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --loop uvloop --http httptools --log-level warning &
UVICORN_PID=$!

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

echo ">>> Gateway /health response:"
curl -s "http://127.0.0.1:${API_PORT}/health"
echo ""

echo ">>> Running live HTTP + Redis benchmark (500 req/scenario, c=20)..."
.venv/bin/python -m benchmarks.benchmark \
  --base-url "http://127.0.0.1:${API_PORT}" \
  --requests 500 \
  --concurrency 20 \
  --output benchmarks/results.json

echo ">>> Removing temporary in-process results..."
rm -f benchmarks/results_inproc.json
echo ">>> Done!"
