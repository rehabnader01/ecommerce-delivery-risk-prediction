#!/usr/bin/env bash
# Entry point for the DeliverIQ Space: one container, two processes.
#
#   1. start uvicorn on 127.0.0.1:8000 (the API stays inside the container)
#   2. poll GET /health until the model has loaded
#   3. start Streamlit on 0.0.0.0:7860, the port the Space publishes
#   4. if either process exits, stop the container so the failure is visible
#
# No process manager package is needed, and nothing here runs as root.

set -euo pipefail

API_HOST="127.0.0.1"
API_PORT="8000"
WEB_PORT="${PORT:-7860}"
HEALTH_ATTEMPTS=90

# Streamlit is the only client, and it runs in this same container, so the
# default address is correct both here and on her laptop.
export API_BASE_URL="http://${API_HOST}:${API_PORT}"
export STREAMLIT_SERVER_HEADLESS=true
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

echo "[start] scoring API on ${API_BASE_URL}"
uvicorn app:app --host "$API_HOST" --port "$API_PORT" --workers 1 &
api_pid=$!

echo "[start] waiting for ${API_BASE_URL}/health"
ready=0
attempt=0
while [ "$attempt" -lt "$HEALTH_ATTEMPTS" ]; do
    attempt=$((attempt + 1))
    if python - "$API_BASE_URL/health" <<'PROBE'
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as response:
        payload = response.read().decode("utf-8", "replace")
        raise SystemExit(0 if response.status == 200 else 1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PROBE
    then
        ready=1
        break
    fi
    if ! kill -0 "$api_pid" 2>/dev/null; then
        echo "[start] the API exited before it became healthy; see the uvicorn output above"
        wait "$api_pid" || true
        exit 1
    fi
    sleep 1
done

if [ "$ready" -ne 1 ]; then
    echo "[start] the API did not answer /health after ${HEALTH_ATTEMPTS}s; stopping"
    kill "$api_pid" 2>/dev/null || true
    exit 1
fi
echo "[start] API healthy after ${attempt} attempt(s)"

echo "[start] Streamlit on 0.0.0.0:${WEB_PORT}"
streamlit run streamlit_app.py \
    --server.address 0.0.0.0 \
    --server.port "$WEB_PORT" \
    --server.headless true \
    --server.fileWatcherType none \
    --browser.gatherUsageStats false &
web_pid=$!

stop_both() {
    kill "$api_pid" "$web_pid" 2>/dev/null || true
}
trap 'stop_both; exit 0' TERM INT

status=1
wait -n "$api_pid" "$web_pid" || status=$?
echo "[start] a process exited (status ${status}); stopping the container"
stop_both
wait || true
exit "${status}"
