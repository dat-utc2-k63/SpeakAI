#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SpeakAI-Eval — Stop Native App Processes (Web + AI GPU Backend)
# Pass '--all' to also stop Nginx and PostgreSQL.
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT_DIR/.run"
STOP_ALL=0
if [[ "${1:-}" == "--all" ]]; then
  STOP_ALL=1
fi

stop_pid_file() {
  local name="$1"
  local pid_file="$2"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "Đang dừng ${name} (PID=${pid})..."
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
  else
    echo "${name}: không thấy PID file."
  fi
}

stop_pid_file "Next.js Web" "$RUN_DIR/web.pid"
stop_pid_file "FastAPI AI GPU" "$RUN_DIR/backend.pid"
stop_pid_file "Qdrant Vector DB" "$RUN_DIR/qdrant.pid"

if [[ "$STOP_ALL" -eq 1 ]]; then
  echo "Đang dừng Nginx và PostgreSQL..."
  nginx -s stop >/dev/null 2>&1 || service nginx stop >/dev/null 2>&1 || true
  service postgresql stop >/dev/null 2>&1 || true
fi

echo "[OK] Đã dừng xong."
