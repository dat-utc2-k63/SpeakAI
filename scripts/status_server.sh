#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT_DIR/.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/scripts/load_env.sh"
  load_env_file "$ROOT_DIR/.env"
fi

RUN_DIR="$ROOT_DIR/.run"
WEB_PORT_VAL="${WEB_PORT:-3000}"
GPU_PORT_VAL="${SPEAKAI_PORT:-8000}"
PG_HOST_VAL="${POSTGRES_HOST:-127.0.0.1}"
PG_PORT_VAL="${POSTGRES_PORT:-5432}"
QDRANT_PORT_VAL="${QDRANT_PORT:-6333}"
QDRANT_COLL_VAL="${QDRANT_COLLECTION:-speakai_asr_corrections}"

echo "=== SpeakAI-Eval Bare-Metal Status ==="

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[GPU]"
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
fi

echo "[PostgreSQL ${PG_HOST_VAL}:${PG_PORT_VAL}]"
pg_isready -h "$PG_HOST_VAL" -p "$PG_PORT_VAL" || echo "  DOWN"

echo "[Qdrant Vector DB 127.0.0.1:${QDRANT_PORT_VAL}]"
if [[ -f "$RUN_DIR/qdrant.pid" ]] && kill -0 "$(cat "$RUN_DIR/qdrant.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
  Q_READY="$(curl -fsS "http://127.0.0.1:${QDRANT_PORT_VAL}/readyz" 2>/dev/null || echo 'not-ready')"
  Q_COLL="$(curl -fsS "http://127.0.0.1:${QDRANT_PORT_VAL}/collections/${QDRANT_COLL_VAL}" 2>/dev/null || echo 'collection-not-created')"
  echo "  PID=$(cat "$RUN_DIR/qdrant.pid") | readyz=${Q_READY} | ${Q_COLL}"
else
  echo "  DOWN"
fi

echo "[FastAPI AI GPU :${GPU_PORT_VAL}]"
if [[ -f "$RUN_DIR/backend.pid" ]] && kill -0 "$(cat "$RUN_DIR/backend.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
  echo "  PID=$(cat "$RUN_DIR/backend.pid") | $(curl -fsS "http://127.0.0.1:${GPU_PORT_VAL}/health" 2>/dev/null || echo 'health unreachable')"
else
  echo "  DOWN"
fi

echo "[Next.js Web :${WEB_PORT_VAL}]"
if [[ -f "$RUN_DIR/web.pid" ]] && kill -0 "$(cat "$RUN_DIR/web.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
  echo "  PID=$(cat "$RUN_DIR/web.pid") | $(curl -fsS "http://127.0.0.1:${WEB_PORT_VAL}/api/health" 2>/dev/null || echo 'health unreachable')"
else
  echo "  DOWN"
fi

echo "[Nginx :80]"
if pgrep -x nginx >/dev/null 2>&1; then
  echo "  RUNNING | /api/health=$(curl -fsS http://127.0.0.1/api/health 2>/dev/null || echo FAIL)"
else
  echo "  DOWN"
fi
