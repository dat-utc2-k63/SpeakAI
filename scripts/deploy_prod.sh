#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SpeakAI-Eval — Bare-Metal Update, Migration, Rebuild & Restart (NO Docker)
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f .env ]]; then
  echo "[ERROR] Không tìm thấy .env tại $ROOT_DIR. Hãy chạy 'bash scripts/setup_ubuntu.sh' trước." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$ROOT_DIR/scripts/load_env.sh"
load_env_file "$ROOT_DIR/.env"

PG_HOST="${POSTGRES_HOST:-127.0.0.1}"
PG_PORT="${POSTGRES_PORT:-5432}"
PG_USER="${POSTGRES_USER:-speakai}"
PG_PASS="${POSTGRES_PASSWORD:-speakai_pg_2026}"
PG_DB="${POSTGRES_DB:-speakai}"

echo "[1/3] Áp dụng SQL schema/migrations..."
VENV_PIP="$ROOT_DIR/.venv/bin/pip"
if [[ -x "$VENV_PIP" ]]; then
  if ! "$ROOT_DIR/.venv/bin/python" -c "import qdrant_client, fastembed" >/dev/null 2>&1; then
    echo "  -> Cài qdrant-client & fastembed cho RAG..."
    "$VENV_PIP" install "qdrant-client>=1.12.0" "fastembed>=0.4.2" --retries 3 --timeout 120 || echo "[WARN] Bỏ qua cài qdrant-client/fastembed."
  fi
fi
PGPASSWORD="$PG_PASS" psql -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$PG_DB" \
  -v ON_ERROR_STOP=1 -f "$ROOT_DIR/db/schema.sql" >/dev/null
if [[ -d "$ROOT_DIR/db/migrations" ]]; then
  for mig in "$ROOT_DIR"/db/migrations/*.sql; do
    [[ -f "$mig" ]] || continue
    echo "  -> Migration: $(basename "$mig")"
    PGPASSWORD="$PG_PASS" psql -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$PG_DB" \
      -v ON_ERROR_STOP=1 -f "$mig" >/dev/null
  done
fi

echo "[2/3] Rebuild Next.js production standalone..."
pushd "$ROOT_DIR/web" >/dev/null
export NEXT_TELEMETRY_DISABLED=1
if [[ -f package-lock.json ]]; then
  npm ci
else
  npm install
fi
npm run build
rm -rf .next/standalone/.next/static
mkdir -p .next/standalone/.next
cp -R .next/static .next/standalone/.next/static
if [[ -d public ]]; then
  rm -rf .next/standalone/public
  cp -R public .next/standalone/public
fi
popd >/dev/null

echo "[3/3] Khởi động lại toàn bộ dịch vụ bare-metal..."
exec bash "$ROOT_DIR/scripts/start_server.sh"
