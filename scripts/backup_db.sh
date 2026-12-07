#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SpeakAI-Eval — Bare-Metal PostgreSQL & Local Media Backup Script (NO Docker)
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/scripts/load_env.sh"
  load_env_file "$ROOT_DIR/.env"
fi

BACKUP_DIR="${ROOT_DIR}/backups"
RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-14}"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"

PG_HOST="${POSTGRES_HOST:-127.0.0.1}"
PG_PORT="${POSTGRES_PORT:-5432}"
PG_USER="${POSTGRES_USER:-speakai}"
PG_PASS="${POSTGRES_PASSWORD:-speakai_pg_2026}"
PG_DB="${POSTGRES_DB:-speakai}"
MEDIA_DIR="${MEDIA_ROOT:-/var/lib/speakai/media}"

DB_FILE="${BACKUP_DIR}/speakai_db_${STAMP}.sql.gz"
MEDIA_FILE="${BACKUP_DIR}/speakai_media_${STAMP}.tar.gz"

echo "[1/3] Sao lưu PostgreSQL (${PG_HOST}:${PG_PORT}/${PG_DB}) -> ${DB_FILE}"
PGPASSWORD="$PG_PASS" pg_dump \
  -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$PG_DB" \
  --clean --if-exists --no-owner --no-privileges \
  | gzip -9 > "$DB_FILE"

echo "[2/3] Sao lưu thư mục media (${MEDIA_DIR}) -> ${MEDIA_FILE}"
if [[ -d "$MEDIA_DIR" ]]; then
  tar -czf "$MEDIA_FILE" -C "$MEDIA_DIR" .
else
  echo "[WARN] Không tìm thấy thư mục ${MEDIA_DIR}, bỏ qua backup media."
fi

echo "[3/3] Dọn backup cũ hơn ${RETENTION_DAYS} ngày..."
find "$BACKUP_DIR" -type f -name 'speakai_*' -mtime "+${RETENTION_DAYS}" -delete

ls -lh "$BACKUP_DIR" | tail -n 10
echo "[OK] Hoàn tất backup lúc ${STAMP}."
