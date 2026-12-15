#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SpeakAI-Eval — Start Native Bare-Metal Services (NO Docker, NO Systemd Req.)
# Starts: PostgreSQL -> Qdrant (:6333) -> FastAPI AI GPU (:8000) -> Next.js Web (:3000) -> Nginx (:80)
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/scripts/load_env.sh"
  load_env_file "$ROOT_DIR/.env"
fi

LOG_DIR="$ROOT_DIR/logs"
RUN_DIR="$ROOT_DIR/.run"
VENV_PY="$ROOT_DIR/.venv/bin/python"
MEDIA_DIR="${MEDIA_ROOT:-/var/lib/speakai/media}"
AUDIO_TEMP="${SPEAKAI_AUDIO_TEMP_DIR:-/var/lib/speakai/audio_temp}"
WEB_HOST_VAL="${WEB_HOST:-127.0.0.1}"
WEB_PORT_VAL="${WEB_PORT:-3000}"
GPU_HOST_VAL="${SPEAKAI_HOST:-127.0.0.1}"
GPU_PORT_VAL="${SPEAKAI_PORT:-8000}"
PG_HOST_VAL="${POSTGRES_HOST:-127.0.0.1}"
PG_PORT_VAL="${POSTGRES_PORT:-5432}"
QDRANT_PORT_VAL="${QDRANT_PORT:-6333}"
QDRANT_CFG_FILE="${QDRANT_CONFIG_PATH:-/etc/speakai/qdrant.yaml}"

mkdir -p "$LOG_DIR" "$RUN_DIR" "$MEDIA_DIR" "$AUDIO_TEMP"
chmod 755 "$MEDIA_DIR" "$AUDIO_TEMP" 2>/dev/null || true

# ── CPU thread budget (cgroup-aware) to avoid 64-thread oversubscription on VPS ──
detect_cpu_budget() {
  local n quota period
  n="$(nproc 2>/dev/null || echo 4)"
  (( n > 4 )) && n=4
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r quota period < /sys/fs/cgroup/cpu.max || true
    if [[ "${quota:-}" =~ ^[0-9]+$ && "${period:-}" =~ ^[0-9]+$ && "$period" -gt 0 ]]; then
      n=$(( (quota + period - 1) / period ))
    fi
  elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
    quota="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1)"
    period="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 0)"
    if [[ "$quota" =~ ^[0-9]+$ && "$period" =~ ^[0-9]+$ && "$period" -gt 0 ]]; then
      n=$(( (quota + period - 1) / period ))
    fi
  fi
  (( n < 2 )) && n=2
  (( n > 8 )) && n=8
  echo "$n"
}
CPU_THREADS_VAL="${SPEAKAI_CPU_THREADS:-$(detect_cpu_budget)}"
export SPEAKAI_CPU_THREADS="$CPU_THREADS_VAL" OMP_NUM_THREADS="$CPU_THREADS_VAL" OPENBLAS_NUM_THREADS="$CPU_THREADS_VAL" MKL_NUM_THREADS="$CPU_THREADS_VAL" NUMEXPR_NUM_THREADS="$CPU_THREADS_VAL" ORT_NUM_THREADS="$CPU_THREADS_VAL"
echo "  -> CPU threads budget: ${CPU_THREADS_VAL}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[ERROR] Không tìm thấy Python .venv tại $VENV_PY. Chạy 'bash scripts/setup_ubuntu.sh' trước." >&2
  exit 1
fi

STANDALONE_SERVER="$ROOT_DIR/web/.next/standalone/server.js"
if [[ ! -f "$STANDALONE_SERVER" ]]; then
  echo "[ERROR] Chưa build Next.js standalone ($STANDALONE_SERVER). Chạy 'bash scripts/setup_ubuntu.sh' trước." >&2
  exit 1
fi

# ── 1. Ensure PostgreSQL ──────────────────────────────────────────────────────
echo "[1/5] Kiểm tra PostgreSQL (${PG_HOST_VAL}:${PG_PORT_VAL})..."
if ! pg_isready -h "$PG_HOST_VAL" -p "$PG_PORT_VAL" >/dev/null 2>&1; then
  service postgresql start >/dev/null 2>&1 || true
  if ! pg_isready -h "$PG_HOST_VAL" -p "$PG_PORT_VAL" >/dev/null 2>&1 && command -v pg_ctlcluster >/dev/null 2>&1; then
    for ver_dir in /etc/postgresql/*; do
      [[ -d "$ver_dir" ]] || continue
      pg_ctlcluster "$(basename "$ver_dir")" main start >/dev/null 2>&1 || true
    done
  fi
fi

for _ in $(seq 1 20); do
  if pg_isready -h "$PG_HOST_VAL" -p "$PG_PORT_VAL" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
pg_isready -h "$PG_HOST_VAL" -p "$PG_PORT_VAL" >/dev/null 2>&1 || {
  echo "[ERROR] PostgreSQL chưa sẵn sàng trên ${PG_HOST_VAL}:${PG_PORT_VAL}." >&2
  exit 1
}

# ── Stop stale app processes cleanly before launch ────────────────────────────
stop_pid_file() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
  fi
}

stop_pid_file "$RUN_DIR/backend.pid"
stop_pid_file "$RUN_DIR/web.pid"
stop_pid_file "$RUN_DIR/qdrant.pid"

# ── 2. Start Qdrant Vector DB (127.0.0.1:6333) ────────────────────────────────
echo "[2/5] Khởi động Qdrant Vector DB (127.0.0.1:${QDRANT_PORT_VAL})..."
QDRANT_OK=0
if [[ -x /usr/local/bin/qdrant && -f "$QDRANT_CFG_FILE" ]]; then
  nohup /usr/local/bin/qdrant --config-path "$QDRANT_CFG_FILE" > "$LOG_DIR/qdrant.log" 2>&1 &
  QDRANT_PID=$!
  echo "$QDRANT_PID" > "$RUN_DIR/qdrant.pid"
  for _ in $(seq 1 15); do
    if ! kill -0 "$QDRANT_PID" 2>/dev/null; then
      echo "[WARN] Qdrant thoát sớm (xem $LOG_DIR/qdrant.log) — RAG tạm tắt." >&2
      rm -f "$RUN_DIR/qdrant.pid"
      break
    fi
    if curl -fsS "http://127.0.0.1:${QDRANT_PORT_VAL}/readyz" >/dev/null 2>&1; then
      QDRANT_OK=1
      break
    fi
    sleep 1
  done
  if [[ "$QDRANT_OK" -eq 1 ]]; then
    echo "  -> Qdrant sẵn sàng (PID=${QDRANT_PID})."
    "$VENV_PY" "$ROOT_DIR/scripts/seed_qdrant_rag.py" --if-empty || echo "  -> [WARN] Seed Qdrant RAG tạm bỏ qua."
  fi
else
  echo "  -> [INFO] Chưa cài /usr/local/bin/qdrant hoặc thiếu $QDRANT_CFG_FILE — bỏ qua Qdrant (chạy setup_ubuntu.sh để cài)."
fi

# ── 3. Start FastAPI AI GPU Backend (:8000) ───────────────────────────────────
echo "[3/5] Khởi động FastAPI AI GPU Backend (${GPU_HOST_VAL}:${GPU_PORT_VAL})..."

CUDA_LIB_DIRS="$("$VENV_PY" - <<'PY' 2>/dev/null || true
import os, site
from pathlib import Path

dirs = []
seen = set()
def add_dir(p):
    if not p: return
    s = str(p)
    if os.path.isdir(s) and s not in seen:
        seen.add(s)
        dirs.append(s)

for mod_name in ("nvidia.cudnn", "nvidia.cublas", "nvidia.cuda_runtime"):
    try:
        mod = __import__(mod_name, fromlist=["__path__"])
        for p in getattr(mod, "__path__", []) or []:
            add_dir(os.path.join(p, "lib"))
    except Exception:
        pass
try:
    import torch
    t_dir = Path(torch.__file__).resolve().parent
    add_dir(t_dir / "lib")
    for sub in ("cudnn", "cublas", "cuda_runtime"):
        add_dir(t_dir.parent / "nvidia" / sub / "lib")
except Exception:
    pass
for root in list(site.getsitepackages()) + [site.getusersitepackages()]:
    if not root: continue
    for sub in ("cudnn", "cublas", "cuda_runtime"):
        add_dir(os.path.join(root, "nvidia", sub, "lib"))
import glob
for root in list(site.getsitepackages()) + [site.getusersitepackages()]:
    if not root: continue
    for p in glob.glob(os.path.join(root, "nvidia", "*", "lib")):
        add_dir(p)
    add_dir(os.path.join(root, "ctranslate2.libs"))
print(":".join(dirs))
PY
)"
for sys_cuda_dir in /usr/local/cuda/lib64 /usr/local/cuda-12.4/lib64 /usr/lib/x86_64-linux-gnu; do
  [[ -d "$sys_cuda_dir" ]] && CUDA_LIB_DIRS="${CUDA_LIB_DIRS:+${CUDA_LIB_DIRS}:}${sys_cuda_dir}"
done

export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/speaker-diarize${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "$CUDA_LIB_DIRS" ]]; then
  export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export SPEAKAI_HOST="$GPU_HOST_VAL"
export SPEAKAI_PORT="$GPU_PORT_VAL"

nohup "$VENV_PY" -u "$ROOT_DIR/backend_api.py" > "$LOG_DIR/backend.log" 2>&1 &
GPU_PID=$!
echo "$GPU_PID" > "$RUN_DIR/backend.pid"

# ── 4. Start Next.js Standalone Server (:3000) ────────────────────────────────
echo "[4/5] Khởi động Next.js Standalone (${WEB_HOST_VAL}:${WEB_PORT_VAL})..."
nohup env HOSTNAME="$WEB_HOST_VAL" PORT="$WEB_PORT_VAL" NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 \
  node "$STANDALONE_SERVER" > "$LOG_DIR/web.log" 2>&1 &
WEB_PID=$!
echo "$WEB_PID" > "$RUN_DIR/web.pid"

# ── 5. Render & Reload/Start Nginx (:80) ──────────────────────────────────────
echo "[5/5] Cập nhật & khởi động Nginx (:80)..."
if [[ -f "$ROOT_DIR/nginx/nginx.conf" ]]; then
  python3 - "$ROOT_DIR/nginx/nginx.conf" /etc/nginx/sites-available/speakai \
    "$WEB_PORT_VAL" "$GPU_PORT_VAL" "${MEDIA_DIR%/}" <<'PY'
from pathlib import Path
import sys

tpl, out, web_port, gpu_port, media_root = sys.argv[1:6]
txt = Path(tpl).read_text(encoding="utf-8")
txt = (
    txt.replace("127.0.0.1:3000;", f"127.0.0.1:{web_port};")
    .replace("127.0.0.1:8000;", f"127.0.0.1:{gpu_port};")
    .replace("/var/lib/speakai/media/", f"{media_root}/")
)
Path(out).write_text(txt, encoding="utf-8")
PY
  ln -sf /etc/nginx/sites-available/speakai /etc/nginx/sites-enabled/speakai
  rm -f /etc/nginx/sites-enabled/default
fi

nginx -t >/dev/null
if pgrep -x nginx >/dev/null 2>&1; then
  nginx -s reload
else
  service nginx start >/dev/null 2>&1 || nginx
fi

# ── Wait for Healthchecks ─────────────────────────────────────────────────────
echo "Đang chờ AI GPU models & Web server khởi tạo (có thể mất 15-60s lần đầu)..."
WEB_OK=0
GPU_OK=0
for i in $(seq 1 120); do
  if ! kill -0 "$GPU_PID" 2>/dev/null; then
    echo "[ERROR] FastAPI GPU backend thoát sớm! Xem 40 dòng cuối $LOG_DIR/backend.log:" >&2
    tail -n 40 "$LOG_DIR/backend.log" >&2 || true
    exit 1
  fi
  if ! kill -0 "$WEB_PID" 2>/dev/null; then
    echo "[ERROR] Next.js web server thoát sớm! Xem 40 dòng cuối $LOG_DIR/web.log:" >&2
    tail -n 40 "$LOG_DIR/web.log" >&2 || true
    exit 1
  fi
  if [[ "$WEB_OK" -eq 0 ]] && curl -fsS "http://127.0.0.1:${WEB_PORT_VAL}/api/health" >/dev/null 2>&1; then
    WEB_OK=1
  fi
  if [[ "$GPU_OK" -eq 0 ]] && curl -fsS "http://127.0.0.1:${GPU_PORT_VAL}/health" >/dev/null 2>&1; then
    GPU_OK=1
  fi
  if [[ "$WEB_OK" -eq 1 && "$GPU_OK" -eq 1 ]]; then
    break
  fi
  if (( i % 5 == 0 )); then
    echo "  ... đang chờ (${i}/120): Web=${WEB_OK}, GPU=${GPU_OK}"
  fi
  sleep 2
done

if [[ "$WEB_OK" -ne 1 || "$GPU_OK" -ne 1 ]]; then
  echo "[ERROR] Timeout chờ healthcheck (WEB_OK=${WEB_OK}, GPU_OK=${GPU_OK})." >&2
  echo "--- web.log ---" >&2
  tail -n 30 "$LOG_DIR/web.log" >&2 || true
  echo "--- backend.log ---" >&2
  tail -n 30 "$LOG_DIR/backend.log" >&2 || true
  exit 1
fi

NGINX_WEB=0
NGINX_GPU=0
curl -fsS "http://127.0.0.1/api/health" >/dev/null 2>&1 && NGINX_WEB=1 || true
curl -fsS "http://127.0.0.1/gpu/health" >/dev/null 2>&1 && NGINX_GPU=1 || true

echo ""
echo "============================================================"
echo "  SpeakAI-Eval Bare-Metal Stack ĐANG CHẠY!"
echo "  Public URL : ${PUBLIC_BASE_URL:-http://n2.ckey.vn:2658}"
echo "  Local URL  : http://127.0.0.1"
echo "  Health     : Web=${WEB_OK} | GPU=${GPU_OK} | Qdrant=${QDRANT_OK} | Nginx Web=${NGINX_WEB} | Nginx GPU=${NGINX_GPU}"
echo "  Logs       : $LOG_DIR/web.log, $LOG_DIR/backend.log & $LOG_DIR/qdrant.log"
echo "============================================================"
