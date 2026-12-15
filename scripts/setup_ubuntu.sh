#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SpeakAI-Eval — Native Bare-Metal Ubuntu 22.04 + CUDA 12.4 Installer (NO Docker)
# Tested target: ckeyvn/cuda-12.4.1-runtime-ubuntu22.04 (PostgreSQL + FastAPI GPU + Next.js + Nginx)
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "[ERROR] Vui lòng chạy script này bằng quyền root (hoặc sudo bash scripts/setup_ubuntu.sh)." >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

echo "============================================================"
echo "  SpeakAI-Eval — Bare-Metal Ubuntu 22.04 + CUDA 12.4 Setup"
echo "============================================================"

# ── 1. OS Packages & Node.js 22 LTS ───────────────────────────────────────────
echo "[1/7] Cài đặt gói hệ thống (PostgreSQL, Nginx, FFmpeg, Java 17, Python3)..."
apt-get update -y
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg locales tzdata \
  nano tmux \
  build-essential pkg-config git unzip \
  ffmpeg libsndfile1 openjdk-17-jre-headless \
  python3 python3-pip python3-venv python3-dev \
  nginx postgresql postgresql-contrib

locale-gen en_US.UTF-8 C.UTF-8 >/dev/null 2>&1 || true
export LANG=en_US.UTF-8
export LC_ALL=en_US.UTF-8

NODE_MAJOR=0
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -v | sed -E 's/^v([0-9]+).*/\1/' || echo 0)"
fi
if [[ "$NODE_MAJOR" -lt 20 ]]; then
  echo "  -> Cài đặt Node.js 22 LTS (NodeSource)..."
  mkdir -p /etc/apt/keyrings
  curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/nodesource.gpg
  echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" \
    > /etc/apt/sources.list.d/nodesource.list
  apt-get update -y
  apt-get install -y nodejs
fi
echo "  -> Node: $(node -v) | npm: $(npm -v) | Python: $(python3 --version)"

# ── 2. Prepare .env & Persistent Directories ──────────────────────────────────
echo "[2/7] Chuẩn bị file .env và thư mục media/logs..."
if [[ ! -f "$ROOT_DIR/.env" ]]; then
  echo "[ERROR] Không tìm thấy $ROOT_DIR/.env. Vui lòng tạo file .env trước khi chạy setup_ubuntu.sh." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$ROOT_DIR/scripts/load_env.sh"
load_env_file "$ROOT_DIR/.env"

MEDIA_DIR="${MEDIA_ROOT:-/var/lib/speakai/media}"
AUDIO_TEMP="${SPEAKAI_AUDIO_TEMP_DIR:-/var/lib/speakai/audio_temp}"
mkdir -p "$MEDIA_DIR" "$AUDIO_TEMP" "$ROOT_DIR/logs" "$ROOT_DIR/.run" "$ROOT_DIR/backups"
mkdir -p "$ROOT_DIR/pretrained_models" "$ROOT_DIR/transformer_models" "$ROOT_DIR/speaker-diarize/pretrained_models"
chmod 755 /var/lib/speakai "$MEDIA_DIR" "$AUDIO_TEMP" 2>/dev/null || chmod -R a+rX "$(dirname "$MEDIA_DIR")" 2>/dev/null || true

# ── 3. Native PostgreSQL Setup (Container-VPS Safe, No Systemd Required) ──────
echo "[3/7] Khởi động và khởi tạo PostgreSQL..."
ensure_postgres_running() {
  local pg_port="${POSTGRES_PORT:-5432}"
  if pg_isready -h 127.0.0.1 -p "$pg_port" >/dev/null 2>&1; then
    return 0
  fi
  if [[ -z "$(ls -A /etc/postgresql 2>/dev/null || true)" ]] && command -v pg_createcluster >/dev/null 2>&1; then
    local pg_bin_dir
    pg_bin_dir="$(ls -d /usr/lib/postgresql/*/bin 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$pg_bin_dir" ]]; then
      local pg_ver
      pg_ver="$(basename "$(dirname "$pg_bin_dir")")"
      pg_createcluster --locale en_US.UTF-8 "$pg_ver" main --start >/dev/null 2>&1 || true
    fi
  fi
  service postgresql start >/dev/null 2>&1 || true
  if ! pg_isready -h 127.0.0.1 -p "$pg_port" >/dev/null 2>&1; then
    if command -v pg_ctlcluster >/dev/null 2>&1; then
      for ver_dir in /etc/postgresql/*; do
        [[ -d "$ver_dir" ]] || continue
        local ver
        ver="$(basename "$ver_dir")"
        pg_ctlcluster "$ver" main start >/dev/null 2>&1 || true
      done
    fi
  fi
  for _ in $(seq 1 20); do
    if pg_isready -h 127.0.0.1 -p "$pg_port" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "[ERROR] Không thể khởi động PostgreSQL local trên port ${pg_port}." >&2
  exit 1
}

ensure_postgres_running

PG_USER="${POSTGRES_USER:-speakai}"
PG_PASS="${POSTGRES_PASSWORD:-speakai_pg_2026}"
PG_DB="${POSTGRES_DB:-speakai}"
PG_HOST="${POSTGRES_HOST:-127.0.0.1}"
PG_PORT="${POSTGRES_PORT:-5432}"

ROLE_EXISTS="$( (cd /tmp && runuser -u postgres -- psql -tA -v "pg_user=$PG_USER" <<'SQL'
SELECT 1 FROM pg_roles WHERE rolname = :'pg_user';
SQL
) | tr -d '[:space:]' || true )"
if [[ "$ROLE_EXISTS" != "1" ]]; then
  (cd /tmp && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -v "pg_user=$PG_USER" -v "pg_pass=$PG_PASS" <<'SQL'
CREATE ROLE :"pg_user" WITH LOGIN PASSWORD :'pg_pass';
SQL
)
else
  (cd /tmp && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -v "pg_user=$PG_USER" -v "pg_pass=$PG_PASS" <<'SQL'
ALTER ROLE :"pg_user" WITH LOGIN PASSWORD :'pg_pass';
SQL
)
fi

DB_EXISTS="$( (cd /tmp && runuser -u postgres -- psql -tA -v "pg_db=$PG_DB" <<'SQL'
SELECT 1 FROM pg_database WHERE datname = :'pg_db';
SQL
) | tr -d '[:space:]' || true )"
if [[ "$DB_EXISTS" != "1" ]]; then
  (cd /tmp && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -v "pg_user=$PG_USER" -v "pg_db=$PG_DB" <<'SQL'
CREATE DATABASE :"pg_db" WITH OWNER :"pg_user" ENCODING 'UTF8' TEMPLATE template0;
SQL
)
fi

(cd /tmp && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -d "$PG_DB" -v "pg_user=$PG_USER" <<'SQL'
CREATE EXTENSION IF NOT EXISTS pgcrypto;
GRANT ALL PRIVILEGES ON SCHEMA public TO :"pg_user";
ALTER SCHEMA public OWNER TO :"pg_user";
SQL
)

echo "  -> Áp dụng db/schema.sql & migrations..."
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

# ── 4. Python Virtual Environment + CUDA 12.4 PyTorch + AI Dependencies ───────
echo "[4/7] Thiết lập Python .venv & gói AI (CUDA 12.4)..."
VENV_DIR="$ROOT_DIR/.venv"
SYS_HAS_CUDA_TORCH=0
if python3 -c "import torch; assert torch.__version__" >/dev/null 2>&1; then
  if python3 -c "import torch; exit(0 if torch.cuda.is_available() or (torch.version.cuda or '').startswith('12') else 1)" >/dev/null 2>&1; then
    SYS_HAS_CUDA_TORCH=1
  fi
fi

if [[ ! -d "$VENV_DIR" ]]; then
  if [[ "$SYS_HAS_CUDA_TORCH" -eq 1 ]]; then
    echo "  -> Phát hiện PyTorch CUDA trên hệ thống -> tạo .venv kế thừa --system-site-packages"
    python3 -m venv --system-site-packages "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"
"$VENV_PY" -m pip install --upgrade pip wheel setuptools --retries 5 --timeout 120

if ! "$VENV_PY" -c "import torch, torchaudio; assert (torch.version.cuda or '').startswith('12')" >/dev/null 2>&1; then
  echo "  -> Cài đặt PyTorch + Torchaudio (CUDA 12.4 wheels)..."
  "$VENV_PIP" install torch torchaudio \
    --index-url https://download.pytorch.org/whl/cu124 \
    --retries 5 --timeout 120
fi

echo "  -> Cài đặt requirements.txt (giữ nguyên torch CUDA & tách deepfilternet tránh xung đột numpy/packaging)..."
TMP_REQ="$(mktemp)"
TMP_CONSTRAINTS="$(mktemp)"
trap 'rm -f "${TMP_REQ:-}" "${TMP_CONSTRAINTS:-}"' EXIT

"$VENV_PY" -c '
import torch, torchaudio
from pathlib import Path
import sys
Path(sys.argv[1]).write_text(f"torch=={torch.__version__}\ntorchaudio=={torchaudio.__version__}\n", encoding="utf-8")
' "$TMP_CONSTRAINTS"

tr -d '\r' < "$ROOT_DIR/requirements.txt" \
  | grep -vE '^(#|$|(torch|torchaudio|deepfilternet)([><=~!]|$))' > "$TMP_REQ"
"$VENV_PIP" install -c "$TMP_CONSTRAINTS" -r "$TMP_REQ" --retries 5 --timeout 120
rm -f "$TMP_REQ"

echo "  -> Cài đặt deepfilternet==0.5.6 (--no-deps sau khi cài deps an toàn cho numpy>=2.0)..."
(
  "$VENV_PIP" install -c "$TMP_CONSTRAINTS" "appdirs>=1.4,<2.0" "loguru>=0.5" "deepfilterlib==0.5.6" --retries 3 --timeout 60 && \
  "$VENV_PIP" install --no-deps "deepfilternet==0.5.6" --retries 3 --timeout 60
) || echo "[WARN] Bỏ qua deepfilternet (thiếu wheel/Rust) — pipeline tự dùng audio gốc (không làm méo giọng)."
rm -f "$TMP_CONSTRAINTS"

echo "  -> Kiểm tra & đăng ký thư viện NVIDIA CUDA 12 / cuDNN 9 (cho faster-whisper)..."
"$VENV_PY" - <<'PY'
import glob, os, site, subprocess, sys
from pathlib import Path

def find_nvidia_dirs():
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
                add_dir(p)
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
    return dirs

nv_dirs = find_nvidia_dirs()
sys_dirs = ["/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64", "/usr/local/cuda-12.4/lib64"]
has_cudnn9 = any(glob.glob(os.path.join(d, "libcudnn_ops.so.9*")) for d in nv_dirs + sys_dirs)
has_cublas12 = any(glob.glob(os.path.join(d, "libcublas.so.12*")) for d in nv_dirs + sys_dirs)
if not has_cudnn9 or not has_cublas12:
    print("  -> Thiếu libcudnn_ops.so.9 / libcublas.so.12 — cài --no-deps nvidia-cudnn-cu12 nvidia-cublas-cu12...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "nvidia-cudnn-cu12", "nvidia-cublas-cu12"], check=False)
    nv_dirs = find_nvidia_dirs()

if nv_dirs:
    try:
        Path("/etc/ld.so.conf.d/speakai_nvidia.conf").write_text("\n".join(nv_dirs) + "\n", encoding="utf-8")
        subprocess.run(["ldconfig"], check=False)
    except Exception as e:
        print(f"  [WARN] ldconfig notice: {e}")

cudnn9_found = [d for d in nv_dirs + sys_dirs if glob.glob(os.path.join(d, "libcudnn_ops.so.9*"))]
print(f"  -> NVIDIA lib dirs ({len(nv_dirs)}) | libcudnn_ops.so.9 dirs: {cudnn9_found}")
PY

echo "  -> Tải tài nguyên spaCy, NLTK & CPU embeddings (fastembed)..."
if ! "$VENV_PY" -c "import spacy; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
  "$VENV_PY" -m spacy download en_core_web_sm
fi
"$VENV_PY" -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab','averaged_perceptron_tagger_eng','cmudict','stopwords')]"
"$VENV_PY" -c "import language_tool_python; lt = language_tool_python.LanguageTool('en-US'); lt.close()" \
  || echo "[WARN] Warm cache LanguageTool thất bại lúc setup, sẽ tự tải ở lần chạy đầu tiên."
"$VENV_PY" -c "from fastembed import TextEmbedding; import env_config; list(TextEmbedding(model_name=env_config.get_qdrant_embed_model()).embed(['warm up']))" \
  || echo "[WARN] Warm cache fastembed thất bại lúc setup, sẽ tự tải ở lần chạy đầu tiên."

echo "  -> Cài đặt Qdrant native binary (local vector DB cho RAG, chỉ bind 127.0.0.1:6333)..."
QDRANT_VER="${QDRANT_VERSION:-v1.13.4}"
QDRANT_STORAGE_DIR="${QDRANT_STORAGE_DIR:-/var/lib/speakai/qdrant}"
QDRANT_CFG_FILE="${QDRANT_CONFIG_PATH:-/etc/speakai/qdrant.yaml}"
mkdir -p "$QDRANT_STORAGE_DIR/storage" "$QDRANT_STORAGE_DIR/snapshots" "$(dirname "$QDRANT_CFG_FILE")"

cat > "$QDRANT_CFG_FILE" <<QCFG
log_level: INFO
storage:
  storage_path: ${QDRANT_STORAGE_DIR}/storage
  snapshots_path: ${QDRANT_STORAGE_DIR}/snapshots
service:
  host: 127.0.0.1
  http_port: ${QDRANT_PORT:-6333}
  grpc_port: 6334
  enable_tls: false
telemetry_disabled: true
QCFG

if [[ ! -x /usr/local/bin/qdrant ]]; then
  ARCH_RAW="$(uname -m)"
  if [[ "$ARCH_RAW" == "aarch64" || "$ARCH_RAW" == "arm64" ]]; then
    QDRANT_ARCH="aarch64-unknown-linux-musl"
  else
    QDRANT_ARCH="x86_64-unknown-linux-musl"
  fi
  QDRANT_URL_DL="https://github.com/qdrant/qdrant/releases/download/${QDRANT_VER}/qdrant-${QDRANT_ARCH}.tar.gz"
  QDRANT_TMP_DIR="$(mktemp -d)"
  if curl -fL --retry 3 --connect-timeout 15 -o "$QDRANT_TMP_DIR/qdrant.tar.gz" "$QDRANT_URL_DL"; then
    tar -xzf "$QDRANT_TMP_DIR/qdrant.tar.gz" -C "$QDRANT_TMP_DIR"
    install -m 0755 "$QDRANT_TMP_DIR/qdrant" /usr/local/bin/qdrant
    echo "  -> Đã cài Qdrant $(/usr/local/bin/qdrant --version 2>/dev/null || echo "$QDRANT_VER") tại /usr/local/bin/qdrant"
  else
    echo "[WARN] Không tải được Qdrant binary từ GitHub (${QDRANT_URL_DL}) — backend vẫn chạy bình thường (RAG sẽ tạm tắt)."
  fi
  rm -rf "$QDRANT_TMP_DIR"
else
  echo "  -> Đã có /usr/local/bin/qdrant ($(/usr/local/bin/qdrant --version 2>/dev/null || echo 'installed'))"
fi

echo "  -> Kiểm tra nhanh toàn bộ thư viện AI, ASR & Qdrant RAG..."
"$VENV_PY" - <<'PY'
import importlib, sys
required = [
    "torch", "torchaudio", "torch_geometric", "faster_whisper", "ctranslate2",
    "transformers", "peft", "accelerate", "huggingface_hub", "modelscope",
    "spacy", "nltk", "wordfreq", "language_tool_python",
    "qdrant_client", "fastembed",
    "fastapi", "uvicorn", "psycopg", "soundfile", "yaml",
]
missing = []
for mod in required:
    try:
        importlib.import_module(mod)
    except Exception as e:
        missing.append(f"{mod}: {e}")
if missing:
    print("[ERROR] Thiếu hoặc lỗi import gói:", missing, file=sys.stderr)
    sys.exit(1)
import spacy, torch
spacy.load("en_core_web_sm")
try:
    import df.enhance  # noqa: F401
    dfn_status = "enabled"
except Exception as e:
    dfn_status = f"disabled ({e})"
print(f"  -> [OK] torch={torch.__version__} (cuda={torch.cuda.is_available()}) | spaCy=en_core_web_sm | DeepFilterNet={dfn_status}")
try:
    import ctranslate2
    print(f"  -> [OK] ctranslate2={ctranslate2.__version__} cuda_devices={ctranslate2.get_cuda_device_count()}")
except Exception as e:
    print(f"  -> [WARN] ctranslate2 CUDA check: {e}")
PY

# ── 5. Build Next.js Standalone Web Frontend ──────────────────────────────────
echo "[5/7] Build Next.js production standalone..."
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

# ── 6. Configure Native Nginx Reverse Proxy (:80 -> Web :3000 & GPU :8000) ────
echo "[6/7] Cấu hình Nginx reverse proxy native (:80)..."
WEB_PORT_VAL="${WEB_PORT:-3000}"
GPU_PORT_VAL="${SPEAKAI_PORT:-8000}"
MEDIA_CLEAN="${MEDIA_DIR%/}"

python3 - "$ROOT_DIR/nginx/nginx.conf" /etc/nginx/sites-available/speakai \
  "$WEB_PORT_VAL" "$GPU_PORT_VAL" "$MEDIA_CLEAN" <<'PY'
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
nginx -t

# ── 7. Make Scripts Executable & Finish ───────────────────────────────────────
echo "[7/7] Hoàn tất thiết lập quyền chạy script..."
chmod +x "$ROOT_DIR"/scripts/*.sh

echo ""
echo "============================================================"
echo "  [OK] Cài đặt hoàn tất cho Ubuntu 22.04 + CUDA 12.4!"
echo "  Bước tiếp theo:"
echo "    1) Kiểm tra .env (đặc biệt LLM_API_KEY & thư mục model weights)"
echo "    2) Khởi động stack: bash scripts/start_server.sh"
echo "    3) Truy cập UI    : ${PUBLIC_BASE_URL:-http://n2.ckey.vn:2658}"
echo "============================================================"
