# Hướng Dẫn Triển Khai Bare-Metal Ubuntu 22.04 + CUDA 12.4 (Không Docker)

Hệ thống **SpeakAI-Eval** được cấu hình chạy **trực tiếp trên Ubuntu 22.04 + CUDA 12.4** (không dùng Docker / Docker Compose), phù hợp với các GPU VPS không hỗ trợ nested Docker hoặc systemd.

## Kiến trúc dịch vụ trên Server

* **Nginx Reverse Proxy** (`0.0.0.0:80` -> VPS public `http://n2.ckey.vn:2658` qua NAT `2658 -> 80`):
  * `/` -> Next.js Standalone Production (`127.0.0.1:3000`)
  * `/gpu/` -> FastAPI AI GPU Backend (`127.0.0.1:8000`)
  * `/_internal_media/` -> Phục vụ trực tiếp audio/media lưu tại `MEDIA_ROOT` (`/var/lib/speakai/media`) qua `X-Accel-Redirect`
* **PostgreSQL Local** (`127.0.0.1:5432`) với schema tại `db/schema.sql`
* **AI Pipeline GPU (RTX 3060 12GB VRAM)**: PyTorch CUDA 12.4 + `faster-whisper` (`large-v3-turbo`, FP16 pinned VRAM) + WavLM + ERes2Net

## 1. Upload mã nguồn & model lên VPS

Từ máy local Windows, đồng bộ mã nguồn hoặc `git clone` lên `/opt/SpeakAI-Eval` hoặc `/root/SpeakAI-Eval`:

```bash
ssh root@n2.ckey.vn -p 2657
```

Sau đó đảm bảo các thư mục model (nếu không tải tự động từ HuggingFace/ModelScope) đã có trên server:
* `pretrained_models/faster-whisper-large-v3-turbo/`
* `transformer_models/`
* `speaker-diarize/pretrained_models/`

## 2. Chạy Script Cài Đặt Tự Động (Ubuntu 22.04 + CUDA 12.4)

```bash
cd /path/to/SpeakAI-Eval
chmod +x scripts/*.sh
bash scripts/setup_ubuntu.sh
```

Script `scripts/setup_ubuntu.sh` tự động thực hiện:
1. Cài gói hệ thống (`postgresql`, `nginx`, `ffmpeg`, `libsndfile1`, `openjdk-17-jre-headless`, `Node.js 22 LTS`, `python3-venv`).
2. Tạo `.env` từ `.env.example` (nếu chưa có), cấu hình `COOKIE_SECURE=false` cho HTTP `http://n2.ckey.vn:2658`, tạo `/var/lib/speakai/media` với quyền đọc cho Nginx `www-data`.
3. Khởi tạo PostgreSQL local (hoạt động ngay cả khi container VPS không có systemd), tạo database `speakai` UTF-8 và chạy `db/schema.sql` + `db/migrations/*.sql`.
4. Tạo `.venv`, cài PyTorch CUDA 12.4 (`cu124`) nếu chưa có sẵn, cài `requirements.txt`, `en_core_web_sm` và dữ liệu NLTK/LanguageTool.
5. Build Next.js standalone (`web/.next/standalone/server.js` + static assets).
6. Cấu hình Nginx tại `/etc/nginx/sites-available/speakai` và kiểm tra `nginx -t`.

## 3. Kiểm tra `.env` & Khởi động hệ thống

Kiểm tra các biến quan trọng trong `.env`:
* `PUBLIC_BASE_URL=http://n2.ckey.vn:2658`
* `COOKIE_SECURE=false` *(bắt buộc `false` khi chạy HTTP thuần; chỉ bật `true` nếu đặt HTTPS phía trước)*
* `CORS_ALLOWED_ORIGINS=http://n2.ckey.vn:2658,http://localhost,http://127.0.0.1`
* `LLM_API_KEY=...` *(điền API key DeepSeek/OpenAI-compatible)*

Khởi động toàn bộ stack:

```bash
bash scripts/start_server.sh
```

Truy cập giao diện web tại: **`http://n2.ckey.vn:2658`**

## 4. Vận hành, Xem Log, Dừng & Sao Lưu

* Kiểm tra trạng thái & VRAM GPU: `bash scripts/status_server.sh`
* Xem log realtime:
  * AI GPU Backend: `tail -f logs/backend.log`
  * Next.js Web: `tail -f logs/web.log`
* Dừng ứng dụng (giữ PostgreSQL/Nginx) hoặc dừng tất cả:
  * `bash scripts/stop_server.sh`
  * `bash scripts/stop_server.sh --all`
* Rebuild & khởi động lại sau khi cập nhật code: `bash scripts/deploy_prod.sh`
* Sao lưu Database + Media thủ công hoặc qua cron: `bash scripts/backup_db.sh`
