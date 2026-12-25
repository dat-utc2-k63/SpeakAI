"""FastAPI local AI backend for SpeakAI pronunciation assessment, speaker diarization, and classroom EN/VI analysis."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parent
for _extra_path in (str(_REPO_ROOT), str(_REPO_ROOT / "speaker-diarize")):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import types
    import torchaudio
    if not hasattr(torchaudio, "backend"):
        torchaudio.backend = types.ModuleType("torchaudio.backend")
    if not hasattr(torchaudio.backend, "common"):
        torchaudio.backend.common = types.ModuleType("torchaudio.backend.common")
        torchaudio.backend.common.AudioMetaData = getattr(
            torchaudio, "AudioMetaData", type("AudioMetaData", (), {})
        )
except Exception:
    pass
import requests
import uvicorn
from fastapi import BackgroundTasks, Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from env_config import (
    DEFAULT_LLM_ENDPOINT,
    DEFAULT_LLM_MODEL,
    get_database_url,
    get_jwt_secret,
    get_llm_api_key,
    load_project_env,
)

load_project_env()

AUDIO_TEMP_DIR = os.getenv("SPEAKAI_AUDIO_TEMP_DIR") or str(Path(tempfile.gettempdir()) / "SpeakAI_Audio")
MAX_TASK_HISTORY = 100
REVIEW_TASK_TTL_SEC = 7200
LOCAL_API_URL = (os.getenv("SPEAKAI_API_URL") or "http://127.0.0.1:8000").strip().rstrip("/") or "http://127.0.0.1:8000"


def _parse_cors_origins() -> tuple[list[str], bool]:
    """Parse comma-separated CORS_ALLOWED_ORIGINS safely for Starlette CORSMiddleware."""
    raw = (os.getenv("CORS_ALLOWED_ORIGINS") or "").strip()
    if raw == "*":
        return ["*"], False
    if raw:
        origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        if origins:
            return origins, True

    defaults = [
        "http://localhost",
        "http://127.0.0.1",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    public_base = (os.getenv("PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if public_base and public_base not in defaults:
        defaults.append(public_base)
    return defaults, True


def _cleanup_stale_audio_temp(max_age_sec: int = 86400) -> None:
    """Remove leftover temporary audio files/directories older than max_age_sec on startup."""
    now = time.time()
    temp_root = Path(AUDIO_TEMP_DIR)
    if not temp_root.is_dir():
        return
    for entry in temp_root.iterdir():
        try:
            age = now - entry.stat().st_mtime
            if age < max_age_sec:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            pass


# ── Local AI Runtime State ─────────────────────────────────────────────
_runtime_lock = threading.Lock()
_runtime_pipeline = None
_runtime_embedder = None
_runtime_classroom_analyzer = None


def _initialize_local_runtime():
    """Initialize SpeakingPipeline and shared ERes2NetEmbedder once for local FastAPI serving."""
    global _runtime_pipeline, _runtime_embedder, _runtime_classroom_analyzer
    if _runtime_pipeline is not None and _runtime_embedder is not None:
        return _runtime_pipeline
    with _runtime_lock:
        if _runtime_pipeline is None:
            from infer.pipeline import SpeakingPipeline

            _n_thr = os.getenv("SPEAKAI_CPU_THREADS", "").strip()
            if _n_thr.isdigit() and int(_n_thr) > 0:
                try:
                    import torch as _torch

                    _torch.set_num_threads(int(_n_thr))
                except Exception:
                    pass

            print("🚀 [Startup] Đang khởi tạo SpeakAI Local Pipeline...", flush=True)
            _runtime_pipeline = SpeakingPipeline()
            _runtime_embedder = _runtime_pipeline.diarizer.embedder
            print("✅ [Startup] SpeakAI Local Pipeline & ERes2NetEmbedder sẵn sàng!", flush=True)
    return _runtime_pipeline


# ── Local JWT Verification & PostgreSQL RBAC Cache ─────────────────────
AUTH_CACHE_TTL_SEC = 60.0
_AUTH_CACHE: dict[str, tuple[float, dict]] = {}
_auth_cache_lock = threading.Lock()


def clear_auth_cache() -> None:
    """Clear verified JWT cache (useful for tests or key rotation)."""
    with _auth_cache_lock:
        _AUTH_CACHE.clear()


def _verify_and_decode_jwt(token: str) -> dict:
    """Verify HS256 JWT issued by SpeakAI web server using shared JWT_SECRET."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        header_b64, payload_b64, sig_b64 = parts
        secret = get_jwt_secret()
        expected = base64.urlsafe_b64encode(
            hmac.new(
                secret.encode("utf-8"),
                f"{header_b64}.{payload_b64}".encode("utf-8"),
                hashlib.sha256,
            ).digest()
        ).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected):
            return {}
        padded = payload_b64 + "=" * ((4 - len(payload_b64) % 4) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return {}


def _extract_candidate_role(payload: dict, client_role: Optional[str] = None) -> str:
    """Safely extract or infer user role (admin | teacher | student) from token claims."""
    raw_role = str(payload.get("role") or "").strip().lower()
    if raw_role in ("admin", "teacher", "student"):
        return raw_role
    if client_role:
        c = str(client_role).strip().lower()
        if c in ("admin", "teacher", "student"):
            return c
    return "student"


def _query_pg_one(sql: str, params: tuple = ()) -> Optional[dict]:
    """Run a quick read query against PostgreSQL when DATABASE_URL is configured."""
    db_url = get_database_url()
    if not db_url:
        return None
    try:
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(db_url, connect_timeout=5, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
                return dict(row) if row else None
    except Exception:
        return None


def _verify_local_jwt(token: str, client_role: Optional[str] = None) -> dict:
    """Verify HS256 access token and load caller's role + active status from PostgreSQL."""
    token_hash = hashlib.sha256(f"{token}:{client_role}".encode("utf-8")).hexdigest()
    now = time.time()
    with _auth_cache_lock:
        cached = _AUTH_CACHE.get(token_hash)
        if cached and (now - cached[0]) < AUTH_CACHE_TTL_SEC:
            return dict(cached[1])

    payload = _verify_and_decode_jwt(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.")

    exp = payload.get("exp")
    if exp and now > float(exp):
        raise HTTPException(status_code=401, detail="Phiên đăng nhập đã hết hạn.")

    uid = str(payload.get("sub") or "").strip()
    if not uid:
        raise HTTPException(status_code=401, detail="Không xác định được danh tính tài khoản.")

    db_url = get_database_url()
    profile = (
        _query_pg_one(
            "SELECT id, role, status, email FROM public.profiles WHERE id = %s LIMIT 1",
            (uid,),
        )
        if db_url
        else None
    )

    if db_url and profile is None:
        raise HTTPException(status_code=401, detail="Tài khoản không tồn tại trong hệ thống.")

    role = (
        str(profile.get("role")).strip().lower()
        if profile and str(profile.get("role") or "").strip().lower() in ("admin", "teacher", "student")
        else _extract_candidate_role(payload, client_role=client_role)
    )

    status = str((profile.get("status") if profile else "active") or "active").strip().lower()
    if status != "active":
        msg = (
            "Tài khoản hiện đang chờ kích hoạt."
            if status == "pending"
            else "Tài khoản của bạn hiện đang bị tạm khóa."
        )
        raise HTTPException(status_code=403, detail=msg)

    verified = {
        "id": uid,
        "role": role,
        "status": status,
        "email": (profile.get("email") if profile else payload.get("email")) or "",
        "token": token,
    }
    with _auth_cache_lock:
        _AUTH_CACHE[token_hash] = (now, dict(verified))
    return verified


def require_active_user(
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
    speakai_token: Optional[str] = Cookie(default=None),
) -> dict:
    """FastAPI dependency requiring an active, authenticated user via Bearer JWT or auth cookie."""
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif speakai_token:
        token = str(speakai_token).strip()

    if not token:
        raise HTTPException(status_code=401, detail="Thiếu Authorization Bearer JWT.")
    return _verify_local_jwt(token, client_role=x_user_role)


def _get_runtime_pipeline():
    if _runtime_pipeline is None:
        return _initialize_local_runtime()
    return _runtime_pipeline


def _get_runtime_embedder():
    global _runtime_embedder
    if _runtime_embedder is None:
        pipe = _get_runtime_pipeline()
        _runtime_embedder = pipe.diarizer.embedder
    return _runtime_embedder


# ── Audio & Task Helpers ───────────────────────────────────────────────
def _safe_filename(filename: Optional[str]) -> str:
    base = Path(filename or "audio.webm").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "audio.webm"


def _convert_to_wav_16k(src_path: str | Path, dst_path: str | Path) -> None:
    """Convert uploaded audio safely to 16 kHz mono WAV via ffmpeg."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_path), "-ar", "16000", "-ac", "1", str(dst_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _prune_old_tasks() -> None:
    """Expire stale awaiting_review tasks and evict oldest finished entries when exceeding MAX_TASK_HISTORY."""
    now = time.time()
    dirs_to_cleanup: list[str] = []
    with _tasks_lock:
        expired_review_ids = [
            tid for tid, t in tasks.items()
            if t.get("status") == "awaiting_review"
            and (now - float((t.get("_review_state") or {}).get("created_at") or now)) > REVIEW_TASK_TTL_SEC
        ]
        for tid in expired_review_ids:
            expired_task = tasks.pop(tid, None) or {}
            split_dir = ((expired_task.get("_review_state") or {}).get("prepared") or {}).get("split_dir")
            if split_dir:
                dirs_to_cleanup.append(str(split_dir))

        if len(tasks) > MAX_TASK_HISTORY:
            finished = [
                tid for tid, t in tasks.items() if t.get("status") in ("completed", "error", "cancelled")
            ]
            excess = len(tasks) - MAX_TASK_HISTORY
            for tid in finished[:excess]:
                tasks.pop(tid, None)

    for d in dirs_to_cleanup:
        shutil.rmtree(d, ignore_errors=True)


def _parse_bool_flag(val: object, *, default: bool = False) -> bool:
    s = str(val).strip().lower()
    if default:
        return s not in ("false", "0", "no", "none", "f")
    return s in ("true", "1", "yes", "t")


def _parse_embedding_json(emb_json: Optional[str]):
    emb_list = json.loads(emb_json or "[]")
    if not emb_list:
        return None
    if np is not None:
        emb = np.array(emb_list, dtype=np.float32)
        if emb.ndim == 2:
            emb = np.mean(emb, axis=0)
        emb /= np.linalg.norm(emb) + 1e-8
        return emb
    if isinstance(emb_list[0], list):
        cols = len(emb_list[0])
        vec = [sum(float(row[i]) for row in emb_list) / len(emb_list) for i in range(cols)]
    else:
        vec = [float(x) for x in emb_list]
    norm = sum(v * v for v in vec) ** 0.5 + 1e-8
    return [v / norm for v in vec]


# ── FastAPI App ────────────────────────────────────────────────────────
PUBLIC_URL = LOCAL_API_URL
SERVER_START_TIME = time.time()


@asynccontextmanager
async def _lifespan(fastapi_app: FastAPI):
    _cleanup_stale_audio_temp()
    _initialize_local_runtime()
    yield


app = FastAPI(lifespan=_lifespan)
_cors_origins, _cors_credentials = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(AUDIO_TEMP_DIR, exist_ok=True)
app.mount("/audio", StaticFiles(directory=AUDIO_TEMP_DIR), name="audio")

tasks: dict[str, dict] = {}
_tasks_lock = threading.Lock()

# ── GPU Concurrency Control ────────────────────────────────────────────
_gpu_semaphore = threading.Semaphore(1)
_gpu_active_task: Optional[str] = None
_gpu_queue_count = 0


def _resolve_classroom_analyzer():
    """Build or reuse ClassroomLanguageAnalyzer with dedicated multilingual stock Whisper Large-v3-Turbo."""
    global _runtime_classroom_analyzer
    if _runtime_classroom_analyzer is not None:
        return _runtime_classroom_analyzer

    import infer.transcribe as transcribe_mod
    from classroom_lang.analyzer import ClassroomLanguageAnalyzer

    pipe = _get_runtime_pipeline()
    base_asr = dict(getattr(pipe, "_asr_cfg", None) or {})
    target_device = base_asr.get("device") or getattr(pipe, "asr_device", None)
    # Never reuse the fine-tuned English-only ASR singleton for classroom EN/VI LID
    base_asr["engine"] = "faster-whisper"
    base_asr["model_name"] = "large-v3-turbo"
    base_asr["language"] = "auto"
    base_asr["allowed_languages"] = ["en", "vi"]
    transcriber = transcribe_mod.WhisperTranscriber(
        model_name="large-v3-turbo",
        language="auto",
        device=target_device,
        torch_dtype=base_asr.get("torch_dtype", "float16"),
        compute_type=base_asr.get("compute_type", "auto"),
        asr_config=base_asr,
        allowed_languages=["en", "vi"],
        prefer_finetuned=False,
    )

    _runtime_classroom_analyzer = ClassroomLanguageAnalyzer(transcriber=transcriber, device=target_device)
    return _runtime_classroom_analyzer


def _enqueue_assessment(
    background_tasks: BackgroundTasks,
    audio: UploadFile,
    *,
    owner_id: Optional[str] = None,
    teacher_embeddings_json: str = "[]",
    student_embeddings_json: str = "[]",
    score_teacher: bool = False,
    diarize: bool = True,
    reference_text: Optional[str] = None,
    task_type: Optional[str] = None,
    require_review: bool = False,
    student_name: Optional[str] = None,
) -> JSONResponse:
    task_id = str(uuid.uuid4())
    with _tasks_lock:
        tasks[task_id] = {
            "owner_id": owner_id,
            "status": "processing",
            "step": "Đang tải file âm thanh lên server...",
            "result": None,
        }
    _prune_old_tasks()

    safe_name = _safe_filename(audio.filename)
    raw_conv_path = os.path.join(AUDIO_TEMP_DIR, f"{task_id}_raw_{safe_name}")
    conv_path = os.path.join(AUDIO_TEMP_DIR, f"{task_id}_converted.wav")
    try:
        with open(raw_conv_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        _convert_to_wav_16k(raw_conv_path, conv_path)
    except Exception:
        with _tasks_lock:
            tasks.pop(task_id, None)
        raise
    finally:
        if os.path.exists(raw_conv_path):
            try:
                os.remove(raw_conv_path)
            except OSError:
                pass

    background_tasks.add_task(
        process_assessment,
        task_id,
        conv_path,
        teacher_embeddings_json,
        student_embeddings_json,
        score_teacher,
        diarize,
        reference_text,
        task_type,
        require_review,
        student_name,
    )
    return JSONResponse({"success": True, "task_id": task_id})


@app.post("/extract_embedding")
def extract_embedding_api(
    audio: UploadFile = File(...),
    user: dict = Depends(require_active_user),
):
    raw_audio_path = None
    audio_path = None
    pipe = None
    _gpu_semaphore.acquire()
    try:
        pipe = _get_runtime_pipeline()
        pipe.ensure_stage("diarize")
        embedder = _get_runtime_embedder()

        temp_id = str(uuid.uuid4())
        safe_name = _safe_filename(audio.filename)
        raw_audio_path = os.path.join(AUDIO_TEMP_DIR, f"{temp_id}_raw_{safe_name}")
        audio_path = os.path.join(AUDIO_TEMP_DIR, f"{temp_id}_converted.wav")

        with open(raw_audio_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        _convert_to_wav_16k(raw_audio_path, audio_path)

        from speaker_diarize.audio_io import load_audio
        from speaker_diarize.denoise import denoise_with_deepfilternet, level_audio_to_target
        from speaker_diarize.segmentation import RmsVad, SlidingWindowBuffer

        waveform, sr = load_audio(audio_path)
        waveform, sr = denoise_with_deepfilternet(waveform, sr)
        waveform = level_audio_to_target(waveform, sr)

        vad = RmsVad(threshold_db=-42.0)
        buf = SlidingWindowBuffer(window_sec=1.5, step_sec=0.5)
        speech_windows = [w.audio for w in buf.iter_windows(waveform) if vad.is_speech(w.audio)]
        if speech_windows and hasattr(embedder, "embed_batch"):
            embs = embedder.embed_batch(speech_windows)
            if embs and np is not None:
                emb = np.mean(embs, axis=0).astype(np.float32)
                norm = float(np.linalg.norm(emb))
                if norm > 0:
                    emb = emb / norm
            else:
                emb = embedder.embed(waveform, sr)
        else:
            emb = embedder.embed(waveform, sr)

        return JSONResponse({"success": True, "embedding": emb.tolist()})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        for p in (raw_audio_path, audio_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        if pipe is not None:
            pipe.ensure_stage("idle")
        _gpu_semaphore.release()


@app.post("/assess_start")
def assess_start_api(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    teacher_embeddings_json: str = Form("[]"),
    student_embeddings_json: str = Form("[]"),
    score_teacher: bool = Form(False),
    require_review: bool = Form(False),
    student_name: Optional[str] = Form(None),
    user: dict = Depends(require_active_user),
):
    if user.get("role") not in ("teacher", "admin", "authenticated"):
        return JSONResponse(
            {
                "success": False,
                "error": "Chỉ Giáo viên hoặc Quản trị viên mới được phép thực hiện Đánh giá phát âm 1-1.",
            },
            status_code=403,
        )
    try:
        clean_student_name = (student_name or "").strip() or None
        return _enqueue_assessment(
            background_tasks,
            audio,
            owner_id=user["id"],
            teacher_embeddings_json=teacher_embeddings_json,
            student_embeddings_json=student_embeddings_json,
            score_teacher=_parse_bool_flag(score_teacher, default=False),
            diarize=True,
            require_review=_parse_bool_flag(require_review, default=False),
            student_name=clean_student_name,
        )
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/assess_practice")
def assess_practice_api(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    reference_text: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    user: dict = Depends(require_active_user),
):
    try:
        return _enqueue_assessment(
            background_tasks,
            audio,
            owner_id=user["id"],
            diarize=False,
            score_teacher=False,
            reference_text=reference_text,
            task_type=task_type,
        )
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


def _path_to_public_url(path_val: Any, public_url: Optional[str]) -> Optional[str]:
    """Convert a local AUDIO_TEMP_DIR path into a public HTTP URL; never leak local server paths."""
    if not path_val:
        return None
    s = str(path_val)
    if s.startswith(("http://", "https://")):
        return s
    if not public_url:
        return None
    norm_prefix = f"{os.path.normpath(AUDIO_TEMP_DIR)}{os.sep}"
    norm_s = os.path.normpath(s)
    if norm_s.startswith(norm_prefix):
        rel = norm_s[len(norm_prefix):].replace("\\", "/")
        return f"{public_url.rstrip('/')}/audio/{rel}"
    return None


def _clean_scores_dict(raw: Any) -> Dict[str, float]:
    """Return only the 5 canonical IELTS score fields (total, p, fc, lr, gra) with zero duplicate aliases."""
    if not isinstance(raw, dict) or not raw:
        return {}
    ov_val = raw.get("overall", raw.get("score_total", raw.get("total")))
    p_val = raw.get("p", raw.get("score_pronunciation", raw.get("accuracy")))
    fc_val = raw.get("fc", raw.get("score_fluency_coherence", raw.get("fluency")))
    lr_val = raw.get("lr", raw.get("score_lexical", raw.get("lexical")))
    gra_val = raw.get("gra", raw.get("score_grammar", raw.get("grammar")))

    out: Dict[str, float] = {}
    if ov_val is not None:
        out["total"] = round(float(ov_val), 1)
    if p_val is not None:
        out["p"] = round(float(p_val), 1)
    if fc_val is not None:
        out["fc"] = round(float(fc_val), 1)
    if lr_val is not None:
        out["lr"] = round(float(lr_val), 1)
    if gra_val is not None:
        out["gra"] = round(float(gra_val), 1)
    return out


def _clean_turn_item(
    item: Dict[str, Any],
    public_url: Optional[str],
    *,
    include_audio: bool = True,
) -> Dict[str, Any]:
    """Keep only fields consumed by the frontend UI; drop alignments, nulls, and local disk paths."""
    cleaned: Dict[str, Any] = {
        "role": item.get("role", "student"),
        "start_sec": item.get("start_sec", 0.0),
        "end_sec": item.get("end_sec", 0.0),
        "duration_sec": item.get("duration_sec", 0.0),
        "transcript": item.get("transcript", ""),
        "scored": bool(item.get("scored", False)),
    }
    elig = item.get("eligibility_reason")
    if elig and elig != "scored":
        cleaned["eligibility_reason"] = elig
    if item.get("teacher_prompt"):
        cleaned["teacher_prompt"] = str(item["teacher_prompt"])
    if item.get("qa_group_id") is not None:
        cleaned["qa_group_id"] = int(item["qa_group_id"])
    if item.get("was_edited"):
        cleaned["was_edited"] = True
        if item.get("asr_before"):
            cleaned["asr_before"] = str(item["asr_before"])
    if include_audio:
        audio_url = _path_to_public_url(item.get("audio"), public_url)
        if audio_url:
            cleaned["audio"] = audio_url
    scores = _clean_scores_dict(item.get("scores"))
    if scores:
        cleaned["scores"] = scores
    words_detail = item.get("words_detail")
    if words_detail:
        cleaned["words_detail"] = words_detail
    errors = item.get("errors")
    if isinstance(errors, dict) and errors.get("phonemes"):
        cleaned["errors"] = {"phonemes": errors["phonemes"]}
    if item.get("pause_count"):
        cleaned["pause_count"] = int(item["pause_count"])
    if item.get("max_pause_sec"):
        cleaned["max_pause_sec"] = round(float(item["max_pause_sec"]), 2)
    if item.get("total_pause_sec"):
        cleaned["total_pause_sec"] = round(float(item["total_pause_sec"]), 2)
    if item.get("speech_wpm"):
        cleaned["speech_wpm"] = round(float(item["speech_wpm"]), 1)
    if item.get("pause_annotated") and "[pause" in str(item["pause_annotated"]):
        cleaned["pause_annotated"] = str(item["pause_annotated"])
    return cleaned


def _clean_speaker_block(block: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(block, dict):
        return None
    out: Dict[str, Any] = {
        "role": block.get("role", "student"),
        "scored": bool(block.get("scored", False)),
        "transcript": block.get("transcript", ""),
        "scores": _clean_scores_dict(block.get("scores")),
    }
    if block.get("message"):
        out["message"] = block["message"]
    if block.get("no_valid_speech"):
        out["no_valid_speech"] = True
    if block.get("read_aloud_coverage") is not None:
        out["read_aloud_coverage"] = round(float(block["read_aloud_coverage"]), 3)
    return out


def _clean_qa_group_item(group: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {
        "group_id": int(group.get("group_id", 0)),
        "question_turn_ids": [int(x) for x in (group.get("question_turn_ids") or [])],
        "student_turn_ids": [int(x) for x in (group.get("student_turn_ids") or [])],
        "nudge_turn_ids": [int(x) for x in (group.get("nudge_turn_ids") or [])],
        "turn_ids": [int(x) for x in (group.get("turn_ids") or [])],
        "question_text": str(group.get("question_text") or ""),
        "combined_student_text": str(group.get("combined_student_text") or ""),
        "has_nudge": bool(group.get("has_nudge", False)),
        "has_hesitation": bool(group.get("has_hesitation", False)),
        "scored": bool(group.get("scored", False)),
    }
    if not cleaned["scored"] and group.get("skip_reason"):
        cleaned["skip_reason"] = str(group["skip_reason"])
    scores = _clean_scores_dict(group.get("scores"))
    if scores:
        cleaned["scores"] = scores
    return cleaned


def _sanitize_assessment_result(raw_result: Dict[str, Any], public_url: Optional[str]) -> Dict[str, Any]:
    """Produce a lean, frontend-ready assessment response with zero internal/duplicate bloat."""
    student = _clean_speaker_block(raw_result.get("student"))
    teacher = _clean_speaker_block(raw_result.get("teacher"))
    mode = raw_result.get("mode", "single_speaker" if teacher is None else "teacher_student")
    include_audio = mode != "single_speaker"

    raw_dialogue = raw_result.get("dialogue") or {}
    raw_turns = raw_dialogue.get("turns") or []
    cleaned_turns = [_clean_turn_item(t, public_url, include_audio=include_audio) for t in raw_turns]
    dialogue_out: Dict[str, Any] = {"turns": cleaned_turns}
    raw_qa_groups = raw_dialogue.get("qa_groups") or []
    if isinstance(raw_qa_groups, list) and raw_qa_groups:
        dialogue_out["qa_groups"] = [_clean_qa_group_item(g) for g in raw_qa_groups if isinstance(g, dict)]

    out: Dict[str, Any] = {
        "mode": mode,
        "duration_sec": round(float(raw_result.get("duration_sec") or 0.0), 2),
        "student": student,
        "dialogue": dialogue_out,
    }
    if raw_result.get("transcript_reviewed"):
        out["transcript_reviewed"] = True
    if teacher is not None:
        out["teacher"] = teacher
    otf = raw_result.get("overall_transformer_feedback")
    if isinstance(otf, dict) and (otf.get("summary") or otf.get("tips")):
        out["overall_transformer_feedback"] = {
            k: v for k, v in otf.items() if k in ("summary", "tips") and v
        }
    return out


class ConfirmedReviewTurn(BaseModel):
    turn_id: int
    role: str = "student"
    transcript: str = ""
    deleted: bool = False


class ConfirmAssessmentRequest(BaseModel):
    turns: list[ConfirmedReviewTurn]


def _sanitize_review_turns(review_turns: list[dict], public_url: Optional[str]) -> list[dict]:
    """Strip internal disk paths and return frontend-safe review turns with playable audio URLs."""
    sanitized: list[dict] = []
    for t in review_turns or []:
        role_raw = str(t.get("role") or "student").strip().lower()
        role = "teacher" if role_raw in ("t", "teacher", "interviewer", "examiner") else "student"
        row: dict = {
            "turn_id": int(t.get("turn_id", 0)),
            "role": role,
            "start_sec": round(float(t.get("start_sec") or 0.0), 3),
            "end_sec": round(float(t.get("end_sec") or 0.0), 3),
            "duration_sec": round(float(t.get("duration_sec") or 0.0), 3),
            "transcript": str(t.get("transcript") or ""),
            "raw_transcript": str(t.get("raw_transcript") or t.get("transcript") or ""),
        }
        audio_url = _path_to_public_url(t.get("audio"), public_url)
        if audio_url:
            row["audio"] = audio_url
        sanitized.append(row)
    return sanitized


def process_assessment(
    task_id: str,
    conv_path: str,
    teacher_embeddings_json: str,
    student_embeddings_json: str,
    score_teacher: bool,
    diarize: bool = True,
    reference_text: Optional[str] = None,
    task_type: Optional[str] = None,
    require_review: bool = False,
    student_name: Optional[str] = None,
):
    global _gpu_active_task, _gpu_queue_count
    task_start_time = time.time()

    _gpu_queue_count += 1
    queue_pos = _gpu_queue_count
    if not _gpu_semaphore.acquire(blocking=False):
        tasks[task_id]["step"] = f"Đang chờ GPU (vị trí {queue_pos} trong hàng đợi)..."
        print(f"[Queue] Task {task_id[:8]} đang chờ GPU (vị trí {queue_pos})...")
        _gpu_semaphore.acquire()
    _gpu_active_task = task_id
    _gpu_queue_count = max(0, _gpu_queue_count - 1)
    gpu_wait_time = time.time() - task_start_time
    if gpu_wait_time > 0.5:
        print(f"[Queue] Task {task_id[:8]} đã chờ GPU {gpu_wait_time:.1f}s")

    pipe = None
    try:
        pipe = _get_runtime_pipeline()

        if not diarize:
            if task_type == "read_aloud" and reference_text:
                tasks[task_id]["step"] = "Đang chấm điểm Đọc thành tiếng (Read Aloud) trực tiếp..."
            else:
                tasks[task_id]["step"] = "Đang phân tích Luyện tập tự do (Single Speaker)..."
            raw_result = pipe.assess_single_speaker(
                conv_path,
                reference_text=reference_text,
                task_type=task_type,
            )
        elif require_review:
            tasks[task_id]["step"] = "Đang phân tích embeddings..."
            teacher_emb = _parse_embedding_json(teacher_embeddings_json)
            student_emb = _parse_embedding_json(student_embeddings_json)

            prepared = pipe.prepare_conversation_transcript(
                conv_path,
                teacher_embedding=teacher_emb,
                student_embedding=student_emb,
                score_teacher=score_teacher,
                student_name=student_name,
                progress_callback=lambda msg: tasks[task_id].update({"step": msg}),
            )
            if prepared.get("has_refs") and (prepared.get("review_turns") or []):
                stage1_time = time.time() - task_start_time
                sanitized_turns = _sanitize_review_turns(prepared["review_turns"], PUBLIC_URL)
                with _tasks_lock:
                    tasks[task_id]["_review_state"] = {
                        "prepared": prepared,
                        "score_teacher": score_teacher,
                        "student_name": student_name,
                        "created_at": time.time(),
                        "stage1_time_sec": round(stage1_time, 2),
                    }
                    tasks[task_id]["review_turns"] = sanitized_turns
                    tasks[task_id]["duration_sec"] = round(float(prepared.get("duration_sec") or 0.0), 2)
                    tasks[task_id]["processing_time_sec"] = round(stage1_time, 2)
                    tasks[task_id]["step"] = (
                        f"Đã nhận diện {len(sanitized_turns)} lượt nói ({stage1_time:.1f}s). "
                        "Vui lòng duyệt & xác nhận transcript trước khi chấm điểm."
                    )
                    tasks[task_id]["status"] = "awaiting_review"
                print(
                    f"[Perf] Task {task_id[:8]} Stage 1 hoan tat ({stage1_time:.1f}s, {len(sanitized_turns)} turns) -> awaiting_review"
                )
                return

            raw_result = pipe.assess_conversation(
                conv_path,
                teacher_embedding=teacher_emb,
                student_embedding=student_emb,
                score_teacher=score_teacher,
                student_name=student_name,
            )
        else:
            tasks[task_id]["step"] = "Đang phân tích embeddings..."
            teacher_emb = _parse_embedding_json(teacher_embeddings_json)
            student_emb = _parse_embedding_json(student_embeddings_json)

            tasks[task_id]["step"] = "Đang tách người nói & Đánh giá phát âm 1-1..."
            raw_result = pipe.assess_conversation(
                conv_path,
                teacher_embedding=teacher_emb,
                student_embedding=student_emb,
                score_teacher=score_teacher,
                student_name=student_name,
            )

        clean_result = _sanitize_assessment_result(raw_result, PUBLIC_URL)

        total_time = time.time() - task_start_time
        tasks[task_id]["result"] = clean_result
        tasks[task_id]["step"] = f"Hoàn tất phân tích âm học ({total_time:.1f}s)."
        tasks[task_id]["processing_time_sec"] = round(total_time, 2)
        tasks[task_id]["status"] = "completed"
        print(f"[Perf] Task {task_id[:8]} hoàn tất trong {total_time:.1f}s")
    except Exception as e:
        print(f"API Error in task {task_id}: {e}")
        traceback.print_exc()
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)
    finally:
        if os.path.exists(conv_path):
            try:
                os.remove(conv_path)
            except OSError:
                pass
        if not diarize:
            single_split_dir = Path(conv_path).parent / f"{Path(conv_path).stem}_single_split"
            if single_split_dir.exists():
                shutil.rmtree(single_split_dir, ignore_errors=True)
        if pipe is not None:
            pipe.ensure_stage("idle")
        _gpu_active_task = None
        _gpu_semaphore.release()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def process_confirmed_assessment(
    task_id: str,
    review_state: Dict[str, Any],
    confirmed_turns: list[dict],
):
    """Stage 2 background worker after teacher confirms/edits transcript."""
    global _gpu_active_task, _gpu_queue_count
    stage2_start_time = time.time()

    _gpu_queue_count += 1
    queue_pos = _gpu_queue_count
    if not _gpu_semaphore.acquire(blocking=False):
        tasks[task_id]["step"] = f"Đang chờ GPU chấm điểm (vị trí {queue_pos} trong hàng đợi)..."
        _gpu_semaphore.acquire()
    _gpu_active_task = task_id
    _gpu_queue_count = max(0, _gpu_queue_count - 1)

    pipe = None
    try:
        pipe = _get_runtime_pipeline()
        tasks[task_id]["step"] = "Đang chấm điểm phát âm & đánh giá hội thoại từ transcript đã xác nhận..."
        raw_result = pipe.score_confirmed_conversation(
            review_state["prepared"],
            confirmed_turns,
            score_teacher=bool(review_state.get("score_teacher", False)),
        )
        clean_result = _sanitize_assessment_result(raw_result, PUBLIC_URL)

        stage2_time = time.time() - stage2_start_time
        stage1_time = float(review_state.get("stage1_time_sec") or 0.0)
        total_time = stage1_time + stage2_time

        tasks[task_id]["result"] = clean_result
        tasks[task_id]["step"] = f"Hoàn tất chấm điểm sau duyệt transcript ({stage2_time:.1f}s)."
        tasks[task_id]["processing_time_sec"] = round(total_time, 2)
        tasks[task_id]["status"] = "completed"
        print(f"[Perf] Task {task_id[:8]} Stage 2 hoan tat trong {stage2_time:.1f}s (total compute {total_time:.1f}s)")
    except Exception as e:
        print(f"API Stage 2 Error in task {task_id}: {e}")
        traceback.print_exc()
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)
    finally:
        if pipe is not None:
            pipe.ensure_stage("idle")
        _gpu_active_task = None
        _gpu_semaphore.release()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


@app.post("/assess_confirm/{task_id}")
def assess_confirm_api(
    task_id: str,
    body: ConfirmAssessmentRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(require_active_user),
):
    if user.get("role") not in ("teacher", "admin", "authenticated"):
        return JSONResponse(
            {"success": False, "error": "Chỉ Giáo viên hoặc Quản trị viên mới được xác nhận chấm điểm."},
            status_code=403,
        )

    confirmed_dicts = [t.model_dump() for t in (body.turns or [])]
    active_count = sum(
        1 for t in confirmed_dicts
        if not t.get("deleted") and str(t.get("transcript") or "").strip()
    )
    if active_count == 0:
        return JSONResponse(
            {"success": False, "error": "Cần giữ lại ít nhất 1 lượt nói có nội dung để chấm điểm."},
            status_code=400,
        )

    with _tasks_lock:
        task = tasks.get(task_id)
        if task is None:
            return JSONResponse({"success": False, "error": "Task not found"}, status_code=404)
        owner_id = task.get("owner_id")
        if owner_id and owner_id != user["id"] and user.get("role") != "admin":
            return JSONResponse({"success": False, "error": "Bạn không có quyền xác nhận bài chấm của người khác."}, status_code=403)
        if task.get("status") != "awaiting_review":
            return JSONResponse(
                {"success": False, "error": f"Tác vụ không ở trạng thái chờ duyệt (status={task.get('status')})."},
                status_code=409,
            )
        review_state = task.pop("_review_state", None)
        if not review_state or "prepared" not in review_state:
            return JSONResponse({"success": False, "error": "Thiếu dữ liệu transcript tạm thời để tiếp tục."}, status_code=409)
        task.pop("review_turns", None)
        task["status"] = "processing"
        task["step"] = "Đã xác nhận transcript. Đang chuẩn bị chấm điểm phát âm..."

    orig_turns = (review_state.get("prepared") or {}).get("review_turns") or []
    orig_by_id = {int(t["turn_id"]): t for t in orig_turns if "turn_id" in t}
    _norm_cmp = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    edited_turns_count = 0
    for c_item in confirmed_dicts:
        if c_item.get("deleted"):
            continue
        tid = c_item.get("turn_id")
        orig = orig_by_id.get(int(tid)) if tid is not None else None
        if orig is None:
            continue
        orig_norm = _norm_cmp(str(orig.get("transcript") or ""))
        conf_norm = _norm_cmp(str(c_item.get("transcript") or ""))
        if orig_norm and conf_norm and orig_norm != conf_norm:
            edited_turns_count += 1

    with _tasks_lock:
        if task_id in tasks:
            tasks[task_id]["edited_turns_count"] = edited_turns_count

    background_tasks.add_task(
        process_confirmed_assessment,
        task_id,
        review_state,
        confirmed_dicts,
    )
    return JSONResponse({
        "success": True,
        "task_id": task_id,
        "edited_turns_count": edited_turns_count,
    })


@app.post("/assess_cancel/{task_id}")
def assess_cancel_api(
    task_id: str,
    user: dict = Depends(require_active_user),
):
    if user.get("role") not in ("teacher", "admin", "authenticated"):
        return JSONResponse({"success": False, "error": "Không có quyền hủy tác vụ."}, status_code=403)

    split_dir: Optional[str] = None
    with _tasks_lock:
        task = tasks.get(task_id)
        if task is None:
            return JSONResponse({"success": False, "error": "Task not found"}, status_code=404)
        owner_id = task.get("owner_id")
        if owner_id and owner_id != user["id"] and user.get("role") != "admin":
            return JSONResponse({"success": False, "error": "Bạn không có quyền hủy bài chấm của người khác."}, status_code=403)
        if task.get("status") != "awaiting_review":
            return JSONResponse({"success": True, "task_id": task_id, "status": task.get("status")})
        review_state = task.pop("_review_state", None) or {}
        split_dir = (review_state.get("prepared") or {}).get("split_dir")
        task.pop("review_turns", None)
        task["status"] = "cancelled"
        task["step"] = "Đã hủy tác vụ duyệt transcript."

    if split_dir:
        shutil.rmtree(str(split_dir), ignore_errors=True)
    return JSONResponse({"success": True, "task_id": task_id, "status": "cancelled"})


@app.get("/assess_status/{task_id}")
def assess_status(task_id: str, user: dict = Depends(require_active_user)):
    with _tasks_lock:
        task = tasks.get(task_id)
    if task is None:
        return JSONResponse({"success": False, "error": "Task not found"}, status_code=404)
    owner_id = task.get("owner_id")
    if owner_id and owner_id != user["id"] and user.get("role") != "admin":
        return JSONResponse({"success": False, "error": "Bạn không có quyền xem tiến trình bài chấm của người khác."}, status_code=403)
    payload = {k: v for k, v in task.items() if k != "owner_id" and not k.startswith("_") and v is not None}
    return JSONResponse({"success": True, "data": jsonable_encoder(payload)})


@app.post("/classroom_analyze_start")
def classroom_analyze_start_api(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    user: dict = Depends(require_active_user),
):
    """Analyze a full classroom recording without diarization:
    Audio -> DeepFilterNet3 -> RmsVad Speech Gate -> Whisper 1-Step Acoustic LID (EN/VI/Silence)."""
    role = user.get("role")
    if role not in ("admin", "teacher", "authenticated"):
        return JSONResponse(
            {"success": False, "error": "Chỉ Giáo viên hoặc Quản trị viên mới được phép thực hiện Phân tích tiết học."},
            status_code=403,
        )

    task_id = str(uuid.uuid4())
    with _tasks_lock:
        tasks[task_id] = {
            "owner_id": user["id"],
            "status": "processing",
            "step": "Đang tải file audio buổi học lên server...",
            "result": None,
        }
    _prune_old_tasks()

    safe_name = _safe_filename(audio.filename)
    raw_conv_path = os.path.join(AUDIO_TEMP_DIR, f"{task_id}_cls_raw_{safe_name}")
    conv_path = os.path.join(AUDIO_TEMP_DIR, f"{task_id}_cls_converted.wav")
    try:
        with open(raw_conv_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        _convert_to_wav_16k(raw_conv_path, conv_path)
    except Exception as e:
        with _tasks_lock:
            tasks.pop(task_id, None)
        if os.path.exists(conv_path):
            try:
                os.remove(conv_path)
            except OSError:
                pass
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        if os.path.exists(raw_conv_path):
            try:
                os.remove(raw_conv_path)
            except OSError:
                pass

    background_tasks.add_task(
        process_classroom_analysis,
        task_id,
        conv_path,
    )
    return JSONResponse({"success": True, "task_id": task_id})


def process_classroom_analysis(
    task_id: str,
    conv_path: str,
):
    global _gpu_active_task, _gpu_queue_count
    task_start_time = time.time()

    _gpu_queue_count += 1
    queue_pos = _gpu_queue_count
    if not _gpu_semaphore.acquire(blocking=False):
        tasks[task_id]["step"] = f"Đang chờ GPU (vị trí {queue_pos} trong hàng đợi)..."
        _gpu_semaphore.acquire()
    _gpu_active_task = task_id
    _gpu_queue_count = max(0, _gpu_queue_count - 1)

    pipe = None
    analyzer = None
    try:
        pipe = _get_runtime_pipeline()
        # Park fine-tuned English-only ASR/scoring models to CPU before loading stock multilingual LID
        pipe.ensure_stage("idle")
        analyzer = _resolve_classroom_analyzer()
        result = analyzer.analyze(
            conv_path,
            progress_callback=lambda msg: tasks[task_id].update({"step": msg}),
        )
        total_time = time.time() - task_start_time
        tasks[task_id]["result"] = result
        tasks[task_id]["step"] = f"Hoàn tất phân tích ngôn ngữ tiết học ({total_time:.1f}s)."
        tasks[task_id]["processing_time_sec"] = round(total_time, 2)
        tasks[task_id]["status"] = "completed"
        print(f"[Classroom] Task {task_id[:8]} hoàn tất trong {total_time:.1f}s")
    except Exception as e:
        print(f"Classroom API Error in task {task_id}: {e}")
        traceback.print_exc()
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)
    finally:
        if os.path.exists(conv_path):
            try:
                os.remove(conv_path)
            except OSError:
                pass
        if analyzer is not None and getattr(analyzer, "_transcriber", None) is not None:
            tr_obj = analyzer._transcriber
            if hasattr(tr_obj, "to"):
                try:
                    tr_obj.to("cpu")
                except Exception:
                    pass
        if pipe is not None:
            pipe.ensure_stage("idle")
        _gpu_active_task = None
        _gpu_semaphore.release()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


@app.get("/classroom_status/{task_id}")
def classroom_status(task_id: str, user: dict = Depends(require_active_user)):
    if user.get("role") not in ("admin", "teacher", "authenticated"):
        return JSONResponse({"success": False, "error": "Không có quyền truy cập tác vụ phân tích lớp học."}, status_code=403)
    with _tasks_lock:
        task = tasks.get(task_id)
    if task is None:
        return JSONResponse({"success": False, "error": "Task not found"}, status_code=404)
    owner_id = task.get("owner_id")
    if owner_id and owner_id != user["id"] and user.get("role") != "admin":
        return JSONResponse({"success": False, "error": "Bạn không có quyền xem kết quả phân tích của giáo viên khác."}, status_code=403)
    payload = {k: v for k, v in task.items() if k != "owner_id" and v is not None}
    return JSONResponse({"success": True, "data": jsonable_encoder(payload)})


@app.post("/ai_eval")
async def ai_eval_proxy_api(request: Request, user: dict = Depends(require_active_user)):
    """Fallback server-side AI Evaluator proxy matching `/api/ai-eval` contract."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Payload JSON không hợp lệ."}, status_code=400)

    action = str((body or {}).get("action") or "").strip()
    if action not in ("ping_test", "eval_answer", "eval_conversation"):
        return JSONResponse({"success": False, "error": f"Action không hợp lệ: {action}"}, status_code=400)

    role = user.get("role")
    if action == "ping_test" and role != "admin":
        return JSONResponse({"success": False, "error": "Chỉ Quản trị viên mới được kiểm tra kết nối AI."}, status_code=403)
    if action == "eval_conversation" and role not in ("teacher", "admin"):
        return JSONResponse({"success": False, "error": "Chỉ Giáo viên hoặc Quản trị viên mới được đánh giá hội thoại 1-1."}, status_code=403)

    gs_row = _query_pg_one(
        "SELECT llm_api_key, llm_api_url, llm_model FROM public.global_settings WHERE id = 1 LIMIT 1",
    )

    endpoint = str(
        (gs_row or {}).get("llm_api_url")
        or DEFAULT_LLM_ENDPOINT
    ).strip()
    model = str(
        (gs_row or {}).get("llm_model")
        or DEFAULT_LLM_MODEL
    ).strip()
    stored_key = str(
        (gs_row or {}).get("llm_api_key")
        or get_llm_api_key()
        or ""
    ).strip()

    if action == "ping_test":
        draft = (body or {}).get("draftConfig")
        if not isinstance(draft, dict):
            draft = {}
        test_key = str(draft.get("apiKey") or stored_key or "").strip()
        test_url = str(draft.get("apiUrl") or endpoint).strip()
        test_model = str(draft.get("model") or model).strip()
        if not test_key:
            return JSONResponse({"success": False, "error": "Chưa có AI API Key để kiểm tra."}, status_code=400)
        try:
            ai_resp = requests.post(
                test_url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {test_key}",
                },
                json={
                    "model": test_model,
                    "messages": [{"role": "user", "content": 'Ping test. Reply with "OK".'}],
                    "max_tokens": 16,
                    "thinking": {"type": "disabled"},
                },
                timeout=20,
            )
            if not ai_resp.ok:
                return JSONResponse(
                    {"success": False, "error": f"API Lỗi HTTP {ai_resp.status_code}: {ai_resp.text[:200]}"},
                    status_code=502,
                )
            data = ai_resp.json()
            reply = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
            return JSONResponse({"success": True, "model": data.get("model") or test_model, "reply": reply})
        except Exception as exc:
            return JSONResponse({"success": False, "error": f"Không kết nối được AI API: {exc}"}, status_code=502)

    if not stored_key:
        return JSONResponse(
            {"success": False, "code": "AI_KEY_MISSING", "error": "Chưa cấu hình AI API Key trên hệ thống."},
            status_code=503,
        )

    raw_messages = (body or {}).get("messages")
    if not isinstance(raw_messages, list) or not (1 <= len(raw_messages) <= 2):
        return JSONResponse({"success": False, "error": "Danh sách messages không hợp lệ."}, status_code=400)
    safe_messages = []
    for msg in raw_messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "user") or msg.get("content") is None:
            return JSONResponse({"success": False, "error": "Cấu trúc message không hợp lệ."}, status_code=400)
        safe_messages.append({"role": msg["role"], "content": msg["content"]})

    raw_temp = (body or {}).get("temperature", 0.0)
    try:
        temp_val = 0.0 if raw_temp is None else float(raw_temp)
    except (TypeError, ValueError):
        temp_val = 0.0
    temp_val = max(0.0, min(1.0, temp_val))

    payload: dict = {
        "model": model,
        "messages": safe_messages,
        "temperature": temp_val,
        "max_tokens": 1024,
        "thinking": {"type": "disabled"},
    }
    if (body or {}).get("response_format") != "text":
        payload["response_format"] = {"type": "json_object"}

    try:
        upstream_resp = requests.post(
            endpoint,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {stored_key}",
            },
            json=payload,
            timeout=60,
        )
        if not upstream_resp.ok:
            return JSONResponse(
                {"success": False, "error": f"Upstream AI API HTTP {upstream_resp.status_code}: {upstream_resp.text[:200]}"},
                status_code=502,
            )
        data = upstream_resp.json()
        content = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")
        return JSONResponse({"success": True, "content": content, "model": data.get("model") or model})
    except Exception as exc:
        return JSONResponse({"success": False, "error": f"Lỗi gọi Upstream AI API: {exc}"}, status_code=502)


@app.get("/health")
def health_check():
    """Server health check — monitoring uptime, GPU status, queue."""
    uptime_sec = time.time() - SERVER_START_TIME
    gpu_info: dict = {"available": False}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info = {
                "available": True,
                "device_name": torch.cuda.get_device_name(0),
                "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 1),
                "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 1),
                "memory_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024, 1),
            }
    except Exception:
        pass

    active_tasks = sum(1 for t in tasks.values() if t.get("status") == "processing")
    awaiting_review_tasks = sum(1 for t in tasks.values() if t.get("status") == "awaiting_review")
    completed_tasks = sum(1 for t in tasks.values() if t.get("status") == "completed")
    error_tasks = sum(1 for t in tasks.values() if t.get("status") == "error")

    devices: dict = {"cpu_threads": os.getenv("SPEAKAI_CPU_THREADS") or None}
    try:
        import ctranslate2

        devices["ct2_cuda_devices"] = int(ctranslate2.get_cuda_device_count())
    except Exception:
        devices["ct2_cuda_devices"] = None
    if _runtime_pipeline is not None:
        tr = getattr(_runtime_pipeline, "_transcriber", None)
        if tr is not None:
            devices["asr"] = {
                "device": str(getattr(tr, "device", "")),
                "compute_type": getattr(tr, "compute_type", None),
                "cuda_failed": bool(getattr(tr, "_cuda_failed", False)),
            }
        devices["diarizer"] = str(getattr(getattr(_runtime_pipeline.diarizer, "embedder", None), "device", ""))
        devices["pronunciation"] = str(getattr(_runtime_pipeline.pronunciation, "device", ""))
        l2 = getattr(_runtime_pipeline, "l2_mdd", None)
        devices["l2_mdd"] = str(getattr(l2, "device", "")) if l2 is not None else None

    return JSONResponse({
        "status": "healthy",
        "devices": devices,
        "models_ready": _runtime_pipeline is not None,
        "low_vram": getattr(_runtime_pipeline, "_low_vram", False) if _runtime_pipeline is not None else False,
        "uptime_sec": round(uptime_sec, 1),
        "uptime_human": f"{int(uptime_sec // 3600)}h {int((uptime_sec % 3600) // 60)}m",
        "gpu": gpu_info,
        "gpu_queue_waiting": _gpu_queue_count,
        "gpu_active_task": _gpu_active_task[:8] if _gpu_active_task else None,
        "tasks_active": active_tasks,
        "tasks_awaiting_review": awaiting_review_tasks,
        "tasks_completed": completed_tasks,
        "tasks_error": error_tasks,
        "public_url": PUBLIC_URL,
    })


if __name__ == "__main__":
    port = int(os.getenv("SPEAKAI_PORT", "8000"))
    host = os.getenv("SPEAKAI_HOST", "0.0.0.0")
    PUBLIC_URL = (os.getenv("SPEAKAI_API_URL") or f"http://127.0.0.1:{port}").strip().rstrip("/")
    print(f"🚀 SpeakAI Local AI Backend: http://127.0.0.1:{port}")
    uvicorn.run(app, host=host, port=port)
