"""Speech-to-text for automatic transcript using faster-whisper (CTranslate2)."""

from __future__ import annotations

import ctypes
import gc
import glob
import inspect
import math
import os
import re
import site
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchaudio
import yaml

from data.audio_preprocess import load_audio_file
from data.cmudict import expand_numbers_in_text
from infer.device_utils import resolve_device
from paths import PRONUNCIATION_CONFIG, ROOT

PathLike = Union[str, Path]
WHISPER_SR = 16000
WHISPER_CHUNK_SEC = 30.0
WHISPER_DEFAULT_MODEL = "large-v3-turbo"
LOCAL_FINETUNED_WHISPER_DIR = ROOT / "transformer_models" / "whisper-large-v3-turbo-vi-ct2"
LOCAL_CT2_WHISPER_DIR = ROOT / "pretrained_models" / "faster-whisper-large-v3-turbo"
LEGACY_WHISPER_ALIASES = frozenset({
    "openai/whisper-large-v3-turbo",
    "whisper-large-v3-turbo",
    "large-v3-turbo",
    "turbo",
})
DEFAULT_ALLOWED_LANGUAGES = ("en",)  # Strictly English-only: no Vietnamese detection/transcription


def _local_whisper_ready(local_dir: Path = LOCAL_FINETUNED_WHISPER_DIR) -> bool:
    return (
        local_dir.is_dir()
        and (local_dir / "model.bin").is_file()
        and (local_dir / "config.json").is_file()
    )


def _resolve_whisper_model_name(
    model_name: Optional[str],
    *,
    prefer_finetuned: bool = True,
) -> str:
    raw = (model_name or "").strip()
    if raw and os.path.isdir(raw) and os.path.isfile(os.path.join(raw, "model.bin")):
        return raw

    raw_lower = raw.lower()
    if not raw or raw_lower in LEGACY_WHISPER_ALIASES:
        if prefer_finetuned and _local_whisper_ready(LOCAL_FINETUNED_WHISPER_DIR):
            return str(LOCAL_FINETUNED_WHISPER_DIR)
        if _local_whisper_ready(LOCAL_CT2_WHISPER_DIR):
            return str(LOCAL_CT2_WHISPER_DIR)
        return WHISPER_DEFAULT_MODEL

    if raw.startswith("transformer_models") or raw.startswith("pretrained_models") or "/" in raw or "\\" in raw:
        cand = Path(raw)
        if not cand.is_absolute():
            cand = ROOT / cand
        if _local_whisper_ready(cand):
            return str(cand)
        if raw.startswith("transformer_models") or raw.startswith("pretrained_models") or "\\" in raw:
            if prefer_finetuned and _local_whisper_ready(LOCAL_FINETUNED_WHISPER_DIR):
                return str(LOCAL_FINETUNED_WHISPER_DIR)
            if _local_whisper_ready(LOCAL_CT2_WHISPER_DIR):
                return str(LOCAL_CT2_WHISPER_DIR)
            return WHISPER_DEFAULT_MODEL

    return raw


_transcriber: Optional["WhisperTranscriber"] = None
_transcriber_error: Optional[str] = None
_lock = threading.Lock()
_LINUX_CUDA_LIBS_PRELOADED = False

_CUDA_CUDNN_ERR_TOKENS = (
    "cudnn",
    "cublas",
    "cuda",
    "libcudnn",
    "cannot be loaded",
    "is not found",
    "compute type",
)


def _is_cuda_cudnn_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _CUDA_CUDNN_ERR_TOKENS)


def _preload_linux_cuda_libs(force: bool = False) -> List[str]:
    """Discover NVIDIA cuDNN/cuBLAS/CUDA runtime libs on Linux and preload via RTLD_GLOBAL."""
    global _LINUX_CUDA_LIBS_PRELOADED
    if not sys.platform.startswith("linux"):
        return []
    if _LINUX_CUDA_LIBS_PRELOADED and not force:
        return []

    candidate_dirs: List[Path] = []
    seen_dirs: set[str] = set()

    def _add_dir(p: Optional[Union[str, Path]]) -> None:
        if not p:
            return
        try:
            resolved = str(Path(p).resolve())
        except Exception:
            resolved = str(p)
        if resolved and resolved not in seen_dirs and os.path.isdir(resolved):
            seen_dirs.add(resolved)
            candidate_dirs.append(Path(resolved))

    for mod_name in ("nvidia.cudnn", "nvidia.cublas", "nvidia.cuda_runtime"):
        try:
            mod = __import__(mod_name, fromlist=["__path__"])
            for p in getattr(mod, "__path__", []) or []:
                _add_dir(p)
                _add_dir(Path(p) / "lib")
            mod_file = getattr(mod, "__file__", None)
            if mod_file:
                _add_dir(Path(mod_file).resolve().parent / "lib")
        except Exception:
            pass

    try:
        torch_dir = Path(torch.__file__).resolve().parent
        _add_dir(torch_dir / "lib")
        for sub in ("cudnn", "cublas", "cuda_runtime"):
            _add_dir(torch_dir.parent / "nvidia" / sub / "lib")
    except Exception:
        pass

    site_roots: List[str] = []
    try:
        site_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_roots.append(user_site)
    except Exception:
        pass
    for root_dir in site_roots:
        for sub in ("cudnn", "cublas", "cuda_runtime"):
            _add_dir(Path(root_dir) / "nvidia" / sub / "lib")

    if candidate_dirs:
        existing_ld = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
        new_prefixes = [str(d) for d in candidate_dirs if str(d) not in existing_ld]
        if new_prefixes:
            os.environ["LD_LIBRARY_PATH"] = ":".join(new_prefixes + existing_ld)

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    lib_order = (
        "libcudart.so.12",
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
        "libcudnn_graph.so.9",
    )
    loaded: List[str] = []
    for lib_name in lib_order:
        target_path: Optional[str] = None
        for d in candidate_dirs:
            exact = d / lib_name
            if exact.is_file():
                target_path = str(exact)
                break
            matches = sorted(glob.glob(str(d / f"{lib_name}.*")))
            if matches:
                target_path = matches[0]
                break
        if target_path:
            try:
                ctypes.CDLL(target_path, mode=rtld_global)
                loaded.append(target_path)
            except OSError:
                pass

    _LINUX_CUDA_LIBS_PRELOADED = True
    for d in candidate_dirs:
        for pat in ("libcudnn*.so.9*", "libcublas*.so.12*"):
            for m in sorted(glob.glob(str(d / pat))):
                if m in loaded:
                    continue
                try:
                    ctypes.CDLL(m, mode=rtld_global)
                    loaded.append(m)
                except OSError:
                    pass
    return loaded


def clean_whisper_hallucinations(text: str) -> str:
    """Clean common Whisper hallucinations, YouTube tags, and loop repetitions."""
    if not text:
        return ""

    cleaned = re.sub(r"\[.*?\]|\(.*?\)", " ", text).strip()
    cleaned = re.sub(r"\*+", " ", cleaned).strip()

    lower = cleaned.lower().strip(" .,!?")
    hallucination_phrases = {
        "thank you for watching", "thanks for watching", "please subscribe",
        "subtitles by", "like and subscribe", "see you next time",
        "thank you so much for watching", "watch next", "translated by",
        "the student answers", "the student answer",
    }
    for phrase in hallucination_phrases:
        if lower == phrase:
            return ""
        if lower.startswith(phrase + " "):
            cleaned = cleaned[len(phrase):].strip()
            lower = cleaned.lower().strip(" .,!?")
        if lower.endswith(" " + phrase):
            cleaned = cleaned[:-len(phrase)].strip()
            lower = cleaned.lower().strip(" .,!?")

    # Catch exact repeated meta-prompt phrases (e.g. "the student answers the student answer")
    if lower and all(tok in ("the", "student", "answers", "answer", "teacher", "asks") for tok in re.findall(r"\w+", lower)):
        return ""

    cleaned = re.sub(r"\b(\w+(?:\s+\w+){0,2})(?:\s+\1){2,}\b", r"\1", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def _normalize_transcript(text: str, is_vietnamese: bool = False) -> str:
    """Normalize transcript for display or pronunciation assessment."""
    text = clean_whisper_hallucinations(text)
    if not text:
        return ""

    if is_vietnamese:
        text = re.sub(r"[^\w\s\u00C0-\u1EF9']", " ", text)
        return " ".join(text.split())

    text = expand_numbers_in_text(text)
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w\s']", " ", text.upper())
    return " ".join(text.split())


def _load_asr_config() -> Dict[str, Any]:
    if PRONUNCIATION_CONFIG.is_file():
        with open(PRONUNCIATION_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("asr") or {}
    return {}


def _resolve_compute_type(
    requested: Optional[str],
    device: torch.device,
    model_name: Optional[str] = None,
) -> str:
    raw = (requested or "").strip().lower()
    if device.type != "cuda":
        if raw in ("int8", "float32", "int16"):
            return raw
        return "int8"

    is_full_large = "large" in str(model_name or "").lower() and "turbo" not in str(model_name or "").lower()
    total_vram_mb = 0.0
    if torch.cuda.is_available():
        try:
            idx = int(device.index or 0)
            total_vram_mb = torch.cuda.get_device_properties(idx).total_memory / (1024 * 1024)
        except Exception:
            total_vram_mb = 0.0

    if raw in ("", "auto"):
        if is_full_large and 0 < total_vram_mb < 6500.0:
            return "int8_float16"
        return "float16"
    if raw in ("float16", "int8_float16", "int8", "bfloat16", "float32"):
        if raw == "float16" and is_full_large and 0 < total_vram_mb < 6500.0:
            return "int8_float16"
        return raw
    return "int8_float16" if (is_full_large and 0 < total_vram_mb < 6500.0) else "float16"


def extract_pause_metrics(
    words: List[Dict[str, Any]],
    wav_np: Optional[np.ndarray] = None,
    sr: int = WHISPER_SR,
    *,
    pause_thresh_sec: float = 0.65,
    elongated_word_sec: float = 0.90,
) -> Dict[str, Any]:
    """Detect real intra-turn hesitations/pauses from Whisper word timestamps.
    Handles BOTH:
      1) Direct inter-word gaps: words[i].start - words[i-1].end >= pause_thresh_sec
      2) Leading silence absorbed inside an elongated word span (>= elongated_word_sec)
         verified by RMS energy inside wav_np.
    Returns clean timing metrics + `pause_annotated` string without altering the raw transcript.
    """
    if not words:
        return {
            "pauses": [],
            "pause_count": 0,
            "max_pause_sec": 0.0,
            "total_pause_sec": 0.0,
            "speech_wpm": 0.0,
            "pause_annotated": "",
        }

    pauses: List[Dict[str, Any]] = []
    annotated_tokens: List[str] = []

    def _leading_silence_sec(start_s: float, end_s: float) -> float:
        if wav_np is None or wav_np.ndim != 1 or len(wav_np) == 0 or sr <= 0:
            return 0.0
        s_idx = max(0, int(start_s * sr))
        e_idx = min(len(wav_np), int(end_s * sr))
        if e_idx - s_idx < int(pause_thresh_sec * sr):
            return 0.0
        seg = wav_np[s_idx:e_idx]
        frame = max(160, int(0.025 * sr))
        n_frames = len(seg) // frame
        if n_frames <= 1:
            return 0.0
        overall_rms = float(np.sqrt(np.mean(seg ** 2)))
        if overall_rms < 1e-4:
            return 0.0
        thr = max(0.008, overall_rms * 0.18)
        lead_frames = 0
        for f_i in range(n_frames):
            f_seg = seg[f_i * frame : (f_i + 1) * frame]
            f_rms = float(np.sqrt(np.mean(f_seg ** 2)))
            if f_rms < thr:
                lead_frames += 1
            else:
                break
        return lead_frames * (frame / float(sr))

    prev_end: Optional[float] = None
    for idx, w in enumerate(words):
        w_txt = str(w.get("word") or "").strip()
        if not w_txt:
            continue
        w_start = float(w.get("start", 0.0))
        w_end = max(w_start, float(w.get("end", w_start)))

        if prev_end is not None:
            gap = w_start - prev_end
            if gap < pause_thresh_sec and (w_end - w_start) >= elongated_word_sec:
                lead_sil = _leading_silence_sec(w_start, w_end)
                if lead_sil >= pause_thresh_sec:
                    gap = lead_sil
            if gap >= pause_thresh_sec:
                dur = round(float(gap), 2)
                pauses.append({"after_word_idx": max(0, len(annotated_tokens) - 1), "duration_sec": dur})
                annotated_tokens.append(f"[pause {dur:.1f}s]")

        annotated_tokens.append(w_txt)
        prev_end = w_end

    first_s = float(words[0].get("start", 0.0))
    last_e = max(first_s, float(words[-1].get("end", first_s)))
    span_sec = max(0.3, last_e - first_s)
    word_count = sum(1 for w in words if str(w.get("word") or "").strip())
    speech_wpm = round(word_count / span_sec * 60.0, 1) if span_sec > 0.3 else 0.0
    durations = [p["duration_sec"] for p in pauses]
    return {
        "pauses": pauses,
        "pause_count": len(pauses),
        "max_pause_sec": round(max(durations), 2) if durations else 0.0,
        "total_pause_sec": round(sum(durations), 2) if durations else 0.0,
        "speech_wpm": speech_wpm,
        "pause_annotated": " ".join(annotated_tokens),
    }


def extract_waveform_pause_metrics(
    wav_np: Optional[np.ndarray],
    text: str = "",
    sr: int = WHISPER_SR,
    *,
    pause_thresh_sec: float = 0.65,
    frame_sec: float = 0.025,
) -> Dict[str, Any]:
    """Fast (<1ms) RMS energy pause & WPM detector directly on 1D float32 waveform.
    Counts ONLY internal silence runs >= pause_thresh_sec strictly between active speech bursts
    (ignores leading/trailing clip silence), avoiding Whisper word_timestamps hallucinations.
    """
    empty = {
        "pauses": [],
        "pause_count": 0,
        "max_pause_sec": 0.0,
        "total_pause_sec": 0.0,
        "speech_wpm": 0.0,
        "pause_annotated": "",
    }
    if wav_np is None or getattr(wav_np, "ndim", 0) != 1 or len(wav_np) == 0 or sr <= 0:
        return empty
    frame = max(160, int(frame_sec * sr))
    n_frames = len(wav_np) // frame
    if n_frames <= 2:
        return empty

    frames = wav_np[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    overall_rms = float(np.sqrt(np.mean(wav_np * wav_np)))
    if overall_rms < 1e-4:
        return empty

    thr = max(0.008, overall_rms * 0.20)
    active = rms >= thr
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        return empty

    first_i = int(active_idx[0])
    last_i = int(active_idx[-1])
    min_pause_frames = max(1, int(round(pause_thresh_sec / frame_sec)))
    pauses: List[Dict[str, Any]] = []
    i = first_i + 1
    while i < last_i:
        if not active[i]:
            j = i
            while j < last_i and not active[j]:
                j += 1
            if (j - i) >= min_pause_frames:
                s_sec = round(i * frame_sec, 2)
                e_sec = round(j * frame_sec, 2)
                pauses.append({
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "duration_sec": round((j - i) * frame_sec, 2),
                })
            i = j
        else:
            i += 1

    active_span_sec = max(0.3, (last_i - first_i + 1) * frame_sec)
    word_count = len(re.findall(r"[A-Za-z0-9']+", text or ""))
    speech_wpm = round(word_count / active_span_sec * 60.0, 1) if word_count > 0 else 0.0
    durations = [p["duration_sec"] for p in pauses]
    return {
        "pauses": pauses,
        "pause_count": len(pauses),
        "max_pause_sec": round(max(durations), 2) if durations else 0.0,
        "total_pause_sec": round(sum(durations), 2) if durations else 0.0,
        "speech_wpm": speech_wpm,
        "pause_annotated": "",
    }


class WhisperTranscriber:
    """
    Faster-Whisper (CTranslate2) ASR — default: large-v3-turbo (float16 on CUDA, int8 on CPU).
    Supports fast VRAM offload/restore via CTranslate2 unload_model(to_cpu=True) / load_model(keep_cache=True).
    """

    def __init__(
        self,
        model_name: str = WHISPER_DEFAULT_MODEL,
        language: str = "auto",
        device: Optional[str] = None,
        torch_dtype: Optional[str] = "float16",
        compute_type: Optional[str] = None,
        max_new_tokens: int = 440,
        asr_config: Optional[Dict[str, Any]] = None,
        allowed_languages: Optional[Sequence[str]] = None,
        cpu_threads: int = 0,
        prefer_finetuned: bool = True,
    ):
        from faster_whisper import WhisperModel

        asr_cfg = asr_config if asr_config is not None else _load_asr_config()
        resolved = device or resolve_device({"asr": asr_cfg}, asr_cfg.get("device"))
        self.device = torch.device(resolved)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")

        lang_cand = (language or asr_cfg.get("language", "en")).strip().lower()
        self.language = "en" if lang_cand in ("auto", "", "none", "en", "english") else lang_cand
        self._explicit_auto = lang_cand in ("auto", "", "none")

        raw_allowed = allowed_languages or asr_cfg.get("allowed_languages") or DEFAULT_ALLOWED_LANGUAGES
        norm_allowed: List[str] = []
        for code in raw_allowed:
            c = str(code).strip().lower()
            if c and c not in norm_allowed:
                norm_allowed.append(c)
        if not self._explicit_auto and not (allowed_languages and "vi" in [str(x).lower() for x in allowed_languages]):
            norm_allowed = [c for c in norm_allowed if c not in ("vi", "vie", "vietnamese")] or ["en"]
        self.allowed_languages: Tuple[str, ...] = tuple(norm_allowed or ["en"])

        self.model_name = _resolve_whisper_model_name(model_name, prefer_finetuned=prefer_finetuned)
        self.max_new_tokens = int(max_new_tokens or asr_cfg.get("max_new_tokens", 440))
        self.beam_size = int(asr_cfg.get("beam_size", 5))
        self.patience = float(asr_cfg.get("patience", 1.0))
        raw_temp = asr_cfg.get("temperature", (0.0, 0.2, 0.4))
        if isinstance(raw_temp, (list, tuple)):
            self.temperature: Tuple[float, ...] = tuple(float(x) for x in raw_temp) or (0.0, 0.2, 0.4)
        else:
            self.temperature = (float(raw_temp),)
        self.repetition_penalty = float(asr_cfg.get("repetition_penalty", 1.05))
        self.compression_ratio_threshold = float(asr_cfg.get("compression_ratio_threshold", 2.2))
        self.no_repeat_ngram_size = int(asr_cfg.get("no_repeat_ngram_size", 3))
        self._cpu_threads = int(
            cpu_threads or asr_cfg.get("cpu_threads") or os.getenv("SPEAKAI_CPU_THREADS") or 4
        )

        req_compute = compute_type or asr_cfg.get("compute_type") or torch_dtype or asr_cfg.get("torch_dtype") or "auto"
        self.compute_type = _resolve_compute_type(req_compute, self.device, model_name=self.model_name)
        self._cuda_device: Optional[torch.device] = self.device if self.device.type == "cuda" else None
        self._cuda_compute_type = _resolve_compute_type(req_compute, torch.device("cuda"), model_name=self.model_name)

        is_local = os.path.isdir(self.model_name)
        fw_device = "cuda" if self.device.type == "cuda" else "cpu"
        fw_index = int(self.device.index or 0) if self.device.type == "cuda" else 0
        self._cuda_failed: bool = False
        self._retried_linux_preload: bool = False

        if fw_device == "cuda":
            _preload_linux_cuda_libs()

        try:
            self.model = WhisperModel(
                self.model_name,
                device=fw_device,
                device_index=fw_index,
                compute_type=self.compute_type,
                cpu_threads=self._cpu_threads,
                local_files_only=is_local,
            )
        except Exception as exc:
            model_ready = False
            if fw_device == "cuda" and _is_cuda_cudnn_error(exc) and self.compute_type != "int8_float16":
                try:
                    self.model = WhisperModel(
                        self.model_name,
                        device="cuda",
                        device_index=fw_index,
                        compute_type="int8_float16",
                        cpu_threads=self._cpu_threads,
                        local_files_only=is_local,
                    )
                    self.compute_type = "int8_float16"
                    self._cuda_compute_type = "int8_float16"
                    model_ready = True
                    print(
                        f"[ASR][WARN] CUDA float16 init failed ({type(exc).__name__}: {exc}); using CUDA int8_float16.",
                        flush=True,
                    )
                except Exception as exc2:
                    exc = exc2
            if model_ready:
                pass
            elif fw_device == "cuda" and _is_cuda_cudnn_error(exc):
                print(
                    f"[ASR][WARN] CUDA WhisperModel init failed ({type(exc).__name__}: {exc}); falling back to CPU (int8)",
                    flush=True,
                )
                self._cuda_failed = True
                self._cuda_device = None
                self.device = torch.device("cpu")
                self.compute_type = "int8"
                self.model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    device_index=0,
                    compute_type="int8",
                    cpu_threads=self._cpu_threads,
                    local_files_only=is_local,
                )
            else:
                raise

        try:
            self._transcribe_params = frozenset(inspect.signature(self.model.transcribe).parameters.keys())
        except Exception:
            self._transcribe_params = frozenset()
        self._ct2_lock = threading.Lock()

    def _fallback_to_cpu(self, reason: str) -> None:
        """Switch Faster-Whisper to CPU (int8) if CUDA/cuDNN runtime fails."""
        from faster_whisper import WhisperModel

        self._cuda_failed = True
        self._cuda_device = None
        print(
            f"[ASR][WARN] Switching Faster-Whisper to CPU (int8) due to CUDA/cuDNN error: {reason}",
            flush=True,
        )
        old_ct2 = getattr(getattr(self, "model", None), "model", None)
        if old_ct2 is not None:
            try:
                if getattr(old_ct2, "model_is_loaded", False):
                    old_ct2.unload_model(to_cpu=False)
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model = WhisperModel(
            self.model_name,
            device="cpu",
            device_index=0,
            compute_type="int8",
            cpu_threads=self._cpu_threads,
            local_files_only=os.path.isdir(self.model_name),
        )
        self.device = torch.device("cpu")
        self.compute_type = "int8"
        try:
            self._transcribe_params = frozenset(inspect.signature(self.model.transcribe).parameters.keys())
        except Exception:
            self._transcribe_params = frozenset()

    def ensure_loaded(self) -> None:
        """Ensure CTranslate2 model weights are loaded on its target device."""
        ct2 = getattr(self.model, "model", None)
        if ct2 is not None and hasattr(ct2, "model_is_loaded") and not ct2.model_is_loaded:
            ct2.load_model(keep_cache=True)

    def to(self, device: str | torch.device) -> "WhisperTranscriber":
        """Park CTranslate2 model to CPU RAM (to_cpu=True) or restore onto GPU (keep_cache=True)."""
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            target = torch.device("cpu")

        ct2 = getattr(self.model, "model", None)
        with self._ct2_lock:
            if target.type == "cpu":
                if self.device.type == "cuda" and ct2 is not None:
                    if getattr(ct2, "model_is_loaded", True):
                        ct2.unload_model(to_cpu=True)
                    self.device = torch.device("cpu")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return self

            # Target is CUDA
            if self._cuda_failed:
                return self

            if self._cuda_device is None:
                from faster_whisper import WhisperModel

                _preload_linux_cuda_libs()
                is_local = os.path.isdir(self.model_name)
                fw_index = int(target.index or 0)
                self.model = WhisperModel(
                    self.model_name,
                    device="cuda",
                    device_index=fw_index,
                    compute_type=self._cuda_compute_type,
                    cpu_threads=self._cpu_threads,
                    local_files_only=is_local,
                )
                self._cuda_device = target
                self.compute_type = self._cuda_compute_type
                self.device = target
                return self

            if ct2 is not None and not getattr(ct2, "model_is_loaded", True):
                ct2.load_model(keep_cache=True)
            self.device = self._cuda_device
            return self

    def detect_language_probs(
        self,
        wav_or_features: Union[torch.Tensor, np.ndarray],
    ) -> Tuple[str, Dict[str, float]]:
        """
        Detect language restricted strictly to self.allowed_languages (e.g. EN vs VI)
        and return (best_language, {lang_code: probability}).
        """
        allowed = self.allowed_languages or DEFAULT_ALLOWED_LANGUAGES
        if len(allowed) <= 1 or allowed == ("en",):
            return "en", {"en": 1.0}
        default_lang = allowed[0]

        if str(self.model_name).lower().endswith(".en"):
            return "en", {c: (1.0 if c == "en" else 0.0) for c in allowed}

        import ctranslate2
        from faster_whisper.audio import pad_or_trim

        self.ensure_loaded()
        ct2 = self.model.model
        feat_ext = self.model.feature_extractor
        nb_frames = int(getattr(feat_ext, "nb_max_frames", 3000))

        arr = (
            wav_or_features.detach().cpu().float().numpy()
            if isinstance(wav_or_features, torch.Tensor)
            else np.asarray(wav_or_features, dtype=np.float32)
        )
        if arr.ndim == 1:
            n_samples = int(getattr(feat_ext, "n_samples", WHISPER_SR * 30))
            mels = feat_ext(arr[:n_samples])
            mels = pad_or_trim(mels, length=nb_frames)[None, ...]
        elif arr.ndim == 2:
            mels = pad_or_trim(arr, length=nb_frames)[None, ...]
        else:
            mels = pad_or_trim(arr, length=nb_frames)

        sv = ctranslate2.StorageView.from_array(np.ascontiguousarray(mels, dtype=np.float32))
        results = ct2.detect_language(sv)[0]
        raw_map = {str(tok).strip("<|>").lower(): float(prob) for tok, prob in results}

        filtered = {c: raw_map.get(c, 0.0) for c in allowed}
        total = sum(filtered.values())
        if total > 0.0:
            probs = {c: filtered[c] / total for c in allowed}
        else:
            probs = {c: (1.0 if c == default_lang else 0.0) for c in allowed}
        best_lang = max(allowed, key=lambda c: probs[c])
        return best_lang, probs

    def detect_language(self, wav_or_features: Union[torch.Tensor, np.ndarray]) -> str:
        """Detect language code restricted to self.allowed_languages."""
        lang, _ = self.detect_language_probs(wav_or_features)
        return lang

    def detect_language_batch(
        self,
        audio_chunks: Sequence[np.ndarray],
        *,
        batch_size: int = 32,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> List[Dict[str, float]]:
        """
        Batched 1-step CTranslate2 Whisper Acoustic LID (encode once -> detect_language + no_speech_prob).
        Returns list of dicts with keys: raw_en, raw_vi, p_en, p_vi, p_nospeech.
        """
        if not audio_chunks:
            return []

        import ctranslate2
        from faster_whisper.audio import pad_or_trim

        self.ensure_loaded()
        ct2 = self.model.model
        feat_ext = self.model.feature_extractor
        nb_frames = int(getattr(feat_ext, "nb_max_frames", 3000))
        total = len(audio_chunks)
        bs = max(1, int(batch_size))
        outputs: List[Dict[str, float]] = []

        for idx in range(0, total, bs):
            sub = audio_chunks[idx : idx + bs]
            if progress_callback and (
                idx == 0 or (idx + bs) % (bs * 2) == 0 or idx + len(sub) >= total
            ):
                progress_callback(
                    f"Đang phân tích âm học ngôn ngữ EN/VI ({min(total, idx + len(sub))}/{total} đoạn)..."
                )

            mel_batch = np.stack(
                [pad_or_trim(feat_ext(np.asarray(c, dtype=np.float32)), length=nb_frames) for c in sub],
                axis=0,
            )

            def _run_batch_encode() -> Tuple[Any, Any]:
                sv_loc = ctranslate2.StorageView.from_array(np.ascontiguousarray(mel_batch, dtype=np.float32))
                enc_loc = self.model.model.encode(sv_loc)
                dl_loc = self.model.model.detect_language(enc_loc)
                gen_loc = self.model.model.generate(
                    enc_loc,
                    [["<|startoftranscript|>"]] * len(sub),
                    max_length=2,
                    return_scores=False,
                    return_no_speech_prob=True,
                )
                return dl_loc, gen_loc

            try:
                dl_batch, gen_batch = _run_batch_encode()
            except RuntimeError as exc:
                if self.device.type == "cuda" and _is_cuda_cudnn_error(exc):
                    if sys.platform.startswith("linux") and not self._retried_linux_preload:
                        self._retried_linux_preload = True
                        _preload_linux_cuda_libs(force=True)
                        try:
                            dl_batch, gen_batch = _run_batch_encode()
                        except RuntimeError as exc2:
                            self._fallback_to_cpu(f"{type(exc2).__name__}: {exc2}")
                            dl_batch, gen_batch = _run_batch_encode()
                    else:
                        self._fallback_to_cpu(f"{type(exc).__name__}: {exc}")
                        dl_batch, gen_batch = _run_batch_encode()
                else:
                    raise

            for pairs, gen_res in zip(dl_batch, gen_batch):
                lang_map = {str(tok).strip("<|>").lower(): float(prob) for tok, prob in pairs}
                raw_en = lang_map.get("en", 0.0)
                raw_vi = lang_map.get("vi", 0.0)
                denom = raw_en + raw_vi
                if denom > 0.0:
                    p_en = raw_en / denom
                    p_vi = raw_vi / denom
                else:
                    p_en = 0.0
                    p_vi = 0.0
                p_ns = float(getattr(gen_res, "no_speech_prob", 0.0) or 0.0)
                outputs.append({
                    "raw_en": raw_en,
                    "raw_vi": raw_vi,
                    "p_en": p_en,
                    "p_vi": p_vi,
                    "p_nospeech": p_ns,
                })

        return outputs

    def _run_ct2_transcribe(
        self,
        wav_np: np.ndarray,
        *,
        language: Optional[str],
        prompt: Optional[str] = None,
        beam_size: Optional[int] = None,
        temperature: Optional[Tuple[float, ...]] = None,
        word_timestamps: bool = False,
    ) -> Tuple[str, str, str, float, List[Dict[str, Any]]]:
        self.ensure_loaded()
        orig_wav_np = wav_np
        orig_duration_sec = float(orig_wav_np.shape[0]) / float(WHISPER_SR) if orig_wav_np.ndim == 1 else 0.0
        pad_left_sec = 0.0
        if orig_wav_np.ndim == 1 and 0 < orig_wav_np.shape[0] < int(28.0 * WHISPER_SR):
            pad_left = int(0.20 * WHISPER_SR)
            pad_right = int(0.12 * WHISPER_SR)
            pad_left_sec = pad_left / float(WHISPER_SR)
            wav_np = np.ascontiguousarray(
                np.pad(orig_wav_np, (pad_left, pad_right), mode="constant"),
                dtype=np.float32,
            )
        model_max_len = int(getattr(self.model, "max_length", 448) or 448)
        clean_prompt = (prompt or "").strip()
        prompt_tokens = 8  # SOT + language + transcribe + notimestamps/timestamp tokens
        if clean_prompt:
            hf_tok = getattr(self.model, "hf_tokenizer", None)
            if hf_tok is not None:
                enc = hf_tok.encode(f" {clean_prompt}")
                enc_ids = getattr(enc, "ids", enc)
                max_prompt_ids = max(16, model_max_len // 2 - 16)
                if len(enc_ids) > max_prompt_ids:
                    enc_ids = enc_ids[-max_prompt_ids:]
                    clean_prompt = hf_tok.decode(enc_ids, skip_special_tokens=True).strip()
                prompt_tokens += 1 + len(enc_ids)
            else:
                prompt_tokens += 1 + len(clean_prompt.split()) * 2

        remaining = max(16, model_max_len - prompt_tokens - 4)
        duration_token_cap = max(24, int(math.ceil(orig_duration_sec * 10.0)) + 12)
        if self.max_new_tokens > 0:
            eff_max_new = min(self.max_new_tokens, remaining, duration_token_cap)
        else:
            eff_max_new = min(remaining, duration_token_cap)

        eff_beam = max(1, int(self.beam_size if beam_size is None else beam_size))
        eff_temp = getattr(self, "temperature", (0.0, 0.2)) if temperature is None else tuple(float(t) for t in temperature)
        trans_kw: Dict[str, Any] = {
            "language": language or "en",
            "task": "transcribe",
            "beam_size": eff_beam,
            "best_of": min(2, eff_beam),
            "patience": self.patience,
            "temperature": eff_temp,
            "repetition_penalty": float(getattr(self, "repetition_penalty", 1.05)),
            "compression_ratio_threshold": float(getattr(self, "compression_ratio_threshold", 2.2)),
            "no_repeat_ngram_size": int(getattr(self, "no_repeat_ngram_size", 3)),
            "vad_filter": False,
            "without_timestamps": False if word_timestamps else (orig_duration_sec < 25.0),
            "word_timestamps": bool(word_timestamps),
            "condition_on_previous_text": False,
            "max_new_tokens": eff_max_new,
        }
        if clean_prompt:
            trans_kw["initial_prompt"] = clean_prompt
        if getattr(self, "_transcribe_params", None):
            trans_kw = {k: v for k, v in trans_kw.items() if k in self._transcribe_params}

        def _collect_text(segs: Any) -> Tuple[str, float, List[Dict[str, Any]]]:
            parts: List[str] = []
            lps: List[float] = []
            collected_words: List[Dict[str, Any]] = []
            for seg in segs:
                stxt = (seg.text or "").strip()
                if not stxt:
                    continue
                nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                alp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
                if nsp >= 0.90 or (nsp >= 0.65 and alp <= -0.95) or alp <= -1.60:
                    continue
                parts.append(stxt)
                lps.append(alp)
                if word_timestamps:
                    for w_obj in (getattr(seg, "words", None) or []):
                        wt = str(getattr(w_obj, "word", "") or "").strip()
                        if not wt:
                            continue
                        ws = max(0.0, float(getattr(w_obj, "start", 0.0)) - pad_left_sec)
                        we = max(ws, float(getattr(w_obj, "end", ws)) - pad_left_sec)
                        if orig_duration_sec > 0:
                            ws = min(orig_duration_sec, ws)
                            we = min(orig_duration_sec, we)
                        collected_words.append({"word": wt, "start": round(ws, 2), "end": round(we, 2)})
            mean_lp = (sum(lps) / float(len(lps))) if lps else -9.0
            return " ".join(parts), mean_lp, collected_words

        def _exec_transcribe(kw: Dict[str, Any], audio_arr: Optional[np.ndarray] = None) -> Tuple[str, float, Any, List[Dict[str, Any]]]:
            target_wav = wav_np if audio_arr is None else audio_arr
            eff_kw = (
                {k: v for k, v in kw.items() if k in self._transcribe_params}
                if getattr(self, "_transcribe_params", None)
                else kw
            )
            try:
                segs, inf = self.model.transcribe(target_wav, **eff_kw)
                txt, mlp, wlist = _collect_text(segs)
                return txt, mlp, inf, wlist
            except RuntimeError as exc:
                if self.device.type == "cuda" and _is_cuda_cudnn_error(exc):
                    if sys.platform.startswith("linux") and not self._retried_linux_preload:
                        self._retried_linux_preload = True
                        _preload_linux_cuda_libs(force=True)
                        try:
                            segs, inf = self.model.transcribe(target_wav, **eff_kw)
                            txt, mlp, wlist = _collect_text(segs)
                            return txt, mlp, inf, wlist
                        except RuntimeError as exc2:
                            self._fallback_to_cpu(f"{type(exc2).__name__}: {exc2}")
                    else:
                        self._fallback_to_cpu(f"{type(exc).__name__}: {exc}")
                    cpu_eff_kw = (
                        {k: v for k, v in kw.items() if k in self._transcribe_params}
                        if getattr(self, "_transcribe_params", None)
                        else kw
                    )
                    segs, inf = self.model.transcribe(target_wav, **cpu_eff_kw)
                    txt, mlp, wlist = _collect_text(segs)
                    return txt, mlp, inf, wlist
                raise

        raw_text, raw_lp, info, raw_words = _exec_transcribe(trans_kw)
        used_lang = getattr(info, "language", None) or language or "en"
        alt_text = ""
        norm_alnum = lambda s: re.findall(r"[a-z0-9']+", (s or "").lower())
        _adjacent_repeat_count = lambda toks: sum(1 for a, b in zip(toks, toks[1:]) if a == b)

        # Guard against prompt-echo hallucination, low-confidence prompt hallucinations, or runaway word-rate loops
        if clean_prompt:
            raw_tokens = norm_alnum(raw_text)
            prompt_tokens_list = norm_alnum(clean_prompt)
            cleaned_preview = clean_whisper_hallucinations(raw_text)
            raw_trigrams = {tuple(raw_tokens[k : k + 3]) for k in range(max(0, len(raw_tokens) - 2))}
            prompt_trigrams = {tuple(prompt_tokens_list[k : k + 3]) for k in range(max(0, len(prompt_tokens_list) - 2))}
            overlap_ratio = (
                sum(1 for tok in raw_tokens if tok in set(prompt_tokens_list)) / float(max(1, len(raw_tokens)))
            )
            has_phrase_echo = bool(
                raw_trigrams and (raw_trigrams & prompt_trigrams) and overlap_ratio >= 0.65
            )
            looks_like_prompt_echo = (
                (not cleaned_preview)
                or has_phrase_echo
                or ("student answer" in raw_text.lower())
                or (
                    len(raw_tokens) >= 3
                    and " ".join(raw_tokens) in " ".join(prompt_tokens_list)
                )
            )
            max_plausible_words = max(10, int(math.ceil(orig_duration_sec * 6.5)))
            too_many_words = len(raw_tokens) > max_plausible_words
            low_conf_prompt = raw_lp < -0.82
            unprompted_ran = False
            if looks_like_prompt_echo or too_many_words or low_conf_prompt:
                unprompted_ran = True
                trans_kw.pop("initial_prompt", None)
                retry_text, retry_lp, info_retry, retry_words = _exec_transcribe(trans_kw)
                retry_clean = clean_whisper_hallucinations(retry_text)
                if looks_like_prompt_echo:
                    if retry_clean:
                        raw_text = retry_text
                        raw_lp = retry_lp
                        raw_words = retry_words
                        used_lang = getattr(info_retry, "language", None) or used_lang
                elif not retry_clean and low_conf_prompt:
                    raw_text = ""
                    raw_lp = retry_lp
                    raw_words = []
                elif (retry_lp > raw_lp + 0.08) or (too_many_words and len(retry_text.split()) < len(raw_tokens)):
                    raw_text = retry_text
                    raw_lp = retry_lp
                    raw_words = retry_words
                    used_lang = getattr(info_retry, "language", None) or used_lang
                elif retry_clean and len(retry_clean.split()) <= max_plausible_words and norm_alnum(retry_clean) != raw_tokens:
                    alt_text = retry_clean

            # Dual-hypothesis acoustic decoding on uncertain or letter-spelling turns
            is_spelling_prompt = clean_prompt.startswith("A-B-C-D-E-")
            if (
                not alt_text
                and not unprompted_ran
                and (raw_lp < -0.70 or is_spelling_prompt)
                and orig_wav_np.ndim == 1
                and 0 < orig_wav_np.shape[0] < int(28.0 * WHISPER_SR)
            ):
                alt_wav_np = np.ascontiguousarray(
                    np.pad(orig_wav_np, (int(0.30 * WHISPER_SR), int(0.20 * WHISPER_SR)), mode="constant"),
                    dtype=np.float32,
                )
                kw_no_prompt = dict(trans_kw)
                kw_no_prompt.pop("initial_prompt", None)
                kw_no_prompt["beam_size"] = min(eff_beam, 2)
                kw_no_prompt["temperature"] = (0.0,)
                kw_no_prompt["word_timestamps"] = False
                kw_no_prompt["without_timestamps"] = True
                alt_raw, alt_lp, _, _ = _exec_transcribe(kw_no_prompt, audio_arr=alt_wav_np)
                alt_clean = clean_whisper_hallucinations(alt_raw)
                lp_margin = 0.25 if is_spelling_prompt else 0.15
                alt_tokens = norm_alnum(alt_clean)
                raw_tokens_cmp = norm_alnum(raw_text)
                if (
                    alt_clean
                    and len(alt_clean.split()) <= max_plausible_words
                    and alt_lp >= raw_lp - lp_margin
                    and alt_tokens != raw_tokens_cmp
                    and _adjacent_repeat_count(alt_tokens) <= _adjacent_repeat_count(raw_tokens_cmp)
                ):
                    alt_text = alt_clean

        return raw_text, str(used_lang).lower(), alt_text, float(raw_lp), raw_words

    def _transcribe_waveform_with_meta(
        self,
        wav_np: np.ndarray,
        *,
        language_override: Optional[str] = None,
        prompt: Optional[str] = None,
        beam_size: Optional[int] = None,
        temperature: Optional[Tuple[float, ...]] = None,
        word_timestamps: bool = False,
    ) -> Dict[str, Any]:
        """Process 1D float32 numpy waveform and return normalized transcript + metadata."""
        from infer.lang_id import compute_vietnamese_percent, text_looks_vietnamese

        target_mode = (language_override or ("auto" if self._explicit_auto else self.language) or "en").strip().lower()

        if target_mode not in ("auto", "", "none"):
            raw_text, used_lang, alt_text, raw_lp, raw_words = self._run_ct2_transcribe(
                wav_np,
                language=target_mode,
                prompt=prompt,
                beam_size=beam_size,
                temperature=temperature,
                word_timestamps=word_timestamps,
            )
            is_vi = used_lang in ("vi", "vie", "vietnamese")
            normalized_text = _normalize_transcript(raw_text, is_vietnamese=is_vi)
            pause_info = (
                extract_pause_metrics(raw_words, wav_np, WHISPER_SR)
                if (word_timestamps and raw_words)
                else extract_waveform_pause_metrics(wav_np, normalized_text, WHISPER_SR)
            )
            return {
                "text": normalized_text,
                "raw_text": raw_text.strip(),
                "alt_text": alt_text.strip(),
                "avg_logprob": round(raw_lp, 3),
                "language": used_lang,
                "is_vietnamese": is_vi,
                "word_timestamps": raw_words if word_timestamps else [],
                **pause_info,
            }

        # Bilingual auto mode (e.g., EN/VI)
        detected_lang, lang_probs = self.detect_language_probs(wav_np)
        raw_text, used_lang, alt_text, raw_lp, raw_words = self._run_ct2_transcribe(
            wav_np,
            language=detected_lang,
            prompt=prompt,
            word_timestamps=word_timestamps,
        )

        vi_prob = float(lang_probs.get("vi", 1.0 if used_lang == "vi" else 0.0))
        vi_stats = compute_vietnamese_percent(vi_prob, raw_text, detected_lang=used_lang)
        is_vi = (
            (used_lang in ("vi", "vie", "vietnamese"))
            or text_looks_vietnamese(raw_text)
            or (vi_stats["vi_percent"] >= 50.0)
        )
        final_lang = "vi" if is_vi else ("en" if used_lang not in ("vi", "vie", "vietnamese") else used_lang)
        normalized_text = _normalize_transcript(raw_text, is_vietnamese=is_vi)
        pause_info = (
            extract_pause_metrics(raw_words, wav_np, WHISPER_SR)
            if (word_timestamps and raw_words)
            else extract_waveform_pause_metrics(wav_np, normalized_text, WHISPER_SR)
        )
        return {
            "text": normalized_text,
            "raw_text": raw_text.strip(),
            "alt_text": alt_text.strip(),
            "avg_logprob": round(raw_lp, 3),
            "language": final_lang,
            "is_vietnamese": is_vi,
            "word_timestamps": raw_words if word_timestamps else [],
            **pause_info,
            **vi_stats,
        }

    def transcribe_waveform(
        self,
        wav: Union[torch.Tensor, np.ndarray, Any],
        sample_rate: int = WHISPER_SR,
        *,
        language: Optional[str] = None,
        skip_vad_check: bool = False,
        prompt: Optional[str] = None,
        beam_size: Optional[int] = None,
        temperature: Optional[Tuple[float, ...]] = None,
        word_timestamps: bool = False,
    ) -> Dict[str, Any]:
        """Transcribe an in-memory 1D mono waveform without temporary file I/O."""
        from infer.lang_id import compute_vietnamese_percent

        if not isinstance(wav, torch.Tensor):
            wav_t = torch.as_tensor(wav, dtype=torch.float32)
        else:
            wav_t = wav.detach().cpu().float()
        if wav_t.dim() > 1:
            wav_t = wav_t.mean(0)
        if sample_rate != WHISPER_SR and wav_t.numel() > 0:
            wav_t = torchaudio.functional.resample(wav_t, sample_rate, WHISPER_SR)

        if wav_t.numel() == 0:
            raise ValueError("File audio rỗng")
        if not skip_vad_check:
            peak_amp = float(wav_t.abs().max())
            rms = float(torch.sqrt(torch.mean(wav_t ** 2)))
            if peak_amp < 0.015 or rms < 0.003:
                raise ValueError(f"Không phát hiện tiếng người trong audio (VAD: peak={peak_amp:.4f}, rms={rms:.4f})")

        duration_sec = float(wav_t.shape[0]) / float(WHISPER_SR)

        # Adaptive Peak Gain Normalization for soft/child voices (skip pure quiet hiss rms < 0.008)
        peak_val = float(wav_t.abs().max())
        rms_val = float(torch.sqrt(torch.mean(wav_t ** 2)))
        if peak_val > 1e-4 and rms_val >= 0.008:
            target_peak = 0.95
            gain = min(target_peak / peak_val, 4.0)
            if gain > 1.15:
                wav_t = wav_t * gain

        wav_np = np.ascontiguousarray(wav_t.numpy(), dtype=np.float32)
        chunk_samples = int(WHISPER_CHUNK_SEC * WHISPER_SR)
        target_mode = (language or ("auto" if self._explicit_auto else self.language) or "en").strip().lower()

        if target_mode not in ("auto", "", "none") or wav_np.shape[0] <= chunk_samples:
            res = self._transcribe_waveform_with_meta(
                wav_np,
                language_override=language,
                prompt=prompt,
                beam_size=beam_size,
                temperature=temperature,
                word_timestamps=word_timestamps,
            )
            res["duration_sec"] = duration_sec
            return res

        parts_text: List[str] = []
        parts_raw: List[str] = []
        detected_languages: List[str] = []
        is_vi_flags: List[bool] = []
        chunk_weights: List[float] = []
        chunk_vi_probs: List[float] = []

        for start in range(0, wav_np.shape[0], chunk_samples):
            chunk = wav_np[start : start + chunk_samples]
            chunk_res = self._transcribe_waveform_with_meta(chunk, language_override=language, prompt=prompt)
            if chunk_res["text"] or chunk_res["raw_text"]:
                parts_text.append(chunk_res["text"])
                parts_raw.append(chunk_res["raw_text"])
                detected_languages.append(chunk_res["language"])
                is_vi_flags.append(chunk_res["is_vietnamese"])
                w_sec = max(0.1, float(chunk.shape[0]) / float(WHISPER_SR))
                chunk_weights.append(w_sec)
                if "acoustic_vi_percent" in chunk_res or "language_probs" in chunk_res:
                    c_vi_prob = float(
                        (chunk_res.get("language_probs") or {}).get(
                            "vi", chunk_res.get("acoustic_vi_percent", 0.0) / 100.0
                        )
                    )
                    chunk_vi_probs.append(c_vi_prob)

        combined_text = " ".join(p for p in parts_text if p)
        combined_raw = " ".join(p for p in parts_raw if p)

        total_w = sum(chunk_weights) or 1.0
        avg_vi_prob = sum(p * w for p, w in zip(chunk_vi_probs, chunk_weights)) / total_w if chunk_vi_probs else 0.0
        overall_lang = "vi" if (any(is_vi_flags) or avg_vi_prob >= 0.5) else (detected_languages[0] if detected_languages else "en")
        vi_stats = compute_vietnamese_percent(avg_vi_prob, combined_raw or combined_text, detected_lang=overall_lang)
        is_any_vi = any(is_vi_flags) or (vi_stats["vi_percent"] >= 50.0)

        return {
            "text": combined_text,
            "raw_text": combined_raw,
            "language": "vi" if is_any_vi else "en",
            "is_vietnamese": is_any_vi,
            "duration_sec": duration_sec,
            **vi_stats,
        }

    def transcribe_with_meta(
        self,
        audio_path: PathLike,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        beam_size: Optional[int] = None,
        temperature: Optional[Tuple[float, ...]] = None,
        word_timestamps: bool = False,
    ) -> Dict[str, Any]:
        """Transcribe audio file and return metadata including detected language and optional word timestamps."""
        wav, sr = load_audio_file(audio_path)
        wav = wav.mean(0)
        return self.transcribe_waveform(
            wav,
            sample_rate=sr,
            language=language,
            prompt=prompt,
            beam_size=beam_size,
            temperature=temperature,
            word_timestamps=word_timestamps,
        )

    def transcribe(self, audio_path: PathLike, prompt: Optional[str] = None) -> str:
        """Transcribe audio file and return normalized text string."""
        meta = self.transcribe_with_meta(audio_path, prompt=prompt)
        return meta["text"]


def get_transcriber(
    device: Optional[str] = None,
    asr_config: Optional[Dict[str, Any]] = None,
) -> WhisperTranscriber:
    global _transcriber, _transcriber_error
    if _transcriber is not None:
        return _transcriber
    if _transcriber_error:
        raise RuntimeError(_transcriber_error)
    with _lock:
        if _transcriber is not None:
            return _transcriber
        if _transcriber_error:
            raise RuntimeError(_transcriber_error)
        try:
            asr = asr_config if asr_config is not None else _load_asr_config()
            target_device = device or asr.get("device")
            model_name = str(asr.get("model_name", "")).strip()

            _transcriber = WhisperTranscriber(
                model_name=model_name or WHISPER_DEFAULT_MODEL,
                language=asr.get("language", "en"),
                device=target_device,
                torch_dtype=asr.get("torch_dtype", "float16"),
                compute_type=asr.get("compute_type"),
                max_new_tokens=int(asr.get("max_new_tokens", 440)),
                asr_config=asr,
                allowed_languages=asr.get("allowed_languages"),
            )
        except Exception as exc:
            _transcriber_error = str(exc)
            raise RuntimeError(_transcriber_error) from exc
        return _transcriber


def transcribe_audio(
    audio_path: PathLike,
    *,
    asr_config: Optional[Dict[str, Any]] = None,
    prompt: Optional[str] = None,
) -> str:
    """Convenience helper returning normalized transcript string."""
    return get_transcriber(asr_config=asr_config).transcribe(audio_path, prompt=prompt)


def transcribe_audio_with_meta(
    audio_path: PathLike,
    *,
    asr_config: Optional[Dict[str, Any]] = None,
    prompt: Optional[str] = None,
    beam_size: Optional[int] = None,
    temperature: Optional[Tuple[float, ...]] = None,
    word_timestamps: bool = False,
) -> Dict[str, Any]:
    """Convenience helper returning transcript with language, pause metrics, and detection metadata."""
    return get_transcriber(asr_config=asr_config).transcribe_with_meta(
        audio_path,
        prompt=prompt,
        beam_size=beam_size,
        temperature=temperature,
        word_timestamps=word_timestamps,
    )
