"""Unified inference: diarize 2 speakers → split sentences → score each segment."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import gc
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import yaml

from data.audio_preprocess import PreprocessConfig
from data.silence_split import export_diarization_clips, split_audio_file
from infer.lang_id import is_vietnamese_segment

from infer.pronunciation import Predictor, L2MDDPredictor
from infer.transcribe import get_transcriber, transcribe_audio_with_meta
from infer.device_utils import resolve_device
from infer.asr_error_correction import AsrErrorCorrector
from models.pronunciation_scorer import PronunciationScorer
from paths import SPEAKER_DIARIZE_DIR, PRONUNCIATION_CONFIG, ROOT

_BACKCHANNEL_TOKENS = frozenset({
    "ok", "okay", "cool", "great", "good", "very good", "nice", "yes", "yeah",
    "right", "all right", "alright", "uh huh", "mm", "mmm", "hmm",
    "thank you", "thanks", "wow", "oh", "awesome",
})


def _is_pure_backchannel(text: str) -> bool:
    """True when an intervening teacher utterance is only brief encouragement, not a question or topic hint."""
    cleaned = re.sub(r"[^\w\s']", " ", (text or "").lower()).strip()
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return True
    if "?" in (text or ""):
        return False
    return cleaned in _BACKCHANNEL_TOKENS


_QUESTION_LEAD_RE = re.compile(
    r"\b(?:what(?:'s|\s+is|\s+are)?|who(?:'s|\s+is|\s+are)?|how(?:\s+many|\s+old|\s+much|\s+about)?|"
    r"why|where|when|which|do\s+you|are\s+you|can\s+you|would\s+you|tell\s+me|describe)\b",
    re.IGNORECASE,
)
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:and|so|okay|ok|alright|all\s+right|well|um|uh|mm+|hmm+|uh-huh|you\s+know|by\s+the\s+way|i\s+mean)\b[,.\s]*)+",
    re.IGNORECASE,
)


def build_context_prompt_for_turn(teacher_text: Optional[str]) -> Optional[str]:
    """Provide concise, unbiased question/spelling context as Whisper initial_prompt."""
    if not teacher_text:
        return None
    raw = " ".join(teacher_text.strip().split())
    if not raw or _is_pure_backchannel(raw):
        return None
    lower = raw.lower()
    if re.search(r"\bspell(?:ing)?\b", lower):
        return "A-B-C-D-E-F-G-H-I-J-K-L-M-N-O-P-Q-R-S-T-U-V-W-X-Y-Z."
    if re.search(r"\bwhat(?:'s|\s+is)\s+your\s+name\b", lower):
        return None

    had_qmark = "?" in raw
    clauses = [c.strip() for c in re.split(r"[.!?]+", raw) if c.strip()]
    if not clauses:
        return None

    chosen: Optional[str] = None
    for clause in reversed(clauses):
        raw_matches = list(_QUESTION_LEAD_RE.finditer(clause))
        # Filter out auxiliary "do you / are you / can you / would you" when it's part of an immediately preceding WH-question
        matches = []
        for idx_m, m in enumerate(raw_matches):
            if idx_m > 0 and re.match(r"^(?:do|are|can|would)\s+you\b", m.group(0), re.I):
                prev_gap_words = clause[raw_matches[idx_m - 1].start():m.start()].split()
                if len(prev_gap_words) <= 5:
                    continue
            matches.append(m)
        if matches:
            cand = clause[matches[-1].start():].strip()
            # Re-expand slightly earlier if the interrogative sits inside a tight phrase like "how about the X, what is ..."
            if len(matches) >= 2 and re.match(r"^(?:what|which)\b", cand, re.I) and clause[matches[-2].start():matches[-1].start()].lower().startswith(("how about", "and how about")):
                prev_sub = clause[matches[-2].start():].strip()
                if len(prev_sub.split()) <= 14:
                    cand = prev_sub
            cand = _LEADING_FILLER_RE.sub("", cand).strip(" ,.")
            if len(cand.split()) >= 3:
                chosen = cand
                break

    if chosen is None and had_qmark:
        cand = _LEADING_FILLER_RE.sub("", clauses[-1]).strip(" ,.")
        if len(cand.split()) >= 3:
            chosen = cand

    if not chosen:
        return None

    words = chosen.split()
    if len(words) > 16:
        # Narrow from the last interrogative cue, or keep trailing 14 words
        last_m = list(_QUESTION_LEAD_RE.finditer(chosen))
        if last_m:
            tail = chosen[last_m[-1].start():].strip()
            if len(tail.split()) >= 3:
                words = tail.split()
        if len(words) > 16:
            words = words[-14:]

    if len(words) < 3:
        return None

    res = " ".join(words).rstrip("?.!") + "?"
    return res[0].upper() + res[1:]


_NAME_QUESTION_RE = re.compile(
    r"\b(?:what(?:'s| is)\s+your\s+name|your\s+name|who\s+are\s+you|what\s+should\s+i\s+call\s+you)\b",
    re.I,
)


def _extract_given_name(student_name: Optional[str]) -> Optional[str]:
    """Extract clean given name token from full Vietnamese/English name (no hardcoding)."""
    clean = " ".join(str(student_name or "").split()).strip()
    if not clean:
        return None
    parts = [p for p in re.split(r"[\s,]+", clean) if p]
    if not parts:
        return None
    given = parts[-1].strip(".,!?;:\"'()")
    return given or None


def _resolve_preceding_question_prompt(
    teacher_sentences: Optional[List[Dict[str, Any]]],
    target_start_sec: float,
    max_lookback_sec: float = 10.0,
    student_name: Optional[str] = None,
) -> Optional[str]:
    """Find the most recent non-backchannel teacher question preceding target_start_sec.
    Adds a soft name hint ONLY when the teacher specifically asks for the student's name."""
    if not teacher_sentences:
        return None
    prec = [
        t for t in teacher_sentences
        if float(t.get("start_sec", 0.0)) < target_start_sec
        and float(t.get("end_sec", 0.0)) <= target_start_sec + 1.5
        and float(t.get("end_sec", 0.0)) >= target_start_sec - max_lookback_sec
    ]
    for t in reversed(prec):
        t_txt = str(t.get("transcript") or "").strip()
        if student_name and _NAME_QUESTION_RE.search(t_txt) and not re.search(r"\bspell(?:ing)?\b", t_txt, re.I):
            given = _extract_given_name(student_name)
            if given:
                return f"My name is {given}."
        prompt = build_context_prompt_for_turn(t_txt)
        if prompt:
            return prompt
    return None


def _attach_teacher_prompts(
    candidates: List[Dict[str, Any]],
    teacher_sentences: Optional[List[Dict[str, Any]]],
) -> None:
    """Attach full preceding teacher prompt (joining consecutive question fragments) to each student turn."""
    if not teacher_sentences or not candidates:
        return
    prev_student_end = 0.0
    for cand in candidates:
        s_start = float(cand.get("start_sec", 0.0))
        s_end = float(cand.get("end_sec", s_start))
        prec_all = [
            t for t in teacher_sentences
            if float(t.get("start_sec", 0.0)) < s_start and float(t.get("end_sec", 0.0)) <= s_start + 1.5
        ]
        if prec_all:
            since_prev = [
                t for t in prec_all
                if float(t.get("start_sec", 0.0)) >= prev_student_end - 0.15
            ]
            chosen = since_prev if since_prev else prec_all[-1:]
            prompt_text = " ".join(
                (t.get("transcript") or "").strip()
                for t in chosen
                if (t.get("transcript") or "").strip()
            )
            if prompt_text:
                cand["teacher_prompt"] = prompt_text
        prev_student_end = max(prev_student_end, s_end)

SCORE_KEYS = (
    "accuracy", "fluency", "prosodic", "total",
    "score_pronunciation", "score_fluency_coherence", "score_lexical", "score_grammar", "score_total",
    "overall", "context", "lexical", "grammar",
    "p", "fc", "lr", "gra",
)




INCOMPLETE_CONNECTORS = frozenset({
    "is", "are", "was", "were", "am", "my", "the", "a", "an", "and", "or",
    "for", "to", "in", "at", "with", "of", "like", "love", "want", "prefer", "because",
})

DEPENDENT_START_WORDS = frozenset({
    "in", "at", "on", "with", "for", "of", "to", "into", "and", "or", "because",
})


def _is_incomplete_turn(transcript: str) -> bool:
    """Returns True if the utterance ends abruptly with an incomplete connector or auxiliary verb."""
    s = (transcript or "").strip()
    if not s:
        return False
    if s.endswith("..."):
        return True
    words = [w.lower().strip() for w in re.sub(r"[^\w\s']", " ", s).split() if w.strip()]
    if not words:
        return False
    # If all tokens are single letters, it is a spelling turn (e.g. S-O-P-H-I-A), not an incomplete article
    if all(len(w) == 1 for w in words):
        return False
    return words[-1] in INCOMPLETE_CONNECTORS


def _is_dependent_fragment(transcript: str) -> bool:
    """Returns True if the utterance begins with a dependent preposition or conjunction without a full clause."""
    words = [w.lower().strip() for w in re.sub(r"[^\w\s']", " ", transcript).split() if w.strip()]
    if not words:
        return False
    if words[0] in DEPENDENT_START_WORDS and len(words) <= 5:
        has_verb = any(w in {"is", "are", "was", "were", "have", "has", "like", "live"} for w in words)
        return not has_verb
    return False


def _has_finite_verb(transcript: str) -> bool:
    """Returns True if the utterance contains a finite verb, auxiliary, or contraction."""
    clean_text = transcript.strip()
    words = [w.lower().strip() for w in re.sub(r"[^\w\s']", " ", clean_text).split() if w.strip()]
    if not words:
        return False
    common_verbs = {
        "is", "are", "was", "were", "am", "have", "has", "had", "do", "does", "did",
        "can", "could", "will", "would", "like", "likes", "liked", "live", "lives", "lived",
        "eat", "eats", "ate", "play", "plays", "played", "see", "sees", "saw", "prefer"
    }
    if any(w in common_verbs for w in words):
        return True
    if any("'" in w for w in clean_text.split()):
        return True
    return False


def _has_intervening_other_speaker_turn(
    start_sec: float,
    end_sec: float,
    diarize_segments: list,
    target_speaker: str = "Student",
    max_cue_duration: float = 1.5,
) -> bool:
    """
    Checks if the other speaker (e.g. Teacher) took a full conversational turn
    between start_sec and end_sec. A brief prompt/cue <= max_cue_duration is considered
    non-floor-holding scaffolding; any speech > max_cue_duration is an independent turn.
    """
    accepted_labels = {"student", "speaker b"} if target_speaker.lower() == "student" else {"teacher", "speaker a"}
    for seg in diarize_segments:
        spk = getattr(seg, "speaker", None) if not isinstance(seg, dict) else seg.get("speaker")
        if spk is None:
            continue
        if str(spk).lower() not in accepted_labels:
            s = float(getattr(seg, "start", 0) if not isinstance(seg, dict) else seg.get("start", 0))
            e = float(getattr(seg, "end", 0) if not isinstance(seg, dict) else seg.get("end", 0))
            if e > start_sec + 0.1 and s < end_sec - 0.1:
                dur = e - s
                if dur > max_cue_duration:
                    return True
    return False


def check_scoring_eligibility(
    transcript: str,
    duration_sec: float,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Check if utterance has audio duration and content words to be scored."""
    if not transcript or not transcript.strip():
        return False, "empty_transcript"

    clean_words = [
        w.lower().strip() for w in re.sub(r"[^\w\s']", " ", transcript).split() if w.strip()
    ]
    if not clean_words:
        return False, "no_content_words"

    if duration_sec > 0 and duration_sec < 0.3:
        return False, "too_short"

    return True, "eligible"


def _verify_human_speech_activity(
    mono_16k: Any,
    sample_rate: int = 16000,
) -> Tuple[bool, float, str]:
    """
    Gain-invariant Layer-1 acoustic speech verification (reusing classroom_lang RmsVad +
    300-3400Hz voice-band ratio + spectral flatness + adaptive noise floor).
    Rejects pure silence, stationary hum, and AGC-boosted white/pink noise without
    penalizing genuinely quiet human speech.
    """
    import numpy as np

    arr = np.asarray(mono_16k, dtype=np.float32).reshape(-1)
    if arr.size < int(0.25 * sample_rate):
        return False, 0.0, "Thời lượng ghi âm quá ngắn hoặc không có tín hiệu âm thanh."

    peak_amp = float(np.max(np.abs(arr)))
    rms_amp = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    if peak_amp < 0.008 or rms_amp < 0.0015:
        return False, 0.0, "Âm lượng quá nhỏ hoặc micro đang bị tắt tiếng."

    try:
        from classroom_lang.analyzer import _detect_speech_windows

        windows = _detect_speech_windows(
            arr,
            sample_rate=sample_rate,
            silence_rms_threshold=0.0045,
            speech_band_min_ratio=0.25,
            max_spectral_flatness=0.42,
        )
        speech_sec = sum((e - s) / float(sample_rate) for s, e in windows)
        if speech_sec < 0.25:
            return (
                False,
                round(speech_sec, 2),
                "Không phát hiện giọng nói hợp lệ (chỉ có khoảng lặng hoặc tạp âm nền).",
            )
        return True, round(speech_sec, 2), "ok"
    except Exception:
        # Conservative fallback if spectral helper is unavailable
        if peak_amp < 0.015 or rms_amp < 0.003:
            return False, 0.0, "Không phát hiện giọng nói hợp lệ trong bản ghi âm."
        return True, round(arr.size / float(sample_rate), 2), "ok"


def _compute_read_aloud_coverage(spoken_text: str, reference_text: str) -> float:
    """Continuous lexical recall + sequence coverage ∈ [0.0, 1.0] for read_aloud verification."""
    from data.cmudict import expand_numbers_in_text

    def _toks(s: str) -> List[str]:
        exp = expand_numbers_in_text((s or "").lower())
        return re.findall(r"[a-z0-9']+", exp)

    ref_words = _toks(reference_text)
    if not ref_words:
        return 1.0
    spoken_words = _toks(spoken_text)
    if not spoken_words:
        return 0.0

    ref_counts = Counter(ref_words)
    sp_counts = Counter(spoken_words)
    matched = sum((ref_counts & sp_counts).values())
    multiset_recall = matched / float(len(ref_words))
    seq_ratio = SequenceMatcher(None, spoken_words, ref_words).ratio()
    return round(min(1.0, 0.70 * multiset_recall + 0.30 * seq_ratio), 3)


def _apply_read_aloud_completeness(
    pr_band: float,
    coverage: float,
    *,
    full_threshold: float = 0.85,
    floor: float = 1.0,
) -> float:
    """Smoothly scale read_aloud PR band toward `floor` (1.0) when passage coverage is incomplete."""
    cov = max(0.0, min(1.0, float(coverage)))
    if cov <= 0.0:
        return round(floor, 1)
    if cov >= full_threshold:
        return round(max(floor, min(9.0, float(pr_band))), 1)
    factor = (cov / full_threshold) ** 1.15
    return round(max(floor, min(9.0, floor + (float(pr_band) - floor) * factor)), 1)


def _is_meaningful_transcript_edit(before: str, after: str) -> bool:
    """Return True when human review changed lexical/phonetic words beyond casing/punctuation."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    b_clean = norm(before)
    a_clean = norm(after)
    if not b_clean or not a_clean:
        return False
    return b_clean != a_clean


def _serialize_dialogue_turn(s: Dict[str, Any], role: Optional[str] = None) -> Dict[str, Any]:
    """Serialize a sentence record into a unified dialogue turn object."""
    resolved_role = role or s.get("role") or "student"
    out: Dict[str, Any] = {
        "index": s.get("index", 0),
        "role": resolved_role,
        "scored": bool(s.get("scored") and s.get("scores")),
        "eligibility_reason": s.get("eligibility_reason"),
        "start_sec": s.get("start_sec"),
        "end_sec": s.get("end_sec"),
        "duration_sec": s.get("duration_sec", 0.0),
        "transcript": s.get("transcript", ""),
        "audio": s.get("audio"),
        "scores": s.get("scores"),
        "errors": s.get("errors"),
        "words_detail": s.get("words_detail"),
    }
    if s.get("teacher_prompt"):
        out["teacher_prompt"] = s["teacher_prompt"]
    if s.get("qa_group_id") is not None:
        out["qa_group_id"] = int(s["qa_group_id"])
    if s.get("was_edited"):
        out["was_edited"] = True
        if s.get("asr_before"):
            out["asr_before"] = s["asr_before"]
    return out


def _make_unscored_turn(
    seg: Dict[str, Any],
    transcript: str,
    *,
    role: str,
    is_vietnamese: bool = False,
    language: str = "en",
    eligibility_reason: str = "unscored",
    asr_before: Optional[str] = None,
    was_edited: bool = False,
) -> Dict[str, Any]:
    """Build a standardized unscored turn record preserving transcript and timing."""
    words_neutral = [{"word": w, "status": "neutral"} for w in transcript.split() if w.strip()]
    out: Dict[str, Any] = {
        "index": seg["index"],
        "start_sec": seg["start_sec"],
        "end_sec": seg["end_sec"],
        "duration_sec": seg.get("duration_sec", 0.0),
        "audio": seg["path"],
        "transcript": transcript,
        "role": role,
        "scored": False,
        "is_vietnamese": is_vietnamese,
        "language": language,
        "eligibility_reason": eligibility_reason,
        "scores": None,
        "errors": {"phonemes": [], "words": []},
        "words_detail": words_neutral,
    }
    if was_edited:
        out["was_edited"] = True
        if asr_before:
            out["asr_before"] = asr_before
    return out


def _build_dialogue(
    teacher_sentences: List[Dict[str, Any]],
    student_sentences: List[Dict[str, Any]],
    qa_groups: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Chronological turns combining teacher and student utterances, plus optional qa_groups."""
    turns: List[Dict[str, Any]] = (
        [_serialize_dialogue_turn(s, role="teacher") for s in teacher_sentences]
        + [_serialize_dialogue_turn(s, role="student") for s in student_sentences]
    )
    turns.sort(key=lambda t: (t.get("start_sec") or 0, 0 if t["role"] == "teacher" else 1))
    out: Dict[str, Any] = {"turns": turns}
    if qa_groups:
        out["qa_groups"] = qa_groups
    return out


def _avg_scores(items: List[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    scored_items = [x for x in items if x.get("scored") is True and x.get("scores")]
    for key in SCORE_KEYS:
        vals = [x["scores"][key] for x in scored_items if x["scores"].get(key) is not None]
        if vals:
            out[key] = round(sum(vals) / len(vals), 2)
    return out


def _build_summary(
    sentences: List[Dict[str, Any]],
    qa_groups: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Computes clean summary scores as the natural arithmetic mean of Q&A groups (or sentences)."""
    scored_groups = [g for g in (qa_groups or []) if g.get("scored") is True and g.get("scores")]
    summary_scores = _avg_scores(scored_groups) if scored_groups else _avg_scores(sentences)
    # Mỗi lượt nói (turn) = một dòng — không ghép liền
    lines = [s["transcript"].strip() for s in sentences if s.get("transcript", "").strip()]
    full_transcript = "\n".join(lines)

    scored_count = sum(1 for s in sentences if s.get("scored") is True)
    unscored_count = len(sentences) - scored_count
    effective_scored_count = len(scored_groups) if scored_groups else scored_count

    # ── Pure arithmetic mean of the 4 IELTS criteria & overall (unrounded, 1 decimal place) ──
    if effective_scored_count > 0:
        p = round(summary_scores.get("p", summary_scores.get("score_pronunciation", summary_scores.get("accuracy", 7.0))), 1)
        fc = round(summary_scores.get("fc", summary_scores.get("score_fluency_coherence", summary_scores.get("fluency", 7.0))), 1)
        lr = round(summary_scores.get("lr", summary_scores.get("score_lexical", 7.0)), 1)
        gra = round(summary_scores.get("gra", summary_scores.get("score_grammar", 7.0)), 1)
        overall = round((p + fc + lr + gra) / 4.0, 1)

        summary_scores.update({
            "p": p,
            "fc": fc,
            "lr": lr,
            "gra": gra,
            "score_pronunciation": p,
            "score_fluency_coherence": fc,
            "score_lexical": lr,
            "score_grammar": gra,
            "overall": overall,
            "score_total": overall,
            "total": overall,
            "context": fc,
            "lexical": lr,
            "grammar": gra,
            "accuracy": p,
            "fluency": fc,
            "prosodic": p,
        })

    out: Dict[str, Any] = {
        "sentence_count": len(sentences),
        "scored_sentence_count": scored_count,
        "unscored_sentence_count": unscored_count,
        "transcript": full_transcript,
        "scores": summary_scores,
    }
    if qa_groups:
        out["qa_group_count"] = len(qa_groups)
        out["scored_qa_group_count"] = len(scored_groups)
    return out


class SpeakingPipeline:
    """Diarize 2 speakers → silence-split → per-sentence scoring with dual models."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        device: Optional[str] = None,
        pronunciation_ckpt: Optional[str] = None,
        l2_mdd_ckpt: Optional[str] = None,
        enable_feedback: bool = True,
        asr_device: Optional[str] = None,
        diarize_device: Optional[str] = None,
    ):
        config_path = Path(config_path or PRONUNCIATION_CONFIG)
        with open(config_path, encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        # Resolve local GPU/CPU target devices and low-VRAM orchestration (< 6.5 GB VRAM)
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if num_gpus >= 2:
            self.device = resolve_device(self.config, device or "cuda:1")
            self.asr_device = asr_device or "cuda:0"
            self.diarize_device = diarize_device or "cuda:0"
        else:
            self.device = resolve_device(self.config, device)
            self.asr_device = asr_device or (self.config.get("asr") or {}).get("device") or self.device
            self.diarize_device = diarize_device or self.device

        self._cuda_target = self.device if str(self.device).startswith("cuda") else None
        total_vram_mb = 0.0
        if self._cuda_target and torch.cuda.is_available():
            try:
                idx = torch.device(self._cuda_target).index or 0
                total_vram_mb = torch.cuda.get_device_properties(idx).total_memory / (1024 * 1024)
            except Exception:
                total_vram_mb = 0.0

        low_vram_env = os.getenv("SPEAKAI_LOW_VRAM", "auto").strip().lower()
        if low_vram_env in ("1", "true", "yes"):
            self._low_vram = bool(self._cuda_target)
        elif low_vram_env in ("0", "false", "no"):
            self._low_vram = False
        else:
            self._low_vram = bool(self._cuda_target) and (0 < total_vram_mb < 6500.0)

        self._vram_lock = threading.Lock()
        self._active_stage = "idle"
        init_device = "cpu" if self._low_vram else self.device
        init_asr_device = "cpu" if self._low_vram else self.asr_device
        init_diar_device = "cpu" if self._low_vram else self.diarize_device

        mode_label = f"Low-VRAM AutoSwap ({total_vram_mb:.0f} MB)" if self._low_vram else "Pinned"
        print(
            f"[Pipeline] Mode={mode_label} | Target Scoring={self.device} | ASR={self.asr_device} | Diarizer={self.diarize_device}",
            flush=True,
        )

        asr_cfg = self.config.setdefault("asr", {})
        asr_cfg["device"] = init_asr_device
        self.preprocess = PreprocessConfig.from_dict(self.config.get("audio_preprocess"))
        wavlm_name = self.config.get("wavlm", {}).get("model_name", "microsoft/wavlm-large")

        # Load Pronunciation Model (SpeechOcean762)
        self.pronunciation = Predictor(
            config_path,
            pronunciation_ckpt,
            init_device,
            wavlm_name=wavlm_name,
        )
        self.pronunciation.preprocess = self.preprocess

        # Load L2-MDD Model
        self.l2_mdd: Optional[L2MDDPredictor] = None
        try:
            self.l2_mdd = L2MDDPredictor(
                config_path,
                l2_mdd_ckpt,
                init_device,
            )
            self.l2_mdd.preprocess = self.preprocess
            print(f"[OK] L2-MDD model loaded (initial device={init_device})")
        except Exception as e:
            print(f"[WARN] L2-MDD model not available: {e}")
            self.l2_mdd = None

        if not SPEAKER_DIARIZE_DIR.is_dir():
            raise FileNotFoundError(f"speaker-diarize not found at {SPEAKER_DIARIZE_DIR}")
        if str(SPEAKER_DIARIZE_DIR) not in sys.path:
            sys.path.insert(0, str(SPEAKER_DIARIZE_DIR))
        from speaker_diarize.pipeline import TwoSpeakerSplitter

        # Load TwoSpeakerSplitter (ERes2Net + DeepFilterNet)
        diar_cfg = self.config.get("diarization") or {}
        vad_thresh = float(diar_cfg.get("vad_threshold_db", -42.0))
        consec_gap = float(diar_cfg.get("consecutive_merge_gap_sec", 2.5))
        boundary_win = float(diar_cfg.get("boundary_window_sec", 0.75))
        boundary_step = float(diar_cfg.get("boundary_step_sec", 0.10))
        sw_cont = float(diar_cfg.get("switch_penalty_continuous", 1.45))
        sw_pause = float(diar_cfg.get("switch_penalty_pause", 0.55))
        self.diarizer = TwoSpeakerSplitter(
            device=init_diar_device,
            vad_threshold_db=vad_thresh,
            cluster_window_sec=1.5,
            boundary_window_sec=boundary_win,
            min_speech_sec=0.25,
            min_segment_sec=0.3,
            merge_gap_sec=0.5,
            consecutive_merge_gap_sec=consec_gap,
            step_sec=0.50,
            boundary_step_sec=boundary_step,
            switch_penalty_continuous=sw_cont,
            switch_penalty_pause=sw_pause,
        )

        # Load Faster-Whisper Transcriber (initialize CUDA context first so to("cpu")/to("cuda") uses fast CT2 cache)
        asr_cfg["device"] = self.asr_device
        self._asr_cfg = asr_cfg
        self._transcriber = get_transcriber(device=self.asr_device, asr_config=self._asr_cfg)
        if self._low_vram:
            self._transcriber.to("cpu")
            self._asr_cfg["device"] = "cpu"

        self.enable_feedback = enable_feedback
        self.feedback_mode = "local"
        self._lang_id_cfg = self._asr_cfg.get("lang_id") or {}

    def _free_vram_mb(self) -> float:
        if not self._cuda_target or not torch.cuda.is_available():
            return 0.0
        try:
            free_bytes, _ = torch.cuda.mem_get_info(torch.device(self._cuda_target))
            return free_bytes / (1024 * 1024)
        except Exception:
            return 0.0

    def ensure_stage(self, stage: str) -> None:
        """Orchestrate GPU<->CPU residency across pipeline stages on low-VRAM GPUs."""
        if not self._low_vram or not self._cuda_target or not torch.cuda.is_available():
            return

        with self._vram_lock:
            target_gpu = self._cuda_target
            tr = self._transcriber
            diar_emb = getattr(self.diarizer, "embedder", None)

            def _park_cpu(*objs: Any) -> None:
                moved = False
                for obj in objs:
                    if obj is not None and hasattr(obj, "to"):
                        cur = str(getattr(obj, "device", "cpu"))
                        if cur != "cpu":
                            obj.to("cpu")
                            moved = True
                if moved:
                    gc.collect()
                    torch.cuda.empty_cache()

            if stage == "idle":
                _park_cpu(self.pronunciation, self.l2_mdd, tr, diar_emb)
                self._active_stage = "idle"
                return

            if stage == "diarize":
                _park_cpu(self.pronunciation, self.l2_mdd, tr)
                if diar_emb is not None:
                    diar_emb.to(target_gpu)
                self._active_stage = "diarize"
                return

            if stage == "asr":
                _park_cpu(self.pronunciation, self.l2_mdd, diar_emb)
                if tr is not None:
                    tr.to(target_gpu)
                    self._asr_cfg["device"] = str(target_gpu)
                self._active_stage = "asr"
                return

            if stage == "pronunciation":
                _park_cpu(tr, diar_emb, self.l2_mdd)
                self.pronunciation.to(target_gpu)
                self._active_stage = "pronunciation"
                return

            if stage == "l2_mdd":
                _park_cpu(tr, diar_emb, self.pronunciation)
                if self.l2_mdd is not None:
                    self.l2_mdd.to(target_gpu)
                self._active_stage = "l2_mdd"
                return

            if stage == "score":
                _park_cpu(tr, diar_emb)
                free_mb = self._free_vram_mb()
                need_both_mb = 1650.0 if self.l2_mdd is not None else 900.0
                if free_mb >= need_both_mb:
                    try:
                        self.pronunciation.to(target_gpu)
                        if self.l2_mdd is not None:
                            self.l2_mdd.to(target_gpu)
                        self._active_stage = "score_both"
                        return
                    except torch.cuda.OutOfMemoryError:
                        _park_cpu(self.l2_mdd)
                self.pronunciation.to(target_gpu)
                self._active_stage = "pronunciation"
                return

    def _diarize_two_speakers(
        self,
        audio_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        teacher_reference_path: Optional[Union[str, Path]] = None,
        teacher_embedding: Optional[Any] = None,
        student_embedding: Optional[Any] = None,
    ) -> Dict[str, Any]:
        self.ensure_stage("diarize")
        result = self.diarizer.split_file(
            audio_path,
            output_dir,
            teacher_reference_path=teacher_reference_path,
            teacher_embedding=teacher_embedding,
            student_embedding=student_embedding,
            apply_denoise=bool((self.config.get("diarization") or {}).get("apply_denoise", True)),
        )
        out: Dict[str, Any] = {
            "segments": result.segments,
            "duration_sec": result.duration_sec,
            "teacher_cluster": result.teacher_cluster,
            "teacher_segments": result.teacher_segments,
            "student_segments": result.student_segments,
        }
        if result.teacher_path and result.student_path:
            out["teacher"] = str(result.teacher_path)
            out["student"] = str(result.student_path)
        return out

    def _collect_speaker_segments(
        self,
        output_dir: Path,
        speaker: str,
        *,
        source_audio: Union[str, Path],
        diarize_segments: list,
    ) -> List[Dict[str, Any]]:
        split_cfg = self.config.get("sentence_split") or {}
        track_preprocess = PreprocessConfig.from_dict(self.config.get("audio_preprocess"))
        track_preprocess.denoise = False
        merge_gap = float(split_cfg.get("diarization_merge_gap_sec", 1.2))

        segments = export_diarization_clips(
            source_audio,
            diarize_segments,
            output_dir,
            speaker,
            track_preprocess,
            merge_gap_sec=merge_gap,
            min_duration_sec=float(split_cfg.get("min_segment_sec", 0.35)),
            prefix=f"{speaker.lower()}_turn",
            intervening_backchannel_max_sec=float(split_cfg.get("intervening_backchannel_max_sec", 0.85)),
        )
        return segments

    @classmethod
    def calibrate_scores_with_phonemes(
        cls,
        pron_scores: Dict[str, Any],
        words_detail: List[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None,
        l2_err_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Map multi-granularity SpeechOcean762 acoustic scores (0-10) + calibrated L2-MDD
        phoneme error rate (T=1.2389, tau=0.60) to TRUE IELTS Pronunciation Band (1.0-9.0,
        0.1 precision) via a general monotonic psychometric curve."""
        calibrated = dict(pron_scores)

        # 1. Multi-granularity acoustic composite (total + accuracy + prosodic)
        raw_total = pron_scores.get("total")
        raw_acc = pron_scores.get("accuracy")
        raw_pro = pron_scores.get("prosodic")
        if raw_total is not None and raw_acc is not None and raw_pro is not None:
            raw_acoustic = 0.50 * float(raw_total) + 0.25 * float(raw_acc) + 0.25 * float(raw_pro)
        elif raw_total is not None and raw_acc is not None:
            raw_acoustic = 0.70 * float(raw_total) + 0.30 * float(raw_acc)
        else:
            raw_final = pron_scores.get("final")
            raw_acoustic = float(raw_final if raw_final is not None else (raw_total if raw_total is not None else 6.8))

        # 2. Calibrated L2-MDD phoneme error rate (explicitly passed or inferred from words_detail)
        cfg = config or {}
        l2_pen_cfg = cfg.get("l2_mdd_penalty") or {}
        l2_enabled = bool(l2_pen_cfg.get("enabled", True))
        l2_weight = float(l2_pen_cfg.get("weight", 0.35)) if l2_enabled else 0.0
        err_rate = 0.0
        if l2_enabled:
            if l2_err_ratio is not None:
                err_rate = max(0.0, min(1.0, float(l2_err_ratio)))
            elif words_detail:
                tot_ph = 0
                bad_ph = 0
                for wd in words_detail:
                    for ph in (wd.get("phonemes") or []):
                        tot_ph += 1
                        if ph.get("status") in ("bad", "warning"):
                            bad_ph += 1
                if tot_ph > 0:
                    err_rate = bad_ph / float(tot_ph)

        eff_acoustic = raw_acoustic - l2_weight * (err_rate * 10.0)

        # 3. Continuous piecewise-linear curve: A1/A2 (~5.0-6.8) -> 3.5-4.5, B1/B2 (~7.6-8.6) -> 5.5-6.8, C1/C2 (>=9.1) -> 7.5-8.8
        anchor_eff = float(cfg.get("p_anchor_eff", 6.20))
        anchor_band = float(cfg.get("p_anchor_band", 4.10))
        knee_eff = float(cfg.get("p_knee_eff", 7.50))
        slope_lo = float(cfg.get("p_slope_low", 0.40))
        slope_hi = float(cfg.get("p_slope_high", 1.55))
        if eff_acoustic >= knee_eff:
            knee_band = anchor_band + slope_lo * (knee_eff - anchor_eff)
            cand_p = knee_band + slope_hi * (eff_acoustic - knee_eff)
        else:
            cand_p = anchor_band + slope_lo * (eff_acoustic - anchor_eff)

        # Continuous SpeechOcean762 completeness attenuation for severely incomplete/silent inputs
        # (leaves normal real speech with completeness >= 3.5 / 10 completely unchanged)
        raw_comp = pron_scores.get("completeness")
        if raw_comp is not None:
            comp_val = max(0.0, float(raw_comp))
            if comp_val < 3.5:
                comp_factor = max(0.0, min(1.0, comp_val / 3.5))
                cand_p = 1.0 + (cand_p - 1.0) * comp_factor

        from infer.hybrid_nlp_scorer import round_ielts_score
        clamped_p = max(1.0, min(9.0, cand_p))
        calibrated_p = round_ielts_score(clamped_p, step=0.1)
        calibrated["raw_acoustic_p"] = round(raw_acoustic, 2)
        calibrated["l2_err_ratio"] = round(err_rate, 3)
        calibrated["eff_acoustic_p"] = round(eff_acoustic, 2)
        calibrated["p_continuous"] = round(clamped_p, 3)
        calibrated["accuracy"] = calibrated_p
        calibrated["total"] = calibrated_p
        calibrated["pronunciation"] = calibrated_p
        calibrated["p"] = calibrated_p
        return calibrated

    @classmethod
    def evaluate_turn_ielts(
        cls,
        transcript: str,
        acoustic_scores: Optional[Dict[str, float]] = None,
        words_detail: Optional[List[Dict[str, Any]]] = None,
        errors: Optional[Dict[str, Any]] = None,
        duration_sec: float = 0.0,
        config: Optional[Dict[str, Any]] = None,
        teacher_prompt: Optional[str] = None,
        pause_count: int = 0,
        max_pause_sec: float = 0.0,
    ) -> Dict[str, float]:
        """
        Dynamically evaluates a single conversational turn across 4 IELTS pillars:
        - P (Pronunciation): Multi-granularity acoustic model (WavLM-Large) + normalized L2-MDD rate
        - FC (Fluency & Coherence): Psychometrically scaled acoustic fluency + WPM & hesitation (blended later with LLM coherence)
        - LR (Lexical Resource): spaCy lemmatization + wordfreq Zipf scale + NLTK lexical diversity
        - GRA (Grammar Range & Accuracy): spaCy syntactic clause analysis + LanguageTool grammar error detection
        
        Zero hardcoded scores, questions, or student names.
        All 4 individual criteria strictly rounded to 0.5 band increments.
        Turn overall is unrounded arithmetic mean rounded to 1 decimal place.
        """
        from infer.hybrid_nlp_scorer import (
            _estimate_fc_heuristic,
            analyze_gra_nlp,
            analyze_lr_nlp,
            compute_ielts_overall,
            round_ielts_score,
        )

        acoustic_scores = acoustic_scores or {}
        raw_flu = float(acoustic_scores.get("fluency", 6.8))

        clean_text = transcript.strip()
        # -------------------------------------------------------------
        # 1. PRONUNCIATION (P) - Acoustic DL + Calibrated L2-MDD Rate
        # -------------------------------------------------------------
        p_val = float(acoustic_scores.get("p_continuous", acoustic_scores.get("pronunciation", acoustic_scores.get("total", acoustic_scores.get("accuracy", 4.0)))))
        r_p = round_ielts_score(p_val)

        # -------------------------------------------------------------
        # 2. FLUENCY & COHERENCE (FC) - True-IELTS Heuristic + Acoustic Fluency & Pauses
        # -------------------------------------------------------------
        fc_acoustic = _estimate_fc_heuristic(
            clean_text,
            duration_sec=duration_sec,
            raw_flu=raw_flu,
            pause_count=int(pause_count or 0),
            max_pause_sec=float(max_pause_sec or 0.0),
        )
        r_fc = round_ielts_score(fc_acoustic)

        # -------------------------------------------------------------
        # 3. LEXICAL RESOURCE (LR) - Pure-Python True-IELTS Fallback
        # -------------------------------------------------------------
        lr_info = analyze_lr_nlp(clean_text)
        r_lr = lr_info.get("lr", 3.5)

        # -------------------------------------------------------------
        # 4. GRAMMATICAL RANGE & ACCURACY (GRA) - Pure-Python True-IELTS Fallback
        # -------------------------------------------------------------
        gra_info = analyze_gra_nlp(clean_text)
        r_gra = gra_info.get("gra", 3.8)

        # -------------------------------------------------------------
        # OVERALL SCORE (Arithmetic mean, 1 decimal)
        # -------------------------------------------------------------
        overall = compute_ielts_overall(r_p, r_fc, r_lr, r_gra)

        return {
            "score_fluency_coherence": r_fc,
            "score_lexical": r_lr,
            "score_grammar": r_gra,
            "score_pronunciation": r_p,
            "score_total": overall,
            "overall": overall,
            "accuracy": r_p,
            "fluency": r_fc,
            "fc_acoustic": round(fc_acoustic, 2),
            "prosodic": r_p,
            "total": overall,
            "context": r_fc,
            "lexical": r_lr,
            "grammar": r_gra,
            "fc": r_fc,
            "lr": r_lr,
            "gra": r_gra,
            "p": r_p,
        }

    def assess_track(
        self,
        audio: Union[str, Path],
        transcript: str,
        *,
        feedback: Optional[bool] = None,
        lang: Optional[str] = None,
        feedback_mode: str = "auto",
        truncate: bool = False,
        apply_preprocess: bool = True,
        duration_sec: float = 0.0,
        pause_count: int = 0,
        max_pause_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Score a single track using both models and generate transformer feedback."""
        fb = self.enable_feedback if feedback is None else feedback

        # ── Run pronunciation model (SpeechOcean762) ──
        if self._low_vram and str(self.pronunciation.device) == "cpu":
            self.ensure_stage("pronunciation")
        try:
            pron_result = self.pronunciation.predict(
                str(audio), transcript, fb, lang,
                feedback_mode=feedback_mode, truncate=truncate,
                apply_preprocess=apply_preprocess,
            )
        except torch.cuda.OutOfMemoryError:
            self.ensure_stage("pronunciation")
            pron_result = self.pronunciation.predict(
                str(audio), transcript, fb, lang,
                feedback_mode=feedback_mode, truncate=truncate,
                apply_preprocess=apply_preprocess,
            )

        pron_scores = pron_result["scores"]
        pron_errors = pron_result["errors"]

        # ── Run L2-MDD model for full-phoneme scanning & ASHA error diagnosis ──
        # L2-MDD is the EXCLUSIVE authority for phoneme error detection and word error marking.
        final_errors = {"phonemes": [], "words": []}
        words_detail = []
        l2_err_ratio: Optional[float] = None
        if self.l2_mdd is not None:
            try:
                if self._low_vram and str(self.l2_mdd.device) == "cpu":
                    if self._cuda_target and self._free_vram_mb() >= 950.0:
                        self.l2_mdd.to(self._cuda_target)
                    else:
                        self.ensure_stage("l2_mdd")
                try:
                    l2_result = self.l2_mdd.predict(
                        str(audio), transcript, False, lang,
                        feedback_mode=feedback_mode, truncate=truncate,
                        apply_preprocess=apply_preprocess,
                    )
                except torch.cuda.OutOfMemoryError:
                    self.ensure_stage("l2_mdd")
                    l2_result = self.l2_mdd.predict(
                        str(audio), transcript, False, lang,
                        feedback_mode=feedback_mode, truncate=truncate,
                        apply_preprocess=apply_preprocess,
                    )
                scan_res = l2_result.get("scan_result") or {}
                if "suspicious_ratio" in scan_res:
                    l2_err_ratio = float(scan_res["suspicious_ratio"])
                l2_errors = l2_result.get("errors", {})
                # Hybrid error detection:
                # 1. Use L2-MDD if it detected phonological errors (contains rich ASHA diagnostic tips)
                # 2. If L2-MDD detected 0 errors but SpeechOcean detected acoustic errors, use SpeechOcean
                l2_phones = l2_errors.get("phonemes") or []
                so_phones = (pron_errors or {}).get("phonemes") or []
                if l2_phones:
                    final_errors = l2_errors
                    words_detail = l2_result.get("words_detail") or []
                elif so_phones:
                    final_errors = pron_errors
                    words_detail = pron_result.get("words_detail") or []
                else:
                    final_errors = {"phonemes": [], "words": []}
                    words_detail = l2_result.get("words_detail") or pron_result.get("words_detail") or []
            except Exception as e:
                print(f"  [WARN] L2-MDD phoneme scan failed: {e}")
                words_detail = pron_result.get("words_detail") or []
                final_errors = pron_errors or {"phonemes": [], "words": []}
        else:
            # Fallback only if L2-MDD model checkpoint is unavailable
            final_errors = pron_errors or {"phonemes": [], "words": []}
            words_detail = pron_result.get("words_detail") or []

        # ── Hiệu chuẩn & Phân hóa điểm số dựa trên lỗi âm vị thực tế từ L2-MDD ──
        final_scores = self.calibrate_scores_with_phonemes(
            pron_scores, words_detail, config=self.config.get("scorer"), l2_err_ratio=l2_err_ratio
        )

        # ── Cân chỉnh chuẩn bộ 4 điểm FC, LR, GRA, P cho từng câu ──
        ielts_turn = self.evaluate_turn_ielts(
            transcript=transcript,
            acoustic_scores=final_scores,
            words_detail=words_detail,
            errors=final_errors,
            duration_sec=duration_sec,
            config=self.config.get("scorer"),
            pause_count=int(pause_count or 0),
            max_pause_sec=float(max_pause_sec or 0.0),
        )
        final_scores.update({
            "score_pronunciation": ielts_turn["score_pronunciation"],
            "score_fluency_coherence": ielts_turn["score_fluency_coherence"],
            "score_lexical": ielts_turn["score_lexical"],
            "score_grammar": ielts_turn["score_grammar"],
            "score_total": ielts_turn["score_total"],
            "overall": ielts_turn["overall"],
            "context": ielts_turn["score_fluency_coherence"],
            "lexical": ielts_turn["score_lexical"],
            "grammar": ielts_turn["score_grammar"],
            "fc_acoustic": ielts_turn.get("fc_acoustic", ielts_turn["fc"]),
            "p": ielts_turn["p"],
            "fc": ielts_turn["fc"],
            "lr": ielts_turn["lr"],
            "gra": ielts_turn["gra"],
        })

        return {
            "audio": str(audio),
            "transcript": transcript,
            "scores": final_scores,
            "errors": final_errors,
            "words_detail": words_detail,
        }

    def _get_default_whisper_prompt(self, *, is_student: bool) -> Optional[str]:
        """Generic, topic-neutral Whisper initial_prompt (env override > yaml), never speaker/word biased."""
        env_key = "SPEAKAI_WHISPER_INITIAL_PROMPT" if is_student else "SPEAKAI_WHISPER_TEACHER_PROMPT"
        cfg_key = "initial_prompt" if is_student else "teacher_initial_prompt"
        raw = os.getenv(env_key)
        if raw is None:
            raw = (self._asr_cfg or {}).get(cfg_key)
        raw = " ".join(str(raw or "").split())
        return raw or None

    def _transcribe_speaker_segments(
        self,
        *,
        output_dir: Path,
        speaker: str,
        source_audio: Union[str, Path],
        diarize_segments: list,
        use_asr: bool = True,
        role: Optional[str] = None,
        teacher_sentences: Optional[List[Dict[str, Any]]] = None,
        student_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Clip diarized segments -> Whisper ASR -> conversational turn merging."""
        t_role_start = time.perf_counter()
        role = role or speaker
        segments = self._collect_speaker_segments(
            output_dir,
            speaker,
            source_audio=source_audio,
            diarize_segments=diarize_segments,
        )
        t_clip = time.perf_counter() - t_role_start

        if not segments:
            print(f"[{role}] Không tách được lượt nói nào từ audio", flush=True)
            return {
                "candidates": [],
                "segment_count": 0,
                "t_clip": t_clip,
                "t_asr": 0.0,
                "t_merge": 0.0,
                "message": f"{role}: không tách được lượt nói nào từ audio",
            }

        if not use_asr:
            return {
                "candidates": [],
                "segment_count": len(segments),
                "t_clip": t_clip,
                "t_asr": 0.0,
                "t_merge": 0.0,
                "message": f"{role}: ASR bị tắt",
            }

        self.ensure_stage("asr")
        t_asr_start = time.perf_counter()
        candidates: List[Dict[str, Any]] = []
        asr_errors = 0
        vad_skips = 0
        is_student = str(role).lower() == "student"
        seg_beam = None
        seg_temp = None
        if not is_student:
            seg_beam = int((self._asr_cfg or {}).get("teacher_beam_size", 2))
            seg_temp = (0.0,)
        default_prompt = self._get_default_whisper_prompt(is_student=is_student)
        use_ctx_prompt = bool((self._asr_cfg or {}).get("use_teacher_context_prompt", False))

        for seg in segments:
            s_prompt = default_prompt
            if use_ctx_prompt and teacher_sentences and is_student:
                s_prompt = _resolve_preceding_question_prompt(
                    teacher_sentences,
                    float(seg.get("start_sec", 0.0)),
                    student_name=student_name,
                ) or default_prompt

            try:
                meta = transcribe_audio_with_meta(
                    seg["path"],
                    asr_config=self._asr_cfg,
                    prompt=s_prompt,
                    beam_size=seg_beam,
                    temperature=seg_temp,
                    word_timestamps=False,
                )
                clean_tr = meta.get("text", "").strip()
                raw_tr = meta.get("raw_text", "").strip()
                alt_tr = meta.get("alt_text", "").strip()
                detected_lang = meta.get("language", "en")
                is_vi_from_asr = bool(meta.get("is_vietnamese", False))
            except ValueError as ve:
                vad_skips += 1
                if vad_skips == 1 and "tiếng người" not in str(ve).lower() and "rỗng" not in str(ve).lower():
                    print(f"[{role}] [ASR VAD/Value] turn {seg.get('index')}: {ve}", flush=True)
                continue
            except Exception as asr_err:
                asr_errors += 1
                if asr_errors <= 3:
                    print(
                        f"[{role}] [ASR ERROR] turn {seg.get('index')} ({seg.get('path')}): {type(asr_err).__name__}: {asr_err}",
                        flush=True,
                    )
                if asr_errors == 1:
                    traceback.print_exc()
                continue

            if not clean_tr and not raw_tr:
                continue

            display_tr = raw_tr if is_vi_from_asr else clean_tr
            is_vi = is_vi_from_asr
            if self._lang_id_cfg.get("enabled", False) and not is_vi:
                is_vi, _ = is_vietnamese_segment(
                    seg["path"],
                    raw_tr or clean_tr,
                    device=self.asr_device,
                    cfg=self._lang_id_cfg,
                    whisper_lang=detected_lang,
                )

            candidates.append({
                "index": seg["index"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "duration_sec": seg.get("duration_sec", 0.0),
                "audio": str(seg["path"]),
                "raw_transcript": display_tr,
                "transcript": display_tr,
                "alt_transcript": "" if is_vi else alt_tr,
                "is_vietnamese": is_vi,
                "language": "vi" if is_vi else detected_lang,
                "pause_count": int(meta.get("pause_count", 0) or 0),
                "max_pause_sec": float(meta.get("max_pause_sec", 0.0) or 0.0),
                "total_pause_sec": float(meta.get("total_pause_sec", 0.0) or 0.0),
                "speech_wpm": float(meta.get("speech_wpm", 0.0) or 0.0),
                "pause_annotated": str(meta.get("pause_annotated") or ""),
            })

        t_asr = time.perf_counter() - t_asr_start

        if not candidates:
            print(
                f"[{role}] Không có lượt nói hợp lệ sau ASR ({len(segments)} turn | asr_errors={asr_errors}, vad_skips={vad_skips})",
                flush=True,
            )
            return {
                "candidates": [],
                "segment_count": len(segments),
                "t_clip": t_clip,
                "t_asr": t_asr,
                "t_merge": 0.0,
                "message": f"{role}: không có câu nói tiếng Anh hợp lệ sau nhận diện",
            }

        # ── Step 2: Conversational Turn Merging ──
        t_merge_start = time.perf_counter()
        if is_student and len(candidates) >= 2:
            from data.audio_preprocess import load_waveform, save_audio_file, PreprocessConfig

            question_cues = {"what", "who", "how", "why", "where", "when", "which", "spell", "tell"}

            def _has_intervening_teacher(start_t: float, end_t: float, max_cue: float = 0.3) -> bool:
                if teacher_sentences:
                    for t in teacher_sentences:
                        t_s = float(t.get("start_sec", 0.0))
                        t_e = float(t.get("end_sec", 0.0))
                        overlap = min(end_t, t_e) - max(start_t, t_s)
                        if overlap > max_cue:
                            if overlap <= 1.15 and _is_pure_backchannel(t.get("transcript", "")):
                                continue
                            return True
                    return False
                return _has_intervening_other_speaker_turn(
                    start_t, end_t, diarize_segments, target_speaker=role, max_cue_duration=max_cue
                )

            def _intervening_is_new_question(end_t: float, start_t: float) -> bool:
                if not teacher_sentences:
                    return False
                between = [
                    t for t in teacher_sentences
                    if float(t.get("start_sec", 0.0)) >= end_t - 0.15
                    and float(t.get("end_sec", 0.0)) <= start_t + 0.15
                ]
                for bt in between:
                    btxt = (bt.get("transcript") or "").strip()
                    bws = [w.lower() for w in re.sub(r"[^\w\s']", " ", btxt).split() if w.strip()]
                    if "?" in btxt or any(w in question_cues for w in bws) or len(bws) >= 4:
                        return True
                return False

            def _has_intervening_non_backchannel_teacher(start_t: float, end_t: float) -> bool:
                if not teacher_sentences:
                    return False
                for t in teacher_sentences:
                    t_s = float(t.get("start_sec", 0.0))
                    t_e = float(t.get("end_sec", 0.0))
                    overlap = min(end_t, t_e) - max(start_t, t_s)
                    if overlap > 0.1 and not _is_pure_backchannel(t.get("transcript", "")):
                        return True
                return False

            p_cfg = PreprocessConfig.from_dict(self.config.get("audio_preprocess"))
            p_cfg.denoise = False
            sr = p_cfg.sample_rate

            merged_candidates: List[Dict[str, Any]] = []
            i = 0
            while i < len(candidates):
                curr = candidates[i]
                while i + 1 < len(candidates):
                    nxt = candidates[i + 1]
                    gap = float(nxt["start_sec"]) - float(curr["end_sec"])

                    curr_txt = (curr.get("transcript") or "").strip()
                    nxt_txt = (nxt.get("transcript") or "").strip()
                    other_spoke_full_turn = _has_intervening_teacher(curr["end_sec"], nxt["start_sec"], max_cue=0.12)
                    intervening_non_bc = _has_intervening_non_backchannel_teacher(curr["end_sec"], nxt["start_sec"])

                    if curr_txt.rstrip().endswith("?"):
                        break

                    both_independent_clauses = (
                        _has_finite_verb(curr_txt)
                        and not _is_incomplete_turn(curr_txt)
                        and _has_finite_verb(nxt_txt)
                        and not _is_dependent_fragment(nxt_txt)
                    )

                    # Case A: Acoustic continuity (short pause <= 2.5s, no intervening teacher turn, not two independent clauses separated > 0.6s)
                    acoustic_merge = (
                        (0 <= gap <= 2.5)
                        and not other_spoke_full_turn
                        and not (
                            intervening_non_bc
                            and len(nxt_txt.split()) >= 4
                            and not _is_incomplete_turn(curr_txt)
                            and not _is_dependent_fragment(nxt_txt)
                        )
                        and not (both_independent_clauses and gap > 0.6)
                    )

                    # Case B: Syntactic incompleteness across a brief teacher scaffolding cue
                    syntactic_merge = (
                        (0 <= gap <= 3.0)
                        and not _intervening_is_new_question(curr["end_sec"], nxt["start_sec"])
                        and (_is_incomplete_turn(curr_txt) or _is_dependent_fragment(nxt_txt))
                    )

                    if not (acoustic_merge or syntactic_merge):
                        break

                    try:
                        s_time = curr["start_sec"]
                        e_time = nxt["end_sec"]
                        comb_path = output_dir / f"student_turn_merged_{curr['index']:03d}_{nxt['index']:03d}.wav"

                        c_wav = load_waveform(curr["audio"], p_cfg, apply_preprocess=False)
                        n_wav = load_waveform(nxt["audio"], p_cfg, apply_preprocess=False)
                        if c_wav.dim() == 1:
                            c_wav = c_wav.unsqueeze(0)
                        if n_wav.dim() == 1:
                            n_wav = n_wav.unsqueeze(0)

                        silence = torch.zeros((1, int(0.15 * sr)), dtype=c_wav.dtype)
                        stitched = torch.cat([c_wav, silence, n_wav], dim=1)
                        save_audio_file(comb_path, stitched, sr)

                        merge_context = (
                            _resolve_preceding_question_prompt(teacher_sentences, float(s_time)) or default_prompt
                            if use_ctx_prompt
                            else default_prompt
                        )

                        meta = transcribe_audio_with_meta(comb_path, asr_config=self._asr_cfg, prompt=merge_context)
                        m_clean = meta.get("text", "").strip()
                        m_raw = meta.get("raw_text", "").strip()
                        m_alt = meta.get("alt_text", "").strip()
                        m_lang = meta.get("language", "en")
                        m_is_vi = bool(meta.get("is_vietnamese", False))
                        m_disp = m_raw if m_is_vi else m_clean

                        curr = {
                            "index": curr["index"],
                            "start_sec": s_time,
                            "end_sec": e_time,
                            "duration_sec": round(stitched.shape[1] / sr, 3),
                            "audio": str(comb_path),
                            "raw_transcript": m_disp,
                            "transcript": m_disp,
                            "alt_transcript": "" if m_is_vi else m_alt,
                            "is_vietnamese": m_is_vi,
                            "language": "vi" if m_is_vi else m_lang,
                        }
                        i += 1
                    except Exception as me:
                        print(f"[{role}] Turn merge notice: {me}", flush=True)
                        break

                merged_candidates.append(curr)
                i += 1
            candidates = merged_candidates

        t_merge = time.perf_counter() - t_merge_start
        return {
            "candidates": candidates,
            "segment_count": len(segments),
            "t_clip": t_clip,
            "t_asr": t_asr,
            "t_merge": t_merge,
            "message": None,
        }

    def _apply_conversation_asr_correction(
        self,
        teacher_candidates: List[Dict[str, Any]],
        student_candidates: List[Dict[str, Any]],
        *,
        student_name: Optional[str] = None,
    ) -> float:
        """Run unified Teacher+Student ASR post-editing."""
        t_start = time.perf_counter()
        asr_corr_cfg = self.config.get("asr_correction") or {}
        if not student_candidates or not asr_corr_cfg.get("enabled", True):
            return 0.0

        try:
            corrector = AsrErrorCorrector(enable_llm=True)
            if teacher_candidates:
                timeline_entries: List[Dict[str, Any]] = []
                for idx_t, t_sent in enumerate(teacher_candidates):
                    t_txt = (t_sent.get("transcript") or "").strip()
                    if t_txt:
                        timeline_entries.append({
                            "kind": "teacher",
                            "orig_idx": idx_t,
                            "start_sec": float(t_sent.get("start_sec", 0.0)),
                            "role": "teacher",
                            "raw_transcript": t_txt,
                            "transcript": t_txt,
                        })
                for idx_s, cand in enumerate(student_candidates):
                    s_txt = (cand.get("transcript") or "").strip()
                    if s_txt:
                        timeline_entries.append({
                            "kind": "student",
                            "orig_idx": idx_s,
                            "start_sec": float(cand.get("start_sec", 0.0)),
                            "role": "student",
                            "raw_transcript": s_txt,
                            "transcript": s_txt,
                            "alt_transcript": (cand.get("alt_transcript") or "").strip(),
                        })
                timeline_entries.sort(
                    key=lambda x: (x["start_sec"], 0 if x["kind"] == "teacher" else 1)
                )
                for pos, entry in enumerate(timeline_entries, start=1):
                    entry["turn_id"] = pos
                corrected_timeline = corrector.correct_turns(timeline_entries, student_name=student_name)
                for item in corrected_timeline:
                    new_tr = (item.get("transcript") or "").strip()
                    if not new_tr:
                        continue
                    if item.get("kind") == "teacher":
                        t_sent = teacher_candidates[item["orig_idx"]]
                        if new_tr != (t_sent.get("transcript") or "").strip():
                            t_sent["transcript"] = new_tr
                            t_sent["words_detail"] = [
                                {"word": w, "status": "neutral"}
                                for w in new_tr.split()
                                if w.strip()
                            ]
                    elif item.get("kind") == "student":
                        student_candidates[item["orig_idx"]]["transcript"] = new_tr
            else:
                asr_inputs = [
                    {
                        "turn_id": idx,
                        "raw_transcript": cand.get("transcript", ""),
                        "transcript": cand.get("transcript", ""),
                        "alt_transcript": (cand.get("alt_transcript") or "").strip(),
                    }
                    for idx, cand in enumerate(student_candidates, start=1)
                ]
                corrected = corrector.correct_turns(asr_inputs, student_name=student_name)
                for cand, corr in zip(student_candidates, corrected):
                    new_tr = (corr.get("transcript") or "").strip()
                    if new_tr:
                        cand["transcript"] = new_tr
        except Exception as asr_corr_err:
            print(f"[AsrErrorCorrector] notice: {asr_corr_err}", flush=True)
        return time.perf_counter() - t_start

    def _score_speaker_candidates(
        self,
        *,
        candidates: List[Dict[str, Any]],
        role: str,
        score: bool = True,
        lang: Optional[str] = None,
        teacher_sentences: Optional[List[Dict[str, Any]]] = None,
        empty_message: Optional[str] = None,
        t_clip: float = 0.0,
        t_asr: float = 0.0,
        t_merge: float = 0.0,
        t_asr_corr: float = 0.0,
    ) -> Dict[str, Any]:
        """Score transcribed speaker candidates with WavLM + L2-MDD + Hybrid NLP/LLM."""
        t_score_start = time.perf_counter()
        if not candidates:
            return {
                "role": role,
                "scored": score,
                "sentences": [],
                "sentence_count": 0,
                "transcript": "",
                "scores": {},
                "message": empty_message or f"{role}: không có câu nói tiếng Anh hợp lệ sau nhận diện",
            }

        is_student = str(role).lower() == "student"
        if is_student:
            _attach_teacher_prompts(candidates, teacher_sentences)

        elig_cfg = self.config.get("eligibility") or {}
        llm_future = None
        llm_pool = None
        use_grouped_llm = bool(score and role == "student" and teacher_sentences is not None)
        if score and candidates:
            nlp_timeout = int((self.config.get("nlp_scoring") or {}).get("llm_timeout_sec", 60))
            if use_grouped_llm:
                student_timeline_items: List[Dict[str, Any]] = []
                any_eligible = False
                for cand in candidates:
                    tr = cand.get("transcript", "").strip()
                    is_vi_skip = bool(self._lang_id_cfg.get("enabled", False) and cand.get("is_vietnamese", False))
                    ok_el = False
                    if not is_vi_skip and tr:
                        ok_el, _ = check_scoring_eligibility(tr, cand.get("duration_sec", 0.0), config=elig_cfg)
                    if ok_el:
                        any_eligible = True
                    student_timeline_items.append({
                        **cand,
                        "eligible": bool(ok_el),
                    })
                if any_eligible:
                    try:
                        from infer.hybrid_nlp_scorer import (
                            build_dialogue_timeline,
                            call_grouped_dialogue_assessment,
                        )
                        dialogue_timeline = build_dialogue_timeline(teacher_sentences or [], student_timeline_items)
                        llm_pool = ThreadPoolExecutor(max_workers=1)
                        llm_future = llm_pool.submit(
                            call_grouped_dialogue_assessment, dialogue_timeline, timeout=nlp_timeout
                        )
                    except Exception as llm_spawn_err:
                        print(f"[{role}] Parallel grouped LLM spawn notice: {llm_spawn_err}", flush=True)
            else:
                eligible_for_llm: List[Dict[str, Any]] = []
                for cand in candidates:
                    tr = cand.get("transcript", "").strip()
                    if self._lang_id_cfg.get("enabled", False) and cand.get("is_vietnamese", False):
                        continue
                    ok_el, _ = check_scoring_eligibility(tr, cand.get("duration_sec", 0.0), config=elig_cfg)
                    if ok_el and tr:
                        eligible_for_llm.append({
                            "index": cand["index"],
                            "transcript": tr,
                            "teacher_prompt": cand.get("teacher_prompt"),
                            "pause_count": int(cand.get("pause_count", 0) or 0),
                            "max_pause_sec": float(cand.get("max_pause_sec", 0.0) or 0.0),
                            "speech_wpm": float(cand.get("speech_wpm", 0.0) or 0.0),
                            "pause_annotated": str(cand.get("pause_annotated") or ""),
                            "scored": True,
                        })
                if eligible_for_llm:
                    try:
                        from infer.hybrid_nlp_scorer import call_single_llm_assessment
                        llm_pool = ThreadPoolExecutor(max_workers=1)
                        llm_future = llm_pool.submit(call_single_llm_assessment, eligible_for_llm, timeout=nlp_timeout)
                    except Exception as llm_spawn_err:
                        print(f"[{role}] Parallel LLM spawn notice: {llm_spawn_err}", flush=True)

        if score:
            self.ensure_stage("score")
        t_gpu_start = time.perf_counter()
        sentences: List[Dict[str, Any]] = []
        for cand in candidates:
            seg_info = {
                "index": cand["index"],
                "start_sec": cand["start_sec"],
                "end_sec": cand["end_sec"],
                "duration_sec": cand["duration_sec"],
                "path": cand["audio"],
            }
            tr = cand.get("transcript", "").strip()
            t_prompt = cand.get("teacher_prompt")
            cand_was_edited = bool(cand.get("was_edited", False))
            cand_asr_before = str(cand.get("asr_before") or "").strip() or None

            if self._lang_id_cfg.get("enabled", False) and cand.get("is_vietnamese", False):
                u = _make_unscored_turn(
                    seg_info, tr, role=role, is_vietnamese=True, language="vi", eligibility_reason="vietnamese_speech",
                    asr_before=cand_asr_before, was_edited=cand_was_edited,
                )
                if t_prompt:
                    u["teacher_prompt"] = t_prompt
                sentences.append(u)
                continue

            if not score:
                u = _make_unscored_turn(
                    seg_info, tr, role=role, eligibility_reason="role_unscored",
                    asr_before=cand_asr_before, was_edited=cand_was_edited,
                )
                if t_prompt:
                    u["teacher_prompt"] = t_prompt
                sentences.append(u)
                continue

            is_eligible, elig_reason = check_scoring_eligibility(tr, cand.get("duration_sec", 0.0), config=elig_cfg)
            if not is_eligible:
                u = _make_unscored_turn(
                    seg_info, tr, role=role, eligibility_reason=elig_reason,
                    asr_before=cand_asr_before, was_edited=cand_was_edited,
                )
                if t_prompt:
                    u["teacher_prompt"] = t_prompt
                sentences.append(u)
                continue

            try:
                track = self.assess_track(
                    cand["audio"], tr, feedback=False, lang=lang,
                    feedback_mode="local", truncate=False, apply_preprocess=False,
                    duration_sec=cand.get("duration_sec", 0.0),
                    pause_count=int(cand.get("pause_count", 0) or 0),
                    max_pause_sec=float(cand.get("max_pause_sec", 0.0) or 0.0),
                )
                turn_obj: Dict[str, Any] = {
                    "index": cand["index"],
                    "start_sec": cand["start_sec"],
                    "end_sec": cand["end_sec"],
                    "duration_sec": cand["duration_sec"],
                    "audio": cand["audio"],
                    "role": role,
                    "scored": True,
                    "is_vietnamese": False,
                    "language": "en",
                    "eligibility_reason": "scored",
                    "pause_count": int(cand.get("pause_count", 0) or 0),
                    "max_pause_sec": float(cand.get("max_pause_sec", 0.0) or 0.0),
                    "total_pause_sec": float(cand.get("total_pause_sec", 0.0) or 0.0),
                    "speech_wpm": float(cand.get("speech_wpm", 0.0) or 0.0),
                    "pause_annotated": str(cand.get("pause_annotated") or ""),
                    **track,
                }
                if cand_was_edited:
                    turn_obj["was_edited"] = True
                    if cand_asr_before:
                        turn_obj["asr_before"] = cand_asr_before
                if t_prompt:
                    turn_obj["teacher_prompt"] = t_prompt
                sentences.append(turn_obj)
            except Exception as assess_err:
                print(f"[{role}] assess_track notice for turn {cand['index']} ('{tr[:40]}'): {assess_err}.")
                u = _make_unscored_turn(
                    seg_info, tr, role=role, eligibility_reason=f"assess_error: {str(assess_err)[:40]}",
                    asr_before=cand_asr_before, was_edited=cand_was_edited,
                )
                if t_prompt:
                    u["teacher_prompt"] = t_prompt
                sentences.append(u)
        t_gpu = time.perf_counter() - t_gpu_start

        t_nlp_start = time.perf_counter()
        precomputed_llm = None
        if llm_future is not None:
            try:
                precomputed_llm = llm_future.result()
            except Exception as llm_res_err:
                print(f"[{role}] Parallel LLM result notice: {llm_res_err}", flush=True)
            finally:
                if llm_pool is not None:
                    llm_pool.shutdown(wait=False)

        qa_groups: List[Dict[str, Any]] = []
        if score and sentences:
            try:
                if use_grouped_llm:
                    from infer.hybrid_nlp_scorer import evaluate_grouped_conversation_linguistics
                    sentences, qa_groups = evaluate_grouped_conversation_linguistics(
                        sentences,
                        teacher_sentences or [],
                        precomputed_grouped_llm=precomputed_llm,
                    )
                else:
                    from infer.hybrid_nlp_scorer import evaluate_conversation_linguistics
                    sentences = evaluate_conversation_linguistics(
                        sentences, precomputed_llm_results=precomputed_llm
                    )
            except Exception as he:
                print(f"[{role}] Hybrid NLP/LLM scoring notice: {he}", flush=True)
        t_nlp = time.perf_counter() - t_nlp_start
        t_role_total = t_clip + t_asr + t_merge + t_asr_corr + (time.perf_counter() - t_score_start)
        print(
            f"[Perf][{role}] Clip={t_clip:.2f}s | ASR={t_asr:.2f}s | Merge={t_merge:.2f}s | "
            f"ASR-Corr={t_asr_corr:.2f}s | WavLM+L2MDD={t_gpu:.2f}s | LLM+NLP-Wait={t_nlp:.2f}s | Total={t_role_total:.2f}s",
            flush=True,
        )

        summary = _build_summary(sentences, qa_groups=qa_groups or None)
        out_speaker: Dict[str, Any] = {
            "role": role,
            "scored": score,
            "sentences": sentences,
            **summary,
        }
        if qa_groups:
            out_speaker["qa_groups"] = qa_groups
        return out_speaker

    def _assess_speaker_sentences(
        self,
        *,
        output_dir: Path,
        speaker: str,
        source_audio: Union[str, Path],
        diarize_segments: list,
        use_asr: bool = True,
        feedback: Optional[bool] = None,
        lang: Optional[str] = None,
        score: bool = True,
        role: Optional[str] = None,
        teacher_sentences: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        role = role or speaker
        prep = self._transcribe_speaker_segments(
            output_dir=output_dir,
            speaker=speaker,
            source_audio=source_audio,
            diarize_segments=diarize_segments,
            use_asr=use_asr,
            role=role,
            teacher_sentences=teacher_sentences,
        )
        candidates = prep["candidates"]
        if not candidates:
            return self._score_speaker_candidates(
                candidates=[],
                role=role,
                score=score,
                lang=lang,
                teacher_sentences=teacher_sentences,
                empty_message=prep.get("message"),
            )
        t_asr_corr = 0.0
        if str(role).lower() == "student":
            t_asr_corr = self._apply_conversation_asr_correction(
                teacher_sentences or [],
                candidates,
            )
        return self._score_speaker_candidates(
            candidates=candidates,
            role=role,
            score=score,
            lang=lang,
            teacher_sentences=teacher_sentences,
            t_clip=prep["t_clip"],
            t_asr=prep["t_asr"],
            t_merge=prep["t_merge"],
            t_asr_corr=t_asr_corr,
        )

    def prepare_conversation_transcript(
        self,
        audio: Union[str, Path],
        *,
        diarize_output_dir: Optional[Union[str, Path]] = None,
        use_asr: bool = True,
        teacher_voice: Optional[Union[str, Path]] = None,
        teacher_embedding: Optional[Any] = None,
        student_embedding: Optional[Any] = None,
        score_teacher: bool = False,
        student_name: Optional[str] = None,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Stage 1: Diarize -> clip turns -> Whisper ASR -> Merge -> LLM post-editing."""
        audio = Path(audio)
        base_dir = Path(diarize_output_dir or audio.parent / f"{audio.stem}_split")

        if progress_callback:
            progress_callback("Đang tách người nói (Teacher / Student)...")
        t_diar_start = time.perf_counter()
        split = self._diarize_two_speakers(
            audio,
            base_dir,
            teacher_reference_path=teacher_voice,
            teacher_embedding=teacher_embedding,
            student_embedding=student_embedding,
        )
        t_diar = time.perf_counter() - t_diar_start

        has_refs = (
            teacher_voice is not None
            or teacher_embedding is not None
            or student_embedding is not None
            or split.get("teacher_segments") is not None
            or split.get("student_segments") is not None
        )
        if not has_refs:
            return {
                "mode": "diarize",
                "has_refs": False,
                "split": split,
                "base_dir": str(base_dir),
                "split_dir": str(base_dir),
                "duration_sec": split["duration_sec"],
                "score_teacher": score_teacher,
                "review_turns": [],
                "t_diar": t_diar,
            }

        teacher_dir = base_dir / "teacher_sentences"
        student_dir = base_dir / "student_sentences"
        teacher_segs = split.get("teacher_segments") or []
        student_segs = split.get("student_segments") or []
        all_segs = split.get("segments") or []

        if progress_callback:
            progress_callback("Đang nhận diện giọng nói Giáo viên (Whisper Large-v3-Turbo)...")
        teacher_prep = self._transcribe_speaker_segments(
            output_dir=teacher_dir,
            speaker="Teacher",
            source_audio=audio,
            diarize_segments=all_segs if all_segs else teacher_segs,
            use_asr=use_asr,
            role="teacher",
        )
        teacher_cands = teacher_prep["candidates"]

        if progress_callback:
            progress_callback("Đang nhận diện giọng nói Học viên & ghép lượt hội thoại...")
        student_prep = self._transcribe_speaker_segments(
            output_dir=student_dir,
            speaker="Student",
            source_audio=audio,
            diarize_segments=all_segs if all_segs else student_segs,
            use_asr=use_asr,
            role="student",
            teacher_sentences=teacher_cands,
            student_name=student_name,
        )
        student_cands = student_prep["candidates"]

        if progress_callback:
            progress_callback("Đang hiệu đính transcript với ngữ cảnh hội thoại...")
        t_asr_corr = self._apply_conversation_asr_correction(
            teacher_cands, student_cands, student_name=student_name
        )

        _attach_teacher_prompts(student_cands, teacher_cands)

        review_turns: List[Dict[str, Any]] = []
        for cand in teacher_cands:
            review_turns.append({
                "role": "teacher",
                "index": int(cand.get("index", 0)),
                "start_sec": float(cand.get("start_sec", 0.0)),
                "end_sec": float(cand.get("end_sec", 0.0)),
                "duration_sec": float(cand.get("duration_sec", 0.0)),
                "audio": cand.get("audio"),
                "raw_transcript": str(cand.get("raw_transcript") or cand.get("transcript") or ""),
                "transcript": str(cand.get("transcript") or ""),
                "teacher_prompt": None,
                "is_vietnamese": bool(cand.get("is_vietnamese", False)),
                "language": str(cand.get("language") or "en"),
                "pause_count": int(cand.get("pause_count", 0) or 0),
                "max_pause_sec": float(cand.get("max_pause_sec", 0.0) or 0.0),
                "total_pause_sec": float(cand.get("total_pause_sec", 0.0) or 0.0),
                "speech_wpm": float(cand.get("speech_wpm", 0.0) or 0.0),
                "pause_annotated": str(cand.get("pause_annotated") or ""),
            })
        for cand in student_cands:
            review_turns.append({
                "role": "student",
                "index": int(cand.get("index", 0)),
                "start_sec": float(cand.get("start_sec", 0.0)),
                "end_sec": float(cand.get("end_sec", 0.0)),
                "duration_sec": float(cand.get("duration_sec", 0.0)),
                "audio": cand.get("audio"),
                "raw_transcript": str(cand.get("raw_transcript") or cand.get("transcript") or ""),
                "transcript": str(cand.get("transcript") or ""),
                "teacher_prompt": cand.get("teacher_prompt"),
                "is_vietnamese": bool(cand.get("is_vietnamese", False)),
                "language": str(cand.get("language") or "en"),
                "pause_count": int(cand.get("pause_count", 0) or 0),
                "max_pause_sec": float(cand.get("max_pause_sec", 0.0) or 0.0),
                "total_pause_sec": float(cand.get("total_pause_sec", 0.0) or 0.0),
                "speech_wpm": float(cand.get("speech_wpm", 0.0) or 0.0),
                "pause_annotated": str(cand.get("pause_annotated") or ""),
            })

        review_turns.sort(key=lambda x: (float(x["start_sec"]), 0 if x["role"] == "teacher" else 1))
        for pos, item in enumerate(review_turns, start=1):
            item["turn_id"] = pos

        return {
            "mode": "teacher_student",
            "has_refs": True,
            "duration_sec": split["duration_sec"],
            "split_dir": str(base_dir),
            "score_teacher": bool(score_teacher),
            "review_turns": review_turns,
            "t_diar": t_diar,
            "t_asr_corr": t_asr_corr,
            "teacher_prep": {
                "t_clip": teacher_prep["t_clip"],
                "t_asr": teacher_prep["t_asr"],
                "t_merge": teacher_prep["t_merge"],
                "message": teacher_prep.get("message"),
            },
            "student_prep": {
                "t_clip": student_prep["t_clip"],
                "t_asr": student_prep["t_asr"],
                "t_merge": student_prep["t_merge"],
                "message": student_prep.get("message"),
            },
        }

    def score_confirmed_conversation(
        self,
        prepared: Dict[str, Any],
        confirmed_turns: List[Dict[str, Any]],
        *,
        score_teacher: Optional[bool] = None,
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage 2: Score human-confirmed/edited dialogue turns (WavLM + L2-MDD + Hybrid NLP/LLM)."""
        t_stage2_start = time.perf_counter()
        use_score_teacher = bool(prepared.get("score_teacher", False)) if score_teacher is None else bool(score_teacher)

        orig_by_id = {
            int(t["turn_id"]): t
            for t in (prepared.get("review_turns") or [])
            if "turn_id" in t
        }

        teacher_candidates: List[Dict[str, Any]] = []
        student_candidates: List[Dict[str, Any]] = []

        for c_item in confirmed_turns:
            if c_item.get("deleted"):
                continue
            tid = c_item.get("turn_id")
            orig = orig_by_id.get(int(tid)) if tid is not None else None
            if orig is None:
                continue
            txt = " ".join(str(c_item.get("transcript") or "").strip().split())
            if not txt:
                continue

            role_raw = str(c_item.get("role") or orig.get("role") or "student").strip().lower()
            role = "teacher" if role_raw in ("t", "teacher", "interviewer", "examiner") else "student"

            orig_text = " ".join(str(orig.get("transcript") or "").strip().split())
            was_edited = _is_meaningful_transcript_edit(orig_text, txt)
            cand = {
                "index": int(orig.get("index", 0)),
                "start_sec": float(orig.get("start_sec", 0.0)),
                "end_sec": float(orig.get("end_sec", 0.0)),
                "duration_sec": float(orig.get("duration_sec", 0.0)),
                "audio": orig.get("audio"),
                "raw_transcript": orig.get("raw_transcript", txt),
                "asr_before": orig_text or txt,
                "was_edited": was_edited,
                "transcript": txt,
                "is_vietnamese": False if was_edited else bool(orig.get("is_vietnamese", False)),
                "language": "en" if was_edited else str(orig.get("language") or "en"),
                "pause_count": int(orig.get("pause_count", 0) or 0),
                "max_pause_sec": float(orig.get("max_pause_sec", 0.0) or 0.0),
                "total_pause_sec": float(orig.get("total_pause_sec", 0.0) or 0.0),
                "speech_wpm": float(orig.get("speech_wpm", 0.0) or 0.0),
                "pause_annotated": str(orig.get("pause_annotated") or ""),
            }
            if role == "teacher":
                teacher_candidates.append(cand)
            else:
                student_candidates.append(cand)

        teacher_candidates.sort(key=lambda x: float(x["start_sec"]))
        for idx, cand in enumerate(teacher_candidates, start=1):
            cand["index"] = idx

        student_candidates.sort(key=lambda x: float(x["start_sec"]))
        for idx, cand in enumerate(student_candidates, start=1):
            cand["index"] = idx

        t_meta = prepared.get("teacher_prep") or {}
        s_meta = prepared.get("student_prep") or {}

        t_teach_start = time.perf_counter()
        teacher = self._score_speaker_candidates(
            candidates=teacher_candidates,
            role="teacher",
            score=use_score_teacher and len(teacher_candidates) > 0,
            lang=lang,
            empty_message=t_meta.get("message") or "teacher: không có lượt nói hợp lệ",
            t_clip=float(t_meta.get("t_clip", 0.0)),
            t_asr=float(t_meta.get("t_asr", 0.0)),
            t_merge=float(t_meta.get("t_merge", 0.0)),
        )
        t_teach = time.perf_counter() - t_teach_start

        t_stud_start = time.perf_counter()
        student = self._score_speaker_candidates(
            candidates=student_candidates,
            role="student",
            score=True,
            lang=lang,
            teacher_sentences=teacher.get("sentences", []),
            empty_message=s_meta.get("message") or "student: không có câu nói tiếng Anh hợp lệ để chấm",
            t_clip=float(s_meta.get("t_clip", 0.0)),
            t_asr=float(s_meta.get("t_asr", 0.0)),
            t_merge=float(s_meta.get("t_merge", 0.0)),
            t_asr_corr=float(prepared.get("t_asr_corr", 0.0)),
        )
        t_stud = time.perf_counter() - t_stud_start
        t_conv_total = float(prepared.get("t_diar", 0.0)) + (time.perf_counter() - t_stage2_start)
        print(
            f"[Perf][Conversation] Diarize={float(prepared.get('t_diar', 0.0)):.2f}s | Teacher={t_teach:.2f}s | Student={t_stud:.2f}s | Stage2+Diar={t_conv_total:.2f}s",
            flush=True,
        )

        teacher["transcript"] = "\n".join(
            (s.get("transcript") or "").strip()
            for s in teacher.get("sentences", [])
            if (s.get("transcript") or "").strip()
        )
        dialogue = _build_dialogue(
            teacher.get("sentences", []),
            student.get("sentences", []),
            qa_groups=student.get("qa_groups"),
        )

        overall_tf = PronunciationScorer.generate_transformer_feedback(
            scores_pronunciation=student.get("scores", {}),
            errors_pronunciation=None,
            transcript=student.get("transcript", ""),
        )

        return {
            "mode": "teacher_student",
            "transcript_reviewed": True,
            "duration_sec": prepared.get("duration_sec", 0.0),
            "teacher": teacher,
            "student": student,
            "dialogue": dialogue,
            "overall_transformer_feedback": overall_tf,
        }

    def assess_conversation(
        self,
        audio: Union[str, Path],
        *,
        diarize_output_dir: Optional[Union[str, Path]] = None,
        use_asr: bool = True,
        feedback: Optional[bool] = None,
        lang: Optional[str] = None,
        teacher_voice: Optional[Union[str, Path]] = None,
        teacher_embedding: Optional[Any] = None,
        student_embedding: Optional[Any] = None,
        score_teacher: bool = False,
        student_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Diarize A/B → split each track by silence → score every sentence."""
        t_conv_start = time.perf_counter()
        fb = self.enable_feedback if feedback is None else feedback
        audio = Path(audio)
        base_dir = Path(diarize_output_dir or audio.parent / f"{audio.stem}_split")

        prepared = self.prepare_conversation_transcript(
            audio,
            diarize_output_dir=base_dir,
            use_asr=use_asr,
            teacher_voice=teacher_voice,
            teacher_embedding=teacher_embedding,
            student_embedding=student_embedding,
            score_teacher=score_teacher,
            student_name=student_name,
        )
        if prepared.get("has_refs"):
            res = self.score_confirmed_conversation(
                prepared,
                prepared.get("review_turns") or [],
                score_teacher=score_teacher,
                lang=lang,
            )
            t_conv_total = time.perf_counter() - t_conv_start
            print(f"[Perf][Conversation-Total] {t_conv_total:.2f}s", flush=True)
            return res

        split = prepared["split"]
        speakers: Dict[str, Any] = {}
        for key, spk in [("A", "Speaker A"), ("B", "Speaker B")]:
            sent_dir = base_dir / f"speaker_{key}_sentences"
            speakers[key] = self._assess_speaker_sentences(
                output_dir=sent_dir,
                speaker=spk,
                use_asr=use_asr,
                feedback=fb,
                lang=lang,
                source_audio=audio,
                diarize_segments=split.get("segments"),
            )

        return {
            "mode": "diarize",
            "duration_sec": split["duration_sec"],
            "speakers": speakers,
        }

    def assess_single_speaker(
        self,
        audio: Union[str, Path],
        *,
        output_dir: Optional[Union[str, Path]] = None,
        use_asr: bool = True,
        feedback: Optional[bool] = None,
        lang: Optional[str] = None,
        role: str = "student",
        reference_text: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Chấm điểm phát âm trực tiếp cho 1 người nói (Luyện tập / Thi thử) KHÔNG cần tách giọng Diarization."""
        fb = self.enable_feedback if feedback is None else feedback
        audio = Path(audio)

        # Layer 1: Gain-invariant acoustic speech verification (spectral voice-band + flatness + adaptive RMS)
        from data.audio_preprocess import PreprocessConfig as _GatePreprocessConfig, load_waveform
        audio_duration_sec = 0.0
        try:
            gate_cfg = _GatePreprocessConfig(
                sample_rate=16000,
                highpass_hz=80.0,
                denoise=False,
                peak_normalize=False,
            )
            mono_check = load_waveform(audio, gate_cfg, apply_preprocess=True)
            if mono_check.numel() > 0:
                mono_np = mono_check.detach().cpu().float().numpy()
                audio_duration_sec = round(float(mono_np.shape[-1]) / 16000.0, 3)
                has_speech, speech_sec, speech_msg = _verify_human_speech_activity(mono_np, 16000)
                if not has_speech:
                    print(
                        f"[{role}] Speech Gate: {speech_msg} (dur={audio_duration_sec:.2f}s, speech={speech_sec:.2f}s). Bỏ qua Whisper/SpeechOcean.",
                        flush=True,
                    )
                    student_data = {
                        "role": role,
                        "scored": True,
                        "sentences": [],
                        "sentence_count": 0,
                        "transcript": "",
                        "no_valid_speech": True,
                        "scores": {"total": 1.0, "p": 1.0, "fc": 1.0},
                        "message": speech_msg,
                    }
                    return {
                        "mode": "single_speaker",
                        "duration_sec": audio_duration_sec,
                        "student": student_data,
                        "dialogue": {"turns": []},
                    }
        except Exception as vad_e:
            print(f"[{role}] Speech gate warning: {vad_e}", flush=True)

        # Layer 2 (Read Aloud): Fast greedy Whisper check verifies real reading + continuous coverage
        # before forced-alignment SpeechOcean762 + L2-MDD scoring (prevents noise/off-topic 3-4 inflation).
        if task_type == "read_aloud" and reference_text and reference_text.strip():
            clean_ref = reference_text.strip()
            try:
                spoken_tr = ""
                coverage = 1.0
                if use_asr:
                    self.ensure_stage("asr")
                    ra_asr_cfg = {**(self._asr_cfg or {}), "beam_size": 1}
                    ra_meta = transcribe_audio_with_meta(
                        audio,
                        asr_config=ra_asr_cfg,
                        prompt=None,
                        word_timestamps=False,
                    )
                    spoken_tr = (ra_meta.get("text") or "").strip()
                    coverage = _compute_read_aloud_coverage(spoken_tr, clean_ref)
                    if not spoken_tr or coverage < 0.08:
                        print(
                            f"[{role}] Read Aloud Gate: không phát hiện lời đọc khớp đề bài (coverage={coverage:.3f}, spoken='{spoken_tr[:40]}').",
                            flush=True,
                        )
                        msg_ra = "Không phát hiện lời đọc khớp với đoạn văn đề bài trong bản ghi âm."
                        student_data = {
                            "role": role,
                            "scored": True,
                            "sentences": [],
                            "sentence_count": 0,
                            "transcript": "",
                            "no_valid_speech": True,
                            "read_aloud_coverage": coverage,
                            "scores": {"total": 1.0, "p": 1.0, "fc": 1.0},
                            "message": msg_ra,
                        }
                        return {
                            "mode": "single_speaker",
                            "duration_sec": audio_duration_sec,
                            "student": student_data,
                            "dialogue": {"turns": []},
                        }

                print(f"[{role}] Read Aloud Mode (coverage={coverage:.2f}): chấm forced-alignment với văn bản đề bài: {clean_ref[:60]}...", flush=True)
                self.ensure_stage("score")
                track = self.assess_track(
                    audio,
                    clean_ref,
                    feedback=fb,
                    lang=lang,
                    feedback_mode=self.feedback_mode,
                    duration_sec=audio_duration_sec,
                )
                scores_ra = dict(track["scores"] or {})
                if coverage < 0.85:
                    raw_p_ra = float(scores_ra.get("p", scores_ra.get("score_pronunciation", scores_ra.get("accuracy", 1.0))))
                    scaled_p = _apply_read_aloud_completeness(raw_p_ra, coverage)
                    scores_ra.update({
                        "p": scaled_p,
                        "accuracy": scaled_p,
                        "total": scaled_p,
                        "overall": scaled_p,
                        "score_total": scaled_p,
                        "score_pronunciation": scaled_p,
                        "prosodic": scaled_p,
                        "read_aloud_coverage": coverage,
                    })
                sentence_item = {
                    "index": 0,
                    "start_sec": 0.0,
                    "end_sec": audio_duration_sec,
                    "duration_sec": audio_duration_sec,
                    "audio": str(audio),
                    "transcript": clean_ref,
                    "spoken_transcript": spoken_tr,
                    "read_aloud_coverage": coverage,
                    "role": role,
                    "scored": True,
                    "eligibility_reason": "scored",
                    "scores": scores_ra,
                    "errors": track["errors"],
                    "words_detail": track.get("words_detail", []),
                }
                sentences = [sentence_item]
                summary = _build_summary(sentences)
                student_data = {
                    "role": role,
                    "scored": True,
                    "sentences": sentences,
                    "read_aloud_coverage": coverage,
                    **summary,
                }
                if coverage < 0.70:
                    student_data["message"] = (
                        f"Bạn mới đọc khớp khoảng {int(round(coverage * 100))}% nội dung đoạn văn đề bài."
                    )
                overall_tf = PronunciationScorer.generate_transformer_feedback(
                    scores_pronunciation=scores_ra,
                    errors_pronunciation=track["errors"],
                    transcript=clean_ref,
                )
                return {
                    "mode": "single_speaker",
                    "duration_sec": audio_duration_sec,
                    "student": student_data,
                    "dialogue": {
                        "turns": [_serialize_dialogue_turn(sentence_item, role="student")],
                    },
                    "overall_transformer_feedback": overall_tf,
                }
            except Exception as e:
                print(f"[{role}] Read Aloud direct scoring warning: {e}. Fallback to segment-based assessment.", flush=True)

        t_prac_start = time.perf_counter()
        base_dir = Path(output_dir or audio.parent / f"{audio.stem}_single_split")
        sent_dir = base_dir / "sentences"
        sent_dir.mkdir(parents=True, exist_ok=True)

        split_cfg = self.config.get("sentence_split") or self.config.get("silence_split")
        segments = split_audio_file(
            audio,
            sent_dir,
            preprocess=self.preprocess,
            split_cfg=split_cfg,
            prefix=f"{role.lower()}_turn",
        )
        t_clip = time.perf_counter() - t_prac_start

        if not segments:
            # Fallback nếu audio quá ngắn hoặc không tách được khoảng lặng
            segments = [{
                "index": 0,
                "start_sec": 0.0,
                "end_sec": audio_duration_sec,
                "duration_sec": audio_duration_sec,
                "path": str(audio),
            }]

        # Practice mode context prompt (only used when use_teacher_context_prompt is enabled;
        # fine-tuned Whisper was trained without initial_prompt to avoid OOD uppercase prompt bias)
        use_ctx_prompt = bool((self._asr_cfg or {}).get("use_teacher_context_prompt", False))
        practice_prompt = None
        if use_ctx_prompt:
            if reference_text and reference_text.strip():
                practice_prompt = build_context_prompt_for_turn(reference_text.strip())
            elif task_type:
                practice_prompt = build_context_prompt_for_turn(f"Practice topic: {task_type}")
            if not practice_prompt:
                practice_prompt = self._get_default_whisper_prompt(is_student=True)

        # ── Step 1: ASR Transcription Only (Single-Pass, no premature WavLM/L2-MDD) ──
        t_asr_start = time.perf_counter()
        candidates: List[Dict[str, Any]] = []
        asr_errors = 0
        vad_skips = 0
        if use_asr:
            self.ensure_stage("asr")
            for seg in segments:
                try:
                    meta = transcribe_audio_with_meta(
                        seg["path"],
                        asr_config=self._asr_cfg,
                        prompt=practice_prompt,
                        word_timestamps=False,
                    )
                    clean_tr = meta.get("text", "").strip()
                    raw_tr = meta.get("raw_text", "").strip()
                    alt_tr = meta.get("alt_text", "").strip()
                    detected_lang = meta.get("language", "en")
                    is_vi_from_asr = bool(meta.get("is_vietnamese", False))
                except ValueError as ve:
                    vad_skips += 1
                    if vad_skips == 1 and "tiếng người" not in str(ve).lower() and "rỗng" not in str(ve).lower():
                        print(f"[{role}] [ASR VAD/Value] turn {seg.get('index')}: {ve}", flush=True)
                    continue
                except Exception as asr_err:
                    asr_errors += 1
                    if asr_errors <= 3:
                        print(
                            f"[{role}] [ASR ERROR] turn {seg.get('index')} ({seg.get('path')}): {type(asr_err).__name__}: {asr_err}",
                            flush=True,
                        )
                    if asr_errors == 1:
                        traceback.print_exc()
                    continue
                if not clean_tr and not raw_tr:
                    continue

                display_tr = raw_tr if is_vi_from_asr else clean_tr
                is_vi = is_vi_from_asr
                if self._lang_id_cfg.get("enabled", False) and not is_vi:
                    is_vi, _ = is_vietnamese_segment(
                        seg["path"],
                        raw_tr or clean_tr,
                        device=self.asr_device,
                        cfg=self._lang_id_cfg,
                        whisper_lang=detected_lang,
                    )

                candidates.append({
                    "index": seg["index"],
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "duration_sec": seg.get("duration_sec", 0.0),
                    "audio": str(seg["path"]),
                    "transcript": display_tr,
                    "alt_transcript": "" if is_vi else alt_tr,
                    "is_vietnamese": is_vi,
                    "language": "vi" if is_vi else detected_lang,
                    "pause_count": int(meta.get("pause_count", 0) or 0),
                    "max_pause_sec": float(meta.get("max_pause_sec", 0.0) or 0.0),
                    "total_pause_sec": float(meta.get("total_pause_sec", 0.0) or 0.0),
                    "speech_wpm": float(meta.get("speech_wpm", 0.0) or 0.0),
                    "pause_annotated": str(meta.get("pause_annotated") or ""),
                })
        t_asr = time.perf_counter() - t_asr_start
        if use_asr and not candidates:
            print(
                f"[{role}] Không có lượt nói hợp lệ sau ASR ({len(segments)} turn | asr_errors={asr_errors}, vad_skips={vad_skips})",
                flush=True,
            )

        # ── Step 2: Syntactic Turn Merging (clean 150ms stitching + re-ASR only) ──
        t_merge_start = time.perf_counter()
        if len(candidates) >= 2:
            from data.audio_preprocess import load_waveform, save_audio_file, PreprocessConfig
            p_cfg_m = PreprocessConfig.from_dict(self.config.get("audio_preprocess"))
            p_cfg_m.denoise = False
            sr_m = p_cfg_m.sample_rate
            merged_prac: List[Dict[str, Any]] = []
            idx_m = 0
            while idx_m < len(candidates):
                curr_s = candidates[idx_m]
                while idx_m + 1 < len(candidates):
                    nxt_s = candidates[idx_m + 1]
                    gap_s = float(nxt_s.get("start_sec", 0.0)) - float(curr_s.get("end_sec", 0.0))
                    if 0 <= gap_s <= 3.0 and (
                        _is_incomplete_turn(curr_s.get("transcript", ""))
                        or _is_dependent_fragment(nxt_s.get("transcript", ""))
                    ):
                        try:
                            c_wav = load_waveform(curr_s["audio"], p_cfg_m, apply_preprocess=False)
                            n_wav = load_waveform(nxt_s["audio"], p_cfg_m, apply_preprocess=False)
                            if c_wav.dim() == 1:
                                c_wav = c_wav.unsqueeze(0)
                            if n_wav.dim() == 1:
                                n_wav = n_wav.unsqueeze(0)
                            sil = torch.zeros((1, int(0.15 * sr_m)), dtype=c_wav.dtype)
                            stitched = torch.cat([c_wav, sil, n_wav], dim=1)
                            comb_path = sent_dir / f"{role.lower()}_merged_{curr_s['index']:03d}_{nxt_s['index']:03d}.wav"
                            save_audio_file(comb_path, stitched, sr_m)

                            meta = transcribe_audio_with_meta(
                                comb_path,
                                asr_config=self._asr_cfg,
                                prompt=practice_prompt,
                                word_timestamps=False,
                            )
                            m_clean = meta.get("text", "").strip()
                            m_raw = meta.get("raw_text", "").strip()
                            m_alt = meta.get("alt_text", "").strip()
                            m_lang = meta.get("language", "en")
                            m_is_vi = bool(meta.get("is_vietnamese", False))
                            if m_clean or m_raw:
                                curr_s = {
                                    "index": curr_s["index"],
                                    "start_sec": curr_s.get("start_sec", 0.0),
                                    "end_sec": nxt_s.get("end_sec", 0.0),
                                    "duration_sec": round(stitched.shape[1] / sr_m, 3),
                                    "audio": str(comb_path),
                                    "transcript": m_raw if m_is_vi else m_clean,
                                    "alt_transcript": "" if m_is_vi else m_alt,
                                    "is_vietnamese": m_is_vi,
                                    "language": "vi" if m_is_vi else m_lang,
                                    "pause_count": int(meta.get("pause_count", 0) or 0),
                                    "max_pause_sec": float(meta.get("max_pause_sec", 0.0) or 0.0),
                                    "total_pause_sec": float(meta.get("total_pause_sec", 0.0) or 0.0),
                                    "speech_wpm": float(meta.get("speech_wpm", 0.0) or 0.0),
                                    "pause_annotated": str(meta.get("pause_annotated") or ""),
                                }
                                idx_m += 1
                                continue
                        except Exception as pm_err:
                            print(f"[{role}] Practice turn merge notice: {pm_err}", flush=True)
                    break
                merged_prac.append(curr_s)
                idx_m += 1
            candidates = merged_prac
        t_merge = time.perf_counter() - t_merge_start

        # ── Step 3: ASR Error Correction BEFORE Acoustic Scoring (Single Pass!) ──
        t_asr_corr_start = time.perf_counter()
        prompt_ctx = (reference_text or "").strip() or (task_type or "") or "Practice"
        for cand in candidates:
            cand["teacher_prompt"] = prompt_ctx

        if candidates and (self.config.get("asr_correction") or {}).get("enabled", False):
            try:
                corrector = AsrErrorCorrector(enable_llm=True)
                asr_inputs = [
                    {
                        "turn_id": idx + 1,
                        "raw_transcript": cand.get("transcript", ""),
                        "transcript": cand.get("transcript", ""),
                        "alt_transcript": (cand.get("alt_transcript") or "").strip(),
                        "teacher_prompt": prompt_ctx,
                    }
                    for idx, cand in enumerate(candidates)
                ]
                corrected = corrector.correct_turns(asr_inputs)
                for cand, corr in zip(candidates, corrected):
                    new_tr = corr.get("transcript", "").strip()
                    if new_tr:
                        cand["transcript"] = new_tr
            except Exception as asr_corr_err:
                print(f"[{role}] AsrErrorCorrector practice notice: {asr_corr_err}")
        t_asr_corr = time.perf_counter() - t_asr_corr_start

        # ── Step 4: Acoustic Scoring (WavLM + SpeechOcean762 + L2-MDD) ──
        # Note: Practice / Mock Test skips backend call_single_llm_assessment so frontend
        # evaluateAnswerWithLlm remains the single LLM source (no duplicate token/latency cost).
        elig_cfg = self.config.get("eligibility") or {}
        self.ensure_stage("score")
        t_gpu_start = time.perf_counter()
        sentences: List[Dict[str, Any]] = []
        for cand in candidates:
            seg_info = {
                "index": cand["index"],
                "start_sec": cand["start_sec"],
                "end_sec": cand["end_sec"],
                "duration_sec": cand["duration_sec"],
                "path": cand["audio"],
            }
            tr = cand.get("transcript", "").strip()

            if self._lang_id_cfg.get("enabled", False) and cand.get("is_vietnamese", False):
                u = _make_unscored_turn(
                    seg_info, tr, role=role, is_vietnamese=True, language="vi", eligibility_reason="vietnamese_speech"
                )
                u["teacher_prompt"] = prompt_ctx
                sentences.append(u)
                continue

            is_eligible, elig_reason = check_scoring_eligibility(tr, cand.get("duration_sec", 0.0), config=elig_cfg)
            if not is_eligible:
                u = _make_unscored_turn(seg_info, tr, role=role, eligibility_reason=elig_reason)
                u["teacher_prompt"] = prompt_ctx
                sentences.append(u)
                continue

            try:
                track = self.assess_track(
                    cand["audio"], tr, feedback=False, lang=lang,
                    feedback_mode="local", truncate=False, apply_preprocess=False,
                    duration_sec=cand.get("duration_sec", 0.0),
                )
                sentences.append({
                    "index": cand["index"],
                    "start_sec": cand["start_sec"],
                    "end_sec": cand["end_sec"],
                    "duration_sec": cand["duration_sec"],
                    "audio": cand["audio"],
                    "role": role,
                    "scored": True,
                    "is_vietnamese": False,
                    "language": "en",
                    "eligibility_reason": "scored",
                    "teacher_prompt": prompt_ctx,
                    "pause_count": int(cand.get("pause_count", 0) or 0),
                    "max_pause_sec": float(cand.get("max_pause_sec", 0.0) or 0.0),
                    "total_pause_sec": float(cand.get("total_pause_sec", 0.0) or 0.0),
                    "speech_wpm": float(cand.get("speech_wpm", 0.0) or 0.0),
                    "pause_annotated": str(cand.get("pause_annotated") or ""),
                    **track,
                })
            except Exception as assess_err:
                print(f"[{role}] Practice assess_track notice for turn {cand['index']}: {assess_err}")
                u = _make_unscored_turn(
                    seg_info, tr, role=role, eligibility_reason=f"assess_error: {str(assess_err)[:40]}"
                )
                u["teacher_prompt"] = prompt_ctx
                sentences.append(u)
        t_gpu = time.perf_counter() - t_gpu_start

        t_prac_total = time.perf_counter() - t_prac_start
        print(
            f"[Perf][practice] Clip={t_clip:.2f}s | ASR={t_asr:.2f}s | Merge={t_merge:.2f}s | "
            f"ASR-Corr={t_asr_corr:.2f}s | WavLM+L2MDD={t_gpu:.2f}s | Total={t_prac_total:.2f}s",
            flush=True,
        )

        if not sentences:
            print(f"[{role}] Không có lượt nói hợp lệ sau nhận diện", flush=True)
            student_data = {
                "role": role,
                "scored": True,
                "sentences": [],
                "sentence_count": 0,
                "transcript": "",
                "no_valid_speech": True,
                "scores": {"total": 1.0, "p": 1.0, "fc": 1.0},
                "message": "Không phát hiện giọng nói hợp lệ sau khi phân tích bản ghi âm.",
            }
        else:
            summary = _build_summary(sentences)
            student_data = {
                "role": role,
                "scored": True,
                "sentences": sentences,
                **summary,
            }

        dialogue = {
            "turns": [_serialize_dialogue_turn(s, role="student") for s in sentences],
        }

        combined_errors: Dict[str, List[dict]] = {"phonemes": [], "words": []}
        for s in sentences:
            if not s.get("scored"):
                continue
            errs = s.get("errors") or {}
            if isinstance(errs, dict):
                combined_errors["phonemes"].extend(errs.get("phonemes") or [])
                combined_errors["words"].extend(errs.get("words") or [])
        has_combined_errors = bool(combined_errors["phonemes"] or combined_errors["words"])

        overall_tf = PronunciationScorer.generate_transformer_feedback(
            scores_pronunciation=student_data.get("scores", {}),
            errors_pronunciation=combined_errors if has_combined_errors else None,
            transcript=student_data.get("transcript", ""),
        )

        return {
            "mode": "single_speaker",
            "duration_sec": audio_duration_sec or sum(s.get("duration_sec", 0) for s in segments),
            "student": student_data,
            "dialogue": dialogue,
            "overall_transformer_feedback": overall_tf,
        }


def main():
    p = argparse.ArgumentParser(description="2-speaker speaking evaluation")
    p.add_argument("--audio", required=True)
    p.add_argument("--config", default=str(PRONUNCIATION_CONFIG))
    p.add_argument("--pronunciation-ckpt", default=None)
    p.add_argument("--l2-mdd-ckpt", default=None)
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--lang", choices=["vi", "en"], default="vi")
    p.add_argument("--output", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    pipe = SpeakingPipeline(
        args.config,
        args.device,
        args.pronunciation_ckpt,
        l2_mdd_ckpt=args.l2_mdd_ckpt,
        enable_feedback=not args.no_feedback,
    )
    result = pipe.assess_conversation(args.audio, lang=args.lang)

    text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    print(text)
    out = args.output or str(ROOT / "logs" / "result.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text, encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
