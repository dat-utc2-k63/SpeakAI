"""Lightweight lexical/heuristic Vietnamese vs English language identification helpers."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PathLike = str | Path

ALLOWED_LANGUAGES = ("en", "vi")

_VI_CHARS = re.compile(
    r"[\u0103\u0102\u00e2\u00c2\u00ea\u00ca\u00f4\u00d4\u01a1\u01a0\u01b0\u01af"
    r"\u00e0\u00e1\u00e3\u00e4\u00e5\u00e8\u00e9\u00eb\u00ec\u00ed\u00f2\u00f3"
    r"\u00f5\u00f9\u00fa\u00fd\u0111\u0110\u1ea0-\u1ef9]",
    re.UNICODE,
)

_VI_WORDS = re.compile(
    r"\b(V[AĂÂÁẠẢÃ]NG|KH[OÔÓỌỎÕ]NG|Đ[UƯÚỤỦŨ]|T[ÔƠÓỌỎÕ]I|C[OÔÓỌỎÕ]|M[UƯÚỤỦŨ]ON|"
    r"EM|ANH|CH[ÀAÁẠẢÃ]|KH[OÔ]|B[AĂÂÁẠẢÃ]N|NH[EÊÉẸẺẼ]|R[AĂÂÁẠẢÃ]T|N[ÀAÁẠẢÃ]Y|"
    r"G[IÍỊỈĨ]|H[OÔÓỌỎÕ]C|TI[ẾEÉẸẺẼ]NG|VI[EÊÉẸẺẼ]T)\b",
    re.IGNORECASE,
)

_STRICT_VI_ASCII_WORDS = frozenset({
    "xin", "chao", "thay", "vang", "tieng", "viet", "khong", "duoc", "nhung",
    "minh", "nhieu", "biet", "muon", "giup", "nguoi", "chua", "phai", "viec",
    "thuong", "truong", "ngay", "gioi", "khac", "cung", "nhau", "luon", "trong",
    "ngoai", "giua", "vay", "nhien", "chac", "tuy", "nhat", "nhi", "kiem",
    "luyen", "hieu", "khach", "nuoc", "quyen", "duong", "chung", "rieng",
    "xong", "nua", "truoc", "nhanh", "cham", "thich", "nghi", "vui", "nghe",
    "xem", "nhe", "nha", "kia", "quen", "theo", "chuc", "mung", "giao",
    "buoi", "nhom", "tuan", "phut", "giay",
})

_CONTEXTUAL_VI_ASCII_WORDS = frozenset({
    "em", "anh", "roi", "hoc", "nay", "qua", "sai", "ong",
})

_HOMOGRAPH_VI_ASCII_WORDS = frozenset({
    "con", "cho", "hay", "sao", "bao", "ta", "ra",
})

_WORD_TOKEN_RE = re.compile(r"[A-Za-z\u00C0-\u1EF9']+")
_VI_CODES = frozenset({"vi", "vie", "vietnamese"})


def _normalize_lang(label: str) -> str:
    s = (label or "").strip().lower()
    if ":" in s:
        s = s.split(":", 1)[0].strip()
    if " " in s:
        s = s.split()[0]
    return s


def text_looks_vietnamese(text: str) -> bool:
    if not text or not text.strip():
        return False
    norm = unicodedata.normalize("NFC", text)
    if _VI_CHARS.search(norm):
        return True
    if _VI_WORDS.search(norm.upper()):
        return True
    return False


def classify_transcript_words(text: str, whisper_lang: str = "auto") -> Dict[str, Any]:
    """Classify word tokens in a transcript into Vietnamese vs English."""
    if not text or not text.strip():
        return {
            "word_count": 0,
            "vi_word_count": 0,
            "en_word_count": 0,
            "vi_percent": 0.0,
            "en_percent": 0.0,
            "text_vi_percent": 0.0,
            "vi_words": [],
            "en_words": [],
        }

    norm = unicodedata.normalize("NFC", text)
    tokens = _WORD_TOKEN_RE.findall(norm)
    if not tokens:
        return {
            "word_count": 0,
            "vi_word_count": 0,
            "en_word_count": 0,
            "vi_percent": 0.0,
            "en_percent": 0.0,
            "text_vi_percent": 0.0,
            "vi_words": [],
            "en_words": [],
        }

    norm_wlang = _normalize_lang(whisper_lang or "auto")
    is_wlang_vi = norm_wlang in _VI_CODES
    has_diacritics = bool(_VI_CHARS.search(norm))

    definite_vi = [False] * len(tokens)
    lows = [tok.lower().strip("'") for tok in tokens]
    for i, (tok, low) in enumerate(zip(tokens, lows)):
        if _VI_CHARS.search(tok) or low in _STRICT_VI_ASCII_WORDS:
            definite_vi[i] = True

    has_anchor = has_diacritics or any(definite_vi)
    labels: list[str] = ["en"] * len(tokens)
    for i, low in enumerate(lows):
        if definite_vi[i]:
            labels[i] = "vi"
        elif (has_anchor or is_wlang_vi) and low in _CONTEXTUAL_VI_ASCII_WORDS:
            labels[i] = "vi"
        elif has_diacritics and low in _HOMOGRAPH_VI_ASCII_WORDS:
            prev_vi = i > 0 and definite_vi[i - 1]
            next_vi = (i + 1) < len(tokens) and definite_vi[i + 1]
            if prev_vi or next_vi:
                labels[i] = "vi"

    vi_words_list = [tok for tok, lbl in zip(tokens, labels) if lbl == "vi"]
    en_words_list = [tok for tok, lbl in zip(tokens, labels) if lbl != "vi"]
    total = len(tokens)
    vi_count = len(vi_words_list)
    en_count = total - vi_count
    vi_pct = round(100.0 * vi_count / total, 1) if total > 0 else 0.0
    en_pct = round(max(0.0, 100.0 - vi_pct), 1) if total > 0 else 0.0

    return {
        "word_count": total,
        "vi_word_count": vi_count,
        "en_word_count": en_count,
        "vi_percent": vi_pct,
        "en_percent": en_pct,
        "text_vi_percent": vi_pct,
        "vi_words": vi_words_list,
        "en_words": en_words_list,
    }


def analyze_vietnamese_text_ratio(text: str, whisper_lang: str = "auto") -> Dict[str, Any]:
    res = classify_transcript_words(text, whisper_lang=whisper_lang)
    return {
        "word_count": res["word_count"],
        "vi_word_count": res["vi_word_count"],
        "en_word_count": res["en_word_count"],
        "text_vi_percent": res["text_vi_percent"],
    }


def compute_vietnamese_percent(
    acoustic_vi_prob: float,
    text: str = "",
    detected_lang: str = "en",
) -> Dict[str, Any]:
    """Combine acoustic P(vi | {en, vi}) and transcript lexical Vietnamese ratio."""
    vi_prob = max(0.0, min(1.0, float(acoustic_vi_prob)))
    en_prob = max(0.0, min(1.0, 1.0 - vi_prob))
    acoustic_vi_pct = round(vi_prob * 100.0, 1)

    text_stats = analyze_vietnamese_text_ratio(text)
    vi_word_count = int(text_stats["vi_word_count"])
    word_count = int(text_stats["word_count"])
    text_vi_pct = float(text_stats["text_vi_percent"])

    is_vi_lang = _normalize_lang(detected_lang) in _VI_CODES
    if vi_word_count > 0:
        vi_percent = 0.7 * text_vi_pct + 0.3 * acoustic_vi_pct
    elif is_vi_lang or acoustic_vi_pct >= 50.0:
        vi_percent = acoustic_vi_pct
    else:
        vi_percent = 0.3 * acoustic_vi_pct

    vi_percent = round(min(100.0, max(0.0, vi_percent)), 1)
    en_percent = round(min(100.0, max(0.0, 100.0 - vi_percent)), 1)
    return {
        "vi_percent": vi_percent,
        "en_percent": en_percent,
        "acoustic_vi_percent": acoustic_vi_pct,
        "text_vi_percent": text_vi_pct,
        "vi_word_count": vi_word_count,
        "word_count": word_count,
        "language_probs": {
            "en": round(en_prob, 4),
            "vi": round(vi_prob, 4),
        },
    }


def is_vietnamese_segment(
    audio_path: PathLike,
    transcript: str = "",
    *,
    device: str = "cpu",
    cfg: Optional[Dict[str, Any]] = None,
    whisper_lang: Optional[str] = None,
) -> Tuple[bool, str]:
    """True if segment is detected as Vietnamese speech via Whisper token or text heuristics."""
    if not cfg or not cfg.get("enabled", True):
        return False, ""

    if whisper_lang and _normalize_lang(whisper_lang) in _VI_CODES:
        return True, f"whisper:{whisper_lang}"

    if cfg.get("text_vi_regex", True) and text_looks_vietnamese(transcript):
        return True, "text"

    return False, ""
