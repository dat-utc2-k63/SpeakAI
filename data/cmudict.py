"""
CMU Pronouncing Dictionary loader with Modern Vocabulary & Number Normalization.

Maps English words to ARPAbet phoneme sequences (same notation as SpeechOcean762).
Used when canonical phoneme sequence is needed for CTC forced alignment.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

# ARPAbet phoneme pattern (e.g. AH0, T, SH)
PHONE_RE = re.compile(r"^[A-Z]{1,2}\d?$")


def _ascii_fold_for_g2p(word: str) -> str:
    """Fold Unicode diacritics (including Vietnamese 'đ/Đ' and tones) to ASCII for CMU/G2P lookup."""
    if not word:
        return ""
    import unicodedata

    folded = word.replace("đ", "d").replace("Đ", "D")
    folded = unicodedata.normalize("NFKD", folded)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.sub(r"[^A-Za-z']", "", folded).strip()

NUMBER_MAP = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
    30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy",
    80: "eighty", 90: "ninety"
}

ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    30: "thirtieth", 40: "fortieth", 50: "fiftieth", 60: "sixtieth", 70: "seventieth",
    80: "eightieth", 90: "ninetieth"
}

LETTER_NAMES: Dict[str, List[str]] = {
    "a": ["EY1"], "b": ["B", "IY1"], "c": ["S", "IY1"], "d": ["D", "IY1"],
    "e": ["IY1"], "f": ["EH1", "F"], "g": ["JH", "IY1"], "h": ["EY1", "CH"],
    "i": ["AY1"], "j": ["JH", "EY1"], "k": ["K", "EY1"], "l": ["EH1", "L"],
    "m": ["EH1", "M"], "n": ["EH1", "N"], "o": ["OW1"], "p": ["P", "IY1"],
    "q": ["K", "Y", "UW1"], "r": ["AA1", "R"], "s": ["EH1", "S"], "t": ["T", "IY1"],
    "u": ["Y", "UW1"], "v": ["V", "IY1"], "w": ["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
    "x": ["EH1", "K", "S"], "y": ["W", "AY1"], "z": ["Z", "IY1"],
}

CUSTOM_WORDS: Dict[str, List[str]] = {
    "anime": ["AE1", "N", "AH0", "M", "EY2"],
    "wifi": ["W", "AY1", "F", "AY2"],
    "tiktok": ["T", "IH1", "K", "T", "AA2", "K"],
    "youtube": ["Y", "UW1", "T", "UW2", "B"],
    "podcast": ["P", "AA1", "D", "K", "AE2", "S", "T"],
    "vlog": ["V", "L", "AA1", "G"],
    "app": ["AE1", "P"],
    "online": ["AO1", "N", "L", "AY2", "N"],
    "covid": ["K", "OW1", "V", "IH0", "D"],
    "smartphone": ["S", "M", "AA1", "R", "T", "F", "OW2", "N"],
    "laptop": ["L", "AE1", "P", "T", "AA2", "P"],
    "grab": ["G", "R", "AE1", "B"],
    "shopee": ["SH", "AA1", "P", "IY0"],
    "bun": ["B", "AH1", "N"],
    "bo": ["B", "OW1"],
    "pho": ["F", "AH1"],
    "selfie": ["S", "EH1", "L", "F", "IY0"],
    "meme": ["M", "IY1", "M"],
    "emoji": ["IH0", "M", "OW1", "JH", "IY0"],
    "blog": ["B", "L", "AA1", "G"],
    "influencer": ["IH1", "N", "F", "L", "UW0", "AH0", "N", "S", "ER0"],
    "internet": ["IH1", "N", "T", "ER0", "N", "EH2", "T"],
    "email": ["IY1", "M", "EY2", "L"],
    "website": ["W", "EH1", "B", "S", "AY2", "T"],
    "facebook": ["F", "EY1", "S", "B", "UH2", "K"],
    "instagram": ["IH1", "N", "S", "T", "AH0", "G", "R", "AE2", "M"],
    "zalo": ["Z", "AA1", "L", "OW0"],
    "ai": ["EY1", "AY1"],
    "ok": ["OW1", "K", "EY1"],
    "okay": ["OW1", "K", "EY1"],
    "du": ["D", "UW1"],
    "duc": ["D", "AH1", "K"],
    "khoa": ["K", "W", "AA1"],
    "vinh": ["V", "IH1", "N"],
    "truc": ["T", "R", "UW1", "K"],
    "anh": ["AA1", "N"],
    "trucanh": ["T", "R", "UW1", "K", "AA1", "N"],
    "sofia": ["S", "OW1", "F", "IY0", "AH0"],
    "sophia": ["S", "OW1", "F", "IY0", "AH0"],
    "mantis": ["M", "AE1", "N", "T", "IH0", "S"],
    "turquoise": ["T", "ER1", "K", "OY0", "Z"],
}


def int_to_en(n: int, *, year_style: bool = False) -> str:
    """Convert integer to English words."""
    if n < 0:
        return "minus " + int_to_en(-n, year_style=year_style)
    if n <= 20:
        return NUMBER_MAP.get(n, str(n))
    if n < 100:
        tens, rem = divmod(n, 10)
        return NUMBER_MAP.get(tens * 10, "") + ((" " + NUMBER_MAP[rem]) if rem else "")
    if year_style and 1000 <= n <= 2099 and n % 100 != 0:
        return f"{int_to_en(n // 100)} {int_to_en(n % 100)}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return NUMBER_MAP.get(hundreds, "") + " hundred" + ((" " + int_to_en(rem)) if rem else "")
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        return int_to_en(thousands) + " thousand" + ((" " + int_to_en(rem)) if rem else "")
    if n < 1_000_000_000:
        millions, rem = divmod(n, 1_000_000)
        return int_to_en(millions) + " million" + ((" " + int_to_en(rem)) if rem else "")
    return str(n)


def expand_numbers_in_text(text: str) -> str:
    """Expand digits ($50, 50%, 3.5, 42, years) into English words for ASR/CTC alignment."""
    if not text:
        return ""

    def repl_cur(m: re.Match[str]) -> str:
        val = int(m.group(1))
        unit = "dollar" if val == 1 else "dollars"
        return f"{int_to_en(val)} {unit}"

    text = re.sub(r"\$\s*(\d+)", repl_cur, text)
    text = re.sub(r"(\d+)\s*%", lambda m: f"{int_to_en(int(m.group(1)))} percent", text)

    def repl_dec(m: re.Match[str]) -> str:
        int_p = int_to_en(int(m.group(1)))
        dec_p = " ".join(int_to_en(int(d)) for d in m.group(2))
        return f"{int_p} point {dec_p}"

    text = re.sub(r"\b(\d+)\.(\d+)\b", repl_dec, text)
    text = re.sub(r"\b(\d+)\b", lambda m: int_to_en(int(m.group(1)), year_style=True), text)
    return text


def normalize_text_for_phonemes(text: str) -> str:
    """Normalize text: convert digits/times/ordinals, collapse spaced spelling, and clean hesitations."""
    if not text:
        return ""
    text = re.sub(r"[’‘`´]", "'", text)
    text = re.sub(r"\[.*?\]|\(.*?\)", " ", text)
    # Normalize ellipses and long dashes (hesitations / pauses in natural speech)
    text = re.sub(r"\.{2,}|…|[—–]", " ", text)
    # Collapse spaced spelling hyphens: "S - O - P - H - I - A" -> "S-O-P-H-I-A"
    text = re.sub(r"\b([A-Za-z])\s*-\s*(?=[A-Za-z]\b)", r"\1-", text)

    # Time (7:30 -> seven thirty) before general number expansion
    def _repl_time(m: re.Match[str]) -> str:
        h, mn = int(m.group(1)), int(m.group(2))
        h_str = int_to_en(h)
        if mn == 0:
            return h_str + " o'clock "
        if mn < 10:
            return h_str + " oh " + int_to_en(mn) + " "
        return h_str + " " + int_to_en(mn) + " "

    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", _repl_time, text)
    # Ordinals (1st -> first, 2nd -> second)
    text = re.sub(
        r"\b(\d+)(st|nd|rd|th)\b",
        lambda m: ORDINALS.get(int(m.group(1)), int_to_en(int(m.group(1))) + "th"),
        text,
        flags=re.I,
    )
    text = expand_numbers_in_text(text)
    # Remove trailing hyphen on partial stutter fragments (e.g. "tur-", "li-")
    text = re.sub(r"\b([A-Za-z]+)-+(?=\s|$|[.,!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def fallback_g2p(word: str) -> List[str]:
    """Lightweight rule-based Grapheme-to-Phoneme fallback for OOV words."""
    w = word.lower().strip()
    if not w:
        return ["AH0"]
    i = 0
    phones = []
    while i < len(w):
        pair = w[i:i+2]
        if pair in ("ch", "tch"):
            phones.append("CH"); i += 2; continue
        if pair == "sh":
            phones.append("SH"); i += 2; continue
        if pair == "th":
            phones.append("TH"); i += 2; continue
        if pair == "ph":
            phones.append("F"); i += 2; continue
        if pair == "ng":
            phones.append("NG"); i += 2; continue
        if pair in ("ee", "ea"):
            phones.append("IY1"); i += 2; continue
        if pair in ("oo",):
            phones.append("UW1"); i += 2; continue
        if pair in ("ai", "ay"):
            phones.append("EY1"); i += 2; continue
        if pair in ("oi", "oy"):
            phones.append("OY1"); i += 2; continue
        if pair in ("ou", "ow"):
            phones.append("AW1"); i += 2; continue
        if pair in ("er", "ir", "ur"):
            phones.append("ER1"); i += 2; continue
        if pair == "ar":
            phones.extend(["AA1", "R"]); i += 2; continue
        if pair == "or":
            phones.extend(["AO1", "R"]); i += 2; continue
        if pair == "qu":
            phones.extend(["K", "W"]); i += 2; continue
        if pair == "ck":
            phones.append("K"); i += 2; continue

        c = w[i]
        if c == "a": phones.append("AE1")
        elif c == "e":
            if i == len(w) - 1 and len(phones) > 0:
                pass
            else:
                phones.append("EH1")
        elif c == "i": phones.append("IH1")
        elif c == "o": phones.append("AA1")
        elif c == "u": phones.append("AH1")
        elif c == "b": phones.append("B")
        elif c == "c":
            if i + 1 < len(w) and w[i+1] in "eiy": phones.append("S")
            else: phones.append("K")
        elif c == "d": phones.append("D")
        elif c == "f": phones.append("F")
        elif c == "g":
            if i + 1 < len(w) and w[i+1] in "eiy": phones.append("JH")
            else: phones.append("G")
        elif c == "h": phones.append("HH")
        elif c == "j": phones.append("JH")
        elif c == "k": phones.append("K")
        elif c == "l": phones.append("L")
        elif c == "m": phones.append("M")
        elif c == "n": phones.append("N")
        elif c == "p": phones.append("P")
        elif c == "r": phones.append("R")
        elif c == "s": phones.append("S")
        elif c == "t": phones.append("T")
        elif c == "v": phones.append("V")
        elif c == "w": phones.append("W")
        elif c == "x": phones.extend(["K", "S"])
        elif c == "y":
            if i == 0: phones.append("Y")
            else: phones.append("IY0")
        elif c == "z": phones.append("Z")
        i += 1
    return phones or ["AH0"]


class CMUDict:
    """Load and query CMUdict for word -> phoneme lookup with Custom Words & Fallback G2P."""

    PHONE_RE = re.compile(r"^[A-Z]{1,2}\d?$")

    def __init__(self, dict_path: Optional[str] = None):
        self._lexicon: Dict[str, List[List[str]]] = {}
        if dict_path and Path(dict_path).exists():
            self._load_file(dict_path)
        else:
            self._load_nltk()

    def _load_file(self, path: str) -> None:
        """Parse standard CMUdict format: WORD  PHONE1 PHONE2 ..."""
        with open(path, encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(";;;"):
                    continue
                if "(" in line:
                    word, rest = line.split("(", 1)
                    rest = rest.rstrip(")")
                    phones = rest.split()[1:]
                else:
                    parts = line.split()
                    word, phones = parts[0], parts[1:]
                key = word.lower()
                self._lexicon.setdefault(key, []).append(phones)

    def _load_nltk(self) -> None:
        """Fallback: download CMUdict via NLTK."""
        try:
            import nltk

            try:
                nltk.data.find("corpora/cmudict")
            except LookupError:
                nltk.download("cmudict", quiet=True)
            from nltk.corpus import cmudict

            for word, phones_list in cmudict.dict().items():
                self._lexicon[word.lower()] = [list(p) for p in phones_list]
        except Exception as exc:
            raise RuntimeError(
                "CMUdict not found. Provide data/cmudict/cmudict.dict or install nltk."
            ) from exc

    def lookup(self, word: str) -> Optional[List[str]]:
        """Return first pronunciation for word from CMUDict or CUSTOM_WORDS, or None."""
        w = word.lower().strip()
        variants = self._lexicon.get(w)
        if variants:
            return variants[0]
        if w in CUSTOM_WORDS:
            return CUSTOM_WORDS[w]
        return None

    def lookup_or_fallback(self, word: str) -> List[str]:
        """Return pronunciation from lexicon, custom words, or fallback G2P (never None)."""
        clean = _ascii_fold_for_g2p(word)
        if not clean:
            return ["AH0"]
        pron = self.lookup(clean)
        if pron:
            return pron
        return fallback_g2p(clean)

    _SPELLED_RE = re.compile(r"^[A-Za-z](?:-[A-Za-z])+$")

    def _expand_token_groups(self, norm_text: str) -> List[dict]:
        """Expand normalized tokens into word->phoneme groups, handling spelled-out letters (S-O-P-H-I-A)."""
        groups: List[dict] = []
        for raw_word in norm_text.split():
            stripped = raw_word.strip(".,!?;:\"'()[]")
            if not stripped:
                continue
            if self._SPELLED_RE.match(stripped):
                for ch in stripped.split("-"):
                    c_low = ch.lower()
                    phones = list(LETTER_NAMES.get(c_low) or self.lookup_or_fallback(c_low))
                    groups.append({"word": c_low, "phones": phones})
                continue
            for sub in stripped.split("-"):
                clean = _ascii_fold_for_g2p(sub)
                if not clean:
                    continue
                phones = self.lookup_or_fallback(clean)
                groups.append({"word": clean, "phones": phones})
        return groups

    def text_to_phonemes(self, text: str) -> List[str]:
        """Convert transcript to flat phoneme list, normalizing numbers, contractions, and spelling."""
        norm_text = normalize_text_for_phonemes(text)
        phones: List[str] = []
        for g in self._expand_token_groups(norm_text):
            phones.extend(g["phones"])
        return phones

    def words_to_phoneme_groups(self, text: str) -> List[dict]:
        """
        Return per-word phoneme groups for graph edge construction.
        Guarantees that every recognized word (and spelled-out letter) has phonemes.
        """
        norm_text = normalize_text_for_phonemes(text)
        return self._expand_token_groups(norm_text)
