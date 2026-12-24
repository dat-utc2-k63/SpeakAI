"""ASR Error Correction module for context-aware transcript post-editing.

Design principles:
1. Conservative post-editing: Fix ONLY clear acoustic/Whisper ASR errors, letter-by-letter
   spellings, and phonetically confused words without paraphrasing, deleting speech, or inventing content.
2. Full chronological conversation awareness: Inspects the complete Teacher + Student dialogue
   timeline (preceding questions, multi-part turns, and teacher confirmations/recaps)
   with zero hardcoded domain vocabulary or speaker-name bias.
3. Grammar faithfulness: Preserves genuine learner grammar errors and disfluencies.
4. Deterministic offline fallback: Normalizes casing and punctuation even without network LLM access.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("asrec")

_HTTP_SESSION = None
_HTTP_SESSION_LOCK = threading.Lock()


def _get_http_session():
    """Shared keep-alive HTTP session so sequential LLM calls avoid repeated TLS handshakes."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _HTTP_SESSION_LOCK:
            if _HTTP_SESSION is None:
                import requests
                from requests.adapters import HTTPAdapter
                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                _HTTP_SESSION = sess
    return _HTTP_SESSION


def post_llm_chat_completion(
    endpoint: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 120.0,
    stream: bool = True,
    response_format: Optional[Dict[str, Any]] = None,
    thinking_type: Optional[str] = "disabled",
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """
    Call an OpenAI-compatible DeepSeek chat completion endpoint (default thinking disabled).
    Uses SSE streaming when supported so long responses stay alive without socket stalls,
    and discards reasoning_content tokens cleanly while collecting answer content.
    Returns (content, http_status, error_detail).
    """
    import requests

    sess = _get_http_session()
    total_budget = max(15.0, float(timeout))
    chunk_read_timeout = min(total_budget, 45.0) if stream else total_budget
    deadline = time.perf_counter() + total_budget

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if thinking_type is not None:
        payload["thinking"] = {"type": thinking_type}
    if response_format is not None:
        payload["response_format"] = response_format

    with sess.post(
        endpoint,
        headers=headers,
        json=payload,
        timeout=(10.0, chunk_read_timeout),
        stream=stream,
    ) as resp:
        if not resp.ok:
            return None, resp.status_code, resp.text[:200]

        ctype = (resp.headers.get("content-type") or "").lower()
        if not stream or "application/json" in ctype:
            msg = ((resp.json().get("choices") or [{}])[0].get("message") or {})
            return (msg.get("content") or "").strip(), resp.status_code, None

        parts: List[str] = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if time.perf_counter() > deadline:
                raise requests.exceptions.Timeout(f"Streaming deadline exceeded ({total_budget:.0f}s)")
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            try:
                ev = json.loads(data_s)
                delta = ((ev.get("choices") or [{}])[0].get("delta") or {})
                tok = delta.get("content")
                if tok:
                    parts.append(tok)
            except Exception:
                continue
        return "".join(parts).strip(), resp.status_code, None


TIMELINE_SYSTEM_PROMPT = """English ASR post-editor for Teacher (T) and ESL Student (S) lines ("id|T or S|text", optional "[alt: ...]").
Use full dialogue context (T questions, recaps, and S adjacent turns) to fix ONLY clear Whisper acoustic errors:
- Secondary decode ("[alt: ...]"): when present, it is an unprompted Whisper decode of the same audio; use it ONLY if it is clearly more intelligible or contextually faithful than the primary text (never pick a more garbled decode, and NEVER output "[alt: ...]").
- Question-context minimal-pair repair (replaces acoustic initial_prompt): check the immediately preceding T question to resolve a single closely sounding ASR confusion (e.g. when T asks about a specific category/topic and S answers with an example of that category, fix the phonetically similar category word in S's turn, or fix an impossible duplicate clarification "X or X?"). NEVER substitute an unrelated word that does not sound similar, and NEVER copy a number or age from a different question's turn.
- Teacher-echo repair: if S has a garbled/nonsensical span (or heavily garbled line) and the following T turn directly echoes/recaps what S said (e.g. "you like X because Y"), reconstruct only the corrupted span from phonetic clues + T's echo while keeping S's learner grammar.
- One-way name-from-spelling: NEVER rewrite a letter-by-letter spelling turn (e.g. "D-U-C.") to match a spoken name. Conversely, when S says "My name is <X>" and immediately answers a spelling question with a clean letter spelling (e.g. "D-U."), replace "<X>" with those spelled letters (capitalized, no hyphens) if "<X>" is an accent/phonetic variant; never replace S's spoken name with a Teacher's misheard name when S's spoken name already matches S's spelled letters.
- STRICT disfluency preservation: ALWAYS keep spoken fillers ("uh", "um", "er", "erm", "hmm"), false starts, word repetitions (e.g. "I like like", "tur turco"), and hesitant/mistaken letter-by-letter spellings (e.g. "D-D-U-C.", "K-H-A-A-O-A.") verbatim. NEVER delete repeated words/letters or smooth out hesitation.
Preserve ALL genuine learner grammar/vocab errors (missing a/an, missing -s, S-V/pronoun mismatch, "My favorite is X", bare adj objects, "..." pauses, plausible word confusions). Never paraphrase, expand, or complete truncated fragments using another turn.
Return JSON of changed turns only: {"corrections":[{"id":1,"text":"..."}]}"""

SEQUENCE_SYSTEM_PROMPT = """English ASR post-editor for [{"id":1,"q":"optional","a":"transcript","alt":"optional"}].
Use q, optional alt Whisper decode, and context to fix ONLY clear Whisper acoustic errors, homophones/minimal pairs matching q, and letter spelling formatting ("A-N-N-A."); never output "[alt: ...]".
ALWAYS keep spoken fillers ("uh", "um", "er", "erm", "hmm"), false starts, repeated words, and hesitant/mistaken spelled letters verbatim. Preserve ALL learner grammar/vocab errors (missing a/an, missing -s, S-V errors, "..." pauses); never paraphrase or expand.
Return JSON of changed turns only: {"corrections":[{"id":1,"text":"..."}]}"""


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs/newlines into a single space."""
    return re.sub(r"\s+", " ", (text or "").strip())


def normalize_letter_spelling(text: str, teacher_prompt: Optional[str] = None) -> Optional[str]:
    """Normalize isolated single-letter spelling turns (e.g. 'S o p h i a.' -> 'S-O-P-H-I-A.')."""
    s = normalize_whitespace(text)
    if not s:
        return None
    stripped = re.sub(r"[.!?]+$", "", s).strip()
    if not re.fullmatch(r"[A-Za-z](?:[\s,.\-]+[A-Za-z]){1,14}", stripped):
        return None
    letters = re.findall(r"[A-Za-z]", stripped)
    if len(letters) < 2:
        return None
    asks_spell = bool(teacher_prompt and re.search(r"\bspell(?:ing)?\b", teacher_prompt, re.I))
    if len(letters) == 2 and tuple(ch.lower() for ch in letters) in {("i", "a"), ("a", "i")} and not asks_spell:
        return None
    return "-".join(ch.upper() for ch in letters) + "."


def _normalize_spoken_intro_name(s: str) -> str:
    """General English orthography for single spoken names after 'My name is '."""
    s = re.sub(
        r"^(My name is )([A-Za-z](?:[- ][A-Za-z]){1,10})([.!?]?)$",
        lambda m: f"{m.group(1)}{re.sub(r'[- ]', '', m.group(2)).capitalize()}{m.group(3)}",
        s,
    )
    s = re.sub(
        r"^(My name is )([a-z]{2,})([.!?]?)$",
        lambda m: f"{m.group(1)}{m.group(2).capitalize()}{m.group(3)}",
        s,
    )
    return s


def deterministic_clean_transcript(text: str, teacher_prompt: Optional[str] = None) -> str:
    """Minimal whitespace, letter-spelling, and ALL-CAPS normalizer without heuristic word manipulation."""
    s = normalize_whitespace(text)
    if not s:
        return ""
    spelled = normalize_letter_spelling(s, teacher_prompt=teacher_prompt)
    if spelled is not None:
        return spelled
    # Normalize ALL-CAPS ASR outputs to natural sentence case (preserving letter-by-letter spellings like D-U-C)
    is_spelling = bool(re.match(r"^[A-Za-z](?:-[A-Za-z])+\.?$", s.replace(" ", "")))
    if not is_spelling and s.isupper() and len(s) > 2:
        s = s[0].upper() + s[1:].lower()
        s = re.sub(r"\bi('m|'ll|'ve|'d)?\b", lambda m: "I" + (m.group(1) or ""), s)
    s = _normalize_spoken_intro_name(s)
    if not s.endswith((".", "!", "?")):
        s += "."
    return s


def _normalize_role_tag(raw_role: Any) -> Optional[str]:
    r = str(raw_role or "").strip().lower()
    if r in ("t", "teacher", "interviewer", "examiner"):
        return "T"
    if r in ("s", "student", "learner", "candidate"):
        return "S"
    return None


def _is_new_question_turn(text: str) -> bool:
    """Detect whether a Teacher turn introduces a new question vs a short backchannel or echo."""
    s = (text or "").strip()
    if not s:
        return False
    if s.endswith("?"):
        return True
    words = re.findall(r"[A-Za-z0-9']+", s.lower())
    if len(words) < 3:
        return False
    return bool(
        re.search(
            r"\b(?:what|what's|who|where|when|why|how|which|do you|are you|can you|is your|tell me)\b",
            s,
            re.I,
        )
    )


_NUMBER_WORD_CANON = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90",
}


def _strip_alt_annotation(text: str) -> str:
    return re.sub(r"\s*\[alt:.*?\]\s*", " ", (text or "")).strip()


def _extract_number_tokens(text: str) -> set[str]:
    nums: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9]+", (text or "").lower()):
        if tok.isdigit():
            nums.add(str(int(tok)))
        elif tok in _NUMBER_WORD_CANON:
            nums.add(_NUMBER_WORD_CANON[tok])
    return nums


def _is_plausible_correction(
    orig: str,
    cand: str,
    *,
    alt: str = "",
    prev_teacher_text: str = "",
    next_teacher_text: str = "",
    other_student_numbers: Optional[set[str]] = None,
) -> bool:
    """Reject empty, explanatory, runaway, phantom-spelling, cross-turn borrowed, or spelling-mutating rewrites."""
    if not cand or cand.startswith(("{", "[")):
        return False
    if cand == orig:
        return False
    orig_words = re.findall(r"[A-Za-z0-9']+", orig)
    cand_words = re.findall(r"[A-Za-z0-9']+", cand)
    if not cand_words:
        return False
    max_words = max(len(orig_words) * 2 + 4, len(orig_words) + 8)
    if len(cand_words) > max_words:
        return False

    # Phantom-spelling guard: never turn an ordinary phrase into hyphenated letters when teacher didn't ask to spell
    if (
        normalize_letter_spelling(orig) is None
        and normalize_letter_spelling(cand) is not None
        and prev_teacher_text.strip()
        and not re.search(r"\b(?:spell(?:ing)?|letter|letters)\b", prev_teacher_text, re.I)
    ):
        return False

    # Spelling-letter preservation guard: never introduce brand-new letters outside primary/alt acoustic decodes,
    # and never silently delete hesitant/repeated letters (strict subsequence of primary spelling)
    if normalize_letter_spelling(orig) is not None and normalize_letter_spelling(cand) is not None:
        orig_seq = re.findall(r"[A-Z]", orig.upper())
        cand_seq = re.findall(r"[A-Z]", cand.upper())
        allowed_letters = set(orig_seq) | set(re.findall(r"[A-Z]", (alt or "").upper()))
        if set(cand_seq) - allowed_letters:
            return False
        if len(cand_seq) < len(orig_seq):
            it = iter(orig_seq)
            if all(ch in it for ch in cand_seq):
                return False

    # Disfluency/filler preservation guard: never delete spoken fillers ('uh', 'um', 'er', 'erm', 'hmm')
    filler_re = re.compile(r"\b(?:uh+|um+|er+|erm|hmm+)\b", re.I)
    orig_fillers = len(filler_re.findall(orig))
    if orig_fillers > 0 and len(filler_re.findall(cand)) < orig_fillers:
        return False

    # Cross-turn number-borrowing guard: block copying a number/age from another student turn
    if other_student_numbers:
        cand_nums = _extract_number_tokens(cand)
        local_nums = _extract_number_tokens(orig) | _extract_number_tokens(alt) | _extract_number_tokens(next_teacher_text)
        introduced_nums = cand_nums - local_nums
        if introduced_nums & other_student_numbers:
            return False

    return True


def _extract_list_from_parsed(parsed: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        for key in ("corrections", "items", "turns", "results", "data"):
            val = parsed.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        for val in parsed.values():
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
    return None


def _parse_json_corrections(content: str) -> Optional[List[Dict[str, Any]]]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```\w*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        extracted = _extract_list_from_parsed(parsed)
        if extracted is not None:
            return extracted
    except Exception:
        pass

    obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if obj_match:
        try:
            parsed = json.loads(obj_match.group(0))
            extracted = _extract_list_from_parsed(parsed)
            if extracted is not None:
                return extracted
        except Exception:
            pass

    match = re.search(r"\[\s*(?:\{.*\})?\s*\]", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            extracted = _extract_list_from_parsed(parsed)
            if extracted is not None:
                return extracted
        except Exception:
            pass

    salvaged = []
    for obj_str in re.findall(r"\{[^{}]+\}", cleaned):
        try:
            obj = json.loads(obj_str)
            if isinstance(obj, dict) and "id" in obj:
                salvaged.append(obj)
        except Exception:
            pass
    return salvaged if salvaged else None


class AsrErrorCorrector:
    """Post-editing engine for ASR transcripts using full-dialogue LLM context + deterministic fallback."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        enable_llm: bool = True,
        timeout: float = 120.0,
    ):
        self.enable_llm = enable_llm
        self.timeout = timeout
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key

        if self.enable_llm:
            try:
                import env_config
                if not self.api_key:
                    self.api_key = env_config.get_llm_api_key()
                self.endpoint = self.endpoint or env_config.get_secret("DEFAULT_LLM_ENDPOINT", env_config.DEFAULT_LLM_ENDPOINT)
                self.model = self.model or env_config.get_secret("DEFAULT_LLM_MODEL", env_config.DEFAULT_LLM_MODEL)
            except Exception:
                pass
        self.endpoint = self.endpoint or "https://api.deepseek.com/chat/completions"
        self.model = self.model or "deepseek-flash"

    def correct_turns(
        self,
        turns: List[Dict[str, Any]],
        *,
        student_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Correct an entire dialogue timeline (or turn sequence) in one API call without hardcoded bias."""
        if not turns:
            return []

        results = []
        for idx, t in enumerate(turns, start=1):
            item = dict(t)
            raw = t.get("raw_transcript", t.get("transcript", t.get("t", "")))
            tp = t.get("teacher_prompt", "")
            det = deterministic_clean_transcript(raw, tp)
            alt_raw = (t.get("alt_transcript") or t.get("alt") or "").strip()
            alt_det = deterministic_clean_transcript(alt_raw, tp) if alt_raw else ""
            item["turn_id"] = int(t.get("turn_id", idx))
            item["raw_transcript"] = raw
            item["transcript"] = det
            item["alt_transcript"] = alt_det
            results.append(item)

        if not self.enable_llm or not self.api_key or not self.endpoint:
            return results

        is_timeline = any(_normalize_role_tag(t.get("role")) is not None for t in results)
        timeline_lines: List[str] = []
        items_payload = []
        norm_cmp = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

        for idx, t in enumerate(results, start=1):
            tid = int(t.get("turn_id", idx))
            txt = (t.get("transcript") or t.get("raw_transcript") or "").strip().replace("\n", " ")
            if not txt:
                continue
            alt_txt = (t.get("alt_transcript") or "").strip().replace("\n", " ")
            has_distinct_alt = bool(alt_txt and norm_cmp(alt_txt) != norm_cmp(txt))
            if is_timeline:
                role_tag = _normalize_role_tag(t.get("role")) or "S"
                line = f"{tid}|{role_tag}|{txt}"
                if has_distinct_alt:
                    line += f" [alt: {alt_txt}]"
                timeline_lines.append(line)
            else:
                row: Dict[str, Any] = {"id": tid, "a": txt}
                if has_distinct_alt:
                    row["alt"] = alt_txt
                q_str = (t.get("teacher_prompt") or "").strip()
                if q_str:
                    row["q"] = q_str
                items_payload.append(row)

        if is_timeline:
            if not timeline_lines:
                return results
            system_prompt = TIMELINE_SYSTEM_PROMPT
            user_content = "\n".join(timeline_lines)
        else:
            if not items_payload:
                return results
            system_prompt = SEQUENCE_SYSTEM_PROMPT
            user_content = json.dumps(items_payload, ensure_ascii=False, separators=(",", ":"))

        clean_name = " ".join(str(student_name or "").split()).strip()
        if clean_name:
            name_guard = (
                f"\n- Optional registered student profile name: \"{clean_name}\". "
                "Use this ONLY on a name-introduction or name-spelling turn AND ONLY if the ASR output is "
                "phonetically similar to this name OR matches the student's own letter-by-letter spelling. "
                "NEVER overwrite a clearly spoken unrelated English nickname (e.g. if the student says 'Sophia' and spells 'S-O-P-H-I-A', keep 'Sophia')."
            )
            system_prompt = f"{system_prompt}{name_guard}"

        # Precompute question-group scoping and per-turn student number tokens for deterministic guards
        turn_groups: List[int] = []
        student_turn_nums: List[set[str]] = []
        cur_grp = 0
        for idx, t in enumerate(results):
            role_tag = _normalize_role_tag(t.get("role"))
            if role_tag == "T" and _is_new_question_turn(t.get("transcript", "")):
                cur_grp += 1
            turn_groups.append(cur_grp)
            if role_tag != "T":
                student_turn_nums.append(_extract_number_tokens(t.get("transcript", "")))
            else:
                student_turn_nums.append(set())

        import requests

        for attempt in range(2):
            try:
                content, status_code, err_text = post_llm_chat_completion(
                    self.endpoint,
                    self.api_key,
                    self.model or "deepseek-flash",
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.0,
                    max_tokens=1024,
                    timeout=max(float(self.timeout), 120.0),
                    stream=True,
                    response_format={"type": "json_object"},
                    thinking_type="disabled",
                )

                if content is None:
                    logger.warning(f"[AsrCorrector] Attempt {attempt + 1} HTTP {status_code}: {(err_text or '')[:100]}")
                    continue

                if not content:
                    logger.warning(f"[AsrCorrector] Attempt {attempt + 1} empty content from {self.model}, retrying...")
                    continue

                corrected_list = _parse_json_corrections(content)
                if isinstance(corrected_list, list):
                    corr_map: Dict[int, str] = {}
                    for x in corrected_list:
                        if isinstance(x, dict) and "id" in x:
                            val = x.get("text", x.get("corrected", ""))
                            if isinstance(val, str) and val.strip():
                                cleaned_val = _strip_alt_annotation(val)
                                if cleaned_val:
                                    try:
                                        corr_map[int(x["id"])] = cleaned_val
                                    except (TypeError, ValueError):
                                        pass
                    for idx, t in enumerate(results, start=1):
                        tid = int(t.get("turn_id", idx))
                        new_val = corr_map.get(tid)
                        if not new_val:
                            continue
                        prev_t_txt = ""
                        for prv_r in reversed(results[: idx - 1]):
                            if _normalize_role_tag(prv_r.get("role")) == "T":
                                prev_t_txt = prv_r.get("transcript", "")
                                break
                        if not prev_t_txt:
                            prev_t_txt = str(t.get("teacher_prompt", "") or "")
                        next_t_txt = ""
                        for nxt_r in results[idx:]:
                            if _normalize_role_tag(nxt_r.get("role")) == "T":
                                next_t_txt = nxt_r.get("transcript", "")
                                break
                        g = turn_groups[idx - 1]
                        same_group_nums: set[str] = set()
                        other_nums: set[str] = set()
                        for j_idx, nset in enumerate(student_turn_nums):
                            if turn_groups[j_idx] == g:
                                same_group_nums |= nset
                            else:
                                other_nums |= nset
                        other_nums -= same_group_nums
                        if _is_plausible_correction(
                            t.get("transcript", ""),
                            new_val,
                            alt=t.get("alt_transcript", ""),
                            prev_teacher_text=prev_t_txt,
                            next_teacher_text=next_t_txt,
                            other_student_numbers=other_nums,
                        ):
                            spelled_val = normalize_letter_spelling(new_val, teacher_prompt=t.get("teacher_prompt"))
                            t["transcript"] = (
                                spelled_val if spelled_val is not None else _normalize_spoken_intro_name(new_val)
                            )
                    return results
            except requests.exceptions.Timeout as exc:
                logger.warning(f"[AsrCorrector] Attempt {attempt + 1} LLM timeout notice ({exc}).")
                break
            except Exception as exc:
                logger.warning(f"[AsrCorrector] Attempt {attempt + 1} LLM notice ({exc}).")

        return results
