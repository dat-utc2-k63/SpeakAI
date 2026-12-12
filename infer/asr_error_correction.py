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


TIMELINE_SYSTEM_PROMPT = """English ASR post-editor for Teacher (T) and ESL Student (S) lines ("id|T or S|text").
Use full dialogue context (T questions, recaps, and S adjacent turns) to fix ONLY clear Whisper acoustic errors:
- Teacher-echo repair: if S has a garbled/nonsensical span (or heavily garbled line) and the following T turn directly echoes/recaps what S said (e.g. "you like X because Y"), reconstruct only the corrupted span from phonetic clues + T's echo while keeping S's learner grammar.
- One-way name-from-spelling: NEVER rewrite a letter-by-letter spelling turn (e.g. "D-U-C.") to match a spoken name. Conversely, when S says "My name is <X>" and immediately answers a spelling question with a clean letter spelling (e.g. "D-U."), replace "<X>" with that spelled name (capitalized) if "<X>" is an accent/phonetic ASR variant of it.
- Strict phonetic minimal-pair repair: ONLY replace an impossible/out-of-category word (or impossible duplicate clarification "X or X?") when the fix is BOTH contextually required AND closely phonetically similar to the ASR words. NEVER substitute an unrelated word that does not sound similar, and NEVER invent or guess an unmentioned number or age.
Preserve ALL genuine learner grammar/vocab errors (missing a/an, missing -s, S-V/pronoun mismatch, "My favorite is X", bare adj objects, "..." pauses, plausible word confusions). Never paraphrase or expand.
Return JSON of changed turns only: {"corrections":[{"id":1,"text":"..."}]}"""

SEQUENCE_SYSTEM_PROMPT = """English ASR post-editor for [{"id":1,"q":"optional","a":"transcript"}].
Use q and context to fix ONLY clear Whisper acoustic errors, homophones, and letter spellings ("A-N-N-A.").
Preserve ALL learner grammar/vocab errors (missing a/an, missing -s, S-V errors, "..." pauses); never paraphrase or expand.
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


def _is_plausible_correction(orig: str, cand: str) -> bool:
    """Reject empty, explanatory, or runaway LLM rewrites while permitting short homophone/spelling fixes."""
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

    def correct_turns(self, turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Correct an entire dialogue timeline (or turn sequence) in one API call without hardcoded bias."""
        if not turns:
            return []

        results = []
        for idx, t in enumerate(turns, start=1):
            item = dict(t)
            raw = t.get("raw_transcript", t.get("transcript", t.get("t", "")))
            tp = t.get("teacher_prompt", "")
            det = deterministic_clean_transcript(raw, tp)
            item["turn_id"] = int(t.get("turn_id", idx))
            item["raw_transcript"] = raw
            item["transcript"] = det
            results.append(item)

        if not self.enable_llm or not self.api_key or not self.endpoint:
            return results

        is_timeline = any(_normalize_role_tag(t.get("role")) is not None for t in results)
        timeline_lines: List[str] = []
        items_payload = []
        for idx, t in enumerate(results, start=1):
            tid = int(t.get("turn_id", idx))
            txt = (t.get("transcript") or t.get("raw_transcript") or "").strip().replace("\n", " ")
            if not txt:
                continue
            if is_timeline:
                role_tag = _normalize_role_tag(t.get("role")) or "S"
                timeline_lines.append(f"{tid}|{role_tag}|{txt}")
            else:
                row: Dict[str, Any] = {"id": tid, "a": txt}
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
                                try:
                                    corr_map[int(x["id"])] = val.strip()
                                except (TypeError, ValueError):
                                    pass
                    for idx, t in enumerate(results, start=1):
                        tid = int(t.get("turn_id", idx))
                        new_val = corr_map.get(tid)
                        if new_val and _is_plausible_correction(t.get("transcript", ""), new_val):
                            spelled_val = normalize_letter_spelling(new_val, teacher_prompt=t.get("teacher_prompt"))
                            t["transcript"] = spelled_val if spelled_val is not None else new_val
                    return results
            except requests.exceptions.Timeout as exc:
                logger.warning(f"[AsrCorrector] Attempt {attempt + 1} LLM timeout notice ({exc}).")
                break
            except Exception as exc:
                logger.warning(f"[AsrCorrector] Attempt {attempt + 1} LLM notice ({exc}).")

        return results
