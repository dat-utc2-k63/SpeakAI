"""
Simplified True-IELTS Speaking Evaluator for FC, LR, and GRA (1.0-9.0, 0.1 precision).

Architecture (post-simplification — zero LanguageTool / Java 17 / spaCy / wordfreq):
- Primary: ONE unified DeepSeek Flash examiner call assessing scorability (substantive
  vs phatic/noise) plus true official IELTS Speaking band scores (FC, LR, GRA) at
  conversation & per-turn granularity.
- Offline fallback: lightweight pure-Python linguistic heuristic (turn length, lexical
  diversity, hesitation/repetition, subordinate clauses, basic grammar indicators)
  calibrated to the SAME true-IELTS 1.0-9.0 scale.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from env_config import (
    DEFAULT_LLM_ENDPOINT,
    DEFAULT_LLM_MODEL,
    get_llm_api_key,
    get_secret,
)

# -------------------------------------------------------------
# IELTS Score Rounding: 1-decimal precision (configurable step)
# -------------------------------------------------------------
def round_ielts_score(
    score: float,
    step: float = 0.1,
    min_val: float = 1.0,
    max_val: float = 9.0,
) -> float:
    """Round an IELTS band score to `step` (default 0.1 precision) within [min_val, max_val]."""
    clamped = max(min_val, min(max_val, float(score)))
    if step <= 0 or abs(step - 0.1) < 1e-6:
        return round(clamped, 1)
    return round(round(clamped / step) * step, 1)


def round_to_half(score: float, min_val: float = 1.0, max_val: float = 9.0) -> float:
    """Legacy export alias kept for compatibility — now rounds to 0.1 precision."""
    return round_ielts_score(score, step=0.1, min_val=min_val, max_val=max_val)


def compute_ielts_overall(p: float, fc: float, lr: float, gra: float) -> float:
    """Arithmetic mean of the 4 IELTS Speaking criteria, 1-decimal precision."""
    return round_ielts_score((float(p) + float(fc) + float(lr) + float(gra)) / 4.0, step=0.1)


# Common English function words for pure-Python content-word ratio
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "about", "as",
    "and", "or", "but", "so", "do", "does", "did", "have", "has", "had",
    "uh", "um", "er", "erm", "oh", "ah", "hmm",
})

_CONNECTIVES = frozenset({
    "because", "since", "although", "though", "if", "when", "while", "before",
    "after", "which", "where", "who", "that", "than", "however", "also", "then",
})

_PLURAL_CARDINALS = frozenset({
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
})


def _tokenize_words(text: str) -> List[str]:
    return [w.lower().strip() for w in re.sub(r"[^\w\s']", " ", text or "").split() if w.strip()]


def _is_spelling_turn(text: str) -> bool:
    clean = (text or "").strip()
    words = _tokenize_words(clean)
    if not words:
        return False
    if all(len(w) == 1 for w in words) and len(words) >= 2:
        return True
    compact = re.sub(r"\s+", "", clean)
    return bool(re.match(r"^[A-Za-z](?:-[A-Za-z])+\.?$", compact))


# -------------------------------------------------------------
# 1. Lightweight Pure-Python Offline Fallback (True IELTS 1-9)
# -------------------------------------------------------------
def analyze_gra_nlp(text: str, nlp=None, lt=None) -> Dict[str, Any]:
    """Pure-Python syntactic & error signal estimator on TRUE IELTS 1.0-9.0 scale."""
    del nlp, lt  # Legacy unused kwargs kept for compatibility
    clean_text = (text or "").strip()
    words = _tokenize_words(clean_text)
    num_words = len(words)

    if num_words == 0:
        return {"gra": 1.0, "is_complete_clause": False, "num_subordinate": 0, "error_count": 0}

    if _is_spelling_turn(clean_text):
        return {"gra": 3.0, "is_complete_clause": False, "num_subordinate": 0, "error_count": 0}

    num_subordinate = sum(1 for w in words[:-1] if w in _CONNECTIVES)
    ends_with_connective = words[-1] in _CONNECTIVES
    has_pron_verb = bool(re.search(r"\b(?:i|you|we|they|he|she|it|my|there)(?:'[a-z]+|\s+\w+)", clean_text, re.I))
    has_finite_verb = bool(re.search(r"(?:\b(?:is|am|are|was|were|like|love|have|has|had|can|will|do|does|go|want|eat|drink|play|see|think|know|live|work|study|feel|look|make|get)\b|\b(?:it|he|she|that|there|what|who)'s\b|\bi'm\b|\b(?:we|you|they)'re\b)", clean_text, re.I))
    is_complete_clause = has_pron_verb and has_finite_verb and num_words >= 3

    # Basic spoken learner grammar error indicators (general, zero hardcoded names/items)
    errors = 0
    if re.search(r"\b(they|we|people|these|those|cats|dogs|apples|books)\s+(is|was)\b", clean_text, re.I):
        errors += 1
    if re.search(r"\bi\s+(is|are)\b", clean_text, re.I):
        errors += 1
    if re.search(r"\b(he|she|it)\s+don'?t\b", clean_text, re.I):
        errors += 1
    if re.search(r"\bmy\s+favou?rite\s+is\b", clean_text, re.I):
        errors += 1
    if re.search(r"\b\w{3,}s\s+because\s+it('?s|\s+is)\b", clean_text, re.I):
        errors += 1
    if ends_with_connective:
        errors += 1
    for i in range(len(words) - 1):
        if (words[i] in _PLURAL_CARDINALS or (words[i].isdigit() and int(words[i]) > 1)) and words[i + 1] in ("people",):
            continue
    # Base true-IELTS band driven by clause length, subordination, and accuracy
    if num_words <= 2:
        base_gra = 3.0
    elif not is_complete_clause:
        base_gra = 3.3
    elif num_subordinate >= 2 and num_words >= 15:
        base_gra = 6.2
    elif num_subordinate >= 1 and num_words >= 9:
        base_gra = 5.0
    elif num_subordinate >= 1 and num_words >= 5:
        base_gra = 4.2
    elif num_words >= 12:
        base_gra = 5.2
    elif num_words >= 7:
        base_gra = 4.4
    else:
        base_gra = 3.9

    gra = round_ielts_score(base_gra - 0.5 * min(3, errors))
    return {
        "gra": gra,
        "is_complete_clause": is_complete_clause,
        "num_subordinate": num_subordinate,
        "error_count": errors,
    }


def analyze_lr_nlp(text: str, nlp=None) -> Dict[str, Any]:
    """Pure-Python lexical range estimator on TRUE IELTS 1.0-9.0 scale."""
    del nlp  # Legacy unused kwarg kept for compatibility
    clean_text = (text or "").strip()
    words = _tokenize_words(clean_text)
    num_words = len(words)

    if num_words == 0:
        return {"lr": 1.0, "ttr": 0.0, "content_count": 0}
    if _is_spelling_turn(clean_text):
        return {"lr": 3.0, "ttr": 1.0, "content_count": 0}

    content = [w for w in words if w not in _STOPWORDS and len(w) > 1]
    ttr = len(set(words)) / max(1, num_words)
    long_words = sum(1 for w in set(content) if len(w) >= 7)

    if num_words <= 2:
        base_lr = 3.0
    elif num_words <= 5:
        base_lr = 3.4
    elif num_words <= 10:
        base_lr = 3.9 + min(0.4, 0.15 * long_words)
    elif num_words <= 20:
        base_lr = 4.8 + min(0.9, 0.25 * long_words)
    else:
        base_lr = 5.8 + min(1.5, 0.25 * long_words)

    if num_words >= 6 and ttr < 0.65:
        base_lr -= 0.4

    return {
        "lr": round_ielts_score(base_lr),
        "ttr": round(ttr, 2),
        "content_count": len(set(content)),
    }


def _estimate_fc_heuristic(
    text: str,
    duration_sec: float = 0.0,
    raw_flu: float = 7.0,
    *,
    pause_count: int = 0,
    max_pause_sec: float = 0.0,
) -> float:
    """Pure-Python Fluency & Coherence estimate on TRUE IELTS 1.0-9.0 scale."""
    clean = (text or "").strip()
    words = _tokenize_words(clean)
    n = len(words)
    if n == 0:
        return 1.0
    if _is_spelling_turn(clean):
        return 4.0

    has_filler = bool(re.search(r"\b(um|uh|er|erm)\b", clean, re.I)) or "..." in clean
    has_rep = any(words[k] == words[k + 1] for k in range(n - 1)) if n > 1 else False
    has_conn = any(w in _CONNECTIVES for w in words[:-1]) if n > 1 else False

    if n <= 2:
        fc = 3.2
    elif n <= 5:
        fc = 3.8
    elif n <= 10:
        fc = 4.4 if has_conn else 4.0
    elif n <= 20:
        fc = 5.2 if has_conn else 4.8
    else:
        fc = 6.2 if has_conn else 5.6

    # Gentle acoustic fluency adjustment from SpeechOcean762 (0-10)
    fc += 0.18 * (float(raw_flu) - 6.8)
    if has_filler:
        fc -= 0.4
    if has_rep:
        fc -= 0.3
    # Penalize genuine intra-turn pauses measured from Whisper word timestamps
    if max_pause_sec >= 1.5:
        fc -= 0.6
    elif max_pause_sec >= 0.85:
        fc -= 0.3
    if pause_count >= 2:
        fc -= 0.2
    if duration_sec > 3.5 and (n / duration_sec * 60.0) < 55.0:
        fc -= 0.4
    return round_ielts_score(fc)


# -------------------------------------------------------------
# 2. Single Batch LLM Call (TRUE Official IELTS Speaking Examiner)
# -------------------------------------------------------------
def call_single_llm_assessment(
    turns: List[Dict[str, Any]],
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 90,
) -> Dict[int, Dict[str, Any]]:
    """
    Evaluates scorability (substantive vs phatic/noise) plus TRUE official IELTS Speaking
    band scores (FC, LR, GRA on 1.0-9.0 with 0.1 precision) for ALL turns in ONE compact
    DeepSeek Flash API call.
    """
    endpoint = (
        endpoint
        or get_secret("DEFAULT_LLM_ENDPOINT")
        or get_secret("LLM_API_URL")
        or DEFAULT_LLM_ENDPOINT
    )
    model = (
        model
        or get_secret("DEFAULT_LLM_MODEL")
        or get_secret("LLM_MODEL")
        or DEFAULT_LLM_MODEL
    )
    api_key = api_key or get_llm_api_key() or get_secret("LLM_API_KEY")

    if not api_key:
        return {}

    items = []
    for t in turns:
        t_id = t.get("index", t.get("id", t.get("i", len(items) + 1)))
        txt = str(t.get("transcript") or t.get("text") or t.get("t") or "").strip()
        p_ann = str(t.get("pause_annotated") or "").strip()
        p_cnt = int(t.get("pause_count") or 0)
        p_max = float(t.get("max_pause_sec") or 0.0)
        wpm = float(t.get("speech_wpm") or 0.0)
        q = str(t.get("teacher_prompt") or "").strip()
        if txt:
            # Prefer pause_annotated ONLY when lexically consistent with final transcript
            use_text = txt
            if p_ann and "[pause" in p_ann:
                norm_t = re.sub(r"[^a-z0-9']+", " ", txt.lower()).strip()
                norm_p = re.sub(r"[^a-z0-9']+", " ", re.sub(r"\[pause[^\]]*\]", " ", p_ann).lower()).strip()
                if norm_t and norm_t == norm_p:
                    use_text = p_ann
            row: Dict[str, Any] = {"i": int(t_id), "a": use_text}
            if q:
                row["q"] = q
            if p_cnt > 0 or p_max >= 0.65:
                row["pauses"] = f"{max(1, p_cnt)}x (max {p_max:.1f}s)"
            if wpm > 0:
                row["wpm"] = int(round(wpm))
            items.append(row)

    if not items:
        return {}

    system_instruction = (
        "You are a strict, calibrated official IELTS Speaking Examiner scoring ESL learner turns on the TRUE IELTS Speaking scale (1.0-9.0, 1 decimal place).\n"
        "Input: [{\"i\":1,\"q\":\"teacher prompt\",\"a\":\"spoken learner answer\"}].\n"
        "IMPORTANT SPOKEN-TRANSCRIPT RULE: This is ASR-transcribed SPOKEN English. NEVER penalize capitalization, punctuation, spelling hyphens (e.g. 'S-O-P-H-I-A'), or digit formatting (e.g. '8' vs 'eight').\n"
        "PAUSE/TIMING & DISFLUENCY RULE: `[pause X.Xs]` markers, optional `pauses`/`wpm` fields, fillers ('uh','um','er','erm','hmm'), word/letter repetitions or false starts (e.g. 'I like like', 'D-D-U-C', 'K-H-A-A-O-A'), and short teacher re-prompts/scaffolding cues in `q` (when the examiner had to step in, repeat, or nudge the student after a pause or incomplete answer) MUST be penalized in FC (Fluency & Coherence), WITHOUT penalizing them as grammar errors in GRA or vocab errors in LR.\n"
        "1) Filter: set \"scorable\":false,\"skip_reason\":\"phatic\" ONLY for standalone social noise/greetings/closings/backchannels ('Hello.','Goodbye.','Thank you.','Nice.','Okay.','Mm-hmm.') that do NOT answer q. Keep ALL substantive answers scorable (including name intros, spellings, short numbers, clarification questions).\n"
        "2) TRUE IELTS Speaking Band Anchors (DO NOT inflate A1/A2 short memorized answers to 6.5-8.0!):\n"
        "   - 2.0-3.0 (Pre-A1/A1 minimal): Isolated words, incomplete/garbled fragments, cannot form basic sentences, or fails to answer.\n"
        "   - 3.0-4.5 (A1-A2 Elementary / Limited User): Short formulaic or memorized replies (3-10 words per turn, e.g. simple personal Q&A), little or no elaboration, noticeable pauses ('...'), fillers ('uh','um'), or self-repair/repetition. Basic high-frequency vocabulary repeated across turns. Simple SVO clauses with frequent basic errors (missing articles/plurals/to-be, pronoun mismatch, wrong word form, missing head noun). IMPORTANT: Even if a 4-word memorized sentence has NO grammar mistakes, in IELTS Speaking it achieves FC~4.0-4.5, LR~3.0-3.8, GRA~3.5-4.3 (NOT 7.0-8.0!) because there is zero elaboration, lexical range, or complex grammar.\n"
        "   - 5.0-6.0 (B1-B2 Modest/Competent User): Produces multi-clause or multi-sentence answers with some elaboration/reasons, moderate vocabulary range with occasional paraphrase, mixes simple and attempted complex structures with some errors.\n"
        "   - 6.5-7.5 (B2+-C1 Good User): Speaks at length with natural coherence markers, flexible vocabulary including less common/idiomatic expressions, frequent error-free complex sentences.\n"
        "   - 8.0-9.0 (C1+-C2 Expert User): Fully fluent, effortless, nuanced idiomatic vocabulary, full grammatical range and accuracy.\n"
        "3) Per-turn differentiation:\n"
        "   - Spelling turns (e.g. 'K-H-O-A.'): FC~3.5-4.5 (if fluent vs hesitant/self-corrected), LR~3.0, GRA~3.0.\n"
        "   - Accurate simple personal reply with zero hesitation: FC~4.2-4.8, LR~3.2-3.8, GRA~4.0-4.5.\n"
        "   - Reply with a 'because'/reason clause or multi-sentence detail: bump FC/LR/GRA upward meaningfully (e.g. 4.8-5.8 depending on length and accuracy).\n"
        "   - Reply with genuine spoken errors (missing article/plural, wrong verb/pronoun, omitted noun, wrong word class) or heavy pausing/false starts: pull the affected pillar down (e.g. GRA 2.5-3.8, FC 2.5-3.8).\n"
        "   - For LR, consider repetition across the conversation (repeating the exact same 'My favorite X is Y' template caps LR near ~3.2-3.8).\n"
        "Return JSON only (omit scorable on normal turns): {\"scores\":[{\"i\":1,\"fc\":4.2,\"lr\":3.3,\"gra\":4.0},{\"i\":2,\"scorable\":false,\"skip_reason\":\"phatic\"}]}"
    )

    prompt_user = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    from infer.asr_error_correction import post_llm_chat_completion

    for attempt in range(2):
        try:
            raw_content, status_code, err_text = post_llm_chat_completion(
                endpoint,
                api_key,
                model,
                [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt_user},
                ],
                temperature=0.0,
                max_tokens=1024,
                timeout=max(30.0, float(timeout)),
                stream=True,
                response_format={"type": "json_object"},
                thinking_type="disabled",
            )
            if raw_content is None:
                print(f"[LLM Evaluator] HTTP {status_code}: {(err_text or '')[:150]}")
                return {}

            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", raw_content.strip())
            cleaned = re.sub(r"\n?```$", "", cleaned).strip()

            def _extract_scores_list(obj: Any) -> Optional[List[Dict[str, Any]]]:
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
                if isinstance(obj, dict):
                    for key in ("scores", "items", "turns", "results", "data"):
                        val = obj.get(key)
                        if isinstance(val, list):
                            return [x for x in val if isinstance(x, dict)]
                    for val in obj.values():
                        if isinstance(val, list):
                            return [x for x in val if isinstance(x, dict)]
                return None

            parsed = None
            try:
                parsed = _extract_scores_list(json.loads(cleaned))
            except Exception:
                obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                if obj_match:
                    try:
                        parsed = _extract_scores_list(json.loads(obj_match.group(0)))
                    except Exception:
                        parsed = None
                if parsed is None:
                    arr_match = re.search(r"\[\s*\{.*\}\s*\]", cleaned, flags=re.DOTALL)
                    if arr_match:
                        try:
                            parsed = _extract_scores_list(json.loads(arr_match.group(0)))
                        except Exception:
                            parsed = None

            if parsed is None:
                objs = re.findall(r"\{[^{}]+\}", cleaned)
                salvaged = []
                for o in objs:
                    try:
                        item = json.loads(o)
                        if isinstance(item, dict) and ("i" in item or "id" in item):
                            salvaged.append(item)
                    except Exception:
                        pass
                if salvaged:
                    parsed = salvaged

            out: Dict[int, Dict[str, Any]] = {}
            if isinstance(parsed, list):
                for row in parsed:
                    idx = row.get("i", row.get("id"))
                    if idx is not None:
                        raw_scorable = row.get("scorable", True)
                        is_scorable = (
                            raw_scorable.strip().lower() not in ("false", "0", "no")
                            if isinstance(raw_scorable, str)
                            else bool(raw_scorable)
                        )
                        if not is_scorable:
                            out[int(idx)] = {
                                "scorable": False,
                                "skip_reason": str(row.get("skip_reason") or "non_substantive").strip() or "non_substantive",
                            }
                        else:
                            out[int(idx)] = {
                                "scorable": True,
                                "fc": round_ielts_score(float(row.get("fc", 4.0))),
                                "gra": round_ielts_score(float(row.get("gra", 4.0))),
                                "lr": round_ielts_score(float(row.get("lr", 3.5))),
                            }
            if out:
                return out
            print(f"[LLM Evaluator] Attempt {attempt + 1} empty parse ({model}), retrying...")
        except requests.exceptions.Timeout as exc:
            print(f"[LLM Evaluator] Attempt {attempt + 1} timeout ({model}): {exc}")
            break
        except Exception as exc:
            print(f"[LLM Evaluator] Attempt {attempt + 1} note ({model}): {exc}")
    return {}


# -------------------------------------------------------------
# 3. Conversation Linguistics Blending (1-decimal True IELTS)
# -------------------------------------------------------------
def evaluate_conversation_linguistics(
    turns: List[Dict[str, Any]],
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    precomputed_llm_results: Optional[Dict[int, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Holistically scores all turns of a conversation on the TRUE IELTS Speaking scale (0.1 precision):
    1. Exactly ONE batch DeepSeek Flash call to filter non-substantive turns and assess FC/LR/GRA.
    2. Pure-Python offline fallback when API key is unavailable or call fails.
    3. Combines with calibrated acoustic Pronunciation (PR) band from SpeechOcean762 + L2-MDD.
    """
    scored_turns = [t for t in turns if t.get("scored", True) and t.get("transcript")]

    if precomputed_llm_results is not None:
        llm_results = precomputed_llm_results
    else:
        llm_results = call_single_llm_assessment(
            scored_turns, endpoint=endpoint, model=model, api_key=api_key
        )

    turn_wc = {
        int(st.get("index", st.get("id", 0))): len((st.get("transcript") or "").strip().split())
        for st in scored_turns
    }
    non_substantive_ids = {
        int(k)
        for k, v in llm_results.items()
        if isinstance(v, dict) and v.get("scorable") is False and turn_wc.get(int(k), 0) <= 4
    }

    p_cont_vals = []
    for st in scored_turns:
        st_id = int(st.get("index", st.get("id", 0)))
        if st_id in non_substantive_ids:
            continue
        sc0 = st.get("scores") or {}
        pv0 = sc0.get("p_continuous", sc0.get("score_pronunciation", sc0.get("accuracy")))
        if pv0 is not None:
            p_cont_vals.append(float(pv0))
    spk_p_mean = (sum(p_cont_vals) / len(p_cont_vals)) if p_cont_vals else None

    for t in turns:
        if not t.get("scored", True) or not t.get("transcript"):
            continue

        tr = t["transcript"].strip()
        t_id = int(t.get("index", t.get("id", 0)))
        llm_turn = llm_results.get(t_id)

        if llm_turn and llm_turn.get("scorable") is False and len(tr.split()) <= 4:
            reason = str(llm_turn.get("skip_reason") or "non_substantive").strip() or "non_substantive"
            t["scored"] = False
            t["eligibility_reason"] = f"non_substantive:{reason}"
            t["scores"] = None
            t["overall"] = None
            t["words_detail"] = [{"word": w, "status": "neutral"} for w in tr.split() if w.strip()]
            continue

        sc = t.setdefault("scores", {})
        p_raw = float(sc.get("p_continuous", sc.get("score_pronunciation", sc.get("accuracy", 4.0))))
        if spk_p_mean is not None and len(p_cont_vals) >= 3:
            p = round_ielts_score(0.85 * p_raw + 0.15 * spk_p_mean)
        else:
            p = round_ielts_score(p_raw)

        fc_acoustic = float(sc.get("fc_acoustic", sc.get("score_fluency_coherence", sc.get("fluency", 4.0))))

        if (
            llm_turn
            and isinstance(llm_turn, dict)
            and all(k in llm_turn for k in ("fc", "lr", "gra"))
        ):
            final_gra = round_ielts_score(float(llm_turn["gra"]))
            final_lr = round_ielts_score(float(llm_turn["lr"]))
            final_fc = round_ielts_score(0.80 * float(llm_turn["fc"]) + 0.20 * fc_acoustic)
        else:
            final_gra = analyze_gra_nlp(tr)["gra"]
            final_lr = analyze_lr_nlp(tr)["lr"]
            final_fc = round_ielts_score(fc_acoustic)

        sc["score_pronunciation"] = p
        sc["score_fluency_coherence"] = final_fc
        sc["score_grammar"] = final_gra
        sc["score_lexical"] = final_lr
        sc["p"] = p
        sc["fc"] = final_fc
        sc["gra"] = final_gra
        sc["lr"] = final_lr
        sc["fluency"] = final_fc
        sc["context"] = final_fc
        sc["lexical"] = final_lr
        sc["grammar"] = final_gra

        ov = compute_ielts_overall(p, final_fc, final_lr, final_gra)
        sc["score_total"] = ov
        sc["overall"] = ov
        sc["total"] = ov
        t["scores"] = sc
        t["overall"] = ov

    return turns


# -------------------------------------------------------------
# 4. Unified LLM Q&A Grouping + Contextual True-IELTS Scoring
# -------------------------------------------------------------
_HESITATION_RE = re.compile(
    r"(\b(?:uh+|um+|er+|erm|hmm+)\b|\.{3}|\[pause|\b([a-z]{2,})\s+\2\b|\b([a-z])\s*-\s*\3\b)",
    re.I,
)


def _format_turn_text_for_llm(turn: Dict[str, Any]) -> str:
    txt = str(turn.get("transcript") or turn.get("text") or turn.get("t") or "").strip()
    p_ann = str(turn.get("pause_annotated") or "").strip()
    if p_ann and "[pause" in p_ann and txt:
        norm_t = re.sub(r"[^a-z0-9']+", " ", txt.lower()).strip()
        norm_p = re.sub(r"[^a-z0-9']+", " ", re.sub(r"\[pause[^\]]*\]", " ", p_ann).lower()).strip()
        if norm_t and norm_t == norm_p:
            return p_ann
    return txt


def build_dialogue_timeline(
    teacher_sentences: List[Dict[str, Any]],
    student_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Merge teacher and student turns using the EXACT same sort key as `_build_dialogue`
    in `infer/pipeline.py`, assigning 1-based `dialogue_turn_id` matching `dialogue.turns`.
    """
    combined: List[Dict[str, Any]] = []
    for s in teacher_sentences or []:
        combined.append({
            "role": "teacher",
            "speaker_index": int(s.get("index", 0) or 0),
            "start_sec": float(s.get("start_sec") or 0.0),
            "end_sec": float(s.get("end_sec") or 0.0),
            "transcript": str(s.get("transcript") or "").strip(),
            "eligible": False,
            "pause_count": int(s.get("pause_count", 0) or 0),
            "max_pause_sec": float(s.get("max_pause_sec", 0.0) or 0.0),
            "speech_wpm": float(s.get("speech_wpm", 0.0) or 0.0),
            "pause_annotated": str(s.get("pause_annotated") or ""),
        })
    for s in student_items or []:
        tr = str(s.get("transcript") or "").strip()
        is_elig = bool(s.get("eligible", s.get("scored", True))) and bool(tr)
        combined.append({
            "role": "student",
            "speaker_index": int(s.get("index", 0) or 0),
            "start_sec": float(s.get("start_sec") or 0.0),
            "end_sec": float(s.get("end_sec") or 0.0),
            "transcript": tr,
            "eligible": is_elig,
            "pause_count": int(s.get("pause_count", 0) or 0),
            "max_pause_sec": float(s.get("max_pause_sec", 0.0) or 0.0),
            "speech_wpm": float(s.get("speech_wpm", 0.0) or 0.0),
            "pause_annotated": str(s.get("pause_annotated") or ""),
        })

    combined.sort(key=lambda t: (float(t.get("start_sec") or 0.0), 0 if t["role"] == "teacher" else 1))
    for pos, item in enumerate(combined, start=1):
        item["dialogue_turn_id"] = pos
    return combined


def call_grouped_dialogue_assessment(
    dialogue_timeline: List[Dict[str, Any]],
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 90,
) -> Dict[str, Any]:
    """
    ONE unified DeepSeek Flash call that both:
      1) Groups chronological T/S turns into logical Q&A exchanges (pure turn-ID grouping,
         never editing or moving words between turns).
      2) Scores each scorable Q&A group on the TRUE IELTS Speaking scale (FC, LR, GRA, 1.0-9.0,
         0.1 precision) using the full exchange context including hesitations & teacher nudges.
    """
    endpoint = (
        endpoint
        or get_secret("DEFAULT_LLM_ENDPOINT")
        or get_secret("LLM_API_URL")
        or DEFAULT_LLM_ENDPOINT
    )
    model = (
        model
        or get_secret("DEFAULT_LLM_MODEL")
        or get_secret("LLM_MODEL")
        or DEFAULT_LLM_MODEL
    )
    api_key = api_key or get_llm_api_key() or get_secret("LLM_API_KEY")
    if not api_key or not dialogue_timeline:
        return {}

    payload_items: List[Dict[str, Any]] = []
    has_eligible_student = False
    for item in dialogue_timeline:
        role = str(item.get("role") or "student").lower()
        is_t = role == "teacher"
        txt = _format_turn_text_for_llm(item)
        if not txt:
            continue
        row: Dict[str, Any] = {
            "id": int(item["dialogue_turn_id"]),
            "r": "T" if is_t else "S",
            "t": txt,
        }
        if not is_t:
            if not item.get("eligible", True):
                row["eligible"] = False
            else:
                has_eligible_student = True
            p_cnt = int(item.get("pause_count") or 0)
            p_max = float(item.get("max_pause_sec") or 0.0)
            wpm = float(item.get("speech_wpm") or 0.0)
            if p_cnt > 0 or p_max >= 0.65:
                row["pauses"] = f"{max(1, p_cnt)}x (max {p_max:.1f}s)"
            if wpm > 0:
                row["wpm"] = int(round(wpm))
        payload_items.append(row)

    if not has_eligible_student:
        return {}

    system_instruction = (
        "You are a strict, calibrated official IELTS Speaking Examiner. Given a chronological ESL teacher-student dialogue "
        "(id=1-based turn ID, r='T' teacher / 'S' student, t=ASR-transcribed spoken text), perform TWO tasks in ONE JSON response:\n"
        "TASK 1 — PURE Q&A GROUPING:\n"
        "- Group consecutive turns belonging to ONE main teacher question/topic exchange into a group object.\n"
        "- Fields: q_ids (initiating main teacher question ID(s), [] if none), s_ids (ALL student turn ID(s) answering that question in chronological order), "
        "nudge_ids (any intervening teacher scaffolding/re-prompt/clarification/hint turn ID(s) that helped the student continue or complete the answer), "
        "has_hesitation (bool: true if student hesitated, asked for clarification, restarted, repeated words/letters, or used fillers like uh/um), "
        "has_nudge (bool: true if teacher stepped in to clarify, repeat, hint, or prompt before the student finished).\n"
        "- Example: T[9] 'What is your favorite fruit?' -> S[10] 'Fruit or food?' -> T[11] 'Fruit.' -> S[12] 'My favorite fruit is coconut.' "
        "=> ONE group: q_ids:[9], s_ids:[10,12], nudge_ids:[11], has_hesitation:true, has_nudge:true.\n"
        "- Example: T[5] 'How many people in your family?' -> S[6] \"Uh it's three three\" -> T[7] 'There are' -> S[8] 'There are three people in my family' "
        "=> ONE group: q_ids:[5], s_ids:[6,8], nudge_ids:[7], has_hesitation:true, has_nudge:true.\n"
        "- STRICT RULES: NEVER rewrite, merge, or move words between turns — return ONLY turn IDs. "
        "Every eligible 'S' turn (where eligible is not false) MUST appear in EXACTLY ONE group. "
        "Ignore 'S' turns with eligible:false. Do NOT merge distinct main questions (e.g. 'favorite fruit' vs 'favorite food') into one group. "
        "Standalone social greetings/closings/backchannels ('Bye','Goodbye','Thank you','Okay') that do not answer a question get their own group with \"scorable\":false,\"skip_reason\":\"phatic\".\n"
        "TASK 2 — CONTEXTUAL TRUE IELTS SPEAKING SCORING (1.0-9.0, 1 decimal place):\n"
        "- For each scorable group, evaluate ALL s_ids together WITH nudge_ids, pauses, fillers, and repetitions to score fc, lr, gra.\n"
        "- SPOKEN-TRANSCRIPT RULE: NEVER penalize capitalization, punctuation, spelling hyphens ('S-O-P-H-I-A'), or digit formatting ('8' vs 'eight').\n"
        "- DISFLUENCY & NUDGE RULE: Fillers ('uh','um','er','erm','hmm'), word/letter repetitions or false starts ('I like like','D-D-U-C','K-H-A-A-O-A'), "
        "incomplete fragments ('My favorite drink is','I six people','My fav'), clarification requests ('Fruit or food?'), pauses, and teacher nudges (has_nudge:true) "
        "MUST penalize FC substantially (typically FC 2.5-3.6 depending on severity) WITHOUT penalizing them as grammar errors in GRA or vocabulary errors in LR.\n"
        "- TRUE IELTS Band Anchors (DO NOT inflate A1/A2 short memorized answers to 6.5-8.0!):\n"
        "  * 2.0-3.0 (Pre-A1/A1 minimal): Isolated words, incomplete fragments, cannot form basic sentences.\n"
        "  * 3.0-4.5 (A1-A2 Elementary): Short formulaic replies (3-10 words), little/no elaboration, basic high-frequency vocabulary repeated across turns. "
        "A 4-word error-free memorized sentence gets FC~4.0-4.6, LR~3.0-3.8, GRA~3.5-4.3 (NOT 7.0+).\n"
        "  * 5.0-6.0 (B1-B2 Modest/Competent): Multi-clause/multi-sentence answers with reasons or elaboration.\n"
        "  * 6.5-7.5 (B2+-C1 Good): Speaks at length naturally with flexible vocabulary and complex grammar.\n"
        "  * 8.0-9.0 (C1+-C2 Expert): Fully fluent, idiomatic, near error-free.\n"
        "- Spelling turns (e.g. 'K-H-O-A'): FC~3.5-4.5 (lower if hesitant/self-corrected), LR~3.0, GRA~3.0.\n"
        "- Reason/because clauses bump FC/LR/GRA upward meaningfully (e.g. 4.6-5.8 depending on length/accuracy).\n"
        "- Genuine spoken grammar errors (missing article/plural/to-be, wrong pronoun/word form, omitted noun) pull GRA down (e.g. 2.5-3.8).\n"
        "- Repeating the same template ('My favorite X is Y') across the dialogue caps LR near ~3.2-3.8.\n"
        "Return JSON only (omit scorable on normal groups):\n"
        "{\"groups\":[{\"q_ids\":[9],\"s_ids\":[10,12],\"nudge_ids\":[11],\"has_hesitation\":true,\"has_nudge\":true,\"fc\":3.2,\"lr\":3.4,\"gra\":3.8},"
        "{\"q_ids\":[],\"s_ids\":[24],\"nudge_ids\":[],\"scorable\":false,\"skip_reason\":\"phatic\"}]}"
    )

    prompt_user = json.dumps(payload_items, ensure_ascii=False, separators=(",", ":"))
    from infer.asr_error_correction import post_llm_chat_completion

    for attempt in range(2):
        try:
            raw_content, status_code, err_text = post_llm_chat_completion(
                endpoint,
                api_key,
                model,
                [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt_user},
                ],
                temperature=0.0,
                max_tokens=2048,
                timeout=max(30.0, float(timeout)),
                stream=True,
                response_format={"type": "json_object"},
                thinking_type="disabled",
            )
            if raw_content is None:
                print(f"[LLM Grouped Evaluator] HTTP {status_code}: {(err_text or '')[:150]}")
                return {}

            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", raw_content.strip())
            cleaned = re.sub(r"\n?```$", "", cleaned).strip()

            def _extract_groups_list(obj: Any) -> Optional[List[Dict[str, Any]]]:
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
                if isinstance(obj, dict):
                    for key in ("groups", "qa_groups", "exchanges", "items", "data"):
                        val = obj.get(key)
                        if isinstance(val, list):
                            return [x for x in val if isinstance(x, dict)]
                    for val in obj.values():
                        if isinstance(val, list):
                            return [x for x in val if isinstance(x, dict)]
                return None

            parsed_groups = None
            try:
                parsed_groups = _extract_groups_list(json.loads(cleaned))
            except Exception:
                obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                if obj_match:
                    try:
                        parsed_groups = _extract_groups_list(json.loads(obj_match.group(0)))
                    except Exception:
                        parsed_groups = None

            if isinstance(parsed_groups, list) and parsed_groups:
                return {"groups": parsed_groups, "model": model}
            print(f"[LLM Grouped Evaluator] Attempt {attempt + 1} empty parse ({model}), retrying...")
        except requests.exceptions.Timeout as exc:
            print(f"[LLM Grouped Evaluator] Attempt {attempt + 1} timeout ({model}): {exc}")
            break
        except Exception as exc:
            print(f"[LLM Grouped Evaluator] Attempt {attempt + 1} note ({model}): {exc}")
    return {}


def _safe_int_list(raw: Any) -> List[int]:
    if not isinstance(raw, list):
        return []
    out: List[int] = []
    for x in raw:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def validate_and_normalize_qa_groups(
    raw_groups: Optional[List[Dict[str, Any]]],
    dialogue_timeline: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Strictly validate LLM Q&A groups against the real timeline:
      - Only valid, unique eligible student turn IDs are kept in `s_ids`.
      - Teacher IDs in `q_ids` (< max(s_ids)) and `nudge_ids` (<= max(s_ids), disjoint from `q_ids`).
      - Any teacher ID in `q_ids` that strictly falls between student turns is promoted to `nudge_ids`.
      - Any omitted eligible student turn is recovered as a standalone group (full fallback if empty).
      - Sorted chronologically by min(s_ids) with sequential `group_id = 1..M`.
    """
    by_id = {int(t["dialogue_turn_id"]): t for t in (dialogue_timeline or []) if "dialogue_turn_id" in t}
    teacher_ids = sorted(tid for tid, t in by_id.items() if t.get("role") == "teacher")
    teacher_set = set(teacher_ids)
    eligible_student_ids = sorted(
        tid for tid, t in by_id.items() if t.get("role") == "student" and t.get("eligible", True)
    )
    eligible_set = set(eligible_student_ids)

    seen_s: set[int] = set()
    normalized: List[Dict[str, Any]] = []

    for row in raw_groups or []:
        if not isinstance(row, dict):
            continue
        s_ids = sorted({sid for sid in _safe_int_list(row.get("s_ids")) if sid in eligible_set and sid not in seen_s})
        if not s_ids:
            continue
        seen_s.update(s_ids)
        min_s, max_s = s_ids[0], s_ids[-1]

        raw_q = sorted({qid for qid in _safe_int_list(row.get("q_ids")) if qid in teacher_set and qid < max_s})
        raw_n = sorted({nid for nid in _safe_int_list(row.get("nudge_ids")) if nid in teacher_set and nid <= max_s})

        # Promote teacher IDs strictly between student turns from q_ids to nudge_ids
        q_ids = [qid for qid in raw_q if qid < min_s]
        promoted_nudges = [qid for qid in raw_q if min_s < qid < max_s]
        q_set = set(q_ids)
        nudge_ids = sorted((set(raw_n) | set(promoted_nudges)) - q_set)

        raw_scorable = row.get("scorable", True)
        is_scorable = (
            raw_scorable.strip().lower() not in ("false", "0", "no")
            if isinstance(raw_scorable, str)
            else bool(raw_scorable)
        )
        skip_reason = str(row.get("skip_reason") or "").strip() if not is_scorable else ""

        student_text_joined = " ".join(str(by_id[sid].get("transcript") or "") for sid in s_ids)
        has_hes_auto = bool(_HESITATION_RE.search(student_text_joined))
        has_hesitation = bool(row.get("has_hesitation", False)) or has_hes_auto
        has_nudge = bool(row.get("has_nudge", False)) or bool(nudge_ids)

        llm_fc = llm_lr = llm_gra = None
        if is_scorable and all(k in row and row[k] is not None for k in ("fc", "lr", "gra")):
            try:
                llm_fc = round_ielts_score(float(row["fc"]))
                llm_lr = round_ielts_score(float(row["lr"]))
                llm_gra = round_ielts_score(float(row["gra"]))
            except (TypeError, ValueError):
                llm_fc = llm_lr = llm_gra = None

        normalized.append({
            "question_turn_ids": q_ids,
            "student_turn_ids": s_ids,
            "nudge_turn_ids": nudge_ids,
            "turn_ids": sorted(set(q_ids) | set(nudge_ids) | set(s_ids)),
            "has_nudge": has_nudge,
            "has_hesitation": has_hesitation,
            "scorable": is_scorable,
            "skip_reason": skip_reason or ("non_substantive" if not is_scorable else ""),
            "llm_fc": llm_fc,
            "llm_lr": llm_lr,
            "llm_gra": llm_gra,
        })

    # Recover any omitted eligible student turns as standalone groups
    missing_s = [sid for sid in eligible_student_ids if sid not in seen_s]
    for sid in missing_s:
        prev_t = [tid for tid in teacher_ids if tid < sid]
        q_ids = [prev_t[-1]] if prev_t else []
        s_txt = str(by_id[sid].get("transcript") or "")
        normalized.append({
            "question_turn_ids": q_ids,
            "student_turn_ids": [sid],
            "nudge_turn_ids": [],
            "turn_ids": sorted(set(q_ids) | {sid}),
            "has_nudge": False,
            "has_hesitation": bool(_HESITATION_RE.search(s_txt)),
            "scorable": True,
            "skip_reason": "",
            "llm_fc": None,
            "llm_lr": None,
            "llm_gra": None,
        })

    normalized.sort(key=lambda g: g["student_turn_ids"][0])
    for gid, grp in enumerate(normalized, start=1):
        grp["group_id"] = gid
    return normalized


def evaluate_grouped_conversation_linguistics(
    student_sentences: List[Dict[str, Any]],
    teacher_sentences: List[Dict[str, Any]],
    *,
    precomputed_grouped_llm: Optional[Dict[str, Any]] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Holistically groups and scores a 2-speaker conversation:
      - Preserves every individual sentence/turn in `student_sentences` unchanged in text/audio.
      - Scores FC/LR/GRA per Q&A group using full exchange context (hesitations + teacher nudges).
      - Computes word-weighted PR per Q&A group across its student turns.
      - Propagates `qa_group_id` and group FC/LR/GRA back onto child student turns for compatibility.
    """
    if not student_sentences:
        return student_sentences, []

    dialogue_timeline = build_dialogue_timeline(teacher_sentences or [], student_sentences)
    if precomputed_grouped_llm is not None:
        llm_payload = precomputed_grouped_llm
    else:
        llm_payload = call_grouped_dialogue_assessment(
            dialogue_timeline, endpoint=endpoint, model=model, api_key=api_key
        )

    raw_groups = (llm_payload or {}).get("groups") if isinstance(llm_payload, dict) else None
    norm_groups = validate_and_normalize_qa_groups(raw_groups, dialogue_timeline)

    # Map dialogue_turn_id -> original sentence dict reference
    combined_refs: List[Tuple[str, float, Dict[str, Any]]] = []
    for t_sent in teacher_sentences or []:
        combined_refs.append(("teacher", float(t_sent.get("start_sec") or 0.0), t_sent))
    for s_sent in student_sentences:
        combined_refs.append(("student", float(s_sent.get("start_sec") or 0.0), s_sent))
    combined_refs.sort(key=lambda item: (item[1], 0 if item[0] == "teacher" else 1))

    teacher_map: Dict[int, Dict[str, Any]] = {}
    student_map: Dict[int, Dict[str, Any]] = {}
    for pos, (role, _, ref) in enumerate(combined_refs, start=1):
        if role == "teacher":
            teacher_map[pos] = ref
        else:
            student_map[pos] = ref

    # Compute speaker-level PR mean across scorable groups (0.85/0.15 empirical shrinkage)
    def _is_group_phatic(g: Dict[str, Any]) -> bool:
        if g.get("scorable") is not False:
            return False
        total_w = sum(len((student_map[sid].get("transcript") or "").split()) for sid in g["student_turn_ids"] if sid in student_map)
        return total_w <= 4

    p_cont_vals: List[float] = []
    for g in norm_groups:
        if _is_group_phatic(g):
            continue
        for sid in g["student_turn_ids"]:
            s_obj = student_map.get(sid)
            if not s_obj:
                continue
            sc0 = s_obj.get("scores") or {}
            pv0 = sc0.get("p_continuous", sc0.get("score_pronunciation", sc0.get("accuracy")))
            if pv0 is not None:
                p_cont_vals.append(float(pv0))
    spk_p_mean = (sum(p_cont_vals) / len(p_cont_vals)) if p_cont_vals else None

    qa_groups_out: List[Dict[str, Any]] = []
    for g in norm_groups:
        gid = int(g["group_id"])
        q_ids = g["question_turn_ids"]
        s_ids = g["student_turn_ids"]
        n_ids = g["nudge_turn_ids"]
        t_ids = g["turn_ids"]

        question_text = " ".join(
            str(teacher_map[tid].get("transcript") or "").strip()
            for tid in q_ids
            if tid in teacher_map and str(teacher_map[tid].get("transcript") or "").strip()
        )
        s_texts = [
            str(student_map[sid].get("transcript") or "").strip()
            for sid in s_ids
            if sid in student_map and str(student_map[sid].get("transcript") or "").strip()
        ]
        combined_student_text = " ... ".join(s_texts)

        if _is_group_phatic(g):
            reason = str(g.get("skip_reason") or "non_substantive").strip() or "non_substantive"
            for sid in s_ids:
                s_obj = student_map.get(sid)
                if not s_obj:
                    continue
                tr = str(s_obj.get("transcript") or "").strip()
                s_obj["scored"] = False
                s_obj["eligibility_reason"] = f"non_substantive:{reason}"
                s_obj["scores"] = None
                s_obj["overall"] = None
                s_obj["qa_group_id"] = gid
                s_obj["words_detail"] = [{"word": w, "status": "neutral"} for w in tr.split() if w.strip()]
            qa_groups_out.append({
                "group_id": gid,
                "question_turn_ids": q_ids,
                "student_turn_ids": s_ids,
                "nudge_turn_ids": n_ids,
                "turn_ids": t_ids,
                "question_text": question_text,
                "combined_student_text": combined_student_text,
                "has_nudge": bool(g["has_nudge"]),
                "has_hesitation": bool(g["has_hesitation"]),
                "scored": False,
                "skip_reason": reason,
                "scores": None,
            })
            continue

        # Word-weighted PR and acoustic FC across child student turns
        total_w = 0
        weighted_p_sum = 0.0
        weighted_fc_ac_sum = 0.0
        turn_p_map: Dict[int, float] = {}
        for sid in s_ids:
            s_obj = student_map.get(sid)
            if not s_obj:
                continue
            tr = str(s_obj.get("transcript") or "").strip()
            w_i = max(1, len(tr.split()))
            sc = s_obj.get("scores") or {}
            p_raw = float(sc.get("p_continuous", sc.get("score_pronunciation", sc.get("accuracy", 4.0))))
            if spk_p_mean is not None and len(p_cont_vals) >= 3:
                p_i = round_ielts_score(0.85 * p_raw + 0.15 * spk_p_mean)
            else:
                p_i = round_ielts_score(p_raw)
            fc_ac_i = float(sc.get("fc_acoustic", sc.get("score_fluency_coherence", sc.get("fluency", 4.0))))
            turn_p_map[sid] = p_i
            total_w += w_i
            weighted_p_sum += p_i * w_i
            weighted_fc_ac_sum += fc_ac_i * w_i

        if total_w > 0:
            grp_p = round_ielts_score(weighted_p_sum / total_w)
            grp_fc_ac = weighted_fc_ac_sum / total_w
        else:
            grp_p = 4.0
            grp_fc_ac = 4.0

        if g["llm_fc"] is not None and g["llm_lr"] is not None and g["llm_gra"] is not None:
            final_fc = round_ielts_score(0.80 * float(g["llm_fc"]) + 0.20 * grp_fc_ac)
            final_lr = round_ielts_score(float(g["llm_lr"]))
            final_gra = round_ielts_score(float(g["llm_gra"]))
        else:
            joined_plain = " ".join(s_texts)
            final_gra = analyze_gra_nlp(joined_plain)["gra"]
            final_lr = analyze_lr_nlp(joined_plain)["lr"]
            final_fc = round_ielts_score(grp_fc_ac)

        grp_ov = compute_ielts_overall(grp_p, final_fc, final_lr, final_gra)
        grp_scores = {
            "p": grp_p,
            "fc": final_fc,
            "lr": final_lr,
            "gra": final_gra,
            "score_pronunciation": grp_p,
            "score_fluency_coherence": final_fc,
            "score_lexical": final_lr,
            "score_grammar": final_gra,
            "accuracy": grp_p,
            "fluency": final_fc,
            "context": final_fc,
            "lexical": final_lr,
            "grammar": final_gra,
            "score_total": grp_ov,
            "overall": grp_ov,
            "total": grp_ov,
        }

        for sid in s_ids:
            s_obj = student_map.get(sid)
            if not s_obj:
                continue
            sc = s_obj.setdefault("scores", {})
            p_i = turn_p_map.get(sid, grp_p)
            ov_i = compute_ielts_overall(p_i, final_fc, final_lr, final_gra)
            sc["score_pronunciation"] = p_i
            sc["score_fluency_coherence"] = final_fc
            sc["score_grammar"] = final_gra
            sc["score_lexical"] = final_lr
            sc["p"] = p_i
            sc["fc"] = final_fc
            sc["gra"] = final_gra
            sc["lr"] = final_lr
            sc["fluency"] = final_fc
            sc["context"] = final_fc
            sc["lexical"] = final_lr
            sc["grammar"] = final_gra
            sc["score_total"] = ov_i
            sc["overall"] = ov_i
            sc["total"] = ov_i
            s_obj["scores"] = sc
            s_obj["overall"] = ov_i
            s_obj["qa_group_id"] = gid

        qa_groups_out.append({
            "group_id": gid,
            "question_turn_ids": q_ids,
            "student_turn_ids": s_ids,
            "nudge_turn_ids": n_ids,
            "turn_ids": t_ids,
            "question_text": question_text,
            "combined_student_text": combined_student_text,
            "has_nudge": bool(g["has_nudge"]),
            "has_hesitation": bool(g["has_hesitation"]),
            "scored": True,
            "skip_reason": "",
            "scores": grp_scores,
        })

    return student_sentences, qa_groups_out
