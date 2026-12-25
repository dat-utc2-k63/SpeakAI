"""Benchmark & Evaluation Harness for `test-audio/data_AI_Speaking`.

Supports:
  1. `--mode llm-only` (default): Fast evaluation of DeepSeek V4.1 Flash prompts + NLP blending
     against 5 ground-truth scoring sheets (Du, Duc, Khoa, Sophia, Vinh) or cached acoustic output.
  2. `--mode full`: End-to-end audio pipeline (speaker embedding extraction from `audio_tung_nguoi`,
     two-speaker diarization on `audio_2_nguoi`, Whisper ASR + ASR correction, WavLM+L2-MDD acoustic
     scoring, and DeepSeek V4.1 Flash scoring), caching intermediate outputs for rapid iteration.
  3. `--eval-feedback`: Validates Vietnamese examiner dialogue feedback JSON and checks that no
     teacher turns are flagged as student grammar errors.
  4. `--dry-run`: Verifies ground-truth JSON, all audio/doc file paths, and LLM config offline.
"""

from __future__ import annotations

import argparse
import copy
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_GT_PATH = REPO_ROOT / "tests" / "ielts_speaking_evaluation_summary.json"
DEFAULT_CACHE_PATH = REPO_ROOT / "tests" / "cache" / "full_pipeline_cache.json"

_DEFAULT_TEACHER_VOICE = "test-audio/data_AI_Speaking/audio_tung_nguoi/teacher.mp3"
_STUDENT_META: Dict[str, Dict[str, str]] = {
    "Du": {
        "student_voice": "test-audio/data_AI_Speaking/audio_tung_nguoi/Du 9s.mp3",
        "profile_name": "Du",
        "source_doc": "test-audio/data_AI_Speaking/cham_diem/Du.docx",
    },
    "Duc": {
        "student_voice": "test-audio/data_AI_Speaking/audio_tung_nguoi/Văn Đức 9s.mp3",
        "profile_name": "Văn Đức",
        "source_doc": "test-audio/data_AI_Speaking/cham_diem/Đức.docx",
    },
    "Khoa": {
        "student_voice": "test-audio/data_AI_Speaking/audio_tung_nguoi/Khoa 9s.mp3",
        "profile_name": "Khoa",
        "source_doc": "test-audio/data_AI_Speaking/cham_diem/Khoa.pdf",
    },
    "Sophia": {
        "student_voice": "test-audio/data_AI_Speaking/audio_tung_nguoi/Sophia 9s.mp3",
        "profile_name": "Nguyễn Thị Trúc Anh",  # Verify unrelated English nickname 'Sophia' is NOT overwritten
        "source_doc": "test-audio/data_AI_Speaking/cham_diem/Sophia.pdf",
    },
    "Vinh": {
        "student_voice": "test-audio/data_AI_Speaking/audio_tung_nguoi/Công Vinh 9s..mp3",
        "profile_name": "Công Vinh",
        "source_doc": "test-audio/data_AI_Speaking/cham_diem/Vinh.pdf",
    },
}


def _round_to_tenth(val: float, lo: float = 1.0, hi: float = 9.0) -> float:
    clamped = max(lo, min(hi, float(val)))
    return round(clamped, 1)


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9']+", " ", (s or "").lower()).strip()


def _text_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _load_ground_truth(gt_path: Path, selected_ids: Optional[List[str]]) -> Dict[str, Any]:
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    if "teacher_voice" in raw and raw.get("students") and "turns" in raw["students"][0]:
        data = raw
    else:
        students_norm: List[Dict[str, Any]] = []
        for st in raw.get("students") or []:
            sname = str(st.get("student_name") or "").strip()
            meta = _STUDENT_META.get(sname, {})
            cs = st.get("criteria_scores") or {}
            fc = round(float(cs.get("FC", 0.0)), 2)
            lr = round(float(cs.get("LR", 0.0)), 2)
            gra = round(float(cs.get("GRA", 0.0)), 2)
            pr = round(float(cs.get("PR", 0.0)), 2)
            ov = round((fc + lr + gra + pr) / 4.0, 2)
            turns: List[Dict[str, Any]] = []
            for se in st.get("sentence_evaluations") or []:
                sc = se.get("scores") or {}
                turns.append({
                    "stt": int(se.get("index", len(turns) + 1)),
                    "teacher_prompt": str(se.get("question") or "").strip(),
                    "transcript": str(se.get("student_response") or "").strip(),
                    "fc": float(sc.get("FC", fc)),
                    "lr": float(sc.get("LR", lr)),
                    "gra": float(sc.get("GRA", gra)),
                    "p": float(sc.get("PR", pr)),
                })
            students_norm.append({
                "id": sname,
                "name": sname,
                "profile_name": meta.get("profile_name", sname),
                "dialogue_audio": f"test-audio/data_AI_Speaking/audio_2_nguoi/{st.get('audio_file', sname + '.mp3')}",
                "student_voice": meta.get("student_voice", ""),
                "source_doc": meta.get("source_doc", ""),
                "summary": {"fc": fc, "lr": lr, "gra": gra, "p": pr, "overall": ov},
                "turns": turns,
            })
        data = {"teacher_voice": _DEFAULT_TEACHER_VOICE, "students": students_norm}

    if selected_ids:
        wanted = {s.strip().lower() for s in selected_ids if s.strip()}
        data["students"] = [
            st for st in data["students"]
            if st["id"].lower() in wanted or st["name"].lower() in wanted
        ]
    return data


def _preflight_llm_config() -> Tuple[str, str, str]:
    import env_config

    endpoint = env_config.get_secret("DEFAULT_LLM_ENDPOINT", env_config.DEFAULT_LLM_ENDPOINT)
    model = env_config.get_secret("DEFAULT_LLM_MODEL", env_config.DEFAULT_LLM_MODEL)
    api_key = env_config.get_llm_api_key()

    if not api_key:
        print(
            "[ERROR] Chưa cấu hình LLM_API_KEY / DEEPSEEK_API_KEY trong .env.\n"
            "Vui lòng thêm API key chính chủ DeepSeek (dạng sk-...) vào file .env rồi chạy lại.",
            file=sys.stderr,
        )
        sys.exit(2)

    if "api.deepseek.com" in endpoint.lower() and api_key.startswith("sk_"):
        print(
            "[ERROR] LLM_API_KEY trong .env vẫn đang dùng định dạng key cũ (prefix sk_... của revidapi),\n"
            f"trong khi endpoint đã chuyển sang {endpoint} (model: {model}).\n"
            "Vui lòng dán API key chính chủ từ platform.deepseek.com (dạng sk-...) vào .env rồi chạy lại.",
            file=sys.stderr,
        )
        sys.exit(2)

    return endpoint, model, api_key


def _extract_speaker_embedding(audio_path: Path, embedder) -> Any:
    import numpy as np
    from speaker_diarize.audio_io import load_audio
    from speaker_diarize.denoise import denoise_with_deepfilternet, level_audio_to_target
    from speaker_diarize.segmentation import RmsVad, SlidingWindowBuffer

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ref_16k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        waveform, sr = load_audio(str(wav_path))
        waveform, sr = denoise_with_deepfilternet(waveform, sr)
        waveform = level_audio_to_target(waveform, sr)

        vad = RmsVad(threshold_db=-42.0)
        buf = SlidingWindowBuffer(window_sec=1.5, step_sec=0.5)
        speech_windows = [w.audio for w in buf.iter_windows(waveform) if vad.is_speech(w.audio)]
        if speech_windows and hasattr(embedder, "embed_batch"):
            embs = embedder.embed_batch(speech_windows)
            if embs:
                emb = np.mean(embs, axis=0).astype(np.float32)
                norm = float(np.linalg.norm(emb))
                if norm > 0:
                    emb = emb / norm
                return emb
        return embedder.embed(waveform, sr)


def _align_predicted_turns(
    pred_turns: List[Dict[str, Any]],
    gt_turns: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], float]]:
    """Order-preserving DP/greedy alignment from predicted turns to ground-truth turns."""
    m, n = len(gt_turns), len(pred_turns)
    if m == 0 or n == 0:
        return [(gt, None, 0.0) for gt in gt_turns]

    # Simple DP maximizing sum of text similarities while preserving chronological order
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    choice = [[0] * (n + 1) for _ in range(m + 1)]  # 1: match(i-1, j-1), 2: skip gt, 3: skip pred
    sim_mat = [
        [_text_similarity(gt_turns[i]["transcript"], pred_turns[j].get("transcript", "")) for j in range(n)]
        for i in range(m)
    ]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match_score = dp[i - 1][j - 1] + sim_mat[i - 1][j - 1] + 0.05
            skip_gt = dp[i - 1][j]
            skip_pred = dp[i][j - 1]
            if match_score >= skip_gt and match_score >= skip_pred:
                dp[i][j] = match_score
                choice[i][j] = 1
            elif skip_gt >= skip_pred:
                dp[i][j] = skip_gt
                choice[i][j] = 2
            else:
                dp[i][j] = skip_pred
                choice[i][j] = 3

    matched: Dict[int, Tuple[Dict[str, Any], float]] = {}
    i, j = m, n
    while i > 0 and j > 0:
        if choice[i][j] == 1:
            sim = sim_mat[i - 1][j - 1]
            if sim >= 0.25:
                matched[i - 1] = (pred_turns[j - 1], sim)
            i -= 1
            j -= 1
        elif choice[i][j] == 2:
            i -= 1
        else:
            j -= 1

    aligned: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], float]] = []
    for idx, gt in enumerate(gt_turns):
        pred_pair = matched.get(idx)
        if pred_pair:
            aligned.append((gt, pred_pair[0], pred_pair[1]))
        else:
            aligned.append((gt, None, 0.0))
    return aligned


def _build_dialogue_feedback_prompt(
    dialogue_turns: List[Dict[str, Any]],
    scores: Dict[str, float],
    qa_groups: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    sys_prompt = (
        "Giám khảo IELTS Speaking (điểm PR/FC/LR/GRA đã có sẵn, KHÔNG chấm lại). "
        "CHỈ đánh giá lượt S (KHÔNG bắt lỗi T). turn_index khớp ĐÚNG số đứng trước '.S:' (KHÔNG dùng số thứ tự nhóm); error_text trích nguyên văn từ S (không lỗi -> []). "
        "QUY TẮC VĂN NÓI BẮT BUỘC: Đây là bản chép lời NÓI (ASR transcript). TUYỆT ĐỐI KHÔNG bắt lỗi và KHÔNG nhận xét về viết hoa/viết thường, "
        "dấu câu (dấu chấm, dấu phẩy, dấu chấm hỏi, dấu ba chấm), khoảng trắng, dấu gạch nối đánh vần (S-O-P-H-I-A), hay cách viết số (8 vs eight). "
        "KHÔNG quy từ đệm (uh, um, er, erm, hmm), lặp từ/lặp chữ hoặc tự sửa lời (ví dụ 'I like like', 'D-D-U-C', 'K-H-A-A-O-A') thành lỗi ngữ pháp trong grammar_errors — đây là lỗi độ trôi chảy (FC). "
        "Trong conversation_summary và communication_tips, hãy nhận xét rõ về ngập ngừng, từ đệm, lặp từ và các lượt giáo viên (T) phải xen vào nhắc/hỏi lại/gợi ý ngắn để học viên hoàn thành câu (nếu có). "
        "CHỈ đưa vào grammar_errors những lỗi ngữ pháp văn nói thật sự (thiếu mạo từ/số nhiều/động từ to-be, sai hòa hợp chủ-vị/đại từ, sai từ loại, thiếu chủ ngữ/động từ).\n"
        "Trả JSON:\n"
        "{\"conversation_summary\":\"<2-4 câu VI ngắn gọn, khách quan theo 4 tiêu chí IELTS (FC, LR, GRA, PR), tập trung điểm mạnh và lỗi nói thực tế>\","
        "\"grammar_errors\":[{\"turn_index\":1,\"error_text\":\"...\",\"fix\":\"...\",\"explanation\":\"<ngắn VI>\"}],"
        "\"communication_tips\":[\"<gợi ý luyện nói VI 1>\",\"<gợi ý luyện nói VI 2>\"],"
        "\"better_dialogue_expressions\":[\"<câu mẫu EN 1>\",\"<câu mẫu EN 2>\"]}"
    )

    def _fmt(turn: Dict[str, Any], idx: int) -> str:
        tag = "T" if turn.get("role") == "teacher" else "S"
        return f"{idx}.{tag}: {turn.get('transcript', '').strip()}"

    if qa_groups:
        covered = set()
        blocks = []
        for grp in qa_groups:
            valid_ids = [int(i) for i in (grp.get("turn_ids") or []) if 1 <= int(i) <= len(dialogue_turns)]
            if not valid_ids:
                continue
            covered.update(valid_ids)
            tags = []
            if grp.get("has_nudge"):
                tags.append("GV nhắc")
            if grp.get("has_hesitation"):
                tags.append("Ngập ngừng")
            if grp.get("scored") is False:
                tags.append("Không chấm")
            header = f"[Trao đổi" + (f" | {', '.join(tags)}" if tags else "") + "]"
            blocks.append("\n".join([header] + [_fmt(dialogue_turns[i - 1], i) for i in valid_ids]))
        leftovers = [_fmt(turn, idx) for idx, turn in enumerate(dialogue_turns, start=1) if idx not in covered]
        if leftovers:
            blocks.append("\n".join(["[Khác]"] + leftovers))
        body = "\n\n".join(blocks)
    else:
        body = "\n".join(_fmt(turn, idx) for idx, turn in enumerate(dialogue_turns, start=1))

    score_line = (
        f"Scores(1-9): PR={scores['p']:.1f}, FC={scores['fc']:.1f}, "
        f"LR={scores['lr']:.1f}, GRA={scores['gra']:.1f}, OV={scores['overall']:.1f}"
    )
    return sys_prompt, body + "\n" + score_line


_SPOKEN_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_FMT_NITPICK_RE = re.compile(
    r"(viết\s*hoa|chữ\s*hoa|viết\s*thường|dấu\s*câu|dấu\s*chấm|dấu\s*phẩy|dấu\s*hỏi|dấu\s*chấm\s*than|dấu\s*gạch\s*nối|dấu\s*ba\s*chấm|khoảng\s*trắng|capitaliz|uppercase|lowercase|punctuation|hyphen|question\s*mark|period|full\s*stop|comma)",
    re.I,
)


def _norm_spoken_cmp(s: str) -> str:
    toks = re.sub(r"[^a-z0-9'\s]+", " ", (s or "").lower()).split()
    return " ".join(_SPOKEN_NUM_WORDS.get(t, t) for t in toks)


def _run_feedback_check(
    endpoint: str,
    model: str,
    api_key: str,
    dialogue_turns: List[Dict[str, Any]],
    scores: Dict[str, float],
    qa_groups: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from infer.asr_error_correction import post_llm_chat_completion

    sys_prompt, user_prompt = _build_dialogue_feedback_prompt(dialogue_turns, scores, qa_groups=qa_groups)
    content, status, err = post_llm_chat_completion(
        endpoint,
        api_key,
        model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=2048,
        timeout=60.0,
        stream=False,
        response_format={"type": "json_object"},
        thinking_type="disabled",
    )
    if content is None:
        return {"ok": False, "error": f"HTTP {status}: {err}"}
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return {"ok": False, "error": f"Invalid JSON: {exc}"}

    required_keys = {"conversation_summary", "grammar_errors", "communication_tips", "better_dialogue_expressions"}
    missing = sorted(required_keys - set(parsed.keys()))
    teacher_line_indices = {
        idx for idx, turn in enumerate(dialogue_turns, start=1) if turn.get("role") == "teacher"
    }
    raw_errors = parsed.get("grammar_errors") or []
    flagged_teacher = [
        e for e in raw_errors
        if isinstance(e, dict) and e.get("turn_index") in teacher_line_indices
    ]
    fmt_nitpicks = [
        e for e in raw_errors
        if isinstance(e, dict) and (
            (_norm_spoken_cmp(e.get("error_text", "")) and _norm_spoken_cmp(e.get("error_text", "")) == _norm_spoken_cmp(e.get("fix", "")))
            or _FMT_NITPICK_RE.search(str(e.get("explanation", "")))
        )
    ]
    summary_fmt_nitpick = bool(_FMT_NITPICK_RE.search(str(parsed.get("conversation_summary", ""))))
    return {
        "ok": len(missing) == 0 and len(flagged_teacher) == 0 and len(fmt_nitpicks) == 0 and not summary_fmt_nitpick,
        "missing_keys": missing,
        "flagged_teacher_errors": flagged_teacher,
        "formatting_nitpicks": fmt_nitpicks,
        "summary_has_formatting_nitpick": summary_fmt_nitpick,
        "grammar_errors_count": len(raw_errors),
        "conversation_summary": parsed.get("conversation_summary", ""),
    }


def _evaluate_student_llm_only(
    student: Dict[str, Any],
    endpoint: str,
    model: str,
    api_key: str,
    cached_student: Optional[Dict[str, Any]] = None,
    eval_feedback: bool = False,
) -> Dict[str, Any]:
    from infer.hybrid_nlp_scorer import call_single_llm_assessment, evaluate_conversation_linguistics

    gt_turns = student["turns"]
    gt_by_stt = {int(t["stt"]): t for t in gt_turns}

    if cached_student:
        turns_input = copy.deepcopy(cached_student["student_turns"])
    else:
        turns_input = []
        for t in gt_turns:
            turns_input.append({
                "index": int(t["stt"]),
                "transcript": t["transcript"],
                "teacher_prompt": t.get("teacher_prompt", ""),
                "scored": True,
                "scores": {
                    "p_continuous": float(t["p"]),
                    "score_pronunciation": float(t["p"]),
                    "fc_acoustic": float(t["fc"]),
                    "fluency": float(t["fc"]),
                },
            })

    t0 = time.perf_counter()
    llm_raw = call_single_llm_assessment(
        turns_input,
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        timeout=90,
    )
    blended_turns = evaluate_conversation_linguistics(
        copy.deepcopy(turns_input),
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        precomputed_llm_results=llm_raw,
    )
    elapsed = time.perf_counter() - t0

    turn_results = []
    filtered_unscored = []
    if cached_student:
        scorable_blended = [bt for bt in blended_turns if bt.get("scored", True) and bt.get("scores")]
        for bt in blended_turns:
            if not bt.get("scored", True) or not bt.get("scores"):
                filtered_unscored.append({
                    "stt": bt.get("index"),
                    "transcript": bt.get("transcript", ""),
                    "reason": bt.get("eligibility_reason", "unscored"),
                })
        aligned = _align_predicted_turns(scorable_blended, gt_turns)
        raw_by_idx = {int(k): v for k, v in llm_raw.items()}
        for gt, pred, sim in aligned:
            if pred is None:
                continue
            pred_idx = int(pred.get("index", 0))
            sc = pred.get("scores") or {}
            raw = raw_by_idx.get(pred_idx, {})
            pred_p = float(sc.get("p", gt["p"]))
            pred_fc = float(sc.get("fc", 7.0))
            pred_lr = float(sc.get("lr", 7.0))
            pred_gra = float(sc.get("gra", 7.0))
            pred_ov = float(sc.get("overall", round((pred_p + pred_fc + pred_lr + pred_gra) / 4.0, 1)))
            turn_results.append({
                "stt": int(gt["stt"]),
                "gt_transcript": gt["transcript"],
                "pred_transcript": pred.get("transcript", ""),
                "text_sim": round(sim, 3),
                "gt": {"fc": gt["fc"], "lr": gt["lr"], "gra": gt["gra"], "p": gt["p"]},
                "raw_llm": raw,
                "pred": {"fc": pred_fc, "lr": pred_lr, "gra": pred_gra, "p": pred_p, "overall": pred_ov},
            })
    else:
        for bt in blended_turns:
            stt = int(bt["index"])
            if not bt.get("scored", True) or not bt.get("scores"):
                filtered_unscored.append({
                    "stt": stt,
                    "transcript": bt.get("transcript", ""),
                    "reason": bt.get("eligibility_reason", "unscored"),
                })
                continue
            gt = gt_by_stt[stt]
            sc = bt.get("scores") or {}
            raw = llm_raw.get(stt, {})
            pred_p = float(sc.get("p", gt["p"]))
            pred_fc = float(sc.get("fc", 7.0))
            pred_lr = float(sc.get("lr", 7.0))
            pred_gra = float(sc.get("gra", 7.0))
            pred_ov = float(sc.get("overall", round((pred_p + pred_fc + pred_lr + pred_gra) / 4.0, 1)))
            turn_results.append({
                "stt": stt,
                "gt_transcript": gt["transcript"],
                "pred_transcript": bt["transcript"],
                "text_sim": 1.0,
                "gt": {"fc": gt["fc"], "lr": gt["lr"], "gra": gt["gra"], "p": gt["p"]},
                "raw_llm": raw,
                "pred": {"fc": pred_fc, "lr": pred_lr, "gra": pred_gra, "p": pred_p, "overall": pred_ov},
            })

    summary_pred = _aggregate_student_summary(turn_results)
    feedback_check = None
    if eval_feedback:
        if cached_student and cached_student.get("dialogue"):
            dialogue = cached_student["dialogue"]
        else:
            dialogue = []
            for t in gt_turns:
                if t.get("teacher_prompt"):
                    dialogue.append({"role": "teacher", "transcript": t["teacher_prompt"]})
                dialogue.append({"role": "student", "transcript": t["transcript"]})
        feedback_check = _run_feedback_check(endpoint, model, api_key, dialogue, summary_pred)

    return {
        "id": student["id"],
        "name": student["name"],
        "elapsed_sec": round(elapsed, 2),
        "llm_returned_turns": len(llm_raw),
        "expected_turns": len(gt_turns),
        "gt_summary": student["summary"],
        "pred_summary": summary_pred,
        "turns": turn_results,
        "filtered_unscored": filtered_unscored,
        "feedback_check": feedback_check,
    }


def _aggregate_student_summary(turn_results: List[Dict[str, Any]]) -> Dict[str, float]:
    if not turn_results:
        return {"fc": 0.0, "lr": 0.0, "gra": 0.0, "p": 0.0, "overall": 0.0}
    n = len(turn_results)
    fc = round(sum(r["pred"]["fc"] for r in turn_results) / n, 1)
    lr = round(sum(r["pred"]["lr"] for r in turn_results) / n, 1)
    gra = round(sum(r["pred"]["gra"] for r in turn_results) / n, 1)
    p = round(sum(r["pred"]["p"] for r in turn_results) / n, 1)
    ov = round((fc + lr + gra + p) / 4.0, 1)
    return {"fc": fc, "lr": lr, "gra": gra, "p": p, "overall": ov}


def _run_full_pipeline_for_students(
    gt_data: Dict[str, Any],
    endpoint: str,
    model: str,
    api_key: str,
    cache_out: Path,
    eval_feedback: bool = False,
) -> List[Dict[str, Any]]:
    from infer.pipeline import SpeakingPipeline

    teacher_voice = REPO_ROOT / gt_data["teacher_voice"]
    pipe = SpeakingPipeline(config_path=REPO_ROOT / "configs" / "pronunciation.yaml")
    pipe.ensure_stage("diarize")
    embedder = pipe.diarizer.embedder
    teacher_emb = _extract_speaker_embedding(teacher_voice, embedder)

    cache_payload: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "students": {}}
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as split_tmpdir:
        for student in gt_data["students"]:
            sid = student["id"]
            dialogue_audio = REPO_ROOT / student["dialogue_audio"]
            student_voice = REPO_ROOT / student["student_voice"]
            print(f"[Full] Running pipeline for {sid} ({dialogue_audio.name})...", flush=True)

            t0 = time.perf_counter()
            student_emb = _extract_speaker_embedding(student_voice, embedder)
            res = pipe.assess_conversation(
                dialogue_audio,
                diarize_output_dir=Path(split_tmpdir) / f"{sid}_split",
                teacher_embedding=teacher_emb,
                student_embedding=student_emb,
                score_teacher=False,
                student_name=student.get("profile_name") or student.get("name"),
            )
            elapsed = time.perf_counter() - t0

            student_block = res.get("student") or {}
            all_student_sentences = student_block.get("sentences") or []
            scored_turns = [
                s for s in all_student_sentences
                if s.get("scored", True) and s.get("scores") and (s.get("transcript") or "").strip()
            ]
            filtered_unscored = [
                {
                    "stt": s.get("index"),
                    "transcript": s.get("transcript", ""),
                    "reason": s.get("eligibility_reason", "unscored"),
                }
                for s in all_student_sentences
                if not s.get("scored", True) or not s.get("scores")
            ]
            cache_turns = []
            for s in scored_turns:
                sc = s.get("scores") or {}
                cache_turns.append({
                    "index": s.get("index"),
                    "transcript": s.get("transcript", ""),
                    "teacher_prompt": s.get("teacher_prompt", ""),
                    "scored": True,
                    "scores": {
                        "p_continuous": sc.get("p_continuous", sc.get("p", 7.0)),
                        "score_pronunciation": sc.get("score_pronunciation", sc.get("p", 7.0)),
                        "fc_acoustic": sc.get("fc_acoustic", sc.get("fc", 7.0)),
                        "fluency": sc.get("fluency", sc.get("fc", 7.0)),
                        "p": sc.get("p", 7.0),
                        "fc": sc.get("fc", 7.0),
                        "lr": sc.get("lr", 7.0),
                        "gra": sc.get("gra", 7.0),
                        "overall": sc.get("overall", 7.0),
                    },
                })

            dialogue_raw = res.get("dialogue")
            dialogue_turns_list = (
                dialogue_raw.get("turns", [])
                if isinstance(dialogue_raw, dict)
                else (dialogue_raw if isinstance(dialogue_raw, list) else [])
            )
            qa_groups_list = (
                dialogue_raw.get("qa_groups", [])
                if isinstance(dialogue_raw, dict)
                else []
            )
            dialogue_simple = [
                {"role": d.get("role", "student"), "transcript": d.get("transcript", "")}
                for d in dialogue_turns_list
                if isinstance(d, dict) and (d.get("transcript") or "").strip()
            ]
            cache_payload["students"][sid] = {
                "student_turns": cache_turns,
                "dialogue": dialogue_simple,
                "qa_groups": qa_groups_list,
                "student_scores": student_block.get("scores") or {},
            }

            if qa_groups_list:
                align_units = [
                    {
                        "index": g.get("group_id"),
                        "transcript": g.get("combined_student_text", ""),
                        "scores": g.get("scores") or {},
                        "has_nudge": bool(g.get("has_nudge", False)),
                        "has_hesitation": bool(g.get("has_hesitation", False)),
                        "student_turn_ids": g.get("student_turn_ids") or [],
                    }
                    for g in qa_groups_list
                    if g.get("scored") and g.get("scores") and (g.get("combined_student_text") or "").strip()
                ]
            else:
                align_units = scored_turns

            aligned = _align_predicted_turns(align_units, student["turns"])
            turn_results = []
            for gt, pred, sim in aligned:
                if pred is None:
                    continue
                sc = pred.get("scores") or {}
                pred_p = float(sc.get("p", 7.0))
                pred_fc = float(sc.get("fc", 7.0))
                pred_lr = float(sc.get("lr", 7.0))
                pred_gra = float(sc.get("gra", 7.0))
                pred_ov = float(sc.get("overall", round((pred_p + pred_fc + pred_lr + pred_gra) / 4.0, 1)))
                turn_results.append({
                    "stt": int(gt["stt"]),
                    "gt_transcript": gt["transcript"],
                    "pred_transcript": pred.get("transcript", ""),
                    "text_sim": round(sim, 3),
                    "gt": {"fc": gt["fc"], "lr": gt["lr"], "gra": gt["gra"], "p": gt["p"]},
                    "raw_llm": {},
                    "pred": {"fc": pred_fc, "lr": pred_lr, "gra": pred_gra, "p": pred_p, "overall": pred_ov},
                })

            st_sc = student_block.get("scores") or {}
            summary_pred = {
                "fc": round(float(st_sc.get("score_fluency_coherence", st_sc.get("fc", 0.0))), 1),
                "lr": round(float(st_sc.get("score_lexical", st_sc.get("lr", 0.0))), 1),
                "gra": round(float(st_sc.get("score_grammar", st_sc.get("gra", 0.0))), 1),
                "p": round(float(st_sc.get("score_pronunciation", st_sc.get("p", 0.0))), 1),
                "overall": round(float(st_sc.get("score_total", st_sc.get("overall", 0.0))), 1),
            }
            if summary_pred["overall"] == 0.0 and turn_results:
                summary_pred = _aggregate_student_summary(turn_results)

            feedback_check = None
            if eval_feedback and dialogue_simple:
                feedback_check = _run_feedback_check(
                    endpoint, model, api_key, dialogue_simple, summary_pred, qa_groups=qa_groups_list or None
                )

            results.append({
                "id": sid,
                "name": student["name"],
                "elapsed_sec": round(elapsed, 2),
                "llm_returned_turns": len(align_units),
                "expected_turns": len(student["turns"]),
                "gt_summary": student["summary"],
                "pred_summary": summary_pred,
                "turns": turn_results,
                "filtered_unscored": filtered_unscored,
                "feedback_check": feedback_check,
            })

    cache_out.parent.mkdir(parents=True, exist_ok=True)
    cache_out.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Full] Saved acoustic/ASR cache to {cache_out}")
    return results


def _compute_metrics(student_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    criteria = ("fc", "lr", "gra", "p", "overall")
    summary_mae: Dict[str, float] = {}
    summary_bias: Dict[str, float] = {}
    for c in criteria:
        diffs = [r["pred_summary"][c] - r["gt_summary"][c] for r in student_results]
        summary_mae[c] = round(sum(abs(d) for d in diffs) / max(1, len(diffs)), 3)
        summary_bias[c] = round(sum(d for d in diffs) / max(1, len(diffs)), 3)

    turn_criteria = ("fc", "lr", "gra", "p")
    turn_metrics: Dict[str, Dict[str, float]] = {}
    raw_llm_metrics: Dict[str, Dict[str, float]] = {}
    outliers: List[Dict[str, Any]] = []

    all_turns = [(r["id"], t) for r in student_results for t in r["turns"]]
    for c in turn_criteria:
        diffs = [t["pred"][c] - t["gt"][c] for _, t in all_turns]
        if diffs:
            turn_metrics[c] = {
                "n": len(diffs),
                "mae": round(sum(abs(d) for d in diffs) / len(diffs), 3),
                "bias": round(sum(d for d in diffs) / len(diffs), 3),
                "exact_pct": round(100.0 * sum(1 for d in diffs if abs(d) < 1e-6) / len(diffs), 1),
                "within_0_5_pct": round(100.0 * sum(1 for d in diffs if abs(d) <= 0.5 + 1e-6) / len(diffs), 1),
            }
        raw_diffs = [
            float(t["raw_llm"][c]) - float(t["gt"][c])
            for _, t in all_turns
            if t.get("raw_llm", {}).get("scorable", True) is not False and c in t.get("raw_llm", {})
        ]
        if raw_diffs:
            raw_llm_metrics[c] = {
                "n": len(raw_diffs),
                "mae": round(sum(abs(d) for d in raw_diffs) / len(raw_diffs), 3),
                "bias": round(sum(d for d in raw_diffs) / len(raw_diffs), 3),
                "exact_pct": round(100.0 * sum(1 for d in raw_diffs if abs(d) < 1e-6) / len(raw_diffs), 1),
                "within_0_5_pct": round(100.0 * sum(1 for d in raw_diffs if abs(d) <= 0.5 + 1e-6) / len(raw_diffs), 1),
            }

    for sid, t in all_turns:
        errs = {c: round(t["pred"][c] - t["gt"][c], 2) for c in ("fc", "lr", "gra") if abs(t["pred"][c] - t["gt"][c]) >= 1.0}
        if errs:
            outliers.append({
                "student": sid,
                "stt": t["stt"],
                "transcript": t["gt_transcript"],
                "pred_transcript": t["pred_transcript"],
                "gt": t["gt"],
                "pred": t["pred"],
                "raw_llm": t.get("raw_llm", {}),
                "large_errors": errs,
            })

    asr_per_student: List[Dict[str, Any]] = []
    for r in student_results:
        turns = r["turns"]
        sims = [float(t.get("text_sim", 1.0)) for t in turns]
        asr_per_student.append({
            "id": r["id"],
            "name": r["name"],
            "aligned": len(turns),
            "expected": r["expected_turns"],
            "avg_sim": round(sum(sims) / max(1, len(sims)), 3),
            "near_exact_pct": round(100.0 * sum(1 for s in sims if s >= 0.90) / max(1, len(sims)), 1),
            "garbled_count": sum(1 for s in sims if s < 0.75),
        })
    all_sims = [float(t.get("text_sim", 1.0)) for _, t in all_turns]
    asr_summary = {
        "avg_sim": round(sum(all_sims) / max(1, len(all_sims)), 3),
        "near_exact_pct": round(100.0 * sum(1 for s in all_sims if s >= 0.90) / max(1, len(all_sims)), 1),
        "garbled_count": sum(1 for s in all_sims if s < 0.75),
        "per_student": asr_per_student,
    }

    return {
        "num_students": len(student_results),
        "num_aligned_turns": len(all_turns),
        "summary_mae": summary_mae,
        "summary_bias": summary_bias,
        "turn_blended": turn_metrics,
        "turn_raw_llm": raw_llm_metrics,
        "asr_quality": asr_summary,
        "outliers": outliers,
    }


def _format_markdown_report(report: Dict[str, Any], prev_report: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        f"# SpeakAI-Eval Benchmark Report (`{report['mode']}`)",
        f"- Endpoint: `{report['endpoint']}`",
        f"- Model: `{report['model']}`",
        f"- Students: {report['metrics']['num_students']} | Aligned turns: {report['metrics']['num_aligned_turns']}",
        "",
        "## Per-Student Summary Comparison (Pred vs Ground Truth)",
        "| Student | FC (Pred/GT) | LR (Pred/GT) | GRA (Pred/GT) | P (Pred/GT) | Overall (Pred/GT) | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["students"]:
        ps, gs = r["pred_summary"], r["gt_summary"]
        lines.append(
            f"| {r['name']} | {ps['fc']:.1f}/{gs['fc']:.1f} | {ps['lr']:.1f}/{gs['lr']:.1f} | "
            f"{ps['gra']:.1f}/{gs['gra']:.1f} | {ps['p']:.1f}/{gs['p']:.1f} | "
            f"**{ps['overall']:.1f}/{gs['overall']:.1f}** | {r['elapsed_sec']:.2f} |"
        )

    m = report["metrics"]
    lines += [
        "",
        "## Student Summary MAE & Bias",
        "| Criterion | MAE | Signed Bias |",
        "|---|---:|---:|",
    ]
    for c in ("fc", "lr", "gra", "p", "overall"):
        lines.append(f"| {c.upper()} | {m['summary_mae'][c]:.3f} | {m['summary_bias'][c]:+.3f} |")

    if m.get("turn_raw_llm"):
        lines += [
            "",
            "## Turn-Level Accuracy: Raw DeepSeek LLM vs Blended Hybrid",
            "| Criterion | Raw LLM MAE | Raw Exact% | Raw <=0.5% | Blended MAE | Blended Exact% | Blended <=0.5% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c in ("fc", "lr", "gra"):
            rw = m["turn_raw_llm"].get(c, {})
            bl = m["turn_blended"].get(c, {})
            lines.append(
                f"| {c.upper()} | {rw.get('mae', 0):.3f} | {rw.get('exact_pct', 0):.1f}% | {rw.get('within_0_5_pct', 0):.1f}% | "
                f"{bl.get('mae', 0):.3f} | {bl.get('exact_pct', 0):.1f}% | {bl.get('within_0_5_pct', 0):.1f}% |"
            )

    if report.get("mode") == "full" and m.get("asr_quality"):
        aq = m["asr_quality"]
        lines += [
            "",
            f"## ASR Transcript Quality (Avg Sim={aq['avg_sim']:.3f} | Near-Exact >=0.90: {aq['near_exact_pct']:.1f}% | Garbled <0.75: {aq['garbled_count']})",
            "| Student | Aligned / GT | Avg Text Sim | Near-Exact (>=0.90) | Garbled (<0.75) |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in aq.get("per_student", []):
            lines.append(
                f"| {row['name']} | {row['aligned']}/{row['expected']} | {row['avg_sim']:.3f} | "
                f"{row['near_exact_pct']:.1f}% | {row['garbled_count']} |"
            )

    if prev_report and "metrics" in prev_report:
        pm = prev_report["metrics"]
        lines += ["", "## Delta vs Baseline Report", "| Metric | Baseline MAE | Current MAE | Delta |", "|---|---:|---:|---:|"]
        for c in ("fc", "lr", "gra", "overall"):
            old_v = pm["summary_mae"].get(c, 0.0)
            new_v = m["summary_mae"].get(c, 0.0)
            lines.append(f"| Summary {c.upper()} | {old_v:.3f} | {new_v:.3f} | {new_v - old_v:+.3f} |")

    if m["outliers"]:
        lines += ["", f"## Outlier Turns (|error| >= 1.0 band, count={len(m['outliers'])})"]
        for o in m["outliers"][:20]:
            lines.append(
                f"- **{o['student']} #{o['stt']}** `{o['transcript']}` -> "
                f"Pred FC={o['pred']['fc']}/LR={o['pred']['lr']}/GRA={o['pred']['gra']} "
                f"(GT {o['gt']['fc']}/{o['gt']['lr']}/{o['gt']['gra']}, Raw {o['raw_llm']})"
            )

    filtered_rows = [r for r in report["students"] if r.get("filtered_unscored")]
    if filtered_rows:
        lines += ["", "## Filtered Non-Substantive Turns (`scorable=false` / Unscored)"]
        for r in filtered_rows:
            items_txt = ", ".join(
                f"{f['transcript']!r} ({f['reason']})" for f in r["filtered_unscored"]
            )
            lines.append(f"- **{r['name']}**: {items_txt}")

    feedback_rows = [r for r in report["students"] if r.get("feedback_check") is not None]
    if feedback_rows:
        lines += ["", "## Dialogue Vietnamese Feedback Validation"]
        for r in feedback_rows:
            fc_chk = r["feedback_check"]
            lines.append(
                f"- **{r['name']}**: ok={fc_chk['ok']} | grammar_errors={fc_chk.get('grammar_errors_count', 0)} | "
                f"teacher_flagged={len(fc_chk.get('flagged_teacher_errors', []))} | "
                f"fmt_nitpicks={len(fc_chk.get('formatting_nitpicks', []))} | "
                f"sum_fmt_nitpick={fc_chk.get('summary_has_formatting_nitpick', False)}"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SpeakAI-Eval on test-audio/data_AI_Speaking")
    parser.add_argument("--mode", choices=("llm-only", "full"), default="llm-only")
    parser.add_argument("--students", nargs="*", default=None, help="Subset of student IDs (e.g. Du Khoa)")
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT_PATH)
    parser.add_argument("--from-cache", type=Path, default=None, help="Replay cached ASR/acoustic outputs in llm-only mode")
    parser.add_argument("--cache-out", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--eval-feedback", action="store_true", help="Also verify dialogue Vietnamese examiner feedback prompt")
    parser.add_argument("--save-report", type=Path, default=None, help="Save JSON report and sibling .md summary")
    parser.add_argument("--compare", type=Path, default=None, help="Compare MAE against a previous JSON report")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset files and config without calling API/GPU")
    args = parser.parse_args()

    gt_data = _load_ground_truth(args.ground_truth, args.students)
    if not gt_data["students"]:
        print("[ERROR] No matching students found in ground truth.", file=sys.stderr)
        return 1

    if args.dry_run:
        import env_config

        endpoint = env_config.get_secret("DEFAULT_LLM_ENDPOINT", env_config.DEFAULT_LLM_ENDPOINT)
        model = env_config.get_secret("DEFAULT_LLM_MODEL", env_config.DEFAULT_LLM_MODEL)
        teacher_voice = REPO_ROOT / gt_data["teacher_voice"]
        assert teacher_voice.is_file(), f"Missing teacher voice: {teacher_voice}"
        total_turns = 0
        for st in gt_data["students"]:
            for key in ("dialogue_audio", "student_voice", "source_doc"):
                fp = REPO_ROOT / st[key]
                assert fp.is_file(), f"Missing {key} for {st['id']}: {fp}"
            total_turns += len(st["turns"])
        print(
            f"[DRY-RUN OK] endpoint={endpoint} | model={model} | "
            f"students={len(gt_data['students'])} | turns={total_turns} | all test-audio assets verified."
        )
        return 0

    endpoint, model, api_key = _preflight_llm_config()

    if args.mode == "full":
        student_results = _run_full_pipeline_for_students(
            gt_data, endpoint, model, api_key, args.cache_out, eval_feedback=args.eval_feedback
        )
    else:
        cache_students: Dict[str, Any] = {}
        if args.from_cache:
            cache_obj = json.loads(args.from_cache.read_text(encoding="utf-8"))
            cache_students = cache_obj.get("students") or {}
        student_results = [
            _evaluate_student_llm_only(
                st,
                endpoint,
                model,
                api_key,
                cached_student=cache_students.get(st["id"]),
                eval_feedback=args.eval_feedback,
            )
            for st in gt_data["students"]
        ]

    metrics = _compute_metrics(student_results)
    report = {
        "mode": args.mode,
        "endpoint": endpoint,
        "model": model,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "students": student_results,
        "metrics": metrics,
    }

    prev_report = None
    if args.compare and args.compare.is_file():
        prev_report = json.loads(args.compare.read_text(encoding="utf-8"))

    md_text = _format_markdown_report(report, prev_report=prev_report)
    print(md_text)

    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path = args.save_report.with_suffix(".md")
        md_path.write_text(md_text, encoding="utf-8")
        print(f"[Saved] JSON={args.save_report} | Markdown={md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
