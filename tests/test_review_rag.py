"""Offline unit tests for 2-stage human transcript review & saved-assessment ASR export.

Runs completely offline on Windows without a live PostgreSQL server.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))

    def fetchall(self):
        return list(self.conn.rows)


class _FakeConn:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return _FakeCursor(self)


class ReviewDatasetTests(unittest.TestCase):
    def test_sanitize_assessment_result_keeps_review_and_edit_metadata(self):
        import backend_api

        raw = {
            "mode": "teacher_student",
            "transcript_reviewed": True,
            "duration_sec": 6.0,
            "teacher": {"role": "teacher", "scored": False, "transcript": "What food do you like?", "scores": {}},
            "student": {"role": "student", "scored": True, "transcript": "I like sushi.", "scores": {"overall": 7.5, "p": 7.5, "fc": 7.5, "lr": 7.5, "gra": 7.5}},
            "dialogue": {
                "turns": [
                    {
                        "role": "teacher",
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                        "duration_sec": 2.0,
                        "transcript": "What food do you like?",
                        "scored": False,
                        "was_edited": False,
                        "asr_before": "What food do you like?",
                    },
                    {
                        "role": "student",
                        "start_sec": 2.2,
                        "end_sec": 4.2,
                        "duration_sec": 2.0,
                        "transcript": "I like sushi.",
                        "teacher_prompt": "What food do you like?",
                        "scored": True,
                        "was_edited": True,
                        "asr_before": "I like sausage.",
                        "scores": {"overall": 7.5, "p": 7.5, "fc": 7.5, "lr": 7.5, "gra": 7.5},
                    },
                ]
            },
        }
        clean = backend_api._sanitize_assessment_result(raw, "http://127.0.0.1:8000")
        self.assertTrue(clean["transcript_reviewed"])
        t0, t1 = clean["dialogue"]["turns"]
        # Unchanged turn stays lean (no redundant asr_before/was_edited)
        self.assertNotIn("was_edited", t0)
        self.assertNotIn("asr_before", t0)
        # Edited turn preserves before/after + teacher_prompt
        self.assertTrue(t1["was_edited"])
        self.assertEqual(t1["asr_before"], "I like sausage.")
        self.assertEqual(t1["teacher_prompt"], "What food do you like?")

    def test_asr_error_corrector_has_no_rag_hints_and_keeps_guards(self):
        from infer.asr_error_correction import AsrErrorCorrector

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
        )
        turns = [
            {"turn_id": 1, "role": "T", "transcript": "How old are you?"},
            {"turn_id": 2, "role": "S", "transcript": "Am I is all?"},
            {"turn_id": 3, "role": "T", "transcript": "What food do you like?"},
            {"turn_id": 4, "role": "S", "transcript": "Yes, I like sausage."},
            {"turn_id": 5, "role": "T", "transcript": "How many people in your family?"},
            {"turn_id": 6, "role": "S", "transcript": "Six people."},
        ]

        captured = {}

        def fake_post(endpoint, api_key, model, messages, **kwargs):
            captured["system"] = messages[0]["content"]
            captured["user"] = messages[1]["content"]
            return (
                '{"corrections":['
                '{"id":2,"text":"I am six years old."},'
                '{"id":4,"text":"Yes, I like sushi."}'
                ']}',
                200,
                None,
            )

        with patch("infer.asr_error_correction.post_llm_chat_completion", side_effect=fake_post):
            out = corrector.correct_turns(turns)

        self.assertNotIn("RAG_HINTS", captured["system"])
        self.assertNotIn("RAG_HINTS", captured["user"])
        self.assertEqual(out[3]["transcript"], "Yes, I like sushi.")
        # Cross-turn number borrowing into age turn MUST still be blocked by deterministic guard
        self.assertEqual(out[1]["transcript"], "Am I is all?")

    def test_export_asr_dataset_writes_jsonl_and_copies_wav(self):
        from scripts.export_asr_dataset import export_asr_training_samples

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            media_root = td_path / "media"
            clip_dir = media_root / "conversations" / "teacher-1"
            clip_dir.mkdir(parents=True, exist_ok=True)
            clip_path = clip_dir / "turn_1.wav"
            clip_path.write_bytes(b"RIFFEXPORTWAVE")
            full_path = clip_dir / "full_conv.webm"
            full_path.write_bytes(b"FULLAUDIOBYTES")

            rows = [
                {
                    "assessment_id": "11111111-1111-1111-1111-111111111111",
                    "assessment_title": "Hội thoại 1-1 · Duc",
                    "full_audio_url": "/api/media/conversations/teacher-1/full_conv.webm",
                    "turn_index": 2,
                    "role": "student",
                    "student_name": "Duc",
                    "teacher_prompt": "What food do you like?",
                    "asr_before": "I like sausage.",
                    "human_after": "I like sushi.",
                    "was_edited": True,
                    "transcript_reviewed": True,
                    "audio_url": "/api/media/conversations/teacher-1/turn_1.wav",
                    "duration_sec": 2.2,
                    "created_at": datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
                },
                {
                    "assessment_id": "22222222-2222-2222-2222-222222222222",
                    "assessment_title": "Hội thoại 1-1 · Lan",
                    "full_audio_url": None,
                    "turn_index": 1,
                    "role": "student",
                    "student_name": "Lan",
                    "teacher_prompt": "Hello?",
                    "asr_before": "hi",
                    "human_after": "hey",
                    "was_edited": True,
                    "transcript_reviewed": True,
                    "audio_url": "/api/media/conversations/teacher-1/missing.wav",
                    "duration_sec": 1.0,
                    "created_at": datetime(2026, 12, 19, 10, 5, tzinfo=timezone.utc),
                },
            ]
            fake_conn = _FakeConn(rows=rows)
            fake_psycopg = SimpleNamespace(connect=lambda *a, **kw: fake_conn)
            fake_rows_mod = SimpleNamespace(dict_row=object())
            out_dir = td_path / "exported"

            with patch.dict(sys.modules, {"psycopg": fake_psycopg, "psycopg.rows": fake_rows_mod}):
                summary = export_asr_training_samples(
                    out_dir,
                    database_url="postgresql://user:pass@127.0.0.1:5432/speakai",
                    media_root=media_root,
                    reviewed_only=True,
                    include_full_audio=True,
                )

            self.assertEqual(summary["exported"], 1)
            self.assertEqual(summary["full_audio_exported"], 1)
            self.assertEqual(summary["skipped_missing"], 1)
            self.assertIn("FROM public.assessments a", fake_conn.executed[0][0])
            manifest = out_dir / "metadata.jsonl"
            self.assertTrue(manifest.is_file())
            lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["text"], "I like sushi.")
            self.assertEqual(lines[0]["asr_before"], "I like sausage.")
            self.assertEqual(lines[0]["assessment_id"], "11111111-1111-1111-1111-111111111111")
            self.assertTrue(lines[0]["was_edited"])
            self.assertTrue(lines[0]["transcript_reviewed"])
            self.assertEqual(lines[0]["audio"], "audio/11111111-1111-1111-1111-111111111111_turn_002.wav")
            self.assertEqual(lines[0]["full_audio"], "full_audio/11111111-1111-1111-1111-111111111111.webm")
            self.assertTrue((out_dir / lines[0]["audio"]).is_file())
            self.assertTrue((out_dir / lines[0]["full_audio"]).is_file())

    def test_no_qdrant_or_redundant_dataset_table_refs(self):
        schema_txt = (REPO_ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
        self.assertNotIn("asr_training_samples", schema_txt)
        self.assertFalse((REPO_ROOT / "db" / "migrations" / "003_asr_training_samples.sql").exists())
        self.assertFalse((REPO_ROOT / "infer" / "asr_dataset_store.py").exists())

        banned = ("qdrant", "fastembed")
        check_files = [
            REPO_ROOT / "requirements.txt",
            REPO_ROOT / "configs" / "pronunciation.yaml",
            *sorted((REPO_ROOT / "scripts").glob("*.sh")),
        ]
        for path in check_files:
            content = path.read_text(encoding="utf-8").lower()
            for token in banned:
                self.assertNotIn(token, content, msg=f"Found leftover '{token}' in {path}")
        self.assertFalse((REPO_ROOT / "infer" / "rag_store.py").exists())
        self.assertFalse((REPO_ROOT / "scripts" / "seed_qdrant_rag.py").exists())
        self.assertFalse((REPO_ROOT / "db" / "migrations" / "002_qdrant_asr_rag_seed.json").exists())

    def test_pipeline_score_confirmed_conversation_handles_edit_swap_and_delete(self):
        from infer.pipeline import SpeakingPipeline

        pipe = SpeakingPipeline.__new__(SpeakingPipeline)
        pipe.config = {"asr_correction": {"enabled": True}, "eligibility": {"min_duration_sec": 0.3, "min_words": 1}}
        pipe._asr_cfg = {}
        pipe._lang_id_cfg = {"enabled": False}
        pipe.asr_device = "cpu"
        pipe.ensure_stage = MagicMock()

        def fake_assess_track(audio, transcript, **kwargs):
            return {
                "audio": str(audio),
                "transcript": transcript,
                "scores": {"overall": 7.5, "p": 7.5, "fc": 7.0, "lr": 7.5, "gra": 7.5, "total": 7.5, "p_continuous": 7.5, "fc_acoustic": 7.0},
                "errors": {"phonemes": []},
                "words_detail": [{"word": w, "status": "good"} for w in transcript.split()],
            }

        pipe.assess_track = MagicMock(side_effect=fake_assess_track)

        prepared = {
            "mode": "teacher_student",
            "duration_sec": 12.0,
            "split_dir": "/tmp/fake_split",
            "score_teacher": False,
            "t_diar": 1.0,
            "t_asr_corr": 0.2,
            "teacher_prep": {"t_clip": 0.1, "t_asr": 0.2, "t_merge": 0.0, "message": None},
            "student_prep": {"t_clip": 0.1, "t_asr": 0.2, "t_merge": 0.0, "message": None},
            "review_turns": [
                {
                    "turn_id": 1,
                    "role": "student",  # mis-diarized teacher question
                    "index": 1,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "duration_sec": 2.0,
                    "audio": "/tmp/t1.wav",
                    "raw_transcript": "What food do you like?",
                    "transcript": "What food do you like?",
                },
                {
                    "turn_id": 2,
                    "role": "student",
                    "index": 2,
                    "start_sec": 2.5,
                    "end_sec": 4.5,
                    "duration_sec": 2.0,
                    "audio": "/tmp/s1.wav",
                    "raw_transcript": "I like sausage.",
                    "transcript": "I like sausage.",
                },
                {
                    "turn_id": 3,
                    "role": "student",
                    "index": 3,
                    "start_sec": 5.0,
                    "end_sec": 5.5,
                    "duration_sec": 0.5,
                    "audio": "/tmp/s2.wav",
                    "raw_transcript": "uhm noise",
                    "transcript": "uhm noise",
                },
            ],
        }

        confirmed = [
            {"turn_id": 1, "role": "teacher", "transcript": "What food do you like?", "deleted": False},
            {"turn_id": 2, "role": "student", "transcript": "I like sushi.", "deleted": False},
            {"turn_id": 3, "role": "student", "transcript": "uhm noise", "deleted": True},
        ]

        grouped_mock = {
            "groups": [
                {
                    "q_ids": [1],
                    "s_ids": [2],
                    "nudge_ids": [],
                    "has_hesitation": False,
                    "has_nudge": False,
                    "fc": 7.5,
                    "lr": 7.5,
                    "gra": 7.5,
                }
            ]
        }
        with patch("infer.hybrid_nlp_scorer.call_grouped_dialogue_assessment", return_value=grouped_mock), \
             patch("models.pronunciation_scorer.PronunciationScorer.generate_transformer_feedback", return_value={"summary": "ok", "tips": []}):
            res = pipe.score_confirmed_conversation(prepared, confirmed)

        self.assertTrue(res["transcript_reviewed"])
        self.assertEqual(res["mode"], "teacher_student")
        self.assertEqual(res["teacher"]["sentence_count"], 1)
        self.assertEqual(res["student"]["sentence_count"], 1)
        self.assertEqual(res["student"]["sentences"][0]["transcript"], "I like sushi.")
        self.assertEqual(res["student"]["sentences"][0]["teacher_prompt"], "What food do you like?")
        self.assertEqual(len(res["dialogue"]["turns"]), 2)
        self.assertEqual(len(res["dialogue"]["qa_groups"]), 1)
        self.assertEqual(res["dialogue"]["qa_groups"][0]["student_turn_ids"], [2])
        self.assertEqual(res["dialogue"]["turns"][1]["qa_group_id"], 1)
        self.assertNotIn("was_edited", res["dialogue"]["turns"][0])
        self.assertTrue(res["dialogue"]["turns"][1]["was_edited"])
        self.assertEqual(res["dialogue"]["turns"][1]["asr_before"], "I like sausage.")

    def test_backend_two_stage_review_confirm_and_cancel_endpoints(self):
        from fastapi.testclient import TestClient
        import backend_api

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            split_dir = td_path / "split_case"
            split_dir.mkdir(parents=True, exist_ok=True)
            t_wav = split_dir / "t1.wav"
            s_wav = split_dir / "s1.wav"
            t_wav.write_bytes(b"RIFF0000WAVE")
            s_wav.write_bytes(b"RIFF0000WAVE")

            fake_pipe = MagicMock()
            fake_pipe.prepare_conversation_transcript.return_value = {
                "mode": "teacher_student",
                "has_refs": True,
                "duration_sec": 8.5,
                "split_dir": str(split_dir),
                "score_teacher": False,
                "review_turns": [
                    {
                        "turn_id": 1,
                        "role": "teacher",
                        "index": 1,
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                        "duration_sec": 2.0,
                        "audio": str(t_wav),
                        "raw_transcript": "What food do you like?",
                        "transcript": "What food do you like?",
                        "teacher_prompt": None,
                    },
                    {
                        "turn_id": 2,
                        "role": "student",
                        "index": 1,
                        "start_sec": 2.2,
                        "end_sec": 4.2,
                        "duration_sec": 2.0,
                        "audio": str(s_wav),
                        "raw_transcript": "I like sausage.",
                        "transcript": "I like sausage.",
                        "teacher_prompt": "What food do you like?",
                    },
                ],
            }
            fake_pipe.score_confirmed_conversation.return_value = {
                "mode": "teacher_student",
                "duration_sec": 8.5,
                "teacher": {"role": "teacher", "scored": False, "transcript": "What food do you like?", "scores": {}},
                "student": {"role": "student", "scored": True, "transcript": "I like sushi.", "scores": {"overall": 7.5, "p": 7.5, "fc": 7.5, "lr": 7.5, "gra": 7.5}},
                "dialogue": {
                    "turns": [
                        {"role": "teacher", "start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0, "transcript": "What food do you like?", "scored": False},
                        {"role": "student", "start_sec": 2.2, "end_sec": 4.2, "duration_sec": 2.0, "transcript": "I like sushi.", "scored": True, "scores": {"overall": 7.5, "p": 7.5, "fc": 7.5, "lr": 7.5, "gra": 7.5}},
                    ]
                },
                "overall_transformer_feedback": {"summary": "Good", "tips": []},
            }

            backend_api.app.dependency_overrides[backend_api.require_active_user] = lambda: {
                "id": "teacher-1",
                "role": "teacher",
            }
            created_task_ids = []
            try:
                with patch("backend_api._initialize_local_runtime", return_value=fake_pipe), \
                     patch("backend_api._cleanup_stale_audio_temp"), \
                     patch("backend_api._get_runtime_pipeline", return_value=fake_pipe), \
                     patch("backend_api._convert_to_wav_16k", side_effect=lambda src, dst: Path(dst).write_bytes(b"RIFF0000WAVE")), \
                     patch("backend_api.AUDIO_TEMP_DIR", str(td_path)):
                    with TestClient(backend_api.app) as client:
                        # 1. Start with require_review=true -> reaches awaiting_review
                        res_start = client.post(
                            "/assess_start",
                            files={"audio": ("conv.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")},
                            data={
                                "teacher_embeddings_json": "[0.1, 0.2]",
                                "student_embeddings_json": "[0.3, 0.4]",
                                "score_teacher": "false",
                                "require_review": "true",
                            },
                        )
                        self.assertEqual(res_start.status_code, 200)
                        tid = res_start.json()["task_id"]
                        created_task_ids.append(tid)

                        res_status = client.get(f"/assess_status/{tid}")
                        self.assertEqual(res_status.status_code, 200)
                        data = res_status.json()["data"]
                        self.assertEqual(data["status"], "awaiting_review")
                        self.assertNotIn("_review_state", data)
                        self.assertEqual(len(data["review_turns"]), 2)
                        self.assertIn("/audio/", data["review_turns"][1]["audio"])

                        # 2. Confirm with punctuation-only edit on turn 1 + meaningful edit on turn 2
                        res_conf = client.post(
                            f"/assess_confirm/{tid}",
                            json={
                                "turns": [
                                    {"turn_id": 1, "role": "teacher", "transcript": "what food do you like", "deleted": False},
                                    {"turn_id": 2, "role": "student", "transcript": "I like sushi.", "deleted": False},
                                ]
                            },
                        )
                        self.assertEqual(res_conf.status_code, 200)
                        conf_json = res_conf.json()
                        self.assertEqual(conf_json["edited_turns_count"], 1)
                        self.assertNotIn("dataset_saved_count", conf_json)

                        res_done = client.get(f"/assess_status/{tid}").json()["data"]
                        self.assertEqual(res_done["status"], "completed")
                        self.assertEqual(res_done["result"]["student"]["transcript"], "I like sushi.")

                        # 3. Health check no longer includes qdrant
                        res_health = client.get("/health")
                        self.assertEqual(res_health.status_code, 200)
                        self.assertNotIn("qdrant", res_health.json())

                        # 4. Cancel path cleans split_dir
                        split_cancel = td_path / "split_cancel"
                        split_cancel.mkdir(parents=True, exist_ok=True)
                        fake_pipe.prepare_conversation_transcript.return_value["split_dir"] = str(split_cancel)
                        res_start2 = client.post(
                            "/assess_start",
                            files={"audio": ("conv2.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")},
                            data={
                                "teacher_embeddings_json": "[0.1, 0.2]",
                                "student_embeddings_json": "[0.3, 0.4]",
                                "require_review": "true",
                            },
                        )
                        tid2 = res_start2.json()["task_id"]
                        created_task_ids.append(tid2)
                        res_cancel = client.post(f"/assess_cancel/{tid2}")
                        self.assertEqual(res_cancel.status_code, 200)
                        self.assertEqual(res_cancel.json()["status"], "cancelled")
                        self.assertFalse(split_cancel.exists())
            finally:
                backend_api.app.dependency_overrides.clear()
                with backend_api._tasks_lock:
                    for tid in created_task_ids:
                        backend_api.tasks.pop(tid, None)

    def test_calibrate_scores_dynamic_range_and_plural_after_number_gra(self):
        from infer.hybrid_nlp_scorer import analyze_gra_nlp
        from infer.pipeline import SpeakingPipeline

        c1 = SpeakingPipeline.calibrate_scores_with_phonemes({"total": 9.3, "accuracy": 9.3, "prosodic": 9.2}, [], l2_err_ratio=0.04)
        b2 = SpeakingPipeline.calibrate_scores_with_phonemes({"total": 8.7, "accuracy": 8.7, "prosodic": 8.6}, [], l2_err_ratio=0.09)
        a2_hi = SpeakingPipeline.calibrate_scores_with_phonemes({"total": 7.72, "accuracy": 7.92, "prosodic": 7.64}, [], l2_err_ratio=0.245)
        a2_lo = SpeakingPipeline.calibrate_scores_with_phonemes({"total": 6.49, "accuracy": 6.68, "prosodic": 6.78}, [], l2_err_ratio=0.368)
        self.assertGreaterEqual(c1["p"], 7.0)
        self.assertTrue(6.0 <= b2["p"] <= 7.0)
        self.assertTrue(4.1 <= a2_hi["p"] <= 4.9)
        self.assertTrue(3.4 <= a2_lo["p"] <= 4.2)
        self.assertGreater(c1["p"], b2["p"])
        self.assertGreater(b2["p"], a2_hi["p"])
        self.assertGreater(a2_hi["p"], a2_lo["p"])

        err_turn = analyze_gra_nlp("My favorite is soda.")
        self.assertGreaterEqual(err_turn["error_count"], 1)
        self.assertLessEqual(err_turn["gra"], 4.0)

        ok_complex = analyze_gra_nlp("Because it's bigger than the other animals at once.")
        self.assertGreater(ok_complex["gra"], err_turn["gra"])

    def test_rms_vad_timestamps_and_classroom_analyzer_end_to_end(self):
        import numpy as np

        diarize_root = str(REPO_ROOT / "speaker-diarize")
        if diarize_root not in sys.path:
            sys.path.insert(0, diarize_root)
        from speaker_diarize.segmentation import RmsVad

        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        wav = np.concatenate([np.zeros(sr, np.float32), tone, np.zeros(sr, np.float32)])
        ts = RmsVad(threshold_db=-42.0).get_timestamps(wav, sample_rate=sr)
        self.assertEqual(len(ts), 1)
        self.assertAlmostEqual(ts[0]["start"] / sr, 1.0, delta=0.1)
        self.assertAlmostEqual(ts[0]["end"] / sr, 3.0, delta=0.1)
        self.assertEqual(RmsVad().get_timestamps(np.zeros(0, np.float32)), [])

    def test_whisper_default_prompt_config_and_seed_clean(self):
        import yaml

        cfg = yaml.safe_load((REPO_ROOT / "configs" / "pronunciation.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["asr"]["initial_prompt"], "")
        self.assertEqual(cfg["asr"]["teacher_initial_prompt"], "")
        sql = (REPO_ROOT / "db" / "migrations" / "002_schema_and_settings_sync.sql").read_text(encoding="utf-8")
        self.assertIn("classroom_analyses", sql)
        self.assertIn("revidapi", sql)

    def test_eres2net_embed_windows_from_audio_matches_embed_batch(self):
        import numpy as np
        import torch

        diarize_root = str(REPO_ROOT / "speaker-diarize")
        if diarize_root not in sys.path:
            sys.path.insert(0, diarize_root)
        from speaker_diarize.embedding import ERes2NetEmbedder
        from speaker_diarize.segmentation import SlidingWindowBuffer

        class _StubEResNet(torch.nn.Module):
            def forward(self, x):
                # Output fixed-size 16-d features from global mean+std across time
                m = x[:, :, :16].mean(dim=1)
                return m + 0.1

        emb = ERes2NetEmbedder.__new__(ERes2NetEmbedder)
        emb.device = "cpu"
        emb.sv_pipeline = None
        emb._raw_model = _StubEResNet().eval()

        sr = 16000
        t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
        wav = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        windows = SlidingWindowBuffer(window_sec=1.0, step_sec=0.5).iter_windows(wav)

        out_fast = emb.embed_windows_from_audio(wav, windows, sample_rate=sr)
        out_orig = emb.embed_batch([w.audio for w in windows], sample_rate=sr)
        self.assertEqual(len(out_fast), len(windows))
        self.assertEqual(len(out_fast), len(out_orig))
        for vf, vo in zip(out_fast, out_orig):
            self.assertEqual(vf.shape, (16,))
            self.assertAlmostEqual(float(np.linalg.norm(vf)), 1.0, places=5)
            self.assertGreater(float(np.dot(vf, vo)), 0.999)

    def test_validate_and_normalize_qa_groups_dedup_recover_promote_and_fallback(self):
        from infer.hybrid_nlp_scorer import build_dialogue_timeline, validate_and_normalize_qa_groups

        teacher = [
            {"index": 1, "start_sec": 0.0, "end_sec": 1.0, "transcript": "What is your favorite fruit?"},
            {"index": 2, "start_sec": 3.0, "end_sec": 3.5, "transcript": "Fruit."},
            {"index": 3, "start_sec": 7.0, "end_sec": 8.0, "transcript": "What color do you like?"},
        ]
        student = [
            {"index": 1, "start_sec": 1.2, "end_sec": 2.5, "scored": True, "transcript": "Fruit or food?"},
            {"index": 2, "start_sec": 3.8, "end_sec": 6.0, "scored": True, "transcript": "My favorite fruit is coconut."},
            {"index": 3, "start_sec": 8.2, "end_sec": 9.5, "scored": True, "transcript": "I like pink."},
            {"index": 4, "start_sec": 9.8, "end_sec": 10.1, "scored": False, "transcript": "uh"},
        ]
        timeline = build_dialogue_timeline(teacher, student)
        # Timeline IDs: 1:T, 2:S(Fruit or food), 3:T(Fruit), 4:S(coconut), 5:T(color), 6:S(pink), 7:S(uh, ineligible)
        self.assertEqual(len(timeline), 7)
        self.assertFalse(timeline[6]["eligible"])

        raw_groups = [
            # Put intervening teacher turn 3 into q_ids (should promote to nudge_ids) and include ineligible 7
            {"q_ids": [1, 3], "s_ids": [2, 4, 7], "nudge_ids": [99], "fc": 3.2, "lr": 3.4, "gra": 3.8},
            # Duplicate s_id 4 only -> should be dropped
            {"q_ids": [1], "s_ids": [4], "nudge_ids": [], "fc": 5.0, "lr": 5.0, "gra": 5.0},
            # s_id 6 intentionally omitted -> should be auto-recovered with preceding q_id=5
        ]
        norm = validate_and_normalize_qa_groups(raw_groups, timeline)
        self.assertEqual(len(norm), 2)
        self.assertEqual(norm[0]["question_turn_ids"], [1])
        self.assertEqual(norm[0]["nudge_turn_ids"], [3])
        self.assertEqual(norm[0]["student_turn_ids"], [2, 4])
        self.assertEqual(norm[0]["turn_ids"], [1, 2, 3, 4])
        self.assertTrue(norm[0]["has_nudge"])
        self.assertEqual(norm[1]["question_turn_ids"], [5])
        self.assertEqual(norm[1]["student_turn_ids"], [6])
        self.assertIsNone(norm[1]["llm_fc"])

        # Full empty fallback -> 1 standalone group per eligible student turn
        fb = validate_and_normalize_qa_groups(None, timeline)
        self.assertEqual([g["student_turn_ids"] for g in fb], [[2], [4], [6]])

    def test_evaluate_grouped_word_weighted_pr_summary_and_phatic_guard(self):
        from infer.hybrid_nlp_scorer import evaluate_grouped_conversation_linguistics
        from infer.pipeline import _build_summary

        teacher = [
            {"index": 1, "start_sec": 0.0, "end_sec": 1.0, "transcript": "How many people are in your family?"},
            {"index": 2, "start_sec": 2.5, "end_sec": 3.0, "transcript": "There are."},
            {"index": 3, "start_sec": 6.0, "end_sec": 7.0, "transcript": "Goodbye!"},
        ]
        student = [
            {"index": 1, "start_sec": 1.2, "end_sec": 2.2, "scored": True, "transcript": "Three people", "scores": {"p_continuous": 3.0, "fc_acoustic": 3.0}},
            {"index": 2, "start_sec": 3.2, "end_sec": 5.5, "scored": True, "transcript": "There are three people in family", "scores": {"p_continuous": 5.0, "fc_acoustic": 5.0}},
            {"index": 3, "start_sec": 7.2, "end_sec": 7.8, "scored": True, "transcript": "Bye", "scores": {"p_continuous": 6.0, "fc_acoustic": 6.0}},
        ]
        # Timeline: 1:T, 2:S(2w, P=3.0), 3:T(nudge), 4:S(6w, P=5.0), 5:T(Goodbye), 6:S(Bye)
        precomputed = {
            "groups": [
                {"q_ids": [1], "s_ids": [2, 4], "nudge_ids": [3], "has_hesitation": True, "has_nudge": True, "fc": 3.0, "lr": 3.4, "gra": 3.6},
                {"q_ids": [5], "s_ids": [6], "nudge_ids": [], "scorable": False, "skip_reason": "phatic"},
            ]
        }
        sents, groups = evaluate_grouped_conversation_linguistics(student, teacher, precomputed_grouped_llm=precomputed)
        self.assertEqual(len(groups), 2)
        g1, g2 = groups[0], groups[1]
        self.assertTrue(g1["scored"])
        self.assertEqual(g1["question_turn_ids"], [1])
        self.assertEqual(g1["nudge_turn_ids"], [3])
        self.assertEqual(g1["student_turn_ids"], [2, 4])
        # Word-weighted PR: (2 * 3.0 + 6 * 5.0) / 8 = 4.5
        self.assertAlmostEqual(g1["scores"]["p"], 4.5, places=1)
        # Word-weighted fc_ac: 4.5; 0.80 * 3.0 + 0.20 * 4.5 = 3.3
        self.assertAlmostEqual(g1["scores"]["fc"], 3.3, places=1)
        self.assertAlmostEqual(g1["scores"]["lr"], 3.4, places=1)
        self.assertAlmostEqual(g1["scores"]["gra"], 3.6, places=1)
        self.assertFalse(g2["scored"])
        self.assertFalse(sents[2]["scored"])
        self.assertEqual(sents[2]["eligibility_reason"], "non_substantive:phatic")

        summary = _build_summary(sents, qa_groups=groups)
        self.assertEqual(summary["scored_qa_group_count"], 1)
        self.assertAlmostEqual(summary["scores"]["p"], 4.5, places=1)
        self.assertAlmostEqual(summary["scores"]["fc"], 3.3, places=1)

    def test_sanitize_assessment_result_preserves_turns_and_qa_groups(self):
        import backend_api

        raw = {
            "mode": "teacher_student",
            "duration_sec": 12.345,
            "student": {"role": "student", "scored": True, "transcript": "Hello", "scores": {"p": 4.2, "fc": 3.5, "lr": 3.4, "gra": 3.6, "overall": 3.7}},
            "teacher": {"role": "teacher", "scored": False, "transcript": "Hi", "scores": {}},
            "dialogue": {
                "turns": [
                    {"role": "teacher", "start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0, "transcript": "Hi", "scored": False},
                    {"role": "student", "start_sec": 1.2, "end_sec": 2.5, "duration_sec": 1.3, "transcript": "Hello", "scored": True, "qa_group_id": 1, "scores": {"p": 4.2, "fc": 3.5, "lr": 3.4, "gra": 3.6, "overall": 3.7}},
                ],
                "qa_groups": [
                    {
                        "group_id": 1,
                        "question_turn_ids": [1],
                        "student_turn_ids": [2],
                        "nudge_turn_ids": [],
                        "turn_ids": [1, 2],
                        "question_text": "Hi",
                        "combined_student_text": "Hello",
                        "has_nudge": False,
                        "has_hesitation": False,
                        "scored": True,
                        "scores": {"p": 4.2, "fc": 3.5, "lr": 3.4, "gra": 3.6, "overall": 3.7},
                    }
                ],
            },
        }
        cleaned = backend_api._sanitize_assessment_result(raw, public_url=None)
        self.assertEqual(len(cleaned["dialogue"]["turns"]), 2)
        self.assertEqual(cleaned["dialogue"]["turns"][1]["qa_group_id"], 1)
        self.assertEqual(len(cleaned["dialogue"]["qa_groups"]), 1)
        self.assertEqual(cleaned["dialogue"]["qa_groups"][0]["scores"]["fc"], 3.5)

    def test_whisper_model_resolution_and_classroom_zero_signal_guard(self):
        import numpy as np
        import infer.transcribe as transcribe_mod
        from classroom_lang.analyzer import ClassroomLanguageAnalyzer

        # prefer_finetuned=False must never hijack stock alias to English-only fine-tuned dir
        stock_resolved = transcribe_mod._resolve_whisper_model_name("large-v3-turbo", prefer_finetuned=False)
        self.assertNotEqual(stock_resolved, str(transcribe_mod.LOCAL_FINETUNED_WHISPER_DIR))
        self.assertIn(stock_resolved, (str(transcribe_mod.LOCAL_CT2_WHISPER_DIR), transcribe_mod.WHISPER_DEFAULT_MODEL))

        # prefer_finetuned=True preserves fine-tuned dir when available on disk
        if transcribe_mod._local_whisper_ready(transcribe_mod.LOCAL_FINETUNED_WHISPER_DIR):
            ft_resolved = transcribe_mod._resolve_whisper_model_name("large-v3-turbo", prefer_finetuned=True)
            self.assertEqual(ft_resolved, str(transcribe_mod.LOCAL_FINETUNED_WHISPER_DIR))

        # Zero-signal LID output (raw_en=0, raw_vi=0) must classify as 'unknown', NOT 'vi'
        class _ZeroLidTranscriber:
            device = "cpu"
            def detect_language_batch(self, chunks, **_kw):
                return [{"raw_en": 0.0, "raw_vi": 0.0, "p_en": 0.0, "p_vi": 0.0, "p_nospeech": 0.0} for _ in chunks]

        analyzer = ClassroomLanguageAnalyzer(transcriber=_ZeroLidTranscriber(), device="cpu")
        analyzer.config.enable_denoise = False
        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        wav = (0.3 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
        with patch("classroom_lang.analyzer._load_mono_16k", return_value=wav), \
             patch("classroom_lang.analyzer._detect_speech_windows", return_value=[(0, len(wav))]):
            out = analyzer.analyze("dummy.wav")
        self.assertEqual(out["overall"]["vi_percent"], 0.0)
        self.assertEqual(out["overall"]["en_percent"], 0.0)
        self.assertEqual(out["overall"]["unknown_percent"], 100.0)

    def test_speech_gate_rejects_silence_white_noise_and_agc_hum(self):
        import numpy as np
        from infer.pipeline import _verify_human_speech_activity

        sr = 16000
        dur = 2.0
        n = int(sr * dur)
        rng = np.random.default_rng(42)

        # 1. Pure silence
        ok_sil, _, _ = _verify_human_speech_activity(np.zeros(n, dtype=np.float32), sr)
        self.assertFalse(ok_sil)

        # 2. High-amplitude AGC-boosted white noise (peak ~0.4, flat spectrum)
        white = rng.normal(0.0, 0.12, n).astype(np.float32)
        ok_white, _, _ = _verify_human_speech_activity(white, sr)
        self.assertFalse(ok_white)

        # 3. Stationary low-frequency hum (60Hz + 120Hz, peak ~0.3)
        t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
        hum = (0.20 * np.sin(2 * np.pi * 60 * t) + 0.10 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
        ok_hum, _, _ = _verify_human_speech_activity(hum, sr)
        self.assertFalse(ok_hum)

        # 4. Speech-like modulated voice-band harmonic signal should PASS
        voice = (
            (0.25 * np.sin(2 * np.pi * 500 * t) + 0.15 * np.sin(2 * np.pi * 1100 * t))
            * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
        ).astype(np.float32)
        ok_voice, sp_sec, _ = _verify_human_speech_activity(voice, sr)
        self.assertTrue(ok_voice)
        self.assertGreater(sp_sec, 0.25)

    def test_read_aloud_coverage_and_continuous_scaling(self):
        from infer.pipeline import _compute_read_aloud_coverage, _apply_read_aloud_completeness

        ref = "The quick brown fox jumps over the lazy dog near the river."
        self.assertEqual(_compute_read_aloud_coverage("", ref), 0.0)
        self.assertLess(_compute_read_aloud_coverage("hello goodbye thank you", ref), 0.08)
        partial_cov = _compute_read_aloud_coverage("The quick brown fox", ref)
        self.assertGreater(partial_cov, 0.20)
        self.assertLess(partial_cov, 0.50)
        full_cov = _compute_read_aloud_coverage(ref, ref)
        self.assertEqual(full_cov, 1.0)

        self.assertEqual(_apply_read_aloud_completeness(6.0, 0.0), 1.0)
        scaled_partial = _apply_read_aloud_completeness(6.0, partial_cov)
        self.assertGreater(scaled_partial, 1.0)
        self.assertLess(scaled_partial, 3.8)
        self.assertEqual(_apply_read_aloud_completeness(6.0, 0.95), 6.0)

    def test_calibrate_scores_completeness_attenuation(self):
        from infer.pipeline import SpeakingPipeline

        normal = SpeakingPipeline.calibrate_scores_with_phonemes(
            {"total": 6.5, "accuracy": 6.5, "prosodic": 6.5, "completeness": 8.5},
            [],
            config={},
        )
        low_comp = SpeakingPipeline.calibrate_scores_with_phonemes(
            {"total": 6.5, "accuracy": 6.5, "prosodic": 6.5, "completeness": 0.5},
            [],
            config={},
        )
        self.assertGreater(normal["p"], 3.5)
        self.assertLess(low_comp["p"], 2.0)
        self.assertGreaterEqual(low_comp["p"], 1.0)
        # Missing completeness field leaves legacy behavior identical
        no_comp = SpeakingPipeline.calibrate_scores_with_phonemes(
            {"total": 6.5, "accuracy": 6.5, "prosodic": 6.5},
            [],
            config={},
        )
        self.assertEqual(normal["p"], no_comp["p"])


if __name__ == "__main__":
    unittest.main()
