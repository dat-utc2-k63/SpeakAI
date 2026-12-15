"""Offline unit tests for 2-stage human transcript review workflow & Qdrant RAG store.

Runs completely offline on Windows without installing `qdrant-client` or `fastembed`.
"""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeEmbedder:
    def embed(self, texts):
        vecs = []
        for t in texts:
            low = (t or "").lower()
            v = [
                1.0 if ("food" in low or "sausage" in low or "sushi" in low) else 0.0,
                1.0 if ("age" in low or "old" in low) else 0.0,
                1.0 if ("spell" in low or "k-h" in low) else 0.0,
                0.1 + 0.01 * min(len(low), 50),
            ]
            vecs.append(v)
        return vecs


class ReviewRagTests(unittest.TestCase):
    def test_is_meaningful_edit_and_deterministic_point_id(self):
        from infer.rag_store import is_meaningful_edit, make_point_id

        # Casing, punctuation, and whitespace only -> NOT meaningful
        self.assertFalse(is_meaningful_edit("My name is du", "My name is Du."))
        self.assertFalse(is_meaningful_edit("  Yes,  it is! ", "Yes, it is."))
        self.assertFalse(is_meaningful_edit("Hello", ""))

        # Lexical / phonetic repair -> meaningful
        self.assertTrue(is_meaningful_edit("Yes, I like sausage.", "Yes, I like sushi."))
        self.assertTrue(is_meaningful_edit("T-H-A-O.", "K-H-O-A."))

        id1 = make_point_id("Yes, I like sausage.", "What food do you like?", "student")
        id2 = make_point_id("  yes i like sausage ", "what food do you like", "S")
        id3 = make_point_id("Yes, I like pizza.", "What food do you like?", "student")
        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)

    def test_rag_store_graceful_noop_when_packages_missing(self):
        from infer.rag_store import AsrCorrectionRagStore

        real_import = builtins.__import__

        def _block_qdrant_imports(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("qdrant_client") or name.startswith("fastembed"):
                raise ImportError(f"Blocked optional package: {name}")
            return real_import(name, globals, locals, fromlist, level)

        store = AsrCorrectionRagStore(url="http://127.0.0.1:6333", enabled=True)
        with patch("builtins.__import__", side_effect=_block_qdrant_imports):
            saved = store.upsert_corrections([
                {"teacher_prompt": "What food?", "asr_before": "sausage", "human_after": "sushi"}
            ])
            hints = store.retrieve_for_turns([
                {"role": "teacher", "transcript": "What food?"},
                {"role": "student", "transcript": "I like sausage."},
            ])
        self.assertEqual(saved, 0)
        self.assertEqual(hints, [])

    def test_rag_store_upsert_and_retrieve_with_mocked_client(self):
        from infer.rag_store import AsrCorrectionRagStore, format_rag_hints_block

        fake_client = MagicMock()
        fake_client.collection_exists.return_value = False
        store = AsrCorrectionRagStore(
            client=fake_client,
            embedder=_FakeEmbedder(),
            enabled=True,
        )

        saved = store.upsert_corrections([
            # Unchanged casing -> skipped
            {"teacher_prompt": "How are you?", "asr_before": "i am fine", "human_after": "I am fine.", "role": "student"},
            # Meaningful edit -> saved
            {"teacher_prompt": "What food do you like?", "asr_before": "I like sausage.", "human_after": "I like sushi.", "role": "student"},
            # Duplicate normalized -> deduplicated
            {"teacher_prompt": "what food do you like", "asr_before": "i like sausage", "human_after": "I like sushi.", "role": "student"},
        ])
        self.assertEqual(saved, 1)
        fake_client.create_collection.assert_called_once()
        fake_client.upsert.assert_called_once()
        upserted_points = fake_client.upsert.call_args.kwargs["points"]
        self.assertEqual(len(upserted_points), 1)
        payload = upserted_points[0]["payload"] if isinstance(upserted_points[0], dict) else upserted_points[0].payload
        self.assertEqual(payload["asr_before"], "I like sausage.")
        self.assertEqual(payload["human_after"], "I like sushi.")
        self.assertEqual(payload["teacher_prompt"], "What food do you like?")

        fake_client.collection_exists.return_value = True
        fake_client.query_points.return_value = SimpleNamespace(points=[
            SimpleNamespace(
                score=0.91,
                payload={
                    "teacher_prompt": "What food do you like?",
                    "asr_before": "I like sausage.",
                    "human_after": "I like sushi.",
                    "role": "student",
                },
            ),
            SimpleNamespace(
                score=0.50,  # Below threshold -> filtered
                payload={
                    "teacher_prompt": "Other?",
                    "asr_before": "foo",
                    "human_after": "bar",
                    "role": "student",
                },
            ),
        ])

        hints = store.retrieve_for_turns(
            [
                {"role": "teacher", "transcript": "What food do you like?"},
                {"role": "student", "transcript": "Yes, sausage."},
            ],
            min_score=0.72,
            max_hints=4,
        )
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0]["human_after"], "I like sushi.")
        block = format_rag_hints_block(hints)
        self.assertIn("[RAG_HINTS]", block)
        self.assertIn('ASR: "I like sausage." -> "I like sushi."', block)

    def test_asr_error_corrector_injects_rag_hints_and_keeps_guards(self):
        from infer.asr_error_correction import AsrErrorCorrector

        fake_rag = MagicMock()
        fake_rag.enabled = True
        fake_rag.retrieve_for_turns.return_value = [
            {
                "teacher_prompt": "What food do you like?",
                "asr_before": "I like sausage.",
                "human_after": "I like sushi.",
                "score": 0.92,
            }
        ]

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
            rag_store=fake_rag,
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

        self.assertIn("[RAG_HINTS]", captured["system"])
        self.assertIn("[RAG_HINTS]", captured["user"])
        self.assertIn('"I like sausage." -> "I like sushi."', captured["user"])
        # RAG-assisted food fix accepted
        self.assertEqual(out[3]["transcript"], "Yes, I like sushi.")
        # Cross-turn number borrowing into age turn MUST still be blocked by deterministic guard
        self.assertEqual(out[1]["transcript"], "Am I is all?")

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

        with patch("infer.hybrid_nlp_scorer.call_single_llm_assessment", return_value={1: {"scorable": True, "fc": 7.5, "lr": 7.5, "gra": 7.5}}), \
             patch("infer.hybrid_nlp_scorer.evaluate_conversation_linguistics", side_effect=lambda sents, **kw: sents), \
             patch("models.pronunciation_scorer.PronunciationScorer.generate_transformer_feedback", return_value={"summary": "ok", "tips": []}):
            res = pipe.score_confirmed_conversation(prepared, confirmed)

        self.assertEqual(res["mode"], "teacher_student")
        self.assertEqual(res["teacher"]["sentence_count"], 1)
        self.assertEqual(res["student"]["sentence_count"], 1)
        self.assertEqual(res["student"]["sentences"][0]["transcript"], "I like sushi.")
        self.assertEqual(res["student"]["sentences"][0]["teacher_prompt"], "What food do you like?")
        self.assertEqual(len(res["dialogue"]["turns"]), 2)

    def test_backend_two_stage_review_confirm_and_cancel_endpoints(self):
        from fastapi.testclient import TestClient
        import backend_api

        fake_rag = MagicMock()
        fake_rag.upsert_corrections.return_value = 1
        fake_rag.health_status.return_value = {"enabled": True, "connected": True, "points_count": 3}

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
                     patch("infer.rag_store.get_rag_store", return_value=fake_rag), \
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
                        self.assertEqual(conf_json["rag_saved_count"], 1)
                        fake_rag.upsert_corrections.assert_called_once_with([
                            {
                                "teacher_prompt": "what food do you like",
                                "asr_before": "I like sausage.",
                                "human_after": "I like sushi.",
                                "role": "student",
                            }
                        ])

                        res_done = client.get(f"/assess_status/{tid}").json()["data"]
                        self.assertEqual(res_done["status"], "completed")
                        self.assertEqual(res_done["result"]["student"]["transcript"], "I like sushi.")

                        # 3. Health check includes qdrant summary
                        res_health = client.get("/health")
                        self.assertEqual(res_health.status_code, 200)
                        self.assertEqual(res_health.json()["qdrant"]["points_count"], 3)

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

        hi = SpeakingPipeline.calibrate_scores_with_phonemes({"final": 9.5, "accuracy": 9.5}, [])
        mid = SpeakingPipeline.calibrate_scores_with_phonemes({"final": 8.15, "accuracy": 8.15}, [])
        lo = SpeakingPipeline.calibrate_scores_with_phonemes({"final": 6.8, "accuracy": 6.8}, [])
        vlo = SpeakingPipeline.calibrate_scores_with_phonemes({"final": 5.5, "accuracy": 5.5}, [])
        self.assertGreaterEqual(hi["p"], 8.0)
        self.assertEqual(mid["p"], 7.5)
        self.assertLessEqual(lo["p"], 6.5)
        self.assertLessEqual(vlo["p"], 5.5)

        err_turn = analyze_gra_nlp("My mom, Dad, three sister, and me.")
        self.assertTrue(err_turn["has_grammar_cap_65"])
        self.assertLessEqual(err_turn["gra"], 6.5)

        ok_plural = analyze_gra_nlp("There are three people in my family.")
        self.assertFalse(ok_plural["has_grammar_cap_65"])
        self.assertGreaterEqual(ok_plural["gra"], 7.5)

        ok_one = analyze_gra_nlp("I have one cat.")
        self.assertFalse(ok_one["has_grammar_cap_65"])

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
        self.assertTrue(cfg["asr"]["initial_prompt"].strip())
        self.assertTrue(cfg["asr"]["teacher_initial_prompt"].strip())
        sql = (REPO_ROOT / "db" / "migrations" / "002_schema_and_settings_sync.sql").read_text(encoding="utf-8")
        self.assertIn("classroom_analyses", sql)
        self.assertIn("revidapi", sql)

    def test_qdrant_initial_seed_migration_file_and_idempotent_seed(self):
        import json
        from infer.rag_store import AsrCorrectionRagStore, DEFAULT_RAG_SEED_PATH, is_meaningful_edit

        self.assertTrue(DEFAULT_RAG_SEED_PATH.is_file())
        data = json.loads(DEFAULT_RAG_SEED_PATH.read_text(encoding="utf-8"))
        records = data.get("records") or []
        self.assertGreaterEqual(len(records), 18)
        self.assertTrue(all(r["asr_before"].isascii() and r["human_after"].isascii() for r in records))
        for rec in records:
            self.assertTrue(is_meaningful_edit(rec["asr_before"], rec["human_after"]), msg=f"Bad seed rec: {rec}")

        before_set = {r["asr_before"] for r in records}
        for excluded in ("I like blue.", "My favorite food is sushi.", "I'm eight years old.", "My favorite drink is."):
            self.assertNotIn(excluded, before_set)

        fake_client = MagicMock()
        fake_client.collection_exists.return_value = False
        fake_client.count.return_value = SimpleNamespace(count=0)
        store = AsrCorrectionRagStore(client=fake_client, embedder=_FakeEmbedder(), enabled=True)

        seeded_first = store.seed_from_file(DEFAULT_RAG_SEED_PATH, if_empty=True)
        self.assertEqual(seeded_first, len(records))
        fake_client.upsert.assert_called_once()

        # Idempotent skip when collection already has points
        fake_client.collection_exists.return_value = True
        fake_client.count.return_value = SimpleNamespace(count=len(records))
        seeded_second = store.seed_from_file(DEFAULT_RAG_SEED_PATH, if_empty=True)
        self.assertEqual(seeded_second, 0)
        self.assertEqual(fake_client.upsert.call_count, 1)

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


if __name__ == "__main__":
    unittest.main()
