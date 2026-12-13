"""Offline unit tests verifying migration to official DeepSeek V4.1 Flash (`deepseek-flash`),
prompt/JSON-object contract, linguistic helpers, and test-audio ground truth integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class DeepSeekMigrationTests(unittest.TestCase):
    def test_env_config_defaults(self):
        import env_config

        self.assertEqual(env_config.DEFAULT_LLM_ENDPOINT, "https://api.deepseek.com/chat/completions")
        self.assertEqual(env_config.DEFAULT_LLM_MODEL, "deepseek-flash")

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test-deepseek"}, clear=False):
            with patch.dict("os.environ", {"LLM_API_KEY": ""}, clear=False):
                self.assertEqual(env_config.get_llm_api_key(), "sk-test-deepseek")

    def test_no_revidapi_or_legacy_model_in_active_source(self):
        scan_files = [
            REPO_ROOT / "env_config.py",
            REPO_ROOT / "backend_api.py",
            REPO_ROOT / "supabase" / "speak_web_schema.sql",
            REPO_ROOT / "scripts" / "make_kaggle.py",
            REPO_ROOT / "infer" / "asr_error_correction.py",
            REPO_ROOT / "infer" / "hybrid_nlp_scorer.py",
            REPO_ROOT / "infer" / "pipeline.py",
            REPO_ROOT / "web" / "next.config.ts",
            REPO_ROOT / "web" / "src" / "lib" / "supabase.ts",
            REPO_ROOT / "web" / "src" / "lib" / "aiEval.ts",
            REPO_ROOT / "web" / "src" / "lib" / "server" / "env.ts",
            REPO_ROOT / "web" / "src" / "lib" / "server" / "aiEvalHandler.ts",
        ]
        for path in scan_files:
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("revidapi.com", content.lower(), msg=f"Found revidapi in {path}")
            self.assertNotIn("deepseek-v4.1-flash", content.lower(), msg=f"Found deepseek-v4.1-flash in {path}")

    def test_post_llm_chat_completion_official_payload_and_sse(self):
        from infer.asr_error_correction import post_llm_chat_completion

        captured = {}

        class FakeResponse:
            ok = True
            status_code = 200
            headers = {"content-type": "text/event-stream"}
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def iter_lines(self, decode_unicode=True):
                yield 'data: {"choices":[{"delta":{"reasoning_content":"hidden thought"}}]}'
                yield 'data: {"choices":[{"delta":{"content":"{\\"corrections\\":"}}]}'
                yield 'data: {"choices":[{"delta":{"content":"[]}"}}]}'
                yield "data: [DONE]"

        fake_sess = MagicMock()

        def fake_post(url, headers=None, json=None, timeout=None, stream=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse()

        fake_sess.post.side_effect = fake_post

        with patch("infer.asr_error_correction._get_http_session", return_value=fake_sess):
            content, status, err = post_llm_chat_completion(
                "https://api.deepseek.com/chat/completions",
                "sk-official-123",
                "deepseek-flash",
                [{"role": "user", "content": "hi"}],
                temperature=0.0,
                stream=True,
                response_format={"type": "json_object"},
                thinking_type="disabled",
            )

        self.assertEqual(status, 200)
        self.assertIsNone(err)
        self.assertEqual(content, '{"corrections":[]}')
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-official-123")
        self.assertNotIn("x-api-key", captured["headers"])
        self.assertEqual(captured["json"]["model"], "deepseek-flash")
        self.assertEqual(captured["json"]["thinking"], {"type": "disabled"})
        self.assertEqual(captured["json"]["response_format"], {"type": "json_object"})
        self.assertNotIn("enable_thinking", captured["json"])

    def test_asr_error_corrector_parses_object_and_array(self):
        from infer.asr_error_correction import AsrErrorCorrector, _parse_json_corrections

        self.assertEqual(
            _parse_json_corrections('{"corrections":[{"id":2,"text":"D-U-C."}]}'),
            [{"id": 2, "text": "D-U-C."}],
        )
        self.assertEqual(
            _parse_json_corrections('[{"id":1,"text":"My name is Du."}]'),
            [{"id": 1, "text": "My name is Du."}],
        )

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
        )
        turns = [
            {"turn_id": 1, "role": "S", "transcript": "My favorite animal is cat."},
            {"turn_id": 2, "role": "S", "transcript": "dee you see"},
        ]
        with patch(
            "infer.asr_error_correction.post_llm_chat_completion",
            return_value=('{"corrections":[{"id":2,"text":"D-U-C."}]}', 200, None),
        ):
            out = corrector.correct_turns(turns)

        self.assertEqual(out[0]["transcript"], "My favorite animal is cat.")
        self.assertEqual(out[1]["transcript"], "D-U-C.")

    def test_deterministic_clean_transcript_normalizes_spellings(self):
        from infer.asr_error_correction import deterministic_clean_transcript

        self.assertEqual(deterministic_clean_transcript("S o p h i a."), "S-O-P-H-I-A.")
        self.assertEqual(deterministic_clean_transcript("Y U."), "Y-U.")
        self.assertEqual(deterministic_clean_transcript("v i n c e"), "V-I-N-C-E.")
        self.assertEqual(deterministic_clean_transcript("d, u, c"), "D-U-C.")
        self.assertEqual(deterministic_clean_transcript("I am."), "I am.")
        self.assertEqual(deterministic_clean_transcript("My name is Du."), "My name is Du.")
        self.assertEqual(deterministic_clean_transcript("My name is duc."), "My name is Duc.")
        self.assertEqual(deterministic_clean_transcript("My name is sophia."), "My name is Sophia.")
        self.assertEqual(deterministic_clean_transcript("My name is D-U."), "My name is Du.")
        self.assertEqual(deterministic_clean_transcript("My name is A-N-N-A."), "My name is Anna.")
        self.assertEqual(deterministic_clean_transcript("My name is D U."), "My name is Du.")

    def test_hybrid_scorer_parses_json_object_and_passes_params(self):
        from infer.hybrid_nlp_scorer import call_single_llm_assessment, evaluate_conversation_linguistics

        turns = [{"index": 1, "teacher_prompt": "What's your name?", "transcript": "My name is Du."}]
        with patch("infer.asr_error_correction.post_llm_chat_completion") as mock_post:
            mock_post.return_value = ('{"scores":[{"i":1,"scorable":true,"fc":7.0,"lr":7.0,"gra":8.0}]}', 200, None)
            scores = call_single_llm_assessment(
                turns,
                endpoint="https://api.deepseek.com/chat/completions",
                model="deepseek-flash",
                api_key="sk-test",
            )

        self.assertEqual(scores, {1: {"scorable": True, "fc": 7.0, "lr": 7.0, "gra": 8.0}})
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["thinking_type"], "disabled")
        self.assertEqual(kwargs["temperature"], 0.0)

        # Verify scorable=False excludes phatic turns from scores and spk_p_mean
        mixed_turns = [
            {"index": 1, "transcript": "My name is Vinh.", "scored": True, "scores": {"p_continuous": 7.0, "fc_acoustic": 7.0}},
            {"index": 2, "transcript": "Six people.", "scored": True, "scores": {"p_continuous": 6.0, "fc_acoustic": 6.0}},
            {"index": 3, "transcript": "Thank you.", "scored": True, "scores": {"p_continuous": 9.0, "fc_acoustic": 9.0}},
        ]
        precomputed = {
            1: {"scorable": True, "fc": 7.0, "lr": 7.0, "gra": 8.0},
            2: {"scorable": True, "fc": 6.0, "lr": 7.0, "gra": 6.0},
            3: {"scorable": False, "skip_reason": "phatic_closing"},
        }
        out = evaluate_conversation_linguistics(mixed_turns, precomputed_llm_results=precomputed)
        self.assertTrue(out[0]["scored"])
        self.assertTrue(out[1]["scored"])
        self.assertFalse(out[2]["scored"])
        self.assertIsNone(out[2]["scores"])
        self.assertEqual(out[2]["eligibility_reason"], "non_substantive:phatic_closing")

    def test_analyze_gra_nlp_catches_plural_noun_sv_error(self):
        from infer.hybrid_nlp_scorer import analyze_gra_nlp

        res = analyze_gra_nlp("My favorite drinks is orange juice.")
        self.assertTrue(res["has_severe_structural_err"])
        self.assertLessEqual(res["gra"], 6.5)

        res_uk = analyze_gra_nlp("My favourite is soda.")
        self.assertTrue(res_uk["has_severe_structural_err"])
        self.assertLessEqual(res_uk["gra"], 6.5)

    def test_ground_truth_json_and_assets(self):
        gt_path = REPO_ROOT / "tests" / "ground_truth_speaking.json"
        data = json.loads(gt_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["students"]), 5)
        self.assertTrue((REPO_ROOT / data["teacher_voice"]).is_file())
        total_turns = 0
        for st in data["students"]:
            self.assertTrue((REPO_ROOT / st["dialogue_audio"]).is_file())
            self.assertTrue((REPO_ROOT / st["student_voice"]).is_file())
            self.assertTrue((REPO_ROOT / st["source_doc"]).is_file())
            total_turns += len(st["turns"])
        self.assertEqual(total_turns, 60)

    def test_start_cloudflare_tunnel_http2_and_fallback(self):
        import io
        import backend_api

        calls: list[list[str]] = []

        class _FakeProc:
            def __init__(self, lines: list[str], returncode: int | None = None):
                self.stdout = io.StringIO("".join(lines))
                self._returncode = returncode

            def poll(self):
                return self._returncode

            def terminate(self):
                self._returncode = -15

            def wait(self, timeout=None):
                return self._returncode

        def fake_popen(cmd, **kwargs):
            calls.append(list(cmd))
            if "--protocol" in cmd:
                return _FakeProc(["ERR failed to dial quic/http2\n"], returncode=1)
            return _FakeProc(["INF +-----------------------------------+\n", "INF | https://demo-tunnel-123.trycloudflare.com |\n"])

        with patch.object(backend_api, "_resolve_cloudflared_bin", return_value="cloudflared"), \
             patch.object(backend_api.subprocess, "Popen", side_effect=fake_popen):
            url = backend_api.start_cloudflare_tunnel(port=8000, timeout_sec=1.0)

        self.assertEqual(url, "https://demo-tunnel-123.trycloudflare.com")
        self.assertEqual(len(calls), 2)
        self.assertIn("--protocol", calls[0])
        self.assertIn("http2", calls[0])
        self.assertNotIn("--protocol", calls[1])

    def test_preload_linux_cuda_libs_safe_on_current_os(self):
        from infer.transcribe import _preload_linux_cuda_libs

        res = _preload_linux_cuda_libs()
        self.assertIsInstance(res, list)
        if not sys.platform.startswith("linux"):
            self.assertEqual(res, [])

    def test_whisper_transcriber_filters_kwargs_and_falls_back_to_cpu(self):
        import numpy as np
        import torch
        from types import SimpleNamespace
        from infer.transcribe import WhisperTranscriber

        inst = WhisperTranscriber.__new__(WhisperTranscriber)
        inst.model_name = "large-v3-turbo"
        inst.language = "en"
        inst._explicit_auto = False
        inst.allowed_languages = ("en",)
        inst.max_new_tokens = 440
        inst.beam_size = 5
        inst.patience = 1.0
        inst._cpu_threads = 0
        inst.compute_type = "float16"
        inst._cuda_compute_type = "float16"
        inst.device = torch.device("cuda:0")
        inst._cuda_device = torch.device("cuda:0")
        inst._cuda_failed = False
        inst._retried_linux_preload = True  # skip preload retry to test immediate CPU fallback
        inst._ct2_lock = MagicMock()
        inst._ct2_lock.__enter__ = MagicMock(return_value=None)
        inst._ct2_lock.__exit__ = MagicMock(return_value=False)
        inst._transcribe_params = frozenset({"language", "task", "beam_size", "initial_prompt"})

        captured_kwargs = []

        class _CudaModel:
            max_length = 448
            model = None

            def transcribe(self, wav_np, **kwargs):
                captured_kwargs.append(dict(kwargs))
                raise RuntimeError("Library libcudnn_ops.so.9 is not found or cannot be loaded")

        class _CpuModel:
            max_length = 448
            model = None

            def transcribe(self, wav_np, **kwargs):
                captured_kwargs.append(dict(kwargs))
                seg = SimpleNamespace(text="Hello world.", no_speech_prob=0.05, avg_logprob=-0.2)
                info = SimpleNamespace(language="en")
                return [seg], info

        inst.model = _CudaModel()

        def _fake_fallback(reason: str):
            inst._cuda_failed = True
            inst._cuda_device = None
            inst.device = torch.device("cpu")
            inst.compute_type = "int8"
            inst.model = _CpuModel()
            inst._transcribe_params = frozenset({"language", "task", "beam_size"})

        with patch.object(inst, "_fallback_to_cpu", side_effect=_fake_fallback) as mock_fb:
            text, used_lang, alt_text, avg_lp = inst._run_ct2_transcribe(
                np.zeros(1600, dtype=np.float32),
                language="en",
                prompt="Teacher says hi.",
            )

        self.assertEqual(text, "Hello world.")
        self.assertEqual(used_lang, "en")
        self.assertEqual(alt_text, "")
        self.assertAlmostEqual(avg_lp, -0.2, places=3)
        mock_fb.assert_called_once()
        # Unknown kwargs like max_new_tokens/vad_filter should have been stripped on CUDA call
        self.assertNotIn("max_new_tokens", captured_kwargs[0])
        self.assertIn("initial_prompt", captured_kwargs[0])
        # CPU params stripped initial_prompt cleanly
        self.assertNotIn("initial_prompt", captured_kwargs[1])
        # Calling .to("cuda:0") after CUDA failure must keep CPU device
        inst.to("cuda:0")
        self.assertEqual(inst.device.type, "cpu")

    def test_build_context_prompt_for_turn_extracts_concise_question(self):
        from infer.pipeline import build_context_prompt_for_turn

        self.assertEqual(
            build_context_prompt_for_turn("oh you like coca-cola all right so what color do you like"),
            "What color do you like?",
        )
        self.assertEqual(
            build_context_prompt_for_turn("Hello Sophia, how do you spell your name?"),
            "A-B-C-D-E-F-G-H-I-J-K-L-M-N-O-P-Q-R-S-T-U-V-W-X-Y-Z.",
        )
        self.assertIsNone(build_context_prompt_for_turn("Hi, what's your name?"))
        self.assertIsNone(build_context_prompt_for_turn("Thank you."))
        self.assertIsNone(build_context_prompt_for_turn("Okay."))
        self.assertIsNone(build_context_prompt_for_turn("Great."))

    def test_spelling_letter_preservation_and_number_borrowing_guards(self):
        from infer.asr_error_correction import _is_plausible_correction

        # Reject mutating letter-spelling to letters not in primary or alt decodes
        self.assertFalse(_is_plausible_correction("D-G-U-C.", "D-U-K-E.", alt="D-U-C."))
        # Accept letter-spelling refinement backed by alt acoustic decode
        self.assertTrue(_is_plausible_correction("T-H-A-A-O-A.", "K-H-O-A.", alt="K-H-A-A-O-A."))

        # Reject borrowing a number from another student turn (e.g. 'Six people.' -> age)
        self.assertFalse(
            _is_plausible_correction(
                "Am I is all?",
                "I'm six years old.",
                alt="",
                next_teacher_text="Okay.",
                other_student_numbers={"6"},
            )
        )
        # Accept genuine phonetic age recovery not copied from another student turn
        self.assertTrue(
            _is_plausible_correction(
                "Am I is all?",
                "I'm eight years old.",
                alt="I am Ayes Al.",
                next_teacher_text="Okay.",
                other_student_numbers={"6"},
            )
        )

    def test_asr_corrector_dual_hypothesis_timeline_and_alt_stripping(self):
        from infer.asr_error_correction import AsrErrorCorrector

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
        )
        turns = [
            {"turn_id": 1, "role": "T", "transcript": "What is your favorite drink?"},
            {
                "turn_id": 2,
                "role": "S",
                "transcript": "My favorite thing is all the tools.",
                "alt_transcript": "My favorite drink is orange juice.",
            },
            {"turn_id": 3, "role": "S", "transcript": "Thank you.", "alt_transcript": "Thank you."},
        ]

        captured_user_prompt = {}

        def fake_post(endpoint, api_key, model, messages, **kwargs):
            captured_user_prompt["content"] = messages[1]["content"]
            return (
                '{"corrections":[{"id":2,"why":"alt","text":"My favorite drink is orange juice. [alt: ignored]"}]}',
                200,
                None,
            )

        with patch("infer.asr_error_correction.post_llm_chat_completion", side_effect=fake_post):
            out = corrector.correct_turns(turns)

        self.assertIn("[alt: My favorite drink is orange juice.]", captured_user_prompt["content"])
        self.assertNotIn("[alt: Thank you.]", captured_user_prompt["content"])
        self.assertEqual(out[1]["transcript"], "My favorite drink is orange juice.")

    def test_phantom_spelling_guard_and_full_clause_phatic_guard(self):
        from infer.asr_error_correction import _is_plausible_correction
        from infer.hybrid_nlp_scorer import evaluate_conversation_linguistics

        # Phantom-spelling guard blocks non-spelling phrases turning into hyphenated letters
        self.assertFalse(
            _is_plausible_correction(
                "Am I is all?",
                "L-A-S-L.",
                prev_teacher_text="How old are you?",
            )
        )
        # Allows spelled repair when teacher explicitly asked to spell
        self.assertTrue(
            _is_plausible_correction(
                "dee you see",
                "D-U-C.",
                prev_teacher_text="How do you spell your name?",
            )
        )

        # Full-clause phatic guard keeps >4-word clauses scored even if LLM flags scorable=False
        turns = [
            {
                "index": 1,
                "scored": True,
                "transcript": "There are three people in my family.",
                "scores": {"score_pronunciation": 7.5, "score_fluency": 7.5, "p_continuous": 7.5},
            },
            {
                "index": 2,
                "scored": True,
                "transcript": "Thank you.",
                "scores": {"score_pronunciation": 8.0, "score_fluency": 8.0, "p_continuous": 8.0},
            },
        ]
        precomputed = {
            1: {"scorable": False, "skip_reason": "phatic"},
            2: {"scorable": False, "skip_reason": "phatic"},
        }
        out = evaluate_conversation_linguistics(turns, precomputed_llm_results=precomputed)
        self.assertTrue(out[0]["scored"])
        self.assertIsNotNone(out[0]["overall"])
        self.assertFalse(out[1]["scored"])
        self.assertEqual(out[1]["eligibility_reason"], "non_substantive:phatic")

    def test_question_group_number_guard_allows_same_question_elaboration(self):
        from infer.asr_error_correction import AsrErrorCorrector

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
        )
        turns = [
            {"turn_id": 1, "role": "T", "transcript": "How old are you."},
            {"turn_id": 2, "role": "S", "transcript": "How are you all."},
            {"turn_id": 3, "role": "T", "transcript": "How many people are there in your family."},
            {"turn_id": 4, "role": "S", "transcript": "I see people."},
            {"turn_id": 5, "role": "T", "transcript": "There are."},
            {"turn_id": 6, "role": "S", "transcript": "There are six people in my family."},
        ]
        with patch(
            "infer.asr_error_correction.post_llm_chat_completion",
            return_value=('{"corrections":[{"id":2,"text":"I\'m six years old."},{"id":4,"text":"Six people."}]}', 200, None),
        ):
            out = corrector.correct_turns(turns)

        # Cross-question borrowing into 'How old are you.' must stay blocked
        self.assertEqual(out[1]["transcript"], "How are you all.")
        # Same-question elaboration ('There are.' / 'There are six people...') is allowed
        self.assertEqual(out[3]["transcript"], "Six people.")

    def test_viterbi_diarization_absorbs_short_flip_and_switches_on_real_turn(self):
        import numpy as np

        diarize_root = str(REPO_ROOT / "speaker-diarize")
        if diarize_root not in sys.path:
            sys.path.insert(0, diarize_root)
        from speaker_diarize.pipeline import TwoSpeakerSplitter

        obs = np.concatenate([
            np.full(40, -0.35),
            np.full(7, 0.15),
            np.full(30, -0.35),
            np.zeros(6),
            np.full(30, 0.40),
        ])
        vad = np.concatenate([
            np.ones(77, dtype=bool),
            np.zeros(6, dtype=bool),
            np.ones(30, dtype=bool),
        ])
        states = TwoSpeakerSplitter._viterbi_decode_states(obs, vad, p_cont=1.6, p_pause=0.6)
        self.assertTrue(np.all(states[:77] == 1))
        self.assertTrue(np.all(states[83:] == 0))

    def test_export_diarization_clips_preserves_adjacent_non_overlapping_turns(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        from data.audio_preprocess import PreprocessConfig
        from data.silence_split import export_diarization_clips

        sr = 16000
        t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
        base = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        # Loud teacher outside [1.5, 2.1] must not suppress quiet student normalization inside [1.5, 2.1]
        wav = np.where((t >= 1.5) & (t < 2.1), 0.1 * base, 0.9 * base).astype(np.float32)
        segs = [
            {"speaker": "Teacher", "start": 0.0, "end": 1.5},
            {"speaker": "Student", "start": 1.5, "end": 2.1},
            {"speaker": "Teacher", "start": 2.1, "end": 3.0},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "conv.wav"
            sf.write(str(src), wav, sr)
            clips = export_diarization_clips(
                src,
                segs,
                td_path / "clips",
                "Student",
                PreprocessConfig(denoise=False),
                min_duration_sec=0.6,
            )
            self.assertEqual(len(clips), 1)
            self.assertAlmostEqual(clips[0]["start_sec"], 1.5, places=3)
            self.assertAlmostEqual(clips[0]["end_sec"], 2.1, places=3)
            exported_wav, _ = sf.read(clips[0]["path"], dtype="float32")
            self.assertGreaterEqual(float(np.max(np.abs(exported_wav))), 0.85)

    def test_v16_short_turn_bye_bye_and_dehyphenated_llm_name(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        import yaml
        from data.audio_preprocess import PreprocessConfig
        from data.silence_split import export_diarization_clips
        from infer.asr_error_correction import AsrErrorCorrector
        from infer.transcribe import clean_whisper_hallucinations

        self.assertEqual(clean_whisper_hallucinations("Bye bye."), "Bye bye.")
        self.assertEqual(clean_whisper_hallucinations("Thank you for watching."), "")

        corrector = AsrErrorCorrector(
            endpoint="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            api_key="sk-test",
            enable_llm=True,
        )
        turns = [
            {"turn_id": 1, "role": "T", "transcript": "What's your name?"},
            {"turn_id": 2, "role": "S", "transcript": "My name is Yu."},
            {"turn_id": 3, "role": "T", "transcript": "How do you spell your name?"},
            {"turn_id": 4, "role": "S", "transcript": "D-U."},
        ]
        with patch(
            "infer.asr_error_correction.post_llm_chat_completion",
            return_value=('{"corrections":[{"id":2,"text":"My name is D-U."}]}', 200, None),
        ):
            out = corrector.correct_turns(turns)
        self.assertEqual(out[1]["transcript"], "My name is Du.")
        self.assertEqual(out[3]["transcript"], "D-U.")

        sr = 16000
        t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
        wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        segs = [
            {"speaker": "Teacher", "start": 0.0, "end": 1.5},
            {"speaker": "Student", "start": 1.5, "end": 1.9},
            {"speaker": "Teacher", "start": 1.9, "end": 3.0},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "conv_short.wav"
            sf.write(str(src), wav, sr)
            clips = export_diarization_clips(
                src,
                segs,
                td_path / "clips",
                "Student",
                PreprocessConfig(denoise=False),
            )
            self.assertEqual(len(clips), 1)
            self.assertAlmostEqual(clips[0]["duration_sec"], 0.4, places=2)

        cfg = yaml.safe_load((REPO_ROOT / "configs" / "pronunciation.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["asr"]["model_name"], "large-v3-turbo")
        self.assertEqual(cfg["asr"]["beam_size"], 5)
        self.assertEqual(cfg["asr"]["temperature"], [0.0, 0.2, 0.4])
        self.assertAlmostEqual(cfg["asr"]["repetition_penalty"], 1.05)
        self.assertAlmostEqual(cfg["asr"]["compression_ratio_threshold"], 2.2)
        self.assertAlmostEqual(cfg["sentence_split"]["min_segment_sec"], 0.35)
        self.assertAlmostEqual(cfg["diarization"]["boundary_window_sec"], 0.75)
        self.assertAlmostEqual(cfg["diarization"]["switch_penalty_continuous"], 1.45)
        self.assertAlmostEqual(cfg["diarization"]["switch_penalty_pause"], 0.55)

    def test_verify_short_sandwiched_turns_filters_false_flip_and_keeps_real_turn(self):
        import numpy as np

        diarize_root = str(REPO_ROOT / "speaker-diarize")
        if diarize_root not in sys.path:
            sys.path.insert(0, diarize_root)
        from speaker_diarize.pipeline import TwoSpeakerSplitter

        sp = TwoSpeakerSplitter.__new__(TwoSpeakerSplitter)
        sp.short_turn_max_sec = 1.3
        sp.short_turn_min_margin = 0.10
        sp.merge_gap_sec = 0.5

        centers = [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
        v_weak = np.array([0.70, 0.74], dtype=np.float32)
        v_real = np.array([0.55, 0.83], dtype=np.float32)

        class _StubEmbedder:
            def embed_batch(self, chunks):
                self.n_chunks = len(chunks)
                return [v_weak, v_real]

        sp.embedder = _StubEmbedder()
        audio = np.zeros(int(12.0 * 16000), dtype=np.float32)
        segs = [
            {"start": 0.0, "end": 2.0, "cluster": 0},
            {"start": 2.0, "end": 3.0, "cluster": 1},
            {"start": 3.0, "end": 6.0, "cluster": 0},
            {"start": 6.0, "end": 6.7, "cluster": 1},
            {"start": 6.7, "end": 9.0, "cluster": 0},
        ]
        out = sp._verify_short_sandwiched_turns(audio, 16000, segs, centers)
        self.assertEqual(sp.embedder.n_chunks, 2)
        self.assertEqual(len(out), 3)
        self.assertEqual([(round(s["start"], 1), round(s["end"], 1), s["cluster"]) for s in out], [
            (0.0, 6.0, 0),
            (6.0, 6.7, 1),
            (6.7, 9.0, 0),
        ])

    def test_audio_preprocess_disables_whisper_denoise_and_keeps_diarize_denoise(self):
        import numpy as np
        import torch
        import yaml
        import data.audio_preprocess as audio_preprocess
        from data.audio_preprocess import PreprocessConfig, preprocess_waveform

        cfg = yaml.safe_load((REPO_ROOT / "configs" / "pronunciation.yaml").read_text(encoding="utf-8"))
        self.assertFalse(cfg["audio_preprocess"]["denoise"])
        self.assertEqual(float(cfg["audio_preprocess"]["highpass_hz"]), 0.0)
        self.assertTrue(cfg["audio_preprocess"]["peak_normalize"])
        self.assertTrue(cfg["diarization"]["apply_denoise"])
        self.assertFalse(hasattr(audio_preprocess, "_denoise"))
        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("noisereduce", req_text)

        default_cfg = PreprocessConfig()
        self.assertFalse(default_cfg.denoise)
        self.assertEqual(default_cfg.highpass_hz, 0.0)
        self.assertTrue(default_cfg.peak_normalize)

        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        wav = torch.from_numpy((1.07 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32))
        loaded_cfg = PreprocessConfig.from_dict(cfg["audio_preprocess"])
        with patch("data.audio_preprocess._highpass") as mock_highpass:
            out = preprocess_waveform(wav, sr, loaded_cfg)
        mock_highpass.assert_not_called()
        self.assertAlmostEqual(float(out.abs().max()), 0.95, places=2)


if __name__ == "__main__":
    unittest.main()
