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
        inst.model_name = "large-v3"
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
            text, used_lang = inst._run_ct2_transcribe(
                np.zeros(1600, dtype=np.float32),
                language="en",
                prompt="Teacher says hi.",
            )

        self.assertEqual(text, "Hello world.")
        self.assertEqual(used_lang, "en")
        mock_fb.assert_called_once()
        # Unknown kwargs like max_new_tokens/vad_filter should have been stripped on CUDA call
        self.assertNotIn("max_new_tokens", captured_kwargs[0])
        self.assertIn("initial_prompt", captured_kwargs[0])
        # CPU params stripped initial_prompt cleanly
        self.assertNotIn("initial_prompt", captured_kwargs[1])
        # Calling .to("cuda:0") after CUDA failure must keep CPU device
        inst.to("cuda:0")
        self.assertEqual(inst.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
