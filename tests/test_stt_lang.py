import unittest
from unittest.mock import MagicMock, patch

from nlp_engine import fallback_text, help_text, parse_command
from security import Intent
from stt_engine import (
    STTEngine,
    TranscriptionResult,
    _candidate_score,
    _normalize_lang_code,
    _prefer_arabic,
)


class TranscriptionResultTests(unittest.TestCase):
    def test_string_compat(self):
        r = TranscriptionResult(text=" list files ", language="en", language_probability=0.9)
        self.assertEqual(str(r), " list files ")
        self.assertEqual(r.strip(), "list files")
        self.assertTrue(r)
        empty = TranscriptionResult(uncertain=True, text="hmm", language="en", language_probability=0.2)
        self.assertFalse(empty)


class NormalizeLangTests(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(_normalize_lang_code("AR"), "ar")
        self.assertEqual(_normalize_lang_code("en-US"), "en")
        self.assertIsNone(_normalize_lang_code(None))


class CandidateScoreTests(unittest.TestCase):
    def test_arabic_needs_script(self):
        self.assertLess(_candidate_score("open browser", "ar", -0.2, "اوامر"), -100)
        self.assertGreater(_candidate_score("افتح المتصفح", "ar", -0.2, "اوامر"), -1)

    def test_english_rejects_arabic(self):
        self.assertLess(_candidate_score("افتح المتصفح", "en", -0.2, "Voice commands"), -100)
        self.assertGreater(_candidate_score("open browser", "en", -0.2, "Voice commands"), -1)

    def test_english_beats_thin_arabic_hallucination(self):
        en_text, en_lp = "open google.", -0.24
        ar_text, ar_lp = "حسن.", -0.14
        en_score = _candidate_score(en_text, "en", en_lp, "Voice commands")
        ar_score = _candidate_score(ar_text, "ar", ar_lp, "")
        self.assertFalse(_prefer_arabic(en_text, en_score, en_lp, ar_text, ar_score, ar_lp))

    def test_real_arabic_beats_weak_english(self):
        en_text, en_lp = "lift the algorithm.", -1.15
        ar_text, ar_lp = "وريني الملفات", -0.30
        en_score = _candidate_score(en_text, "en", en_lp, "Voice commands")
        ar_score = _candidate_score(ar_text, "ar", ar_lp, "")
        self.assertTrue(_prefer_arabic(en_text, en_score, en_lp, ar_text, ar_score, ar_lp))


class NlpLanguageRoutingTests(unittest.TestCase):
    def test_english_table(self):
        parsed = parse_command("list files", language="en")
        self.assertEqual(parsed.intent, Intent.LIST_FILES)
        self.assertEqual(parsed.language, "en")
        self.assertIn("list files", help_text("en").lower())

    def test_arabic_table(self):
        parsed = parse_command("وريني الملفات", language="ar")
        self.assertEqual(parsed.intent, Intent.LIST_FILES)
        self.assertEqual(parsed.language, "ar")
        self.assertTrue(fallback_text("ar"))

    def test_script_fallback_when_language_omitted(self):
        self.assertEqual(parse_command("اعمل ملف اسمه تقرير").intent, Intent.CREATE_FILE)
        self.assertEqual(parse_command("create file called notes.txt").intent, Intent.CREATE_FILE)


class AutoDetectRoutingTests(unittest.TestCase):
    def _engine(self):
        engine = STTEngine(backend="whisper", model="base")
        engine.language = "auto"
        engine.ready.set()
        engine.model_name = "base"
        engine._model = MagicMock()
        engine._model_en = None
        engine.bilingual = True
        return engine

    def test_confident_english_one_decode(self):
        engine = self._engine()
        info = MagicMock(language="en", language_probability=0.92)
        seg = MagicMock(text="list files", no_speech_prob=0.1, avg_logprob=-0.2)
        engine._model.transcribe.return_value = ([seg], info)

        import numpy as np

        with patch.object(engine, "_ensure_multilingual"):
            result = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertEqual(result.language, "en")
        self.assertFalse(result.uncertain)
        self.assertEqual(result.decode_count, 1)
        self.assertEqual(engine._model.transcribe.call_count, 1)
        self.assertEqual(parse_command(result.text, language=result.language).intent, Intent.LIST_FILES)

    def test_confident_arabic_one_decode(self):
        engine = self._engine()
        info = MagicMock(language="ar", language_probability=0.88)
        seg = MagicMock(text="وريني الملفات", no_speech_prob=0.1, avg_logprob=-0.25)
        engine._model.transcribe.return_value = ([seg], info)

        import numpy as np

        with patch.object(engine, "_ensure_multilingual"):
            result = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertEqual(result.language, "ar")
        self.assertFalse(result.uncertain)
        self.assertEqual(result.decode_count, 1)
        self.assertEqual(engine._model.transcribe.call_count, 1)
        self.assertEqual(parse_command(result.text, language=result.language).intent, Intent.LIST_FILES)

    def test_mid_arabic_second_decode(self):
        engine = self._engine()
        info1 = MagicMock(language="ar", language_probability=0.60)
        info2 = MagicMock(language="ar", language_probability=0.70)
        seg1 = MagicMock(text="وريني الملفات", no_speech_prob=0.1, avg_logprob=-0.4)
        seg2 = MagicMock(text="وريني الملفات", no_speech_prob=0.1, avg_logprob=-0.2)
        engine._model.transcribe.side_effect = [
            ([seg1], info1),
            ([seg2], info2),
        ]

        import numpy as np

        with patch.object(engine, "_ensure_multilingual"):
            result = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertEqual(result.language, "ar")
        self.assertFalse(result.uncertain)
        self.assertEqual(result.decode_count, 2)
        self.assertEqual(engine._model.transcribe.call_count, 2)

    def test_low_prob_uncertain(self):
        engine = self._engine()
        info = MagicMock(language="en", language_probability=0.20)
        seg = MagicMock(text="hmm", no_speech_prob=0.4, avg_logprob=-1.0)
        engine._model.transcribe.return_value = ([seg], info)

        import numpy as np

        with patch.object(engine, "_ensure_multilingual"):
            result = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertTrue(result.uncertain)
        self.assertEqual(result.decode_count, 1)


if __name__ == "__main__":
    unittest.main()
