import unittest
from unittest.mock import MagicMock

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
        # Live-bug case: en='open google.' vs forced-ar junk with better score bias.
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
        engine = STTEngine(backend="whisper", model="tiny")
        engine.language = "auto"
        engine.ready.set()
        engine._model = MagicMock()
        engine._model_en = MagicMock()
        engine.bilingual = True
        return engine

    def test_auto_prefers_english_leg(self):
        engine = self._engine()
        info_en = MagicMock(language="en", language_probability=0.9)
        info_ar = MagicMock(language="ar", language_probability=0.4)
        seg_en = MagicMock(text="list files", no_speech_prob=0.1, avg_logprob=-0.2)
        # Thin forced-ar hallucination — must not steal English.
        seg_ar = MagicMock(text="نعم", no_speech_prob=0.1, avg_logprob=-0.1)

        engine._model_en.transcribe.return_value = ([seg_en], info_en)
        engine._model.transcribe.return_value = ([seg_ar], info_ar)

        import numpy as np

        en = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertEqual(en.language, "en")
        self.assertFalse(en.uncertain)
        self.assertEqual(parse_command(en.text, language=en.language).intent, Intent.LIST_FILES)
        engine._model_en.transcribe.assert_called()
        engine._model.transcribe.assert_called()

    def test_auto_prefers_arabic_script(self):
        engine = self._engine()
        info_en = MagicMock(language="en", language_probability=0.5)
        info_ar = MagicMock(language="ar", language_probability=0.7)
        seg_en = MagicMock(text="open the files", no_speech_prob=0.1, avg_logprob=-0.9)
        seg_ar = MagicMock(text="وريني الملفات", no_speech_prob=0.1, avg_logprob=-0.25)
        seg_ar_ref = MagicMock(text="وريني الملفات", no_speech_prob=0.1, avg_logprob=-0.2)

        engine._model_en.transcribe.return_value = ([seg_en], info_en)
        # Probe (no prompt) then refine (with prompt).
        engine._model.transcribe.side_effect = [
            ([seg_ar], info_ar),
            ([seg_ar_ref], info_ar),
        ]

        import numpy as np

        ar = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertEqual(ar.language, "ar")
        self.assertFalse(ar.uncertain)
        self.assertIn("ملفات", ar.text)
        self.assertEqual(parse_command(ar.text, language=ar.language).intent, Intent.LIST_FILES)

    def test_low_quality_both_legs_uncertain(self):
        engine = self._engine()
        info = MagicMock(language="nn", language_probability=0.2)
        seg = MagicMock(text="", no_speech_prob=0.9, avg_logprob=-1.2)
        engine._model_en.transcribe.return_value = ([seg], info)
        engine._model.transcribe.return_value = ([seg], info)

        import numpy as np

        result = engine.transcribe(np.zeros(16000, dtype=np.int16))
        self.assertTrue(result.uncertain)


if __name__ == "__main__":
    unittest.main()
