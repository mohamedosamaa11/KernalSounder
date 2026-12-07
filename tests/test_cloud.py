import json
import unittest

from cloud_speech import CloudResult, build_prompt, choose_transcript, parse_gemini_response, pick_gemini_model
from nlp_engine import parse_command
from translit import sound_key


def gemini_reply(obj):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(obj, ensure_ascii=False)}]}}]}


class ChooseTranscriptTests(unittest.TestCase):
    def test_arabic_command_beats_confident_english_noise(self):
        r = choose_transcript("افتح سبوتيفاي", "if that's all botify", parse_command)
        self.assertEqual((r.language, r.text), ("ar", "افتح سبوتيفاي"))

    def test_english_command_wins(self):
        r = choose_transcript("كريسماس", "how many days left till Christmas", parse_command)
        self.assertEqual(r.language, "en")

    def test_neither_parses_prefers_real_arabic_sentence(self):
        r = choose_transcript("ده كلام عادي خالص", "this is normal", parse_command)
        self.assertEqual(r.language, "ar")

    def test_empty(self):
        self.assertEqual(choose_transcript("", "", parse_command).text, "")


class GeminiResponseTests(unittest.TestCase):
    def test_reads_command(self):
        r = parse_gemini_response(gemini_reply({
            "transcript": "افتح Spotify لو سمحت", "language": "mixed", "intent": "OPEN_APP",
            "slots": {"app": "spotify"}, "confidence": 0.93}))
        self.assertEqual((r.intent, r.slots, r.language), ("OPEN_APP", {"app": "spotify"}, "ar"))

    def test_unknown_and_forbidden_intents_become_unknown(self):
        for intent in ("FORMAT_DISK", "DANGEROUS", None):
            r = parse_gemini_response(gemini_reply({"transcript": "x", "intent": intent}))
            self.assertEqual(r.intent, "UNKNOWN")

    def test_code_fence_and_non_string_slots(self):
        data = {"candidates": [{"content": {"parts": [{"text": "```json\n" + json.dumps(
            {"transcript": "sum", "intent": "DATA_STATS", "slots": {"file": "sales", "col": None, "x": [1]}}
        ) + "\n```"}]}}]}
        self.assertEqual(parse_gemini_response(data).slots, {"file": "sales"})

    def test_empty_reply_raises(self):
        with self.assertRaises(RuntimeError):
            parse_gemini_response({"candidates": []})


class ModelPickTests(unittest.TestCase):
    def test_newest_full_flash(self):
        names = ["models/gemini-2.0-flash", "models/gemini-2.5-flash", "models/gemini-2.5-flash-lite",
                 "models/gemini-2.5-flash-preview-tts", "models/gemini-2.5-pro", "models/text-embedding-004"]
        self.assertEqual(pick_gemini_model(names), "gemini-2.5-flash")

    def test_preview_only_still_picks(self):
        self.assertEqual(pick_gemini_model(["models/gemini-9.0-flash-preview-01"]), "gemini-9.0-flash-preview-01")

    def test_none(self):
        self.assertIsNone(pick_gemini_model(["models/gemini-2.5-pro"]))

    def test_prompt_lists_context(self):
        prompt = build_prompt(["Spotify", "Discord"], ["demo_sales.csv"])
        self.assertIn("Spotify", prompt)
        self.assertIn("demo_sales.csv", prompt)
        self.assertIn("DATA_STATS", prompt)


class TranslitTests(unittest.TestCase):
    def test_sound_keys_match(self):
        for ar, en in (("سبوتيفاي", "spotify"), ("ديسكورد", "discord"), ("برايس", "price"),
                       ("اكسل", "excel"), ("واتساب", "whatsapp"), ("كروم", "chrome")):
            self.assertEqual(sound_key(ar), sound_key(en), (ar, en))


class NeuralFallbackTests(unittest.TestCase):
    def test_falls_back_to_system_voice_and_alt(self):
        import tts_engine

        said = []

        class System:
            supports_arabic = False

            def say(self, text):
                said.append(text)

            def stop(self):
                pass

        voice = tts_engine._NeuralVoice.__new__(tts_engine._NeuralVoice)
        voice._fallback = System()
        voice._offline_until = 0.0
        voice._playing = False

        def boom(*_a, **_k):
            raise RuntimeError("no network")

        voice._synthesize = boom
        voice.say("Opening Spotify.")
        voice.say("فاضل يومين", "Two days left.")
        voice.say("بس كده")
        self.assertEqual(said, ["Opening Spotify.", "Two days left."])


class LenientJsonTests(unittest.TestCase):
    def test_repairs_bad_escapes(self):
        from cloud_speech import _loads_lenient

        bad = '{"transcript": "x", "slots": {"col": "price' + chr(92) + 'x"}, "z": "a' + chr(92) + 'uZZ"}'
        obj = _loads_lenient(bad)
        self.assertEqual(obj["transcript"], "x")
        self.assertIn("price", obj["slots"]["col"])


class TimeoutIsNotOfflineTests(unittest.TestCase):
    def test_slow_gemini_falls_back_to_google_without_going_offline(self):
        import cloud_speech as cs

        c = cs.CloudSpeech()
        c._model_names = ["gemini-flash-lite-latest"]
        os_key = cs.gemini_key
        cs.gemini_key = lambda: "test"
        real_http = cs._http_json

        def slow(*_a, **_k):
            raise cs.OfflineError("The read operation timed out")

        cs._http_json = slow
        c.google_dual = lambda audio, timeout=8.0: CloudResult(text="list files", language="en", source="google-en")
        try:
            r = c.understand(__import__("numpy").zeros(16000, dtype="int16"))
        finally:
            cs._http_json = real_http
            cs.gemini_key = os_key
        self.assertEqual(r.text, "list files")
        self.assertTrue(c.online)


if __name__ == "__main__":
    unittest.main()
