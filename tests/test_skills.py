import shutil
import unittest
from datetime import date, datetime

import datatools
import datetime_skill
from config import WORKSPACE
from nlp_engine import parse_command
from security import Intent, ValidationState, validate

NOW = datetime(2026, 12, 7, 14, 35)


class DateTimeTests(unittest.TestCase):
    def ask(self, text, lang="en"):
        slots = datetime_skill.parse(text)
        self.assertIsNotNone(slots, text)
        return datetime_skill.answer(slots, NOW, lang)[0]

    def test_today_and_time(self):
        self.assertEqual(self.ask("what day is today"), "Today is Monday, December 7, 2026.")
        self.assertEqual(self.ask("what time is it"), "It's 2:35 PM.")
        self.assertEqual(self.ask("النهارده ايه", "ar"), "اليوم هو الاثنين 7 ديسمبر 2026.")
        self.assertEqual(self.ask("ما تاريخ اليوم؟", "ar"), "اليوم هو الاثنين 7 ديسمبر 2026.")
        self.assertEqual(self.ask("كم الساعة الآن؟", "ar"), "الساعة الآن 14:35.")

    def test_days_until(self):
        self.assertTrue(self.ask("how many days until December 25").startswith("18 days until Friday"))
        self.assertTrue(self.ask("how many days left until new year").startswith("25 days until Friday, January 1, 2027"))
        self.assertEqual(self.ask("فاضل كام يوم على ٢٥ ديسمبر", "ar"), "يتبقى 18 يومًا على الجمعة 25 ديسمبر 2026.")
        self.assertEqual(self.ask("كم يومًا يتبقى على رأس السنة؟", "ar"), "يتبقى 25 يومًا على الجمعة 1 يناير 2027.")
        self.assertIn("4 أيام", self.ask("فاضل كام يوم على الجمعه", "ar"))

    def test_resolve_date_forms(self):
        today = NOW.date()
        self.assertEqual(datetime_skill.resolve_date("in 10 days", today), date(2026, 12, 17))
        self.assertEqual(datetime_skill.resolve_date("next friday", today), date(2026, 12, 11))
        self.assertEqual(datetime_skill.resolve_date("1/1", today), date(2027, 1, 1))
        self.assertEqual(datetime_skill.resolve_date("بعد يومين", today), date(2026, 12, 9))
        self.assertEqual(datetime_skill.resolve_date("2027-03-01", today), date(2027, 3, 1))

    def test_not_date_questions(self):
        for text in ("open spotify", "create a file named today", "list files"):
            self.assertIsNone(datetime_skill.parse(text), text)


class DataToolsTests(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        WORKSPACE.mkdir(parents=True)
        (WORKSPACE / "sales.csv").write_text(
            "name,region,price\nAhmed,Cairo,120\nSara,Giza,80\nOmar,Cairo,200\n", encoding="utf-8")

    def run_cmd(self, text):
        parsed = parse_command(text)
        result = validate(parsed)
        return parsed, result

    def test_routing_and_confirmation(self):
        parsed, result = self.run_cmd("Delete column region from sales dot csv.")
        self.assertEqual(parsed.intent, Intent.DATA_DELETE_COLUMN)
        self.assertEqual(result.state, ValidationState.NEEDS_CONFIRM)
        self.assertEqual(result.confirm_prompt, "Delete column region from sales.csv?")
        parsed, result = self.run_cmd("search for Ahmed in sales")
        self.assertEqual((parsed.intent, result.state), (Intent.FILE_SEARCH, ValidationState.SAFE))
        parsed, _ = self.run_cmd("Write Buy milk and eggs in notes.")
        self.assertEqual(parsed.slots, {"text": "Buy milk and eggs", "file": "notes"})

    def test_missing_file_is_blocked(self):
        _, result = self.run_cmd("search for x in nothing_here")
        self.assertEqual(result.state, ValidationState.BLOCKED)

    def test_edit_and_undo(self):
        path = WORKSPACE / "sales.csv"
        before = path.read_text(encoding="utf-8")
        out = datatools.delete_column(path, "region")
        self.assertTrue(out.ok)
        self.assertNotIn("region", path.read_text(encoding="utf-8"))
        datatools.undo()
        self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_write_creates_then_undo_removes(self):
        target = datatools.resolve_target("notes", must_exist=False)
        datatools.write_text(target, "hello")
        self.assertEqual(target.read_text(encoding="utf-8"), "hello\n")
        datatools.undo()
        self.assertFalse(target.exists())

    def test_stats_and_search(self):
        path = WORKSPACE / "sales.csv"
        self.assertEqual(datatools.column_stats(path, "price", "sum").spoken, "Total price: 400 (3 rows).")
        self.assertEqual(datatools.column_stats(path, "C", "max").spoken, "Highest price: 200 (3 rows).")
        self.assertIn("Found 2 matches", datatools.search(path, "cairo").spoken)

    def test_dashboard_is_self_contained(self):
        out = datatools.dashboard(WORKSPACE / "sales.csv")
        page = out.open_path.read_text(encoding="utf-8")
        self.assertIn("<svg", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("http", page.split("<body>", 1)[1])

    def test_backups_hidden_from_list(self):
        from executor import _list_workspace

        datatools.write_text(datatools.resolve_target("notes", must_exist=False), "x")
        self.assertFalse(any(".ks_backups" in row for row in _list_workspace(WORKSPACE)))

    def test_guard_still_first(self):
        parsed, result = self.run_cmd("delete rows with all from sales")
        self.assertEqual(parsed.intent, Intent.DANGEROUS)
        self.assertEqual(result.state, ValidationState.BLOCKED)


class ConversationWordsTests(unittest.TestCase):
    def test_end_words(self):
        for text in ("bye", "Thanks.", "that's all", "شكرا", "خلاص"):
            self.assertEqual(parse_command(text).intent, Intent.CONVERSATION_END, text)

    def test_commands_unaffected(self):
        self.assertEqual(parse_command("open spotify").intent, Intent.OPEN_APP)
        self.assertEqual(parse_command("list files").intent, Intent.LIST_FILES)


class SpeechFallbackTests(unittest.TestCase):
    def test_arabic_text_uses_english_alt_without_arabic_voice(self):
        from tts_engine import TTSEngine

        said = []

        class FakeVoice:
            supports_arabic = False

            def say(self, text):
                said.append(text)

            def stop(self):
                pass

        engine = TTSEngine.__new__(TTSEngine)
        TTSEngine.__init__(engine, enabled=False)
        engine._failed = False
        engine._voice = FakeVoice()
        import queue
        import threading

        engine._queue = queue.Queue()
        engine.speak("فاضل يومين", alt="Two days left.")
        engine.speak("بس كده")
        engine.speak("Hello.")
        engine._queue.put(None)
        orig = __import__("tts_engine")._make_voice
        __import__("tts_engine")._make_voice = lambda: engine._voice
        try:
            t = threading.Thread(target=engine._loop)
            t.start()
            t.join(5)
        finally:
            __import__("tts_engine")._make_voice = orig
        self.assertEqual(said, ["Two days left.", "Hello."])


if __name__ == "__main__":
    unittest.main()
