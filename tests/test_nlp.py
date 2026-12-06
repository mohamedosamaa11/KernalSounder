import unittest

from nlp_engine import (
    INTENT_PHRASES,
    answer_to_slot,
    missing_slot,
    parse_command,
    parse_commands,
    split_clauses,
)
from security import Intent


class ParseCommandTests(unittest.TestCase):
    def check(self, text, intent, **slots):
        parsed = parse_command(text)
        self.assertEqual(parsed.intent, intent, f"{text!r} -> {parsed}")
        for key, value in slots.items():
            self.assertEqual(parsed.slots.get(key), value, f"{text!r} -> {parsed.slots}")
        return parsed

    def test_whisper_style_output(self):
        self.check("create a file called notes.txt.", Intent.CREATE_FILE, name="notes.txt")
        self.check("rename old.txt to new.txt.", Intent.RENAME_FILE, source="old.txt", destination="new.txt")
        self.check("delete file report.txt.", Intent.DELETE_FILE, name="report.txt")
        self.check("show me the cpu, ram and disk usage.", Intent.SHOW_USAGE)
        self.check("close firefox please.", Intent.CLOSE_APP, app="firefox")

    def test_spoken_dot(self):
        self.check("create file called notes dot txt", Intent.CREATE_FILE, name="notes.txt")

    def test_wake_word_is_stripped(self):
        self.check("hey Jarvis, open the browser.", Intent.OPEN_APP, app="browser")
        self.check("Jarvis list files", Intent.LIST_FILES)
        self.check("High sounder. Open the browser.", Intent.OPEN_APP, app="browser")
        self.check("Hi Sounder, list files", Intent.LIST_FILES)
        self.check("Hey Nova, open the browser.", Intent.OPEN_APP, app="browser")
        self.check("Hey, Nova. List files.", Intent.LIST_FILES)

    def test_fuzzy_repair(self):
        self.check("crate a file called demo.txt", Intent.CREATE_FILE, name="demo.txt")
        self.check("open fierfox", Intent.OPEN_APP, app="firefox")
        self.check("dellete file report.txt", Intent.DELETE_FILE, name="report.txt")

    def test_names_are_not_fuzzed(self):
        self.check("create folder called projects", Intent.CREATE_FOLDER, name="projects")
        self.check("create folder called labs", Intent.CREATE_FOLDER, name="labs")

    def test_sentence_period_splits(self):
        self.check("Open the browser. Thanks.", Intent.OPEN_APP, app="browser")

    def test_confirm_cancel(self):
        self.check("yes", Intent.CONFIRM)
        self.check("Yes, do it.", Intent.CONFIRM)
        self.check("confirm", Intent.CONFIRM)
        self.check("no, cancel", Intent.CANCEL)

    def test_windows_apps(self):
        self.check("open notepad", Intent.OPEN_APP, app="notepad")
        self.check("open calculator", Intent.OPEN_APP, app="calculator")
        self.check("open excel", Intent.OPEN_APP, app="excel")
        self.check("open discord", Intent.OPEN_APP, app="discord")

    def test_bare_words(self):
        self.check("videos", Intent.OPEN_APP)
        self.check("what apps are available", Intent.LIST_APPS)
        self.check("show processes", Intent.SHOW_PROCESSES)

    def test_dangerous_text_is_refused(self):
        for text in ("rm -rf /", "sudo shutdown now", "format c:"):
            self.assertEqual(parse_command(text).intent, Intent.DANGEROUS, text)

    def test_clause_split_keeps_create_name_clean(self):
        text = "create file called a.txt and open it"
        clauses = split_clauses(text)
        self.assertEqual(clauses[0], "create file called a.txt")
        parsed = parse_command(text)
        self.assertEqual(parsed.intent, Intent.CREATE_FILE)
        self.assertEqual(parsed.slots.get("name"), "a.txt")
        self.assertNotIn("and", parsed.slots.get("name", ""))
        commands = parse_commands(text)
        self.assertEqual(commands[0].intent, Intent.CREATE_FILE)
        self.assertEqual(commands[0].slots.get("name"), "a.txt")

    def test_not_open_app_false_positives(self):
        for text in (
            "move notes.txt to the trash",
            "find files with report",
            "show me the biggest files",
            "open notes.txt",
        ):
            parsed = parse_command(text)
            self.assertNotEqual(parsed.intent, Intent.OPEN_APP, text)
            self.assertNotEqual(parsed.slots.get("app"), "notes.txt", text)

    def test_whats_in_here_variants(self):
        for text in (
            "what's in here",
            "whats in here",
            "what's in the workspace",
            "whats in the workspace",
        ):
            self.check(text, Intent.LIST_FILES)

    def test_rename_asks_for_missing_slots(self):
        parsed = parse_command("rename a.txt")
        self.assertEqual(parsed.intent, Intent.RENAME_FILE)
        self.assertEqual(parsed.slots.get("source"), "a.txt")
        self.assertEqual(missing_slot(parsed), ("destination", "Rename it to what?"))
        bare = parse_command("rename")
        self.assertEqual(bare.intent, Intent.RENAME_FILE)
        self.assertEqual(missing_slot(bare), ("source", "Rename which file?"))
        self.assertEqual(answer_to_slot("destination", "a.txt to b.txt"), "b.txt")

    def test_intent_phrases_round_trip(self):
        for intent, phrases in INTENT_PHRASES.items():
            for phrase in phrases:
                parsed = parse_command(phrase)
                self.assertEqual(
                    parsed.intent,
                    intent,
                    f"phrase {phrase!r} expected {intent.value}, got {parsed.intent.value} {parsed.slots}",
                )


if __name__ == "__main__":
    unittest.main()
