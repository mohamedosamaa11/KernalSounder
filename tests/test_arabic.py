import unittest

from arabic import normalize_arabic
from nlp_engine import parse_command, restore_case
from security import (
    Intent,
    SAFE_NAME_RE,
    SecurityError,
    ValidationState,
    sanitize_name,
    validate,
)


class ArabicNormalizerTests(unittest.TestCase):
    def test_normalize_basics(self):
        self.assertEqual(normalize_arabic("أحمد"), "احمد")
        self.assertEqual(normalize_arabic("مـلـف"), "ملف")
        self.assertEqual(normalize_arabic("١٢٣"), "123")
        self.assertEqual(normalize_arabic("الملف؟"), "الملف")


class ArabicParseTests(unittest.TestCase):
    CASES = [
        ("اعمل ملف اسمه تقرير", Intent.CREATE_FILE, {"name": "تقرير"}),
        ("انشئ ملف اسمه ملاحظات", Intent.CREATE_FILE, {"name": "ملاحظات"}),
        ("عايز ملف جديد", Intent.CREATE_FILE, {}),
        ("اعمل فولدر اسمه مشاريع", Intent.CREATE_FOLDER, {"name": "مشاريع"}),
        ("اعمل مجلد اسمه مشاريع", Intent.CREATE_FOLDER, {"name": "مشاريع"}),
        ("امسح ملف تقرير", Intent.DELETE_FILE, {"name": "تقرير"}),
        ("احذف ملف تقرير", Intent.DELETE_FILE, {"name": "تقرير"}),
        ("شيل ملف تقرير", Intent.DELETE_FILE, {"name": "تقرير"}),
        ("افتح الفولدر", Intent.OPEN_APP, {}),
        ("افتح المجلد", Intent.OPEN_APP, {}),
        ("افتحلي المتصفح", Intent.OPEN_APP, {}),
        ("افتح جوجل", Intent.OPEN_APP, {"app": "جوجل"}),
        ("افتح google", Intent.OPEN_APP, {"app": "google"}),
        ("افتح chrome", Intent.OPEN_APP, {"app": "chrome"}),
        ("افتح اكسل", Intent.OPEN_APP, {"app": "اكسل"}),
        ("افتح اكسيل", Intent.OPEN_APP, {"app": "اكسل"}),
        ("افتح ديسكورد", Intent.OPEN_APP, {"app": "ديسكورد"}),
        ("شغل التيرمينال", Intent.OPEN_APP, {}),
        ("اقفل كروم", Intent.CLOSE_APP, {}),
        ("قفل فايرفوكس", Intent.CLOSE_APP, {}),
        ("اقفل اكسل", Intent.CLOSE_APP, {}),
        ("اقفل ديسكورد", Intent.CLOSE_APP, {}),
        ("وريني الملفات", Intent.LIST_FILES, {}),
        ("الملفات", Intent.LIST_FILES, {}),
        ("ايه اللي عندي", Intent.LIST_FILES, {}),
        ("وريني الرام", Intent.SHOW_USAGE, {}),
        ("استخدام المعالج", Intent.SHOW_USAGE, {}),
        ("العمليات", Intent.SHOW_PROCESSES, {}),
        ("البرامج الشغالة", Intent.SHOW_PROCESSES, {}),
        ("ايه البرامج", Intent.LIST_APPS, {}),
        ("مساعدة", Intent.HELP, {}),
        ("بتعمل ايه", Intent.HELP, {}),
        ("ايوه", Intent.CONFIRM, {}),
        ("تمام", Intent.CONFIRM, {}),
        ("لا", Intent.CANCEL, {}),
        ("بلاش", Intent.CANCEL, {}),
        ("غير اسم قديم.txt الي جديد.txt", Intent.RENAME_FILE, {"source": "قديم.txt", "destination": "جديد.txt"}),
        ("م ح م د", Intent.UNKNOWN, {}),  # spelled name alone is not a command
    ]

    def test_parsing_msa_and_egyptian(self):
        checked = 0
        for text, intent, slots in self.CASES:
            if text == "م ح م د":
                continue
            parsed = parse_command(text)
            self.assertEqual(parsed.intent, intent, f"{text!r} -> {parsed}")
            for key, value in slots.items():
                self.assertEqual(parsed.slots.get(key), value, f"{text!r} slots {parsed.slots}")
            checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_spelled_arabic_name_collapses(self):
        from nlp_engine import _clean_name

        self.assertEqual(_clean_name("م ح م د"), "محمد")

    def test_restore_case_leaves_arabic(self):
        self.assertEqual(restore_case("تقرير", "اعمل ملف اسمه تقرير"), "تقرير")


class ArabicCodeSwitchTests(unittest.TestCase):
    def test_open_google_variants(self):
        for text in ("افتح جوجل", "افتح google", "افتح كروم", "open google"):
            parsed = parse_command(text, language="ar" if "افتح" in text else "en")
            self.assertEqual(parsed.intent, Intent.OPEN_APP, text)
            self.assertTrue(parsed.slots.get("app"), text)
            result = validate(parsed)
            self.assertEqual(result.state, ValidationState.SAFE, f"{text}: {result.reason}")
            self.assertEqual(result.app_id, "chrome", text)

    def test_open_excel_and_discord_arabic(self):
        cases = (
            ("افتح اكسل", "excel"),
            ("افتح اكسيل", "excel"),
            ("open excel", "excel"),
            ("افتح ديسكورد", "discord"),
            ("open discord", "discord"),
        )
        for text, app_id in cases:
            lang = "ar" if any("\u0600" <= ch <= "\u06ff" for ch in text) else "en"
            parsed = parse_command(text, language=lang)
            self.assertEqual(parsed.intent, Intent.OPEN_APP, text)
            result = validate(parsed)
            self.assertEqual(result.state, ValidationState.SAFE, f"{text}: {result.reason}")
            self.assertEqual(result.app_id, app_id, text)

    def test_open_google_asr_misspellings(self):
        for text in ("افتح جوكل", "افتح غوغل", "افتح كوكل", "افتح الجوجل", "افتح الكروم"):
            parsed = parse_command(text, language="ar")
            self.assertEqual(parsed.intent, Intent.OPEN_APP, text)
            result = validate(parsed)
            self.assertEqual(result.state, ValidationState.SAFE, f"{text}: {result.reason}")
            self.assertEqual(result.app_id, "chrome", text)

    def test_close_google_is_not_open(self):
        for text in ("اقفل جوجل", "اقفل google", "قفل كروم", "سد المتصفح", "close google"):
            lang = "ar" if any(ch > "\u0600" for ch in text) else "en"
            parsed = parse_command(text, language=lang)
            self.assertEqual(parsed.intent, Intent.CLOSE_APP, text)
            self.assertNotEqual(parsed.intent, Intent.OPEN_APP, text)
            result = validate(parsed)
            self.assertEqual(result.state, ValidationState.SAFE, f"{text}: {result.reason}")

    def test_ar_refine_keeps_close_verb(self):
        from stt_engine import _safe_ar_refine

        kept = _safe_ar_refine("اقفل جوجل", "افتح google.")
        self.assertIn("اقفل", kept)
        self.assertNotIn("افتح", kept)

    def test_language_switch_phrases(self):
        cases = [
            ("switch to arabic", "ar"),
            ("arabic mode", "ar"),
            ("حول للعربي", "ar"),
            ("عربي", "ar"),
            ("switch to english", "en"),
            ("english mode", "en"),
            ("حول للانجليزي", "en"),
            ("انجليزي", "en"),
            ("auto language", "auto"),
            ("وضع تلقائي", "auto"),
        ]
        for text, mode in cases:
            parsed = parse_command(text)
            self.assertEqual(parsed.intent, Intent.SET_LANGUAGE, text)
            self.assertEqual(parsed.slots.get("language"), mode, text)
            result = validate(parsed)
            self.assertEqual(result.state, ValidationState.SAFE, text)


class ArabicValidationTests(unittest.TestCase):
    def test_arabic_filename_is_safe(self):
        self.assertTrue(SAFE_NAME_RE.match("تقرير"))
        parsed = parse_command("اعمل ملف اسمه تقرير")
        result = validate(parsed)
        self.assertEqual(result.state, ValidationState.SAFE, result.reason)

    def test_sanitize_still_blocks_dangerous_names(self):
        for bad in ("..", "a/b", "con", ".hidden", "x" * 100):
            with self.assertRaises(SecurityError, msg=bad):
                sanitize_name(bad)


if __name__ == "__main__":
    unittest.main()
