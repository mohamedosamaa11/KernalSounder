import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from security import ValidationState
from triggers import TriggerEngine, prepare_action


class Clock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def set(self, value: float) -> None:
        self.now = value

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _write_config(folder: Path, triggers: list) -> Path:
    path = folder / "triggers.json"
    path.write_text(json.dumps({"triggers": triggers}), encoding="utf-8")
    return path


class FolderTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.watch = self.root / "inbox"
        self.watch.mkdir()
        self.clock = Clock()
        self.engine = TriggerEngine(clock=self.clock)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _load(self, pattern="*.pdf", event="created", cooldown=30):
        cfg = _write_config(self.root, [{
            "id": "new-pdf",
            "type": "folder",
            "path": str(self.watch),
            "pattern": pattern,
            "event": event,
            "cooldown_sec": cooldown,
            "action": "speak:New PDF in Downloads",
        }])
        self.assertEqual(self.engine.load(cfg), 1)

    def test_new_file_fires_once(self):
        self._load()
        self.assertEqual(self.engine.poll(), [])
        (self.watch / "report.pdf").write_text("x")
        fired = self.engine.poll()
        self.assertEqual([t.id for t in fired], ["new-pdf"])
        self.assertEqual(self.engine.poll(), [])

    def test_existing_files_do_not_fire_on_startup(self):
        (self.watch / "old.pdf").write_text("x")
        self._load()
        self.assertEqual(self.engine.poll(), [])

    def test_pattern_filter(self):
        self._load(pattern="*.pdf")
        (self.watch / "notes.txt").write_text("x")
        self.assertEqual(self.engine.poll(), [])
        (self.watch / "doc.pdf").write_text("x")
        self.assertEqual([t.id for t in self.engine.poll()], ["new-pdf"])

    def test_cooldown_suppresses_second_fire(self):
        self._load(cooldown=60)
        (self.watch / "a.pdf").write_text("x")
        self.assertEqual(len(self.engine.poll()), 1)
        (self.watch / "b.pdf").write_text("x")
        self.clock.advance(10)
        self.assertEqual(self.engine.poll(), [])
        self.clock.advance(60)
        self.assertEqual([t.id for t in self.engine.poll()], ["new-pdf"])


class TimeTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # Monday 2024-01-01 09:00 local — build a timestamp via datetime
        self.monday_9 = datetime(2024, 1, 1, 9, 0, 0).timestamp()
        self.clock = Clock(self.monday_9)
        self.engine = TriggerEngine(clock=self.clock)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _load(self, days=None):
        cfg = _write_config(self.root, [{
            "id": "morning",
            "type": "time",
            "at": "09:00",
            "days": days if days is not None else ["sun", "mon", "tue", "wed", "thu"],
            "cooldown_sec": 1,
            "action": "show cpu ram and disk usage",
        }])
        self.assertEqual(self.engine.load(cfg), 1)

    def test_fires_once_per_day(self):
        self._load()
        self.assertEqual([t.id for t in self.engine.poll()], ["morning"])
        self.clock.advance(30)
        self.assertEqual(self.engine.poll(), [])
        # next day same minute
        self.clock.set(datetime(2024, 1, 2, 9, 0, 0).timestamp())  # Tuesday
        self.assertEqual([t.id for t in self.engine.poll()], ["morning"])

    def test_excluded_day(self):
        # 2024-01-05 is Friday
        self.clock.set(datetime(2024, 1, 5, 9, 0, 0).timestamp())
        self._load(days=["sun", "mon", "tue", "wed", "thu"])
        self.assertEqual(self.engine.poll(), [])


class AppTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.running = set()
        self.clock = Clock()
        self.engine = TriggerEngine(
            clock=self.clock,
            process_names=lambda: set(self.running),
        )
        # Production defaults disable app triggers for weak PCs; tests force them on.
        import triggers as triggers_mod

        self._prev_app = triggers_mod.TRIGGER_APP_ENABLED
        triggers_mod.TRIGGER_APP_ENABLED = True

    def tearDown(self) -> None:
        import triggers as triggers_mod

        triggers_mod.TRIGGER_APP_ENABLED = self._prev_app
        self.tmp.cleanup()

    def _load(self):
        cfg = _write_config(self.root, [{
            "id": "chrome-open",
            "type": "app",
            "process": "chrome.exe",
            "event": "opened",
            "cooldown_sec": 5,
            "action": "speak:Chrome is open",
        }])
        self.assertEqual(self.engine.load(cfg), 1)

    def test_fires_on_transition_not_while_running(self):
        self._load()
        self.assertEqual(self.engine.poll(), [])
        self.running.add("chrome.exe")
        self.assertEqual([t.id for t in self.engine.poll()], ["chrome-open"])
        self.clock.advance(10)
        self.assertEqual(self.engine.poll(), [])  # still running
        self.running.clear()
        self.engine.poll()  # observe closed
        self.running.add("chrome.exe")
        self.clock.advance(10)
        self.assertEqual([t.id for t in self.engine.poll()], ["chrome-open"])


class ActionSafetyTests(unittest.TestCase):
    def test_needs_confirm_refused(self):
        from config import WORKSPACE
        from security import ensure_workspace

        ensure_workspace()
        target = WORKSPACE / "report.txt"
        target.write_text("x", encoding="utf-8")
        try:
            prepared = prepare_action("delete file report.txt")
            self.assertEqual(prepared.kind, "skip")
            self.assertEqual(prepared.skip_reason, ValidationState.NEEDS_CONFIRM.value)
            self.assertTrue(target.exists(), "trigger must not delete the file")
        finally:
            target.unlink(missing_ok=True)

    def test_dangerous_refused(self):
        prepared = prepare_action("format c:")
        self.assertEqual(prepared.kind, "skip")
        self.assertIn(prepared.skip_reason, {
            ValidationState.BLOCKED.value,
            "DANGEROUS",
        })

    def test_speak_allowed(self):
        prepared = prepare_action("speak:Hello there")
        self.assertEqual(prepared.kind, "speak")
        self.assertEqual(prepared.speak_text, "Hello there")

    def test_safe_command_allowed(self):
        prepared = prepare_action("show cpu ram and disk usage")
        self.assertEqual(prepared.kind, "command")
        self.assertEqual(prepared.result.state, ValidationState.SAFE)


class ConfigRobustnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TriggerEngine(clock=Clock())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_malformed_json_disables_without_raising(self):
        bad = self.root / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        count = self.engine.load(bad)
        self.assertEqual(count, 0)
        self.assertFalse(self.engine.enabled)
        self.assertEqual(self.engine.poll(), [])

    def test_missing_folder_skipped(self):
        missing = self.root / "no-such-dir"
        cfg = _write_config(self.root, [{
            "id": "gone",
            "type": "folder",
            "path": str(missing),
            "pattern": "*",
            "action": "speak:hi",
        }, {
            "id": "ok-time",
            "type": "time",
            "at": "12:00",
            "action": "speak:noon",
        }])
        count = self.engine.load(cfg)
        self.assertEqual(count, 1)
        self.assertEqual(self.engine.triggers[0].id, "ok-time")

    def test_save_round_trip_keeps_entries_for_ui(self):
        from triggers import Trigger

        missing = self.root / "no-such-dir"
        cfg = self.root / "ui.json"
        eng = TriggerEngine(cfg)
        eng.save([
            Trigger(id="gone", type="folder", action="speak:hi", path=str(missing), pattern="*"),
            Trigger(id="chrome", type="app", action="speak:Chrome", process="chrome.exe", event="opened"),
        ], cfg)
        self.assertEqual(eng.load(cfg), 1)  # missing folder skipped at runtime
        ui = eng.entries_for_ui()
        self.assertEqual({t.id for t in ui}, {"gone", "chrome"})


if __name__ == "__main__":
    unittest.main()
