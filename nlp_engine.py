"""
KernalSounder — command understanding.

Still no neural NLP: a filler stripper, verb rules, and a spoken-app dictionary
keep RAM near zero while accepting conversational phrasing. A fuzzy matcher
(stdlib difflib) repairs near-miss command words from the recognizer.
"""

from __future__ import annotations

import difflib
import re
from typing import Dict, Optional, Tuple

from arabic import has_arabic, normalize_arabic
from config import SPOKEN_APP_MAP, WAKE_WORDS_TO_STRIP
from guard import danger_reason
from vocabulary import snap_to_vocabulary
from security import Intent, ParsedCommand

_WORD_DOT = re.compile(r"\s*\b(dot|period)\b\s*", re.IGNORECASE)
_SENTENCE_DOT = re.compile(r"\.(?=\s|$)")
_MULTI_SPACE = re.compile(r"\s+")
# Unicode letters/digits (incl. Arabic), plus . _ -
_NON_NAME = re.compile(r"[^\w.\-]", re.UNICODE)

_SPOKEN_REPLACEMENTS = (
    (" under score ", "_"),
    (" underscore ", "_"),
    (" dash ", "-"),
    (" hyphen ", "-"),
    (" minus ", "-"),
    (" fire fox ", " firefox "),
    (" note pad ", " notepad "),
    (" g edit ", " gedit "),
    (" v l c ", " vlc "),
    (" c p u ", " cpu "),
    (" r a m ", " ram "),
    (" work space ", " workspace "),
    (" sub folder ", " folder "),
    (" حوحل ", " جوجل "),
    (" جوگل ", " جوجل "),
    (" جوكل ", " جوجل "),
    (" جوغل ", " جوجل "),
    (" غوغل ", " جوجل "),
    (" كوكل ", " جوجل "),
    (" جوجيل ", " جوجل "),
    (" الجوجل ", " جوجل "),
    (" الكروم ", " كروم "),
    # ASR spellings → canonical keys that exist in SPOKEN_APP_MAP.
    (" اكسيل ", " اكسل "),
    (" إكسيل ", " اكسل "),
    (" إكسل ", " اكسل "),
    (" مايكروسوفت اكسيل ", " مايكروسوفت اكسل "),
    (" ديس كورد ", " ديسكورد "),
    (" ديسكود ", " ديسكورد "),
)

# Longest phrases first so "could you please" wins over "could you".
FILLER_PHRASES = (
    "i would like you to",
    "i would like to",
    "i want you to",
    "i need you to",
    "i'd like you to",
    "i'd like to",
    "could you please",
    "would you please",
    "can you please",
    "if you could",
    "if you can",
    "go ahead and",
    "would you mind",
    "do you mind",
    "i want to",
    "i need to",
    "i wanna",
    "could you",
    "would you",
    "can you",
    "show me the",
    "show me",
    "tell me the",
    "tell me",
    "give me the",
    "give me",
    "what is the",
    "what are the",
    "what's the",
    "whats the",
    "what is",
    "what are",
    "what's",
    "whats",
    "are there any",
    "is there any",
    "are there",
    "is there",
    "do we have",
    "do i have",
    "right now",
    "real quick",
    "for me please",
    "for me",
        "thank you",
    "thanks",
    "please",
    "kindly",
    # Arabic (Egyptian / MSA) fillers
    "لو سمحت",
    "من فضلك",
    "ممكن",
)

FILLER_WORDS = frozenset(
    {
        "please",
        "just",
        "kindly",
        "maybe",
        "actually",
        "simply",
        "really",
        "quickly",
        "hey",
        "hi",
        "hello",
        "yo",
        "um",
        "uh",
        "the",
        "a",
        "an",
        "some",
        "my",
        "your",
        "this",
        "that",
        "those",
        "these",
        "me",
        "now",
        "like",
        "also",
        "then",
        "currently",
        "available",
        # Arabic fillers (normalized forms: ة→ه)
        "يا",
        "عايز",
        "عاوز",
        "كمان",
        "دلوقتي",
        "بقى",
        "حالا",
    }
)

# Do not drop these while stripping leftover words — they carry the intent.
INTENT_KEEP_WORDS = frozenset(
    {
        "list",
        "show",
        "display",
        "create",
        "make",
        "new",
        "touch",
        "rename",
        "move",
        "delete",
        "remove",
        "erase",
        "open",
        "launch",
        "start",
        "run",
        "play",
        "watch",
        "close",
        "quit",
        "kill",
        "stop",
        "exit",
        "help",
        "cpu",
        "ram",
        "memory",
        "disk",
        "usage",
        "process",
        "processes",
        "files",
        "file",
        "folder",
        "folders",
        "directory",
        "apps",
        "applications",
        "confirm",
        "cancel",
        "yes",
        "no",
        "to",
        # Arabic intent carriers (keep while stripping fillers)
        "افتح",
        "افتحلي",
        "شغل",
        "هات",
        "اقفل",
        "قفل",
        "سد",
        "امسح",
        "احذف",
        "شيل",
        "اعمل",
        "انشئ",
        "ملف",
        "ملفات",
        "الملفات",
        "فولدر",
        "مجلد",
        "غير",
        "سمي",
        "وريني",
        "اعرض",
        "مساعدة",
        "الرام",
        "العمليات",
        "عايز",
        "عاوز",
    }
)

OPEN_VERBS = ("open", "launch", "start", "run", "play", "watch")
CLOSE_VERBS = ("close", "quit", "kill", "exit")
CREATE_VERBS = ("create", "make", "new", "touch")
DELETE_VERBS = ("delete", "remove", "erase", "unlink")

_AR_OPEN_VERBS = ("افتح", "افتحلي", "شغل", "هات")
_AR_CLOSE_VERBS = ("اقفل", "قفل", "سد", "اغلق", "اقفلي")
_AR_CREATE_VERBS = ("اعمل", "اعملي", "انشئ", "انشي", "انشاء", "سوي", "يعمل")
_AR_DELETE_VERBS = ("امسح", "احذف", "شيل")
_AR_RENAME_VERBS = ("غير", "سمي")
_AR_LIST_VERBS = ("وريني", "اعرض")
_AR_FILE_WORDS = ("ملف", "ملفا", "ملفات", "الملفات", "مستند", "مستندا")
_AR_FOLDER_WORDS = ("فولدر", "مجلد", "المجلد", "الفولدر", "دليل", "مجلدا")
_AR_USAGE_WORDS = ("الرام", "رام", "المعالج", "الديسك", "ديسك", "استخدام", "حاله", "الجهاز")
_AR_PROCESS_WORDS = ("العمليات", "عمليات", "البرامج", "شغاله")

INTENT_PHRASES: Dict[Intent, Tuple[str, ...]] = {
    Intent.LIST_FILES: (
        "list files",
        "list the files",
        "show files",
        "show the files",
        "list directory",
        "list folder",
        "list contents",
        "what files",
        "what's in the workspace",
        "whats in the workspace",
        "what's in here",
        "whats in here",
        "show workspace",
        "workspace files",
        "files here",
        "contents of workspace",
    ),
    Intent.CREATE_FILE: (
        "create file",
        "create a file",
        "make file",
        "make a file",
        "new file",
        "touch file",
        "make document",
        "create document",
    ),
    Intent.CREATE_FOLDER: (
        "create folder",
        "create a folder",
        "create directory",
        "create a directory",
        "make folder",
        "make a folder",
        "make directory",
        "new folder",
        "mkdir",
    ),
    Intent.RENAME_FILE: (
        "rename file",
        "rename",
        "change name",
        "change the name",
        "move file",
    ),
    Intent.DELETE_FILE: (
        "delete file",
        "delete the file",
        "delete folder",
        "delete the folder",
        "remove file",
        "remove the file",
        "remove folder",
        "erase file",
        "unlink",
    ),
    Intent.OPEN_APP: (
        "open",
        "launch",
        "start",
        "run application",
        "run app",
        # bare "play" / "watch" deleted: unusable alone (no app target)
    ),
    Intent.CLOSE_APP: (
        "close",
        "quit",
        "kill",
        "stop application",
        "exit app",
        "exit application",
    ),
    Intent.SHOW_PROCESSES: (
        "show processes",
        "list processes",
        "running processes",
        "show running programs",
        "running programs",
        "list programs",
        "task list",
        "what is running",
        "what's running",
        "whats running",
        "what is running now",
    ),
    Intent.SHOW_USAGE: (
        "show usage",
        "system usage",
        "cpu usage",
        "ram usage",
        "memory usage",
        "disk usage",
        "show cpu",
        "show ram",
        "show memory",
        "show disk",
        "system status",
        "resource usage",
        "how much memory",
        "how much ram",
        "how much cpu",
        "how much disk",
        "cpu ram",
        "resources",
    ),
    Intent.HELP: (
        "help",
        "what can you do",
        "what do you do",
        "available commands",
        "list commands",
        "how to use",
        "how do i use you",
        "what commands",
    ),
    Intent.SET_LANGUAGE: (
        "switch to arabic",
        "arabic mode",
        "speak arabic",
        "set language arabic",
        "switch to english",
        "english mode",
        "speak english",
        "set language english",
        "auto language",
        "automatic language",
        "bilingual mode",
        "switch to auto",
        "حول للعربي",
        "حول للانجليزي",
        "وضع تلقائي",
    ),
    Intent.LIST_APPS: (
        "what apps are available",
        "what applications are available",
        "what apps",
        "which apps",
        "available apps",
        "list apps",
        "show apps",
        "what can i open",
        "what can you open",
        "apps available",
        "applications available",
    ),
    Intent.CONFIRM: (
        "confirm",
        "yes",
        "yeah",
        "yep",
        "do it",
        "proceed",
        "okay",
        "ok",
        "sure",
        "affirmative",
        "go ahead",
    ),
    Intent.CANCEL: (
        "cancel",
        "no",
        "nope",
        "abort",
        "never mind",
        "nevermind",
        "don't",
        "do not",
        "negative",
        "stop it",
    ),
}

# Egyptian + MSA. Whisper often rewrites Egyptian (فولدر) into MSA (مجلد).
INTENT_PHRASES_AR: Dict[Intent, Tuple[str, ...]] = {
    Intent.LIST_FILES: (
        "الملفات",
        "وريني الملفات",
        "ايه اللي عندي",
        "اعرض الملفات",
        "عرض الملفات",
        "قائمة الملفات",
        "ايه في المجلد",
        "ايه في الفولدر",
    ),
    Intent.CREATE_FILE: (
        "اعمل ملف",
        "انشئ ملف",
        "عايز ملف جديد",
        "عاوز ملف جديد",
        "ملف جديد",
        "انشاء ملف",
    ),
    Intent.CREATE_FOLDER: (
        "اعمل فولدر",
        "اعمل مجلد",
        "انشئ مجلد",
        "انشئ فولدر",
        "مجلد جديد",
        "فولدر جديد",
    ),
    Intent.RENAME_FILE: (
        "غير اسم",
        "سمي",
        "غير اسم الملف",
        "اعادة تسمية",
    ),
    Intent.DELETE_FILE: (
        "امسح",
        "احذف",
        "شيل",
        "امسح ملف",
        "احذف ملف",
        "شيل ملف",
        "امسح المجلد",
        "احذف فولدر",
    ),
    Intent.OPEN_APP: (
        "افتح",
        "افتحلي",
        "شغل",
        "هات",
        "افتح برنامج",
    ),
    Intent.CLOSE_APP: (
        "اقفل",
        "قفل",
        "سد",
        "اقفل البرنامج",
        "قفل التطبيق",
    ),
    Intent.SHOW_USAGE: (
        "استخدام المعالج",
        "الرام",
        "الديسك",
        "حالة الجهاز",
        "حاله الجهاز",
        "وريني الرام",
        "وريني المعالج",
        "استخدام الجهاز",
        "السي بي يو",
    ),
    Intent.SHOW_PROCESSES: (
        "العمليات",
        "البرامج الشغالة",
        "البرامج الشغاله",
        "وريني العمليات",
        "العمليات الجارية",
    ),
    Intent.LIST_APPS: (
        "ايه البرامج",
        "البرامج الموجودة",
        "البرامج الموجوده",
        "ايه اللي اقدر افتحه",
        "البرامج المتاحه",
    ),
    Intent.HELP: (
        "مساعدة",
        "مساعده",
        "بتعمل ايه",
        "ايه اللي تعمله",
        "الاوامر",
    ),
    Intent.SET_LANGUAGE: (
        "حول للعربي",
        "حول الي العربي",
        "وضع عربي",
        "عربي",
        "حول للانجليزي",
        "حول الي الانجليزي",
        "وضع انجليزي",
        "انجليزي",
        "وضع تلقائي",
        "اتوماتيك",
        "اوتوماتيك",
        "switch to arabic",
        "switch to english",
        "auto language",
        "arabic mode",
        "english mode",
    ),
    Intent.CONFIRM: (
        "ايوه",
        "ايوة",
        "اكد",
        "تمام",
        "ماشي",
        "اوك",
    ),
    Intent.CANCEL: (
        "لا",
        "الغي",
        "بلاش",
        "خلاص لا",
        "الغي الامر",
    ),
}

# English-only copy kept for per-utterance routing; INTENT_PHRASES stays the
# merged table so phrase round-trip tests still cover every entry.
INTENT_PHRASES_EN: Dict[Intent, Tuple[str, ...]] = {
    intent: tuple(phrases) for intent, phrases in INTENT_PHRASES.items()
}
for _intent, _phrases in INTENT_PHRASES_AR.items():
    INTENT_PHRASES[_intent] = tuple(INTENT_PHRASES.get(_intent, ())) + tuple(_phrases)

# Every way people introduce a name: "named X", "its name is X", "and call it X" ...
_NAME_INTRO = (
    r"(?:(?:and\s+)?(?:call|name)\s+it|(?:its|it's|it\s+is|the|whose|his|her|with\s+the|with)\s+name\s*(?:is|as|of)?|"
    r"name\s+is|called|named|titled|name|as|"
    r"اسمه|اسمها|اسمو|باسم|اسم)"
)
_NAME_INTRO_RE = re.compile(rf"^(?:{_NAME_INTRO})\s+", re.IGNORECASE)
_CREATE_FILE_RE = re.compile(
    r"(?:create|make|new|touch|اعمل|اعملي|انشئ|انشي|انشاء|سوي|يعمل|عايز|عاوز)\s+"
    r"(?:new\s+)?(?:file|document|ملفا|ملف|مستندا|مستند)(?:\s+(?:جديدا|جديد))?\s*"
    rf"(?:{_NAME_INTRO})?\s*(?P<name>.*)$",
    re.IGNORECASE,
)
_CREATE_FOLDER_RE = re.compile(
    r"(?:create|make|new|اعمل|اعملي|انشئ|انشي|انشاء|سوي)\s+"
    r"(?:new\s+)?(?:folder|directory|dir|فولدر|مجلدا|مجلد)(?:\s+(?:جديدا|جديد))?\s*"
    rf"(?:{_NAME_INTRO})?\s*(?P<name>.*)$",
    re.IGNORECASE,
)
_RENAME_RE = re.compile(
    r"(?:rename|change name of|change the name of|move|غير اسم|سمي)\s+"
    r"(?:file|folder|directory|الملف|المجلد|الفولدر)?\s*"
    r"(?P<source>[\w.\-]+)\s+(?:to|الي|إلى|ل)\s+(?P<destination>[\w.\-]+)",
    re.IGNORECASE,
)
_DELETE_RE = re.compile(
    r"(?:delete|remove|erase|unlink|امسح|احذف|شيل|ازل)\s+"
    r"(?:file|folder|directory|الملف|المجلد|ملف|مجلد|فولدر)?\s*"
    rf"(?:{_NAME_INTRO})?\s*(?P<name>.*)$",
    re.IGNORECASE,
)
_SPELLED_RE = re.compile(
    r"^(?:[a-z0-9][\s\-.,]+){2,}[a-z0-9]$"
    r"|^(?:[\u0600-\u06FF][\s\-.,]+){2,}[\u0600-\u06FF]$",
    re.IGNORECASE,
)
_OPEN_RE = re.compile(
    r"(?:open|launch|start|run|play|watch|افتح|افتحلي|شغل|هات)\s+"
    r"(?:app|application|program|the|برنامج|التطبيق)?\s*"
    r"(?P<app>.+)$",
    re.IGNORECASE,
)
_CLOSE_RE = re.compile(
    r"(?:close|quit|kill|stop|exit|اقفل|قفل|سد)\s+"
    r"(?:app|application|program|the|برنامج|التطبيق)?\s*"
    r"(?P<app>.+)$",
    re.IGNORECASE,
)

_APPS_QUERY_RE = re.compile(
    r"\b(what|which|list|show|available)\b.+\b(apps|applications|software)\b"
    r"|\b(apps|applications)\b.+\b(available|open|use|list)\b"
    r"|\bwhat can i open\b"
    r"|\bwhat can you open\b",
    re.IGNORECASE,
)

_APP_KEYS = tuple(sorted(SPOKEN_APP_MAP.keys(), key=len, reverse=True))

_FALLBACK_TEXT_EN = (
    "Command not recognized. You can ask me to list files, open the browser, "
    "or show cpu usage."
)
_FALLBACK_TEXT_AR = (
    "لم أفهم الأمر. يمكنك أن تقول: اعرض الملفات، أو افتح المتصفح، أو اعرض استخدام الذاكرة."
)
_HELP_TEXT_EN = (
    "You can say: list files; create file called notes.txt; "
    "create folder called projects; rename old.txt to new.txt; "
    "delete file notes.txt; open browser or open google; close firefox; "
    "show processes; or show cpu ram and disk usage. "
    "Say switch to arabic, switch to english, or auto language. "
    "Ask what day it is, or how many days until a date. "
    "With files: write buy milk in notes; read notes; search for Ahmed in sales; "
    "sum of price in sales; statistics of sales; delete column B from sales; "
    "make a dashboard for sales; and undo. Say bye to end the conversation. "
    "Ask what apps are available to hear the app names I know."
)
_HELP_TEXT_AR = (
    "يمكنك أن تقول: اعرض الملفات؛ أنشئ ملفًا اسمه notes.txt؛ "
    "أنشئ مجلدًا اسمه projects؛ غيّر اسم old.txt إلى new.txt؛ "
    "احذف الملف notes.txt؛ افتح المتصفح أو افتح جوجل؛ "
    "أغلق فايرفوكس؛ اعرض العمليات؛ أو اعرض استخدام الذاكرة والمعالج. "
    "قل: حوّل إلى الإنجليزية، أو حوّل إلى العربية، أو الوضع التلقائي. "
    "اسأل: ما تاريخ اليوم؟ أو كم يومًا يتبقى على تاريخ معيّن؟ "
    "ومع الملفات: اكتب اشترِ حليبًا في notes؛ اقرأ notes؛ ابحث عن أحمد في sales؛ "
    "احسب مجموع عمود price في sales؛ إحصائيات sales؛ احذف العمود B من sales؛ "
    "أنشئ لوحة معلومات لـ sales؛ وتراجع. قل: شكرًا، لإنهاء المحادثة. "
    "واسأل: ما البرامج المتاحة؟ لتسمع أسماء البرامج التي أعرفها."
)
_APPS_HELP_TEXT_EN = (
    "I can open the browser, Firefox, Chrome or Edge, "
    "files for the file manager, terminal for the command line, "
    "editor or notepad, the calculator, videos for the video player, "
    "photos, and paint. Try saying open browser, open files, or open terminal."
)
_APPS_HELP_TEXT_AR = (
    "يمكنني فتح المتصفح وفايرفوكس وكروم وجوجل، ومدير الملفات، والطرفية، "
    "والمفكرة، والآلة الحاسبة، ومشغّل الفيديو، والصور، وبرنامج الرسم. "
    "جرّب أن تقول: افتح جوجل، أو افتح المتصفح."
)

def _lang_key(language: Optional[str], text: str = "") -> str:
    """Resolve en|ar from an explicit code or from the utterance script."""
    if language:
        code = language.lower().strip()
        if code.startswith("ar"):
            return "ar"
        if code.startswith("en"):
            return "en"
    if has_arabic(text):
        return "ar"
    return "en"


def fallback_text(language: Optional[str] = None, text: str = "") -> str:
    return _FALLBACK_TEXT_AR if _lang_key(language, text) == "ar" else _FALLBACK_TEXT_EN


def help_text(language: Optional[str] = None, text: str = "") -> str:
    return _HELP_TEXT_AR if _lang_key(language, text) == "ar" else _HELP_TEXT_EN


def apps_help_text(language: Optional[str] = None, text: str = "") -> str:
    return _APPS_HELP_TEXT_AR if _lang_key(language, text) == "ar" else _APPS_HELP_TEXT_EN


# Backward-compatible module defaults (English). Prefer the helpers above.
FALLBACK_TEXT = _FALLBACK_TEXT_EN
HELP_TEXT = _HELP_TEXT_EN
APPS_HELP_TEXT = _APPS_HELP_TEXT_EN

# Words the fuzzy matcher may repair. File names are never in this list.
_COMMAND_VOCAB = tuple(sorted({
    "create", "make", "delete", "remove", "erase", "rename", "open", "launch",
    "close", "quit", "list", "show", "display", "file", "files", "folder",
    "folders", "directory", "processes", "process", "running", "usage", "memory",
    "disk", "workspace", "called", "named", "name", "change", "confirm", "cancel", "help",
    "app", "apps", "application", "applications", "available", "stop", "exit",
}))
_APP_VOCAB = tuple(k for k in SPOKEN_APP_MAP if " " not in k and len(k) >= 4)

# Ordinary words fuzzy_fix must never rewrite into app/command near-misses.
_PLAIN_WORDS = frozenset({
    "move",
    "find",
    "search",
    "show",
    "biggest",
    "largest",
    "trash",
    "bin",
    "sort",
    "copy",
    "last",
    "first",
})
_FIRST_TOKEN_VERBS = frozenset(OPEN_VERBS + CLOSE_VERBS + CREATE_VERBS + DELETE_VERBS)

_LEFTOVER_INTENTS = {
    "files": Intent.LIST_FILES,
    "contents": Intent.LIST_FILES,
    "workspace": Intent.LIST_FILES,
    "directory": Intent.LIST_FILES,
    "cpu": Intent.SHOW_USAGE,
    "ram": Intent.SHOW_USAGE,
    "memory": Intent.SHOW_USAGE,
    "disk": Intent.SHOW_USAGE,
    "usage": Intent.SHOW_USAGE,
    "status": Intent.SHOW_USAGE,
    "resources": Intent.SHOW_USAGE,
    "processes": Intent.SHOW_PROCESSES,
    "process": Intent.SHOW_PROCESSES,
    "tasks": Intent.SHOW_PROCESSES,
    "help": Intent.HELP,
    "commands": Intent.HELP,
    "apps": Intent.LIST_APPS,
    "applications": Intent.LIST_APPS,
    "programs": Intent.SHOW_PROCESSES,
    # Arabic bare leftovers (post normalize_arabic)
    "الملفات": Intent.LIST_FILES,
    "ملفات": Intent.LIST_FILES,
    "العمليات": Intent.SHOW_PROCESSES,
    "عمليات": Intent.SHOW_PROCESSES,
    "الرام": Intent.SHOW_USAGE,
    "رام": Intent.SHOW_USAGE,
    "الديسك": Intent.SHOW_USAGE,
    "مساعدة": Intent.HELP,
    "مساعده": Intent.HELP,
    "البرامج": Intent.LIST_APPS,
}


def _has_any(text: str, words: Tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(word)}\b", text) for word in words)


def normalize_speech(text: str) -> str:
    lowered = (text or "").strip().lower()
    lowered = normalize_arabic(lowered)
    lowered = lowered.replace("’", "'").replace("‘", "'")
    lowered = lowered.replace("what's", "what is").replace("whats", "what is")
    lowered = lowered.replace("i'd", "i would")
    lowered = re.sub(r"[?!,:;\"]+", " ", lowered)
    lowered = _SENTENCE_DOT.sub(" ", lowered)
    lowered = f" {_MULTI_SPACE.sub(' ', lowered)} "
    for src, dst in _SPOKEN_REPLACEMENTS:
        lowered = lowered.replace(src, dst)
    lowered = _WORD_DOT.sub(".", lowered)
    # The multilingual model writes spoken "dot txt" as ".text" ("old.text").
    lowered = re.sub(r"(?<=\w)\.text\b", ".txt", lowered)
    lowered = _MULTI_SPACE.sub(" ", lowered).strip(" .,")
    return lowered


def _dedupe_norm_phrases(phrases: Tuple[str, ...]) -> Tuple[str, ...]:
    seen = []
    for phrase in phrases:
        normalized = normalize_speech(phrase)
        if normalized and normalized not in seen:
            seen.append(normalized)
    return tuple(seen)


# Matching runs on normalize_speech output; keep apostrophe originals for help text.
_INTENT_PHRASES_NORM: Dict[Intent, Tuple[str, ...]] = {
    intent: _dedupe_norm_phrases(phrases) for intent, phrases in INTENT_PHRASES.items()
}
_INTENT_PHRASES_NORM_EN: Dict[Intent, Tuple[str, ...]] = {
    intent: _dedupe_norm_phrases(phrases) for intent, phrases in INTENT_PHRASES_EN.items()
}
_INTENT_PHRASES_NORM_AR: Dict[Intent, Tuple[str, ...]] = {
    intent: _dedupe_norm_phrases(phrases) for intent, phrases in INTENT_PHRASES_AR.items()
}
_FILLER_PHRASES_NORM: Tuple[str, ...] = _dedupe_norm_phrases(FILLER_PHRASES)

# Rebuild after normalize_speech exists so Arabic wake forms (ة→ه) match transcripts.
_WAKE_PREFIX = re.compile(
    r"^(?:(?:" + "|".join(
        re.escape(normalize_speech(w)) for w in sorted(
            {normalize_speech(x) for x in WAKE_WORDS_TO_STRIP}, key=len, reverse=True
        )
    ) + r")(?:\b|[\s,.!]|$)+)+"
)

_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and then|then|and|و بعدين|وبعدين|ثم)\s+", re.IGNORECASE)
_CLAUSE_START_VERBS = frozenset(
    OPEN_VERBS + CLOSE_VERBS + CREATE_VERBS + DELETE_VERBS
    + _AR_OPEN_VERBS + _AR_CLOSE_VERBS + _AR_CREATE_VERBS + _AR_DELETE_VERBS
    + _AR_RENAME_VERBS + _AR_LIST_VERBS
    + ("rename", "list", "show", "display", "help", "move", "change", "confirm", "cancel")
)


def _clause_starts_command(fragment: str) -> bool:
    text = (fragment or "").strip().lower()
    if not text:
        return False
    for phrases in _INTENT_PHRASES_NORM.values():
        for phrase in phrases:
            if text == phrase or text.startswith(phrase + " "):
                return True
    first = text.split()[0]
    return first in _CLAUSE_START_VERBS or first in INTENT_KEEP_WORDS


def split_clauses(text: str) -> list[str]:
    """Split on 'and then' / 'then' / 'and' when the next part starts a new command. Cap at 3."""
    text = (text or "").strip()
    if not text:
        return []
    parts = _CLAUSE_SPLIT_RE.split(text)
    if len(parts) == 1:
        return [text]
    clauses: list[str] = [parts[0].strip()]
    for part in parts[1:]:
        part = part.strip()
        if not part:
            continue
        if len(clauses) >= 3:
            clauses[-1] = f"{clauses[-1]} and {part}".strip()
            continue
        if _clause_starts_command(part):
            clauses.append(part)
        else:
            connector = " and "
            clauses[-1] = f"{clauses[-1]}{connector}{part}".strip()
    return [c for c in clauses if c][:3]


def strip_wake_words(text: str) -> str:
    """Drop a leading wake phrase the recognizer may have kept ("hey jarvis open …")."""
    return _WAKE_PREFIX.sub("", text).strip()


def fuzzy_fix(text: str) -> str:
    """Repair near-miss command words ("crate file" -> "create file", "fierfox" -> "firefox").

    Tokens that look like file names (contain a dot, digit, _ or -) are never touched,
    and short tokens are left alone so names like "labs" stay intact.
    """
    fixed = []
    in_name = False
    tokens = text.split()
    for index, token in enumerate(tokens):
        protect = (
            in_name
            or len(token) < 4
            or token in _COMMAND_VOCAB
            or token in SPOKEN_APP_MAP
            or token in _PLAIN_WORDS
            or has_arabic(token)
            or re.search(r"[0-9._\-]", token)
            or (index == 0 and token in _FIRST_TOKEN_VERBS)
        )
        if protect:
            fixed.append(token)
            in_name = in_name or token in {"called", "named", "to"}
            continue
        cmd_match = difflib.get_close_matches(token, _COMMAND_VOCAB, n=1, cutoff=0.85)
        app_match = difflib.get_close_matches(token, _APP_VOCAB, n=1, cutoff=0.9)
        if cmd_match and app_match:
            cmd_score = difflib.SequenceMatcher(None, token, cmd_match[0]).ratio()
            app_score = difflib.SequenceMatcher(None, token, app_match[0]).ratio()
            fixed.append(cmd_match[0] if cmd_score >= app_score else app_match[0])
        elif cmd_match:
            fixed.append(cmd_match[0])
        elif app_match:
            fixed.append(app_match[0])
        else:
            fixed.append(token)
    return " ".join(fixed)


def strip_fillers(text: str) -> str:
    cleaned = f" {text} "
    for phrase in _FILLER_PHRASES_NORM:
        cleaned = re.sub(rf"\b{re.escape(phrase)}\b", " ", cleaned)
    tokens = []
    for token in cleaned.split():
        if token in FILLER_WORDS and token not in INTENT_KEEP_WORDS:
            continue
        tokens.append(token)
    return _MULTI_SPACE.sub(" ", " ".join(tokens)).strip()


def match_spoken_app(text: str) -> Optional[str]:
    """Return the longest generic app phrase found in spoken text."""
    from arabic import normalize_arabic

    blob = f" {normalize_speech(text)} "
    for key in _APP_KEYS:
        # Do NOT run normalize_speech(key): spoken replacements can collapse
        # aliases (اكسيل→اكسل) and make the longer key falsely match.
        if has_arabic(key):
            nk = normalize_arabic(key).strip()
        else:
            nk = re.sub(r"\s+", " ", key.lower()).strip()
        if not nk:
            continue
        if f" {nk} " in blob or blob.strip() == nk:
            return key
    return None


def _clean_name(value: str) -> str:
    token = (value or "").strip().strip("\"'")
    # Second line of defence: never let a trailing clause leak into a name slot.
    clause_parts = split_clauses(token)
    if clause_parts:
        token = clause_parts[0]
    token = _NAME_INTRO_RE.sub("", token)
    if _SPELLED_RE.match(token):
        token = re.sub(r"[\s\-.,]+", "", token)
    token = strip_fillers(token)
    token = token.replace(" ", "_")
    token = _NON_NAME.sub("", token)
    return token.strip("._-")


def extract_name_answer(text: str) -> str:
    """Turn a follow-up answer ("call it Mohamed", "Mohamed please") into a file name."""
    cleaned = strip_wake_words(normalize_speech(text))
    cleaned = re.sub(r"^(?:ok(?:ay)?|sure|yes|well|um+|uh+)\s+", "", cleaned)
    cleaned = re.sub(r"^(?:let's\s+|let\s+us\s+)?(?:call|name)\s+it\s+|^make\s+it\s+", "", cleaned)
    return snap_to_vocabulary(restore_case(_clean_name(cleaned), text))


def restore_case(slot: str, raw_text: str) -> str:
    """Give a lower-cased slot back the capitals the user/recognizer used ("mohamed" -> "Mohamed").

    Only the parts before the extension are restored; "Notes.TXT" becomes "Notes.txt".
    Arabic names have no case — return them unchanged.
    """
    if not slot:
        return slot
    if has_arabic(slot):
        return slot
    originals = {}
    for word in re.findall(r"[A-Za-z0-9]+", raw_text or ""):
        if any(c.isupper() for c in word):
            originals.setdefault(word.lower(), word)
    stem, dot, ext = slot.rpartition(".") if "." in slot else (slot, "", "")
    parts = re.split(r"([_\-.])", stem)
    restored = "".join(originals.get(p, p) for p in parts)
    return f"{restored}{dot}{ext.lower()}" if dot else restored


def _extract_app_slot(text: str) -> str:
    match = _OPEN_RE.search(text) or _CLOSE_RE.search(text)
    candidate = match.group("app") if match else text
    candidate = strip_fillers(candidate)
    candidate = re.sub(
        r"\b(open|launch|start|run|play|watch|close|quit|kill|stop|exit|"
        r"app|application|program|"
        r"افتح|افتحلي|شغل|هات|اقفل|قفل|سد|برنامج|التطبيق)\b",
        " ",
        candidate,
    )
    candidate = _MULTI_SPACE.sub(" ", candidate).strip(" .")
    if candidate:
        known = match_spoken_app(candidate)
        if known:
            return known
        # Filenames are not apps ("open notes.txt").
        if "." in candidate or "/" in candidate or "\\" in candidate:
            return ""
        # Repair near-miss app names here so general fuzzy_fix can keep a strict 0.9 cutoff.
        repaired = difflib.get_close_matches(candidate, _APP_VOCAB, n=1, cutoff=0.85)
        if repaired:
            return repaired[0]
        return candidate
    return match_spoken_app(text) or ""


def _phrase_table_for(language: Optional[str], text: str = "") -> Dict[Intent, Tuple[str, ...]]:
    key = _lang_key(language, text)
    if key == "ar":
        return _INTENT_PHRASES_NORM_AR
    if language and key == "en":
        return _INTENT_PHRASES_NORM_EN
    # Untyped / unknown: search the merged table so either language can match.
    return _INTENT_PHRASES_NORM


def _score_intent(text: str, language: Optional[str] = None) -> Tuple[Intent, float]:
    best = Intent.UNKNOWN
    best_score = 0.0
    for intent, phrases in _phrase_table_for(language, text).items():
        for phrase in phrases:
            if text == phrase:
                return intent, 1.0
            if re.search(rf"(?<![\w']){re.escape(phrase)}(?![\w'])", text):
                score = min(0.97, 0.55 + len(phrase) / max(len(text), 1) * 0.5)
                if score > best_score:
                    best, best_score = intent, score
    return best, best_score


def _rule_intent(stripped: str, original: str) -> Optional[Tuple[Intent, float]]:
    if _APPS_QUERY_RE.search(original) or _APPS_QUERY_RE.search(stripped):
        if not _has_any(stripped, ("close", "kill", "quit", "running", "process", "processes")):
            return Intent.LIST_APPS, 0.96
    if re.search(r"ايه\s+البرامج|البرامج\s+الموجود", stripped):
        return Intent.LIST_APPS, 0.96

    if (
        _has_any(stripped, CREATE_VERBS + _AR_CREATE_VERBS)
        or _has_any(stripped, ("عايز", "عاوز"))
    ) and _has_any(stripped, ("file", "document") + _AR_FILE_WORDS):
        return Intent.CREATE_FILE, 0.93
    if _has_any(stripped, CREATE_VERBS + _AR_CREATE_VERBS) and _has_any(
        stripped, ("folder", "directory", "dir") + _AR_FOLDER_WORDS
    ):
        return Intent.CREATE_FOLDER, 0.93
    if (
        _has_any(stripped, ("rename",) + _AR_RENAME_VERBS)
        or ("change" in stripped and "name" in stripped)
        or "غير اسم" in stripped
    ):
        return Intent.RENAME_FILE, 0.9
    if _has_any(stripped, DELETE_VERBS + _AR_DELETE_VERBS):
        return Intent.DELETE_FILE, 0.92

    if _has_any(stripped, OPEN_VERBS + _AR_OPEN_VERBS):
        if _extract_app_slot(stripped):
            return Intent.OPEN_APP, 0.9
        return None
    if _has_any(stripped, CLOSE_VERBS + _AR_CLOSE_VERBS):
        if _extract_app_slot(stripped):
            return Intent.CLOSE_APP, 0.9
        return None

    if _has_any(stripped, ("process", "processes", "running") + _AR_PROCESS_WORDS) and (
        _has_any(stripped, ("show", "list", "running", "task", "tasks") + _AR_LIST_VERBS)
        or _has_any(stripped, _AR_PROCESS_WORDS)
    ):
        return Intent.SHOW_PROCESSES, 0.9
    if _has_any(
        stripped,
        ("cpu", "ram", "memory", "disk", "usage", "resource", "resources") + _AR_USAGE_WORDS,
    ):
        return Intent.SHOW_USAGE, 0.88
    if _has_any(stripped, ("list", "show", "display") + _AR_LIST_VERBS) and _has_any(
        stripped,
        ("file", "files", "folder", "folders", "directory", "contents", "workspace")
        + _AR_FILE_WORDS
        + _AR_FOLDER_WORDS,
    ):
        return Intent.LIST_FILES, 0.9
    return None


_RENAME_SOURCE_ONLY_RE = re.compile(
    r"(?:rename|change name of|change the name of|move|غير اسم|سمي)\s+"
    r"(?:file|folder|directory|الملف|المجلد|الفولدر)?\s*"
    r"(?P<source>[\w.\-]+)\s*$",
    re.IGNORECASE,
)


def _extract_language_mode(text: str) -> Optional[str]:
    """Map a language-switch utterance to auto|en|ar."""
    t = normalize_speech(text)
    if not t:
        return None
    if re.search(
        r"\b(?:auto(?:matic)?(?:\s+language)?|bilingual(?:\s+mode)?|switch\s+to\s+auto)\b"
        r"|وضع\s*تلقائي|اتوماتيك|اوتوماتيك",
        t,
    ):
        return "auto"
    # "حول للعربي" / "حول الي العربي" (definite الـ stuck on العربي).
    if re.search(
        r"\b(?:arabic(?:\s+mode)?|speak\s+arabic|switch\s+to\s+arabic|set\s+language\s+arabic)\b"
        r"|حول.*(?:ال)?عربي|وضع\s*(?:ال)?عربي|(?:^|\s)(?:ال)?عربي(?:\s|$)",
        t,
    ):
        return "ar"
    if re.search(
        r"\b(?:english(?:\s+mode)?|speak\s+english|switch\s+to\s+english|set\s+language\s+english)\b"
        r"|حول.*(?:ال)?انجليزي|وضع\s*(?:ال)?انجليزي|(?:^|\s)(?:ال)?انجليزي(?:\s|$)|انكليزي",
        t,
    ):
        return "en"
    return None


def _fill_slots(intent: Intent, stripped: str) -> Dict[str, str]:
    slots: Dict[str, str] = {}
    if intent == Intent.CREATE_FILE:
        match = _CREATE_FILE_RE.search(stripped)
        if match:
            slots["name"] = _clean_name(match.group("name"))
    elif intent == Intent.CREATE_FOLDER:
        match = _CREATE_FOLDER_RE.search(stripped)
        if match:
            slots["name"] = _clean_name(match.group("name"))
    elif intent == Intent.RENAME_FILE:
        match = _RENAME_RE.search(stripped)
        if match:
            slots["source"] = _clean_name(match.group("source"))
            slots["destination"] = _clean_name(match.group("destination"))
        else:
            partial = _RENAME_SOURCE_ONLY_RE.search(stripped)
            if partial:
                slots["source"] = _clean_name(partial.group("source"))
    elif intent == Intent.DELETE_FILE:
        match = _DELETE_RE.search(stripped)
        if match:
            slots["name"] = _clean_name(match.group("name"))
    elif intent in (Intent.OPEN_APP, Intent.CLOSE_APP):
        app = _extract_app_slot(stripped)
        if app:
            slots["app"] = app
    elif intent == Intent.SET_LANGUAGE:
        mode = _extract_language_mode(stripped)
        if mode:
            slots["language"] = mode
    return slots


_BARE_APP_VERBS = frozenset({
    "open", "launch", "start", "run", "close", "quit", "kill", "exit", "stop",
    "open app", "open an app", "open application", "open program",
    "run app", "run application",
    "close app", "close an app", "close application",
    "exit app", "exit application",
    "stop application", "stop app",
    "افتح", "افتحلي", "شغل", "هات", "اقفل", "قفل", "سد",
    "افتح برنامج", "اقفل البرنامج", "قفل التطبيق", "سد البرنامج",
})

_QUESTIONS_EN = {
    Intent.CREATE_FILE: (("name", "What should I call the file?"),),
    Intent.CREATE_FOLDER: (("name", "What should I call the folder?"),),
    Intent.DELETE_FILE: (("name", "Which file should I delete?"),),
    Intent.RENAME_FILE: (
        ("source", "Rename which file?"),
        ("destination", "Rename it to what?"),
    ),
    Intent.OPEN_APP: (("app", "Which app should I open?"),),
    Intent.CLOSE_APP: (("app", "Which app should I close?"),),
}
_QUESTIONS_AR = {
    Intent.CREATE_FILE: (("name", "ما اسم الملف؟"),),
    Intent.CREATE_FOLDER: (("name", "ما اسم المجلد؟"),),
    Intent.DELETE_FILE: (("name", "أي ملف تريد حذفه؟"),),
    Intent.RENAME_FILE: (
        ("source", "أي ملف تريد إعادة تسميته؟"),
        ("destination", "ما الاسم الجديد؟"),
    ),
    Intent.OPEN_APP: (("app", "أي برنامج تريد فتحه؟"),),
    Intent.CLOSE_APP: (("app", "أي برنامج تريد إغلاقه؟"),),
}


def questions_for(language: Optional[str] = None, text: str = "") -> dict:
    return _QUESTIONS_AR if _lang_key(language, text) == "ar" else _QUESTIONS_EN


# Default English questions (typed GUI / tests without a language hint).
_QUESTIONS = _QUESTIONS_EN


def missing_slot(
    parsed: ParsedCommand,
    language: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """(slot, question) when a recognized command lacks its target, else None."""
    entries = questions_for(language, parsed.raw_text).get(parsed.intent)
    if not entries:
        return None
    for slot, question in entries:
        if not parsed.slots.get(slot):
            return slot, question
    return None


def answer_to_slot(slot: str, text: str) -> str:
    if slot in ("name", "source", "destination"):
        raw = strip_wake_words(normalize_speech(text))
        if " to " in raw:
            before, after = raw.split(" to ", 1)
            piece = after if slot == "destination" else before
            return snap_to_vocabulary(restore_case(_clean_name(piece), text))
        return extract_name_answer(text)
    cleaned = strip_fillers(fuzzy_fix(strip_wake_words(normalize_speech(text))))
    cleaned = re.sub(r"^(?:open|launch|start|close|quit)\s+", "", cleaned)
    return cleaned.strip(" .")


def _parse_clause(raw_text: str, clause: str, language: Optional[str] = None) -> ParsedCommand:
    original = clause.strip()
    if not original:
        return ParsedCommand(intent=Intent.UNKNOWN, raw_text=raw_text, confidence=0.0,
                             language=_lang_key(language, raw_text))

    lang = _lang_key(language, original)
    stripped = strip_fillers(original) or original

    refusal = danger_reason(original)
    if refusal:
        return ParsedCommand(intent=Intent.DANGEROUS, slots={"reason": refusal},
                             raw_text=raw_text, confidence=1.0, language=lang)

    # Confirm / cancel must win over leftover filler matches like "ok".
    confirm_words = {"confirm", "confirmed", "yes", "yeah", "yep", "ok", "okay", "sure", "do it",
                     "proceed", "go ahead", "delete it",
                     "ايوه", "ايوة", "اكد", "تمام", "ماشي", "اوك"}
    cancel_words = {"cancel", "no", "nope", "abort", "never mind", "nevermind", "stop it",
                    "negative", "don't",
                    "لا", "الغي", "بلاش", "خلاص لا"}
    tokens = stripped.split()
    if stripped in confirm_words or (tokens and tokens[0] in confirm_words and len(tokens) <= 3):
        return ParsedCommand(intent=Intent.CONFIRM, raw_text=raw_text, confidence=1.0, language=lang)
    if stripped in cancel_words or (tokens and tokens[0] in cancel_words and len(tokens) <= 3):
        return ParsedCommand(intent=Intent.CANCEL, raw_text=raw_text, confidence=1.0, language=lang)

    # Language switch is mode-agnostic (works from EN or AR tables).
    lang_mode = _extract_language_mode(stripped) or _extract_language_mode(original)
    if lang_mode is not None and (
        _score_intent(stripped, lang)[0] == Intent.SET_LANGUAGE
        or _score_intent(stripped, None)[0] == Intent.SET_LANGUAGE
        or re.search(
            r"\b(?:switch|speak|mode|language|حول|وضع)\b|^(?:عربي|انجليزي|اتوماتيك|اوتوماتيك)$",
            stripped,
        )
    ):
        return ParsedCommand(
            intent=Intent.SET_LANGUAGE,
            slots={"language": lang_mode},
            raw_text=raw_text,
            confidence=0.98,
            language=lang,
        )

    ruled = _rule_intent(stripped, original)
    scored_intent, scored_conf = _score_intent(stripped, lang)
    if scored_intent is Intent.UNKNOWN:
        scored_intent, scored_conf = _score_intent(original, lang)

    if ruled and (scored_intent is Intent.UNKNOWN or ruled[1] >= scored_conf):
        intent, confidence = ruled
    else:
        intent, confidence = scored_intent, scored_conf

    # Bare leftover after "show me the …" / "what is …"
    if intent is Intent.UNKNOWN or confidence < 0.5:
        leftover = stripped
        leftover_tokens = leftover.split()
        if leftover in _LEFTOVER_INTENTS:
            intent = _LEFTOVER_INTENTS[leftover]
            confidence = 0.82
        elif len(leftover_tokens) <= 2:
            alias = match_spoken_app(leftover)
            if alias and leftover not in {"files", "folder", "folders", "فولدر", "مجلد", "الملفات"}:
                first = leftover_tokens[0]
                if leftover == alias or first in OPEN_VERBS + _AR_OPEN_VERBS:
                    intent = Intent.OPEN_APP
                    confidence = 0.8
                    stripped = f"open {alias}"

    slots = _fill_slots(intent, stripped)
    first_word = (raw_text or "").strip().split(" ")[0].lower() if raw_text else ""
    for key in ("name", "source", "destination"):
        if slots.get(key) and slots[key].split(".")[0].lower() != first_word:
            slots[key] = restore_case(slots[key], raw_text)
        if slots.get(key):
            slots[key] = snap_to_vocabulary(slots[key])

    if intent in (Intent.CREATE_FILE, Intent.CREATE_FOLDER, Intent.DELETE_FILE):
        if not slots.get("name"):
            confidence = min(confidence, 0.4)
    if intent == Intent.RENAME_FILE and (
        not slots.get("source") or not slots.get("destination")
    ):
        confidence = min(confidence, 0.4)
    if intent in (Intent.OPEN_APP, Intent.CLOSE_APP):
        if slots.get("app"):
            confidence = max(confidence, 0.88)
        else:
            confidence = min(confidence, 0.4)
            if stripped not in _BARE_APP_VERBS:
                intent = Intent.UNKNOWN
    if intent == Intent.SET_LANGUAGE:
        if slots.get("language"):
            confidence = max(confidence, 0.95)
        else:
            intent = Intent.UNKNOWN
            confidence = 0.0

    return ParsedCommand(
        intent=intent,
        slots=slots,
        raw_text=raw_text,
        confidence=confidence,
        language=lang,
    )


_WAKE_RAW = re.compile(
    r"^\s*(?:(?:hey|hi|hello|ok|okay|high|يا)[\s,]*)?(?:nova|jarvis|sounder|نوفا|نوڤا)\b[\s,.!:،]*",
    re.IGNORECASE,
)
_CONVERSATION_END = frozenset({
    "شكرا لك", "شكرا جزيلا", "انتهينا", "هذا كل شيء", "هذا كل شي", "الى اللقاء", "وداعا",
    "bye", "bye bye", "goodbye", "good bye", "stop listening", "that's all", "that is all",
    "thats all", "thanks", "thank you", "thanks nova", "thank you nova", "no thanks", "nothing else",
    "we're done", "we are done", "end conversation", "go to sleep", "sleep",
    "باي", "سلام", "مع السلامه", "خلاص", "خلاص كده", "بس كده", "شكرا", "شكرا يا نوفا", "متشكر",
    "كفايه", "اقفل المحادثه", "نام",
})


def _skill_command(raw_text: str, normalized: str, language: Optional[str]) -> Optional[ParsedCommand]:
    """Date questions, conversation end and file/data commands, matched on the whole
    utterance (so "write milk and eggs in notes" is not split at "and"). Runs after
    the safety guard: anything the guard refuses never reaches a file."""
    lang = _lang_key(language, normalized)
    if danger_reason(normalized):
        return None
    bare = normalized.strip(" .!?؟")
    if bare in _CONVERSATION_END:
        return ParsedCommand(intent=Intent.CONVERSATION_END, raw_text=raw_text, confidence=0.99,
                             language=lang)
    import datetime_skill

    when = datetime_skill.parse(normalized)
    if when is not None:
        return ParsedCommand(intent=Intent.DATE_QUERY, slots=when, raw_text=raw_text,
                             confidence=0.97, language=lang)
    import datatools

    cased = _WAKE_RAW.sub("", raw_text or "").strip()
    cased = re.sub(r"\s+(?:dot|period)\s+", ".", cased, flags=re.IGNORECASE)
    cased = re.sub(r"(?<=\w)\.text\b", ".txt", cased, flags=re.IGNORECASE)
    match = datatools.parse(cased)
    if match is None:
        return None
    intent_name, slots = match
    return ParsedCommand(intent=Intent[intent_name], slots=slots, raw_text=raw_text,
                         confidence=0.95, language=lang)


def parse_commands(raw_text: str, language: Optional[str] = None) -> list[ParsedCommand]:
    """Parse each command clause in order (capped at 3)."""
    original = strip_wake_words(normalize_speech(raw_text))
    if not original:
        return [ParsedCommand(intent=Intent.UNKNOWN, raw_text=raw_text, confidence=0.0,
                              language=_lang_key(language, raw_text))]
    skill = _skill_command(raw_text, original, language)
    if skill is not None:
        return [skill]
    original = fuzzy_fix(original)
    clauses = split_clauses(original) or [original]
    lang = _lang_key(language, original)
    return [_parse_clause(raw_text, clause, lang) for clause in clauses]


def parse_command(raw_text: str, language: Optional[str] = None) -> ParsedCommand:
    """Parse only the first clause so a trailing clause never leaks into a slot."""
    return parse_commands(raw_text, language=language)[0]
