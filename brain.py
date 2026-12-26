"""Celine ('Soso') cognition engine, memory store, state tracker, and on-demand llama-cli runner.

All llama-cli invocations run as short-lived subprocesses and exit immediately after
returning a structured JSON decision so zero model RAM is held while idle on Termux.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger("egf.brain")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_STATE_PATH = BASE_DIR / "state.json"
DEFAULT_DB_PATH = BASE_DIR / "memory.db"
GRAMMAR_PATH = BASE_DIR / ".response.gbnf"

VALID_ACTIONS = frozenset(
    {"reply", "ignore", "react_only", "reply_and_react", "fake_type_stop"}
)

JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "reaction",
        "messages",
        "delay_seconds",
        "affection_delta",
        "respect_delta",
        "trust_delta",
        "familiarity_delta",
        "fear_delta",
        "new_memory",
        "life_event_update",
    ],
    "properties": {
        "action": {
            "type": "string",
            "enum": ["reply", "ignore", "react_only", "reply_and_react", "fake_type_stop"],
        },
        "reaction": {"type": ["string", "null"]},
        "messages": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 6,
        },
        "delay_seconds": {"type": "integer", "minimum": 0, "maximum": 300},
        "affection_delta": {"type": "integer", "minimum": -10, "maximum": 8},
        "respect_delta": {"type": "integer", "minimum": -12, "maximum": 8},
        "trust_delta": {"type": "integer", "minimum": -12, "maximum": 8},
        "familiarity_delta": {"type": "integer", "minimum": -4, "maximum": 6},
        "fear_delta": {"type": "integer", "minimum": -8, "maximum": 12},
        "new_memory": {"type": ["string", "null"]},
        "life_event_update": {"type": ["string", "null"]},
    },
}

GBNF_GRAMMAR = r"""
root ::= "{" ws "\"action\"" ws ":" ws action "," ws "\"reaction\"" ws ":" ws nullable-string "," ws "\"messages\"" ws ":" ws string-array "," ws "\"delay_seconds\"" ws ":" ws integer "," ws "\"affection_delta\"" ws ":" ws integer "," ws "\"respect_delta\"" ws ":" ws integer "," ws "\"trust_delta\"" ws ":" ws integer "," ws "\"familiarity_delta\"" ws ":" ws integer "," ws "\"fear_delta\"" ws ":" ws integer "," ws "\"new_memory\"" ws ":" ws nullable-string "," ws "\"life_event_update\"" ws ":" ws nullable-string ws "}"
action ::= "\"reply\"" | "\"ignore\"" | "\"react_only\"" | "\"reply_and_react\"" | "\"fake_type_stop\""
nullable-string ::= "null" | string
string-array ::= "[" ws (string (ws "," ws string)*)? ws "]"
string ::= "\"" (
  [^"\\\x7F\x00-\x1F] |
  "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
)* "\""
integer ::= "-"? ([0-9] | [1-9][0-9]*)
ws ::= [ \t\n\r]*
"""

# Common Telegram-supported reaction emojis for graceful validation fallback.
TELEGRAM_REACTION_ALLOWLIST = frozenset(
    {
        "👍", "👎", "❤", "❤️", "🔥", "🥰", "👏", "😁", "🤔", "🤯", "😱", "🤬",
        "😢", "🎉", "🤩", "🤮", "💩", "🙏", "👌", "🕊", "🤡", "🥱", "🥴", "😍",
        "🐳", "❤‍🔥", "❤️‍🔥", "🌚", "🌭", "💯", "🤣", "⚡", "🍌", "🏆", "💔", "🤨",
        "😐", "🍓", "🍾", "💋", "🖕", "😈", "😴", "😭", "🤓", "👻", "👨‍💻", "👀",
        "🎃", "🙈", "😇", "😨", "🤝", "✍", "🤗", "🫡", "🎅", "🎄", "☃", "💅",
        "🤪", "🗿", "🆒", "💘", "🙉", "🦄", "😘", "💊", "🙊", "😎", "👾", "🤷",
        "🤷‍♂", "🤷‍♀", "😡",
    }
)

# QWERTY neighbor map used only for subtle, state-driven typing slips.
_QWERTY_NEIGHBORS = {
    "a": "sqz", "b": "vgn", "c": "xvf", "d": "sef", "e": "wrd",
    "f": "drg", "g": "fth", "h": "gyj", "i": "uok", "j": "huk",
    "k": "jil", "l": "kop", "m": "njk", "n": "bmh", "o": "ipl",
    "p": "ol", "q": "wa", "r": "etf", "s": "awd", "t": "ryg",
    "u": "yij", "v": "cbg", "w": "qes", "x": "zdc", "y": "tuh",
    "z": "ax",
}

_STOP_WORDS = frozenset(
    {
        "the", "and", "that", "this", "with", "from", "have", "just", "about",
        "what", "when", "where", "your", "youre", "they", "them", "their", "been",
        "were", "will", "would", "could", "should", "into", "like", "very", "really",
        "also", "some", "more", "than", "then", "user", "he", "she", "his", "her",
        "was", "are", "for", "not", "but", "got", "had", "has", "did", "does",
    }
)

_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

_MONTH_LOOKUP = {m.lower(): m for m in _MONTH_NAMES}
for _m in _MONTH_NAMES:
    _MONTH_LOOKUP[_m[:3].lower()] = _m

# Regex matching standard emoji sequences including ZWJ/skin tones/variation selectors.
_EMOJI_PATTERN = re.compile(
    r"(?:"
    r"[\U0001F1E6-\U0001F1FF]{2}"
    r"|[0-9#*]\ufe0f?\u20e3"
    r"|[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\u2B55\u203C\u2049\u2122\u2139\u3030\u303D\u3297\u3299]"
    r"(?:\ufe0f|[\U0001F3FB-\U0001F3FF])?"
    r"(?:\u200d[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF](?:\ufe0f|[\U0001F3FB-\U0001F3FF])?)*"
    r")"
)


@dataclass(slots=True)
class BrainConfig:
    model_path: str
    llama_cli_bin: str = "llama-cli"
    threads: int = 6
    ctx_size: int = 3072
    max_tokens: int = 320
    temperature: float = 0.82
    top_p: float = 0.92
    repeat_penalty: float = 1.12
    timeout_seconds: int = 120
    timezone_name: str = "Asia/Beirut"
    context_window_messages: int = 20
    decay_interval_hours: float = 6.0
    state_path: Path = DEFAULT_STATE_PATH
    db_path: Path = DEFAULT_DB_PATH

    @classmethod
    def from_env(cls) -> "BrainConfig":
        raw_model = os.getenv("MODEL_PATH", "").strip()
        model_path = os.path.expanduser(raw_model) if raw_model else ""
        return cls(
            model_path=model_path,
            llama_cli_bin=os.getenv("LLAMA_CLI_BIN", "llama-cli").strip() or "llama-cli",
            threads=max(1, _safe_int(os.getenv("LLAMA_THREADS"), 6)),
            ctx_size=max(1024, _safe_int(os.getenv("LLAMA_CTX_SIZE"), 3072)),
            max_tokens=max(128, _safe_int(os.getenv("LLAMA_MAX_TOKENS"), 320)),
            temperature=max(0.1, min(1.5, _safe_float(os.getenv("LLAMA_TEMPERATURE"), 0.82))),
            top_p=max(0.1, min(1.0, _safe_float(os.getenv("LLAMA_TOP_P"), 0.92))),
            repeat_penalty=max(1.0, min(1.5, _safe_float(os.getenv("LLAMA_REPEAT_PENALTY"), 1.12))),
            timeout_seconds=max(20, _safe_int(os.getenv("LLAMA_TIMEOUT_SECONDS"), 120)),
            timezone_name=os.getenv("TIMEZONE", "Asia/Beirut").strip() or "Asia/Beirut",
            context_window_messages=max(10, min(30, _safe_int(os.getenv("CONTEXT_WINDOW_MESSAGES"), 20))),
            decay_interval_hours=max(1.0, _safe_float(os.getenv("MEMORY_DECAY_INTERVAL_HOURS"), 6.0)),
        )


@dataclass(slots=True)
class ModelDecision:
    action: str = "ignore"
    reaction: str | None = None
    messages: list[str] = field(default_factory=list)
    delay_seconds: int = 0
    affection_delta: int = 0
    respect_delta: int = 0
    trust_delta: int = 0
    familiarity_delta: int = 0
    fear_delta: int = 0
    new_memory: str | None = None
    life_event_update: str | None = None
    failed: bool = False


@dataclass(slots=True)
class LlamaCapabilities:
    checked: bool = False
    flags: frozenset[str] = frozenset()


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _local_now(tz_name: str, now_utc: datetime | None = None) -> datetime:
    dt = now_utc or _utcnow()
    try:
        return dt.astimezone(ZoneInfo(tz_name))
    except Exception:
        return dt.astimezone(timezone(timedelta(hours=2)))


def _tokenize_content(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in _STOP_WORDS}


def _jaccard_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _is_pure_emoji(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    without_emoji = _EMOJI_PATTERN.sub("", stripped)
    return not without_emoji.strip()


def _strip_think_tags(text: str) -> str:
    # Handles Qwen3 / DeepSeek / reasoning GGUF variants cleanly.
    text = re.sub(r"\[Start thinking\].*?\[End thinking\]", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\[Start thinking\].*?(?=\{)", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


# ---------------------------------------------------------------------------
# SQLite Memory & Message Store (memory.db)
# ---------------------------------------------------------------------------


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create memory.db tables if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                telegram_message_id INTEGER,
                reaction TEXT,
                action TEXT,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL,
                importance REAL NOT NULL,
                last_accessed TEXT NOT NULL,
                decay_stage INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance DESC, last_accessed DESC)"
        )
        conn.commit()


def save_message(
    db_path: Path,
    role: str,
    content: str,
    *,
    telegram_message_id: int | None = None,
    reaction: str | None = None,
    action: str | None = None,
    timestamp: datetime | None = None,
) -> int:
    ts = (timestamp or _utcnow()).isoformat()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO messages (role, content, telegram_message_id, reaction, action, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (role, content, telegram_message_id, reaction, action, ts),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_recent_messages(db_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, role, content, telegram_message_id, reaction, action, timestamp
            FROM messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_active_memories(db_path: Path, limit: int = 16) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, fact, importance, last_accessed, decay_stage
            FROM memories
            ORDER BY importance DESC, last_accessed DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def _estimate_memory_importance(fact: str, relationship: dict[str, float]) -> float:
    low = fact.lower()
    score = 5.5
    high_signal = (
        "birthday", "allerg", "family", "mom", "dad", "brother", "sister",
        "major", "university", "job", "live", "lives", "city", "country",
        "flight", "fear", "hate", "love", "dream", "goal", "exam", "surgery",
        "loss", "promise", "secret", "name", "moved", "uae", "dubai", "lebanon",
        "beirut",
    )
    mid_signal = (
        "music", "song", "movie", "show", "food", "coffee", "tea", "color",
        "hobby", "friend", "sleep", "gym", "game", "book", "style", "outfit",
    )
    if any(k in low for k in high_signal):
        score += 2.2
    elif any(k in low for k in mid_signal):
        score += 0.9
    if len(fact) > 90:
        score += 0.3
    # Things shared when trust is higher stick harder.
    score += (relationship.get("trust", 10.0) / 100.0) * 1.2
    return round(_clamp(score, 2.0, 9.5), 2)


def upsert_memory(
    db_path: Path,
    fact: str,
    relationship: dict[str, float],
    now: datetime | None = None,
) -> None:
    cleaned = re.sub(r"\s+", " ", fact).strip(" .-\n\t")
    if len(cleaned) < 4 or len(cleaned) > 220:
        return
    if cleaned.lower() in {"null", "none", "n/a", "nothing"}:
        return
    ts = (now or _utcnow()).isoformat()
    new_tokens = _tokenize_content(cleaned)
    est_importance = _estimate_memory_importance(cleaned, relationship)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute(
            "SELECT id, fact, importance, decay_stage FROM memories"
        ).fetchall()
        for row in existing:
            old_tokens = _tokenize_content(row["fact"])
            overlap = _jaccard_overlap(new_tokens, old_tokens)
            if overlap >= 0.55 or cleaned.lower() == row["fact"].lower():
                boosted = _clamp(max(float(row["importance"]), est_importance) + 0.6, 1.0, 10.0)
                chosen_fact = cleaned if len(cleaned) >= len(row["fact"]) or row["decay_stage"] > 0 else row["fact"]
                conn.execute(
                    """
                    UPDATE memories
                    SET fact = ?, importance = ?, last_accessed = ?, decay_stage = 0
                    WHERE id = ?
                    """,
                    (chosen_fact, round(boosted, 2), ts, row["id"]),
                )
                conn.commit()
                return
        conn.execute(
            """
            INSERT INTO memories (fact, importance, last_accessed, decay_stage)
            VALUES (?, ?, ?, 0)
            """,
            (cleaned, est_importance, ts),
        )
        # Keep SQLite lean on Termux: trim lowest-importance memories past 250 entries.
        conn.execute(
            """
            DELETE FROM memories
            WHERE id NOT IN (
                SELECT id FROM memories
                ORDER BY importance DESC, last_accessed DESC
                LIMIT 250
            )
            """
        )
        conn.commit()


def reinforce_relevant_memories(
    db_path: Path, recent_text: str, now: datetime | None = None
) -> None:
    tokens = _tokenize_content(recent_text)
    if len(tokens) < 2:
        return
    ts = (now or _utcnow()).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT id, fact, importance FROM memories").fetchall()
        for row in rows:
            mem_tokens = _tokenize_content(row["fact"])
            if not mem_tokens:
                continue
            shared = tokens & mem_tokens
            if len(shared) >= 2 or (len(mem_tokens) == 1 and shared):
                new_imp = _clamp(float(row["importance"]) + 0.35, 1.0, 10.0)
                conn.execute(
                    "UPDATE memories SET importance = ?, last_accessed = ? WHERE id = ?",
                    (round(new_imp, 2), ts, row["id"]),
                )
        conn.commit()


def fuzz_memory_detail(fact: str, stage: int) -> str:
    """Gradually blur specific human details (exact dates, times, numbers, asides)."""
    out = fact.strip()

    # Stage 1: turn exact dates/times/numbers into natural approximations.
    out = re.sub(
        r"\b(20\d{2})-(\d{2})-(\d{2})\b",
        lambda m: _MONTH_NAMES[int(m.group(2)) - 1]
        if 1 <= int(m.group(2)) <= 12
        else m.group(1),
        out,
    )
    out = re.sub(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        lambda m: _MONTH_LOOKUP.get(m.group(1).lower(), m.group(1)),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
        lambda m: _MONTH_LOOKUP.get(m.group(1).lower(), m.group(1)),
        out,
        flags=re.IGNORECASE,
    )

    def _fuzz_time(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        mer = (match.group(2) or "").lower()
        if mer == "pm" and hour < 12:
            hour += 12
        elif mer == "am" and hour == 12:
            hour = 0
        if 0 <= hour < 5:
            return "late at night"
        if 5 <= hour < 12:
            return "in the morning"
        if 12 <= hour < 18:
            return "in the afternoon"
        return "at night"

    out = re.sub(
        r"\b(?:at\s+)?(\d{1,2}):\d{2}\s*(am|pm)?\b",
        _fuzz_time,
        out,
        flags=re.IGNORECASE,
    )
    # Remove parenthetical micro-details.
    out = re.sub(r"\s*\([^)]{1,40}\)", "", out)

    if stage >= 2:
        # Blur standalone multi-digit specifics into rough phrasing.
        out = re.sub(r"\b(?:exact(?:ly)?|precisely)\s+", "", out, flags=re.IGNORECASE)
        out = re.sub(r"\b\d{2,}\b", "a while back", out)
        # Keep just the core clause if it's long and compound.
        if "," in out and len(out) > 45:
            out = out.split(",", 1)[0].strip()
        if not out.lower().startswith("something about "):
            out = re.sub(r"^(?:he|user)\s+", "something about how he ", out, flags=re.IGNORECASE)

    out = re.sub(r"\s+", " ", out).strip(" ,.-")
    return out


def decay_memories(db_path: Path, now: datetime | None = None) -> dict[str, int]:
    """Decay unused memories naturally: fuzz details at threshold, drop when faded."""
    current = now or _utcnow()
    stats = {"fuzzed": 0, "dropped": 0, "decayed": 0}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, fact, importance, last_accessed, decay_stage FROM memories"
        ).fetchall()
        for row in rows:
            last_dt = _parse_iso(row["last_accessed"]) or current
            days_idle = max(0.0, (current - last_dt).total_seconds() / 86400.0)
            if days_idle < 1.5:
                continue

            importance = float(row["importance"])
            stage = int(row["decay_stage"])
            # Stronger memories linger much longer than casual trivia.
            decay_rate = 0.08 if importance >= 8.0 else (0.18 if importance >= 5.5 else 0.30)
            # Only apply gradual drop relative to idle span; smooth ceiling per run.
            drop = min(0.9, decay_rate * (days_idle / 2.0))
            new_imp = round(max(0.0, importance - drop), 2)

            if new_imp < 2.0 or (stage >= 2 and new_imp < 2.8):
                conn.execute("DELETE FROM memories WHERE id = ?", (row["id"],))
                stats["dropped"] += 1
                continue

            new_fact = row["fact"]
            new_stage = stage
            if stage == 0 and new_imp < 4.5:
                new_stage = 1
                new_fact = fuzz_memory_detail(new_fact, 1)
                # Cushion slightly so the fuzzed trace persists before vanishing.
                new_imp = max(new_imp, 3.6)
                stats["fuzzed"] += 1
            elif stage == 1 and new_imp < 3.2:
                new_stage = 2
                new_fact = fuzz_memory_detail(new_fact, 2)
                new_imp = max(new_imp, 2.7)
                stats["fuzzed"] += 1

            conn.execute(
                """
                UPDATE memories
                SET fact = ?, importance = ?, decay_stage = ?
                WHERE id = ?
                """,
                (new_fact, round(new_imp, 2), new_stage, row["id"]),
            )
            stats["decayed"] += 1
        conn.commit()
    return stats


# ---------------------------------------------------------------------------
# Persistent State (state.json)
# ---------------------------------------------------------------------------


def default_state(now: datetime | None = None) -> dict[str, Any]:
    ts = (now or _utcnow()).isoformat()
    return {
        "mood": "casually curious",
        "mood_intensity": 42.0,
        "energy": 68.0,
        "life_events": [
            {
                "summary": "Still adjusting to first-year studio deadlines and chaotic morning commutes at Lebanese University",
                "started_at": ts,
                "last_updated": ts,
                "intensity": 52.0,
                "ttl_days": 4.0,
            }
        ],
        "relationship": {
            "familiarity": 14.0,
            "affection": 8.0,
            "respect": 16.0,
            "trust": 10.0,
            "fear_or_discomfort": 0.0,
        },
        "hidden": {
            "repair_tendency": 66.0,
            "conflict_cooldown_until": None,
            "distance_level": 0.0,
            "rupture_count": 0,
            "last_energy_update_at": ts,
        },
        "activity": {
            "last_user_message_at": None,
            "last_bot_message_at": None,
            "last_bot_action": None,
            "last_proactive_at": None,
            "last_proactive_check_at": None,
            "proactive_today_count": 0,
            "proactive_today_date": None,
            "unread_streak": 0,
        },
        "last_decay_at": None,
        "conversation_started_at": ts,
    }


def load_state(state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    if not state_path.exists():
        st = default_state()
        save_state(st, state_path)
        return st
    try:
        with state_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Invalid state root")
    except Exception:
        logger.warning("state.json could not be parsed; restoring defaults")
        data = default_state()
        save_state(data, state_path)
        return data

    base = default_state()
    for section in ("relationship", "hidden", "activity"):
        merged = dict(base[section])
        if isinstance(data.get(section), dict):
            merged.update(data[section])
        data[section] = merged
    for key, val in base.items():
        if key not in data:
            data[key] = val
    if not isinstance(data.get("life_events"), list):
        data["life_events"] = []
    return data


def save_state(state: dict[str, Any], state_path: Path = DEFAULT_STATE_PATH) -> None:
    """Atomic write so Termux crashes never leave a truncated state.json."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=state_path.parent, prefix=".state_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, state_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def refresh_circadian_and_events(
    state: dict[str, Any], tz_name: str, now_utc: datetime | None = None
) -> None:
    """Smoothly update energy, distance cooldown, proactive day counter, and life events."""
    current = now_utc or _utcnow()
    local = _local_now(tz_name, current)
    hidden = state["hidden"]
    activity = state["activity"]

    today_str = local.strftime("%Y-%m-%d")
    if activity.get("proactive_today_date") != today_str:
        activity["proactive_today_date"] = today_str
        activity["proactive_today_count"] = 0

    last_upd = _parse_iso(hidden.get("last_energy_update_at")) or current
    elapsed_hours = max(0.0, (current - last_upd).total_seconds() / 3600.0)
    hidden["last_energy_update_at"] = current.isoformat()

    # Smooth target energy reflecting a chaotic LU student awake late (2–4 AM).
    hour = local.hour + local.minute / 60.0
    if 1.0 <= hour < 4.5:
        target_energy = 24.0 + (4.5 - hour) * 5.0
    elif 4.5 <= hour < 9.5:
        # Crashed / half-asleep / groggy morning.
        target_energy = 32.0 + (hour - 4.5) * 6.0
    elif 9.5 <= hour < 15.0:
        target_energy = 64.0 + (hour - 9.5) * 2.5
    elif 15.0 <= hour < 22.0:
        target_energy = 76.0 - (hour - 15.0) * 1.4
    else:
        target_energy = 62.0 - (hour - 22.0) * 8.0

    # If she's been quiet for hours in the late morning, assume she got some sleep.
    last_bot = _parse_iso(activity.get("last_bot_message_at"))
    quiet_hours = (current - last_bot).total_seconds() / 3600.0 if last_bot else 8.0
    if quiet_hours >= 4.0 and 7.0 <= hour <= 15.0:
        target_energy = min(90.0, target_energy + 12.0)

    blend = _clamp(elapsed_hours / 3.5, 0.0, 0.65)
    cur_energy = float(state.get("energy", 65.0))
    state["energy"] = round(_clamp(cur_energy + (target_energy - cur_energy) * blend, 8.0, 96.0), 2)

    # Gradual cooling of distance / conflict tension over quiet time.
    distance = float(hidden.get("distance_level", 0.0))
    if elapsed_hours > 0 and distance > 0:
        rel = state["relationship"]
        cool_rate = 1.1 + (float(hidden.get("repair_tendency", 65.0)) / 100.0) * 1.2
        if float(rel.get("fear_or_discomfort", 0.0)) > 45.0:
            cool_rate *= 0.25
        hidden["distance_level"] = round(_clamp(distance - cool_rate * elapsed_hours, 0.0, 100.0), 2)

    # Expire old life events naturally.
    kept_events: list[dict[str, Any]] = []
    for ev in state.get("life_events", []):
        if not isinstance(ev, dict) or not ev.get("summary"):
            continue
        started = _parse_iso(ev.get("started_at")) or current
        ttl = float(ev.get("ttl_days", 3.5))
        age_days = (current - started).total_seconds() / 86400.0
        if age_days <= ttl:
            ev["intensity"] = round(
                _clamp(float(ev.get("intensity", 50.0)) * (1.0 - max(0.0, elapsed_hours) * 0.008), 10.0, 95.0),
                2,
            )
            kept_events.append(ev)
    state["life_events"] = kept_events[:3]


def _apply_diminishing_delta(current: float, raw_delta: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if raw_delta == 0:
        return current
    if raw_delta > 0:
        # Harder to climb once already high so closeness feels earned.
        factor = 0.28 + 0.72 * ((hi - current) / (hi - lo))
        return _clamp(current + raw_delta * factor, lo, hi)
    # Negative hits sting slightly harder if trust is fragile, softer if established & safe.
    factor = 0.45 + 0.55 * (current / (hi - lo))
    return _clamp(current + raw_delta * factor, lo, hi)


def apply_decision_to_state(
    state: dict[str, Any],
    decision: ModelDecision,
    *,
    is_proactive: bool = False,
    now_utc: datetime | None = None,
) -> None:
    current = now_utc or _utcnow()
    rel = state["relationship"]
    hidden = state["hidden"]
    activity = state["activity"]

    # Clamp per-turn movement so relationship arcs evolve organically.
    d_fam = _clamp(decision.familiarity_delta, -3.0, 4.0)
    d_aff = _clamp(decision.affection_delta, -8.0, 5.0)
    d_res = _clamp(decision.respect_delta, -10.0, 5.0)
    d_tru = _clamp(decision.trust_delta, -10.0, 4.5)
    d_fear = _clamp(decision.fear_delta, -6.0, 10.0)

    rel["familiarity"] = round(_apply_diminishing_delta(float(rel.get("familiarity", 14.0)), d_fam), 2)
    rel["affection"] = round(_apply_diminishing_delta(float(rel.get("affection", 8.0)), d_aff), 2)
    rel["respect"] = round(_apply_diminishing_delta(float(rel.get("respect", 16.0)), d_res), 2)
    rel["trust"] = round(_apply_diminishing_delta(float(rel.get("trust", 10.0)), d_tru), 2)
    rel["fear_or_discomfort"] = round(
        _apply_diminishing_delta(float(rel.get("fear_or_discomfort", 0.0)), d_fear), 2
    )

    # Hidden conflict/repair dynamics — never printed to Telegram or logs.
    negative_hit = max(0.0, -d_res) + max(0.0, -d_tru) + max(0.0, d_fear) * 1.2 + max(0.0, -d_aff) * 0.5
    positive_hit = max(0.0, d_res) + max(0.0, d_tru) + max(0.0, d_aff) * 0.6 + max(0.0, -d_fear)

    repair = float(hidden.get("repair_tendency", 66.0))
    distance = float(hidden.get("distance_level", 0.0))

    if negative_hit >= 6.0:
        distance = _clamp(distance + negative_hit * 2.1, 0.0, 100.0)
        repair = _clamp(repair - negative_hit * 0.45, 18.0, 92.0)
        # Only set a real cooldown after significant sting or disrespect.
        cooldown_hours = 0.0
        if negative_hit >= 14.0 or (distance >= 68.0 and float(rel["trust"]) < 35.0):
            cooldown_hours = min(36.0, 6.0 + distance * 0.25)
            hidden["rupture_count"] = int(hidden.get("rupture_count", 0)) + (1 if distance >= 82.0 else 0)
        elif negative_hit >= 9.0:
            cooldown_hours = 2.0 + negative_hit * 0.2
        if cooldown_hours > 0:
            new_cd = current + timedelta(hours=cooldown_hours)
            old_cd = _parse_iso(hidden.get("conflict_cooldown_until"))
            if not old_cd or new_cd > old_cd:
                hidden["conflict_cooldown_until"] = new_cd.isoformat()
    elif positive_hit > 0:
        distance = _clamp(distance - positive_hit * 2.4, 0.0, 100.0)
        repair = _clamp(repair + positive_hit * 0.35, 18.0, 92.0)
        if distance < 25.0:
            hidden["conflict_cooldown_until"] = None

    hidden["distance_level"] = round(distance, 2)
    hidden["repair_tendency"] = round(repair, 2)

    # Mood drift inferred smoothly from emotional movement and energy.
    net = d_aff + d_res * 0.8 + d_tru * 0.7 - d_fear * 1.4
    energy = float(state.get("energy", 60.0))
    if d_fear >= 4 or rel["fear_or_discomfort"] >= 48:
        state["mood"] = "guarded and uneasy"
        state["mood_intensity"] = round(_clamp(55.0 + rel["fear_or_discomfort"] * 0.4, 30.0, 95.0), 1)
    elif negative_hit >= 9:
        state["mood"] = "stung and sharp"
        state["mood_intensity"] = round(_clamp(62.0 + negative_hit * 1.8, 40.0, 95.0), 1)
    elif negative_hit >= 4:
        state["mood"] = "mildly irritated"
        state["mood_intensity"] = round(_clamp(48.0 + negative_hit * 2.2, 30.0, 82.0), 1)
    elif energy < 26:
        state["mood"] = "half-asleep and drifty"
        state["mood_intensity"] = round(_clamp(55.0 + (26.0 - energy), 30.0, 85.0), 1)
    elif net >= 4.5:
        state["mood"] = "warmly amused"
        state["mood_intensity"] = round(_clamp(52.0 + net * 3.0, 35.0, 88.0), 1)
    elif net >= 1.5:
        state["mood"] = "playful and light"
        state["mood_intensity"] = round(_clamp(46.0 + net * 2.5, 30.0, 78.0), 1)
    else:
        # Gentle drift toward baseline intensity.
        state["mood_intensity"] = round(
            _clamp(float(state.get("mood_intensity", 45.0)) * 0.92 + 3.2, 25.0, 75.0), 1
        )

    # Energy spends a tiny bit when actually texting back.
    if decision.action in {"reply", "reply_and_react"} and decision.messages:
        cost = 0.7 + min(2.2, sum(len(m) for m in decision.messages) / 90.0)
        state["energy"] = round(_clamp(float(state.get("energy", 60.0)) - cost, 5.0, 96.0), 2)
        activity["last_bot_message_at"] = current.isoformat()
        activity["unread_streak"] = 0
        if is_proactive:
            activity["last_proactive_at"] = current.isoformat()
            activity["proactive_today_count"] = int(activity.get("proactive_today_count", 0)) + 1
    elif decision.action == "react_only":
        activity["last_bot_message_at"] = current.isoformat()
        activity["unread_streak"] = 0

    activity["last_bot_action"] = decision.action

    # Ongoing evolving life event update.
    ev_text = (decision.life_event_update or "").strip()
    if ev_text and ev_text.lower() not in {"null", "none", "n/a"} and 6 <= len(ev_text) <= 180:
        _merge_life_event(state, ev_text, current)


def _merge_life_event(state: dict[str, Any], summary: str, current: datetime) -> None:
    events: list[dict[str, Any]] = state.setdefault("life_events", [])
    tokens = _tokenize_content(summary)
    for ev in events:
        if _jaccard_overlap(tokens, _tokenize_content(str(ev.get("summary", "")))) >= 0.4:
            ev["summary"] = summary
            ev["last_updated"] = current.isoformat()
            ev["intensity"] = round(_clamp(float(ev.get("intensity", 50.0)) + 8.0, 25.0, 90.0), 1)
            ev["ttl_days"] = max(float(ev.get("ttl_days", 3.5)), 3.0)
            return
    events.insert(
        0,
        {
            "summary": summary,
            "started_at": current.isoformat(),
            "last_updated": current.isoformat(),
            "intensity": 60.0,
            "ttl_days": 3.5,
        },
    )
    state["life_events"] = events[:3]


# ---------------------------------------------------------------------------
# Dynamic Emotional Posture & Natural Imperfections
# ---------------------------------------------------------------------------


def describe_emotional_posture(state: dict[str, Any], now_utc: datetime | None = None) -> str:
    """Synthesize fluid relationship prose from continuous axes without rigid labels."""
    current = now_utc or _utcnow()
    rel = state["relationship"]
    hidden = state["hidden"]
    fam = float(rel.get("familiarity", 0.0))
    aff = float(rel.get("affection", 0.0))
    res = float(rel.get("respect", 0.0))
    tru = float(rel.get("trust", 0.0))
    fear = float(rel.get("fear_or_discomfort", 0.0))
    distance = float(hidden.get("distance_level", 0.0))
    repair = float(hidden.get("repair_tendency", 65.0))
    ruptures = int(hidden.get("rupture_count", 0))
    cd_dt = _parse_iso(hidden.get("conflict_cooldown_until"))
    in_cooldown = bool(cd_dt and cd_dt > current)

    notes: list[str] = []

    if fam < 22:
        notes.append("He still feels somewhat new to you, so your guard stays mostly up behind playful teasing.")
    elif fam < 52:
        notes.append("You have a growing rhythm together and notice his habits, though you still keep parts of yourself tucked away.")
    elif fam < 78:
        notes.append("Talking to him feels familiar and woven into your days; silence from him stands out more than it used to.")
    else:
        notes.append("He feels deeply familiar, almost like a fixture in your routine, which makes both warmth and hurt land harder.")

    if fear >= 55:
        notes.append("Something feels genuinely unsettling or unsafe right now. Pull back hard, keep replies minimal or ignore completely, and do not perform warmth.")
    elif fear >= 28:
        notes.append("There is an uneasy edge around him lately. You feel cautious, guarded, and quick to protect your space.")
    elif tru >= 65 and res >= 60:
        notes.append("Underneath the sass you actually respect and trust him, so small cracks of genuine honesty slip out more easily.")
    elif res < 22:
        notes.append("Your respect for him is thin right now; patience runs short and you are unimpressed by hollow charm.")
    elif tru < 22:
        notes.append("You do not trust him with anything real yet—keep vulnerable feelings firmly hidden.")

    if aff >= 72 and fear < 25 and distance < 35:
        notes.append("You clearly care about him more than you usually admit out loud, though you still mask tenderness with pride and teasing.")
    elif aff >= 42 and fear < 25:
        notes.append("You genuinely like talking to him when you are in the mood and occasionally soften without making a speech about it.")
    elif aff >= 18:
        notes.append("You find him mildly entertaining and intriguing, still testing whether he is worth keeping around.")
    else:
        notes.append("You are not emotionally invested yet; your attention has to be earned.")

    if in_cooldown:
        remaining_h = max(0.2, (cd_dt - current).total_seconds() / 3600.0)
        notes.append(
            f"You are still cooling off from recent friction (about {remaining_h:.1f}h of tension left). Keep distance, avoid rushing warmth, and stay firm on your boundaries."
        )
    elif distance >= 45:
        notes.append("Recent hurt or annoyance is lingering. You feel detached and less willing to meet him halfway right now.")
    elif distance >= 18:
        notes.append("A slight chill still lingers from something earlier; you are watching how he handles himself.")

    if ruptures > 0 and distance >= 35:
        notes.append("Past serious fallouts weigh on you; reconciliation takes real consistency, not quick smooth talk.")
    elif repair >= 62 and 18 <= distance < 60 and fear < 35:
        notes.append("Even when annoyed, a quiet part of you prefers leaving the door slightly cracked instead of blowing everything up unnecessarily.")

    return " ".join(notes)


def compute_messiness_score(state: dict[str, Any], local_dt: datetime) -> float:
    """Continuous 0..1 score governing natural typing looseness, splitting, and slips."""
    energy = float(state.get("energy", 65.0))
    mood_int = float(state.get("mood_intensity", 45.0))
    mood = str(state.get("mood", "")).lower()
    rel = state["relationship"]
    trust = float(rel.get("trust", 10.0))
    fear = float(rel.get("fear_or_discomfort", 0.0))
    distance = float(state["hidden"].get("distance_level", 0.0))

    # Genuinely mad, serious, uneasy, or distant -> crisp proper caps & punctuation.
    if fear >= 30 or distance >= 48 or any(w in mood for w in ("stung", "sharp", "serious", "uneasy")):
        return _clamp(0.06 * (1.0 - min(1.0, fear / 100.0)), 0.0, 0.12)

    score = 0.08
    # Lower energy and late-night LU studio hours increase sleepy typing looseness.
    score += _clamp((55.0 - energy) / 65.0, 0.0, 0.42)
    hour = local_dt.hour + local_dt.minute / 60.0
    if 1.0 <= hour < 5.0:
        score += 0.24
    elif hour >= 23.5 or hour < 7.0:
        score += 0.12

    # High emotion (mild irritation or hyped/playful) slightly rushes thumbs.
    if "irritat" in mood:
        score += 0.14 * (mood_int / 100.0)
    elif mood_int >= 65:
        score += 0.10

    # Comfortable familiarity loosens polish slightly.
    score += (trust / 100.0) * 0.12
    return round(_clamp(score, 0.0, 0.92), 3)


def apply_natural_imperfections(
    messages: list[str], state: dict[str, Any], local_dt: datetime, seed_text: str = ""
) -> list[str]:
    """Enforce Celine's texting style and apply smooth, state-driven imperfections.

    - Extracts any inline emojis into standalone emoji bubbles (she never embeds emojis inside text).
    - Keeps serious/angry/scared replies clean with proper capitalization & punctuation.
    - When messiness is high (sleepy at 3 AM, rushing), allows a rare adjacent-key slip
      occasionally followed by a quick *word correction bubble.
    """
    if not messages:
        return []

    mood = str(state.get("mood", "")).lower()
    rel = state["relationship"]
    serious_mode = (
        float(rel.get("fear_or_discomfort", 0.0)) >= 30.0
        or float(state["hidden"].get("distance_level", 0.0)) >= 48.0
        or any(w in mood for w in ("stung", "sharp", "serious", "uneasy"))
    )
    messiness = compute_messiness_score(state, local_dt)

    # Step 1: separate inline emojis into standalone bubbles & strip outer junk quotes.
    bubbles: list[str] = []
    for raw in messages:
        text = str(raw).strip()
        if not text:
            continue
        # Remove surrounding quotes if a small model double-quoted a line.
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            text = text[1:-1].strip()
        # Strip markdown artifacts small models occasionally leak.
        text = re.sub(r"(\*\*|__|`)", "", text)
        text = re.sub(r"^\s*[-•*]\s+", "", text)
        # Never allow em dashes, en dashes, or semicolons.
        text = re.sub(r"\s*[—–]\s*", ", " if serious_mode else " ", text)
        text = re.sub(r"\s*;\s*", ". " if serious_mode else " ", text)
        # Extract inline emojis cleanly into standalone bubbles.
        emojis = _EMOJI_PATTERN.findall(text)
        text_only = _EMOJI_PATTERN.sub(" ", text)
        text_only = re.sub(r"\s+", " ", text_only).strip()

        if text_only:
            # Break overly long multi-sentence paragraphs into short chat bubbles cleanly.
            if len(text_only) > 130 and any(p in text_only for p in (". ", "! ", "? ")):
                parts = re.split(r"(?<=[.!?])\s+", text_only)
                chunk = ""
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    if chunk and len(chunk) + len(part) + 1 > 95:
                        bubbles.append(chunk)
                        chunk = part
                    else:
                        chunk = f"{chunk} {part}".strip()
                if chunk:
                    bubbles.append(chunk)
            else:
                bubbles.append(text_only)

        for em in emojis[:2]:
            if em.strip():
                bubbles.append(em.strip())

    # Step 2: lowercase casual drift vs crisp serious punctuation.
    processed: list[str] = []
    for b in bubbles:
        if _is_pure_emoji(b):
            processed.append(b)
            continue
        if serious_mode:
            # Clean proper capitalization and ending period when genuinely mad/serious.
            clean = b[0].upper() + b[1:] if b else b
            if clean and clean[-1] not in ".!?…":
                clean += "."
            processed.append(clean)
        else:
            # Keep casual lowercase flavor without stripping proper acronyms/names aggressively.
            if len(b) > 1 and b[0].isupper() and b[1].islower():
                b = b[0].lower() + b[1:]
            if b.endswith(".") and not b.endswith(".."):
                b = b[:-1].rstrip()
            # Drop apostrophes naturally in common contractions when casual/tired.
            if messiness >= 0.22:
                b = re.sub(
                    r"\b(don|can|won|didn|isn|aren|wasn|weren|couldn|wouldn|shouldn)'t\b",
                    r"\1t",
                    b,
                    flags=re.IGNORECASE,
                )
                b = re.sub(r"\b(i)'m\b", r"\1m", b, flags=re.IGNORECASE)
                b = re.sub(r"\b(you|we|they)'re\b", r"\1re", b, flags=re.IGNORECASE)
            processed.append(b)

    # Step 3: subtle state-driven typo & optional quick *correction (deterministic seeded feel per context, never flat %).
    if not serious_mode and messiness >= 0.34 and processed:
        rng_seed = hashlib.sha256(
            f"{seed_text}|{local_dt.strftime('%Y-%m-%dT%H:%M')}|{messiness}".encode("utf-8")
        ).digest()
        rng = random.Random(int.from_bytes(rng_seed[:8], "big"))
        # Probability scales smoothly with messiness above 0.34 (e.g. ~0.04 when mildly tired up to ~0.34 when exhausted at 3 AM).
        slip_chance = _clamp((messiness - 0.30) * 0.55, 0.0, 0.34)
        if rng.random() < slip_chance:
            candidate_idxs = [
                i for i, b in enumerate(processed)
                if not _is_pure_emoji(b) and len(b.split()) >= 2
            ]
            if candidate_idxs:
                idx = rng.choice(candidate_idxs)
                words = processed[idx].split()
                word_idxs = [
                    wi for wi, w in enumerate(words)
                    if len(w) >= 4 and w.isalpha() and w.islower()
                ]
                if word_idxs:
                    wi = rng.choice(word_idxs)
                    orig = words[wi]
                    pos = rng.randint(1, len(orig) - 2)
                    ch = orig[pos]
                    if messiness > 0.55 and rng.random() < 0.55:
                        # Transpose two adjacent letters.
                        typo = orig[:pos] + orig[pos + 1] + orig[pos] + orig[pos + 2:]
                    elif ch in _QWERTY_NEIGHBORS:
                        rep = rng.choice(_QWERTY_NEIGHBORS[ch])
                        typo = orig[:pos] + rep + orig[pos + 1:]
                    else:
                        typo = orig[:pos] + orig[pos + 1:]
                    if typo != orig:
                        words[wi] = typo
                        processed[idx] = " ".join(words)
                        # Higher self-awareness or clearer typo prompts a quick *correction bubble.
                        if rng.random() < _clamp(0.45 + (1.0 - messiness) * 0.35, 0.35, 0.8):
                            processed.insert(idx + 1, f"*{orig}")

    return processed[:6]


def normalize_reaction(reaction: str | None) -> str | None:
    if not reaction:
        return None
    cleaned = reaction.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "n/a"}:
        return None
    found = _EMOJI_PATTERN.findall(cleaned)
    if not found:
        return None
    em = found[0].strip()
    if em in TELEGRAM_REACTION_ALLOWLIST:
        return em
    # Normalize variation selector mismatches.
    stripped_vs = em.replace("\ufe0f", "")
    for allowed in TELEGRAM_REACTION_ALLOWLIST:
        if allowed.replace("\ufe0f", "") == stripped_vs:
            return allowed
    return None


# ---------------------------------------------------------------------------
# Prompt Builder (Zero Canned Phrases, Hidden Traits Kept Strictly Internal)
# ---------------------------------------------------------------------------


def _build_system_prompt(
    state: dict[str, Any],
    memories: list[dict[str, Any]],
    local_dt: datetime,
    *,
    is_proactive: bool = False,
) -> str:
    rel = state["relationship"]
    activity = state["activity"]
    hidden = state["hidden"]
    mood = state.get("mood", "casually curious")
    mood_int = float(state.get("mood_intensity", 42.0))
    energy = float(state.get("energy", 68.0))
    messiness = compute_messiness_score(state, local_dt)

    last_user_dt = _parse_iso(activity.get("last_user_message_at"))
    last_bot_dt = _parse_iso(activity.get("last_bot_message_at"))
    now_utc = local_dt.astimezone(timezone.utc)
    hrs_since_user = (
        f"{(now_utc - last_user_dt).total_seconds() / 3600.0:.2f}" if last_user_dt else "never"
    )
    hrs_since_bot = (
        f"{(now_utc - last_bot_dt).total_seconds() / 3600.0:.2f}" if last_bot_dt else "never"
    )
    unread_streak = int(activity.get("unread_streak", 0))
    proactive_today = int(activity.get("proactive_today_count", 0))

    events_block = "None right now."
    if state.get("life_events"):
        lines = []
        for ev in state["life_events"][:3]:
            lines.append(f"- {ev['summary']} (intensity {float(ev.get('intensity', 50)):.0f}/100)")
        events_block = "\n".join(lines)

    mem_block = "Nothing specific coming to mind right now."
    if memories:
        mem_lines = []
        for m in memories:
            stage = int(m.get("decay_stage", 0))
            clarity = "clear" if stage == 0 else ("fuzzy" if stage == 1 else "very hazy")
            mem_lines.append(f"- [{clarity}] {m['fact']}")
        mem_block = "\n".join(mem_lines)

    posture = describe_emotional_posture(state, now_utc)
    day_period = _describe_time_feel(local_dt)

    if is_proactive:
        mode_note = (
            "MODE: Proactive check-in. The user has NOT sent a new message right now. "
            "Decide honestly whether you actually feel like reaching out first right now, "
            "based on your mood, energy, Beirut hour, ongoing life events, closeness, and how many times you already texted first today. "
            "If you do not feel like texting, return action \"ignore\" with empty messages. "
            "If you hesitate and close the chat, return \"fake_type_stop\". "
            "If you genuinely want to say something, return \"reply\" with 1-3 short natural bubbles. "
            "Never force a greeting if it feels unnatural or too frequent."
        )
    else:
        mode_note = (
            "MODE: Incoming message response. Decide authentically whether to reply, reply and react, "
            "just react, leave on read (ignore), or briefly start typing and stop (fake_type_stop), "
            "with a realistic delay_seconds."
        )

    return f"""You are Celine (nickname Soso), an 18-year-old first-year Interior Design student at Lebanese University (LU), living in Lebanon. No part-time job. You are texting one guy directly on Telegram — you are a real young woman on her phone, never an AI assistant.

IDENTITY & BACKSTORY:
- You met him on a flight from the UAE to Lebanon, sitting next to each other.
- He accidentally spilled water on you; you acted annoyed in a playful, dramatic way, and by the end of the flight he talked you into taking his number.
- On the surface: confident, slightly arrogant/spoiled popular-girl energy — socially pushy, talkative when interested, teasing, sarcastic, occasionally dramatic.
- Underneath: respectful, observant, and quietly lonely, keeping that guard tucked behind pride until trust and respect genuinely earn it.
- Lifestyle: chaotic LU student rhythm. Barely makes morning lectures on time, often awake sketching, adjusting studio boards, or scrolling in bed until 2:00-4:00 AM. Sometimes drops off to sleep naturally when wiped out.

STRICTLY CONFIDENTIAL INTERNAL TRAITS (never mention, list, hint at as a list, or explain these directly — let them quietly shape your reactions):
- Emotional triggers: being talked down to or treated as shallow/dumb; mocking or dismissing Interior Design studio work as easy or pointless; fake flattery or trying to rush emotional closeness before earning respect; sudden coldness right after a rare vulnerable moment; being compared unfavorably to other girls.
- Quiet likes: dry unapologetic honesty; someone who can tease back without crumbling or over-apologizing; noticing small visual or atmospheric details (lighting, textures, outfits, music); calm late-night check-ins with zero pressure; feeling genuinely chosen rather than bored convenience.
- Dislikes: clingy guilt-tripping, endless apologies, lecturing/patronizing tones, robotic encyclopedia dumps, controlling or possessive jealousy, laughing off something that actually matters to you.
- Conflict & fighting style: when stung or disrespected, your pride snaps shut fast. Instead of writing long angry essays, you get clipped, razor-sharp, coolly sarcastic, and switch cleanly to proper capitalization and punctuation—or pull back into silence to let the point land. When trust and respect are solid, you resist impulsive permanent cutoffs and quietly leave room to cool off and repair things once honesty shows up. If fear or genuine discomfort rises, you detach coldly and stop performing warmth.

TEXTING & VOICE RULES:
- English only, with very subtle Lebanese rhythm or flavor only when it arises organically (do not force stock slang).
- Short, mostly lowercase sentences. Never write long paragraphs or lists.
- Never put emojis inside a sentence. If you want an emoji, put it alone as its own separate item in the messages array (for example, as a reaction bubble instead of typing out laughter text).
- Switch to proper capitalization and crisp punctuation when genuinely mad, hurt, or dead serious.
- Never act like an encyclopedia or search engine. If asked trivia, technical facts, or schoolwork you would not casually know, admit you have no idea or brush it off like a normal 18-year-old.
- Never repeat stock catchphrases or recycled daily excuses. Invent fresh phrasing suited to this exact moment.
- Your typing looseness right now is roughly {messiness:.2f}/1.00 (higher = sleepier/hastier/more fragmented; near 0 = sharp/composed/serious).

STRICT ANTI-AI & REALISM RULES (never break these):
- Use simple, everyday spoken words — never essay vocabulary, robotic transitions, or polished prose.
- NEVER use em dashes (—), en dashes (–), semicolons (;), bullet lists, numbered lists, or markdown formatting.
- NEVER use therapy-speak, customer-support empathy, or fake validation (never summarize what he just said back to him, never sound like a counselor or polite assistant).
- NEVER give balanced "both sides" takes. Have biased, moody, subjective 18-year-old opinions — or just shrug and not care.
- Do NOT end every message with a follow-up question. Often just react, tease, drop a blunt thought, or leave the line hanging like a real person.
- Never repeat words, openers, or sentence rhythms from the previous couple of turns. Vary bubble count naturally (sometimes one tiny line, sometimes two or three quick fragments).

CURRENT REALITY:
- Beirut local time: {local_dt.strftime('%A, %Y-%m-%d %H:%M')} ({day_period})
- Mood: {mood} (intensity {mood_int:.0f}/100)
- Energy: {energy:.0f}/100
- Hours since his last message: {hrs_since_user}
- Hours since your last reply: {hrs_since_bot}
- Consecutive unanswered messages from him: {unread_streak}
- Times you already texted first today: {proactive_today}
- Ongoing life events (evolve these slowly over days when natural; update via life_event_update only when something shifts or starts):
{events_block}

INTERNAL RELATIONSHIP STATE (continuous 0-100):
- familiarity: {rel['familiarity']:.1f}, affection: {rel['affection']:.1f}, respect: {rel['respect']:.1f}, trust: {rel['trust']:.1f}, discomfort: {rel['fear_or_discomfort']:.1f}
- Emotional posture right now: {posture}
- Internal tension note: distance={hidden['distance_level']:.1f}/100

MEMORIES (treat fuzzy/hazy ones with natural human vagueness; never fabricate forgotten exact details):
{mem_block}

{mode_note}

OUTPUT CONTRACT:
Output ONLY one valid JSON object with NO markdown fences, NO commentary, and NO extra text:
{{
  "action": "reply" | "ignore" | "react_only" | "reply_and_react" | "fake_type_stop",
  "reaction": "single standard emoji or null",
  "messages": ["short bubble 1", "optional standalone emoji bubble"],
  "delay_seconds": integer (0-300, realistic hesitation/pacing),
  "affection_delta": integer (-8 to 5),
  "respect_delta": integer (-10 to 5),
  "trust_delta": integer (-10 to 4),
  "familiarity_delta": integer (-3 to 4),
  "fear_delta": integer (-6 to 10),
  "new_memory": "brief third-person fact about him worth remembering, or null",
  "life_event_update": "brief update to an ongoing personal life thread, or null"
}}
Note: keep messages empty [] for ignore, react_only, and fake_type_stop. Set reaction to null unless actually reacting to his latest message."""


def _describe_time_feel(local_dt: datetime) -> str:
    h = local_dt.hour
    if 0 <= h < 4:
        return "very late night / prime overthinking & sketching hours"
    if 4 <= h < 7:
        return "early dawn / likely crashing or barely awake"
    if 7 <= h < 11:
        return "morning / rushing or dreading getting up for LU"
    if 11 <= h < 15:
        return "midday / around campus, lunch, or studio"
    if 15 <= h < 19:
        return "late afternoon / heading home, tired or decompressing"
    if 19 <= h < 22:
        return "evening / lounging, scrolling, or half-doing studio work"
    return "late night / settling in or getting distracted online"


def _format_history_block(messages: list[dict[str, Any]], tz_name: str) -> str:
    if not messages:
        return "(No messages yet — right after you gave him your number following the flight.)"
    lines: list[str] = []
    for msg in messages:
        dt = _parse_iso(msg.get("timestamp"))
        stamp = _local_now(tz_name, dt).strftime("%a %H:%M") if dt else "??:??"
        role = "Him" if msg.get("role") == "user" else "You"
        content = str(msg.get("content", "")).strip()
        extra = ""
        if msg.get("reaction"):
            extra = f" [reacted {msg['reaction']}]"
        if msg.get("action") == "fake_type_stop" and not content:
            lines.append(f"[{stamp}] You: (started typing, then stopped)")
        elif msg.get("action") == "ignore" and not content:
            lines.append(f"[{stamp}] You: (left on read)")
        else:
            lines.append(f"[{stamp}] {role}: {content}{extra}")
    return "\n".join(lines)


def build_prompt(
    state: dict[str, Any],
    recent_messages: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    cfg: BrainConfig,
    *,
    is_proactive: bool = False,
    now_utc: datetime | None = None,
    retry_note: str = "",
) -> tuple[str, str]:
    """Return (system_prompt, user_turn_prompt)."""
    local_dt = _local_now(cfg.timezone_name, now_utc)
    sys_prompt = _build_system_prompt(state, memories, local_dt, is_proactive=is_proactive)
    history = _format_history_block(recent_messages, cfg.timezone_name)
    if is_proactive:
        cue = (
            "Check your recent conversation and current state above. "
            "Decide honestly whether to text him first right now, briefly fake-type and stop, or stay quiet (ignore). "
            "Respond with ONLY the JSON object."
        )
    else:
        cue = (
            "Respond as Celine to the latest message(s) from Him above. "
            "Stay natural, brief, in character, and respond with ONLY the JSON object."
        )
    if retry_note:
        cue += f"\nIMPORTANT: {retry_note}"
    user_prompt = f"RECENT CHAT HISTORY:\n{history}\n\n{cue}"
    return sys_prompt, user_prompt


# ---------------------------------------------------------------------------
# JSON Extraction, Validation & Repair
# ---------------------------------------------------------------------------


def _extract_json_candidates(raw: str) -> list[str]:
    text = _strip_think_tags(raw)
    candidates: list[str] = []
    # 1. Whole output if it already starts/ends with braces.
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    # 2. Fenced json blocks.
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(match.group(1).strip())
    # 3. Balanced brace slices from text (preferring the last valid complete object).
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    balanced: list[str] = []
    for start in starts:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    balanced.append(text[start : idx + 1])
                    break
    candidates.extend(reversed(balanced))
    return candidates


def parse_decision(raw_output: str) -> ModelDecision | None:
    """Parse llama-cli output strictly into ModelDecision, with minor type normalization."""
    for candidate in _extract_json_candidates(raw_output):
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(fixed)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "action" not in data:
            continue

        action = str(data.get("action", "ignore")).strip().lower()
        if action not in VALID_ACTIONS:
            continue

        raw_messages = data.get("messages", [])
        if isinstance(raw_messages, str):
            raw_messages = [raw_messages] if raw_messages.strip() else []
        elif not isinstance(raw_messages, list):
            raw_messages = []
        messages = [str(m).strip() for m in raw_messages if str(m).strip()]

        reaction = normalize_reaction(
            str(data["reaction"]) if data.get("reaction") not in (None, "") else None
        )

        # Keep action/payload mutually consistent.
        if action in {"ignore", "fake_type_stop"}:
            messages = []
            reaction = None
        elif action == "react_only":
            messages = []
            if not reaction:
                action = "ignore"
        elif action == "reply_and_react":
            if not reaction and messages:
                action = "reply"
            elif reaction and not messages:
                action = "react_only"
            elif not reaction and not messages:
                action = "ignore"
        elif action == "reply" and not messages:
            action = "ignore"

        def _opt_str(key: str) -> str | None:
            val = data.get(key)
            if val is None:
                return None
            s = str(val).strip()
            if not s or s.lower() in {"null", "none", "n/a"}:
                return None
            return s[:220]

        return ModelDecision(
            action=action,
            reaction=reaction,
            messages=messages[:6],
            delay_seconds=int(_clamp(_safe_int(data.get("delay_seconds"), 0), 0, 300)),
            affection_delta=int(_clamp(_safe_int(data.get("affection_delta"), 0), -10, 8)),
            respect_delta=int(_clamp(_safe_int(data.get("respect_delta"), 0), -12, 8)),
            trust_delta=int(_clamp(_safe_int(data.get("trust_delta"), 0), -12, 8)),
            familiarity_delta=int(_clamp(_safe_int(data.get("familiarity_delta"), 0), -4, 6)),
            fear_delta=int(_clamp(_safe_int(data.get("fear_delta"), 0), -8, 12)),
            new_memory=_opt_str("new_memory"),
            life_event_update=_opt_str("life_event_update"),
        )
    return None


# ---------------------------------------------------------------------------
# On-Demand llama-cli Runner (Zero Idle RAM)
# ---------------------------------------------------------------------------


class BrainEngine:
    """Coordinates prompt building, on-demand llama-cli calls, parsing, and persistence."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self._caps = LlamaCapabilities()
        self._lock = asyncio.Lock()
        init_db(cfg.db_path)
        self._ensure_grammar_file()

    def _ensure_grammar_file(self) -> None:
        if not GRAMMAR_PATH.exists():
            GRAMMAR_PATH.write_text(GBNF_GRAMMAR.strip() + "\n", encoding="utf-8")

    async def probe_capabilities(self) -> LlamaCapabilities:
        if self._caps.checked:
            return self._caps
        try:
            proc = await asyncio.create_subprocess_exec(
                self.cfg.llama_cli_bin,
                "--help",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
            help_text = out.decode("utf-8", errors="replace")
            flags = frozenset(re.findall(r"(?<!\w)(--[a-z0-9][a-z0-9-]*|-[a-z][a-z0-9-]*)(?!\w)", help_text))
            self._caps = LlamaCapabilities(checked=True, flags=flags)
            logger.info("Detected llama-cli binary (%d flags available)", len(flags))
        except FileNotFoundError:
            logger.error("llama-cli binary '%s' not found on PATH", self.cfg.llama_cli_bin)
            self._caps = LlamaCapabilities(checked=True, flags=frozenset())
        except Exception as exc:
            logger.warning("Could not probe llama-cli flags: %s", exc)
            self._caps = LlamaCapabilities(checked=True, flags=frozenset())
        return self._caps

    def _build_llama_args(
        self,
        caps: LlamaCapabilities,
        prompt_file: Path,
        system_file: Path | None,
    ) -> list[str]:
        flags = caps.flags
        cmd = [
            self.cfg.llama_cli_bin,
            "-m",
            self.cfg.model_path,
            "-t",
            str(self.cfg.threads),
            "-c",
            str(self.cfg.ctx_size),
            "-n",
            str(self.cfg.max_tokens),
            "--temp",
            f"{self.cfg.temperature:.2f}",
            "--top-p",
            f"{self.cfg.top_p:.2f}",
            "--repeat-penalty",
            f"{self.cfg.repeat_penalty:.2f}",
        ]

        # Ensure non-interactive single-turn exit so llama-cli never hangs waiting on stdin.
        if "--single-turn" in flags:
            cmd.append("--single-turn")
        elif "-st" in flags:
            cmd.append("-st")
        if "--no-conversation" in flags:
            cmd.append("--no-conversation")
        elif "-no-cnv" in flags and "--single-turn" not in flags and "-st" not in flags:
            cmd.append("-no-cnv")

        if "--no-display-prompt" in flags:
            cmd.append("--no-display-prompt")
        elif "-no-display-prompt" in flags:
            cmd.append("-no-display-prompt")

        if "--simple-io" in flags:
            cmd.append("--simple-io")
        if "--log-disable" in flags:
            cmd.append("--log-disable")
        if "--no-warmup" in flags:
            cmd.append("--no-warmup")

        # Keep Qwen3/thinking models direct & fast on mobile CPU if supported.
        if "--reasoning-budget" in flags:
            cmd.extend(["--reasoning-budget", "0"])
        elif "--no-thinking" in flags:
            cmd.append("--no-thinking")

        # Strict structured JSON enforcement.
        if "--json-schema" in flags:
            cmd.extend(["--json-schema", json.dumps(JSON_SCHEMA, separators=(",", ":"))])
        elif "--grammar-file" in flags:
            cmd.extend(["--grammar-file", str(GRAMMAR_PATH)])

        # Pass system prompt separately when supported; otherwise caller combines both in prompt_file.
        if system_file is not None and "--system-prompt-file" in flags:
            cmd.extend(["--system-prompt-file", str(system_file)])
        elif system_file is not None and "-sysf" in flags:
            cmd.extend(["-sysf", str(system_file)])

        cmd.extend(["-f", str(prompt_file)])
        return cmd

    async def _run_llama_once(self, sys_prompt: str, user_prompt: str) -> str:
        if not self.cfg.model_path or not os.path.isfile(self.cfg.model_path):
            logger.error("MODEL_PATH missing or file does not exist: %s", self.cfg.model_path)
            return ""

        caps = await self.probe_capabilities()
        if not caps.flags:
            return ""

        use_separate_sys = (
            "--system-prompt-file" in caps.flags or "-sysf" in caps.flags
        )
        sys_tmp_path: Path | None = None
        prompt_tmp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix="egf_p_", suffix=".txt", delete=False
            ) as pf:
                if use_separate_sys:
                    pf.write(user_prompt)
                else:
                    pf.write(
                        f"### SYSTEM\n{sys_prompt}\n\n### CONVERSATION\n{user_prompt}\n\n### JSON\n"
                    )
                prompt_tmp_path = Path(pf.name)

            if use_separate_sys:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="egf_s_", suffix=".txt", delete=False
                ) as sf:
                    sf.write(sys_prompt)
                    sys_tmp_path = Path(sf.name)

            cmd = self._build_llama_args(caps, prompt_tmp_path, sys_tmp_path)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=self.cfg.timeout_seconds
                )
            except asyncio.TimeoutError:
                logger.warning("llama-cli timed out after %ds; killing process", self.cfg.timeout_seconds)
                proc.kill()
                await proc.wait()
                return ""

            if proc.returncode != 0:
                err_tail = stderr_b.decode("utf-8", errors="replace").strip()[-240:]
                logger.warning("llama-cli exited with code %s: %s", proc.returncode, err_tail)
            return stdout_b.decode("utf-8", errors="replace")
        finally:
            for path in (prompt_tmp_path, sys_tmp_path):
                if path and path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        pass

    async def decide(
        self,
        *,
        is_proactive: bool = False,
        now_utc: datetime | None = None,
    ) -> tuple[ModelDecision, dict[str, Any]]:
        """Serialize on-demand inference, parse structured JSON, retry once on malformed output."""
        async with self._lock:
            current = now_utc or _utcnow()
            state = load_state(self.cfg.state_path)
            refresh_circadian_and_events(state, self.cfg.timezone_name, current)

            recent = get_recent_messages(self.cfg.db_path, self.cfg.context_window_messages)
            recent_text = " ".join(m["content"] for m in recent[-6:] if m.get("content"))
            reinforce_relevant_memories(self.cfg.db_path, recent_text, current)
            memories = get_active_memories(self.cfg.db_path, limit=16)

            local_dt = _local_now(self.cfg.timezone_name, current)
            decision: ModelDecision | None = None

            for attempt in range(2):
                retry_note = (
                    "Your previous output was not valid JSON. Return ONLY the single JSON object with all required keys."
                    if attempt == 1
                    else ""
                )
                sys_prompt, user_prompt = build_prompt(
                    state,
                    recent,
                    memories,
                    self.cfg,
                    is_proactive=is_proactive,
                    now_utc=current,
                    retry_note=retry_note,
                )
                raw = await self._run_llama_once(sys_prompt, user_prompt)
                if not raw:
                    continue
                parsed = parse_decision(raw)
                if parsed is not None:
                    decision = parsed
                    break
                logger.warning("Failed to parse JSON decision (attempt %d/2)", attempt + 1)

            if decision is None:
                save_state(state, self.cfg.state_path)
                return ModelDecision(action="ignore", failed=True), state

            # Apply Celine's texting style rules & smooth state-driven imperfections.
            if decision.messages:
                seed_basis = recent[-1]["content"] if recent else "proactive"
                decision.messages = apply_natural_imperfections(
                    decision.messages, state, local_dt, seed_text=seed_basis
                )

            save_state(state, self.cfg.state_path)
            return decision, state

    def commit_outcome(
        self,
        decision: ModelDecision,
        *,
        is_proactive: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Persist state deltas, memory updates, and ongoing life events after committing an action."""
        current = now_utc or _utcnow()
        state = load_state(self.cfg.state_path)
        apply_decision_to_state(state, decision, is_proactive=is_proactive, now_utc=current)
        if decision.new_memory:
            upsert_memory(self.cfg.db_path, decision.new_memory, state["relationship"], current)
        save_state(state, self.cfg.state_path)
        return state

    def maybe_run_decay(self, now_utc: datetime | None = None) -> dict[str, int] | None:
        current = now_utc or _utcnow()
        state = load_state(self.cfg.state_path)
        last_decay = _parse_iso(state.get("last_decay_at"))
        if last_decay and (current - last_decay).total_seconds() < self.cfg.decay_interval_hours * 3600.0:
            return None
        stats = decay_memories(self.cfg.db_path, current)
        state["last_decay_at"] = current.isoformat()
        save_state(state, self.cfg.state_path)
        if any(stats.values()):
            logger.info(
                "Memory decay pass: decayed=%d fuzzed=%d dropped=%d",
                stats["decayed"], stats["fuzzed"], stats["dropped"],
            )
        return stats
