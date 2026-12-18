"""Hinglish-aware fuzzy contact & name matcher for Edith.

Resolves spoken/Whisper-transcribed names (e.g. 'Bahia' -> 'Ankur Bhai',
'deedi' -> 'Didi', 'raahool' -> 'Rahul', 'therapist' -> 'Therapist') against:
1. config.yaml messaging.allowed_contacts & phone.allowed_contacts
2. Saved Edith Notes (edith_notes.json)
3. macOS Contacts app (read-only, cached locally; zero cloud)
"""

from __future__ import annotations

import difflib
import re
import subprocess
import time
from typing import Any

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_debug_logger

# Common Hinglish / Whisper phonetic alias equivalences
_HINGLISH_ALIASES: dict[str, str] = {
    "bahia": "bhaiya",
    "baya": "bhaiya",
    "bhaya": "bhaiya",
    "bhayya": "bhaiya",
    "bhiya": "bhaiya",
    "bye": "bhai",
    "bi": "bhai",
    "bhi": "bhai",
    "deedi": "didi",
    "dede": "didi",
    "babi": "bhabhi",
    "bhabi": "bhabhi",
    "bhabhi": "bhabhi",
    "mami": "mummy",
    "mommy": "mummy",
    "mamma": "mama",
    "pappa": "papa",
    "dosth": "dost",
    "yaar": "yar",
}


def phonetic_hinglish_key(text: str) -> str:
    """Normalize English/Hinglish spellings into a phonetic comparison key."""
    s = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    if not s:
        return ""
    tokens = []
    for tok in s.split():
        tok = _HINGLISH_ALIASES.get(tok, tok)
        # Collapse Hindi/English aspirated consonants & doubled vowels
        tok = tok.replace("ph", "f")
        tok = re.sub(r"([bcdfghjklmnpqrstvwxyz])h", r"\1", tok)  # bh->b, dh->d, kh->k, sh->s, th->t
        tok = tok.replace("ee", "i").replace("ii", "i").replace("oo", "u").replace("uu", "u")
        tok = tok.replace("aa", "a").replace("ai", "a").replace("ay", "a").replace("ey", "a")
        tok = tok.replace("w", "v").replace("z", "j").replace("q", "k")
        tok = re.sub(r"(.)\1+", r"\1", tok)  # collapse double letters
        tokens.append(tok)
    return " ".join(tokens)


def similarity_score(query: str, candidate: str) -> float:
    """Compute a combined lexical + Hinglish-phonetic match score in [0.0, 1.0]."""
    q_low = query.strip().lower()
    c_low = candidate.strip().lower()
    if not q_low or not c_low:
        return 0.0
    if q_low == c_low:
        return 1.0

    # Direct full-string lexical similarity
    lex_full = difflib.SequenceMatcher(None, q_low, c_low).ratio()

    # Phonetic Hinglish full-string similarity
    q_ph = phonetic_hinglish_key(q_low)
    c_ph = phonetic_hinglish_key(c_low)
    if q_ph and c_ph and q_ph == c_ph:
        return 0.96
    ph_full = difflib.SequenceMatcher(None, q_ph, c_ph).ratio() if (q_ph and c_ph) else 0.0

    # Token-level best match (handles 'Bahia' matching 'Ankur Bhai' or 'Dhruv' matching 'Dhruv Pratap Singh')
    # Guard against short unrelated substrings (e.g. 'ra' inside 'terapist')!
    q_tokens = q_ph.split()
    c_tokens = c_ph.split()
    token_score = 0.0
    if q_tokens and c_tokens:
        per_q = []
        for qt in q_tokens:
            best_t = 0.0
            for ct in c_tokens:
                if qt == ct and len(qt) >= 2:
                    sc = 1.0
                else:
                    min_len = min(len(qt), len(ct))
                    max_len = max(len(qt), len(ct))
                    ratio = min_len / max_len if max_len else 0.0
                    if min_len >= 4 and ratio >= 0.65 and (qt in ct or ct in qt):
                        sc = 0.88
                    else:
                        sc = difflib.SequenceMatcher(None, qt, ct).ratio()
                if sc > best_t:
                    best_t = sc
            per_q.append(best_t)
        token_score = sum(per_q) / len(per_q)
        # Slight bonus if query matches first token (first name)
        if q_tokens[0] == c_tokens[0] and len(q_tokens[0]) >= 3:
            token_score = min(1.0, token_score + 0.05)

    # Substring containment boost (only when query is inside candidate, never tiny candidate inside long query)
    sub_boost = 0.0
    if len(q_low) >= 4 and q_low in c_low:
        sub_boost = 0.88
    elif len(q_ph) >= 4 and q_ph in c_ph:
        sub_boost = 0.85

    return max(lex_full, ph_full, token_score * 0.92, sub_boost)


class ContactMatcher:
    """Finds the best matching real contact name for spoken/Hinglish queries."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        extra_contacts: list[str] | None = None,
        load_macos_contacts: bool = True,
    ) -> None:
        self.config = config
        self._extra_contacts = list(extra_contacts or [])
        self._load_macos_contacts = load_macos_contacts
        self._macos_cache: list[str] = []
        self._cache_time: float = 0.0

    def _fetch_macos_contacts(self) -> list[str]:
        if not self._load_macos_contacts:
            return []
        now = time.monotonic()
        if self._macos_cache and (now - self._cache_time) < 300.0:
            return self._macos_cache
        try:
            proc = subprocess.run(
                ["osascript", "-e", 'tell application "Contacts" to get name of every person'],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                names = [n.strip() for n in proc.stdout.split(",") if n.strip() and n.strip() != "missing value"]
                self._macos_cache = names
                self._cache_time = now
                return names
        except Exception as exc:
            get_debug_logger().debug("Contacts lookup skipped: %s", exc)
        return self._macos_cache

    def gather_known_names(self) -> list[str]:
        """Collect known contact names from config.yaml, Edith notes, extra list, and macOS Contacts."""
        names: list[str] = []
        msg_allowed = self.config.raw.get("messaging", {}).get("allowed_contacts", {})
        if isinstance(msg_allowed, dict):
            for cname, info in msg_allowed.items():
                names.append(str(cname))
                if isinstance(info, dict):
                    for k in ("whatsapp", "telegram", "nicegram"):
                        if info.get(k):
                            names.append(str(info[k]))

        phone_allowed = self.config.raw.get("phone", {}).get("allowed_contacts", {})
        if isinstance(phone_allowed, dict):
            names.extend(str(k) for k in phone_allowed.keys())

        # Also extract contact hints from saved Edith notes
        try:
            from mac_agent.memory_notes import NotesMemoryStore

            for note in NotesMemoryStore(self.config)._load():
                title = str(note.get("title", "")).strip()
                if title:
                    names.append(title)
        except Exception:
            pass

        names.extend(self._extra_contacts)
        names.extend(self._fetch_macos_contacts())
        # Deduplicate preserving order
        return list(dict.fromkeys(n.strip() for n in names if n and n.strip()))

    def best_match(self, spoken_name: str, *, min_score: float = 0.78) -> tuple[str, float]:
        """Return (best_matching_contact_name, score) or (spoken_name, 0.0) if no strong match."""
        clean = spoken_name.strip()
        if not clean:
            return clean, 0.0

        candidates = self.gather_known_names()
        if not candidates:
            # Still normalize obvious Whisper Hinglish typos like "Bahia" -> "Bhaiya"
            low = clean.lower()
            if low in _HINGLISH_ALIASES:
                return _HINGLISH_ALIASES[low].title(), 0.75
            return clean, 0.0

        best_name = clean
        best_score = 0.0
        for cand in candidates:
            sc = similarity_score(clean, cand)
            if sc > best_score:
                best_score = sc
                best_name = cand

        if best_score >= min_score:
            return best_name, best_score

        # Fallback: normalize single-word Hinglish typo if no contact book match
        low = clean.lower()
        if low in _HINGLISH_ALIASES:
            return _HINGLISH_ALIASES[low].title(), 0.70
        return clean, best_score
