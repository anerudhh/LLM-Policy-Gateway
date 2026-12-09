"""PII and secret detection with validation (Verhoeff, Luhn) to cut false positives."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# --- checksums --------------------------------------------------------------

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(number: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_valid(number: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# --- patterns ---------------------------------------------------------------

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Aadhaar: 12 digits, first digit 2-9, optionally grouped 4-4-4.
_AADHAAR = re.compile(r"(?<![\d\w])[2-9]\d{3}[ \-]?\d{4}[ \-]?\d{4}(?![\d\w])")
_AADHAAR_CONTEXT = re.compile(r"aadh?aa?r|uidai|\buid\b", re.I)
# PAN: AAAPA1234A - 4th char encodes holder type.
_PAN = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+91[ \-]?|\b0)?[6-9]\d{4}[ \-]?\d{5}\b"  # India mobile
    r"|\+\d{1,3}[ \-]?\(?\d{1,4}\)?(?:[ \-]?\d{2,4}){2,4}\b"  # international
    r"|\(\d{3}\)[ \-]?\d{3}[ \-]\d{4}\b"  # (555) 123-4567
    r"|\b\d{3}[\-.]\d{3}[\-.]\d{4}\b"  # 555-123-4567
    r")"
)
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_SECRETS = [
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"),  # OpenAI / Anthropic style
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # GitHub tokens
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),  # Google API key
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),  # Slack tokens
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|$)"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
]


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int
    value: str


def _find_aadhaar(text: str) -> list[Finding]:
    out = []
    for m in _AADHAAR.finditer(text):
        digits = _digits(m.group())
        # Checksum-valid numbers are flagged anywhere; invalid ones only when
        # the surrounding text says it is an Aadhaar ("Aadhaar-style" IDs).
        window = text[max(0, m.start() - 40) : m.start()]
        if verhoeff_valid(digits) or _AADHAAR_CONTEXT.search(window):
            out.append(Finding("aadhaar", m.start(), m.end(), m.group()))
    return out


def _find_cards(text: str) -> list[Finding]:
    out = []
    for m in _CARD.finditer(text):
        digits = _digits(m.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits) and len(set(digits)) > 1:
            out.append(Finding("credit_card", m.start(), m.end(), m.group()))
    return out


def _regex(kind: str, pattern: re.Pattern[str]):
    def find(text: str) -> list[Finding]:
        return [Finding(kind, m.start(), m.end(), m.group()) for m in pattern.finditer(text)]

    return find


def _find_secrets(text: str) -> list[Finding]:
    out: list[Finding] = []
    for pattern in _SECRETS:
        out.extend(Finding("secret", m.start(), m.end(), m.group()) for m in pattern.finditer(text))
    return out


# Order matters: earlier detectors win overlapping spans (a card number must not
# be half-matched as a phone number).
_DETECTORS = [
    ("secret", _find_secrets),
    ("email", _regex("email", _EMAIL)),
    ("credit_card", _find_cards),
    ("aadhaar", _find_aadhaar),
    ("pan", _regex("pan", _PAN)),
    ("phone", _regex("phone", _PHONE)),
    ("ipv4", _regex("ipv4", _IPV4)),
]


PII_TYPES_ALL = tuple(kind for kind, _ in _DETECTORS)


def detect(text: str, types: list[str] | tuple[str, ...]) -> list[Finding]:
    """Return non-overlapping findings, sorted by position."""
    if not text:
        return []
    enabled = set(types)
    taken: list[tuple[int, int]] = []
    findings: list[Finding] = []
    for kind, finder in _DETECTORS:
        if kind not in enabled:
            continue
        for f in finder(text):
            if any(f.start < e and s < f.end for s, e in taken):
                continue
            taken.append((f.start, f.end))
            findings.append(f)
    findings.sort(key=lambda f: f.start)
    return findings


@dataclass
class Redactor:
    """Redacts text for one request; keeps the placeholder map for pseudonymization."""

    types: list[str]
    mode: str = "mask"
    counts: Counter = field(default_factory=Counter)
    mapping: dict[str, str] = field(default_factory=dict)  # placeholder -> original
    _reverse: dict[str, str] = field(default_factory=dict)  # original -> placeholder
    _seq: Counter = field(default_factory=Counter)

    def _placeholder(self, f: Finding) -> str:
        if self.mode != "pseudonymize":
            return f"[{f.type.upper()}]"
        if f.value in self._reverse:
            return self._reverse[f.value]
        self._seq[f.type] += 1
        token = f"<{f.type.upper()}_{self._seq[f.type]}>"
        self._reverse[f.value] = token
        self.mapping[token] = f.value
        return token

    def redact(self, text: str) -> str:
        findings = detect(text, self.types)
        if not findings:
            return text
        parts: list[str] = []
        cursor = 0
        for f in findings:
            parts.append(text[cursor : f.start])
            parts.append(self._placeholder(f))
            self.counts[f.type] += 1
            cursor = f.end
        parts.append(text[cursor:])
        return "".join(parts)

    def restore(self, text: str) -> str:
        for token, original in self.mapping.items():
            text = text.replace(token, original)
        return text
