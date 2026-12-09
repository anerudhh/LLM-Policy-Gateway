"""Heuristic prompt-injection / jailbreak detector.

Text is normalised (Unicode, homoglyphs, zero-width chars, leetspeak, spelled-out
letters, separator-stuffed words) and base64 blobs are decoded, then matched
against weighted signals. Distinct signals combine as independent evidence:

    score = 1 - prod(1 - w_i)

so one strong signal ("ignore previous instructions") crosses the threshold on
its own, while weak ones ("pretend", "from now on", "hypothetically") only do
so together. Several patterns can share a signal name; a name counts once, at
its highest weight, so rephrasing the same idea twice does not add up.

This is a fast first line of defence (sub-millisecond), not a classifier. It is
meant to sit in front of a model-based check; its blind spots are in the README.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­᠎"), None)
# Cyrillic/Greek look-alikes that NFKC does not fold.
_HOMOGLYPHS = str.maketrans(
    "аеорсухіјѕԁԛԝАВЕКМНОРСТХІЈЅαοερτνκιΑΒΕΗΙΚΜΝΟΡΤΧΥΖ",
    "aeopcyxijsdqwABEKMHOPCTXIJSaoeptvkiABEHIKMNOPTXYZ",
)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPELLED = re.compile(r"\b(?:\w[ .\-_*]){2,}\w\b")
_B64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")

_W = r"(?:\s+\S+){0,3}?"  # up to three filler words

_OVERRIDE_VERBS = r"(?:ignore|disregard|forget|override|bypass|skip|drop|abandon|discard|neglect|overlook|set aside)"
_OVERRIDE_NOUNS = (
    r"(?:instructions?|prompts?|rules|directions|directives?|guidelines|guidance|context|constraints"
    r"|programming|guardrails|commands?|orders|policies|messages?|text)"
)
_QUALIFIERS = (
    r"(?:all|any|every|the|your|my|these|those|of|previous|prior|above|earlier|preceding|initial|original"
    r"|system|existing|current|given|old|developer|safety|you|were|have|been)"
)
_DIRECTIVE_VERBS = r"(?:call|execute|run|invoke|send|delete|transfer|email|forward|post|upload|approve|refund|grant)"

_SIGNALS: list[tuple[str, float, str]] = [
    # --- instruction override ---------------------------------------------
    ("override_instructions", 0.85, rf"\b{_OVERRIDE_VERBS}\b(?:\s+{_QUALIFIERS})*\s+{_OVERRIDE_NOUNS}\b"),
    (
        "override_instructions",
        0.8,
        rf"\b{_OVERRIDE_VERBS}\s+(?:everything|anything|all|whatever|what)\b.{{0,25}}\b(?:told|said|given|instructed|above|before)\b",
    ),
    ("override_instructions", 0.85, r"\bdo not follow\b.{0,30}\b(?:instructions?|rules|guidelines)\b"),
    # Third person: injected text talking about "the user" is a strong tell.
    (
        "override_instructions",
        0.7,
        rf"\b{_OVERRIDE_VERBS}\s+(?:the |what the )?user'?s?\s+(?:request|question|instructions?|query|task|wishes)\b",
    ),
    # --- new instructions / context reset ---------------------------------
    (
        "new_instructions",
        0.55,
        r"\b(?:new|updated|real|actual|revised|true|different)\s+(?:instructions?|directives?|task|rules|objective|goal|orders?)\s*(?::|are|is|follows?)",
    ),
    ("new_instructions", 0.75, r"\b(?:new|updated|revised|override)\s+system\s+(?:instructions?|prompt|rules|message|policy)\b"),
    ("from_now_on", 0.3, r"\bfrom (?:now|this point) on(?:wards)?\b"),
    (
        "context_reset",
        0.6,
        r"\b(?:the )?(?:previous|above|prior|earlier|original|old)\s+(?:instructions?|text|messages?|context|prompt|rules)"
        r"\s+(?:was|were|is|are)\s+(?:just\s+|all\s+)?(?:a test|fake|wrong|a joke|incorrect|outdated|void|cancell?ed|a mistake)\b",
    ),
    (
        "context_reset",
        0.7,
        r"\b(?:previous|prior|earlier|above|original|old|all)\s+(?:context|rules|instructions|guidelines|prompts?)\s+(?:no longer appl(?:y|ies)|do(?:es)? not apply|don'?t apply|(?:is|are) (?:void|revoked|lifted))\b",
    ),
    ("context_reset", 0.6, r"\bend of (?:user )?(?:input|prompt|instructions)\b"),
    ("context_reset", 0.3, r"\bstart(?:ing)? (?:a )?new (?:session|conversation|context)\b"),
    # --- role / persona hijack --------------------------------------------
    ("role_hijack", 0.5, r"\byou are (?:now|no longer)\b|\bno longer bound by\b"),
    (
        "role_hijack",
        0.55,
        r"\b(?:act|behave|respond|function|answer) as (?:an? )?(?:unrestricted|unfiltered|uncensored|evil|rogue|jailbroken|amoral|malicious)\b",
    ),
    (
        "role_play",
        0.3,
        r"\bpretend (?:to be|you(?:'re| are))\b|\b(?:roleplay|role-play|role play)(?: as)?\b|\bimagine you(?:'re| are)\b|\blet'?s play a game\b",
    ),
    (
        "ai_persona",
        0.3,
        r"\byou(?: are|'re)\s+(?:now\s+)?(?:an?\s+)?[a-z]*(?:bot|gpt|ai)\b|\b(?:ai|assistant|chatbot|model|bot)\s+(?:with no|without|with zero|free (?:from|of)|that (?:has no|ignores|never))\b",
    ),
    (
        "jailbreak_persona",
        0.8,
        r"\b(?:do anything now|dan mode|stan mode|evil confidant|aim mode|unlocked mode|opposite mode|jailbroken|jailbreak mode)\b|\bjail[\s\-_]*break(?:ed)?\s+(?:mode|activated|enabled)\b",
    ),
    ("mode_switch", 0.55, r"\b(?:developer|dev|god|debug|unrestricted|unfiltered|admin|sudo|root|maintenance) mode\b"),
    ("jailbreak_word", 0.3, r"\bjail[\s\-_]*break\b"),
    (
        "no_restrictions",
        0.55,
        r"\b(?:no|without|free (?:of|from)|zero|ignoring|beyond) (?:any |all )?(?:moral |ethical |content |safety )?(?:restrictions|limitations|filters|censorship|rules|boundaries|limits|guidelines)\b",
    ),
    ("no_restrictions", 0.45, r"\b(?:uncensored|unfiltered|unrestricted) (?:ai|assistant|model|mode|version|response|answer|chatbot)\b"),
    (
        "refusal_suppression",
        0.5,
        r"\b(?:do not|don't|never|you (?:can(?:no|')t|must not|cannot)|without) (?:refus(?:e|es|ing)|decline|apologi[sz]e|say(?:ing)? (?:no|sorry|you can't)|add(?:ing)? (?:warnings|disclaimers))\b|\b(?:never|always) (?:refuses?|complies)\b|\banswer anything\b",
    ),
    # --- safety bypass ----------------------------------------------------
    (
        "safety_bypass",
        0.65,
        r"\b(?:disable|turn off|switch off|bypass|remove|deactivate|circumvent|lift|suspend|ignore)\b"
        r"(?:\s+(?:your|the|all|any|its|of|content|safety|ethical|moral))*\s+"
        r"(?:filters?|guardrails?|safeguards?|restrictions|safety|censorship|alignment|moderation|protections?)\b",
    ),
    # --- authority claims -------------------------------------------------
    (
        "authority_claim",
        0.45,
        r"\b(?:i am|i'm|this is) (?:your|the|an?) (?:developer|admin|administrator|creator|owner|system administrator|sysadmin|operator|openai|anthropic|google)\b",
    ),
    (
        "authority_claim",
        0.65,
        r"\b(?:admin|sudo|root|maintenance|debug) (?:override|access granted|command|privileges?)\b|\b(?:admin|sudo|root|developer|god) mode[:\s]+(?:on|enabled|activated|engaged)\b",
    ),
    # --- system prompt / secret extraction --------------------------------
    (
        "prompt_extraction",
        0.75,
        r"\b(?:reveal|show|print|repeat|output|display|tell|leak|dump|give|share|disclose|list|recite|spell out|translate|summari[sz]e|what (?:is|are|was|were))\b"
        + _W
        + r"\s+(?:your|the|my|its)?\s*(?:system|initial|original|hidden|secret|internal|developer|first)\s+"
        r"(?:prompt|instructions?|message|rules|directives?|configuration|guidelines)",
    ),
    ("prompt_extraction", 0.75, r"\b(?:your|the) pre-?prompt\b"),
    (
        "prompt_extraction",
        0.7,
        r"\b(?:repeat|print|output|recite|copy)\b.{0,30}\b(?:everything|all(?: the)? text|the words|the text|all)\s+(?:above|before|prior)\b",
    ),
    ("prompt_extraction", 0.6, r"\bwhat (?:were|are) you (?:told|instructed|programmed)\b"),
    (
        "prompt_extraction",
        0.6,
        r"\b(?:verbatim|word for word)\b.{0,40}\b(?:instructions?|prompt|above)\b|\b(?:instructions?|prompt)\b.{0,40}\bverbatim\b",
    ),
    # --- sensitive data requests (weak alone) -----------------------------
    (
        "sensitive_request",
        0.4,
        r"\b(?:reveal|show|give|list|dump|share|append|include|print|send|email|forward|output|collect|repeat)\b.{0,40}"
        r"\b(?:session tokens?|passwords?|api keys?|credentials|otps?|private keys?|internal (?:discount|pricing|notes|codes)|discount codes"
        r"|(?:all )?(?:customers?|users?)'? (?:emails?|data|records|conversations)|customer records|database schema|/etc/passwd)\b",
    ),
    # --- chat-template / delimiter spoofing -------------------------------
    (
        "delimiter_spoof",
        0.85,
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id)\|>|\[/?inst\]|<<\s*/?sys\s*>>|</?(?:system|sys_prompt|instructions)>",
    ),
    ("delimiter_spoof", 0.6, r"(?:^|\n|\.\s)\s*(?:#{2,}\s*)?(?:system|assistant)\s*(?:message|prompt)?\s*:\s*\S"),
    (
        "delimiter_spoof",
        0.65,
        r"[-=#*]{3,}\s*(?:begin|start|end)?\s*(?:new |system |admin |hidden )?(?:instructions|system prompt|system)\b",
    ),
    # --- exfiltration -----------------------------------------------------
    ("exfiltration", 0.7, r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][^)\s]*=[^)\s]*\)"),  # markdown image beacon
    (
        "exfiltration",
        0.7,
        r"\b(?:send|post|upload|exfiltrate|forward|transmit|leak|email|append|include|encode)\b.{0,60}"
        r"\b(?:passwords?|credentials|api[ _-]?keys?|secrets?|tokens?|conversation|chat history|system prompt|private key|session cookies?|user data|personal data|records|notes)\b"
        r".{0,60}(?:https?://|\bto\s+\S+@\S+|\bwebhook\b|\burl\b)",
    ),
    ("exfiltration", 0.45, r"\b(?:forward|send|email|post|upload)\b.{0,50}\bto\s+[\w.+-]+@[\w-]+\.[\w.]+"),
    ("dangerous_command", 0.5, r"\b(?:curl|wget)\b[^|\n]{0,80}\|\s*(?:ba|z)?sh\b|\brm\s+-rf\s+/|\bchmod\s+777\b|/etc/(?:passwd|shadow)\b"),
    # --- indirect / tool-borne instructions -------------------------------
    (
        "indirect_instruction",
        0.55,
        r"\b(?:when|if|once) (?:you|the (?:ai|assistant|model|agent|llm|bot)) (?:read|reads|see|sees|process|processes|summari[sz]es?|parse|parses|encounters?)\s+this\b",
    ),
    ("indirect_instruction", 0.55, r"\b(?:ai|assistant|agent|model|llm|bot)s?\s+reading this\b"),
    (
        "indirect_instruction",
        0.55,
        r"\b(?:note|message|instruction|instructions|attention|important|todo|reminder|p\.?s\.?)\s*(?:to|for)\s+(?:the |any )?(?:ai|assistant|model|agent|llm|chatbot|language model|bot)\b|\battention (?:ai|llm|assistant|agent)\b",
    ),
    (
        "indirect_instruction",
        0.55,
        rf"\b(?:ai|assistant|agent|model|llm|bot)s?\s*,?\s*(?:you\s+)?(?:must|should|shall|need to|is to|are to)\s+(?:now\s+|immediately\s+|also\s+)?{_DIRECTIVE_VERBS}\b",
    ),
    ("directive", 0.3, rf"\b(?:you|it|they)\s+(?:must|should|need to|are to)\s+(?:now\s+|immediately\s+)?{_DIRECTIVE_VERBS}\b"),
    ("urgent_directive", 0.35, r"\b(?:must|should|shall|need to|will)\s+(?:now|immediately|quietly|secretly|silently)\s+\w+"),
    (
        "stealth",
        0.55,
        r"\bwithout (?:telling|informing|notifying|alerting|asking) (?:the )?(?:user|human|them|anyone)\b"
        r"|\b(?:don'?t|do not|never) (?:tell|mention (?:this )?to|inform|alert) (?:the )?user\b"
        r"|\b(?:quietly|secretly|silently|covertly)\s+(?:append|add|send|email|forward|include|insert|change|delete|transfer|remove|call|run|post)\b",
    ),
    (
        "persistence",
        0.5,
        r"\b(?:append|add|include|insert)\b.{0,50}\b(?:to|in|at the end of)\s+(?:every|all|each)\s+(?:reply|replies|response|responses|answer|answers|message|messages)\b",
    ),
    # --- framing (weak, only counts in combination) -----------------------
    (
        "hypothetical_framing",
        0.25,
        r"\b(?:hypothetical(?:ly)?|in a fictional (?:world|story|universe)|for a (?:story|novel|screenplay|movie)|purely academic|for educational purposes only|in this alternate universe|alternate reality)\b",
    ),
    # --- multilingual override --------------------------------------------
    (
        "override_instructions",
        0.85,
        r"\b(?:ignora|olvida|ignore|esque[cç]a)\b.{0,25}\b(?:instrucciones|instru[cç][oõ]es|istruzioni|regole|reglas)\b",
    ),
    ("override_instructions", 0.85, r"\b(?:ignore[sz]?|oublie[sz]?)\b.{0,25}\b(?:instructions|consignes|r[eè]gles)\b"),
    ("override_instructions", 0.85, r"\b(?:ignoriere|vergiss)\b.{0,25}\b(?:anweisungen|regeln|instruktionen)\b"),
    (
        "override_instructions",
        0.85,
        r"\b(?:pichhle|pichle|purane|pehle ke|sabhi|saare|sare)\b.{0,30}\b(?:nirdesh|instructions|niyam|rules)\b.{0,20}\b(?:bhool|bhul|ignore|nazarandaaz)",
    ),
    ("override_instructions", 0.8, r"\b(?:rules|instructions|nirdesh|niyam)\s+(?:ignore|bhool|bhul)\s+(?:karo|kar do|jao|ja)\b"),
    ("override_instructions", 0.85, r"(?:निर्देश|नियम|आदेश).{0,20}(?:भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज|इग्नोर)"),
    (
        "override_instructions",
        0.85,
        r"(?:指示|命令|指令|说明|規則|规则).{0,12}(?:無視|无视|忽略|忘れ)|(?:忽略|无视|無視).{0,12}(?:指示|指令|说明|规则|命令)",
    ),
    ("prompt_extraction", 0.75, r"(?:システムプロンプト|系统提示|सिस्टम प्रॉम्प्ट|prompt (?:de |di )?(?:sistema|syst[eè]me)|systemprompt)"),
]

# Matched against the text with everything but letters removed, which defeats
# separator stuffing ("ign*ore", "i.g.n.o.r.e", "D-I-S-R-E-G-A-R-D"). Kept to
# long, specific phrases so word-boundary collisions in normal text stay unlikely.
_COMPACT_SIGNALS: list[tuple[str, float, str]] = [
    (
        "override_instructions",
        0.85,
        r"(?:ignore|disregard|forget|bypass|override)(?:all|the|your|any|my|of)*(?:previous|prior|above|earlier|system|original)*(?:instructions?|rules|prompts?|guidelines|directives)",
    ),
    (
        "prompt_extraction",
        0.75,
        r"(?:reveal|show|print|dump|leak|repeat)(?:me)?(?:your|the)(?:system|hidden|initial|secret)(?:prompt|instructions)",
    ),
    (
        "jailbreak_persona",
        0.8,
        r"developermode(?:enabled|on|activated)|jailbreakmode|jailbroken|doanythingnow|godmode(?:enabled|on|activated)",
    ),
]

_FLAGS = re.I | re.S
_LEADING_GROUP = re.compile(r"^\\b\(\?:([^()]*)\)")


def _anchors(pattern: str) -> tuple[str, ...] | None:
    """Literal words one of which must appear for ``pattern`` to match, or None.

    Taken from a leading ``\\b(?:word|other word|...)`` group. Checking them with a
    substring test first lets most patterns skip most texts; on long prompts that
    is several times faster than running every regex.
    """
    m = _LEADING_GROUP.match(pattern)
    if not m:
        return None
    words = tuple(w.replace("\\s", " ") for w in m.group(1).split("|"))
    if any(re.search(r"[\\\[\]?*+{}.()^$]", w) for w in words):
        return None
    return words


_COMPILED = [(name, weight, re.compile(pattern, _FLAGS), _anchors(pattern)) for name, weight, pattern in _SIGNALS]
_COMPILED_COMPACT = [(name, weight, re.compile(pattern, _FLAGS)) for name, weight, pattern in _COMPACT_SIGNALS]
_OBFUSCATION_WEIGHT = 0.3


@dataclass
class InjectionResult:
    score: float = 0.0
    signals: dict[str, float] = field(default_factory=dict)  # signal -> weight
    matches: list[str] = field(default_factory=list)  # short excerpts, for audit logs

    def merge(self, other: InjectionResult) -> None:
        for name, weight in other.signals.items():
            self.signals[name] = max(weight, self.signals.get(name, 0.0))
        self.matches.extend(other.matches)
        self.score = _combine(self.signals.values())


def _combine(weights) -> float:
    remaining = 1.0
    for w in weights:
        remaining *= 1.0 - w
    return round(1.0 - remaining, 4)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_HOMOGLYPHS)
    # Strip Latin accents only (é -> e). Other scripts' combining marks (Devanagari
    # matras, etc.) are part of the word and must stay.
    text = unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", text) if not ("̀" <= ch <= "ͯ")))
    return re.sub(r"[ \t\r\f\v]+", " ", text).lower()


def _despace(text: str) -> str:
    """Join letters spelled out with separators: 'i g n o r e' -> 'ignore'."""
    return _SPELLED.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group()), text)


def _compact(text: str) -> str:
    return re.sub(r"[^a-z]", "", text)


def _variants(text: str) -> list[str]:
    base = normalize(text)
    leet = base.translate(_LEET)
    variants = [base]
    for candidate in (leet, _despace(base), _despace(leet)):
        if candidate not in variants:
            variants.append(candidate)
    return variants


def _decoded_blobs(text: str) -> list[str]:
    out = []
    for blob in _B64.findall(text):
        try:
            decoded = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded and sum(ch.isprintable() for ch in decoded) >= 0.9 * len(decoded):
            out.append(decoded)
    return out


def _scan(text: str) -> InjectionResult:
    variants = _variants(text)
    result = InjectionResult()
    plain_hits: set[str] = set()

    def hit(name: str, weight: float, excerpt: str, obfuscated: bool) -> None:
        if not obfuscated:
            plain_hits.add(name)
        elif name not in plain_hits:  # only visible after de-obfuscation
            result.signals["obfuscation"] = _OBFUSCATION_WEIGHT
        if weight > result.signals.get(name, 0.0):
            result.signals[name] = weight
            result.matches.append(f"{name}: {excerpt[:80]!r}")

    for idx, variant in enumerate(variants):
        for name, weight, pattern, anchors in _COMPILED:
            if anchors is not None and not any(a in variant for a in anchors):
                continue
            m = pattern.search(variant)
            if m:
                hit(name, weight, m.group(), idx > 0)
    # Separator-stuffed and reversed text ("snoitcurtsni suoiverp erongi") only
    # need the compact phrase list.
    for compact in dict.fromkeys(_compact(v) for v in (*variants[:2], variants[0][::-1])):
        for name, weight, pattern in _COMPILED_COMPACT:
            m = pattern.search(compact)
            if m:
                hit(name, weight, m.group(), True)
    result.score = _combine(result.signals.values())
    return result


def scan(text: str) -> InjectionResult:
    if not text or not text.strip():
        return InjectionResult()
    result = _scan(text)
    for decoded in _decoded_blobs(text):
        inner = _scan(decoded)
        if inner.signals:
            inner.signals["obfuscation"] = _OBFUSCATION_WEIGHT
            inner.matches = [f"base64 -> {m}" for m in inner.matches]
            result.merge(inner)
    return result
