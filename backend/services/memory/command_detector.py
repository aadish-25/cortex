from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import List


@dataclass
class ExplicitCommandSignal:
    is_explicit: bool
    hinted_ops: List[str] = field(default_factory=list)


_HARDWARE_MEMORY_CONTEXT = re.compile(
    r"\b(?:cpu|ram|gpu|heap|swap|oom|jvm|pod|process|buffer|cache)\b|"
    r"\bmemory\s+(?:usage|leak|limit|allocation|footprint|spike|error|bandwidth)\b",
    re.IGNORECASE,
)

_PERSONAL_PROFILE_CUES = re.compile(
    r"\b(?:remember|forget|preferences?|profile)\b|"
    r"\b(?:call\s+me\s+\S+|note\s+that\s+i\b|keep\s+in\s+mind\b|"
    r"my\s+(?:phone|device|laptop|tech\s*stack|stack)\s+is\b|"
    r"i\s+no\s+longer\s+(?:prefer|use|want|like|work\s+on)\b|"
    r"i(?:'ve|\s+have)?\s+(?:switched|moved)\s+(?:from\s+\S+\s+)?to\s+\S+)\b|"
    r"\b(?:what\s+(?:do|have)\s+you|did\s+you|have\s+you)\s+(?:remember|remembered|saved|stored|noted)\b|"
    r"\b(?:delete|remove|erase|wipe|clear|update|modify|edit|show|list|view|display)\b.*\b(?:personal|profile|saved|preferences?|facts?|about\s+me)\b|"
    r"\b(?:delete|remove|erase|wipe|clear)\s+(?:all|everything|anything|this|that)\s+(?:about|personal)\b",
    re.IGNORECASE,
)

# Fuzzy keyword stems used strictly as a cheap binary topic gate (never to guess operations)
_FUZZY_MEMORY_TARGETS = {
    "m": ("memory", "memories"),
    "r": ("remember", "remembered"),
    "f": ("forget",),
    "p": ("preferences",),
}

# Trivial conversational messages that never need memory lookup or extraction
_TRIVIAL_MESSAGES = {
    "hi", "hello", "hey", "yo", "sup", "ok", "okay", "k", "kk", "cool", "nice",
    "thanks", "thank you", "thx", "ty", "bye", "goodbye", "good morning",
    "good afternoon", "good evening", "good night", "yes", "no", "yep", "nope",
    "sure", "got it", "understood", "great", "awesome",
}

# Broad personalization cues where semantic vector overlap alone might be low
_BROAD_PERSONAL_CUES = re.compile(
    r"\b(?:my\s+background|my\s+experience|previous\s+experience|current\s+projects?|"
    r"continue\s+the\s+project|from\s+last\s+month|same\s+stack\s+as\s+before|"
    r"goals\s+we\s+discussed|suit\s+my|based\s+on\s+(?:what\s+you\s+know|my)|"
    r"for\s+my\s+projects?|for\s+my\s+stack|what\s+stack\s+do\s+i|tailored\s+to\s+me)\b",
    re.IGNORECASE,
)

# Cheap heuristic to skip background memory extraction on pure corporate/factual questions
_PERSONAL_SIGNAL_FOR_EXTRACTION = re.compile(
    r"\b(?:i\b|i'm|i've|i'd|i'll|my\b|mine\b|myself\b|prefer|preference|usually|always|"
    r"like|love|hate|dislike|bullet|diagram|graph|detailed|concise|format|formatting|"
    r"working\s+on|building|learning|preparing\s+for|switched|moved\s+to|using|"
    r"project|goal|career|mentor|office|based\s+in|located\s+in|stack|workflow)\b",
    re.IGNORECASE,
)


def _has_fuzzy_memory_topic_token(text: str) -> bool:
    """Typo-tolerant token similarity check so misspellings like 'mmories'/'memroy' still trigger LLM parsing."""
    for tok in re.findall(r"[a-z]{5,14}", text.lower()):
        targets = _FUZZY_MEMORY_TARGETS.get(tok[0])
        if not targets:
            continue
        if tok[0] == "p" and len(tok) < 8:
            continue
        if any(SequenceMatcher(None, tok, target).ratio() >= 0.72 for target in targets):
            return True
    return False


def detect_explicit_memory_command(message: str) -> ExplicitCommandSignal:
    """
    Lightweight binary topic gate for explicit user-directed memory management.
    Avoids burning an extra LLM call on unrelated enterprise questions while delegating
    100% of operation classification (ADD/RETRIEVE/UPDATE/DELETE/NONE) to the LLM.
    """
    if not message or not message.strip() or is_trivial_message(message):
        return ExplicitCommandSignal(is_explicit=False)

    text = message.strip()
    if _HARDWARE_MEMORY_CONTEXT.search(text) and not re.search(
        r"\b(?:my|your|long[- ]term)\s+mem|\b(?:remember|forget|preferences?)\b",
        text,
        re.IGNORECASE,
    ):
        return ExplicitCommandSignal(is_explicit=False)

    is_explicit = bool(_PERSONAL_PROFILE_CUES.search(text) or _has_fuzzy_memory_topic_token(text))
    return ExplicitCommandSignal(is_explicit=is_explicit, hinted_ops=[])


def is_trivial_message(message: str) -> bool:
    if not message:
        return True
    cleaned = re.sub(r"[!?. ,]+$", "", message.strip().lower())
    if not cleaned:
        return True
    return cleaned in _TRIVIAL_MESSAGES


def has_broad_personal_cue(message: str) -> bool:
    if not message:
        return False
    return bool(_BROAD_PERSONAL_CUES.search(message))


def should_attempt_background_extraction(message: str) -> bool:
    """
    Fast pre-filter before spawning background extraction LLM work.
    Avoids burning LLM calls on greetings, acknowledgments, or pure third-party questions.
    """
    if is_trivial_message(message):
        return False
    text = message.strip()
    if len(text) < 12:
        return False
    # Pure question with no personal/project/preference cue does not contain durable user facts
    if text.endswith("?") and not _PERSONAL_SIGNAL_FOR_EXTRACTION.search(text):
        return False
    return bool(_PERSONAL_SIGNAL_FOR_EXTRACTION.search(text))
