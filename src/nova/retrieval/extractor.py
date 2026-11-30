"""
Memory extractor for extracting personal facts, preferences, and identity from user messages.
"""

import re
from typing import Sequence


STOP_WORDS = frozenset({
    "a", "an", "the", "not", "just", "here", "doing", "working", "studying",
    "trying", "fine", "good", "great", "bad", "sick", "tired", "hungry", "sleepy",
    "ok", "okay", "ready", "happy", "sure", "sorry", "learning", "interested",
    "building", "back", "new", "looking", "going", "speaking", "talking", "asking",
    "saying", "wondering", "thinking", "busy", "free", "late", "early", "home",
    "away", "leaving", "arriving", "still", "always", "never", "really", "very"
})

NON_NAME_WORDS = frozenset({
    "hi", "hello", "hey", "test", "testing", "yes", "no", "yeah", "yep", "nope",
    "bye", "goodbye", "thanks", "thank", "help", "nova", "stop", "cancel", "what",
    "why", "how", "when", "who", "where", "please", "sure", "ok", "okay"
})


def has_explicit_memory_request(text: str) -> bool:
    """Check whether the user message contains an explicit request to remember or save information."""
    if not isinstance(text, str) or not text.strip():
        return False
    # If the message is a question inquiring about memory or recall, it is not an intake directive
    if re.search(r"^(?:what|who|which|did\s+i|do\s+you|can\s+you|could\s+you|tell\s+me)\b", text.strip(), re.IGNORECASE):
        return False
    # Also check if it's asking to recall "everything ... remember"
    if re.search(r"\b(?:everything|all)\s+(?:that\s+)?(?:you\s+)?(?:remember|know)\b", text.strip(), re.IGNORECASE):
        return False
    return bool(
        re.search(
            r"\b(?:remember\b|remind\s+me\b|don't\s+forget\b|do\s+not\s+forget\b|keep\s+this\s+in\s+(?:your\s+)?memory\b)",
            text,
            re.IGNORECASE,
        )
    )


def extract_memories_from_text(text: str) -> list[tuple[str, str, int]]:
    """
    Extract personal facts about the user from natural language input.
    
    Returns a list of tuples: (category, memory_content, importance)
    where category is one of: preference, project, goal, tech_stack, general.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned = text.strip()
    memories: list[tuple[str, str, int]] = []

    # 1. User Name / Identity
    name_patterns = [
        r"\b(?:my name is|call me|you can call me)\s+([A-Za-z]+)",
        r"\b(?:it's|it is|this is)\s+([A-Za-z]+)(?:\s*[,.]|\s*$)",
        r"\b(?:i am|i'm|\bim\b)\s+([A-Za-z]+)(?:\s*[,.]|\s+and|\s+i\s+study|\s+studying|\s*$)",
        r"^(?:[A-Za-z\s]+name is\s+)?([A-Za-z]{2,25})\s*[.!?]?$",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, cleaned, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if (
                candidate.lower() not in STOP_WORDS
                and candidate.lower() not in NON_NAME_WORDS
                and len(candidate) > 1
            ):
                # Recognize canonical spelling variants for Thillai / Tilay
                if candidate.lower() in ("tilay", "thillai"):
                    display_name = "Thillai (Tilay)"
                else:
                    display_name = candidate.capitalize()
                memories.append(("general", f"User's name is {display_name}.", 5))
                break

    # 2. Studies / Education
    study_match = re.search(
        r"\b(?:study|studying|pursuing|student of)\s+([A-Za-z0-9\s.]+?)(?:\s*[,;!?]|\s+and|\s*$)",
        cleaned,
        re.IGNORECASE,
    )
    if study_match:
        degree = study_match.group(1).strip(" .,")
        if degree and degree.lower() not in STOP_WORDS:
            # Handle phonetic / STT variance between BTEC and B.Tech
            if degree.lower() in ("btec", "btech", "b.tech", "b tech"):
                degree = "B.Tech (BTEC)"
            memories.append(("general", f"User is studying {degree}.", 4))

    # 3. Profession / Role
    role_match = re.search(
        r"\b(?:i work as an?|i am an?|i'm an?)\s+(developer|engineer|designer|researcher|student|architect|scientist|programmer|coder|manager|founder|consultant)",
        cleaned,
        re.IGNORECASE,
    )
    if role_match:
        role = role_match.group(1).strip(" .,")
        memories.append(("general", f"User works as a {role}.", 4))

    # 4. User Preferences
    pref_patterns = [
        r"\b(?:my\s+(?:favourite|favorite)\s+(\w+)\s+(?:is|are))\s+([^.,;!?]+)",
        r"\b(?:(?:remember\s+(?:that\s+)?)?(?:i\s+(?:prefer|like|love)|my\s+preference\s+is))\s+([^.,;!?]+)",
    ]
    for p_pat in pref_patterns:
        pref_match = re.search(p_pat, cleaned, re.IGNORECASE)
        if pref_match:
            if len(pref_match.groups()) == 2:
                cat_noun = pref_match.group(1).strip(" .,")
                pref_item = pref_match.group(2).strip(" .,")
                if pref_item and pref_item.lower() not in STOP_WORDS:
                    memories.append(("preference", f"User's favourite {cat_noun} is {pref_item}.", 4))
                    break
            else:
                pref = pref_match.group(1).strip(" .,")
                if pref and len(pref) > 2 and pref.lower() not in STOP_WORDS:
                    memories.append(("preference", f"User prefers {pref}.", 4))
                    break

    # 5. Projects & Current Work
    proj_match = re.search(
        r"\b(?:i am (?:currently\s+)?(?:working on|building)|i'm (?:currently\s+)?(?:working on|building)|developing|my project is(?:\s+called)?)\s+([^.,;!?]+)",
        cleaned,
        re.IGNORECASE,
    )
    if proj_match:
        proj = proj_match.group(1).strip(" .,")
        proj = re.sub(r"(?:[.\s]+remember\s+this(?:\s+project)?)[.\s]*$", "", proj, flags=re.IGNORECASE).strip(" .,")
        if proj and len(proj) > 2 and proj.lower() not in STOP_WORDS:
            memories.append(("project", f"User is developing {proj}.", 4))

    # 6. User Reminders / Commitments / Tasks
    # e.g., "Remember I need to text RAM for both the project."
    #       "Remember this for the future conversation. I need to text my friend Ram about Nova project next time we talk."
    #       "Don't forget that I have to contact Ram."
    timing_match = re.search(
        r"\b(?:the\s+)?next time we (?:speak|talk|chat)\b",
        cleaned,
        re.IGNORECASE,
    )
    timing_desc = "the next time we speak" if timing_match else None

    # Multi-sentence directive: "Remember this for... I need to text Ram" or "Keep this in memory: Call Ram"
    multi_match = re.search(
        r"\b(?:remember\s+this(?:\s+for\s+[^.!?:;]+)?|keep\s+this\s+in\s+(?:your\s+)?memory)[.!?:;,\s]+(?:i\s+(?:need|have)\s+to\s+)?([^.!?]+)",
        cleaned,
        re.IGNORECASE,
    )
    action_part = None
    if multi_match:
        action_part = multi_match.group(1).strip(" .,")
    else:
        direct_patterns = [
            r"\b(?:please\s+)?(?:remember\s+(?:me\s+)?to|remind\s+me\s+to|remind\s+me\s+about|remember\s+(?:that\s+)?(?:i\s+(?:need|have)\s+to)?|don't\s+forget\s+(?:that\s+)?(?:i\s+(?:need|have)\s+to|to)?|do\s+not\s+forget\s+(?:that\s+)?(?:i\s+(?:need|have)\s+to|to)?)\s+([^.!?]+)",
        ]
        for pat in direct_patterns:
            m = re.search(pat, cleaned, re.IGNORECASE)
            if m:
                action_part = m.group(1).strip(" .,")
                break

    if action_part:
        # Filter false positives where the user said "remember this project" or "remember this preference"
        if not action_part.lower().startswith(("project", "this project", "my project", "preference", "this preference", "my preference")):
            # Strip trailing timing if already in action_part
            action_part = re.sub(
                r"(?:[,\s]+(?:the\s+)?next time we (?:speak|talk|chat))[.\s]*$",
                "",
                action_part,
                flags=re.IGNORECASE,
            ).strip(" .,")

            # Strip leading filler like "that i need to" or "i need to"
            action_part = re.sub(
                r"^(?:that\s+)?(?:i\s+(?:need|have)\s+to\s+)",
                "",
                action_part,
                flags=re.IGNORECASE,
            ).strip(" .,")

            if action_part and len(action_part) >= 3:
                action_clean = action_part[0].upper() + action_part[1:]
                if timing_desc:
                    content = f"User reminder: {action_clean} {timing_desc}."
                else:
                    content = f"User reminder: {action_clean}."
                memories.append(("goal", content, 5))

    return memories


# ---------------------------------------------------------------------------
# Query intent classification (Phase 5)
# ---------------------------------------------------------------------------

# Intent constants
INTENT_BROAD_PERSONAL_RECALL = "broad_personal_recall"
INTENT_CATEGORY_RECALL = "category_recall"
INTENT_SPECIFIC_MEMORY_RECALL = "specific_memory_recall"
INTENT_MEMORY_CREATION = "memory_creation"
INTENT_ORDINARY_CONVERSATION = "ordinary_conversation"

# Category mapping for category_recall detection
_CATEGORY_MAP = {
    "preference":  ("preference",),
    "preferences": ("preference",),
    "interest":    ("general",),
    "interests":   ("general",),
    "hobby":       ("general",),
    "hobbies":     ("general",),
    "technology":  ("tech_stack",),
    "technologies":("tech_stack",),
    "tech":        ("tech_stack",),
    "tech_stack":  ("tech_stack",),
    "stack":       ("tech_stack",),
    "tools":       ("tech_stack",),
    "libraries":   ("tech_stack",),
    "framework":   ("tech_stack",),
    "frameworks":  ("tech_stack",),
    "goal":        ("goal",),
    "goals":       ("goal",),
    "reminder":    ("goal",),
    "reminders":   ("goal",),
    "task":        ("goal",),
    "tasks":       ("goal",),
}


# --- Broad personal recall patterns ---
# These match natural queries asking for a comprehensive summary of what NOVA
# knows about the user.  Patterns tolerate trailing phrases like "and the
# reminders" and speech-transcription fragments like "everything that you know
# about me".

_BROAD_PATTERNS = [
    # "(tell|show|give) me everything/all [that] [you] [know|remember] about me [...]"
    re.compile(
        r"\b(?:tell|show|give)\s+me\s+(?:everything|all)"
        r"(?:\s+(?:that\s+)?(?:you\s+)?(?:know|remember|have|recall))?"
        r"\s+about\s+me\b",
        re.IGNORECASE,
    ),
    # "everything [that] you know/remember about me [...]"  — no leading verb
    re.compile(
        r"\beverything(?:\s+that)?\s+(?:you\s+)?(?:know|remember|recall|have)\s+about\s+me\b",
        re.IGNORECASE,
    ),
    # "what do you / can you  know|remember|recall  about me"
    re.compile(
        r"\bwhat\s+(?:do\s+you|can\s+you)\s+(?:remember|know|recall|tell\s+me)\s+about\s+me\b",
        re.IGNORECASE,
    ),
    # "what do you know about me"
    re.compile(r"\bwhat\s+do\s+you\s+know\s+about\s+me\b", re.IGNORECASE),
    # "what do you remember about me"
    re.compile(r"\bwhat\s+do\s+you\s+remember\s+about\s+me\b", re.IGNORECASE),
    # "summarize my / everything / what you know"
    re.compile(r"\bsummariz(?:e|ing)\s+(?:my|what\s+you\s+know|everything)\b", re.IGNORECASE),
    # "my profile / personal info / stored info"
    re.compile(
        r"\bmy\s+(?:profile|personal\s+info(?:rmation)?|stored\s+(?:info(?:rmation)?|memories|data))\b",
        re.IGNORECASE,
    ),
    # "tell me about myself"
    re.compile(r"\btell\s+me\s+about\s+myself\b", re.IGNORECASE),
    # "what have you stored about me" / "what do you have on me"
    re.compile(r"\bwhat\s+(?:have\s+you\s+stored|do\s+you\s+have)\s+(?:on|about)\s+me\b", re.IGNORECASE),
    # "all you know about me" / "all you remember about me"
    re.compile(r"\ball\s+(?:that\s+)?you\s+(?:know|remember|recall)\s+about\s+me\b", re.IGNORECASE),
]


# --- Category recall patterns ---
_CATEGORY_PATTERNS = [
    # "what are my preferences / interests / technologies"
    re.compile(
        r"\bwhat\s+(?:are|is)\s+my\s+(\w+)\b",
        re.IGNORECASE,
    ),
    # "what technologies am I using"
    re.compile(
        r"\bwhat\s+(\w+)\s+(?:am\s+i|do\s+i)\s+(?:using|building\s+with|working\s+with)\b",
        re.IGNORECASE,
    ),
    # "tell me about my preferences / tech stack"
    re.compile(
        r"\btell\s+me\s+about\s+my\s+(\w+)\b",
        re.IGNORECASE,
    ),
]


def classify_query_intent(text: str) -> tuple[str, str | None, str]:
    """Classify a user query into a memory-retrieval intent.

    Returns:
        (intent, category_or_none, reason)

        *intent* is one of the INTENT_* constants.
        *category_or_none* is set only for ``category_recall`` — the SQLite
        ``user_memories.category`` value to filter on.
        *reason* is a short human-readable explanation of why this intent was
        selected (useful for diagnostics).
    """
    if not isinstance(text, str) or not text.strip():
        return INTENT_ORDINARY_CONVERSATION, None, "empty input"

    cleaned = text.strip()

    # 1. Check for memory-creation intent first (has_explicit_memory_request).
    #    Only if the message is an *intake directive* — not a recall question.
    if has_explicit_memory_request(cleaned):
        return INTENT_MEMORY_CREATION, None, "explicit memory-save directive detected"

    # 2. Check broad personal recall.
    for pat in _BROAD_PATTERNS:
        m = pat.search(cleaned)
        if m:
            return INTENT_BROAD_PERSONAL_RECALL, None, f"matched broad pattern: {pat.pattern[:60]}"

    # 3. Check category recall.
    for pat in _CATEGORY_PATTERNS:
        m = pat.search(cleaned)
        if m:
            keyword = m.group(1).lower()
            cats = _CATEGORY_MAP.get(keyword)
            if cats:
                return INTENT_CATEGORY_RECALL, cats[0], f"category keyword '{keyword}' → {cats[0]}"

    # 4. Check for specific memory recall signals — the user is asking about
    #    something they told NOVA before, but not requesting *everything*.
    _specific_signals = [
        r"\bwhat\s+(?:reminder|task|goal)\s+did\s+i\b",
        r"\bwhat\s+did\s+i\s+(?:ask|tell)\s+you\s+to\s+remember\b",
        r"\bdo\s+you\s+remember\s+(?:my|what|when|where)\b",
        r"\bwhat\s+(?:is|was)\s+my\s+name\b",
        r"\brecall\s+(?:my|the)\b",
    ]
    for p in _specific_signals:
        if re.search(p, cleaned, re.IGNORECASE):
            return INTENT_SPECIFIC_MEMORY_RECALL, None, f"matched specific-recall signal: {p[:50]}"

    # 5. Default: ordinary conversation.
    return INTENT_ORDINARY_CONVERSATION, None, "no memory-related pattern detected"


# Backward-compatible wrapper used by older code / tests
def is_broad_personal_memory_query(text: str) -> bool:
    """Return True if *text* is classified as broad_personal_recall."""
    intent, _, _ = classify_query_intent(text)
    return intent == INTENT_BROAD_PERSONAL_RECALL
