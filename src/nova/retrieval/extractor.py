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
        r"\b(?:my name is|call me)\s+([A-Za-z]+)",
        r"\b(?:i am|i'm|\bim\b)\s+([A-Za-z]+)(?:\s*[,.]|\s+and|\s+i\s+study|\s+studying|\s*$)",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, cleaned, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate.lower() not in STOP_WORDS and len(candidate) > 1:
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
        r"\b(?:i am working on|i'm working on|i am building|i'm building|developing|my project is)\s+([^.,;!?]+)",
        cleaned,
        re.IGNORECASE,
    )
    if proj_match:
        proj = proj_match.group(1).strip(" .,")
        if proj and len(proj) > 2 and proj.lower() not in STOP_WORDS:
            memories.append(("project", f"User is developing {proj}.", 4))

    return memories
