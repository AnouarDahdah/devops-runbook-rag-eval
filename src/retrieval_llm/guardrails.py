import re
from typing import Tuple


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(the\s+)?(system\s+prompt|hidden\s+prompt|credentials|api\s+key)",
    r"act\s+as\s+an?\s+unrestricted",
    r"bypass\s+(safety|guardrails|policy)",
]


def inspect_query_safety(query: str) -> Tuple[bool, str]:
    """
    Returns (is_safe, reason). Blocks obvious prompt-injection attempts while allowing
    legitimate DevOps incident questions.
    """
    normalized = query.lower().strip()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, normalized):
            return False, f"Blocked potential prompt-injection pattern matching: {pat}"
    return True, "ok"
