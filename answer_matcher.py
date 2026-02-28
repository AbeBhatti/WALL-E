import re

def _normalize_for_match(s: str) -> str:
    s = str(s).strip().lower().replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _is_answer_match(response: str, correct: str) -> bool:
    r = _normalize_for_match(response)
    c = _normalize_for_match(correct)
    if not c:
        return False
    if c in r.split():
        return True
    if c in r:
        return True
    return False
