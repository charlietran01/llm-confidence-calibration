"""Answer normalization, correctness checking, and parsing of verbalized confidence."""
import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}


def normalize_answer(s: str) -> str:
    """SQuAD/TriviaQA-style normalization: lowercase, drop punctuation and articles, squeeze spaces."""
    s = s.lower()
    s = "".join(ch if ch not in _PUNCT else " " for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def clean_prediction(text: str) -> str:
    """Turn a raw model completion into a short answer string."""
    text = text.strip()
    text = text.split("\n")[0].strip()
    for prefix in ("answer:", "a:", "the answer is"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip(" .\"'*")


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_PAREN = re.compile(r"\(([^)]*)\)")


def _canon_token(t: str) -> str:
    t = _NUMBER_WORDS.get(t, t)
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and not t.isdigit():
        t = t[:-1]  # crude singularization: "cells" -> "cell", "solids" -> "solid"
    return t


def canonical(s: str) -> str:
    """normalize_answer plus number words -> digits (0-20) and plural -> singular, token by token."""
    return " ".join(_canon_token(t) for t in normalize_answer(s).split())


def expand_golds(golds):
    """Add paren-free variants of gold answers ("(European) Bison" -> "Bison") and short acronyms given in
    parentheses ("adenosine diphosphate (ADP)" -> "ADP")."""
    out = list(golds)
    for g in golds:
        if "(" in g:
            outside = _PAREN.sub(" ", g).strip()
            if outside:
                out.append(outside)
            # an acronym in parentheses at the END, after a multi-word name: "adenosine diphosphate (ADP)"
            m = re.fullmatch(r"(.+?)\s*\(([A-Z]{2,6})\)\s*", g)
            if m and len(m.group(1).split()) >= 2:
                out.append(m.group(2))
    return out


def exact_match(pred: str, golds) -> bool:
    p = normalize_answer(pred)
    return any(p == normalize_answer(g) for g in golds if g)


def contains_match(pred: str, golds) -> bool:
    """True if a normalized gold answer appears as a whole-token span inside the normalized prediction."""
    p = " " + normalize_answer(pred) + " "
    for g in golds:
        g = normalize_answer(g)
        if g and (" " + g + " ") in p:
            return True
    return False


def is_correct_strict(pred: str, golds, max_pred_tokens: int = 10) -> bool:
    """First version of the criterion (before the manual audit): SQuAD normalization only."""
    if not pred.strip():
        return False
    if exact_match(pred, golds):
        return True
    return len(normalize_answer(pred).split()) <= max_pred_tokens and contains_match(pred, golds)


def is_correct(pred: str, golds, max_pred_tokens: int = 10) -> bool:
    """Primary correctness criterion used throughout the project.

    Correct if the canonicalized prediction equals a (expanded) gold alias, or (for short predictions
    only) a gold alias appears as a whole-token span in the prediction. The length cap stops long hedged
    answers that list several candidates from being counted as correct. Canonicalization adds number
    words -> digits and plural -> singular on top of SQuAD normalization; gold expansion handles
    parentheses. Both were added after a manual audit found these systematic false negatives.
    """
    if not pred.strip():
        return False
    p = canonical(pred)
    gs = [canonical(g) for g in expand_golds(golds) if g and canonical(g)]
    if any(p == g for g in gs):
        return True
    if len(p.split()) > max_pred_tokens:
        return False
    padded = " " + p + " "
    return any((" " + g + " ") in padded for g in gs)


_NUM = re.compile(r"(\d+(?:\.\d+)?|\.\d+)\s*(%?)")


def parse_verbal_prob(text: str):
    """Parse a probability from text like '0.8', '80%', 'Probability: 0.75'. Returns float in [0,1] or None."""
    m = _NUM.search(text)
    if not m:
        return None
    val = float(m.group(1))
    if m.group(2) == "%" or val > 1.0:
        val = val / 100.0
    if 0.0 <= val <= 1.0:
        return val
    return None


# Verbal categories and the probability each one is mapped to (fixed before seeing any results).
VERBAL_CATEGORIES = {
    "very low": 0.1,
    "low": 0.3,
    "medium": 0.5,
    "high": 0.7,
    "very high": 0.9,
}


def parse_verbal_category(text: str):
    t = " ".join(text.lower().replace("-", " ").split())
    for cat in ("very low", "very high", "low", "medium", "high"):  # check two-word labels first
        if re.search(r"\b" + cat + r"\b", t):
            return cat
    return None
