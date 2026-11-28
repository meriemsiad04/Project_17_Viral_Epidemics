"""Multilingual symptom lexicon used for *weak supervision* of the Transformer.

The tweets dataset has no symptom labels. We create noisy ("weak") labels with
this lexicon, then train a Transformer that learns from the *context* around
these words (the trigger words are randomly removed during training), so the
model can detect symptom talk that the lexicon itself misses.

Languages covered: en, es, fr, it, de, pt, ja, zh (+ a few th terms).
"""
from __future__ import annotations

import re

# Word boundaries are used for Latin-script terms; CJK/Thai terms are matched as
# substrings because those scripts do not separate words with spaces.
_LATIN = {
    "fever": [
        r"fever\w*", r"high temperature", r"temperature of \d+", r"fiebre", r"fi[eè]vre",
        r"febbre", r"fieber", r"febre", r"feverish",
    ],
    "respiratory": [
        r"cough\w*", r"tos", r"tosse", r"toux", r"husten",
        r"shortness of breath", r"short of breath", r"difficulty breathing",
        r"breathing (?:difficult\w*|problems?|issues?)", r"trouble breathing", r"can'?t breathe",
        r"dyspn\w*", r"disnea", r"falta de aire", r"dificultad (?:para|al) respirar",
        r"essoufflement", r"difficult[ée]s? respiratoires?", r"difficolt[àa] respirator\w*",
        r"atemnot", r"sore throat", r"throat pain", r"dolor de garganta", r"mal de gorge",
        r"mal di gola", r"halsschmerz\w*", r"runny nose", r"sneez\w*", r"nasal congestion",
    ],
    "pneumonia": [
        r"pneumon\w*", r"neumon\w*", r"polmonit\w*", r"lungenentz[üu]ndung\w*",
        r"respiratory (?:failure|distress)", r"ards", r"ventilator\w*", r"intubat\w*",
    ],
    "general": [
        r"fatigue\w*", r"exhaust(?:ed|ion)", r"tiredness", r"cansancio", r"stanchezza",
        r"m[üu]digkeit", r"headaches?", r"dolor de cabeza", r"mal de t[êe]te", r"mal di testa",
        r"kopfschmerz\w*", r"body aches?", r"muscle (?:pain|aches?)", r"myalgi\w*",
        r"dolor muscular", r"courbatures?", r"dolori muscolari", r"diarrh\w*", r"diarrea",
        r"vomit\w*", r"nausea", r"chills", r"loss of (?:smell|taste)", r"anosmi\w*",
    ],
    "symptom_talk": [
        r"symptoms?", r"symptomatic", r"asymptomatic", r"s[íi]ntomas?", r"sympt[ôo]mes?",
        r"sintom[io]", r"symptome?", r"feel(?:ing)? (?:sick|ill|unwell)", r"got sick",
        r"tested positive", r"self[- ]isolat\w*", r"quarantined at home",
    ],
}

_CJK = {
    "fever": ["発熱", "高熱", "発烧", "发烧", "发热", "ไข้"],
    "respiratory": ["咳", "呼吸困難", "呼吸困难", "喉の痛み", "咽痛", "喉咙痛", "鼻水"],
    "pneumonia": ["肺炎", "ปอดอักเสบ", "人工呼吸器"],
    "general": ["倦怠", "乏力", "頭痛", "头痛", "下痢", "腹泻"],
    "symptom_talk": ["症状", "อาการ"],
}

SYMPTOM_CLASSES = list(_LATIN.keys())

CLASS_LABELS_FR = {
    "fever": "Fièvre",
    "respiratory": "Respiratoire (toux, dyspnée, gorge)",
    "pneumonia": "Pneumonie / forme grave",
    "general": "Symptômes généraux (fatigue, douleurs, digestif)",
    "symptom_talk": "Discussion de symptômes / cas",
}


def _compile(cls: str) -> re.Pattern:
    latin = r"\b(?:" + "|".join(_LATIN[cls]) + r")\b"
    cjk = "|".join(re.escape(w) for w in _CJK[cls])
    return re.compile(f"{latin}|{cjk}", flags=re.IGNORECASE)


PATTERNS = {c: _compile(c) for c in SYMPTOM_CLASSES}
_ANY = re.compile("|".join(p.pattern for p in PATTERNS.values()), flags=re.IGNORECASE)


def weak_labels(text: str) -> list[int]:
    """Return a 0/1 vector (one entry per symptom class) from the lexicon."""
    return [1 if PATTERNS[c].search(text) else 0 for c in SYMPTOM_CLASSES]


def remove_triggers(text: str) -> str:
    """Delete every lexicon match (used for context-only training/evaluation)."""
    return _ANY.sub(" ", text)


def highlight(text: str) -> list[tuple[str, str | None]]:
    """Split text into (fragment, class|None) chunks, for display."""
    spans = []
    for c, p in PATTERNS.items():
        for m in p.finditer(text):
            spans.append((m.start(), m.end(), c))
    spans.sort()
    out, pos = [], 0
    for s, e, c in spans:
        if s < pos:
            continue
        if s > pos:
            out.append((text[pos:s], None))
        out.append((text[s:e], c))
        pos = e
    if pos < len(text):
        out.append((text[pos:], None))
    return out
