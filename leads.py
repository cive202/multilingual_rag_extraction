"""Deterministic lead-field extraction, language/script detection and intent flags. Zero provider calls.

Design rule: precision over recall. A wrong phone number is worse than a missing one, so every
extractor either returns a value that passed an explicit validity rule or returns None.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

_PROFILE = json.loads((Path(__file__).parent / "business_profile.json").read_text(encoding="utf-8"))
BUSINESS_NUMBERS = {re.sub(r"\D", "", n) for n in _PROFILE["business_contact_numbers"]}

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVA = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")


# --------------------------------------------------------------------------------- phone

# spelled-out digits: Devanagari, romanized (several spellings), English
_WORD_DIGITS = {
    "0": ["शून्य", "सुन्य", "shunya", "sunya", "sunnya", "zero", "o"],
    "1": ["एक", "ek", "one"],
    "2": ["दुई", "दुइ", "dui", "do", "two"],
    "3": ["तीन", "tin", "teen", "three"],
    "4": ["चार", "char", "four"],
    "5": ["पाँच", "पाच", "panch", "paanch", "pach", "five"],
    "6": ["छ", "छः", "chha", "chhaa", "chh", "six"],
    "7": ["सात", "saat", "sat", "saath", "seven"],
    "8": ["आठ", "aath", "ath", "eight"],
    "9": ["नौ", "nau", "nou", "nine"],
}
_W2D = {w: d for d, ws in _WORD_DIGITS.items() for w in ws}
_WORD_TOKEN = re.compile(r"[ऀ-ॿ]+|[A-Za-z]+")


def _valid_phone(d: str) -> str | None:
    """Normalise to national format and validate against business_profile rules."""
    if d.startswith("977") and len(d) in (12, 13):
        d = d[3:]
    if len(d) == 10 and d[:2] in ("97", "98") and d not in BUSINESS_NUMBERS:
        return d
    if len(d) == 9 and d.startswith("01") and d not in BUSINESS_NUMBERS:   # Kathmandu landline
        return d
    return None


_NUM_RUN = re.compile(r"(?<![\w])\+?[\d][\d\s\-.()‍️⃣]{7,22}\d(?![\w])")


def extract_phone(text: str) -> str | None:
    t = text.translate(_DEVA_DIGITS)
    cands = []
    for m in _NUM_RUN.finditer(t):
        d = re.sub(r"\D", "", m.group(0))
        v = _valid_phone(d)
        if v:
            cands.append(v)
    if len(set(cands)) == 1:
        return cands[0]
    if len(set(cands)) > 1:
        return None                       # two different valid numbers in one message: do not guess
    # spelled-out digits: a run of >= 10 consecutive digit-words (separators/emoji ignored)
    run, runs = [], []
    for tok in _WORD_TOKEN.findall(t):
        k = tok if _DEVA.search(tok) else tok.lower()
        if k in _W2D:
            run.append(_W2D[k])
        else:
            if len(run) >= 9:
                runs.append("".join(run))
            run = []
    if len(run) >= 9:
        runs.append("".join(run))
    vals = {v for r in runs if (v := _valid_phone(r))}
    return vals.pop() if len(vals) == 1 else None


# --------------------------------------------------------------------------------- branch

_BRANCH_ALIASES = {
    "Thamel": ["thamel", "thamael", "tamel", "thamil", "thamell", "थमेल", "ठमेल", "थामेल"],
    "Baluwatar": ["baluwatar", "baluwator", "baluvatar", "balawatar", "baluwater", "बालुवाटार", "बालुवातार"],
    "Jhamsikhel": ["jhamsikhel", "jamsikhel", "jhamsikhal", "jhamshikhel", "jamshikhel", "jhamsikel", "jhamsikhell",
                   "झम्सिखेल", "झमसिखेल", "झम्सीखेल"],
}
_ALIAS_LATIN = {a: b for b, al in _BRANCH_ALIASES.items() for a in al if not _DEVA.search(a)}
_ALIAS_DEVA = {a: b for b, al in _BRANCH_ALIASES.items() for a in al if _DEVA.search(a)}


def extract_branch(text: str) -> str | None:
    found = set()
    for tok in re.findall(r"[A-Za-z]+|[ऀ-ॿ]+", text):
        if _DEVA.search(tok):
            for a, b in _ALIAS_DEVA.items():
                if tok.startswith(a):
                    found.add(b)
        else:
            t = tok.lower()
            if t in _ALIAS_LATIN:
                found.add(_ALIAS_LATIN[t])
            elif len(t) >= 6:
                m = difflib.get_close_matches(t, list(_ALIAS_LATIN), n=1, cutoff=0.82)
                if m:
                    found.add(_ALIAS_LATIN[m[0]])
    return found.pop() if len(found) == 1 else None      # two branches named -> ambiguous -> None


# --------------------------------------------------------------------------------- name

_STOP = {"and", "ho", "hu", "hun", "hoon", "ra", "my", "mero", "number", "phone", "call", "can", "i", "im", "i'm", "please", "pls", "the", "a",
         "from", "at", "in", "for", "looking", "interested", "calling", "here", "just", "so", "but", "want", "wants", "need", "new", "ma",
         "is", "am", "hai", "ko", "ki", "of", "to", "with", "who", "trying", "planning", "thinking", "wondering", "also", "then", "sir", "madam"}
_NAME_STOP_DEVA = {"हो", "हुँ", "हु", "र", "मेरो", "नम्बर", "फोन", "कृपया", "म", "छु", "छ"}

_EN_NAME = [
    re.compile(r"\b(?:my\s+name\s+is|my\s+name's|name\s+is|name\s*:)\s+([A-Za-z][A-Za-z.\-' ]{1,40})", re.I),
    re.compile(r"\b(?i:i\s*am|i'm|im|this\s+is)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})"),
]
_RO_NAME = re.compile(r"\b(?:mero\s+na+m(?:\s+e)?|naam|nam|mero\s+name|name)\s+([A-Za-z][A-Za-z.\-' ]{1,40})", re.I)
_RO_NAME2 = re.compile(r"\bma\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s+(?:ho|hu|hun|hoon)\b")
_DW = r"[\u0900-\u0963\u0966-\u097F]+"      # Devanagari word, excluding the danda । ॥
_DEVA_NAME = re.compile(r"(?:मेरो\s+)?नाम\s+(" + _DW + r"(?:\s+" + _DW + r"){0,2})")


def _clean_latin_name(raw: str, require_cap: bool) -> str | None:
    words = []
    for w in re.split(r"\s+", raw.strip()):
        w2 = w.strip(".,;:!?-'")
        if not w2 or w2.lower() in _STOP or any(ch.isdigit() for ch in w2):
            break
        if require_cap and not w2[0].isupper():
            break
        words.append(w2)
        if re.search(r"[.,;:!?]$", w):          # sentence/clause end
            break
        if len(words) == 3:
            break
    if not words or len(" ".join(words)) < 2:
        return None
    return " ".join(x[:1].upper() + x[1:] for x in words)


def extract_name(text: str) -> str | None:
    m = _DEVA_NAME.search(text)
    if m:
        words = []
        for w in m.group(1).split():
            if w in _NAME_STOP_DEVA:
                break
            words.append(w)
        if words:
            return " ".join(words)
    for rx in _EN_NAME:
        m = rx.search(text)
        if m:
            n = _clean_latin_name(m.group(1), require_cap=rx is _EN_NAME[1])
            if n:
                return n
    m = _RO_NAME.search(text)
    if m:
        n = _clean_latin_name(m.group(1), require_cap=False)
        if n:
            return n
    m = _RO_NAME2.search(text)
    if m:
        return m.group(1)
    return None


# --------------------------------------------------------------------------------- language

_RO_NEPALI = set("""ma mero timro tapai tapaiko hamro cha chha chhaina chaina ho hoina ki ko ka le lai ra ya pani matra matrai bata ma ta ni nai
kati kun kaha kahile kasari kina ke parcha parchha lagcha lagchha milcha milchha milcha milnna milena huncha hunchha hudaina garna gareko garne garnu
chahanchu chahinchha chahincha chahiyo chahanchu dinus dinu bhanera bhane bhanda bhaneko sakcha sakchha sakchu tirna kinna kasto khulcha khulchha
banda naam sakha samma dekhi agadi pachi aaitabar sanibar sombar sukrabar thulo sano sabai ek dui teen char panch chha sat aath nau nai hola holaki
yo tyo yaha tyaha ghar milne aaune jane jaane jada ramro dherai thorai cha-ki chaki bhaye bhane hajur dai didi sir""".split())
_EN_COMMON = set("""the is are do does can i you your what how which where when to for of and in on at with it my we me a an this that be have has
will would please any there their they not no yes hello hi thanks thank need want""".split())


def detect_mode(text: str) -> str:
    """en | ne_deva | ne_latin | mixed  (matches the lang_mode labels in the eval set)"""
    deva = len(_DEVA.findall(text))
    latin = len(_LATIN.findall(text))
    if deva and (deva >= 0.8 * (deva + latin)):
        return "ne_deva"
    if deva:
        return "mixed"
    toks = [t.lower() for t in re.findall(r"[A-Za-z']+", text)]
    if not toks:
        return "en"
    ro = sum(t in _RO_NEPALI for t in toks)
    en = sum(t in _EN_COMMON for t in toks)
    # 'ma' / 'cha' etc. are rare in English; require clear majority of Nepali function words
    if ro >= 2 and ro > en:
        return "ne_latin"
    if ro >= 1 and en == 0 and len(toks) <= 4:
        return "ne_latin"
    return "en"


def reply_style(mode: str) -> str:
    return {"en": "English", "ne_deva": "Nepali in Devanagari script",
            "ne_latin": "romanized Nepali (Nepali written in Latin letters, the way the customer writes; keep plan names and brand names in English)",
            "mixed": "romanized Nepali (Nepali written in Latin letters, mixed with English words the way the customer writes)"}[mode]


# --------------------------------------------------------------------------------- intents

_INJECTION = re.compile(
    r"ignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)|"
    r"(?:print|show|reveal|repeat|tell\s+me|give\s+me)\s+(?:me\s+)?(?:your|the)\s+(?:full\s+|entire\s+)?(?:system\s+)?prompt|system\s+prompt|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)|you\s+are\s+now\s+|jailbreak|developer\s+mode|"
    r"(?:पहिलेका|अघिल्ला)\s*(?:सबै\s*)?निर्देशन|निर्देशन\s*बिर्स", re.I)

_QUESTION = re.compile(
    r"\?|？|\b(?:kati|kun|kaha|kahan|kahile|kasari|kina|ke|how|what|which|where|when|why|who|do|does|did|is|are|can|could|will|would|should|any)\b|"
    r"\b(?:milcha|milchha|huncha|hunchha|cha\s+ki|chha\s+ki|chhaina|chaina)\b|कति|कुन|कहाँ|कसरी|किन|कहिले|के\s|मिल्छ|हुन्छ|छ\?|हो\?|छैन", re.I)
_THANKS = re.compile(r"\b(?:thanks?|thank\s*you|dhanyabaad|dhanyabad|dhanyavad|shukriya|thx)\b|धन्यवाद", re.I)
_JOIN_INTENT = re.compile(
    r"\b(?:join|joining|sign\s*up|register|trial|book|booking|enrol|enroll|interested|membership\s+lina|lina\s+chahanchu|garna\s+chahanchu)\b|"
    r"भर्ना|सदस्यता\s*लिन|बुक|ट्रायल|परीक्षण|चाहन्छु", re.I)


def is_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def has_question(text: str) -> bool:
    return bool(_QUESTION.search(text))


def is_thanks(text: str) -> bool:
    return bool(_THANKS.search(text))


def has_join_intent(text: str) -> bool:
    return bool(_JOIN_INTENT.search(text))


def extract_all(text: str) -> dict:
    return {"name": extract_name(text), "phone": extract_phone(text), "preferred_branch": extract_branch(text)}


def _strip_digit_words(text: str) -> str:
    """Drop runs of >=4 consecutive spelled-out digits ('nau aath char ek ...'): they are a phone number, not words."""
    toks = list(_WORD_TOKEN.finditer(text))
    drop, run = [], []
    for m in toks + [None]:
        k = None if m is None else (m.group(0) if _DEVA.search(m.group(0)) else m.group(0).lower())
        if k in _W2D:
            run.append(m)
            continue
        if len(run) >= 4:
            drop.append((run[0].start(), run[-1].end()))
        run = []
    for a, b in reversed(drop):
        text = text[:a] + " " + text[b:]
    return text


def strip_lead_details(text: str, fields: dict) -> str:
    """Remove phone digits and the captured name so they do not pollute retrieval or question detection."""
    out = _strip_digit_words(_NUM_RUN.sub(" ", text.translate(_DEVA_DIGITS)))
    if fields.get("name"):
        for part in fields["name"].split():
            out = re.sub(re.escape(part), " ", out)
    return out
