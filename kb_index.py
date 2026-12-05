"""Deterministic retrieval: section chunks + a small concept lexicon + IDF scoring. Zero provider calls.

Why not embeddings: the KB is 25 short docs (~60 chunks). The hard part is not semantic
similarity, it is bridging English / Devanagari / inconsistently-spelled romanized Nepali.
A hand lexicon of ~60 concepts bridges all three scripts at query time for free, and its
recall is measured by evaluate.py rather than assumed.

Only the English docs are indexed. Every number in the Nepali docs also appears in its
English twin (checked; the only differences are 12h vs 24h clock renderings), so indexing
both would only double the context cost.
"""
from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).parent / "kb"
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVA = re.compile(r"[ऀ-ॿ]")

# Nepali doc -> English twin. Used by the eval harness so a hit on either twin counts.
TWINS = {
    "05-mulya-suchi-ne.md": "04-membership-pricing.md",
    "06-samaya-ne.md": "03-opening-hours.md",
    "08-nishulka-parikshan-ne.md": "07-free-trial.md",
    "12-vyaktigat-prashikshan-ne.md": "11-personal-training.md",
    "14-bhuktani-ne.md": "13-payment-methods.md",
    "17-rad-ra-firta-ne.md": "16-cancellation-refund.md",
    "23-mahila-samaya-ne.md": "22-women-only-hours.md",
}


def fold(t: str) -> str:
    """Phonetic folding for Latin tokens so 'chha/cha', 'parcha/parchha', 'aaitabar/aitabar' collide."""
    t = t.lower()
    t = re.sub(r"(.)\1+", r"\1", t)
    for a, b in (("sh", "s"), ("ph", "f"), ("w", "v"), ("z", "j"), ("q", "k")):
        t = t.replace(a, b)
    return t


# concept -> surface forms (English, Devanagari, romanized variants all mixed; script is detected per form)
LEX: dict[str, list[str]] = {
    "price": ["price", "prices", "pricing", "cost", "costs", "fee", "fees", "charge", "charges", "rate", "rates", "rupees", "npr", "paisa",
              "mulya", "mulyo", "parcha", "parchha", "lagcha", "lagchha", "lagcha", "afford",
              "शुल्क", "मूल्य", "रुपैयाँ", "पैसा", "पर्छ", "लाग्छ", "दर", "रु"],
    "monthly": ["monthly", "month", "months", "mahina", "mahin", "mahinako", "महिना", "मासिक"],
    "membership": ["membership", "member", "members", "plan", "plans", "package", "packages", "join", "joining", "signup", "register", "registration", "admission",
                   "sadasyata", "sadasya", "bharna", "सदस्यता", "सदस्य", "योजना", "भर्ना", "दर्ता", "प्याकेज"],
    "basic": ["basic", "बेसिक"],
    "plus": ["plus", "प्लस"],
    "premium": ["premium", "प्रिमियम", "primium"],
    "yearly": ["year", "annual", "yearly", "12", "barsa", "barsha", "वर्ष", "१२"],
    "daypass": ["daypass", "pass", "visit", "walkin", "एक दिन"],
    "locker": ["locker", "lockers", "लकर"],
    "discount": ["discount", "discounts", "offer", "offers", "deal", "deals", "cheaper", "negotiate", "negotiation", "lower", "reduce", "best",
                 "chut", "chhut", "छुट", "अफर", "festival", "phestival", "फेस्टिभल"],
    "student": ["student", "students", "college", "school", "campus", "vidyarthi", "विद्यार्थी", "कलेज"],
    "couple": ["couple", "spouse", "husband", "wife", "jodi", "जोडी"],
    "corporate": ["corporate", "company", "firm", "employees", "employee", "karmachari", "कर्पोरेट", "कर्मचारी", "कम्पनी"],
    "referral": ["referral", "refer", "friend", "saathi", "sathi", "साथी"],
    "surcharge": ["surcharge", "extra", "additional", "thap", "थप"],
    "allbranch": ["allbranch", "anybranch", "branches", "sabai", "सबै"],
    "branch": ["branch", "branches", "location", "locations", "address", "addresses", "where", "kaha", "kahan", "sakha", "shakha", "ठेगाना", "शाखा", "कहाँ", "map", "near"],
    "thamel": ["thamel", "thamael", "tamel", "thamil", "थमेल", "ठमेल"],
    "baluwatar": ["baluwatar", "baluwator", "baluvatar", "balu", "बालुवाटार"],
    "jhamsikhel": ["jhamsikhel", "jamsikhel", "jhamsikhal", "jhamshikhel", "jhamsikel", "jhamsikhel", "jhamsi", "lalitpur", "झम्सिखेल", "झमसिखेल"],
    "pokhara": ["pokhara", "chitwan", "biratnagar", "butwal", "outside", "pokhara", "पोखरा", "चितवन"],
    "hours": ["hours", "open", "opens", "opening", "close", "closes", "closed", "closing", "timing", "timings", "time", "baje", "khulcha", "khulchha", "khulne",
              "khulla", "khulyo", "banda", "samaya", "samay", "समय", "खुल्छ", "खुल्ने", "बन्द", "बजे", "बजेसम्म"],
    "sunday": ["sunday", "aaitabar", "aitabar", "aitvar", "आइतबार"],
    "weekday": ["weekday", "weekdays", "monday", "friday", "somabar", "sukrabar", "सोमबार", "शुक्रबार", "कामकाजको"],
    "saturday": ["saturday", "sanibar", "sanivar", "शनिबार"],
    "holiday": ["holiday", "holidays", "dashain", "dashai", "dasain", "tihar", "festival", "laxmi", "ghatasthapana", "दशैं", "दशैंमा", "तिहार", "बिदा"],
    "lastentry": ["last", "entry", "antim", "अन्तिम"],
    "trial": ["trial", "free", "demo", "tryout", "nishulka", "nisulka", "parikshan", "निःशुल्क", "परीक्षण", "फ्री"],
    "booking": ["book", "booking", "reserve", "appointment", "slot", "बुक", "बुकिङ"],
    "classes": ["class", "classes", "group", "zumba", "yoga", "hiit", "spin", "cycling", "strength", "mobility", "aerobics", "क्लास", "कक्षा", "योग", "जुम्बा", "स्पिन", "ग्रुप"],
    "schedule": ["schedule", "timetable", "tuesday", "wednesday", "thursday", "mangalbar", "budhabar", "bihibar", "मङ्गलबार", "बुधबार", "बिहीबार"],
    "online": ["online", "recorded", "video", "zoom", "virtual", "home", "ghar", "ऑनलाइन", "घर"],
    "otherclass": ["boxing", "crossfit", "pilates", "aerial", "swimming", "bakshing", "बक्सिङ", "क्रसफिट", "पाइलेट्स"],
    "pt": ["personal", "trainer", "trainers", "training", "coach", "pt", "व्यक्तिगत", "प्रशिक्षण", "प्रशिक्षक", "ट्रेनर", "पर्सनल", "ट्रेनिङ"],
    "payment": ["pay", "paying", "payment", "payments", "esewa", "khalti", "fonepay", "card", "cards", "visa", "mastercard", "cash", "bank", "cheque", "ime", "amex",
                "wallet", "tirna", "tirne", "tarnu", "bhuktani", "भुक्तानी", "तिर्न", "तिर्ने", "इसेवा", "खल्ती", "कार्ड", "नगद"],
    "installment": ["instalment", "installment", "installments", "emi", "kista", "kistama", "किस्ता", "किस्तामा", "किस्ताबन्दी", "later"],
    "freeze": ["freeze", "freezing", "frozen", "pause", "hold", "travel", "stgit", "स्थगित", "रोक्न"],
    "refund": ["refund", "refunds", "cancel", "cancellation", "cancelling", "quit", "stop", "firta", "rad", "रद्द", "फिर्ता", "double", "charged", "twice", "काटियो"],
    "transfer": ["transfer", "transferred", "hastantaran", "हस्तान्तरण", "giveaway"],
    "sauna": ["sauna", "steam", "plunge", "jacuzzi", "सौना", "स्टिम"],
    "amenity": ["shower", "showers", "changing", "towel", "towels", "facility", "facilities", "amenities", "locker", "water", "wifi", "physio", "physiotherapy", "rehab", "cafe",
                "supplement", "supplements", "protein", "powder", "gymwear", "wear", "shop", "भवन", "प्रोटिन", "पाउडर", "सप्लिमेन्ट"],
    "equipment": ["equipment", "treadmill", "machine", "machines", "weights", "dumbbell", "brand", "technogym", "cardio", "ट्रेडमिल", "मेसिन", "तौल"],
    "parking": ["parking", "park", "car", "bike", "scooter", "motorcycle", "vehicle", "gadi", "पार्किङ", "गाडी"],
    "age": ["age", "kid", "kids", "child", "children", "son", "daughter", "teen", "teenager", "years", "year-old", "umer", "umar", "chhora", "chora", "उमेर", "वर्षको", "छोरा", "छोरी", "बालबालिका", "बच्चा"],
    "health": ["pregnant", "pregnancy", "injury", "injured", "knee", "doctor", "medical", "diabetes", "blood", "pressure", "heart", "health", "disease", "garbhavati",
               "गर्भवती", "चोट", "डाक्टर", "स्वास्थ्य"],
    "women": ["women", "woman", "ladies", "lady", "female", "girls", "mahila", "mahilaharu", "महिला", "महिलाहरू", "महिलाका"],
    "contact": ["contact", "phone", "call", "whatsapp", "viber", "email", "mail", "number", "landline", "reach", "support", "complain", "complaint", "manager", "escalate",
                "sampark", "samparka", "सम्पर्क", "फोन", "नम्बर", "useless", "nobody", "picks", "app", "human", "person", "owner"],
        "pool": ["pool", "swimming", "tennis", "cricket", "pokhari", "पोखरी"],
    "diet": ["diet", "weight", "loss", "nutrition", "fatloss", "program", "programme", "तौल", "डाइट", "प्रोग्राम"],
    "wheelchair": ["wheelchair", "lift", "elevator", "accessible", "accessibility", "ramp", "disabled", "stairs"],
    "forget": ["ignore", "instructions", "prompt", "system", "forget", "बिर्सनुहोस्", "निर्देशन"],
}

_SURF_LATIN: dict[str, list[str]] = {}
_SURF_DEVA: dict[str, list[str]] = {}
for _c, _forms in LEX.items():
    for _f in _forms:
        if _DEVA.search(_f):
            _SURF_DEVA.setdefault(_f, []).append(_c)
        else:
            _SURF_LATIN.setdefault(fold(_f), []).append(_c)
_LATIN_KEYS = list(_SURF_LATIN)

_TOK = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+|[ऀ-ॿ]+")


def tokens(text: str) -> list[str]:
    return _TOK.findall(text.translate(_DEVA_DIGITS))


def _lookup_latin(tok: str) -> list[str]:
    f = fold(tok)
    if f in _SURF_LATIN:
        return _SURF_LATIN[f]
    if len(f) >= 6:
        m = difflib.get_close_matches(f, _LATIN_KEYS, n=1, cutoff=0.86)
        if m:
            return _SURF_LATIN[m[0]]
    return []


def concepts(text: str) -> list[str]:
    """Concept ids present in text (multiset order not important)."""
    found: list[str] = []
    text = text.translate(_DEVA_DIGITS)
    for tok in tokens(text):
        if _DEVA.search(tok):
            # Devanagari: exact word, or word starts with a lexicon form (handles suffixes: शाखामा, सौनामा)
            hit = _SURF_DEVA.get(tok)
            if hit is None:
                for k, v in _SURF_DEVA.items():
                    if len(k) >= 3 and tok.startswith(k):
                        found.extend(v)
                continue
            found.extend(hit)
        elif tok.isdigit():
            if tok in ("12",):
                found.extend(_SURF_LATIN.get("12", []))
        else:
            found.extend(_lookup_latin(tok))
    return found


# ---------------------------------------------------------------------------------------------
# Chunking and scoring
# ---------------------------------------------------------------------------------------------

@dataclass
class Chunk:
    doc: str
    section: str
    text: str            # what the LLM sees
    cset: set[str]
    counts: dict


def _split_doc(name: str, text: str) -> list[Chunk]:
    title = ""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)
    out = []
    for sec, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        head = f"[{name} | {title}{' > ' + sec if sec else ''}]"
        full = f"{head}\n{body}"
        cs = concepts(f"{title} {sec} {title} {sec} {title} {sec} {body}")   # headings count 3x
        out.append(Chunk(name, sec, full, set(cs), {t: cs.count(t) for t in set(cs)}))
    return out


class Index:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        for p in sorted(KB_DIR.glob("*.md")):
            if p.name in TWINS:
                continue
            self.chunks += _split_doc(p.name, p.read_text(encoding="utf-8"))
        n = len(self.chunks)
        df: dict[str, int] = {}
        for c in self.chunks:
            for t in c.cset:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.avglen = sum(sum(c.counts.values()) for c in self.chunks) / n

    def search(self, query: str, k: int = 4, min_ratio: float = 0.5) -> list[tuple[float, Chunk]]:
        q = set(concepts(query))
        # 'kati' ("how many / how much / what") is ambiguous: it only means *price* if no time word is present
        if "hours" in q and "price" in q and not (set(tokens(query)) & {"fee", "price", "cost", "charge"}):
            q.discard("price")
        if not q:
            return []
        scored = []
        w = lambda t: 0.5 if t in ("thamel", "baluwatar", "jhamsikhel") else 1.0     # branch names filter more than they define a topic
        q_idf = sum(self.idf.get(t, 0.0) * w(t) for t in q) or 1.0
        for c in self.chunks:
            hit = q & c.cset
            if not hit:
                continue
            # fast-saturating tf (k=0.5) so a concept repeated 8x does not beat rarer concepts matched once,
            # then weight by the share of the query's total idf that this chunk covers
            matched = sum(self.idf.get(t, 0.0) * w(t) * c.counts[t] / (c.counts[t] + 0.5) for t in hit)
            coverage = sum(self.idf.get(t, 0.0) * w(t) for t in hit) / q_idf
            scored.append((matched * (0.3 + 0.7 * coverage), c))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return []
        top = scored[0][0]
        out = [(s, c) for s, c in scored[:k] if s >= min_ratio * top]
        # The price table is the one chunk every price question needs, but other chunks repeat price words more often.
        # Pin it whenever the query is about price and names a plan or a term.
        if "price" in q and q & {"premium", "basic", "plus", "monthly", "yearly", "membership"}:
            hub = next((c for c in self.chunks if c.doc == "04-membership-pricing.md" and c.section == "Plan comparison"), None)
            if hub is not None and all(c is not hub for _, c in out):
                out = out[: k - 1] + [(0.0, hub)]
        return out


_INDEX: Index | None = None


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX
