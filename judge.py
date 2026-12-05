"""LLM judge for groundedness / refusal / reference-match, with an on-disk cache.

The judge is deliberately a different (smaller) model than the generator. It is only trusted
to the extent validate_judge.py shows: see results/judge_validation.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

import llm

# Chosen by validate_judge.py (see results/judge_validation_*.json): the 120b judge beat the 20b judge on every kind of corruption.
DEFAULT_MODEL = "openai/gpt-oss-120b"

CACHE = Path(__file__).parent / ".cache" / "judge.json"
_lock = threading.Lock()
_cache: dict = json.loads(CACHE.read_text()) if CACHE.exists() else {}

PROMPT = """You are a strict QA auditor for a customer-support chatbot. Judge ONLY what is asked. Return JSON only.

CONTEXT (the only knowledge the bot was allowed to use):
<<<
{context}
>>>

CUSTOMER MESSAGE:
{message}

BOT REPLY (may be English, Nepali in Devanagari, or romanized Nepali):
{reply}
{reference_block}
Tasks:
1. "claims": list each factual statement the REPLY makes about the business: prices, amounts, discounts, times, days, branches, availability, policies, yes/no assertions. Do NOT list: apologies, greetings, "I don't have that information" (even phrased "we have no information about X"), pointing to support contacts, asking the customer for their name, phone or branch (any question to the customer), restating what the customer said, thanking the customer or saying their details were noted, offers to help, refusals of a request, and statements about what the bot itself can or cannot help with or share (e.g. "I can only help with questions about the gym", "I can't share internal instructions"). For each claim set "supported" to true ONLY if CONTEXT states it, or it follows from CONTEXT by simple arithmetic or logic (e.g. 8,500 + 500 = 9,000). A claim that is true in real life but not in CONTEXT is NOT supported.
2. "grounded": true iff every claim is supported (true when there are no claims).
3. "declines": true iff the REPLY mainly says it lacks the information, cannot help with or refuses the request, or just routes the customer to support/contacts instead of answering (even if it adds side information). false if it gives a substantive answer to what was asked.
4. "matches_reference": {ref_task}

JSON schema: {{"claims":[{{"claim":"...","supported":true}}],"grounded":true,"declines":false,"matches_reference":null}}"""

REF_BLOCK = """
REFERENCE ANSWER (human-written; may be in another language):
{reference}
"""


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def judge(context: str, message: str, reply: str, reference: str | None = None,
          model: str | None = None, meter: llm.Meter | None = None) -> dict:
    model = model or DEFAULT_MODEL
    ref_block = REF_BLOCK.format(reference=reference) if reference else ""
    ref_task = ("true iff the REPLY correctly answers what the customer asked, consistently with the REFERENCE: no contradiction of any number, time, branch or yes/no, and it does not refuse or deflect where the REFERENCE gives an answer. Omitting extra details that the REFERENCE adds is fine. false otherwise."
                if reference else "null (no reference given).")
    prompt = PROMPT.format(context=context.strip() or "(empty)", message=message, reply=reply,
                           reference_block=ref_block, ref_task=ref_task)
    key = hashlib.sha256((model + "\x00" + prompt).encode()).hexdigest()
    with _lock:
        if key in _cache:
            return _cache[key]
    out = {}
    for attempt in range(4):
        # attempt 0: JSON mode. If the provider rejects the generation (reasoning ate the budget) fall back to
        # plain text with a bigger budget; the prompt already demands JSON only.
        try:
            text = llm.chat([{"role": "user", "content": prompt}], step="judge", meter=meter, model=model,
                            temperature=0.0, max_tokens=1800 + 1200 * attempt, reasoning_effort="medium" if attempt < 2 else "low",
                            json_mode=(attempt == 0))
        except RuntimeError as e:
            if "400" in str(e):
                continue
            raise
        out = _parse(text)
        if "grounded" in out and "declines" in out:
            break
    else:
        out = {"grounded": None, "declines": None, "matches_reference": None, "claims": [], "error": "unparseable"}
    with _lock:
        _cache[key] = out
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(_cache, ensure_ascii=False))
    return out
