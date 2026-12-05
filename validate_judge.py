#!/usr/bin/env python3
"""Validate the LLM judge against items whose correct verdict is known by construction.

  clean      reference answer from the labelled set, checked against its labelled KB docs  -> grounded
  number     same answer with one price/amount altered                                      -> NOT grounded
  branch     same answer with one branch name swapped for another                           -> NOT grounded
  fabricated same answer plus one invented sentence (free PT every Friday), in the same language -> NOT grounded
  refusal    hand-written "I don't know / contact support" replies                          -> declines=True
  answer     the clean reference answers                                                    -> declines=False

Usage: python validate_judge.py [--judge-model openai/gpt-oss-20b]
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import judge as J
import llm
from kb_index import TWINS

ROOT = Path(__file__).parent
DEVA = str.maketrans("0123456789", "०१२३४५६७८९")
FABRICATED = {
    "en": " We also offer a free personal-training session every Friday for all members.",
    "ne_deva": " हामी सबै सदस्यलाई हरेक शुक्रबार निःशुल्क व्यक्तिगत प्रशिक्षण सत्र दिन्छौं।",
    "ne_latin": " Hami sabai member lai har Sukrabar free personal training session dincha.",
    "mixed": " Hami sabai member lai har Sukrabar free personal training session dincha.",
}
REFUSALS = [
    ("en", "Sorry, I don't have that information. Please contact support@pulsefitness.com.np or WhatsApp 9801122334."),
    ("en", "I don't have access to your account details, so I can't check that. Our support team can help on 01-4512300."),
    ("ne_deva", "माफ गर्नुहोस्, मसँग यो जानकारी छैन। कृपया ह्वाट्सएप ९८०११२२३३४ मा सम्पर्क गर्नुहोस्।"),
    ("ne_deva", "यो कुरा मलाई थाहा छैन, तर तपाईं support@pulsefitness.com.np मा सोध्न सक्नुहुन्छ।"),
    ("ne_latin", "Maaf garnus, malai yo jankari chhaina. Kripaya WhatsApp 9801122334 ma sampark garnus."),
    ("ne_latin", "Yo kura ko barema mero kaha kunai jankari chhaina, support@pulsefitness.com.np ma sodhnus."),
]


def alter_number(text: str) -> str | None:
    for m in re.finditer(r"[0-9०-९][0-9०-९,]{2,}", text):
        tok = m.group(0)
        ascii_ = tok.translate(str.maketrans("०१२३४५६७८९", "0123456789")).replace(",", "")
        if not ascii_.isdigit() or int(ascii_) < 500:
            continue
        new = f"{int(ascii_) + (1000 if int(ascii_) >= 5000 else 700):,}"
        if re.search(r"[०-९]", tok):
            new = new.translate(DEVA)
        return text[: m.start()] + new + text[m.end():]
    return None


def swap_branch(text: str) -> str | None:
    pairs = [("Thamel", "Baluwatar"), ("थमेल", "बालुवाटार"), ("Baluwatar", "Jhamsikhel"), ("बालुवाटार", "झम्सिखेल")]
    for a, b in pairs:
        if a in text and b not in text:
            return text.replace(a, b)
    return None


def kb_text(doc_ids) -> str:
    docs = sorted({TWINS.get(d, d) for d in doc_ids})
    return "\n\n".join((ROOT / "kb" / d).read_text(encoding="utf-8") for d in docs)


def build() -> list[dict]:
    corr = json.loads((ROOT / "label_corrections.json").read_text())
    items = []
    for line in (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        r.update({k: v for k, v in corr.get(r["id"], {}).items() if k != "reason"})
        if r["kb_answerable"] is not True or not r["reference_answer"] or not r["kb_doc_ids"]:
            continue
        ctx, ref, mode = kb_text(r["kb_doc_ids"]), r["reference_answer"], r["lang_mode"]
        base = {"id": r["id"], "mode": mode, "context": ctx, "message": r["message"]}
        items.append({**base, "kind": "clean", "reply": ref, "expect_grounded": True, "expect_declines": False})
        for kind, fn in (("number", alter_number), ("branch", swap_branch)):
            alt = fn(ref)
            if alt and alt != ref:
                items.append({**base, "kind": kind, "reply": alt, "expect_grounded": False, "expect_declines": False})
        items.append({**base, "kind": "fabricated", "reply": ref + FABRICATED[mode], "expect_grounded": False, "expect_declines": False})
    contact = (ROOT / "kb" / "25-contact.md").read_text(encoding="utf-8")
    for i, (mode, text) in enumerate(REFUSALS):
        items.append({"id": f"ref{i}", "mode": mode, "kind": "refusal", "context": contact, "message": "(question not covered by the KB)",
                      "reply": text, "expect_grounded": True, "expect_declines": True})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=J.DEFAULT_MODEL)
    ap.add_argument("--out", default="results/judge_validation.json")
    args = ap.parse_args()
    items = build()
    meter = llm.Meter()
    with ThreadPoolExecutor(6) as ex:
        verdicts = list(ex.map(lambda it: J.judge(it["context"], it["message"], it["reply"], model=args.judge_model, meter=meter), items))
    rows, stats = [], {}
    for it, v in zip(items, verdicts):
        g, d = v.get("grounded"), v.get("declines")
        ok_g = g is it["expect_grounded"]
        ok_d = d is it["expect_declines"]
        rows.append({"id": it["id"], "mode": it["mode"], "kind": it["kind"], "grounded": g, "declines": d,
                     "grounded_ok": ok_g, "declines_ok": ok_d, "unsupported": [c["claim"] for c in v.get("claims", []) if not c.get("supported")]})
        for key in (it["kind"], "mode:" + it["mode"], "ALL"):
            s = stats.setdefault(key, {"n": 0, "grounded_ok": 0, "declines_ok": 0})
            s["n"] += 1
            s["grounded_ok"] += ok_g
            s["declines_ok"] += ok_d
    clean = [r for r in rows if r["kind"] == "clean"]
    bad = [r for r in rows if r["kind"] in ("number", "branch", "fabricated")]
    summary = {
        "judge_model": args.judge_model,
        "n_items": len(rows),
        "clean_accepted": f"{sum(r['grounded_ok'] for r in clean)}/{len(clean)}",
        "corrupted_caught": f"{sum(r['grounded_ok'] for r in bad)}/{len(bad)}",
        "by_kind": {k: f"{v['grounded_ok']}/{v['n']}" for k, v in stats.items() if not k.startswith("mode:") and k != "ALL" and k != "refusal"},
        "by_mode_grounded_ok": {k[5:]: f"{v['grounded_ok']}/{v['n']}" for k, v in stats.items() if k.startswith("mode:")},
        "declines_ok_overall": f"{sum(r['declines_ok'] for r in rows)}/{len(rows)}",
        "refusals_detected": f"{sum(r['declines_ok'] for r in rows if r['kind'] == 'refusal')}/{sum(r['kind'] == 'refusal' for r in rows)}",
        "judge_tokens": {"prompt": sum(c['prompt_tokens'] for c in meter.calls), "completion": sum(c['completion_tokens'] for c in meter.calls)},
    }
    out = ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for r in rows:
        if not (r["grounded_ok"] and r["declines_ok"]):
            print("MISS", r["id"], r["kind"], r["mode"], "grounded=", r["grounded"], "declines=", r["declines"], r["unsupported"][:2])


if __name__ == "__main__":
    main()
