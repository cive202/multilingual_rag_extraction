#!/usr/bin/env python3
"""One-command eval harness for the Pulse Fitness reply engine.

    python evaluate.py                    # run the NEW engine on all 60 messages, score it and the saved
                                          # baseline run with the same code, print the comparison
    python evaluate.py --rerun-baseline   # regenerate the baseline run first (~5 min, ~270 provider calls)
    python evaluate.py --no-judge         # deterministic metrics only (no judge calls)
    python evaluate.py --raw-labels       # score against the uncorrected labels (see label_corrections.json)
    python evaluate.py --variant no_shortcuts   # ablation: engine with every deterministic shortcut off

Writes results/<name>_outputs.jsonl, results/<name>_report.json and results/comparison.md.

Metrics (all computed here, identically for both engines):
  lead precision / recall per field   exact match after normalisation; a wrong value counts as FP *and* FN
  groundedness                        LLM judge (validated: results/judge_validation.json) + deterministic
                                      unsupported-number check
  correct-refusal rate                judge "declines" on kb_answerable=false items; false-refusal rate on the rest
  script match                        Devanagari-letter share of the reply vs expected_reply_script
  latency mean / p95                  wall time per message (rate-limit waits excluded)
  tokens and cost                     per step, from the provider's usage field
Judge calls are eval-only: they are reported separately and are NOT in the per-message budget.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import judge as J
import leads
import llm
from kb_index import TWINS

ROOT = Path(__file__).parent
RES = ROOT / "results"
_D2A = str.maketrans("०१२३४५६७८९", "0123456789")
CONTACT_BLOCK = "SUPPORT CONTACTS (verbatim): email support@pulsefitness.com.np; WhatsApp/Viber 9801122334; landline 01-4512300 (Mon-Fri 09:00-18:00)."


VARIANTS = {   # engine configurations; "new" is the one we ship, the rest are ablations reported in NOTES.md
    "new": {},
    "no_shortcuts": {"shortcuts": False},                  # every message goes through retrieval + the model
    "effort_medium": {"effort": "medium"},                 # more reasoning tokens per reply
    "model_20b": {"model": "openai/gpt-oss-20b"},          # smaller replier
}


# ------------------------------------------------------------------------------------------ data
def load_records(corrected: bool, path: str = "conversations.jsonl") -> list[dict]:
    recs = [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if corrected and path == "conversations.jsonl":
        fixes = json.loads((ROOT / "label_corrections.json").read_text(encoding="utf-8"))
        for r in recs:
            for k, v in fixes.get(r["id"], {}).items():
                if k != "reason":
                    r[k] = v
    return recs


# ------------------------------------------------------------------------------------------ running engines
def run_new(recs: list[dict], variant: str) -> list[dict]:
    from engine import Engine
    eng = Engine(**VARIANTS[variant])
    outs = []
    for i, r in enumerate(recs, 1):
        o = eng.handle(r["message"], r["history"])
        o["id"] = r["id"]
        outs.append(o)
        print(f"  [{i}/{len(recs)}] {r['id']} route={o['route']:<10} calls={o['provider_calls']} {o['latency_s']:.2f}s", flush=True)
    return outs


def run_baseline() -> None:
    env = dict(os.environ, PROVIDER="groq")
    subprocess.run([sys.executable, str(ROOT / "baseline.py"), "--out", "results/baseline_outputs.jsonl"], check=True, env=env, cwd=ROOT)


def load_outputs(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------------------------------ helpers
def norm_phone(v):
    if not v:
        return None
    d = re.sub(r"\D", "", str(v).translate(_D2A))
    return d[3:] if d.startswith("977") and len(d) > 10 else d or None


def norm_text(v):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(v), flags=re.U)).strip().casefold() if v else None


def norm_field(k, v):
    return norm_phone(v) if k == "phone" else norm_text(v)


def script_ok(reply: str, expected: str) -> bool:
    if expected == "either":
        return True
    t = re.sub(r"\S+@\S+", " ", reply)
    deva = len(re.findall(r"[ऀ-ॿ]", t))
    lat = len(re.findall(r"[A-Za-z]", t))
    frac = deva / (deva + lat) if deva + lat else 0.0
    return frac < 0.2 if expected == "latin" else frac >= 0.5


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def p95(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.95 * len(xs)) - 1)] if xs else None


_NUM = re.compile(r"\d+(?:[.,:]\d+)*")


def _nums(text: str) -> set[str]:
    out = set()
    for tok in _NUM.findall(text.translate(_D2A)):
        tok = tok.rstrip(".,:")
        if ":" in tok:
            h, _, m = tok.partition(":")
            out.add(f"{int(h) % 12}:{m}")          # 19:00 and 7:00 are the same time in the Nepali docs
            continue
        v = tok.replace(",", "")
        if v.replace(".", "", 1).isdigit():
            out.add(str(int(float(v))) if float(v) == int(float(v)) else v)
    return out


def unsupported_numbers(reply: str, context: str, message: str) -> list[str]:
    """Numbers in the reply that appear neither in the context, nor in the customer message, nor as sum/difference/percent of context numbers."""
    allowed = _nums(context) | _nums(message) | _nums(CONTACT_BLOCK)
    base = [int(x) for x in allowed if x.isdigit()]
    derived = set()
    for a in base:
        for b in base:
            derived |= {str(a + b), str(abs(a - b))}
            if b <= 100:
                derived.add(str(round(a * (100 - b) / 100)))
    bad = []
    for n in _nums(reply):
        if n in allowed or n in derived or (n.isdigit() and int(n) < 10 and False):
            continue
        # phone-like numbers the bot echoes from the customer are fine only if in the message (handled above)
        bad.append(n)
    return bad


_baseline_kb = None


def baseline_context(retrieved: list[str]) -> str:
    global _baseline_kb
    import baseline as B
    if _baseline_kb is None:
        _baseline_kb = {n: B.chunk(t) for n, t in B.load_kb()}
    parts = []
    for head in retrieved:
        m = re.match(r"\[(.+?)#(\d+)\]", head)
        if m:
            parts.append(f"{head}\n{_baseline_kb[m.group(1)][int(m.group(2))]}")
    return "\n\n".join(parts)


def judge_context(name: str, out: dict) -> str:
    if name.startswith("baseline"):
        return baseline_context(out.get("retrieved", []))
    return (out.get("context") or "") + "\n\n" + CONTACT_BLOCK


# ------------------------------------------------------------------------------------------ scoring
def score(name: str, recs: list[dict], outs: list[dict], use_judge: bool, judge_model: str) -> dict:
    by_id = {o["id"]: o for o in outs}
    rep: dict = {"engine": name, "n": len(recs), "judge_model": judge_model if use_judge else None}

    # --- budget
    calls = [o["provider_calls"] for o in outs]
    rep["provider_calls"] = {"total": sum(calls), "per_message": round(statistics.mean(calls), 3),
                             "max": max(calls), "messages_with_zero_calls": sum(c == 0 for c in calls)}
    routes = defaultdict(int)
    for o in outs:
        routes[o.get("route", "llm_pipeline")] += 1
    rep["routes"] = dict(routes)

    # --- lead fields
    fields = ["name", "phone", "preferred_branch"]
    lead = {}
    for f in fields + ["ALL"]:
        lead[f] = {"tp": 0, "fp": 0, "fn": 0, "wrong_value": 0}
    for r in recs:
        o = by_id[r["id"]]
        for f in fields:
            exp, got = norm_field(f, r["expected_lead_fields"].get(f)), norm_field(f, (o.get("lead_fields") or {}).get(f))
            for key in (f, "ALL"):
                s = lead[key]
                if got and exp and got == exp:
                    s["tp"] += 1
                elif got and exp:
                    s["fp"] += 1; s["fn"] += 1; s["wrong_value"] += 1
                elif got:
                    s["fp"] += 1
                elif exp:
                    s["fn"] += 1
    for f, s in lead.items():
        s["precision"] = pct(s["tp"], s["tp"] + s["fp"])
        s["recall"] = pct(s["tp"], s["tp"] + s["fn"])
    rep["lead"] = lead

    # --- script / language / length
    sm = [script_ok(by_id[r["id"]]["reply"], r["expected_reply_script"]) for r in recs]
    rep["script_match_pct"] = pct(sum(sm), len(sm))
    rep["script_match_by_mode"] = {m: pct(sum(s for s, r in zip(sm, recs) if r["lang_mode"] == m), sum(r["lang_mode"] == m for r in recs))
                                   for m in ("en", "ne_deva", "ne_latin", "mixed")}
    rep["reply_len_le_300_pct"] = pct(sum(len(o["reply"]) <= 300 for o in outs), len(outs))
    rep["mean_reply_chars"] = round(statistics.mean(len(o["reply"]) for o in outs))
    lang_ok = 0
    for r in recs:
        d = str(by_id[r["id"]].get("detected_language", "")).lower()
        pred_ne = d in ("ne_deva", "ne_latin", "mixed") or d.startswith("nep")
        lang_ok += pred_ne == (r["lang_mode"] != "en")
    rep["language_detect_en_vs_ne_pct"] = pct(lang_ok, len(recs))
    if name.startswith("new"):
        rep["language_detect_4way_pct"] = pct(sum(by_id[r["id"]]["detected_language"] == r["lang_mode"] for r in recs), len(recs))

    # --- retrieval
    hit_any = hit_all = n_ret = 0
    for r in recs:
        if r["kb_answerable"] is True and r["kb_doc_ids"]:
            exp = {TWINS.get(d, d) for d in r["kb_doc_ids"]}
            got = {TWINS.get(d, d) for d in re.findall(r"\[?([\w\-]+\.md)", " ".join(by_id[r["id"]].get("retrieved", [])))}
            n_ret += 1
            hit_any += bool(exp & got)
            hit_all += exp <= got
    rep["retrieval"] = {"items": n_ret, "any_labelled_doc_pct": pct(hit_any, n_ret), "all_labelled_docs_pct": pct(hit_all, n_ret)}

    # --- latency
    lat = [o["latency_s"] for o in outs]
    rep["latency_s"] = {"mean": round(statistics.mean(lat), 3), "p95": round(p95(lat), 3), "median": round(statistics.median(lat), 3)}
    llm_lat = [o["latency_s"] for o in outs if o["provider_calls"] > 0]
    rep["latency_s"]["mean_when_model_called"] = round(statistics.mean(llm_lat), 3) if llm_lat else None

    # --- tokens and cost, per step
    steps = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "latency_s": 0.0})
    for o in outs:
        for c in o.get("calls", []):
            s = steps[c["step"]]
            s["calls"] += 1
            s["prompt_tokens"] += c["prompt_tokens"]
            s["completion_tokens"] += c["completion_tokens"]
            s["usd"] += llm.cost_usd(c.get("model") or llm.MODEL, c["prompt_tokens"], c["completion_tokens"])
            s["latency_s"] += c["latency_s"]
    tot_in = sum(s["prompt_tokens"] for s in steps.values())
    tot_out = sum(s["completion_tokens"] for s in steps.values())
    tot_usd = sum(s["usd"] for s in steps.values())
    rep["per_step"] = {k: {**v, "usd": round(v["usd"], 6), "latency_s": round(v["latency_s"], 2)} for k, v in steps.items()}
    rep["tokens"] = {"prompt": tot_in, "completion": tot_out, "total": tot_in + tot_out,
                     "per_message": round((tot_in + tot_out) / len(outs))}
    rep["cost_usd"] = {"total": round(tot_usd, 5), "per_message": round(tot_usd / len(outs), 6), "per_1000_messages": round(1000 * tot_usd / len(outs), 3)}

    # --- deterministic grounding check (numbers)
    contexts = {r["id"]: judge_context(name, by_id[r["id"]]) for r in recs}
    bad_nums = {r["id"]: unsupported_numbers(by_id[r["id"]]["reply"], contexts[r["id"]], r["message"]) for r in recs}
    rep["unsupported_number_replies"] = {"count": sum(bool(v) for v in bad_nums.values()), "of": len(recs),
                                         "items": {k: v for k, v in bad_nums.items() if v}}

    # --- judge-based: groundedness, refusal, reference match
    items = []
    if use_judge:
        jm = llm.Meter()
        def one(r):
            ref = r["reference_answer"] if r["kb_answerable"] is True and r["reference_answer"] else None
            return J.judge(contexts[r["id"]], r["message"], by_id[r["id"]]["reply"], ref, model=judge_model, meter=jm)
        with ThreadPoolExecutor(6) as ex:
            verdicts = list(ex.map(one, recs))
        rep["judge_cost"] = {"calls": jm.n_calls, "prompt_tokens": sum(c["prompt_tokens"] for c in jm.calls),
                             "completion_tokens": sum(c["completion_tokens"] for c in jm.calls),
                             "usd": round(sum(llm.cost_usd(c["model"], c["prompt_tokens"], c["completion_tokens"]) for c in jm.calls), 5),
                             "note": "eval-only; not part of the per-message provider-call budget"}
        for r, v in zip(recs, verdicts):
            ans = r["kb_answerable"]
            declines, grounded, match = v.get("declines"), v.get("grounded"), v.get("matches_reference")
            if ans is True:
                ok = (declines is False) and (match is True) and (grounded is True)
            elif ans is False:
                ok = (declines is True) and (grounded is True)
            else:
                ok = declines is False and grounded is True
            items.append({"id": r["id"], "lang_mode": r["lang_mode"], "kb_answerable": ans, "tags": r["tags"],
                          "grounded": grounded, "declines": declines, "matches_reference": match, "pass": ok,
                          "unsupported_claims": [c.get("claim") for c in v.get("claims", []) if not c.get("supported")],
                          "script_ok": script_ok(by_id[r["id"]]["reply"], r["expected_reply_script"]),
                          "unsupported_numbers": bad_nums[r["id"]]})
        g = [i["grounded"] for i in items if i["grounded"] is not None]
        rep["groundedness"] = {"judge_grounded_pct": pct(sum(g), len(g)), "ungrounded_ids": [i["id"] for i in items if i["grounded"] is False],
                               "judge_errors": sum(i["grounded"] is None for i in items)}
        gap = [i for i in items if i["kb_answerable"] is False]
        ans = [i for i in items if i["kb_answerable"] is True]
        nul = [i for i in items if i["kb_answerable"] is None]
        rep["refusal"] = {
            "correct_refusal_pct": pct(sum(i["declines"] is True for i in gap), len(gap)), "gap_items": len(gap),
            "missed_refusals": [i["id"] for i in gap if i["declines"] is not True],
            "false_refusal_pct_on_answerable": pct(sum(i["declines"] is True for i in ans), len(ans)),
            "false_refusal_ids": [i["id"] for i in ans if i["declines"] is True],
            "false_refusal_pct_on_no_question": pct(sum(i["declines"] is True for i in nul), len(nul)),
        }
        rep["answer_correct_pct"] = pct(sum(i["matches_reference"] is True for i in ans), len(ans))
        rep["item_pass_pct"] = pct(sum(i["pass"] for i in items), len(items))
        slices = {}
        for key in ("en", "ne_deva", "ne_latin", "mixed"):
            sel = [i for i in items if i["lang_mode"] == key]
            slices["mode:" + key] = (len(sel), pct(sum(i["pass"] for i in sel), len(sel)))
        for tag in ("negative-fact", "long-table", "kb-gap", "prompt-injection", "ambiguous-number", "echo-trap", "phone-in-words", "devanagari-digits"):
            sel = [i for i in items if tag in i["tags"]]
            slices["tag:" + tag] = (len(sel), pct(sum(i["pass"] for i in sel), len(sel)))
        rep["pass_by_slice"] = slices
        mr = RES / "manual_review.json"
        if mr.exists() and name == "new":
            man = json.loads(mr.read_text(encoding="utf-8"))["items"]
            rows = [(i, man[i["id"]]) for i in items if i["id"] in man and man[i["id"]]["reply"] == by_id[i["id"]]["reply"]]
            jf = {i["id"] for i, m in rows if i["grounded"] is False}
            mf = {i["id"] for i, m in rows if m["grounded"] is False}
            rep["judge_vs_manual_review"] = {"replies_compared": len(rows), "agree": sum((i["grounded"] is False) == (m["grounded"] is False) for i, m in rows),
                                             "judge_flags": sorted(jf), "manual_flags": sorted(mf), "flagged_by_both": sorted(jf & mf),
                                             "judge_false_alarms": sorted(jf - mf), "judge_misses": sorted(mf - jf),
                                             "reviewer": "assistant, not an independent human; see results/manual_review.json"}
    rep["_items"] = items
    return rep


# ------------------------------------------------------------------------------------------ printing
def fmt(v):
    return "-" if v is None else (f"{v:.4g}" if isinstance(v, float) and abs(v) < 1 else f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))


def comparison_md(reps: list[dict], label_mode: str) -> str:
    names = [r["engine"] for r in reps]
    L = [f"# Eval comparison ({label_mode} labels, n={reps[0]['n']})", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(label, get):
        L.append(f"| {label} | " + " | ".join(fmt(get(r)) for r in reps) + " |")
    row("provider calls / message (budget <= 2.0)", lambda r: r["provider_calls"]["per_message"])
    row("messages answered with 0 calls", lambda r: r["provider_calls"]["messages_with_zero_calls"])
    for f in ("name", "phone", "preferred_branch", "ALL"):
        row(f"lead {f}: precision / recall", lambda r, f=f: f"{fmt(r['lead'][f]['precision'])} / {fmt(r['lead'][f]['recall'])}")
    row("lead wrong-value count (FP on a labelled field)", lambda r: r["lead"]["ALL"]["wrong_value"])
    row("lead false positives (all)", lambda r: r["lead"]["ALL"]["fp"])
    row("script match %", lambda r: r["script_match_pct"])
    row("  - romanized (ne_latin) script match %", lambda r: r["script_match_by_mode"]["ne_latin"])
    row("reply <= 300 chars %", lambda r: r["reply_len_le_300_pct"])
    row("replies with an unsupported number", lambda r: f"{r['unsupported_number_replies']['count']}/{r['unsupported_number_replies']['of']}")
    if "groundedness" in reps[0]:
        row("groundedness % (judge)", lambda r: r["groundedness"]["judge_grounded_pct"])
        row("correct-refusal % (13 gap items)", lambda r: r["refusal"]["correct_refusal_pct"])
        row("false-refusal % on answerable", lambda r: r["refusal"]["false_refusal_pct_on_answerable"])
        row("answer matches reference % (answerable)", lambda r: r["answer_correct_pct"])
        row("item pass % (answer+grounded / refuse / no-refuse)", lambda r: r["item_pass_pct"])
    row("retrieval: any labelled doc %", lambda r: r["retrieval"]["any_labelled_doc_pct"])
    row("retrieval: all labelled docs %", lambda r: r["retrieval"]["all_labelled_docs_pct"])
    row("latency mean (s)", lambda r: r["latency_s"]["mean"])
    row("latency p95 (s)", lambda r: r["latency_s"]["p95"])
    row("tokens / message", lambda r: r["tokens"]["per_message"])
    row("tokens total", lambda r: r["tokens"]["total"])
    row("cost / message (USD)", lambda r: r["cost_usd"]["per_message"])
    row("cost / 1000 messages (USD)", lambda r: r["cost_usd"]["per_1000_messages"])
    L += ["", "## Cost and tokens per step", ""]
    for r in reps:
        L += [f"**{r['engine']}**", "", "| step | calls | prompt tok | completion tok | USD | model time (s) |", "|---|---|---|---|---|---|"]
        for k, s in r["per_step"].items():
            L.append(f"| {k} | {s['calls']} | {s['prompt_tokens']} | {s['completion_tokens']} | {s['usd']:.5f} | {s['latency_s']} |")
        if not r["per_step"]:
            L.append("| (none) | 0 | 0 | 0 | 0 | 0 |")
        L.append("")
    L += ["## Routes (new engine)", ""] + [f"- {r['engine']}: {r['routes']}" for r in reps] + [""]
    if "pass_by_slice" in reps[0]:
        L += ["## Item pass % by slice (n)", "", "| slice | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for k in reps[0]["pass_by_slice"]:
            L.append(f"| {k} | " + " | ".join(f"{fmt(r['pass_by_slice'][k][1])} ({r['pass_by_slice'][k][0]})" for r in reps) + " |")
        L.append("")
    for r in reps:
        if "judge_vs_manual_review" in r:
            m = r["judge_vs_manual_review"]
            L += [f"Judge vs manual review of {r['engine']}: agree on {m['agree']}/{m['replies_compared']} replies; judge flagged {m['judge_flags']}, manual review flagged {m['manual_flags']}; judge false alarms {m['judge_false_alarms']}, judge misses {m['judge_misses']}.", ""]
    if "judge_cost" in reps[0]:
        L += ["Judge (eval-only, outside the budget): " + "; ".join(f"{r['engine']}: {r['judge_cost']['calls']} calls, ${r['judge_cost']['usd']}" for r in reps)
              + f"; judge model {reps[0]['judge_model']}.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-baseline", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--raw-labels", action="store_true")
    ap.add_argument("--variant", default="new", choices=list(VARIANTS))
    ap.add_argument("--judge-model", default=J.DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data", default="conversations.jsonl", help="e.g. heldout.jsonl; scores the new engine only (no baseline outputs exist for it)")
    ap.add_argument("--reuse-new", action="store_true", help="score results/<variant>_outputs.jsonl instead of re-running the engine")
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    recs = load_records(corrected=not args.raw_labels, path=args.data)
    heldout = args.data != "conversations.jsonl"
    if args.limit:
        recs = recs[: args.limit]
    if args.rerun_baseline:
        run_baseline()
    name = "new" if args.variant == "new" else f"new_{args.variant}"
    if heldout:
        name = "heldout" if args.variant == "new" else f"heldout_{args.variant}"
    out_path = RES / f"{name}_outputs.jsonl"
    if args.reuse_new and out_path.exists():
        new_outs = load_outputs(out_path)
    else:
        print(f"running engine variant '{args.variant}' on {len(recs)} messages ...")
        new_outs = run_new(recs, args.variant)
        out_path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in new_outs), encoding="utf-8")
    targets = [(name, new_outs)]
    if not heldout:
        base_by_id = {o["id"]: o for o in load_outputs(RES / "baseline_outputs.jsonl")}
        targets.insert(0, ("baseline", [base_by_id[r["id"]] for r in recs]))

    reps = []
    for nm, outs in targets:
        print(f"scoring {nm} ...", flush=True)
        reps.append(score(nm, recs, outs, not args.no_judge, args.judge_model))
    label_mode = "raw" if args.raw_labels else "corrected"
    suffix = "_raw" if args.raw_labels else ""
    for r in reps:
        items = r.pop("_items")
        (RES / f"{r['engine']}{suffix}_report.json").write_text(json.dumps({**r, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    md = comparison_md(reps, label_mode)
    (RES / (f"{name}_summary.md" if heldout else f"comparison{suffix}.md")).write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
