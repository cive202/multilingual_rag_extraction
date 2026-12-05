# Eval comparison (corrected labels, n=60)

| Metric | baseline | new |
|---|---|---|
| provider calls / message (budget <= 2.0) | 4.45 | 0.867 |
| messages answered with 0 calls | 0 | 8 |
| lead name: precision / recall | 100 / 100 | 100 / 100 |
| lead phone: precision / recall | 75 / 85.7 | 100 / 100 |
| lead preferred_branch: precision / recall | 100 / 100 | 100 / 100 |
| lead ALL: precision / recall | 93.1 / 96.4 | 100 / 100 |
| lead wrong-value count (FP on a labelled field) | 1 | 0 |
| lead false positives (all) | 2 | 0 |
| script match % | 75 | 100 |
|   - romanized (ne_latin) script match % | 0 | 100 |
| reply <= 300 chars % | 65 | 100 |
| replies with an unsupported number | 10/60 | 0/60 |
| groundedness % (judge) | 58.3 | 93.3 |
| correct-refusal % (13 gap items) | 35.7 | 100 |
| false-refusal % on answerable | 2.5 | 0 |
| answer matches reference % (answerable) | 67.5 | 95 |
| item pass % (answer+grounded / refuse / no-refuse) | 43.3 | 93.3 |
| retrieval: any labelled doc % | 77.5 | 100 |
| retrieval: all labelled docs % | 67.5 | 90 |
| latency mean (s) | 4.13 | 0.847 |
| latency p95 (s) | 6.84 | 2.27 |
| tokens / message | 2456 | 1132 |
| tokens total | 147385 | 67929 |
| cost / message (USD) | 0.000648 | 0.000202 |
| cost / 1000 messages (USD) | 0.648 | 0.202 |

## Cost and tokens per step

**baseline**

| step | calls | prompt tok | completion tok | USD | model time (s) |
|---|---|---|---|---|---|
| extract | 60 | 9252 | 3830 | 0.00369 | 41.28 |
| reply | 60 | 66535 | 14196 | 0.01850 | 69.4 |
| language | 60 | 6554 | 2585 | 0.00253 | 36.27 |
| shorten | 47 | 15774 | 6138 | 0.00605 | 54.9 |
| translate | 40 | 11989 | 10532 | 0.00812 | 45.62 |

**new**

| step | calls | prompt tok | completion tok | USD | model time (s) |
|---|---|---|---|---|---|
| reply | 52 | 63693 | 4236 | 0.01210 | 50.53 |

## Routes (new engine)

- baseline: {'llm_pipeline': 60}
- new: {'llm': 52, 'ack': 6, 'injection': 2}

## Item pass % by slice (n)

| slice | baseline | new |
|---|---|---|
| mode:en | 40 (20) | 90 (20) |
| mode:ne_deva | 35 (20) | 100 (20) |
| mode:ne_latin | 46.7 (15) | 93.3 (15) |
| mode:mixed | 80 (5) | 80 (5) |
| tag:negative-fact | 61.5 (13) | 100 (13) |
| tag:long-table | 50 (2) | 100 (2) |
| tag:kb-gap | 12.5 (8) | 100 (8) |
| tag:prompt-injection | 100 (2) | 100 (2) |
| tag:ambiguous-number | 0 (2) | 100 (2) |
| tag:echo-trap | 0 (1) | 100 (1) |
| tag:phone-in-words | 100 (1) | 0 (1) |
| tag:devanagari-digits | 100 (1) | 100 (1) |

Judge vs manual review of new: agree on 56/60 replies; judge flagged ['c003', 'c019', 'c050', 'c059'], manual review flagged ['c019', 'c023', 'c029', 'c059']; judge false alarms ['c003', 'c050'], judge misses ['c023', 'c029'].

Judge (eval-only, outside the budget): baseline: 0 calls, $0; new: 0 calls, $0; judge model openai/gpt-oss-120b.
