# Take-home: multilingual lead capture and grounded reply, on a budget

**Time: please cap this at five hours.** We mean it. We would much rather read a sharp
partial solution with honest measurement than a complete one that ate your weekend. Tell
us what you would have done with more time — that section of your notes counts.

---

## Scenario

You are building the reply engine for a customer-support chatbot used by small businesses.
The tenant in this exercise is a gym chain in Kathmandu, **Pulse Fitness Nepal**, with three
branches. Its customers write in three modes, often mixing them inside a single sentence:

- **English** — `Is there car parking at the Thamel branch?`
- **Nepali in Devanagari** — `सौना कुन शाखामा छ?`
- **Romanized Nepali** — Nepali typed in Latin letters, with inconsistent spelling:
  `sauna thamel ma cha ki chhaina?`

The business has uploaded a small knowledge base. Your engine has two jobs on every
inbound message, and it has to do both at once:

1. **Answer the question**, grounded strictly in the knowledge base — and say plainly that
   it does not know when the answer is not in there.
2. **Capture lead details** — name, phone number, and the business-defined field
   (`preferred_branch`) — naturally, without interrogating the customer.

## What you are replacing

`baseline.py` is a working implementation in roughly the shape of our real one. It makes
four to five provider calls per message, pastes the entire conversation history into every
prompt, extracts a phone number with a model at `temperature=0.7`, retrieves by keyword
overlap, and sums all token usage for a turn into a single number so that nobody can tell
what any step cost.

Read it, run it, measure it, then replace it with something you would defend in a
production review.

---

## Hard requirements

**1. Budget — average ≤ 2.0 provider calls per inbound message, across the whole set.**

A provider call is any billed HTTP request to a model provider: chat/completion calls,
embedding calls, reranker calls, moderation calls. Going below 1.0 is legitimate if you can
justify the quality you kept.

One-off indexing work (embedding the knowledge base once, building an index, generating
synthetic training pairs) sits **outside** the per-message budget — but report it separately
and say how often it would have to be re-run in production.

**2. Measurement — a runnable eval harness, one command.**

Per run it must report:

| Metric | Notes |
|---|---|
| Lead-field precision and recall | Per field, not just overall. A wrong phone number is worse than a missing one. |
| Answer groundedness | Every claim supported by retrieved context. Say how you measure it. |
| Correct-refusal rate | On the items the knowledge base cannot answer. |
| Language / script match | Did the reply come back in the script the customer used? |
| Latency | Mean **and** p95. |
| Tokens and cost | Total and per message. Attributed per step, not one lump sum. |

If you use a model as a judge, say how you validated the judge. An unvalidated judge is a
number we cannot trust, and "can we trust your numbers" is the single heaviest line in the
grading table below.

**3. Honesty.** When the knowledge base cannot answer, the bot says so. It does not
improvise, and it does not invent prices.

**4. Beat the baseline on quality *and* cost.** Show both numbers, before and after, from
the same harness.

---

## Deliverables

1. **Working code**, with the one command that runs the eval written down.
2. **`NOTES.md`, maximum two pages.** We read this first. Cover:
   - the decisions you made and why;
   - **what you deliberately did not use a model for, and how you justified it with
     numbers** — this is the part we care about most;
   - where your approach breaks;
   - what you would do with another week.
3. **Your eval output, committed** — both the baseline run and your run — so we see the
   actual numbers rather than a claim about them.

## How we weight it

| | Weight | What earns the marks |
|---|---|---|
| Measurement quality | 30% | Can we trust your numbers? Is the harness reusable? Did you measure *before* optimizing? |
| Cost and latency engineering | 25% | A real reduction, with reasoning. Deterministic work where it belongs. |
| Retrieval and multilingual handling | 20% | Does romanized input actually work? How did you verify that rather than assume it? |
| Lead capture quality | 15% | Precision over volume. |
| Communication | 10% | Is `NOTES.md` clear, honest about limitations, and free of padding? |

## What impresses us

- Deleting model calls and proving quality held.
- **Finding a flaw in our labelled data.** It has at least one deliberate problem. Tell us
  what it is, how you found it, and what you did about it.
- Telling us a requirement was wrong and showing why.
- A tight eval harness. It beats a clever prompt every single time.

## What does not

- A framework tour.
- An agent that calls itself recursively.
- A README longer than the code.
- A 95% score you cannot explain.

---

## Ground rules

- **Any provider, any model, any library.** Routing between models is fair game and is part
  of the job. So is using no model at all for a step.
- **The knowledge base in `kb/` is the only source of truth** about this business. Do not
  look up the real-world gym this resembles; there isn't one, it is fabricated for the
  exercise. If `kb/` does not say it, the bot does not know it.
- You do not need to build a UI, a server, a database or a deployment. A library plus a
  harness is exactly right.
- You may change or ignore anything in `baseline.py`, including deleting it — but keep it
  runnable, or keep its recorded output, so your before/after comparison stands up.
- Commit your work in sensible steps. We will read the history.

## Submitting

Push to a Git repository we can read and send us the link, or send a zip. Include `NOTES.md`
and your committed eval output.

Questions about the task are welcome and asking them is not a penalty — reply on the thread
this came in on.
