"""Groq chat client shared by the baseline, the new engine and the eval judge.

Every billed request is recorded on a Meter with its step name, so cost and latency
can be attributed per step instead of summed into one number.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

ROOT = Path(__file__).parent
URL = "https://api.groq.com/openai/v1/chat/completions"

# USD per 1M tokens (input, output). Groq list prices at time of writing; edit here if they move.
PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}


def load_env() -> dict[str, str]:
    env = dict(os.environ)
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("\"'"))
    return env


ENV = load_env()
MODEL = ENV.get("GROQ_MODEL") or "openai/gpt-oss-120b"
JUDGE_MODEL = ENV.get("GROQ_JUDGE_MODEL") or "openai/gpt-oss-20b"


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (prompt_tokens * pin + completion_tokens * pout) / 1e6


@dataclass
class Meter:
    """Per-message record of every billed call."""
    calls: list[dict] = field(default_factory=list)
    wait_s: float = 0.0          # time spent waiting out provider rate limits (free-tier artefact, not model latency)

    def add(self, **rec) -> None:
        self.calls.append(rec)

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def latency(self) -> float:
        return sum(c["latency_s"] for c in self.calls)


class _Keys:
    """Round-robin over every GROQ_API_KEY*; skip keys that 401; park keys that 429 until they recover."""

    def __init__(self) -> None:
        self.keys = [v for k, v in sorted(ENV.items()) if k.startswith("GROQ_API_KEY") and v.startswith("gsk_")]
        self.dead: set[str] = set()
        self.blocked: dict[tuple[str, str], float] = {}     # (key, model) -> monotonic time it is usable again
        self.i = 0
        self.lock = threading.Lock()

    def next(self, model: str) -> tuple[str | None, float]:
        """(key, 0) if one is usable now, else (None, seconds to wait)."""
        with self.lock:
            live = [k for k in self.keys if k not in self.dead]
            if not live:
                raise RuntimeError("no working GROQ_API_KEY* in .env")
            now = time.monotonic()
            for _ in range(len(live)):
                self.i += 1
                k = live[self.i % len(live)]
                if self.blocked.get((k, model), 0) <= now:
                    return k, 0.0
            return None, max(0.05, min(self.blocked.get((k, model), 0) for k in live) - now)

    def block(self, key: str, model: str, seconds: float) -> None:
        with self.lock:
            self.blocked[(key, model)] = time.monotonic() + seconds

    def kill(self, key: str) -> None:
        with self.lock:
            self.dead.add(key)


_keys = _Keys()


def chat(messages: list[dict], *, step: str, meter: Meter | None = None, model: str | None = None,
         temperature: float = 0.0, max_tokens: int = 700, reasoning_effort: str = "low",
         json_mode: bool = False, max_wait_s: float = 600.0) -> str:
    model = model or MODEL
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "reasoning_effort": reasoning_effort}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        key, wait = _keys.next(model)
        if key is None:
            time.sleep(wait)
            if meter is not None:
                meter.wait_s += wait
            continue
        t0 = time.perf_counter()
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=90)
        except requests.RequestException:
            time.sleep(1)
            if meter is not None:
                meter.wait_s += 1
            continue
        dt = time.perf_counter() - t0
        if r.status_code == 401:
            _keys.kill(key)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            # not billed. Park this key for as long as the provider says, try the next one.
            try:
                ra = float(r.headers.get("retry-after", "") or 0)
            except ValueError:
                ra = 0.0
            _keys.block(key, model, min(max(ra, 2.0), 60.0))
            if meter is not None:
                meter.wait_s += dt
            continue
        if r.status_code != 200:
            raise RuntimeError(f"groq {r.status_code}: {r.text[:300]}")
        data = r.json()
        u = data.get("usage", {})
        text = (data["choices"][0]["message"].get("content") or "").strip()
        if meter is not None:
            meter.add(step=step, model=model, prompt_tokens=u.get("prompt_tokens", 0),
                      completion_tokens=u.get("completion_tokens", 0), latency_s=dt)
        return text
    raise RuntimeError("groq: retries exhausted")
