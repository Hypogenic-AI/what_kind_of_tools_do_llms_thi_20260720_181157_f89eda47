"""
Thin, cached, retrying OpenRouter client shared by every experiment stage.

Caching is keyed on (model, messages, temperature, max_tokens, json_mode) so the whole pipeline is
resumable and re-running an analysis never re-bills. Cache lives in .cache/llm/.
"""
import hashlib
import json
import os
import threading

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, ".cache", "llm")
os.makedirs(CACHE_DIR, exist_ok=True)

_client = OpenAI(base_url="https://openrouter.ai/api/v1",
                 api_key=os.environ["OPENROUTER_KEY"], timeout=240.0, max_retries=0)

_lock = threading.Lock()
USAGE = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}

# Six independent model families. Cross-family agreement is the core of the convergence analysis:
# two checkpoints from one lab share training data and would inflate apparent consensus.
PROPOSER_MODELS = [
    ("gpt-5",       "openai/gpt-5"),
    ("claude-4.5",  "anthropic/claude-sonnet-4.5"),
    ("gemini-2.5",  "google/gemini-2.5-pro"),
    ("qwen3-235b",  "qwen/qwen3-235b-a22b-2507"),
    ("kimi-k2",     "moonshotai/kimi-k2-0905"),
    ("deepseek-3.1", "deepseek/deepseek-chat-v3.1"),
    ("llama4-mav",  "meta-llama/llama-4-maverick"),
]
FAMILY = {"gpt-5": "openai", "claude-4.5": "anthropic", "gemini-2.5": "google",
          "qwen3-235b": "qwen", "kimi-k2": "moonshot", "deepseek-3.1": "deepseek",
          "llama4-mav": "meta"}


# The available Cohere key is a Trial key, hard-capped at 20 requests/minute. Without a limiter the
# worker pool just generates 429s, which tenacity then retries -- burning quota to make no progress.
# A process-wide token bucket paces requests so essentially every call succeeds first time.
#
# Measured empirically against this key: a single-threaded caller that sleeps 4 s between requests
# gets 8/8 successes with ZERO 429s. That sleep came AFTER the call, so true start-to-start spacing
# was latency + 4 s ~= 9 s (~6/min); the gate is set to 9 s to reproduce exactly that. At a 4 s gate
# calls started every ~5 s, which tripped the limiter and lost far more time to retries than the
# extra spacing costs.
#
# An earlier version added a "penalty" that stalled the pool for a full 60 s window whenever a 429
# appeared. That was counterproductive: a single stray 429 stalled everything, tenacity retried,
# the retry stalled again, and throughput collapsed to ~1 call/minute -- six times WORSE than
# simply pacing. The lesson is to pace conservatively and let ordinary exponential-backoff retry
# handle the rare rejection, rather than adding a second, coarser backoff on top of it.
_COHERE_MIN_INTERVAL = 9.0
_cohere_gate = threading.Lock()
_cohere_next = [0.0]


def _cohere_wait():
    import time
    while True:
        with _cohere_gate:
            now = time.monotonic()
            if now >= _cohere_next[0]:
                _cohere_next[0] = max(now, _cohere_next[0]) + _COHERE_MIN_INTERVAL
                return
            sleep_for = _cohere_next[0] - now
        time.sleep(min(sleep_for, 5.0))


def _cohere_call(model, messages, temperature, max_tokens, json_mode):
    """Cohere v2 chat. Used for the held-out judge models.

    Cohere is deliberately NOT in the proposer pool, so judgements come from a family with no stake
    in the proposals it is grading -- stronger than the original plan of using a proposer as judge.
    """
    import requests
    _cohere_wait()
    body = {"model": model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = requests.post("https://api.cohere.com/v2/chat",
                      headers={"Authorization": f"Bearer {os.environ['COHERE_API_KEY']}",
                               "Content-Type": "application/json"},
                      json=body, timeout=240)
    if r.status_code != 200:
        raise RuntimeError(f"cohere {r.status_code}: {r.text[:200]}")
    d = r.json()
    parts = d.get("message", {}).get("content", []) or []
    txt = "".join(p.get("text", "") for p in parts)
    u = (d.get("usage") or {}).get("tokens", {}) or {}
    return txt, int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)


def _key(model, messages, temperature, max_tokens, json_mode):
    blob = json.dumps([model, messages, temperature, max_tokens, json_mode], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:40]


@retry(wait=wait_exponential(min=2, max=90), stop=stop_after_attempt(5),
       retry=retry_if_exception_type(Exception), reraise=True)
def _call(model, messages, temperature, max_tokens, json_mode):
    if model.startswith("cohere/"):
        return _cohere_call(model.split("/", 1)[1], messages, temperature, max_tokens, json_mode)
    kw = {}
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    r = _client.chat.completions.create(model=model, messages=messages,
                                        temperature=temperature, max_tokens=max_tokens, **kw)
    txt = r.choices[0].message.content or ""
    u = getattr(r, "usage", None)
    return txt, (getattr(u, "prompt_tokens", 0) or 0), (getattr(u, "completion_tokens", 0) or 0)


def chat(model, messages, temperature=0.7, max_tokens=1600, json_mode=True):
    """Cached chat completion. Returns the raw string content (or None on hard failure)."""
    k = _key(model, messages, temperature, max_tokens, json_mode)
    fp = os.path.join(CACHE_DIR, k + ".json")
    if os.path.exists(fp):
        try:
            with _lock:
                USAGE["cached"] += 1
            return json.load(open(fp))["content"]
        except Exception:
            pass
    try:
        txt, pt, ct = _call(model, messages, temperature, max_tokens, json_mode)
    except Exception as e:
        with _lock:
            USAGE["errors"] += 1
        print(f"[llm] FAIL {model}: {str(e)[:120]}")
        return None
    with _lock:
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += pt
        USAGE["completion_tokens"] += ct
    json.dump({"model": model, "content": txt}, open(fp, "w"))
    return txt


def parse_json(txt):
    """Tolerant JSON extraction: models occasionally wrap JSON in prose or fences even in JSON mode."""
    if not txt:
        return None
    for cand in (txt, txt.strip().removeprefix("```json").removeprefix("```").removesuffix("```")):
        try:
            return json.loads(cand)
        except Exception:
            pass
    # last resort: first balanced {...} block
    s = txt.find("{")
    while s != -1:
        depth, instr, esc = 0, False, False
        for i in range(s, len(txt)):
            c = txt[i]
            if esc:
                esc = False
                continue
            if c == "\\":
                esc = True
                continue
            if c == '"':
                instr = not instr
            elif not instr:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(txt[s:i + 1])
                        except Exception:
                            break
        s = txt.find("{", s + 1)
    return None
