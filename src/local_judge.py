"""
Local GPU judge -- a drop-in replacement for the rate-limited hosted judge.

Why this exists
---------------
The only hosted judge key still available (Cohere trial) throttled to ~1 call/minute partway
through the audit, which made the covered-arm control, the taxonomy and the utility ratings
infeasible. A local model has no rate limit, costs nothing, and is fully reproducible.

Model: Mistral-7B-Instruct-v0.3. Chosen because Mistral is NOT one of the seven proposer families,
so the judge still has no stake in the proposals it grades -- the same held-out property that
motivated using Cohere.

Reliability is MEASURED, not assumed: `validate_against_cohere()` scores the local judge on the
126 proposals the (stronger) Cohere judge already adjudicated, and that agreement rate is reported
alongside every local-judge result in REPORT.md.
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache/hf"))
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
_pipe = None


def get_pipe():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float16, device_map="cuda:0",
            attn_implementation="eager")
        model.eval()
        _pipe = (tok, model)
        print(f"[local] loaded {MODEL}")
    return _pipe


# batch_size=2, max_length=2600: eager attention materialises a (batch x heads x L x L) score
# tensor, so memory grows with the SQUARE of prompt length. These GPUs are shared with other jobs,
# and batch 8 x 3500 tokens OOMed. These settings fit in the ~18 GB typically free.
def chat_batch(list_of_messages, max_new_tokens=350, batch_size=2):
    """Greedy decode (temperature 0 equivalent) for a list of chat message lists."""
    import torch
    tok, model = get_pipe()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    out = []
    for s in range(0, len(list_of_messages), batch_size):
        chunk = list_of_messages[s:s + batch_size]
        # Mistral has no system role; fold any system message into the first user turn.
        prompts = []
        for msgs in chunk:
            sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
            usr = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            merged = [{"role": "user", "content": (sys_txt + "\n\n" + usr).strip()}]
            prompts.append(tok.apply_chat_template(merged, tokenize=False,
                                                   add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=2600).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for i in range(len(chunk)):
            txt = tok.decode(gen[i][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out.append(txt)
        if (s // batch_size) % 20 == 0:
            print(f"[local] {min(s+batch_size, len(list_of_messages))}/{len(list_of_messages)}",
                  flush=True)
    return out


def parse_json(txt):
    """Reuse the tolerant extractor from llm.py."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import llm
    return llm.parse_json(txt)


def validate_against_cohere():
    """Agreement between the local judge and the hosted Cohere judge on the overlap.

    This is the number that licenses (or discredits) every other local-judge result. Cohen's kappa
    is reported as well as raw agreement, because the novel/exists split is very unbalanced and raw
    agreement alone would look good even for a judge that always says "novel".
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import audit as A
    OUT = os.path.join(ROOT, "results")
    ref = {}
    fp = os.path.join(OUT, "audit_partial.jsonl")
    if not os.path.exists(fp):
        print("[local] no cohere audit to validate against")
        return None
    for l in open(fp):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if d.get("ok"):
            ref[d["uid"]] = d["verdict"]
    rows = {r["uid"]: r for r in
            (json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl")))}
    uids = [u for u in ref if u in rows]
    print(f"[local] validating on {len(uids)} Cohere-adjudicated proposals")
    msgs = []
    for u in uids:
        r = rows[u]
        msgs.append([{"role": "system", "content": A.SYS},
                     {"role": "user", "content": A.TMPL.format(
                         name=r["name"], description=r["description"],
                         arguments="; ".join(r.get("arguments") or []) or "(none given)",
                         returns=r.get("returns", ""),
                         neighbors=A.fmt_neighbors(r["neighbors"]))}])
    outs = chat_batch(msgs)
    agree, n, both = 0, 0, []
    for u, o in zip(uids, outs):
        d = parse_json(o)
        v = str((d or {}).get("verdict", "")).lower()
        if v not in ("exists", "novel"):
            continue
        n += 1
        agree += (v == ref[u])
        both.append((ref[u], v))
    if not n:
        return None
    # Cohen's kappa
    import numpy as np
    a = np.array([x[0] == "novel" for x in both])
    b = np.array([x[1] == "novel" for x in both])
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    res = {"n_compared": n, "parse_rate": n / len(uids), "raw_agreement": float(po),
           "cohens_kappa": float(kappa),
           "cohere_novel_rate": float(a.mean()), "local_novel_rate": float(b.mean())}
    print("[local] validation:", json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(ROOT, "results", "local_judge_validation.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    validate_against_cohere()
