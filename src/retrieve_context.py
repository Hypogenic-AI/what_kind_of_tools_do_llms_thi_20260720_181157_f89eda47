"""
Build the GAP_FORCED context: for each problem, retrieve the 8 most relevant REAL tools.

These are shown to the model as "tools you already have", so that anything it still proposes is a
gap from its own point of view. Retrieval here is the plain query->tool dense baseline that
ToolDreamer (2510.19791) reports 39.87 NDCG@10 for -- i.e. deliberately the *un*-elicited baseline,
so the gap condition is anchored to what a normal RAG tool-retriever would have surfaced.

Run: python src/retrieve_context.py   (requires results/catalog.jsonl + cached catalog index)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
K = 8


def main():
    cat, cat_name, cat_desc = embed.build_catalog_index()
    corpus = json.load(open(os.path.join(OUT, "corpus.json")))
    print(f"[ctx] embedding {len(corpus)} problems")
    qv = embed.encode([c["text"][:1200] for c in corpus])

    ctx = {}
    for s in range(0, len(qv), 128):
        sim = qv[s:s + 128] @ cat_desc.T
        idx = np.argpartition(-sim, K, axis=1)[:, :K]
        row = np.arange(len(idx))[:, None]
        idx = idx[row, np.argsort(-sim[row, idx], axis=1)]
        for r, ii in enumerate(idx):
            c = corpus[s + r]
            ctx[c["pid"]] = [{"name": cat[i]["name"],
                              "description": cat[i]["description"][:220],
                              "category": cat[i]["category"]} for i in ii]
    json.dump(ctx, open(os.path.join(OUT, "problem_context.json"), "w"), indent=1)
    print(f"[ctx] wrote context for {len(ctx)} problems")
    ex = corpus[0]
    print(f"[ctx] example problem: {ex['text'][:120]}")
    for t in ctx[ex["pid"]][:4]:
        print(f"   - {t['name']}: {t['description'][:90]}")


if __name__ == "__main__":
    main()
