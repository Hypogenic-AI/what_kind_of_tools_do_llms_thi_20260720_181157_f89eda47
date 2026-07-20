import os, json
from huggingface_hub import snapshot_download

for name, repo in [("bfcl","gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
                   ("api_bank","liminghao1630/API-Bank")]:
    try:
        p = snapshot_download(repo_id=repo, repo_type="dataset",
                              local_dir=f"datasets/{name}/raw")
        n = sum(len(f) for _,_,f in os.walk(p))
        print(f"[SAVED] {name} raw files={n} -> datasets/{name}/raw")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:180]}")

# WildChat: real user problems, streamed subset
try:
    from datasets import load_dataset
    os.makedirs("datasets/wildchat_subset", exist_ok=True)
    it = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    rows = []
    for i, r in enumerate(it):
        if len(rows) >= 20000: break
        if r.get("language") != "English" or r.get("turn", 0) < 1: continue
        first = next((m["content"] for m in r["conversation"] if m["role"]=="user"), None)
        if not first or not (40 <= len(first) <= 4000): continue
        rows.append({"conversation_hash": r.get("conversation_hash"), "model": r.get("model"),
                     "turn": r.get("turn"), "first_user_turn": first})
    with open("datasets/wildchat_subset/wildchat_en_20k.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r)+"\n")
    json.dump(rows[:10], open("datasets/wildchat_subset/samples.json","w"), indent=1)
    print(f"[SAVED] wildchat_subset n={len(rows)}")
except Exception as e:
    print(f"[FAIL] wildchat: {type(e).__name__}: {str(e)[:200]}")
