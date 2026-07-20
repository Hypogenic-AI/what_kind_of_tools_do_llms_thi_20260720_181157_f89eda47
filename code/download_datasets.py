import os, json, traceback
from datasets import load_dataset

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")

def save(name, ds, sample_n=10):
    d = f"datasets/{name}"; os.makedirs(d, exist_ok=True)
    ds.save_to_disk(d + "/hf")
    try:
        split = list(ds.keys())[0] if hasattr(ds, "keys") else None
        rows = (ds[split] if split else ds).select(range(min(sample_n, len(ds[split] if split else ds))))
        json.dump([{k:str(v)[:1200] for k,v in r.items()} for r in rows],
                  open(d+"/samples.json","w"), indent=1)
    except Exception as e: print("   sample fail", e)
    print(f"[SAVED] {name} -> {d}")

JOBS = [
 # (local name, hf id, config, split-or-None, subset size)
 ("apibench_gorilla","gorilla-llm/APIBench",None,None,None),
 ("api_bank","liminghao1630/API-Bank",None,None,None),
 ("toolace","Team-ACE/ToolACE",None,"train",None),
 ("hermes_function_calling","NousResearch/hermes-function-calling-v1","func_calling","train",None),
 ("xlam_function_calling_60k","Salesforce/xlam-function-calling-60k",None,"train",None),
 ("bfcl","gorilla-llm/Berkeley-Function-Calling-Leaderboard",None,None,None),
 ("gsm8k","openai/gsm8k","main",None,None),
 ("math500","HuggingFaceH4/MATH-500",None,None,None),
 ("humaneval","openai/openai_humaneval",None,None,None),
 ("mmlu_pro","TIGER-Lab/MMLU-Pro",None,None,None),
 ("swebench_verified","princeton-nlp/SWE-bench_Verified",None,None,None),
 ("wildbench","allenai/WildBench","v2",None,None),
 ("gaia","gaia-benchmark/GAIA","2023_all",None,None),
]
for name, hid, cfg, split, n in JOBS:
    if os.path.exists(f"datasets/{name}/hf"): print(f"[skip] {name}"); continue
    try:
        ds = load_dataset(hid, cfg) if split is None else load_dataset(hid, cfg, split=split)
        if split is not None:
            from datasets import DatasetDict; ds = DatasetDict({split: ds})
        save(name, ds)
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")
