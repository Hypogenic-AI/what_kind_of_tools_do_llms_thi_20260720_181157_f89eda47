import os, json
from huggingface_hub import snapshot_download
for name, repo in [("toolenv_stabletoolbench","stabletoolbench/ToolEnv2404"),
                   ("mcptoolbench_pp","MCPToolBench/MCPToolBenchPP")]:
    try:
        p=snapshot_download(repo_id=repo, repo_type="dataset", local_dir=f"datasets/{name}/raw")
        print(f"[SAVED] {name} -> {p}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:180]}")
