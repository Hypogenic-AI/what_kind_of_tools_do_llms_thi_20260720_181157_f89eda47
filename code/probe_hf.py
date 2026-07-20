from huggingface_hub import HfApi
api = HfApi()
CANDS = [
 # tool / API catalogs
 "Salesforce/xlam-function-calling-60k","gorilla-llm/Berkeley-Function-Calling-Leaderboard",
 "ToolBench/ToolBench","stabletoolbench/ToolBench","gorilla-llm/APIBench",
 "shishirpatil/gorilla","zhicheng-lee/MetaTool","Yifan-Song793/MetaTool",
 "ToolBench/tooleval","AgentOps-AI/mcp-servers","MCP-Bench/mcp","Nutanix/api-bank",
 "liminghao1630/API-Bank","xlam/xlam","Team-ACE/ToolACE","ibm-research/API-BLEND",
 "hkust-nlp/ToolQA","nexusflow/NexusRaven","NousResearch/hermes-function-calling-v1",
 # problem corpora
 "allenai/WildChat-1M","lmsys/lmsys-chat-1m","gaia-benchmark/GAIA","openai/gsm8k",
 "HuggingFaceH4/MATH-500","openai/openai_humaneval","cais/mmlu","google/bigbench",
 "TIGER-Lab/MMLU-Pro","princeton-nlp/SWE-bench_Verified","allenai/WildBench",
 "microsoft/orca-agentinstruct-1M-v1","THUDM/AgentInstruct",
]
for d in CANDS:
    try:
        info = api.dataset_info(d, files_metadata=False)
        print(f"[OK]   {d:55s} downloads={info.downloads or 0:>9} gated={info.gated}")
    except Exception as e:
        print(f"[--]   {d:55s} {type(e).__name__}")
