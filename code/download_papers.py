import json, re, os, time, urllib.request, sys

CURATED = [
# --- canonical foundations (tool use) ---
"2302.04761","2210.03629","2304.08354","2405.17935","2409.18807","2604.08224",
"2307.16789","2305.15334","2306.05301","2303.17580","2304.09842","2303.09014",
"2308.00675","2401.06201","2305.18752",
# --- TOOL CREATION / TOOL MAKING (core to hypothesis) ---
"2305.17126","2305.14318","2309.17428","2401.12869","2510.07768","2505.21413",
"2501.16945","2506.19998","2509.11626","2603.22148","2607.08010","2006.08381",
"2211.16605","2106.11053","2405.17514",
# --- imagined / hypothesized tools, tool-space priors ---
"2403.04746","2510.19791","2310.03128","2605.00737","2601.05214","2606.20023",
# --- tool retrieval / selection ---
"2607.05441","2503.01763","2405.16089","2412.03573","2507.00487","2604.05333",
"2604.14951","2512.17052",
# --- benchmarks / evaluation ---
"2304.08244","2306.13304","2406.12045","2408.04682","2403.07714","2308.03688",
"2402.15491","2409.03797","2602.11224","2605.21404","2607.09711","2604.05404",
# --- skills = LLM-authored tools ---
"2602.20867","2602.12430","2607.09065","2606.26669","2603.18743","2606.01139",
"2605.19362","2604.20987",
# --- MCP / tool interface design ---
"2508.07575","2602.14878","2505.02279","2603.13417","2505.06416","2507.10593",
# --- misc relevant ---
"2402.04253","2309.15817","2305.16291","2411.07228","2504.15546",
]

meta = {}
for f in ["code/arxiv_candidates.json","code/arxiv_canonical.json"]:
    for p in json.load(open(f)):
        meta[p["id"].split("v")[0]] = p

def slug(t):
    return re.sub(r"[^a-z0-9]+","_",t.lower()).strip("_")[:55]

os.makedirs("papers", exist_ok=True)
records, missing = [], []
for aid in CURATED:
    m = meta.get(aid)
    title = m["title"] if m else aid
    fn = f"papers/{aid}_{slug(title)}.pdf"
    if os.path.exists(fn) and os.path.getsize(fn) > 20000:
        records.append({**(m or {"id":aid,"title":title}), "file":fn}); continue
    ok = False
    for url in [f"https://arxiv.org/pdf/{aid}", f"http://export.arxiv.org/pdf/{aid}"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"research-bot/1.0 (mailto:chicagohailab@gmail.com)"})
            data = urllib.request.urlopen(req, timeout=120).read()
            if data[:4] == b"%PDF" and len(data) > 20000:
                open(fn,"wb").write(data); ok = True; break
        except Exception as e:
            print(f"  retry {aid}: {e}", file=sys.stderr)
        time.sleep(2)
    if ok:
        print(f"[ok] {aid} {len(data)//1024}KB {title[:60]}")
        records.append({**(m or {"id":aid,"title":title}), "file":fn})
    else:
        print(f"[MISS] {aid} {title[:60]}"); missing.append(aid)
    time.sleep(1.5)

json.dump(records, open("code/downloaded_papers.json","w"), indent=1)
print(f"\nDOWNLOADED {len(records)}  MISSING {len(missing)}: {missing}")
