import urllib.request, urllib.parse, xml.etree.ElementTree as ET, json, time, sys

QUERIES = [
 "large language model tool use survey",
 "LLM tool learning foundation models",
 "large language models as tool makers",
 "LLM tool creation making tools",
 "tool retrieval API selection large language model",
 "tool hallucination language model agents",
 "benchmark tool calling function calling LLM",
 "LLM agent API bank tool benchmark",
 "self-generated tools reusable skills LLM agent",
 "Model Context Protocol tools agents",
 "LLM affordance tool design human computer",
 "simulated tool environment LLM agent evaluation",
 "program synthesis abstraction library learning",
 "LLM tool augmented reasoning",
]

def q(query, n=25):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": f"all:{query}", "start": 0, "max_results": n,
        "sortBy": "relevance", "sortOrder": "descending"})
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(data).findall("a:entry", ns):
        out.append({
            "id": e.find("a:id", ns).text.split("/abs/")[-1],
            "title": " ".join(e.find("a:title", ns).text.split()),
            "published": e.find("a:published", ns).text[:10],
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)][:6],
            "abstract": " ".join(e.find("a:summary", ns).text.split()),
            "query": query,
        })
    return out

all_p = {}
for query in QUERIES:
    try:
        for p in q(query):
            all_p.setdefault(p["id"], p)
        print(f"[ok] {query}: total unique {len(all_p)}", file=sys.stderr)
    except Exception as ex:
        print(f"[err] {query}: {ex}", file=sys.stderr)
    time.sleep(3)

json.dump(list(all_p.values()), open("code/arxiv_candidates.json", "w"), indent=1)
print(f"TOTAL {len(all_p)}")
