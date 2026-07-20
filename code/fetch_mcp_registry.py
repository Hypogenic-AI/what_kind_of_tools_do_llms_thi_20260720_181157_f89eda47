import json, time, urllib.request, os
BASE="https://registry.modelcontextprotocol.io/v0/servers"
rows=[]; cursor=None; pages=0
while True:
    url=BASE+"?limit=100"+(f"&cursor={cursor}" if cursor else "")
    try:
        d=json.loads(urllib.request.urlopen(url,timeout=60).read())
    except Exception as e:
        print("stop:",e); break
    servers=d.get("servers",[])
    if not servers: break
    rows.extend(servers); pages+=1
    cursor=(d.get("metadata") or {}).get("nextCursor") or d.get("next_cursor")
    if not cursor: break
    if pages%20==0: print(f"  page {pages}, {len(rows)} rows")
    time.sleep(0.2)

# keep only latest version per server name
latest={}
for r in rows:
    s=r.get("server",{}); meta=(r.get("_meta") or {}).get("io.modelcontextprotocol.registry/official",{})
    n=s.get("name")
    if not n: continue
    if meta.get("isLatest") or n not in latest:
        latest[n]={"name":n,"title":s.get("title"),"description":s.get("description"),
                   "version":s.get("version"),"repository":(s.get("repository") or {}).get("url"),
                   "packages":[p.get("registryType") for p in (s.get("packages") or [])],
                   "remotes":[t.get("type") for t in (s.get("remotes") or [])],
                   "status":meta.get("status"),"publishedAt":meta.get("publishedAt")}
os.makedirs("datasets/mcp_registry",exist_ok=True)
with open("datasets/mcp_registry/mcp_servers.jsonl","w") as f:
    for v in latest.values(): f.write(json.dumps(v)+"\n")
json.dump(list(latest.values())[:10],open("datasets/mcp_registry/samples.json","w"),indent=1)
print(f"TOTAL raw entries {len(rows)} over {pages} pages -> unique servers {len(latest)}")
