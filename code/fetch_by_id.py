import urllib.request, urllib.parse, xml.etree.ElementTree as ET, json, sys
IDS = """2302.04761 2307.16789 2305.15334 2310.03128 2309.15817 2305.16291 2406.12045
2306.13304 2309.17428 2304.08354 2306.05301 2303.17580 2408.04682 2403.07714 2402.04253
2006.08381 2304.09842 2303.09014 2401.12869 2210.03629 2405.17935 2308.03688 2308.00675
2401.06201 2402.15491 2412.04645 2305.18752""".split()
ns={"a":"http://www.w3.org/2005/Atom"}
url="http://export.arxiv.org/api/query?"+urllib.parse.urlencode({"id_list":",".join(IDS),"max_results":len(IDS)})
data=urllib.request.urlopen(url,timeout=90).read()
out=[]
for e in ET.fromstring(data).findall("a:entry",ns):
    t=e.find("a:title",ns)
    if t is None: continue
    out.append({"id":e.find("a:id",ns).text.split("/abs/")[-1],
      "title":" ".join(t.text.split()),
      "published":e.find("a:published",ns).text[:10],
      "authors":[a.find("a:name",ns).text for a in e.findall("a:author",ns)][:6],
      "abstract":" ".join(e.find("a:summary",ns).text.split()),"query":"canonical"})
json.dump(out,open("code/arxiv_canonical.json","w"),indent=1)
for p in out: print(p["id"], p["published"], p["title"][:100])
