# writeback.py — 将 PageRank/Louvain/Node2Vec 结果并发写回 TuGraph
# 用法: python writeback.py
import csv
import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "http://123.56.57.36:7070"
TOKEN = Path(r"C:\Users\20536\tugraph-coursework\docs\token.txt").read_text().strip()
RESULTS = Path(r"C:\Users\20536\tugraph-gda\data\results")

print("加载算法结果...")
pagerank = {}
with open(RESULTS / "pagerank.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        pagerank[r["name"]] = float(r["pagerank"])
community = {}
with open(RESULTS / "community.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        community[r["name"]] = int(r["community"])
emb = {}
with open(RESULTS / "embeddings.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        emb[r["name"]] = r["emb"]
print(f"pagerank: {len(pagerank)}, community: {len(community)}, emb: {len(emb)}")

names = sorted(set(pagerank) & set(community) & set(emb))
print(f"待写回节点: {len(names)}")


def set_node(name):
    pr = f"{pagerank[name]:.10f}"
    cm = community[name]
    em = emb[name]
    script = (f"MATCH (n:Subreddit {{name: {json.dumps(name)}}}) "
              f"SET n.pagerank = {pr}, n.community = {cm}, n.emb = {json.dumps(em)}")
    req = urllib.request.Request(
        f"{BASE}/cypher",
        data=json.dumps({"script": script, "graph": "reddit"}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
        if "error_message" in d:
            return (name, False, d["error_message"][:80])
        return (name, True, "")
    except urllib.error.HTTPError as e:
        return (name, False, f"HTTP {e.code}")
    except Exception as e:
        return (name, False, str(e)[:80])


t0 = time.time()
done = 0
fails = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(set_node, n) for n in names]
    for fut in as_completed(futs):
        name, ok, err = fut.result()
        done += 1
        if not ok:
            fails += 1
            if fails <= 5:
                print(f"  失败: {name} {err}")
        if done % 8000 == 0:
            print(f"  {done}/{len(names)} ({time.time() - t0:.0f}s, 失败 {fails})")
print(f"完成: {done} 成功 {done - fails} 失败 {fails} 用时 {time.time() - t0:.0f}s")
