# algorithms.py — Reddit 超链接网络的图算法计算
# 输出: data/results/pagerank.csv, community.csv, embeddings.csv
# 用法: python algorithms.py
import csv
import random
from pathlib import Path

import community as community_louvain
import networkx as nx
from gensim.models import Word2Vec

DATA = Path(r"C:\Users\20536\tugraph-gda\data\tugraph")
OUT = Path(r"C:\Users\20536\tugraph-gda\data\results")
OUT.mkdir(exist_ok=True)

print("=== 1. 构建有向图 ===")
G = nx.DiGraph()
with open(DATA / "hyperlink_edges.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        G.add_edge(row["src"], row["dst"], sentiment=int(row["sentiment"]))
print(f"节点: {G.number_of_nodes()}, 边: {G.number_of_edges()}")

print("=== 2. PageRank(影响力分析) ===")
pr = nx.pagerank(G, alpha=0.85, max_iter=100, tol=1e-6)
with open(OUT / "pagerank.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "pagerank"])
    for name, score in sorted(pr.items(), key=lambda kv: -kv[1]):
        w.writerow([name, f"{score:.10f}"])
print("Top10 PageRank:")
for name, s in sorted(pr.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {name}: {s:.6f}")

print("=== 3. Louvain 社区发现(无向化) ===")
UG = G.to_undirected()
# Louvain 在连通分量上分别计算,避免不连通图报错
partition = {}
for comp in nx.connected_components(UG):
    sub = UG.subgraph(comp)
    if len(sub) < 2:
        for n in comp:
            partition[n] = -1
        continue
    part = community_louvain.best_partition(sub, random_state=42)
    for n, c in part.items():
        partition[n] = c
n_comm = len(set(partition.values()))
with open(OUT / "community.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "community"])
    for name, c in partition.items():
        w.writerow([name, c])
comm_sizes = {}
for c in partition.values():
    comm_sizes[c] = comm_sizes.get(c, 0) + 1
print(f"社区数: {n_comm}, 最大社区: {max(comm_sizes.values())} 节点")

print("=== 4. Node2Vec 节点嵌入(64 维) ===")
random.seed(42)
adj = {n: list(G.successors(n)) + list(G.predecessors(n)) for n in G.nodes()}
walks = []
WALKS_PER_NODE, WALK_LEN = 10, 80
for n in G.nodes():
    for _ in range(WALKS_PER_NODE):
        walk = [n]
        cur = n
        for _ in range(WALK_LEN - 1):
            nbrs = adj.get(cur)
            if not nbrs:
                break
            cur = random.choice(nbrs)
            walk.append(cur)
        walks.append([str(w) for w in walk])
print(f"随机游走条数: {len(walks)}")
model = Word2Vec(walks, vector_size=64, window=10, min_count=1, sg=1,
                 workers=4, epochs=5, seed=42)
with open(OUT / "embeddings.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "emb"])
    for n in G.nodes():
        vec = model.wv[str(n)]
        w.writerow([n, ",".join(f"{v:.6f}" for v in vec)])
print(f"嵌入维度: 64, 覆盖节点: {len(model.wv)}")
print("全部算法计算完成。")
