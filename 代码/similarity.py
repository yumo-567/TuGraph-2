# similarity.py — 用 Node2Vec 嵌入计算社区相似度(嵌入应用示例)
import csv
import numpy as np
from pathlib import Path

RESULTS = Path(r"C:\Users\20536\tugraph-gda\data\results")
names, vecs = [], []
with open(RESULTS / "embeddings.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        names.append(r["name"])
        vecs.append([float(v) for v in r["emb"].split(",")])
M = np.array(vecs)
# 归一化
norm = np.linalg.norm(M, axis=1, keepdims=True)
M = M / norm
print(f"嵌入矩阵: {M.shape}")

queries = ["askreddit", "leagueoflegends", "science", "politics", "aww", "conspiracy"]
for q in queries:
    if q not in names:
        print(f"\n[{q}] 不在节点集中")
        continue
    i = names.index(q)
    sims = M @ M[i]
    order = np.argsort(-sims)
    top = [(names[j], float(sims[j])) for j in order[1:11] if names[j] != q]
    print(f"\n与 [{q}] 最相似的 10 个社区:")
    for n, s in top:
        print(f"  {n}: {s:.4f}")
