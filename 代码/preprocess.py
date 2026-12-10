# preprocess.py — Reddit 超链接数据集预处理为 TuGraph 导入格式
# 输入: soc-redditHyperlinks-body.tsv 或 reddit-hyperlinks-title-small.tsv
# 输出: data/tugraph/subreddit_vertices.csv(点文件)
#       data/tugraph/hyperlink_edges.csv(边文件,不含 86 维属性以减小体积)
# 用法: python preprocess.py <输入tsv路径>
import csv
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT_DIR = SRC.parent / "tugraph"
OUT_DIR.mkdir(exist_ok=True)

nodes = set()
n_rows = 0
has_header = False

with open(SRC, "r", encoding="utf-8", newline="") as f:
    reader = csv.reader(f, delimiter="\t")
    first = next(reader, None)
    if first and first[0] == "SOURCE_SUBREDDIT":
        has_header = True
    else:
        f.seek(0)

    with open(OUT_DIR / "hyperlink_edges.csv", "w", encoding="utf-8", newline="") as ef:
        w = csv.writer(ef)
        w.writerow(["src", "dst", "post_id", "ts", "sentiment"])
        for r in reader:
            if len(r) < 5 or not r[0] or not r[1]:
                continue
            src, dst, post_id, ts, senti = r[0], r[1], r[2], r[3], r[4]
            nodes.add(src)
            nodes.add(dst)
            w.writerow([src, dst, post_id, ts, senti])
            n_rows += 1

with open(OUT_DIR / "subreddit_vertices.csv", "w", encoding="utf-8", newline="") as vf:
    w = csv.writer(vf)
    w.writerow(["name"])
    for n in sorted(nodes):
        w.writerow([n])

print(f"输入文件: {SRC.name}  (表头={has_header})")
print(f"边数: {n_rows}")
print(f"节点数(去重): {len(nodes)}")
print(f"输出: {OUT_DIR / 'subreddit_vertices.csv'}, {OUT_DIR / 'hyperlink_edges.csv'}")
