"""面積 (part3) 和節點數 (part0) 在同一電路內到底多像?
用法: python check_node_area.py     (需先跑過 analyze_ops.py, 讀 results_ops\\beta_*.csv)

1. 同一電路內, 1500 條序列的 part0 / part3 / part4 / part2 的 Spearman 相關
2. 每個電路中, 『七個操作對節點數的效果』與『對面積的效果』兩組係數的相關
   (高 = 操作影響節點數和面積的方式相同; 低 = 面積多了映射階段才有的資訊)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

D = Path("openabc_data") / "root" / "OPENABC2_DATASET"
RES = Path("results_ops")
stat = pickle.load(open(D / "synthesisStatistics.pickle", "rb"))


def sp(a, b):
    return sps.spearmanr(a, b)[0] if a.std() > 0 and b.std() > 0 else np.nan


rows = []
for c, v in stat.items():
    p0, p2, p3, p4 = (np.asarray(v[k], float) for k in (0, 2, 3, 4))
    rows.append((c, sp(p0, p3), sp(p0, p4), sp(p0, p2), sp(p3, p4)))
df = pd.DataFrame(rows, columns=["circuit", "節點數~面積", "節點數~延遲", "節點數~層數", "面積~延遲"]).set_index("circuit")
print("=" * 60)
print("1. 同一電路內的 Spearman 相關 (1500 條序列)")
print("=" * 60)
print(df.round(3).to_string())
print("\n各欄平均 / 中位數 / 最小 / 最大:")
print(df.agg(["mean", "median", "min", "max"]).round(3).to_string())

print("\n" + "=" * 60)
print("2. 『操作對節點數的效果』與『操作對面積的效果』 (7 個操作的係數向量) 的相關")
print("=" * 60)
b0 = pd.read_csv(RES / "beta_0.csv", index_col=0)
b3 = pd.read_csv(RES / "beta_3.csv", index_col=0)
common = b0.index.intersection(b3.index)
r = pd.Series({c: np.corrcoef(b0.loc[c], b3.loc[c])[0, 1] for c in common})
print(r.round(3).to_string())
print(f"\n平均 {r.mean():.3f}, 中位數 {r.median():.3f}, 最小 {r.min():.3f}, 最大 {r.max():.3f}")
print("平均係數向量 (跨電路平均):")
print(pd.DataFrame({"節點數": b0.loc[common].mean(), "面積": b3.loc[common].mean()}).round(3).to_string())
