"""檢查 mem_ctrl 的原始 AND 數問題，並做敏感度分析。
用法: python check_mem.py   (在 graph_project 資料夾, 需 features.csv)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path("openabc_data")
D = ROOT / "root" / "OPENABC2_DATASET"
feat = pd.read_csv("features.csv", encoding="utf-8-sig").set_index("circuit")
orig = pickle.load(open(D / "origAIGNodesDict.pickle", "rb"))
stat = pickle.load(open(D / "synthesisStatistics.pickle", "rb"))

print("=" * 60)
print("1. 所有電路: features 的 n_and vs 原始 AND 數 vs 合成後 AND 數")
print("=" * 60)
rows = []
for c in feat.index:
    a = np.asarray(stat[c][0], float)
    rows.append((c, feat.loc[c, "n_and"], orig[c], a.min(), a.mean(), a.max()))
t = pd.DataFrame(rows, columns=["circuit", "feat_n_and", "orig_dict", "after_min", "after_mean", "after_max"]).set_index("circuit")
t["差異(feat-orig)"] = t.feat_n_and - t.orig_dict
t["after_max>orig?"] = t.after_max > t.orig_dict
print(t.round(1).to_string())

c = "mem_ctrl"
a = np.asarray(stat[c][0], float)
print("\n" + "=" * 60)
print("2. mem_ctrl 兩種分母的平均減少率")
print("=" * 60)
print(f"以 orig dict ({orig[c]:.0f}) 為分母: {1 - a.mean() / orig[c]:.4f}")
print(f"以 features n_and ({feat.loc[c, 'n_and']:.0f}) 為分母: {1 - a.mean() / feat.loc[c, 'n_and']:.4f}")

print("\n" + "=" * 60)
print("3. 敏感度分析: 關鍵特徵的 Spearman rho (對平均節點數減少率)")
print("=" * 60)


def mean_red(denom):
    return pd.Series({k: 1 - np.asarray(stat[k][0], float).mean() / denom[k] for k in feat.index})


den_orig = {k: float(orig[k]) for k in feat.index}
den_feat = {k: float(feat.loc[k, "n_and"]) for k in feat.index}
keys = ["po_mean_level", "fanout4_ratio", "fanout_mean", "depth"]
out = []
for name, y, drop in [
    ("原本 (orig 分母, 27 個)", mean_red(den_orig), False),
    ("改用 feat n_and 分母 (27 個)", mean_red(den_feat), False),
    ("排除 mem_ctrl (26 個)", mean_red(den_orig), True),
]:
    yy = y.drop("mem_ctrl") if drop else y
    ff = feat.drop("mem_ctrl") if drop else feat
    row = {"設定": name}
    for k in keys:
        row[k] = sps.spearmanr(ff[k], yy.loc[ff.index])[0]
    out.append(row)
print(pd.DataFrame(out).set_index("設定").round(3).to_string())
print("\n若三列的 rho 差不多，代表結論不受 mem_ctrl 影響。")
