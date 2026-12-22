"""圖結構特徵能否解釋合成操作的效果 -- 主分析腳本

用法 (在 graph_project 資料夾, PyCharm Terminal):
    python analyze.py
需要: numpy pandas scipy matplotlib   (缺的話: python -m pip install -r requirements.txt)

輸入: features.csv、openabc_data\\
輸出: results\\ 資料夾 (csv + png)，終端機會印出重點結果
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("openabc_data")
FEAT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("features.csv")
D = ROOT / "root" / "OPENABC2_DATASET"
OUT = Path("results")
OUT.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ------------------------------------------------------------------ 載入
feat = pd.read_csv(FEAT, encoding="utf-8-sig").set_index("circuit")
orig = pickle.load(open(D / "origAIGNodesDict.pickle", "rb"))
stat = pickle.load(open(D / "synthesisStatistics.pickle", "rb"))
synth = pickle.load(open(ROOT / "synthID2Vec.pickle", "rb"))

circuits = [c for c in feat.index if c in stat and c in orig]
missing = [c for c in feat.index if c not in circuits]
print(f"可用電路 {len(circuits)} 個", f"(缺: {missing})" if missing else "")
feat = feat.loc[circuits]

# 對齊檢查: features 的 n_and 要等於 orig
bad = [c for c in circuits if abs(feat.loc[c, "n_and"] - orig[c]) > 0.5]
print("n_and 與原始 AND 數不一致的電路:", bad if bad else "無")

# 對齊檢查: splits 的 and_count 要等於 stat part0[syn_id]
sp = ROOT / "splits" / "set1" / "train.csv"
if sp.exists():
    df = pd.read_csv(sp)
    ok = sum(int(np.asarray(stat[r.design][0])[int(r.syn_id)] == r.and_count)
             for r in df.itertuples() if r.design in stat)
    print(f"splits 對齊檢查: {ok}/{len(df)} 列一致")

# ------------------------------------------------------------------ 效果指標
# 改善率 = 1 - 合成後 / 合成前 (越大越好)
and_red = {}   # circuit -> (1500,) 節點數減少率
dep_red = {}   # circuit -> (1500,) 層數減少率 (part 2 = lpLen，已對照官方 pickleStatsForML.py)
for c in circuits:
    a = np.asarray(stat[c][0], float)
    and_red[c] = 1.0 - a / float(orig[c])
    d = np.asarray(stat[c][2], float)
    dep_red[c] = 1.0 - d / float(feat.loc[c, "depth"])

circ = pd.DataFrame({
    "mean_and_red": {c: and_red[c].mean() for c in circuits},
    "std_and_red": {c: and_red[c].std() for c in circuits},
    "mean_dep_red": {c: dep_red[c].mean() for c in circuits},
    "std_dep_red": {c: dep_red[c].std() for c in circuits},
})
circ.to_csv(OUT / "circuit_effects.csv")
print("\n=== 各電路的效果概況 (節點數減少率) ===")
print(circ[["mean_and_red", "std_and_red", "mean_dep_red"]].round(4).to_string())

between = circ.mean_and_red.var()
within = np.mean([and_red[c].var() for c in circuits])
print(f"\n電路之間的變異 {between:.6f}  vs  同電路內不同序列的變異 {within:.6f}"
      f"  (比值 {between / within:.1f}x)")
print("-> 比值大代表『換哪個電路』比『換哪條序列』影響大")

# ------------------------------------------------------------------ 特徵
F = feat.copy()
for col in F.columns:  # 偏態大的非負特徵取 log1p
    if F[col].min() >= 0 and sps.skew(F[col]) > 2:
        F[col] = np.log1p(F[col])
fcols = list(F.columns)


def spearman_table(target, partial_on="n_and"):
    rows = []
    ctrl = sps.rankdata(feat[partial_on])
    for col in fcols:
        x = F[col].values
        rho, p = sps.spearmanr(x, target)
        # 控制規模後的偏 Spearman
        rx, ry = sps.rankdata(x), sps.rankdata(target)

        def resid(v):
            b = np.polyfit(ctrl, v, 1)
            return v - np.polyval(b, ctrl)
        ex, ey = resid(rx), resid(ry)
        if ex.std() < 1e-12 or ey.std() < 1e-12:
            prho, pp = np.nan, np.nan
        else:
            prho = np.corrcoef(ex, ey)[0, 1]
            n = len(target)
            t = prho * np.sqrt((n - 3) / max(1e-12, 1 - prho ** 2))
            pp = 2 * sps.t.sf(abs(t), n - 3)
        rows.append((col, rho, p, prho, pp))
    return pd.DataFrame(rows, columns=["feature", "rho", "p", "partial_rho(控規模)", "partial_p"]).set_index("feature")


# ------------------------------------------------------------------ A. 電路層級
print("\n" + "=" * 70)
print("A. 電路層級: 結構特徵 vs 平均節點數減少率  (n = %d, Spearman)" % len(circuits))
print("=" * 70)
tabA = spearman_table(circ.mean_and_red.values)
tabA.to_csv(OUT / "A_features_vs_mean_and_red.csv")
print(tabA.reindex(tabA.rho.abs().sort_values(ascending=False).index).round(3).to_string())
print("註: 19 個特徵同時檢定，p < 0.05 的結果有部分可能是偶然 (多重比較)，請保守解讀。")

if circ.mean_dep_red.std() > 1e-12:
    print("\n--- 同樣對『層數減少率』---")
    tabA2 = spearman_table(circ.mean_dep_red.values)
    tabA2.to_csv(OUT / "A_features_vs_mean_dep_red.csv")
    print(tabA2.reindex(tabA2.rho.abs().sort_values(ascending=False).index).head(8).round(3).to_string())
else:
    print("\n(層數減少率在各電路幾乎沒有變化，略過)")

# 留一電路驗證
X = F.values.astype(float)
y = circ.mean_and_red.values


def loo(X, y, alpha):
    n = len(y)
    pred = np.zeros(n)
    base = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Z = (X[tr] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y[tr] - ym))
        pred[i] = ym + ((X[i] - mu) / sd) @ w
        base[i] = ym
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()
    return pred, r2


print("\n--- 留一電路驗證 (LOO R², >0 代表比『直接猜平均』好) ---")
loo_rows = []
for alpha in (1, 3, 10, 30):
    _, r2 = loo(X, y, alpha)
    loo_rows.append(("全部特徵 ridge", alpha, r2))
_, r2s = loo(F[["n_and"]].values.astype(float), y, 1e-6)
loo_rows.append(("只用 n_and (規模)", 0, r2s))
loo_df = pd.DataFrame(loo_rows, columns=["model", "alpha", "LOO_R2"])
print(loo_df.round(3).to_string(index=False))
loo_df.to_csv(OUT / "A_loo.csv", index=False)
best_pred, _ = loo(X, y, 10)

# 圖: 預測 vs 實際
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(y * 100, best_pred * 100)
for c, a, b in zip(circuits, y * 100, best_pred * 100):
    ax.annotate(c, (a, b), fontsize=7, alpha=0.7)
lo, hi = min(y.min(), best_pred.min()) * 100, max(y.max(), best_pred.max()) * 100
ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
ax.set_xlabel("實際平均節點數減少率 (%)")
ax.set_ylabel("留一電路預測 (%)")
ax.set_title("結構特徵能否預測合成效果 (alpha=10)")
fig.tight_layout()
fig.savefig(OUT / "A_loo_pred_vs_actual.png", dpi=150)
plt.close(fig)

top = tabA.rho.abs().idxmax()
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(F[top], y * 100)
for c, a, b in zip(circuits, F[top], y * 100):
    ax.annotate(c, (a, b), fontsize=7, alpha=0.7)
ax.set_xlabel(top + (" (log1p)" if F[top].values.tolist() != feat[top].values.tolist() else ""))
ax.set_ylabel("平均節點數減少率 (%)")
ax.set_title(f"相關最強的特徵: {top} (rho={tabA.loc[top, 'rho']:.2f})")
fig.tight_layout()
fig.savefig(OUT / "A_top_feature_scatter.png", dpi=150)
plt.close(fig)

print("\n完成。結果在 results\\ 資料夾:")
for f in sorted(OUT.iterdir()):
    print("  ", f.name)
