"""操作層級分析 (標準化版本) -- 取代 analyze.py 的 B 部分

改進:
 1. 每個電路內先把目標標準化 (z-score), 各電路的操作係數才能跨電路比較
 2. 目標擴充: 節點數 / 層數 / 面積 / 延遲 (stat 的 part 0 / 2 / 3 / 4)
    注意: 這些是『合成後的絕對值』, 數字越大越差 (正係數 = 該操作讓指標變差)
    part 2 是否為層數、part 3/4 是否為面積/延遲是依資料推測, 請對照官方文件
 3. 多重比較: Bonferroni 門檻 + Benjamini-Hochberg q 值
 4. 另外列出每個操作的『跨電路一致性』(係數同號的電路比例)

用法: python analyze_ops.py      輸出在 results_ops\\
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
OUT = Path("results_ops")
OUT.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

feat = pd.read_csv(FEAT, encoding="utf-8-sig").set_index("circuit")
stat = pickle.load(open(D / "synthesisStatistics.pickle", "rb"))
synth = pickle.load(open(ROOT / "synthID2Vec.pickle", "rb"))
circuits = [c for c in feat.index if c in stat]
fcols = list(feat.columns)

seqs = {int(k): np.asarray(v) for k, v in synth.items()}
ops = sorted({int(o) for a in seqs.values() for o in a})
opn = [f"op{o}" for o in ops]
C = np.array([[int((seqs[i] == o).sum()) for o in ops] for i in range(1500)], float)
A = np.hstack([np.ones((1500, 1)), C - C.mean(0)])
print(f"{len(circuits)} 個電路, 操作 ID {ops}, 序列長度 {sorted({len(a) for a in seqs.values()})}")

TARGETS = [("節點數(part0)", 0), ("層數(part2)", 2), ("面積(part3)", 3), ("延遲(part4)", 4)]


def bh_qvalues(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


summary_rows = []
for tname, idx in TARGETS:
    print("\n" + "=" * 72)
    print(f"目標: {tname}   (標準化係數: 正 = 該操作使指標變大 = 變差)")
    print("=" * 72)
    beta, r2 = {}, {}
    for c in circuits:
        y = np.asarray(stat[c][idx], float)
        s = y.std()
        if s < 1e-9:
            continue
        z = (y - y.mean()) / s
        w, *_ = np.linalg.lstsq(A, z, rcond=None)
        b = w[1:]
        beta[c] = b - b.mean()          # 相對『平均操作』的效果
        r2[c] = 1 - ((z - A @ w) ** 2).sum() / (z ** 2).sum()
    if len(beta) < 10:
        print(f"只有 {len(beta)} 個電路在此指標有變動, 略過")
        continue
    B = pd.DataFrame(beta, index=opn).T
    B.to_csv(OUT / f"beta_{idx}.csv")
    ff = feat.loc[B.index]
    print(f"納入 {len(B)} 個電路 (其餘電路此指標完全不變); 操作次數模型 R² 平均 {np.mean(list(r2.values())):.3f}"
          f" (範圍 {min(r2.values()):.3f}-{max(r2.values()):.3f})")

    cons = pd.DataFrame({
        "平均係數": B.mean(),
        "係數標準差": B.std(),
        "同號電路比例": (np.sign(B) == np.sign(B.mean())).mean(),
    }).round(3)
    print("\n各操作跨電路的一致性 (比例接近 1 = 在幾乎所有電路方向一致):")
    print(cons.to_string())

    rows = []
    for op in opn:
        for col in fcols:
            x = ff[col].values
            if np.ptp(x) == 0 or np.ptp(B[op].values) == 0:
                continue
            rho, p = sps.spearmanr(x, B[op].values)
            rows.append((op, col, rho, p))
    T = pd.DataFrame(rows, columns=["op", "feature", "rho", "p"])
    T["q_BH"] = bh_qvalues(T.p.values)
    T.to_csv(OUT / f"corr_{idx}.csv", index=False)
    m = len(T)
    print(f"\n共 {m} 組檢定: 純偶然預期約 {0.05 * m:.1f} 組 p<0.05; 實際 p<0.05 有 {(T.p < 0.05).sum()} 組;"
          f" Bonferroni 門檻 p<{0.05 / m:.5f} 通過 {(T.p < 0.05 / m).sum()} 組; BH q<0.1 通過 {(T.q_BH < 0.1).sum()} 組")
    print("|rho| 最大的 8 組:")
    print(T.reindex(T.rho.abs().sort_values(ascending=False).index).head(8).round(4).to_string(index=False))
    summary_rows.append((tname, len(B), m, int((T.p < 0.05).sum()), int((T.q_BH < 0.1).sum())))

    H = T.pivot(index="op", columns="feature", values="rho").reindex(index=opn, columns=[c for c in fcols if c in set(T.feature)])
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(H) + 2.2))
    im = ax.imshow(H.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(H.shape[1]))
    ax.set_xticklabels(H.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(H)))
    ax.set_yticklabels(H.index)
    fig.colorbar(im, label="Spearman rho")
    ax.set_title(f"操作效果(標準化) vs 結構特徵: {tname}, {len(B)} 個電路")
    fig.tight_layout()
    fig.savefig(OUT / f"heatmap_{idx}.png", dpi=150)
    plt.close(fig)

print("\n" + "=" * 72)
print("總表")
print("=" * 72)
print(pd.DataFrame(summary_rows, columns=["目標", "電路數", "檢定數", "p<0.05", "BH q<0.1"]).to_string(index=False))
print("\n結果檔在 results_ops\\")
