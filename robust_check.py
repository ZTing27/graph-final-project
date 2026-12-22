"""穩健性檢查: 操作效果 vs 結構特徵的相關是不是真的

在 analyze_ops.py 跑完 (results_ops\\beta_*.csv 已存在) 之後執行:
    python robust_check.py

做三件事:
 1. 置換檢定 (max-|rho| 法): 把『電路』的對應隨機打亂 5000 次, 看最大的 |rho| 靠運氣能有多大。
    這個 p 值已經考慮 133 組檢定且特徵之間彼此相關, 比 Bonferroni 更貼近實況。
 2. 對最強的幾組做『逐一排除電路』(leave-one-circuit-out), 看 rho 會不會被單一電路撐起來。
 3. 控制電路規模 (n_and) 後的偏相關, 並輸出散佈圖 (標出電路名稱)。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

RES = Path("results_ops")
FEAT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("features.csv")
NPERM = 5000
TOPK = 5
rng = np.random.default_rng(0)
NAMES = {0: "節點數(part0)", 2: "層數(part2)", 3: "面積(part3)", 4: "延遲(part4)"}

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

feat = pd.read_csv(FEAT, encoding="utf-8-sig").set_index("circuit")


def zrank(M):
    R = np.apply_along_axis(sps.rankdata, 0, M.astype(float))
    R = R - R.mean(0)
    s = R.std(0)
    s[s == 0] = np.nan
    return R / s


def loo_rho(x, y):
    out = []
    for k in range(len(x)):
        m = np.arange(len(x)) != k
        out.append(sps.spearmanr(x[m], y[m])[0])
    return np.array(out)


def partial_rho(x, y, ctrl):
    rx, ry, rc = (sps.rankdata(v) for v in (x, y, ctrl))

    def res(v):
        b = np.polyfit(rc, v, 1)
        return v - np.polyval(b, rc)
    return np.corrcoef(res(rx), res(ry))[0, 1]


summary = []
for idx, name in NAMES.items():
    f = RES / f"beta_{idx}.csv"
    if not f.exists():
        print(f"[{name}] 找不到 {f}, 略過")
        continue
    B = pd.read_csv(f, index_col=0)
    ff = feat.loc[B.index]
    n = len(B)
    Zb, Zf = zrank(B.values), zrank(ff.values)
    obs = Zb.T @ Zf / n
    obs_max = np.nanmax(np.abs(obs))
    cnt = 0
    for _ in range(NPERM):
        perm = rng.permutation(n)
        cnt += np.nanmax(np.abs(Zb[perm].T @ Zf / n)) >= obs_max
    p_fwer = (cnt + 1) / (NPERM + 1)
    i, j = np.unravel_index(np.nanargmax(np.abs(obs)), obs.shape)
    print("\n" + "=" * 70)
    print(f"{name}  (n={n} 個電路)")
    print("=" * 70)
    print(f"最強一組: {B.columns[i]} x {ff.columns[j]}, rho = {obs[i, j]:.3f}")
    print(f"置換檢定 (整組 {obs.size} 個檢定一起算) 的家族錯誤率 p = {p_fwer:.4f}  (< 0.05 才算整體上有訊號)")
    summary.append((name, n, f"{B.columns[i]} x {ff.columns[j]}", obs[i, j], p_fwer))

    if p_fwer >= 0.2:
        print("整體沒有明顯訊號, 不做逐組檢查。")
        continue

    flat = np.argsort(-np.abs(np.nan_to_num(obs)).ravel())[:TOPK]
    rows = []
    for rank, flat_i in enumerate(flat):
        a, b = np.unravel_index(flat_i, obs.shape)
        op, col = B.columns[a], ff.columns[b]
        x, y = ff[col].values.astype(float), B[op].values
        rho = sps.spearmanr(x, y)[0]
        lo = loo_rho(x, y)
        worst = ff.index[np.argmin(np.abs(lo))]
        prho = partial_rho(x, y, ff["n_and"].values.astype(float))
        rows.append((op, col, rho, lo.min(), lo.max(), worst, prho))
        if rank < 3:
            fig, ax = plt.subplots(figsize=(5.5, 5))
            ax.scatter(x, y)
            for cn, xx, yy in zip(ff.index, x, y):
                ax.annotate(cn, (xx, yy), fontsize=7, alpha=0.7)
            ax.set_xlabel(col)
            ax.set_ylabel(f"{op} 的標準化效果 ({name})")
            ax.set_title(f"{op} x {col}  rho={rho:.2f}")
            fig.tight_layout()
            fig.savefig(RES / f"robust_{idx}_{rank + 1}.png", dpi=150)
            plt.close(fig)
    R = pd.DataFrame(rows, columns=["op", "feature", "rho", "排除1個後最小rho", "排除1個後最大rho",
                                    "拿掉後影響最大的電路", "控規模後partial_rho"])
    print(R.round(3).to_string(index=False))
    R.to_csv(RES / f"robust_{idx}.csv", index=False)

print("\n" + "=" * 70)
print("總表")
print("=" * 70)
print(pd.DataFrame(summary, columns=["目標", "電路數", "最強組合", "rho", "置換檢定p"]).round(4).to_string(index=False))
print("\n散佈圖與 csv 在 results_ops\\ (robust_*.png / robust_*.csv)")
