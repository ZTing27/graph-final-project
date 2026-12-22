r"""
extract_features.py -- 從 graphs\*.gpickle 算每個電路的圖結構特徵 -> features.csv (專案根目錄)

執行:
    (在專案根目錄, 需先執行 load_designs.py)
    python extract_features.py

特徵 (全部由頂點、邊、路徑計算，對應期末專題的圖論依據):
  規模      n_and, n_pi, n_po, n_edges
  路徑      depth (最長路徑長度), and_per_level (n_and / depth)
  層寬      max_level_width, mean_level_width, level_width_std
  扇出      fanout_mean, fanout_max, fanout_std, fanout1_ratio, fanout4_ratio
  反相邊    inv_edge_ratio, and_inv0_ratio, and_inv1_ratio, and_inv2_ratio
  輸出深度  po_mean_level (輸出端平均所在層)
"""
import csv
import pickle
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent          # 本檔所在資料夾 (專案根目錄)
GRAPHS = ROOT / "graphs"


def node_levels(g):
    """每個頂點的層數：沿 DAG 的最長路徑，來源 (PI) 為 0。"""
    level = {}
    for v in nx.topological_sort(g):
        preds = list(g.predecessors(v))
        level[v] = 0 if not preds else 1 + max(level[p] for p in preds)
    return level


def features(name, g):
    type_of = nx.get_node_attributes(g, "type")
    ands = [v for v, t in type_of.items() if t == "AND"]
    pis = [v for v, t in type_of.items() if t == "PI"]
    pos = [v for v, t in type_of.items() if t == "PO"]

    level = node_levels(g)
    depth = max(level.values())
    widths = np.bincount([level[v] for v in ands])
    widths = widths[widths > 0]

    drivers = pis + ands
    fanout = np.array([g.out_degree(v) for v in drivers])

    inv_edges = sum(d["inv"] for _, _, d in g.edges(data=True))
    inv_per_and = np.array(
        [sum(g.edges[u, v]["inv"] for u in g.predecessors(v)) for v in ands]
    )

    return {
        "circuit": name,
        "n_and": len(ands),
        "n_pi": len(pis),
        "n_po": len(pos),
        "n_edges": g.number_of_edges(),
        "depth": depth,
        "and_per_level": round(len(ands) / depth, 3),
        "max_level_width": int(widths.max()),
        "mean_level_width": round(float(widths.mean()), 3),
        "level_width_std": round(float(widths.std()), 3),
        "fanout_mean": round(float(fanout.mean()), 4),
        "fanout_max": int(fanout.max()),
        "fanout_std": round(float(fanout.std()), 4),
        "fanout1_ratio": round(float((fanout == 1).mean()), 4),
        "fanout4_ratio": round(float((fanout >= 4).mean()), 4),
        "inv_edge_ratio": round(inv_edges / max(1, g.number_of_edges()), 4),
        "and_inv0_ratio": round(float((inv_per_and == 0).mean()), 4),
        "and_inv1_ratio": round(float((inv_per_and == 1).mean()), 4),
        "and_inv2_ratio": round(float((inv_per_and == 2).mean()), 4),
        "po_mean_level": round(float(np.mean([level[v] for v in pos])), 3),
    }


def main():
    rows = []
    for p in sorted(GRAPHS.glob("*.gpickle")):
        with open(p, "rb") as f:
            g = pickle.load(f)
        rows.append(features(p.stem, g))
        print(p.stem, "完成")
    out = ROOT / "features.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"完成：{len(rows)} 個電路 -> {out}")


if __name__ == "__main__":
    main()
