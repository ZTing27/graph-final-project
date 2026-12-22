r"""
load_designs.py -- design_graphs.pt (27 個電路) -> networkx 有向圖 + summary.csv

執行 (在專案根目錄, 即 openabc_data\ 所在資料夾):
    python load_designs.py

輸出:
    graphs\<電路名>.gpickle   每個電路一個 networkx.DiGraph
    graphs\summary.csv        每個電路的基本結構統計

圖的約定:
    節點屬性 type : "PI" | "PO" | "AND"   (node_type: 0=PI, 1=PO, 2=AND)
    邊屬性   inv  : 1 = 反相邊 (edge_type == 1), 0 = 一般邊
    邊方向        : 訊號方向, 由驅動者(fanin) -> 使用者(fanout)
腳本會自動檢查邊方向與 inv 的編碼，結果印在 [檢查] 那幾行。
"""
import csv
import pickle
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent          # 本檔所在資料夾 (專案根目錄)
DATA = ROOT / "openabc_data" / "design_graphs.pt"
OUT = ROOT / "graphs"
TYPE_NAME = {0: "PI", 1: "PO", 2: "AND"}


def check_and_orient(name, node_type, edge_index, edge_type, ninv):
    """回傳 (src, dst, inv)，其中 src 是驅動者、dst 是使用者。"""
    row0, row1 = edge_index[0], edge_index[1]

    # 方向：訊號進 PI 的邊不該存在；PO 不該驅動任何東西
    bad_normal = int((node_type[row0] == 1).sum() + (node_type[row1] == 0).sum())
    bad_flipped = int((node_type[row1] == 1).sum() + (node_type[row0] == 0).sum())
    if bad_normal <= bad_flipped:
        src, dst = row0, row1
        direction = "edge_index[0] -> edge_index[1] 已是訊號方向"
    else:
        src, dst = row1, row0
        direction = "edge_index[0] 是使用者、[1] 是驅動者，已反轉成訊號方向"

    # 反相編碼：ninv[v] 應等於 v 的輸入邊中 inv==1 的條數
    n = len(node_type)
    cnt_if_1 = np.bincount(dst[edge_type == 1], minlength=n)
    cnt_if_0 = np.bincount(dst[edge_type == 0], minlength=n)
    if np.array_equal(cnt_if_1, ninv):
        inv = (edge_type == 1).astype(int)
        coding = "edge_type==1 為反相邊 (與 ninv 吻合)"
    elif np.array_equal(cnt_if_0, ninv):
        inv = (edge_type == 0).astype(int)
        coding = "edge_type==0 為反相邊 (與 ninv 吻合)"
    else:
        inv = (edge_type == 1).astype(int)
        coding = "ninv 與兩種編碼都對不上，暫以 edge_type==1 為反相，請回報"
    print(f"[檢查] {name}: {direction}；{coding}")
    return src, dst, inv


def to_networkx(name, rec):
    node_type = np.asarray(rec["node_type"]).astype(int)
    edge_index = np.asarray(rec["edge_index"]).astype(int)
    edge_type = np.asarray(rec["edge_type"]).astype(int)
    ninv = np.asarray(rec["ninv"]).astype(int)
    src, dst, inv = check_and_orient(name, node_type, edge_index, edge_type, ninv)
    g = nx.DiGraph(name=name)
    for i, t in enumerate(node_type.tolist()):
        g.add_node(i, type=TYPE_NAME.get(t, "AND"))
    g.add_edges_from(
        (int(u), int(v), {"inv": int(w)}) for u, v, w in zip(src, dst, inv)
    )
    return g


def summarize(name, g):
    types = [d["type"] for _, d in g.nodes(data=True)]
    m = g.number_of_edges()
    inv = sum(d["inv"] for _, _, d in g.edges(data=True))
    dag = nx.is_directed_acyclic_graph(g)
    return {
        "circuit": name,
        "nodes": g.number_of_nodes(),
        "edges": m,
        "PI": types.count("PI"),
        "PO": types.count("PO"),
        "AND": types.count("AND"),
        "inv_edge_ratio": round(inv / max(1, m), 4),
        "is_dag": dag,
        "depth": nx.dag_longest_path_length(g) if dag else -1,
    }


def main():
    import torch

    d = torch.load(DATA, map_location="cpu", weights_only=False)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rec in d.items():
        g = to_networkx(name, rec)
        with open(OUT / f"{name}.gpickle", "wb") as f:
            pickle.dump(g, f)
        rows.append(summarize(name, g))
        print(rows[-1])
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"完成：{len(rows)} 個電路 -> {OUT}")


if __name__ == "__main__":
    main()
