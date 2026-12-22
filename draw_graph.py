"""把 OpenABC-D 的 AIG 畫成人看得懂的圖。

用法（在 graph_project 資料夾、虛擬環境已啟動）：
    python draw_graph.py                 # 列出 27 個電路與大小
    python draw_graph.py ac97_ctrl       # 畫該電路的一小塊（預設 40 個節點）
    python draw_graph.py ac97_ctrl 80    # 畫 80 個節點
    python draw_graph.py ac97_ctrl 40 5  # 第三個參數：第幾個輸出（PO）的前級電路，換不同的小塊

整張電路有幾千到幾萬個節點，全畫出來只會是一團黑，
所以這裡取「某個輸出往回追」的一小塊，由左（輸入）到右（輸出）排。
輸出：viz\\<電路>_cone.png
"""
import os
import sys
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch

PT = os.path.join("openabc_data", "design_graphs.pt")
# 節點種類編號（OpenABC-D 慣例：0=輸入 PI、1=輸出 PO、2=AND 閘）。若圖看起來怪怪的，改這裡。
PI, PO, AND = 0, 1, 2
# 邊種類：1 表示該連線有反相（NOT）。若發現反相邊比例不合理，改這裡。
INV = 1


def load_all():
    try:
        return torch.load(PT, weights_only=False)
    except TypeError:
        return torch.load(PT)


def to_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def get(d, key):
    v = d[key] if isinstance(d, dict) else getattr(d, key)
    return v


def build(d):
    ntype = to_list(get(d, "node_type"))
    ei = get(d, "edge_index")
    src, dst = to_list(ei[0]), to_list(ei[1])
    et = to_list(get(d, "edge_type"))
    G = nx.DiGraph()
    for i, t in enumerate(ntype):
        G.add_node(i, t=int(t))
    for s, t, e in zip(src, dst, et):
        G.add_edge(int(s), int(t), inv=(int(e) == INV))
    return G


def pick_cone(G, n_max, k):
    """選第 k 個輸出，從它往回追（BFS），最多取 n_max 個節點。"""
    pos = [n for n, a in G.nodes(data=True) if a["t"] == PO]
    if not pos:  # 找不到 PO 就隨便挑一個有輸入的節點
        pos = [n for n in G.nodes if G.in_degree(n) > 0]
    pos.sort(key=lambda n: -len(list(G.predecessors(n))))
    root = pos[min(k, len(pos) - 1)]
    seen = {root}
    q = deque([root])
    while q and len(seen) < n_max:
        u = q.popleft()
        for p in G.predecessors(u):
            if p not in seen and len(seen) < n_max:
                seen.add(p)
                q.append(p)
    return G.subgraph(seen).copy(), root


def layout(H):
    """x = 層級（從輸入算起的最長路徑），y = 同層內均勻排開。"""
    level = {}
    for n in nx.topological_sort(H):
        preds = list(H.predecessors(n))
        level[n] = 0 if not preds else 1 + max(level[p] for p in preds)
    cols = {}
    for n, l in level.items():
        cols.setdefault(l, []).append(n)
    pos = {}
    for l, ns in cols.items():
        ns.sort()
        for i, n in enumerate(ns):
            pos[n] = (l, i - (len(ns) - 1) / 2)
    return pos, max(level.values())


def draw(name, G, n_max, k):
    H, root = pick_cone(G, n_max, k)
    pos, depth = layout(H)
    fig, ax = plt.subplots(figsize=(max(8, depth * 1.3), 7))
    groups = {
        "輸入 PI": ([n for n in H if H.nodes[n]["t"] == PI], "s", "#4C78A8"),
        "AND 閘": ([n for n in H if H.nodes[n]["t"] == AND], "o", "#B0B0B0"),
        "輸出 PO": ([n for n in H if H.nodes[n]["t"] == PO], "^", "#E45756"),
    }
    plain = [(u, v) for u, v, a in H.edges(data=True) if not a["inv"]]
    inv = [(u, v) for u, v, a in H.edges(data=True) if a["inv"]]
    nx.draw_networkx_edges(H, pos, edgelist=plain, ax=ax, arrowsize=10,
                           edge_color="#555555", width=1.0)
    nx.draw_networkx_edges(H, pos, edgelist=inv, ax=ax, arrowsize=10,
                           edge_color="#D62728", style="dashed", width=1.2)
    for label, (ns, shape, color) in groups.items():
        if ns:
            nx.draw_networkx_nodes(H, pos, nodelist=ns, node_shape=shape,
                                   node_color=color, node_size=260, ax=ax,
                                   label=f"{label}（{len(ns)}）", edgecolors="black")
    ax.plot([], [], color="#555555", label="一般連線")
    ax.plot([], [], color="#D62728", linestyle="--", label="反相連線（NOT）")
    ax.margins(x=0.05, y=0.25)
    ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.08), prop={"family": ["Microsoft JhengHei", "sans-serif"]})
    ax.set_title(f"{name}：取一個輸出往回追 {H.number_of_nodes()} 個節點"
                 f"（全電路共 {G.number_of_nodes()} 個節點）",
                 fontfamily=["Microsoft JhengHei", "sans-serif"])
    ax.set_xlabel("層級（左＝輸入，右＝輸出）",
                  fontfamily=["Microsoft JhengHei", "sans-serif"])
    ax.set_yticks([])
    ax.axis("on")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    os.makedirs("viz", exist_ok=True)
    out = os.path.join("viz", f"{name}_cone.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("已輸出：", out)


def main():
    designs = load_all()
    if len(sys.argv) < 2:
        print("電路清單（節點數）：")
        for n in sorted(designs, key=lambda x: len(to_list(get(designs[x], "node_type")))):
            print(f"  {n:20s} {len(to_list(get(designs[n], 'node_type')))}")
        print("\n例：python draw_graph.py", sorted(designs)[0])
        return
    name = sys.argv[1]
    n_max = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    G = build(designs[name])
    draw(name, G, n_max, k)


if __name__ == "__main__":
    main()
