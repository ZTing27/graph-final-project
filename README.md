# 圖結構特徵能否解釋合成操作的效果

圖形理論期末專題（圖論與 AI 應用於晶片邏輯合成）。使用 OpenABC-D 的 27 個 AIG 電路與每個電路 1,500 條合成序列，檢驗電路的圖結構特徵能解釋多少合成操作的效果。

## 研究問題與圖論依據

**問題**：同一套合成操作在不同電路上效果差很多（平均節點減少率從 1.6% 到 42.9%）。電路的圖結構能否解釋這個差異？

**圖論依據**：AIG 是有向無環圖（DAG）。每個特徵都由頂點、邊、路徑計算：

| 圖論概念 | 在電路中的意義 | 特徵 |
| --- | --- | --- |
| 頂點數、邊數 | 電路規模 | `n_and`、`n_pi`、`n_po`、`n_edges` |
| 最長路徑 | 邏輯深度 | `depth`、`and_per_level` |
| 拓撲分層 | 每層寬度（平行度） | `max_level_width`、`mean_level_width`、`level_width_std` |
| 出度 | 扇出 | `fanout_mean`、`fanout_max`、`fanout_std`、`fanout1_ratio`、`fanout4_ratio` |
| 邊的屬性 | 反相邊 | `inv_edge_ratio`、`and_inv0/1/2_ratio` |
| 匯點位置 | 輸出節點所在層級（輸入為第 0 層，取平均） | `po_mean_level` |

## 資料來源

- OpenABC-D 論文：Chowdhury et al., *OpenABC-D: A Large-Scale Dataset for Machine Learning Guided Integrated Circuit Synthesis*，<https://arxiv.org/abs/2110.11292>
- ML-ready 資料：<https://zenodo.org/records/6399454>
- 完整資料：<https://ultraviolet.library.nyu.edu/records/mw6q2-a8p15>
- 官方程式碼：<https://github.com/NYU-MLDA/OpenABC>
- 課程提供的 27 個電路子集：<https://github.com/NCUE-CS-Graph-Theory-2026-Fall/final_project>（`openabc_data/`）

資料與官方程式碼各依其發布頁的授權條款使用。**本儲存庫不轉載資料集**，請依下方步驟取得。

**官方程式碼使用範圍**：未複製官方程式碼。僅對照下列兩處確認資料意義：
`datagen/utilities/pickleStatsForML.py`（`synthesisStatistics` 欄位順序為 `[ANDgates, NOTgates, lpLen, area, delay]`）與資料產生腳本中的操作編碼 `synthesisOpToPosDic`
（refactor 0、refactor -z 1、rewrite 2、rewrite -z 3、resub 4、resub -z 5、balance 6）。
其餘分析程式皆為本組自行撰寫。

## 環境

Python 3.10 以上。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 資料準備

把課程 repo 的 `openabc_data/` 放在本專案根目錄，結構如下：

```
openabc_data/
├── design_graphs.pt
├── synthID2Vec.pickle
├── root/OPENABC2_DATASET/
│   ├── origAIGNodesDict.pickle
│   └── synthesisStatistics.pickle
└── splits/                      # 只用於資料對齊檢查，缺少時會略過
```

## 執行步驟

所有指令都在專案根目錄執行，依序進行。

| 步驟 | 指令 | 說明 | 產生 |
| --- | --- | --- | --- |
| 1 | `python load_designs.py` | 27 個電路轉成 networkx 有向圖，並自動檢查邊方向與反相編碼 | `graphs/`、`graphs/summary.csv` |
| 2 | `python extract_features.py` | 計算 19 項圖結構特徵 | `features.csv` |
| 3 | `python analyze.py` | 電路層級：特徵與平均減少率的 Spearman 相關、偏相關、留一電路預測 | `results/` |
| 4 | `python analyze_ops.py` | 操作層級：電路內標準化的操作係數，與特徵做相關，BH 多重比較校正 | `results_ops/beta_*.csv`、`corr_*.csv`、`heatmap_*.png` |
| 5 | `python robust_check.py` | 穩健性：5,000 次置換檢定、留一電路、控制規模的偏相關 | `results_ops/robust_*.png/csv` |

選用：

- `python check_mem.py`：`mem_ctrl` 原始 AND 閘數不一致的敏感度分析。
- `python check_node_area.py`：AND 閘數與面積的操作效果是否相似（需先完成步驟 4）。
- `python draw_graph.py <電路名稱> [節點數]`：把電路的一小塊畫成圖，輸出 `viz/`。

步驟 3–5 必須在步驟 2 之後；步驟 5 與 `check_node_area.py` 必須在步驟 4 之後。若 `features.csv` 已存在，可跳過步驟 1–2。置換檢定帶隨機性，p 值小數點後可能有些微差異。

## 研究設計：比較基準與對照實驗

**效果指標**：節點減少率 = 1 − 合成後 AND 閘數 ÷ 合成前 AND 閘數（本研究定義）。操作層級另用深度（`lpLen`）、面積、延遲，並在每個電路內標準化。

| 比較 | 改變什麼 | 固定什麼 | 預期 | 結果 |
| --- | --- | --- | --- | --- |
| 預測基準：訓練電路平均值、只用 AND 閘數、全部 19 項特徵 | 預測所用的資訊 | 電路、留一電路驗證 | 若結構特徵有用，應優於只看規模 | 全部特徵最高 R² = 0.132（α = 30），只用 AND 閘數 0.062，α = 10 時 −0.008 |
| 置換對照：實際電路配對 vs. 隨機置換 5,000 次 | 電路與操作係數的對應 | 特徵、係數、檢定統計量（最大 \|ρ\|） | 若有真實關聯，實際值應優於置換 | 面積 p = 0.0148；AND 閘數 0.246、深度 0.327、延遲 0.886 |
| 四項指標比較 | 合成後指標 | 方法與電路 | 找出哪項指標與結構有可靠關聯 | 只有面積；四項一起校正後 p ≈ 0.059 |

## 主要結果

- 電路之間的變異是同一電路內不同序列變異的 91.5 倍。
- 與平均減少率相關最強的特徵是 `po_mean_level`：Spearman ρ = 0.567（p = 0.00206，Bonferroni 門檻 0.05 ÷ 19 ≈ 0.00263），控制規模後偏 ρ = 0.697。
- 結構特徵無法穩定預測未見電路（留一 R² 最高 0.132）。
- 面積的最強組合：`resub -z`（op5）× `po_mean_level`，ρ = 0.676，逐一排除電路後 0.638–0.738，偏 ρ = 0.747。
- 解讀為「輸出層級越高的電路，resub -z 的面積係數傾向越大」。這是相關，機制尚待驗證。

## 失敗分析與限制

- 節點數、深度、延遲的置換檢定整體不顯著。
- 操作出現次數的線性模型只解釋 5%–28% 的序列內變異（面積約 11%）；操作順序與交互作用未納入。
- 只有 27 個電路、19 個特徵、133 組檢定；四項指標一起校正後面積 p ≈ 0.059。所有關聯屬探索性，需要更多電路與獨立資料驗證。
- 深度指標只有 25 個電路：`jpeg` 與 `sasc` 的深度在 1,500 條序列中不變（標準差 0），無法標準化而排除。
- `mem_ctrl` 的原始 AND 閘數有 16,307（官方字典）與 18,092（課程初始圖）兩個版本，以官方字典為分母；排除該電路後結論不變。原因未查明。

## 成員分工

| 成員 | 負責 |
| --- | --- |
| 林暐哲 | 簡報製作、統計分析與程式 |
| 陳裕仁 | 簡報製作、統計分析與程式 |
| 陳世汶 | 整合實驗結果及網頁展示 |
| 林芷廷 | 資料與圖特徵、統計分析與程式 |

## AI 使用揭露

- **Claude（Anthropic）**：協助撰寫分析程式（`analyze.py`、`analyze_ops.py`、`robust_check.py`、`check_*.py`、`draw_graph.py`）、說明統計方法、整理文字。
- **ChatGPT**：協助文字整理與投影片編排。
- **查核方式**：程式由組員在自己的電腦執行並核對輸出；資料欄位順序與操作編碼對照官方程式碼確認；`mem_ctrl` 與資料對齊另做敏感度與一致性檢查。

## 參考文獻

1. A. Basak Chowdhury et al., "OpenABC-D: A Large-Scale Dataset for Machine Learning Guided Integrated Circuit Synthesis," arXiv:2110.11292, 2021.
2. ABC: A System for Sequential Synthesis and Verification, <https://people.eecs.berkeley.edu/~alanmi/abc/>
3. C. Spearman, "The proof and measurement of association between two things," *American Journal of Psychology*, 1904.
4. Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate," *J. Royal Statistical Society B*, 1995.
5. A. E. Hoerl and R. W. Kennard, "Ridge regression," *Technometrics*, 1970.
