# AIG 圖結構能告訴我們什麼？——電路最佳化潛力預測與合成流程推薦

圖形理論期末專題｜資料：[OpenABC-D](https://arxiv.org/abs/2110.11292)（27 個電路 × 1500 組 ABC 合成流程）

> **結論：** AIG 的**路徑結構**能預測一個沒看過的電路「能被最佳化多少」（留一 Spearman ρ = 0.65，置換檢定 p = 0.001）；
> 但用圖結構相似度來決定「該用哪個流程」，**沒有**顯著勝過「所有電路平均最好的流程」。
> 要推薦流程，需要比全域圖統計量更細的結構資訊。

展示網頁：<https://chen1554036.github.io/graph_final_project/>｜完整研究過程（含失敗紀錄）：[RESEARCH_LOG.md](RESEARCH_LOG.md)｜課程作業說明由課程內部提供，未公開於本儲存庫

---

## 研究問題

邏輯合成工具 ABC 會對電路的 AIG（And-Inverter Graph）套用一連串最佳化操作。同一組流程用在不同電路上，效果差很多：`mem_ctrl` 的 AND 閘數能減少 52%，`vga_lcd` 只能減少 2%。

1. **RQ1：** 只看初始 AIG 的圖結構，能不能預測一個沒看過的電路**能被最佳化多少**？
2. **RQ2：** 能不能用圖結構找出相似的已知電路，借用它們的好流程，**推薦**給沒看過的電路？

| 假設 | 內容 | 結果 |
|---|---|---|
| H1 | 圖結構相近的電路，偏好相近的流程 | ⚠️ 弱支持：只有反相特徵顯著（Mantel p = 0.011） |
| H2 | 路徑特徵比規模特徵更能找到流程偏好相近的電路 | ❌ 不支持（Mantel p = 0.36） |
| H3 | 路徑特徵比規模特徵更能預測最佳化潛力 | ⚠️ 部分支持：排序 0.65 對 0.48，逐電路誤差差異不顯著 |

## 圖論依據

AIG 是有向無環圖：頂點為輸入（PI）、雙輸入 AND 閘、輸出（PO）；NOT 以**反相邊**表示。我們從每張圖計算 24 個特徵，分成五類：

| 類別 | 特徵範例 | 圖論概念 |
|---|---|---|
| 規模 | 頂點數、邊數、AND 數 | 頂點、邊 |
| 路徑 | 最長路徑（深度）、輸出層數的平均與標準差、最寬一層佔比 | DAG 最長路徑 |
| 度數 | 平均／最大扇出、多扇出頂點比例 | 出度 |
| 反相 | 反相邊比例、各種反相輸入組合的 AND 比例 | 邊屬性 |
| 子圖 | 局部重收斂比例（兩條路徑分開後在 2 層內會合） | 子圖 |

<img src="figures/aig_ss_pcm_cone87.png" width="600" alt="AIG 扇入錐">

## 主要結果

### RQ1：預測最佳化潛力 ✅

Ridge 迴歸，留一電路交叉驗證，正則化強度以巢狀交叉驗證選擇。

| 特徵 | Spearman ρ | 置換 p | 平均絕對誤差（百分點） |
|---|---|---|---|
| 猜平均值（基準） | — | — | 9.17 |
| 規模（基準） | 0.48 | 0.007 | 7.80 |
| **路徑** | **0.65** | **0.001** | **6.93** |
| 全部 24 個 | 0.48 | 0.011 | 8.46 |

路徑特徵的誤差顯著小於猜平均值（Wilcoxon p = 0.039）。全部特徵反而比只用路徑差：樣本只有 27 個，無關的特徵會稀釋訊號。

<img src="figures/predict_scatter.png" width="900" alt="預測結果">

### RQ2：推薦合成流程 ❌

指標：推薦的流程在該電路 1500 組流程中，有多少比例比它好（越低越好）。

| 方法 | 推薦 1 組 | 推薦 5 組 | 對基準（贏／平／輸） |
|---|---|---|---|
| 隨機 | 0.481 | 0.153 | |
| **全域平均（基準）** | **0.140** | 0.057 | |
| kNN［全部特徵］ | 0.197 | **0.034** | 11／2／14 |
| 路徑閘門 | 0.183 | 0.036 | 10／4／13 |
| 圖核混合［路徑］ | 0.133 | 0.071 | 2／23／2 |
| 作弊上限（用答案挑鄰居） | 0.089 | 0.018 | 14／2／11 |

路徑閘門用第一題的路徑模型猜「最多能縮小幾個百分點」。猜不到 5 個百分點（含負值，不截成 0）就改用全域平均；否則仍用 kNN［全部特徵］。門檻事先定為 5，沒有用推薦成績來回調。留一驗證只有 `vga_lcd`（猜 3.8%，0.457 → 0.055）和 `ethernet`（猜 −1.3%，0.039 → 0.061）被換掉。整體 0.183 對全域平均 0.140，p = 0.29，仍然沒有顯著變好。set2 上路徑模型把測試電路都猜成約 16%–20%，閘門一次都沒啟動，成績與 kNN［全部特徵］相同（0.244）。

- 圖相似度能救回全域基準失敗的電路：`fpu` 從 0.37 降到 0.01，`tv80` 從 0.34 降到 0.01，`iir` 從 0.28 降到 0.01
- 但在其他電路失手更多。混合方法的巢狀交叉驗證大多選擇退回全域基準
- 反例：`aes` 結構最像 `aes_xcrypt`（同為 AES 電路），借它的流程卻從 0.15 變差到 0.53

<img src="figures/recommend_per_circuit.png" width="900" alt="逐電路推薦結果">

完整結果、失敗分析與限制見 [RESEARCH_LOG.md](RESEARCH_LOG.md) 第 5–9 節。

## 執行方式

需要 Python 3.10 以上，不需要 GPU。

```bash
python -m venv venv
source venv/bin/activate            # Windows：venv\Scripts\activate
pip install -r requirements.txt

python dataset_tools/check_data.py  # 檢查資料完整

python graph_features.py            # 1. 圖形特徵與相關性（約 1 秒）
python predict_potential.py         # 2. RQ1 預測實驗（約 1 分鐘）
python recommend.py                 # 3. RQ2 推薦實驗（約 75 秒）

python demo.py fpu                  # 現場示範：圖相似度成功的例子
python demo.py aes                  # 現場示範：失敗的例子

python build_site.py                # 從 results/ 重新產生展示網頁 site/index.html
```

`graph_features.py` 必須最先執行，後面的程式都會讀取它產生的 `results/graph_features.csv`。隨機種子固定為 0，結果可完全重現。

其他工具：

```bash
python visualize_aig.py --design ss_pcm                    # 畫整張 AIG
python visualize_aig.py --design ss_pcm --cone 87 --depth 8  # 畫一個輸出的扇入錐
python visualize_results.py --design aes                   # 一個電路的 1500 組結果分布
python visualize_results.py --all                          # 27 個電路比較
```

## 檔案結構

```
├── graph_features.py        圖形特徵（24 個）與相關性分析
├── predict_potential.py     RQ1：預測最佳化潛力
├── recommend.py             RQ2：流程推薦（kNN、路徑閘門、圖核混合、基準、H1 檢定）
├── demo.py                  現場示範
├── build_site.py            產生展示網頁（數字全部讀自 results/）
├── site/index.html          展示網頁（GitHub Pages）
├── Index_old.html           先前放在根目錄的展示網頁
├── site/template.html       網頁範本
├── visualize_aig.py         畫 AIG
├── visualize_results.py     畫合成結果分布
├── results/                 所有實驗輸出（CSV、設定 JSON）
├── figures/                 所有圖表
├── RESEARCH_LOG.md          研究過程紀錄（含失敗與修正）
├── dataset_tools/           課程提供的資料工具
├── openabc_data/            課程提供的 OpenABC-D 子集
└── tests/                   課程提供的資料測試
```

## 資料來源與授權

- **資料集：** OpenABC-D — A. B. Chowdhury, B. Tan, R. Karri, S. Garg, “OpenABC-D: A Large-Scale Dataset for Machine Learning Guided Integrated Circuit Synthesis,” 2021. [arXiv:2110.11292](https://arxiv.org/abs/2110.11292)，資料 DOI [10.5281/zenodo.6399454](https://doi.org/10.5281/zenodo.6399454)，授權依 Zenodo 紀錄標示
- **官方程式碼：** [NYU-MLDA/OpenABC](https://github.com/NYU-MLDA/OpenABC)（BSD-3-Clause）。本專題未使用官方程式碼，僅參考其操作代碼對應（`datagen/utilities/synthID2SeqMapping.py`）
- **合成工具：** [ABC](https://people.eecs.berkeley.edu/~alanmi/abc/)（資料由原作者以 ABC 產生，本專題未重跑）
- **課程提供：** `dataset_tools/`、`openabc_data/`、`tests/`，詳見 [CREDITS.md](CREDITS.md)；課程作業說明書未公開於本儲存庫
- **本組完成：** 根目錄下所有 `.py` 程式、`results/`、`figures/`、`RESEARCH_LOG.md`

資料前處理備註：`mem_ctrl` 的初始 AND 數在官方 `origAIGNodesDict.pickle`（16,307）與初始圖（18,092）不一致，本專題採用初始圖的值，因為 1500 組流程是從這張圖開始執行的。

## AI 使用揭露

本專題使用 Claude Code（Claude Opus 5.5）協助解讀資料、撰寫分析程式、設計實驗與統計檢定，以及撰寫文件。使用範圍、提示方式與查核方式詳見 [RESEARCH_LOG.md](RESEARCH_LOG.md) 第 13 節。

