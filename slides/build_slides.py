"""Build the presentation deck (slides/presentation.pptx) from the experiment outputs.

Numbers come from results/ and figures from figures/, so the deck stays in step with
the experiments. Speaker notes (with suggested speaker and timing) are on every slide.

Usage:  python slides/build_slides.py      (needs python-pptx, see requirements-dev.txt)
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides/presentation.pptx"

NAVY, NAVY2 = "0A2540", "123A63"
SKY, SKYD = "8FD3FF", "1F6FB2"
PINK, PINKD = "FF5C8A", "D6336C"
INK, GREY, TINT, WHITE, GOLD = "13243A", "5B6B7C", "EEF4FA", "FFFFFF", "FFD27A"
LATIN, EA = "Calibri", "Microsoft JhengHei"
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


# --------------------------------------------------------------------------- data
R = ROOT / "results"
feats = pd.read_csv(R / "graph_features.csv", index_col="design")
rec = pd.read_csv(R / "recommend/per_circuit_loo.csv")
rec_sum = pd.read_csv(R / "recommend/summary_loo.csv", index_col="method")
vs = pd.read_csv(R / "recommend/vs_global_tests.csv")
mantel = pd.read_csv(R / "recommend/h1_mantel.csv").set_index("feature_group")
pred_sum = pd.read_csv(R / "predict/summary.csv")
ptests = pd.read_csv(R / "predict/abs_error_tests.csv")
corr = pd.read_csv(R / "feature_correlation.csv")

P = pred_sum[pred_sum.target == "best_and_reduction_pct"].set_index("method")
V1 = vs[(vs.protocol == "loo") & (vs.K == 1)].set_index("method")
pc = rec.pivot(index="test", columns="method", values="pct@1")
kc = rec[rec.method == "kernel[all]"].set_index("test").neighbours.str.split(";").str[0]


def pt(a, b):
    x = ptests[(ptests.method == a) & (ptests.vs == b)].iloc[0]
    return int(x.wins), int(x.losses), float(x.wilcoxon_p)


RHO_PATH, P_PATH = P.at["ridge[path]", "loo_spearman"], P.at["ridge[path]", "loo_perm_p"]
G1, K1 = rec_sum.at["global", "pct@1"], rec_sum.at["knn[all]", "pct@1"]
GROUP = {"size": "規模", "path": "路徑", "degree": "度數", "inversion": "反相", "subgraph": "子圖", "all": "全部特徵"}

# --------------------------------------------------------------------------- helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
COUNT = [0]


def font(run, size, color=INK, bold=False, italic=False):
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, LATIN
    f.color.rgb = rgb(color)
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", EA)


def text(sl, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullet=False, space=6, line=1.15):
    """paras: list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        p.line_spacing = line
        if bullet:
            ppr = p._p.get_or_add_pPr()
            ppr.set("marL", str(int(Inches(0.28))))
            ppr.set("indent", str(-int(Inches(0.28))))
            bu = ppr.makeelement(qn("a:buChar"), {"char": "•"})
            ppr.append(bu)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            font(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("italic", False))
    return tb


def box(sl, x, y, w, h, fill, rounded=True, line=None):
    shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                              Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1.25)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def chip(sl, x, y, label, fill, color=NAVY, w=None):
    w = w or 0.32 + 0.24 * len(label)
    b = box(sl, x, y, w, 0.36, fill)
    b.adjustments[0] = 0.5
    text(sl, x, y, w, 0.36, label, 13, color, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    return w


def image(sl, path, x, y, w, h, frame=False):
    """Fit an image inside the box, keeping its aspect ratio, centred."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    ox, oy = x + (w - dw) / 2, y + (h - dh) / 2
    if frame:
        box(sl, ox - 0.12, oy - 0.12, dw + 0.24, dh + 0.24, WHITE)
    sl.shapes.add_picture(str(path), Inches(ox), Inches(oy), Inches(dw), Inches(dh))
    return ox, oy, dw, dh


def table(sl, x, y, w, rows, widths, size=14, head=NAVY, rowh=0.5, bold_first=True):
    n, m = len(rows), len(rows[0])
    gt = sl.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(rowh * n)).table
    tot = sum(widths)
    for j, cw in enumerate(widths):
        gt.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = gt.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.05)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(head if i == 0 else (TINT if i % 2 == 0 else WHITE))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            font(r, size, WHITE if i == 0 else INK, i == 0 or (bold_first and j == 0))
    return gt


def bar_chart(sl, x, y, w, h, cats, vals, fmt="0.00", highlight=(), color=SKYD, hl=PINKD, vmax=None, size=13):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("s", vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.size = Pt(size)
    ch.font.name = EA
    ch.font.color.rgb = rgb(INK)
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size)
    dl.font.color.rgb = rgb(INK)
    ser = plot.series[0]
    ser.invert_if_negative = False
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(color)
    for i in highlight:
        pnt = ser.points[i]
        pnt.format.fill.solid()
        pnt.format.fill.fore_color.rgb = rgb(hl)
    ca = ch.category_axis
    ca.reverse_order = True
    ca.has_major_gridlines = False
    ca.format.line.color.rgb = rgb("B8C4D0")
    ca.tick_labels.font.size = Pt(size)
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    if vmax is not None:
        va.maximum_scale = vmax
    return ch


def slide(title=None, dark=False, notes=""):
    sl = prs.slides.add_slide(BLANK)
    COUNT[0] += 1
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    if title:
        text(sl, 0.6, 0.42, W - 1.2, 0.85, title, 30, WHITE if dark else NAVY, True, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, W - 1.6, H - 0.45, 1.0, 0.3, str(COUNT[0]), 11, SKY if dark else GREY, align=PP_ALIGN.RIGHT)
    text(sl, 0.6, H - 0.45, 6, 0.3, "AIG 圖結構研究｜OpenABC-D", 11, SKY if dark else GREY)
    if notes:
        sl.notes_slide.notes_text_frame.text = notes
    return sl


def stat(sl, x, y, w, big, label, color=NAVY, sub=INK, bigsize=44):
    text(sl, x, y, w, 0.85, big, bigsize, color, True)
    text(sl, x, y + 0.9, w, 0.9, label, 14, sub)


# --------------------------------------------------------------------------- slides
# 1 title
s = slide(dark=True, notes="【講者 A｜0:30】大家好，我們這組的題目是「AIG 圖結構能告訴我們什麼」。我們用 OpenABC-D 的電路圖，研究圖的結構能不能預測電路的最佳化潛力，以及能不能用來推薦合成流程。")
text(s, 0.8, 1.2, 6.6, 0.4, "圖形理論期末專題｜OpenABC-D 電路圖與合成流程研究", 15, SKY)
text(s, 0.8, 1.75, 6.6, 2.0, "AIG 圖結構能告訴我們什麼？", 44, WHITE, True, line=1.05)
text(s, 0.8, 3.85, 6.4, 0.9, "電路最佳化潛力預測與合成流程推薦", 22, SKY)
text(s, 0.8, 5.3, 6.4, 0.8, ["組別：待填", "成員：待填"], 15, GOLD, space=2)
image(s, ROOT / "figures/aig_ss_pcm_cone87.png", 7.7, 0.9, 5.0, 5.6, frame=True)

# 2 conclusion first
s = slide("先講結論", dark=True, notes=f"【講者 A｜1:00】先講結論。第一，電路的路徑結構能預測它能被最佳化多少，留一驗證的排序相關是 {RHO_PATH:.2f}，置換檢定 p = {P_PATH:.3f}。第二，用圖結構相似度來推薦合成流程，沒有勝過最簡單的「所有電路平均最好的流程」。接下來會說明我們怎麼得到這兩個結論，以及為什麼第二個會失敗。")
for i, (ok, head, big, small) in enumerate([
        (True, "路徑結構能預測一個沒看過的電路「能被最佳化多少」", f"ρ = {RHO_PATH:.2f}",
         f"留一驗證的排序相關；置換檢定 p = {P_PATH:.3f}"),
        (False, "用圖結構相似度推薦「該用哪個流程」，沒有勝過全域平均", f"{K1:.3f} vs {G1:.3f}",
         "比推薦流程更好的流程比例（越低越好）：圖相似度 kNN vs. 全域基準")]):
    y = 1.65 + i * 2.6
    box(s, 0.6, y, W - 1.2, 2.25, NAVY2)
    chip(s, 0.95, y + 0.35, "成立" if ok else "不成立", SKY if ok else PINK, w=1.1)
    text(s, 0.95, y + 0.9, 6.6, 1.2, head, 22, WHITE, True)
    text(s, 8.1, y + 0.3, 4.5, 1.0, big, 44, SKY if ok else PINK, True)
    text(s, 8.1, y + 1.3, 4.5, 0.8, small, 14, "C6D6E6")

# 3 logic synthesis
s = slide("邏輯合成：把程式碼變成晶片電路", notes="【講者 A｜1:00】先講背景。晶片設計會先寫 Verilog，邏輯合成工具會把它轉成 AIG，也就是只有 AND 和 NOT 的圖，再用一連串最佳化操作讓電路變小、變快，最後換成真實的元件。OpenABC-D 的資料就在中間這一段：同一個電路套用 1500 組不同的最佳化流程，功能不變，只有圖的結構改變。")
steps = [("Verilog 程式碼", "硬體描述", False), ("AIG", "只有 AND＋NOT 的圖", True),
         ("ABC 最佳化 20 步", "rewrite、refactor、resub、balance", True),
         ("技術映射", "換成真實元件庫", False), ("面積、延遲", "最終品質", False)]
bw, gap = 2.1, 0.42
for i, (a, b, ours) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    box(s, x, 2.2, bw, 2.0, NAVY if ours else TINT)
    text(s, x + 0.2, 2.45, bw - 0.4, 0.8, a, 19, WHITE if ours else NAVY, True)
    text(s, x + 0.2, 3.25, bw - 0.4, 0.9, b, 14, SKY if ours else GREY)
    if i < len(steps) - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.07), Inches(3.05), Inches(0.28), Inches(0.3))
        ar.fill.solid(); ar.fill.fore_color.rgb = rgb(GREY); ar.line.fill.background()
text(s, 0.6 + bw + gap, 4.45, 2 * bw + gap, 0.5, "OpenABC-D 資料涵蓋的範圍", 15, PINKD, True, PP_ALIGN.CENTER)
text(s, 0.6, 5.3, 12, 1.2, [[("關鍵：", {"bold": True}), ("最佳化只改變圖的結構，不改變電路功能。所以「圖長什麼樣子」可能決定「能改進多少」、「該怎麼改」。", {})]], 18)

# 4 AIG
s = slide("AIG：只有 AND 閘與反相邊的有向無環圖", notes="【講者 A｜1:00】這是真實資料畫出來的 AIG，ss_pcm 電路某一個輸出往回追的子圖。綠色是輸入，灰色是 AND 閘，橘色是輸出；紅色虛線是反相邊，也就是 NOT。因為 De Morgan 定律，只用 AND 和 NOT 就能表示所有邏輯，例如 OR。縱軸是層數，也就是從輸入走到這裡的最長路徑，對應電路的延遲。")
image(s, ROOT / "figures/aig_ss_pcm_cone87.png", 0.6, 1.45, 6.6, 5.5)
text(s, 7.6, 1.6, 5.2, 5.2, [
    [("三種頂點：", {"bold": True}), ("輸入 PI、雙輸入 AND 閘、輸出 PO", {})],
    [("NOT 不是頂點：", {"bold": True}), ("標在邊上，稱為反相邊（紅色虛線）", {})],
    [("為什麼只要 AND＋NOT：", {"bold": True}), ("De Morgan 定律，a OR b = NOT(NOT a AND NOT b)", {})],
    [("層數：", {"bold": True}), ("從輸入出發的最長路徑，對應延遲", {})],
    [("規模：", {"bold": True}), ("最小的 ss_pcm 有 597 個頂點，最大的 vga_lcd 約 14 萬個", {})],
], 17, bullet=True, space=14)
text(s, 0.6, 6.75, 6.6, 0.3, "ss_pcm 一個輸出的扇入錐，33 個頂點。本組依 OpenABC-D 資料繪製。", 11, GREY)

# 5 data
s = slide("資料：OpenABC-D", notes="【講者 A｜1:00】資料來自 OpenABC-D，課程提供 27 個電路的初始 AIG，每個電路都套用同樣的 1500 組流程，每組 20 個 ABC 操作，記錄 AND 數、最長路徑、面積、延遲等 5 個結果。資料已經跑好，我們不需要重跑 ABC。評估時主要用留一電路交叉驗證，課程的 set2 切分作為對照。")
for i, (big, lab) in enumerate([("27", "個電路的初始 AIG"), ("1500", "組合成流程，所有電路共用"),
                                 ("20", "個 ABC 操作組成一組流程"), ("5", "個結果：AND 數、反相邊、最長路徑、面積、延遲")]):
    stat(s, 0.6 + i * 3.1, 1.7, 2.8, big, lab, NAVY)
box(s, 0.6, 4.2, 5.9, 2.4, TINT)
text(s, 0.9, 4.4, 5.3, 2.0, [[("set1：沒看過的流程", {"bold": True, "color": NAVY})],
                             "27 個電路都在訓練與測試中，切的是流程"], 16, space=8)
box(s, 6.83, 4.2, 5.9, 2.4, TINT)
text(s, 7.13, 4.4, 5.3, 2.0, [[("set2：沒看過的電路", {"bold": True, "color": NAVY})],
                              "訓練 14、驗證 4、測試 9 個電路", "本研究主要用留一電路（27 個輪流測試），set2 作對照"], 16, space=8)

# 6 observation chart
best = feats.best_and_reduction_pct.sort_values(ascending=False)
s = slide("同一組流程，最佳化效果從 2% 到 52%", notes="【講者 A｜1:00】這是 27 個電路在 1500 組流程中，最好的流程能減少多少 AND 閘。mem_ctrl 能減少 52%，vga_lcd 只能減少不到 2%。而且這跟電路大小幾乎無關，相關係數大約負 0.2。這就是我們研究的出發點：差異從哪裡來？")
hl = [i for i, d in enumerate(best.index) if d in ("mem_ctrl", "vga_lcd")]
bar_chart(s, 0.5, 1.35, 8.4, 5.75, list(best.index), [round(v, 1) for v in best.values], "0.0", hl, vmax=60, size=10)
stat(s, 9.3, 1.7, 3.6, f"{best['mem_ctrl']:.1f}%", "mem_ctrl：最好最佳化", PINKD)
stat(s, 9.3, 3.35, 3.6, f"{best['vga_lcd']:.1f}%", "vga_lcd：幾乎改不動", PINKD)
r_size = corr[(corr.feature == "n_and") & (corr.outcome == "best_and_reduction_pct")].spearman_rho.iloc[0]
text(s, 9.3, 5.1, 3.6, 1.6, [[("電路大小不是原因：", {"bold": True}), (f"AND 數與減少幅度的相關 ρ = {r_size:.2f}", {})]], 16)

# 7 research questions
s = slide("研究問題與假設", notes="【講者 A｜1:00】我們有兩個研究問題。RQ1：只看初始圖，能不能預測一個沒看過的電路能被最佳化多少。RQ2：能不能用圖結構找到相似的電路，借用它們的好流程。三個假設的結果先標在這裡，後面會一一說明證據。")
for i, (rq, q, hs) in enumerate([
        ("RQ1", "只看初始 AIG，能預測一個沒看過的電路「能被最佳化多少」嗎？",
         [("H3", "路徑特徵比規模特徵更能預測", "部分支持", GOLD)]),
        ("RQ2", "能用圖結構相似的已知電路，推薦合成流程給沒看過的電路嗎？",
         [("H1", "圖結構相近的電路，偏好相近的流程", "弱支持", GOLD),
          ("H2", "路徑特徵最能找到偏好相近的電路", "不支持", PINK)])]):
    x = 0.6 + i * 6.25
    box(s, x, 1.5, 5.9, 5.3, TINT)
    text(s, x + 0.35, 1.75, 5.2, 0.6, rq, 26, PINKD, True)
    text(s, x + 0.35, 2.4, 5.2, 1.3, q, 19, NAVY, True)
    for j, (h, d, v, c) in enumerate(hs):
        y = 4.0 + j * 1.3
        text(s, x + 0.35, y, 0.7, 0.5, h, 18, NAVY, True)
        text(s, x + 1.05, y, 3.0, 1.0, d, 16)
        chip(s, x + 4.2, y - 0.02, v, c, w=1.3)

# 8 graph theory basis
s = slide("圖論依據：從每張 AIG 算出 24 個特徵", notes="【講者 B｜1:00】我們把圖論概念轉成可以計算的特徵，分成五類。規模是頂點和邊；路徑是有向無環圖的最長路徑，以及輸出深度的分布；度數是扇出，也就是出度；反相是邊的屬性；子圖是局部重收斂，也就是一個訊號分成兩條路、在兩層內又會合的結構。右欄是為什麼它可能和最佳化有關。")
table(s, 0.6, 1.5, 12.1, [
    ["類別", "特徵", "圖論概念", "為什麼可能有關"],
    ["規模", "頂點數、邊數、AND 數", "頂點、邊", "大電路可改的地方多？"],
    ["路徑", "最長路徑、輸出層數平均與標準差、最寬一層佔比", "DAG 最長路徑", "balance 會縮短長路徑；深而不平衡的圖有改進空間"],
    ["度數", "平均／最大扇出、多扇出頂點比例", "出度", "訊號被大量共用，改寫受限制"],
    ["反相", "反相邊比例、AND 的反相輸入組合", "邊屬性", "反映原始邏輯組成（OR、XOR）"],
    ["子圖", "局部重收斂比例", "子圖", "重收斂結構常可化簡，如 x AND (x OR y) = x"],
], [1.1, 3.6, 1.8, 4.2], size=15, rowh=0.78)

# 9 three circuits
s = slide("三個代表電路：結構不同，結果也不同", notes="【講者 B｜1:00】用三個電路當例子。ss_pcm 很小又很淺；mem_ctrl 很深、輸出的深度差很多；vga_lcd 很大、很扁，還有一個訊號接到一萬多個閘。結果 mem_ctrl 能減少一半，另外兩個幾乎改不動。小的和大的都改不動，所以重點不是大小，而是結構。")
rows = [["特徵", "ss_pcm", "mem_ctrl", "vga_lcd"]]
for c, lab, fmt in [("n_and", "AND 閘數", "{:,.0f}"), ("depth", "最長路徑（深度）", "{:.0f}"),
                    ("std_po_level", "輸出層數標準差", "{:.1f}"), ("max_level_width_ratio", "最寬一層佔比", "{:.2f}"),
                    ("max_fanout", "最大扇出", "{:,.0f}"), ("best_and_reduction_pct", "最好的流程減少", "{:.1f}%")]:
    rows.append([lab] + [fmt.format(feats.at[d, c]) for d in ("ss_pcm", "mem_ctrl", "vga_lcd")])
table(s, 0.6, 1.5, 7.6, rows, [2.4, 1.6, 1.6, 1.6], size=15, rowh=0.62)
box(s, 8.6, 1.5, 4.1, 4.34, NAVY)
text(s, 8.9, 1.8, 3.5, 3.9, [[("觀察", {"bold": True, "color": SKY, "size": 18})],
                             "小又淺（ss_pcm）、大又扁（vga_lcd）都改不動",
                             "深、輸出深度不平均（mem_ctrl）能減少一半",
                             [("→ 重點是路徑結構，不是大小", {"bold": True, "color": WHITE})]], 16, "D7E3EE", space=12)

# 10 exploration heatmap
top = corr.reindex(corr.spearman_rho.abs().sort_values(ascending=False).index)
s = slide("探索：路徑特徵和最佳化幅度最相關", notes=f"【講者 B｜1:00】我們把 24 個特徵和 5 種結果算 Spearman 相關，用置換檢定算 p 值。和「能減少多少」最相關的都是路徑特徵，例如輸出平均層數 ρ 約 0.57；最寬一層的佔比是負相關。延遲對流程的敏感度則和扇出有關。但要注意：我們一次做了 120 個檢定，多重比較校正後最小 q 值是 {corr.bh_q.min():.3f}，所以這只是傾向，要用後面的預測實驗檢驗。")
image(s, ROOT / "figures/feature_correlation.png", 0.5, 1.35, 4.9, 5.75)
items = []
for f, o, lab in [("mean_po_level", "median_and_reduction_pct", "輸出平均層數 → 減少幅度"),
                  ("std_po_level", "best_and_reduction_pct", "輸出層數標準差 → 減少幅度"),
                  ("max_level_width_ratio", "best_and_reduction_pct", "最寬一層佔比 → 減少幅度"),
                  ("max_fanout", "delay_cv_pct", "最大扇出 → 延遲敏感度")]:
    r = corr[(corr.feature == f) & (corr.outcome == o)].iloc[0]
    items.append((lab, f"ρ = {r.spearman_rho:+.2f}", f"p = {r.perm_p:.3f}"))
for i, (lab, rho, p) in enumerate(items):
    y = 1.55 + i * 0.95
    text(s, 5.9, y, 4.3, 0.8, lab, 17, INK, True)
    text(s, 10.2, y, 1.5, 0.5, rho, 20, PINKD if "最寬" in lab else SKYD, True)
    text(s, 11.7, y + 0.05, 1.2, 0.5, p, 13, GREY)
box(s, 5.9, 5.45, 6.8, 1.35, TINT)
text(s, 6.15, 5.6, 6.3, 1.1, [[("注意：", {"bold": True, "color": PINKD}),
                               (f"共 120 個檢定，Benjamini–Hochberg 校正後最小 q = {corr.bh_q.min():.3f}，只能說「有傾向」。後面用留一預測檢驗。", {})]], 15)

# 11 methods
s = slide("方法：圖特徵 → 預測與推薦", notes="【講者 B｜1:00】RQ1 用 Ridge 線性迴歸，輸入某一類圖特徵，預測最好的流程能減少幾 %。RQ2 有三種做法：kNN 找 3 個圖結構最像的電路，推薦它們平均排名最好的流程；路徑閘門在預測縮小不到 5% 時改用全域平均，負值不另外截斷；圖核混合讓所有電路都投票，但越像的權重越大，參數 h 越大就越接近全域平均。混合方法的參數用巢狀交叉驗證，只在訓練電路裡選。")
for i, (head, lines) in enumerate([
        ("RQ1：預測最佳化潛力", ["模型：Ridge 線性迴歸", "輸入：一類圖特徵（取 log、標準化）", "輸出：最好的流程能減少幾 % AND",
                           "正則化強度：巢狀交叉驗證選擇"]),
        ("RQ2：推薦合成流程", ["kNN：找 3 個圖結構最像的訓練電路，推薦它們平均排名最好的流程",
                         "路徑閘門：路徑模型猜縮小不到 5%（含負值）就改用全域平均",
                         "圖核混合：所有訓練電路依相似度 exp(−d²/2h²) 加權投票",
                         "h → ∞ 時就等於全域平均；h 以巢狀交叉驗證選擇"])]):
    x = 0.6 + i * 6.25
    box(s, x, 1.5, 5.9, 5.2, TINT)
    text(s, x + 0.35, 1.75, 5.2, 0.6, head, 21, NAVY, True)
    text(s, x + 0.35, 2.55, 5.2, 4.0, lines, 17, bullet=True, space=14)

# 12 experiments
s = slide("五組對照實驗", notes="【講者 B｜1:00】這是我們的五組對照實驗。每一組都有明確改變的東西和固定的東西：A 比較不同類特徵能不能預測潛力；B 比較圖相似度推薦和全域平均；C 比較哪類特徵能找到相似電路；D 直接檢驗圖距離和流程偏好的關係；E 檢查推薦數量和切分方式的影響。")
table(s, 0.6, 1.5, 12.1, [
    ["實驗", "改變什麼", "固定什麼", "驗證"],
    ["A. 哪類特徵能預測潛力", "規模／路徑／度數／反相／子圖／全部", "Ridge、巢狀交叉驗證、留一", "H3"],
    ["B. 圖結構對推薦有沒有用", "圖相似度推薦 vs. 全域平均", "訓練電路、指標、推薦數", "H1"],
    ["C. 哪類特徵能找到相似電路", "五類特徵各自做 kNN 與圖核混合", "k = 3、留一", "H2"],
    ["D. 圖距離與偏好相似度", "各類特徵的電路間距離", "流程偏好相似度", "H1（Mantel）"],
    ["E. 預算與切分", "推薦 1／5／10／20 組；留一 vs. set2", "方法", "穩健性"],
], [3.0, 3.9, 3.2, 1.4], size=15, rowh=0.8)

# 13 evaluation
s = slide("評估：每次都是沒看過的電路", notes="【講者 B｜1:00】評估時，27 個電路輪流當成沒看過的測試電路，其餘 26 個當訓練。內層再對訓練電路做一次留一，用來選參數，測試電路完全不參與。RQ1 的主要指標是預測和真實值的排序相關；RQ2 的指標是推薦的流程在 1500 組裡有多少比例比它好，0 代表選到最好。")
for i in range(27):
    cx = 0.75 + (i % 9) * 0.62
    cy = 1.7 + (i // 9) * 0.62
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx), Inches(cy), Inches(0.42), Inches(0.42))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(PINK if i == 4 else SKYD); c.line.fill.background()
text(s, 0.6, 3.75, 5.8, 1.0, [[("1 個測試電路", {"bold": True, "color": PINKD}), ("（輪流 27 次）＋ ", {}),
                               ("26 個訓練電路", {"bold": True, "color": SKYD})],
                              "參數只在訓練電路內選（巢狀交叉驗證）"], 16, space=6)
text(s, 0.6, 5.0, 5.8, 1.6, [[("防止資料洩漏：", {"bold": True}), ("標準化、參數選擇都只看訓練電路", {})],
                             [("對照：", {"bold": True}), ("課程 set2 切分（9 個測試電路）", {})]], 16, bullet=True, space=8)
box(s, 7.0, 1.5, 5.7, 2.4, TINT)
text(s, 7.3, 1.7, 5.1, 2.1, [[("RQ1 指標", {"bold": True, "color": NAVY, "size": 19})],
                             "預測與真實值的 Spearman ρ（主要）、平均絕對誤差",
                             "顯著性：打亂答案重跑整個流程 1000 次"], 16, space=8)
box(s, 7.0, 4.15, 5.7, 2.6, TINT)
text(s, 7.3, 4.35, 5.1, 2.3, [[("RQ2 指標", {"bold": True, "color": NAVY, "size": 19})],
                              "推薦的流程在 1500 組中，有多少比例比它好（0 = 選到最好）",
                              "逐電路與全域基準做 Wilcoxon 成對檢定"], 16, space=8)

# 14 RQ1 result chart
w_pm, l_pm, p_pm = pt("ridge[path]", "mean")
w_ps, l_ps, p_ps = pt("ridge[path]", "ridge[size]")
s = slide(f"結果一：路徑特徵最能預測最佳化潛力", notes=f"【講者 C｜1:30】RQ1 的結果。用路徑特徵預測，排序相關 {RHO_PATH:.2f}，是所有特徵群組裡最好的，置換檢定 p = {P_PATH:.3f}；平均誤差 {P.at['ridge[path]','loo_mae']:.1f} 個百分點，顯著小於猜平均值（{w_pm} 勝 {l_pm} 輸，p = {p_pm:.3f}）。但和規模特徵逐電路比較，差異不顯著（{w_ps} 勝 {l_ps} 輸，p = {p_ps:.2f}），所以 H3 只算部分支持。另外，全部特徵放一起反而變差：27 個樣本配 24 個特徵，無關的特徵會稀釋訊號。")
groups = ["ridge[size]", "ridge[path]", "ridge[degree]", "ridge[all]"]
text(s, 0.6, 1.4, 6.0, 0.4, "留一驗證的排序相關（越高越好）", 15, GREY)
bar_chart(s, 0.5, 1.8, 6.4, 3.4, [GROUP[g[6:-1]] for g in groups], [round(P.at[g, "loo_spearman"], 2) for g in groups],
          "0.00", [1], vmax=0.85, size=14)
text(s, 0.6, 5.35, 6.0, 1.3, "反相、子圖模型被壓到接近平均值，留一 ρ 有負偏差而無意義，未列出（置換檢定已涵蓋這個偏差）。", 12, GREY)
stat(s, 7.4, 1.5, 2.6, f"{P.at['ridge[path]', 'loo_mae']:.1f}", "路徑特徵的平均誤差（百分點）", PINKD)
stat(s, 10.2, 1.5, 2.6, f"{P.at['mean', 'loo_mae']:.1f}", "猜平均值的平均誤差", GREY)
text(s, 7.4, 3.6, 5.3, 3.0, [
    [("vs. 猜平均值：", {"bold": True}), (f"{w_pm} 勝 {l_pm} 輸，p = {p_pm:.3f}", {})],
    [("vs. 規模特徵：", {"bold": True}), (f"{w_ps} 勝 {l_ps} 輸，p = {p_ps:.2f}（不顯著）", {})],
    [("set2 對照：", {"bold": True}), (f"路徑特徵同樣最好，ρ = {P.at['ridge[path]', 'set2_spearman']:.2f}", {})],
    [("全部特徵反而變差：", {"bold": True}), (f"ρ = {P.at['ridge[all]', 'loo_spearman']:.2f}", {})],
], 16, bullet=True, space=10)

# 15 RQ1 scatter
s = slide("預測 vs. 真實：mem_ctrl 是預測不到的離群值", notes="【講者 C｜1:00】這是三種特徵的預測值和真實值，虛線是完美預測。中間的路徑特徵最貼近對角線。右邊那個點是 mem_ctrl，真實能減少 52%，所有模型都只預測 15% 左右，因為訓練資料裡沒有類似的電路。")
image(s, ROOT / "figures/predict_scatter.png", 0.5, 1.4, 12.3, 4.9)
text(s, 0.6, 6.45, 12, 0.4, "留一預測值 vs. 真實值，虛線為完美預測。本組自製。", 12, GREY)

# 16 RQ2 result chart
order = ["random", "global", "knn[all]", "gate[path]", "kernel[path]", "kernel[all]", "oracle-knn"]
lab = {"random": "隨機", "global": "全域平均（基準）", "gate[path]": "路徑閘門", "oracle-knn": "作弊上限"}
names = [lab.get(m) or ("kNN·" if m.startswith("knn") else "混合·") + GROUP[m.split("[")[1][:-1]] for m in order]
s = slide("結果二：圖相似度推薦沒有勝過全域平均", notes=f"【講者 C｜1:00】RQ2 的結果。指標是推薦的流程有多少比例的流程比它好，越低越好。隨機約 0.48；全域平均最好的流程只有 {G1:.2f}，是很強的基準。kNN 全部特徵是 {K1:.2f}。路徑閘門在預測縮小不到 5% 時改用全域平均，留一是 {rec_sum.at['gate[path]','pct@1']:.3f}，{int(V1.at['gate[path]','wins'])} 勝 {int(V1.at['gate[path]','ties'])} 平 {int(V1.at['gate[path]','losses'])} 輸，p = {V1.at['gate[path]','wilcoxon_p']:.2f}，仍然沒有顯著贏過。負的預測不截成 0，因為它本來就低於 5%。就算作弊，用答案去挑鄰居，也只到 {rec_sum.at['oracle-knn','pct@1']:.2f}。")
text(s, 0.6, 1.4, 7.5, 0.4, "只推薦 1 組時，比它好的流程比例（留一，越低越好）", 15, GREY)
bar_chart(s, 0.5, 1.8, 7.6, 5.1, names, [round(rec_sum.at[m, "pct@1"], 3) for m in order], "0.000", [1], vmax=0.6, size=13)
box(s, 8.5, 1.5, 4.2, 5.2, TINT)
text(s, 8.8, 1.75, 3.7, 4.8, [
    [("全域平均很強：", {"bold": True}), (f"平均排在前 {100 * G1:.0f}%", {})],
    [("kNN 全部特徵：", {"bold": True}), (f"{V1.at['knn[all]', 'wins']} 勝 {V1.at['knn[all]', 'ties']} 平 {V1.at['knn[all]', 'losses']} 輸，p = {V1.at['knn[all]', 'wilcoxon_p']:.2f}", {})],
    [("路徑閘門：", {"bold": True}), (f"{rec_sum.at['gate[path]', 'pct@1']:.3f}，{int(V1.at['gate[path]', 'wins'])} 勝 {int(V1.at['gate[path]', 'ties'])} 平 {int(V1.at['gate[path]', 'losses'])} 輸，p = {V1.at['gate[path]', 'wilcoxon_p']:.2f}", {})],
    [("作弊上限也只到 ", {"bold": True}), (f"{rec_sum.at['oracle-knn', 'pct@1']:.3f}", {"bold": True, "color": PINKD})],
], 16, bullet=True, space=12)

# 17 per circuit
s = slide("逐電路：圖相似度在某些電路很有效，但失手更多", notes=f"【講者 C｜1:00】逐電路來看很有意思。上面這些電路，全域基準失敗，kNN 救回來：fpu 從 {pc.at['fpu','global']:.2f} 降到 {pc.at['fpu','knn[all]']:.2f}，tv80、iir 也一樣。但下面這些電路，全域基準本來就很好，kNN 反而變差很多，像 aes 從 {pc.at['aes','global']:.2f} 變成 {pc.at['aes','knn[all]']:.2f}。原因是只平均 3 個鄰居雜訊很大，全域平均用 26 個電路很穩定。")
image(s, ROOT / "figures/recommend_per_circuit.png", 0.4, 1.35, 12.5, 4.6)
text(s, 0.6, 6.1, 6.0, 0.8, [[("救回：", {"bold": True, "color": SKYD}),
                              (f"fpu {pc.at['fpu','global']:.2f}→{pc.at['fpu','knn[all]']:.2f}、tv80 {pc.at['tv80','global']:.2f}→{pc.at['tv80','knn[all]']:.2f}、iir {pc.at['iir','global']:.2f}→{pc.at['iir','knn[all]']:.2f}", {})]], 15)
text(s, 6.8, 6.1, 6.0, 0.8, [[("失手：", {"bold": True, "color": PINKD}),
                              (f"aes {pc.at['aes','global']:.2f}→{pc.at['aes','knn[all]']:.2f}、vga_lcd {pc.at['vga_lcd','global']:.2f}→{pc.at['vga_lcd','knn[all]']:.2f}", {})]], 15)

# 18 H1 mantel
gs = ["size", "path", "degree", "inversion", "subgraph", "all"]
s = slide("H1：只有反相結構相近的電路，偏好才較相近", notes=f"【講者 C｜1:00】直接檢驗 H1：電路兩兩之間的圖特徵距離，和它們流程偏好的相似度有沒有關係，負值代表距離越近、偏好越像。只有反相特徵顯著，ρ = {mantel.at['inversion','mantel_rho']:.2f}，p = {mantel.at['inversion','perm_p_one_sided']:.3f}。路徑特徵幾乎是零，所以 H2 不成立。這也說明：能預測『改進多少』的特徵，不等於能預測『該用哪個流程』。")
text(s, 0.6, 1.4, 7.0, 0.4, "圖特徵距離 vs. 流程偏好相似度（Mantel，負值 = 支持 H1）", 15, GREY)
bar_chart(s, 0.5, 1.8, 7.2, 4.6, [GROUP[g] for g in gs], [round(mantel.at[g, "mantel_rho"], 3) for g in gs],
          "0.00", [3], size=14)
box(s, 8.1, 1.5, 4.6, 5.2, NAVY)
text(s, 8.4, 1.8, 4.0, 4.7, [
    [("反相特徵：", {"bold": True, "color": WHITE}), (f"p = {mantel.at['inversion', 'perm_p_one_sided']:.3f}，唯一顯著", {})],
    [("路徑特徵：", {"bold": True, "color": WHITE}), (f"ρ = {mantel.at['path', 'mantel_rho']:.2f}，p = {mantel.at['path', 'perm_p_one_sided']:.2f}", {})],
    [("能預測「改進多少」≠ 能預測「該用哪個流程」", {"bold": True, "color": SKY})],
], 17, "D7E3EE", bullet=True, space=16)

# 19 hybrid
cc = kc.value_counts()
n_inf = int(cc.get("c=inf", 0))
s = slide("混合方法：巢狀交叉驗證自己選擇退回全域平均", notes=f"【講者 C｜1:00｜時間不夠可跳過】既然 kNN 和全域互補，我們試了圖核混合，讓參數 h 決定要多相信圖結構。h 只在訓練電路內選。結果用全部特徵時，27 次裡有 {n_inf} 次選了 h 無限大，也就是完全相信全域平均。代表連在訓練資料內部，圖相似度都無法穩定帶來好處。方法沒有過擬合，而是正確地退回比較穩的基準。")
stat(s, 0.6, 1.6, 4.5, f"{n_inf} / 27", "次選擇 h = ∞（等於全域平均）", PINKD, bigsize=54)
text(s, 0.6, 3.6, 5.2, 3.0, [
    "kNN：只看 3 個鄰居 → 雜訊大",
    "全域平均：26 個電路 → 穩定但忽略結構",
    "圖核混合：用 h 在兩者之間取捨",
    [("結論：訓練資料內部就沒有穩定的訊號", {"bold": True})],
], 17, bullet=True, space=12)
rows = [["h 的選擇", "次數"]] + [[k.replace("c=inf", "∞（= 全域平均）").replace("c=", "c = "), str(int(v))]
                                for k, v in sorted(cc.items(), key=lambda t: (t[0] == "c=inf", t[0]))]
table(s, 7.0, 1.6, 5.7, rows, [3.5, 1.5], size=16, rowh=0.6)
text(s, 7.0, 1.6 + 0.6 * len(rows) + 0.2, 5.7, 0.8, "h = c × 訓練電路兩兩距離的中位數；以混合·全部特徵為例。", 12, GREY)

# 20 demo
fpu_k, fpu_g = 1 - pc.at["fpu", "knn[all]"], 1 - pc.at["fpu", "global"]
aes_k, aes_g = 1 - pc.at["aes", "knn[all]"], 1 - pc.at["aes", "global"]
s = slide("現場示範", dark=True, notes=f"【講者 C｜3:00】現場示範。先跑 python demo.py fpu：圖結構最像的是 tinyRocket、iir、tv80，kNN 推薦的流程贏過 {fpu_k:.1%} 的流程，全域基準只贏過 {fpu_g:.1%}。再跑 python demo.py aes：最像的是同樣是 AES 的 aes_xcrypt，但借它的流程只贏過 {aes_k:.1%}，全域基準贏過 {aes_g:.1%}。結構最像、功能也相同，偏好卻不同。備案：如果現場環境出問題，改用展示網頁的操作示範區，或播放預先錄好的畫面。")
for i, (cmd, head, line, ok) in enumerate([
        ("python demo.py fpu", "成功的例子", f"kNN 推薦贏過 {fpu_k:.1%} 的流程；全域基準 {fpu_g:.1%}", True),
        ("python demo.py aes", "失敗的例子", f"最像 aes_xcrypt，借它的流程只贏過 {aes_k:.1%}；全域基準 {aes_g:.1%}", False)]):
    y = 1.6 + i * 2.35
    box(s, 0.6, y, 12.1, 2.05, NAVY2)
    text(s, 0.95, y + 0.3, 5.5, 0.6, cmd, 22, SKY, True)
    chip(s, 0.95, y + 1.05, head, SKY if ok else PINK, w=1.6)
    text(s, 6.6, y + 0.3, 5.8, 1.5, line, 18, WHITE)
text(s, 0.6, 6.4, 12, 0.5, "其他：python visualize_aig.py --design i2c --cone 0 --depth 5（畫 AIG）｜備案：展示網頁的操作示範區", 14, "C6D6E6")

# 21 failure analysis
s = slide("失敗分析：為什麼推薦沒有成功", notes="【講者 D｜1:00】整理失敗的原因。kNN 輸給全域平均，是因為只看 3 個鄰居雜訊太大；混合方法退回全域，代表訓練資料裡就沒有穩定的訊號；aes 的例子說明全域統計量抓不到合成操作真正作用的局部結構；作弊上限也只小勝，代表借整組流程這個做法本身就有限。")
table(s, 0.6, 1.5, 12.1, [
    ["現象", "可能原因", "證據"],
    ["kNN 平均輸給全域基準", "只平均 3 個鄰居，雜訊大", "逐電路：互補，但失手更多"],
    ["圖核混合退回全域基準", "訓練資料內部就沒有穩定訊號", f"全部特徵 27 次中 {n_inf} 次選 h = ∞"],
    ["結構最像，偏好卻不同", "全域統計量抓不到局部結構", f"aes 借 aes_xcrypt 的流程：{pc.at['aes','global']:.2f} → {pc.at['aes','knn[all]']:.2f}"],
    ["連作弊上限都只小勝", "借整組流程的天花板低", f"{G1:.3f} → {rec_sum.at['oracle-knn','pct@1']:.3f}，p = {V1.at['oracle-knn','wilcoxon_p']:.2f}"],
    ["全部特徵不如只用路徑", "27 個樣本配 24 個特徵", f"ρ {P.at['ridge[all]','loo_spearman']:.2f} vs. {RHO_PATH:.2f}"],
    ["mem_ctrl 預測不到", "離群值，沒有類似的訓練電路", "真實 51.6%，預測約 15%"],
], [3.4, 3.9, 4.8], size=15, rowh=0.72)

# 22 statistical pitfalls
s = slide("我們踩過、也修正過的三個坑", notes="【講者 D｜1:00｜時間不夠可跳過】第一，留一驗證下，猜平均值的排序相關會剛好是負 1，這是方法本身的偏差，不是真的負相關，我們改用平均誤差比較，p 值用置換檢定處理。第二，探索時做了 120 個檢定，校正後都不顯著，所以我們把它當成假設，再用預測實驗檢驗。第三，官方資料 mem_ctrl 的初始 AND 數兩個檔案不一致，我們採用流程實際開始跑的那張圖。")
for i, (big, head, body) in enumerate([
        ("−1.00", "留一驗證的負偏差", "猜平均值的排序相關剛好是 −1：拿掉高值電路，平均就變低。改用平均誤差比較，p 值以置換檢定處理"),
        (f"q = {corr.bh_q.min():.3f}", "多重比較", "探索做了 120 個檢定，校正後無一 < 0.05。改當假設，再用留一預測檢驗"),
        ("16,307 vs 18,092", "官方資料不一致", "mem_ctrl 的初始 AND 數兩個檔案不同。採用流程實際開始跑的初始圖")]):
    x = 0.6 + i * 4.1
    box(s, x, 1.5, 3.8, 5.2, TINT)
    text(s, x + 0.3, 1.8, 3.3, 0.8, big, 30 if i < 2 else 24, PINKD, True)
    text(s, x + 0.3, 2.8, 3.3, 0.6, head, 19, NAVY, True)
    text(s, x + 0.3, 3.5, 3.3, 3.0, body, 15)

# 23 limits and next steps
s = slide("限制與下一步", notes="【講者 D｜1:00】限制：只有 27 個電路，set2 只有 9 個測試電路；指標以 AND 數為主；只用了初始圖；推薦結果是查表評估，沒有用 ABC 重跑。下一步：改用局部子圖特徵或 GNN 學圖表示，以及改成預測每個操作的效果，而不是借整組流程。")
for i, (head, lines) in enumerate([
        ("限制", ["只有 27 個電路；set2 只有 9 個測試電路，差異都不顯著", "RQ1 的假設來自同一批資料，留一預測是檢驗而非獨立確認",
                "指標以 AND 數為主；只使用初始圖", "推薦以資料中的 1500 組答案查表評估，未用 ABC 重跑"]),
        ("下一步", ["局部子圖特徵（cut、k 層鄰域），對應合成操作實際改寫的範圍", "用 GNN 學習圖表示，與手工特徵比較",
                  "改成預測每個操作的效果，而不是借用整組流程", "安裝 ABC，實際執行推薦的流程驗證"])]):
    x = 0.6 + i * 6.25
    box(s, x, 1.5, 5.9, 5.2, TINT if i == 0 else NAVY)
    text(s, x + 0.35, 1.75, 5.2, 0.6, head, 22, NAVY if i == 0 else SKY, True)
    text(s, x + 0.35, 2.55, 5.2, 4.0, lines, 16, INK if i == 0 else "E6EEF6", bullet=True, space=12)

# 24 conclusion
s = slide("結論", dark=True, notes="【講者 D｜1:00】總結。AIG 的路徑結構能預測一個電路能被最佳化多少，但要決定該用哪個流程，需要比全域圖統計量更細的結構資訊。挑對圖概念比堆特徵重要；而一個簡單、穩定的基準，往往比看起來聰明的方法更難贏。")
text(s, 0.6, 1.5, 12.1, 1.6, "AIG 的路徑結構能預測「能被最佳化多少」；要決定「該用哪個流程」，需要比全域圖統計量更細的結構資訊", 26, WHITE, True, line=1.2)
for i, (big, lab) in enumerate([(f"ρ = {RHO_PATH:.2f}", "路徑特徵預測最佳化潛力（p = %.3f）" % P_PATH),
                                 (f"p = {mantel.at['inversion', 'perm_p_one_sided']:.3f}", "只有反相結構與流程偏好相關"),
                                 (f"{G1:.2f}", "全域平均基準，圖相似度方法都沒有顯著勝過")]):
    stat(s, 0.6 + i * 4.1, 3.85, 3.8, big, lab, SKY if i < 2 else PINK, "D7E3EE", 40)
text(s, 0.6, 6.0, 12, 0.6, "挑對圖概念比堆特徵重要；簡單穩定的基準，往往最難贏", 18, GOLD)

# 25 AI & references
s = slide("AI 使用揭露、分工與參考文獻", notes="【講者 D｜0:30】AI 使用：我們用 Claude Code 協助解讀資料、撰寫程式、設計實驗和撰寫文件，完整過程記錄在 RESEARCH_LOG.md。查核方式和分工請依實際情況補充。")
text(s, 0.6, 1.5, 5.9, 0.5, "AI 使用揭露", 20, NAVY, True)
text(s, 0.6, 2.1, 5.9, 3.2, [
    [("工具：", {"bold": True}), ("Claude Code（Claude Opus 5.5）", {})],
    [("範圍：", {"bold": True}), ("解讀資料、撰寫分析程式與網頁、設計實驗與統計檢定、撰寫文件", {})],
    [("紀錄：", {"bold": True}), ("完整過程見 RESEARCH_LOG.md", {})],
    [("查核方式：", {"bold": True}), ("待填", {"color": "B07A00"})],
], 15, bullet=True, space=8)
text(s, 0.6, 5.0, 5.9, 0.5, "成員分工", 20, NAVY, True)
text(s, 0.6, 5.55, 5.9, 1.0, "待填", 15, "B07A00")
text(s, 7.0, 1.5, 5.7, 0.5, "參考文獻", 20, NAVY, True)
text(s, 7.0, 2.1, 5.7, 4.6, [
    "A. B. Chowdhury, B. Tan, R. Karri, S. Garg, “OpenABC-D: A Large-Scale Dataset for Machine Learning Guided Integrated Circuit Synthesis,” arXiv:2110.11292, 2021. DOI 10.5281/zenodo.6399454",
    "NYU-MLDA/OpenABC, github.com/NYU-MLDA/OpenABC（BSD-3-Clause）",
    "Berkeley ABC, people.eecs.berkeley.edu/~alanmi/abc",
    "圖表皆由本組依 OpenABC-D 資料自製",
], 13, bullet=True, space=10)

# 26 Q&A
s = slide(dark=True, notes="【全員｜約 5 分鐘】問答。時間規劃：簡報加示範約 24.5 分鐘（含 2 張可跳過的投影片則約 26.5 分鐘），留約 5 分鐘問答。常見問題的準備：為什麼沒贏基準（作弊上限、混合方法退回、aes 反例）；圖論在哪裡（特徵與 Mantel 檢定）；為什麼用 Spearman 與置換檢定（樣本少、有離群值）；mem_ctrl 不一致；為什麼不用 GNN（27 張圖容易過擬合）；AI 用在哪裡、怎麼查核。")
text(s, 0.8, 2.3, 11.7, 1.4, "謝謝，歡迎提問", 48, WHITE, True)
text(s, 0.8, 4.0, 11.7, 1.2, ["展示網頁：待填", "GitHub：待填"], 18, GOLD, space=6)

prs.save(OUT)
print(f"saved {OUT} ({COUNT[0]} slides)")
