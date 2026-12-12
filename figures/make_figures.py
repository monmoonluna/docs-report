"""Vẽ toàn bộ hình cho slide (16:9, chữ to) từ kết quả đã chạy. Chạy lại khi có số mới → hình tự cập nhật.

    ../convirt_repro/.venv/Scripts/python make_figures.py        (từ thư mục figures/)

Ra figures/*.png (150 dpi, 2000 px ngang).
Ô nào chưa có số → ghi "đang chạy" trên hình, không bịa.

Chỉ phần hình: không tiêu đề, không câu kết luận, không chú thích dài — những thứ đó ghi trên slide.
Sơ đồ:  fig1 quy trình tái lập · fig2 ConVIRT → CLIP dạng công tắc
Biểu đồ: fig3 RSNA hiệu quả dữ liệu · fig4 zero-shot X-quang · fig5 truy hồi · fig6 prompt ImageNet
         fig7 loss tiền huấn luyện IU · fig8 CheXpert linear · fig9 kiểm tra phủ định · fig10 loss mức 3 · fig11 mức 1 so với paper · fig12 cỡ mô hình · fig13 few-shot
         fig14 kết quả mức 3 · fig15 t-SNE ([V] Fig. 3)
         fig16 cải tiến CLIP · fig17 WiSE-FT · fig18 loss tiền huấn luyện ↔ kết quả cuối ([V] Fig. 4)
         fig19 kiểm chứng khâu đánh giá: mốc ImageNet / ngẫu nhiên so với paper (slide dự phòng D0e)
Phần cải tiến / trực giác: fig21 forest plot cải tiến · fig22 sơ đồ A, B · fig23 học tương phản + InfoNCE · fig24 linear
         probe / fine-tune, AUC, P@k · fig25 một cặp IU + câu lặp (có ảnh IU → không commit, xem .gitignore) · fig26 chỉ biểu đồ câu lặp, tô theo nhóm cùng nghĩa (commit được)
         · fig27 EDA dữ liệu nhóm dùng: quy mô, câu / ảnh mỗi cặp IU, tỉ lệ nhãn train / test (slide 18)
         · fig28 một mẫu thật của từng tập IU / RSNA / CheXpert / 8×200 (có ảnh → không commit) (slide 18)
Sơ đồ:  fig20 pipeline của paper ConVIRT, kèm câu hỏi kiểm và phần nhóm làm (slide 5, 17)
Bản chỉ ConVIRT (không có cột CLIP, cho slide ConVIRT): fig3/fig4/fig5/fig8 thêm hậu tố _convirt.
Bản chỉ CLIP: fig1_quy_trinh_tai_lap_clip · fig23_tuong_phan_clip (ma trận N×N, tham số CLIP)
         · fig31_danh_doi_clip (zero-shot X-quang ↔ ảnh thường qua các vòng) · fig32_he_chon_so_clip_goc (hệ được chọn so với CLIP B/16 gốc).
Chỉ vẽ lại một hình: python -c "import make_figures as m; m.fig19_kiem_chung()"
Màu: bảng categorical mặc định của skill dataviz (đã chạy validate_palette: PASS; xanh ngọc < 3:1 → luôn có nhãn số).
"""
import glob
import json
import math
import os
import re

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CR = os.path.join(ROOT, "convirt_repro")
CL = os.path.join(ROOT, "clip_repro")

# ---- vai trò màu (light) ----
SURFACE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C_CONVIRT, C_CLIP, C_IMAGENET, C_RANDOM = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
BOX, BOX_EDGE, OK, BAD = "#f4f3f0", "#c9c8c2", "#1a7f37", "#b42318"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 20, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "legend.frameon": False, "svg.fonttype": "path", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})
W, H = 13.33, 7.5


def vn(x, d=1):
    """Số thập phân kiểu Việt Nam: 63.32 → '63,32'."""
    return f"{x:.{d}f}".replace(".", ",")


def jl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def mean_std(rows):
    v = [r["test"] for r in rows]
    if not v:
        return None, None
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def save(fig, name):
    for ext in ("png",):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=150)
    plt.close(fig)
    print("  →", name)


# ================================================================ sơ đồ
def box(ax, x, y, w, h, text, fc=BOX, ec=BOX_EDGE, color=INK, size=14, weight="normal", lw=1.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=ec,
                                lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight,
            linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=1.8, color=color))


def canvas(ylim):
    """Chỉ phần sơ đồ — tiêu đề và lời giải thích ghi trên slide."""
    fig = plt.figure(figsize=(W, H * (ylim[1] - ylim[0]) / 0.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def fig1():
    fig, ax = canvas((0.08, 0.84))
    cols = [(0.03, "Dữ liệu"), (0.37, "Tiền huấn luyện"), (0.68, "Đánh giá")]
    for x, t in cols:
        ax.text(x, 0.80, t, fontsize=17, weight="bold", color=INK2)
    # làn ConVIRT
    ax.text(0.03, 0.735, "ConVIRT", fontsize=16, weight="bold", color=C_CONVIRT)
    box(ax, 0.03, 0.60, 0.29, 0.10, "MIMIC-CXR · 217k cặp ảnh–báo cáo\n(cần quyền PhysioNet)", color=MUTED, ls="--")
    box(ax, 0.03, 0.46, 0.29, 0.11, "IU X-ray · 3,8k cặp (mở)\nnhỏ hơn ~57 lần", fc="#eaf2fc", ec=C_CONVIRT, lw=2.2,
        weight="bold")
    box(ax, 0.37, 0.46, 0.27, 0.24, "ResNet50 (ImageNet)\n+ ClinicalBERT\nInfoNCE hai chiều\n\n[GPU] 1 + 8 thí nghiệm\n(Table 3–4) + 5 kiểu CLIP",
        size=13.5)
    box(ax, 0.68, 0.46, 0.29, 0.24, "[CPU] RSNA linear 1/10/100%\nCheXpert linear 1/10%\nTruy hồi CheXpert 8×200\nZero-shot RSNA, CheXpert",
        size=13.5)
    arrow(ax, 0.32, 0.515, 0.37, 0.56); arrow(ax, 0.64, 0.58, 0.68, 0.58)
    # làn CLIP
    ax.text(0.03, 0.385, "CLIP", fontsize=16, weight="bold", color=C_CLIP)
    box(ax, 0.03, 0.25, 0.29, 0.10, "WIT · 400 triệu cặp ảnh–văn bản\n(không công bố)", color=MUTED, ls="--")
    box(ax, 0.03, 0.11, 0.29, 0.11, "Trọng số chính thức\nViT-B/32 (openai/CLIP)", fc="#fdeee7", ec=C_CLIP, lw=2.2,
        weight="bold")
    box(ax, 0.37, 0.25, 0.27, 0.10, "Huấn luyện lại: 592 V100 × 18 ngày\n→ không làm", color=MUTED, ls="--", size=13)
    box(ax, 0.37, 0.11, 0.27, 0.11, "Bỏ qua — dùng thẳng\ntrọng số đã huấn luyện", size=13.5)
    box(ax, 0.68, 0.11, 0.29, 0.24, "Zero-shot ImageNet + 6 tập\n(3 kiểu prompt)\nLinear probe (L-BFGS)\n+ cùng các bài X-quang ở trên",
        size=13.5)
    arrow(ax, 0.32, 0.165, 0.37, 0.165); arrow(ax, 0.64, 0.165, 0.68, 0.20)
    arrow(ax, 0.825, 0.35, 0.825, 0.46, color=C_CLIP)
    ax.text(0.835, 0.405, "so trên cùng bài", fontsize=12, color=C_CLIP, va="center")
    save(fig, "fig1_quy_trinh_tai_lap")


def fig20_pipeline():
    """Pipeline của paper ConVIRT ([V] Sec. 2–5) theo 4 giai đoạn; dưới mỗi giai đoạn: paper dùng gì, nhóm làm gì
    (câu hỏi mỗi giai đoạn trả lời chỉ nói miệng, không ghi trên hình). Thay fig1 cho slide ConVIRT (fig1 có thêm làn CLIP)."""
    fig, ax = canvas((0.06, 0.96))
    xs, w = [0.11, 0.335, 0.56, 0.785], 0.19
    stages = [
        ("① Tiền huấn luyện", "Cặp ảnh X-quang – báo cáo\nt_v: cắt, lật, xoay, sáng\nt_u: lấy 1 câu\nResNet50 f_v · BERT f_u\n"
                              "→ g_v, g_u (512 chiều)\nInfoNCE hai chiều\nτ 0,1 · λ 0,75"),
        ("② Chuyển giao", "Bỏ f_u, g_v, g_u; giữ f_v\n\nLinear probe (đóng băng f_v)\nFine-tune (cập nhật f_v)\n\n"
                          "1% / 10% / 100% nhãn"),
        ("③ Truy hồi zero-shot", "CheXpert 8×200\n\nẢnh → ảnh (h_v)\nVăn bản → ảnh (g_v · g_u)\n\nPrecision@k"),
        ("④ Phân tích", "τ, batch, phép chiếu (Table 3)\nSo SimCLR, MoCo (Table 4)\nLoss ↔ kết quả (Fig. 4)\n"
                        "t-SNE (Fig. 3)"),
    ]
    paper = ["MIMIC-CXR\n217 nghìn cặp", "RSNA, CheXpert,\nCOVIDx, MURA", "8×200: 80 ảnh,\n40 câu truy vấn",
             "Mỗi thiết lập\n1 lần chạy"]
    ours = ["IU X-ray 3,8 nghìn cặp\n(nhỏ hơn ~57 lần)", "RSNA, CheXpert\n(không COVIDx, MURA)",
            "8×200 + bộ lớn\n+ zero-shot phân loại", "Như paper\n+ 3 seed, bootstrap"]
    for i, (x, (title, body)) in enumerate(zip(xs, stages)):
        ax.text(x + w / 2, 0.925, title, ha="center", fontsize=16, weight="bold", color=INK)
        box(ax, x, 0.55, w, 0.34, body, size=12.5)
        box(ax, x, 0.32, w, 0.16, paper[i], color=INK2, size=12.5, ls="--")
        box(ax, x, 0.10, w, 0.18, ours[i], fc="#eaf2fc", ec=C_CONVIRT, lw=2, size=12.5, weight="bold")
        if i < 3:
            arrow(ax, x + w + 0.004, 0.72, xs[i + 1] - 0.004, 0.72, color=INK2)
    ax.text(0.01, 0.40, "Paper", fontsize=14, weight="bold", color=INK2, va="center")
    ax.text(0.01, 0.19, "Nhóm", fontsize=14, weight="bold", color=C_CONVIRT, va="center")
    save(fig, "fig20_pipeline")


def fig21_forest(base="Mặc định", name="fig21_forest_cai_tien", only=None):
    """Slide 25: mỗi cải tiến so với ConVIRT mặc định — Δ và KTC 95% bootstrap hai tầng (results/significance.md).
    Chấm đặc = KTC không chứa 0 (xanh: tăng, đỏ: giảm có ý nghĩa); chấm rỗng = chưa kết luận.
    base="A + B", only=[...]: cùng hình nhưng so với A + B (fig29, bước 23–28)."""
    path = os.path.join(CR, "results", "significance.md")
    if not os.path.exists(path):
        print("  (bỏ forest plot: chưa chạy significance.py)"); return
    num = lambda t: float(t.replace("−", "-").replace("+", ""))
    rows = {}
    for line in open(path, encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 6 and c[0].endswith(f" so với {base}") and c[5].startswith("["):
            lo, hi = c[5].strip("[]").split(";")
            rows[(c[0][: -len(f" so với {base}")], c[1])] = (num(c[4]), num(lo), num(hi))
    configs = [("A", "A: câu trùng = cặp dương"), ("B", "B: + loss ảnh–ảnh"), ("A + B", "A + B"),
               ("C", "C: EMA trọng số"), ("A + B + C", "A + B + C"), ("A + B, batch 128", "A + B, batch 128"),
               ("A + B, mở BERT", "A + B, mở toàn bộ BERT"), ("A + B, 100 epoch", "A + B, 100 epoch"),
               ("A mở rộng + B", "A mở rộng + B"), ("A + B, khởi tạo MoCo", "A + B, khởi tạo MoCo"),
               ("A + B, τ 0.05", "A + B, τ 0.05"), ("A + B, τ 0.01", "A + B, τ 0.01"),
               ("A + B + D (GLoRIA)", "A + B + D (vùng–từ)"), ("A + B + I (ảnh–ảnh theo bệnh)", "A + B + I (ảnh–ảnh)"), ("A + B + W (trọng số tự học)", "A + B + W (tự học)"), ("A + B + M (đa tỉ lệ)", "A + B + M (đa tỉ lệ)"), ("A mở rộng + B + I (S + I)", "S + I"), ("A + B + D + M (L + M)", "L + M"), ("Cả 5 ý tưởng (S + L + I + W + M)", "Cả 5 ý tưởng"),
               ("A + B + V (đa góc nhìn)", "A + B + V (đa góc nhìn)"), ("A + B + G (loss SigLIP)", "A + B + G (SigLIP)"),
               ("A + B + P (BiomedBERT)", "A + B + P (BiomedBERT)"), ("A + B + C (ConvNeXt-T)", "A + B, ConvNeXt-T")]
    configs = [c for c in configs if any(k[0] == c[0] for k in rows) and (only is None or c[0] in only)]
    metrics = [("RSNA 1% AUC", "RSNA 1% (AUC)"), ("Ảnh→ảnh bộ lớn P@10 (1.120 truy vấn)", "Ảnh→ảnh (bộ lớn)"),
               ("Văn bản→ảnh bộ lớn P@10 (160 câu)", "Văn bản→ảnh (bộ lớn)"), ("Zero-shot RSNA", "Zero-shot RSNA (AUC)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(W, max(H, 0.42 * len(configs) + 1.6)), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.11, wspace=0.12)
    ys = list(range(len(configs)))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        ax.axvline(0, color=INK2, lw=1.4, zorder=1)
        for y, (cfg, _) in zip(ys, configs):
            r = rows.get((cfg, key))
            if r is None:
                continue
            d, lo, hi = r
            sig = lo > 0 or hi < 0
            col = (C_CONVIRT if lo > 0 else BAD) if sig else MUTED
            ax.plot([lo, hi], [y, y], color=col, lw=2.2, zorder=2)
            ax.plot(d, y, "o", ms=10, color=col, mfc=col if sig else SURFACE, mew=2, zorder=3)
            ax.text(max(hi, d + 0.9) + 0.3, y, ("+" if d > 0 else "−" if d < 0 else "") + vn(abs(d)), va="center", fontsize=11.5,
                    color=INK if sig else INK2)
        ax.set_title(title, fontsize=14)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ("+" if v > 0 else "−" if v < 0 else "") + vn(abs(v), 0)))
        lo_all = min(rows[(c, key)][1] for c, _ in configs if (c, key) in rows)
        hi_all = max(rows[(c, key)][2] for c, _ in configs if (c, key) in rows)
        ax.set_xlim(min(lo_all, -1) - 0.5, hi_all + 2.2)
    axes[0].set_yticks(ys, [lab for _, lab in configs], fontsize=13)
    for t, (cfg, _) in zip(axes[0].get_yticklabels(), configs):
        t.set_weight("bold" if cfg == "A + B" else "normal")
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.6, 0.02, f"Chênh so với {'ConVIRT mặc định' if base == 'Mặc định' else base} (điểm), KTC 95% bootstrap hai tầng (3 seed × mẫu test)",
             ha="center", fontsize=12.5, color=INK2)
    handles = [Line2D([], [], marker="o", ms=10, color=C_CONVIRT, lw=2.2, label="tăng có ý nghĩa"),
               Line2D([], [], marker="o", ms=10, color=BAD, lw=2.2, label="giảm có ý nghĩa"),
               Line2D([], [], marker="o", ms=10, color=MUTED, mfc=SURFACE, mew=2, lw=2.2, label="chưa kết luận (KTC chứa 0)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=3, fontsize=12.5)
    save(fig, name)


def fig29_so_voi_ab():
    """Slide 25 / dự phòng: các ý tưởng bước 23–30 so với A + B (bản chính) — không cái nào hơn trên mọi thước đo."""
    fig21_forest("A + B", "fig29_so_voi_ab", ["A mở rộng + B", "A + B, khởi tạo MoCo", "A + B, τ 0.05", "A + B, τ 0.01",
                 "A + B + C", "A + B + D (GLoRIA)", "A + B + I (ảnh–ảnh theo bệnh)", "A + B + W (trọng số tự học)",
                 "A + B + M (đa tỉ lệ)", "A mở rộng + B + I (S + I)", "A + B + D + M (L + M)",
                 "Cả 5 ý tưởng (S + L + I + W + M)", "A + B + V (đa góc nhìn)", "A + B + G (loss SigLIP)",
                 "A + B + P (BiomedBERT)", "A + B + C (ConvNeXt-T)"])


def fig30_ab_so_mac_dinh():
    """Phần cải tiến A + B: ConVIRT mặc định so với "Cải tiến" (= A + B); chấm = từng seed tiền huấn luyện, gạch = trung bình
    3 seed. Chênh lệch và KTC 95% không ghi trên hình (nằm ở slide / báo cáo, results/significance.md).
    Đủ 5 thước đo của phần cải tiến (không chỉ chọn ô tăng): 4 ô dùng biểu diễn ảnh, ô cuối zero-shot (ngang, nhưng ổn định hơn)."""
    from sklearn.metrics import roc_auc_score
    P = os.path.join(CR, "results", "persample")
    groups = [("Mặc định", ["default", "seed1", "seed2"], MUTED),
              ("Cải tiến", ["convirt_fn_ssl", "convirt_fn_ssl_s1", "convirt_fn_ssl_s2"], C_CONVIRT)]   # A + B
    simclr_n = ["simclr", "simclr_s1", "simclr_s2"]
    names = [n for _, ns, _ in groups for n in ns] + simclr_n
    if not all(os.path.exists(os.path.join(P, n + ".npz")) for n in names):
        print("  (bỏ fig30: thiếu results/persample)"); return
    d = {n: dict(np.load(os.path.join(P, n + ".npz"))) for n in names}
    # CheXpert linear 1% (5 lần probe mỗi seed tiền huấn luyện) — results/chexpert.jsonl, chưa có điểm từng ảnh để bootstrap
    chex = {}
    for r in jl(os.path.join(CR, "results", "chexpert.jsonl")):
        if r["mode"] == "linear" and r["init"] in ("convirt", "simclr") and abs(r["fraction"] - 0.0895) < 1e-3:
            ck = r["checkpoint"].replace("\\", "/").split("/")[-2]
            chex.setdefault("default" if ck == "convirt_iu" else ck, []).append(r["test"])
    rsna = lambda n: 100 * np.mean([roc_auc_score(d[n]["rsna_y"], s) for s in d[n]["rsna_probe"]])
    panels = [("RSNA 1%", rsna, True), ("CheXpert 1%", lambda n: np.mean(chex[n]), True),
              ("Ảnh→ảnh 8×200", lambda n: d[n]["ii"].mean(), True), ("Ảnh→ảnh bộ lớn", lambda n: d[n]["ii_large"].mean(), True),
              ("Zero-shot RSNA", lambda n: 100 * roc_auc_score(d[n]["rsna_y"], d[n]["zs_rsna"]), False)]
    fig, axes = plt.subplots(1, len(panels), figsize=(W, H))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.84, bottom=0.17, wspace=0.42)
    for ax, (title, fn, has_ref) in zip(axes, panels):
        allv, means = [], []
        for i, (lab, ns, col) in enumerate(groups):
            vals = [fn(n) for n in ns]
            allv += vals
            m = float(np.mean(vals)); means.append(m)
            ax.scatter([i] * 3, vals, s=60, color=col, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [m, m], color=INK2 if i == 0 else col, lw=3.2, zorder=2)
            ax.text(i + 0.3 if i else i - 0.3, m, vn(m), va="center", ha="left" if i else "right", fontsize=12.5,
                    color=INK if i else INK2, weight="bold" if i else "normal")
            ax.text(i, 0.03, "± " + vn(float(np.std(vals))), transform=ax.get_xaxis_transform(), ha="center", fontsize=11, color=INK2)
        if has_ref:
            r = float(np.mean([fn(n) for n in simclr_n]))
            ax.axhline(r, color=C_IMAGENET, lw=1.6, ls="--", zorder=1)
            ax.text(-0.85, r, "SimCLR " + vn(r), ha="left", va="bottom", fontsize=10.5, color=INK2)
            allv.append(r)
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.2 + 0.5
        ax.set_ylim(lo - 1.6 * pad, hi + pad)
        ax.set_xlim(-0.9, 1.85)
        ax.set_xticks([0, 1], [g[0].replace(" ", "\n") for g in groups], fontsize=14, weight="bold", linespacing=1.1)
        for t, (_, _, col) in zip(ax.get_xticklabels(), groups):
            t.set_color(INK2 if col == MUTED else col)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
        ax.set_title(title, fontsize=14, pad=14)
    handles = [Patch(color=MUTED, label="Mặc định (ConVIRT gốc)"), Patch(color=C_CONVIRT, label="Cải tiến (A + B)"),
               Line2D([], [], marker="o", ls="", ms=8, color=MUTED, label="từng seed"),
               Line2D([], [], color=INK2, lw=3, label="trung bình"),
               Line2D([], [], color=C_IMAGENET, lw=1.6, ls="--", label="SimCLR chỉ ảnh")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=5, fontsize=11.5, handlelength=1.4)
    fig.text(0.5, 0.015, "AUC (RSNA, CheXpert, zero-shot), P@10 (ảnh→ảnh). ± = độ lệch chuẩn qua 3 seed.",
             ha="center", fontsize=11, color=INK2)
    save(fig, "fig30_ab_so_mac_dinh")


def fig22_cai_tien_ab():
    """Slide 23: cải tiến A (ma trận đích: câu trùng = cặp dương) và B (thêm nhánh ảnh–ảnh) cạnh ConVIRT gốc."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("t", [SURFACE, C_CONVIRT])
    fig = plt.figure(figsize=(W, H))
    texts = ["\"the lungs\nare clear.\"", "\"small left\neffusion.\"", "\"the lungs\nare clear.\"", "\"heart size\nnormal.\""]
    gold = np.eye(4)
    soft = np.eye(4); soft[0, [0, 2]] = soft[2, [0, 2]] = 0.5
    for k, (M, title, x0) in enumerate([(gold, "(a) ConVIRT gốc: đích one-hot", 0.04),
                                        (soft, "(b) A: câu trùng = cặp dương", 0.355)]):
        ax = fig.add_axes([x0 + 0.06, 0.2, 0.22, 0.5])
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                if M[i, j] > 0:
                    ax.text(j, i, vn(M[i, j], 1 if M[i, j] < 1 else 0), ha="center", va="center", fontsize=13,
                            color=SURFACE if M[i, j] > 0.6 else INK, weight="bold")
        if k == 0:
            for i, j in [(0, 2), (2, 0)]:
                ax.text(j, i, "✗", ha="center", va="center", fontsize=20, color=BAD)
        ax.set_xticks(range(4), texts, fontsize=10, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(4), [f"ảnh {i + 1}" for i in range(4)], fontsize=12)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color=BOX_EDGE, lw=1); ax.grid(which="major", visible=False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=14, pad=12)
    fig.text(0.04, 0.08, "✗ = ảnh 1 và câu của ảnh 3 giống hệt nghĩa nhưng bị coi là cặp âm (âm tính giả)",
             fontsize=12, color=BAD)
    ax = fig.add_axes([0.68, 0.06, 0.31, 0.8]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.97, "(c) Cải tiến B: thêm loss ảnh–ảnh", ha="center", fontsize=14, weight="bold", color=INK)
    box(ax, 0.32, 0.84, 0.36, 0.08, "ảnh x_v", size=12.5)
    box(ax, 0.02, 0.66, 0.42, 0.09, "khung nhìn 1\nt_v(x_v)", size=11.5)
    box(ax, 0.56, 0.66, 0.42, 0.09, "khung nhìn 2\nt_v(x_v)", size=11.5, fc="#eaf2fc", ec=C_CONVIRT)
    box(ax, 0.02, 0.48, 0.96, 0.08, "f_v: ResNet50 dùng chung → h_v của mỗi khung", size=11.5)
    box(ax, 0.02, 0.3, 0.3, 0.08, "g_v", size=12)
    box(ax, 0.42, 0.3, 0.56, 0.08, "g_s (mới)", size=12, fc="#eaf2fc", ec=C_CONVIRT)
    box(ax, 0.02, 0.11, 0.36, 0.1, "InfoNCE với câu\n(như ConVIRT)", size=11.5)
    box(ax, 0.42, 0.11, 0.56, 0.1, "NT-Xent giữa\nhai khung nhìn", size=11.5, fc="#eaf2fc", ec=C_CONVIRT, weight="bold")
    arrow(ax, 0.42, 0.84, 0.23, 0.75); arrow(ax, 0.58, 0.84, 0.77, 0.75)
    arrow(ax, 0.23, 0.66, 0.23, 0.56); arrow(ax, 0.77, 0.66, 0.77, 0.56)
    arrow(ax, 0.17, 0.48, 0.17, 0.38)                              # khung 1 → g_v
    arrow(ax, 0.5, 0.48, 0.5, 0.38, C_CONVIRT)                     # khung 1 → g_s
    arrow(ax, 0.9, 0.48, 0.9, 0.38, C_CONVIRT)                     # khung 2 → g_s
    ax.text(0.19, 0.43, "khung 1", fontsize=10, color=INK2, va="center")
    ax.text(0.52, 0.43, "khung 1", fontsize=10, color=INK2, va="center")
    ax.text(0.88, 0.43, "khung 2", fontsize=10, color=INK2, va="center", ha="right")
    arrow(ax, 0.17, 0.3, 0.17, 0.21); arrow(ax, 0.7, 0.3, 0.7, 0.21, C_CONVIRT)
    ax.text(0.5, 0.02, "loss = ConVIRT + 1 × NT-Xent\n(bỏ g_s khi chuyển giao)", ha="center", fontsize=11.5, color=INK2)
    save(fig, "fig22_cai_tien_ab")


def fig23_tuong_phan():
    """Slide 6: trực giác học tương phản (kéo cặp đúng, đẩy cặp sai) và InfoNCE chú thích từng thành phần."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.03, 0.08, 0.42, 0.84]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 0.97, "Không gian chung 512 chiều", fontsize=15, weight="bold", color=INK)
    cols = [C_CONVIRT, C_CLIP, C_IMAGENET]
    pairs = [((0.2, 0.7), (0.32, 0.62), "tràn dịch"), ((0.75, 0.78), (0.64, 0.7), "tim to"),
             ((0.55, 0.22), (0.42, 0.3), "bình thường")]
    for (iv, iu, lab), c in zip(pairs, cols):
        ax.plot(*iv, "o", ms=20, color=c, mec=SURFACE, mew=2, zorder=3)
        ax.plot(*iu, "s", ms=18, color=c, mec=SURFACE, mew=2, zorder=3, alpha=0.75)
        ax.annotate("", xy=iu, xytext=iv, arrowprops=dict(arrowstyle="<->", color=c, lw=2.5, shrinkA=12, shrinkB=12))
        ax.text(iv[0], iv[1] + (0.06 if iv[1] > iu[1] else -0.08), lab, ha="center", fontsize=12.5, color=INK)
    for a, b in [(pairs[0][0], pairs[1][1]), (pairs[0][0], pairs[2][1]), (pairs[1][0], pairs[2][1])]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.4, ls="--",
                                                       shrinkA=14, shrinkB=14))
    handles = [Line2D([], [], marker="o", ms=12, color=INK2, lw=0, label="ảnh v (qua f_v, g_v)"),
               Line2D([], [], marker="s", ms=12, color=INK2, lw=0, alpha=0.75, label="câu u (qua f_u, g_u)"),
               Line2D([], [], color=INK2, lw=2.5, label="cặp đúng: kéo lại gần"),
               Line2D([], [], color=MUTED, lw=1.4, ls="--", label="cặp sai trong batch: đẩy ra xa")]
    ax.legend(handles=handles, loc="lower left", fontsize=12, frameon=False)
    ax2 = fig.add_axes([0.47, 0.08, 0.52, 0.84]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.text(0.0, 0.97, "InfoNCE hai chiều (Eq. 3–5)", fontsize=15, weight="bold", color=INK)
    ax2.text(0.5, 0.78, r"$\ell_i^{(v\rightarrow u)} = -\log\,\frac{\exp(\langle v_i,\,u_i\rangle/\tau)}"
             r"{\sum_{k=1}^{N}\exp(\langle v_i,\,u_k\rangle/\tau)}$", ha="center", fontsize=24, color=INK)
    ax2.text(0.5, 0.58, r"$\mathcal{L} = \frac{1}{N}\sum_{i}\;\lambda\,\ell_i^{(v\rightarrow u)} + (1-\lambda)\,"
             r"\ell_i^{(u\rightarrow v)}$", ha="center", fontsize=21, color=INK)
    notes = [("tử số ⟨v_i, u_i⟩", "cosine giữa ảnh i và đúng báo cáo của nó → càng lớn càng tốt", C_CONVIRT),
             ("mẫu số Σ_k", "so với mọi báo cáo trong batch N = 32: chọn đúng 1 trong 32", C_CLIP),
             ("τ = 0,1", "nhiệt độ: τ nhỏ → phân phối nhọn hơn", C_IMAGENET),
             ("λ = 0,75", "trọng số chiều ảnh → văn bản; chiều văn bản → ảnh nhận 0,25", INK2)]
    for k, (term, desc, c) in enumerate(notes):
        y = 0.4 - k * 0.1
        ax2.add_patch(FancyBboxPatch((0.0, y - 0.03), 0.2, 0.06, boxstyle="round,pad=0.005,rounding_size=0.01",
                                     fc=SURFACE, ec=c, lw=2))
        ax2.text(0.1, y, term, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
        ax2.text(0.23, y, desc, va="center", fontsize=12.5, color=INK)
    save(fig, "fig23_tuong_phan")


def fig24_chuyen_giao():
    """Slide 8 / 10: linear probe và fine-tune khác nhau ở đâu; AUC và P@k đo gì (minh hoạ, không phải kết quả)."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.02, 0.5, 0.96, 0.46]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x0, title, frozen in [(0.01, "Linear probe: đóng băng encoder", True), (0.52, "Fine-tune: cập nhật cả encoder", False)]:
        ax.text(x0 + 0.24, 0.92, title, ha="center", fontsize=15, weight="bold", color=INK)
        box(ax, x0, 0.35, 0.1, 0.3, "ảnh\n(1–100%\nnhãn)", size=11.5)
        box(ax, x0 + 0.13, 0.3, 0.17, 0.4, "ResNet50 f_v\n(từ ConVIRT)\n" + ("ĐÓNG BĂNG" if frozen else "được học"),
            size=12, fc=BOX if frozen else "#eaf2fc", ec=BOX_EDGE if frozen else C_CONVIRT, lw=2, ls="--" if frozen else "-")
        box(ax, x0 + 0.33, 0.35, 0.13, 0.3, "lớp tuyến tính\nđược học", size=12, fc="#eaf2fc", ec=C_CONVIRT, lw=2)
        arrow(ax, x0 + 0.1, 0.5, x0 + 0.13, 0.5); arrow(ax, x0 + 0.3, 0.5, x0 + 0.33, 0.5)
        ax.text(x0 + 0.24, 0.12, "đo chất lượng đặc trưng thuần tuý" if frozen else "đo điểm xuất phát tốt cho huấn luyện",
                ha="center", fontsize=12.5, color=INK2, style="italic")
    axr = fig.add_axes([0.07, 0.08, 0.3, 0.34])
    t = np.linspace(0, 1, 100)
    axr.plot(t, t ** 0.35, color=C_CONVIRT, lw=2.5); axr.plot(t, t, color=MUTED, lw=1.5, ls="--")
    axr.fill_between(t, t ** 0.35, color=C_CONVIRT, alpha=0.12)
    axr.set_xlabel("tỉ lệ dương tính giả"); axr.set_ylabel("tỉ lệ phát hiện đúng")
    axr.set_title("AUC: diện tích dưới đường ROC", fontsize=14)
    axr.text(0.55, 0.25, "đường chéo = đoán bừa\n(AUC 50)", fontsize=11.5, color=INK2)
    axr.set_xticks([0, 1]); axr.set_yticks([0, 1]); axr.grid(False)
    ax3 = fig.add_axes([0.45, 0.06, 0.53, 0.38]); ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.axis("off")
    ax3.text(0.0, 0.92, "Precision@k: trong k ảnh gần nhất, bao nhiêu ảnh cùng bệnh", fontsize=14,
             weight="bold", color=INK)
    box(ax3, 0.0, 0.35, 0.14, 0.3, "truy vấn\n(ảnh hoặc\ncâu)", size=11.5)
    hits = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    for k, h in enumerate(hits):
        ax3.add_patch(FancyBboxPatch((0.2 + k * 0.078, 0.38), 0.06, 0.24, boxstyle="round,pad=0.004,rounding_size=0.01",
                                     fc=C_IMAGENET if h else GRID, ec=SURFACE, lw=2))
        ax3.text(0.23 + k * 0.078, 0.31, str(k + 1), ha="center", va="top", fontsize=11, color=INK2)
    arrow(ax3, 0.14, 0.5, 0.195, 0.5)
    ax3.text(0.0, 0.08, f"P@10 = {sum(hits)}/10 = {sum(hits) * 10}%   ·   đoán bừa với 8 nhóm bệnh: 12,5%",
             fontsize=13, color=INK)
    save(fig, "fig24_chuyen_giao_thuoc_do")


def fig25_du_lieu_iu():
    """Slide 22 (và 17): một cặp IU X-ray thật + thống kê câu lặp. Có ảnh IU nên KHÔNG commit (xem .gitignore):
    nhóm chỉ chia sẻ ảnh IU qua HF riêng tư; ai có data/iu-256 thì tự vẽ lại."""
    from collections import Counter
    import re as _re
    rs = jl(os.path.join(CR, "data", "iu", "train.jsonl"))
    img_root = os.path.join(ROOT, "data", "iu-256")
    if not rs or not os.path.isdir(img_root):
        print("  (bỏ hình dữ liệu IU: thiếu convirt_repro/data/iu hoặc data/iu-256)"); return
    norm = lambda s: " ".join(_re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
    pick = next(r for r in rs if 3 <= len(r["sentences"]) <= 5 and any(norm(s) == "the lungs are clear" for s in r["sentences"]))
    cnt = Counter(norm(s) for r in rs for s in r["sentences"] if _re.search("[A-Za-z]", s))
    tot = sum(cnt.values()); rep = sum(v for v in cnt.values() if v > 1) / tot
    fig = plt.figure(figsize=(W, H))
    axi = fig.add_axes([0.02, 0.3, 0.22, 0.6])
    axi.imshow(plt.imread(os.path.join(img_root, pick["images"][0])), cmap="gray"); axi.axis("off")
    axi.set_title("Ảnh x_v (IU X-ray)", fontsize=13)
    axt = fig.add_axes([0.26, 0.3, 0.24, 0.6]); axt.set_xlim(0, 1); axt.set_ylim(0, 1); axt.axis("off")
    axt.text(0.0, 0.97, "Báo cáo x_u (Findings + Impression)", fontsize=13, weight="bold", color=INK)
    for k, s in enumerate(pick["sentences"]):
        chosen = norm(s) == "the lungs are clear"
        y = 0.85 - k * 0.15
        if chosen:
            axt.add_patch(FancyBboxPatch((-0.01, y - 0.06), 1.0, 0.11, boxstyle="round,pad=0.005,rounding_size=0.01",
                                         fc="#eaf2fc", ec=C_CONVIRT, lw=2))
        axt.text(0.0, y, s if len(s) < 36 else s[:34] + "…", va="center", fontsize=11.5, color=INK,
                 weight="bold" if chosen else "normal")
    axt.text(0.0, 0.02, "t_u lấy ngẫu nhiên 1 câu (ô xanh) mỗi lượt", fontsize=11.5, color=C_CONVIRT, style="italic")
    axb = fig.add_axes([0.75, 0.16, 0.23, 0.72])
    top = cnt.most_common(10)[::-1]
    axb.barh(range(len(top)), [v for _, v in top], color=C_CONVIRT, height=0.7)
    axb.set_yticks(range(len(top)), [t for t, _ in top], fontsize=10.5)
    for i, (_, v) in enumerate(top):
        axb.text(v + 5, i, str(v), va="center", fontsize=11, color=INK)
    axb.set_title("10 câu lặp nhiều nhất\n(IU train, " + f"{tot:,}".replace(",", ".") + " câu)", fontsize=13)
    axb.grid(axis="y", visible=False)
    fig.text(0.02, 0.04, f"{vn(rep * 100)}% số câu là câu lặp lại; nhiều câu khác chữ cùng nghĩa "
             "(\"no acute cardiopulmonary abnormality / findings / disease\") → âm tính giả trong batch",
             fontsize=12.5, color=INK)
    save(fig, "fig25_du_lieu_iu")


def fig26_cau_lap_iu():
    """Slide 23: chỉ phần biểu đồ câu lặp của fig25 (không có ảnh IU → commit được). Tô màu theo nhóm cùng nghĩa để
    thấy cả câu trùng hệt lẫn câu khác chữ cùng nghĩa — hai nguồn âm tính giả trong batch."""
    from collections import Counter
    import re as _re
    rs = jl(os.path.join(CR, "data", "iu", "train.jsonl"))
    if not rs:
        print("  (bỏ fig26: thiếu convirt_repro/data/iu/train.jsonl)"); return
    norm = lambda s: " ".join(_re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
    cnt = Counter(norm(s) for r in rs for s in r["sentences"] if _re.search("[A-Za-z]", s))
    tot = sum(cnt.values()); rep = sum(v for v in cnt.values() if v > 1) / tot
    groups = [("Không bất thường tim phổi cấp", "#2a78d6", ("no acute cardiopulmonary", "no active disease")),
              ("Phổi trong", "#1db07a", ("lungs are clear",)),
              ("Tim kích thước bình thường", "#e8833a", ("heart size", "heart is normal in size")),
              ("Không tràn khí (± tràn dịch) màng phổi", "#8a67c8", ("pneumothorax", "pleural effusion")),
              ("Khác", "#9a9a94", ("",))]
    color = lambda t: next(c for _, c, keys in groups if any(k in t for k in keys))
    top = cnt.most_common(15)[::-1]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.33, 0.19, 0.62, 0.68])
    ax.barh(range(len(top)), [v for _, v in top], color=[color(t) for t, _ in top], height=0.72)
    ax.set_yticks(range(len(top)), [t for t, _ in top], fontsize=12)
    for i, (_, v) in enumerate(top):
        ax.text(v + 4, i, str(v), va="center", fontsize=11.5, color=INK)
    ax.set_xlabel("Số lần xuất hiện trong báo cáo IU train", fontsize=12.5)
    ax.grid(axis="y", visible=False)
    used = [g for g in groups if any(color(t) == g[1] for t, _ in top)]
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in used], labels=[n for n, _, _ in used],
              loc="lower right", fontsize=12, frameon=False, title="Màu = nhóm cùng nghĩa", title_fontsize=12)
    fig.text(0.02, 0.93, "15 câu lặp nhiều nhất trong báo cáo IU train (" + f"{tot:,}".replace(",", ".")
             + f" câu, 3.426 báo cáo)", fontsize=16, weight="bold", color=INK)
    fig.text(0.02, 0.025, f"{vn(rep * 100)}% số câu là câu lặp lại; cùng một màu = khác chữ nhưng (gần) cùng nghĩa "
             "→ InfoNCE vẫn coi là cặp âm (âm tính giả)", fontsize=12.5, color=INK)
    save(fig, "fig26_cau_lap_iu")


def fig27_du_lieu():
    """Slide 18: EDA dữ liệu nhóm dùng — quy mô so với paper, số câu mỗi báo cáo IU, tỉ lệ nhãn dương train so với test
    (số ảnh mỗi cặp chỉ nói trên slide, không vẽ). Chỉ số đếm, không có ảnh → commit được."""
    import pandas as pd
    rs = jl(os.path.join(CR, "data", "iu", "train.jsonl")) + jl(os.path.join(CR, "data", "iu", "val.jsonl"))
    if not rs:
        print("  (bỏ fig27: thiếu convirt_repro/data/iu)"); return
    dot = lambda n: f"{n:,}".replace(",", ".")
    rsna = {s: pd.read_csv(os.path.join(CR, "data", "rsna_paper", f"{s}.csv")) for s in ("train", "test")}
    chex = {s: pd.read_csv(os.path.join(CR, "data", "chexpert", f"{s}.csv")) for s in ("train", "test")}
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.28, left=0.17, right=0.98, top=0.92, bottom=0.11)
    axs = {(0, 0): fig.add_subplot(gs[0, 0]), (0, 1): fig.add_subplot(gs[0, 1]), (1, 0): fig.add_subplot(gs[1, :])}
    # (a) quy mô: paper so với nhóm, trục log
    ax = axs[0, 0]
    rows = [("Tiền huấn luyện\n(cặp ảnh–báo cáo)", 217_000, len(rs)), ("RSNA train", 25_184, len(rsna["train"])),
            ("CheXpert train", 218_414, len(chex["train"]))][::-1]
    for i, (_, p, g) in enumerate(rows):
        ax.barh(i + 0.2, p, height=0.36, color=C_RANDOM)
        ax.barh(i - 0.2, g, height=0.36, color=C_CONVIRT)
        ax.text(p * 1.15, i + 0.2, ("~" if p == 217_000 else "") + dot(p), va="center", fontsize=11, color=INK)
        ax.text(g * 1.15, i - 0.2, dot(g), va="center", fontsize=11, color=INK, weight="bold")
    ax.set_xscale("log"); ax.set_xlim(1e3, 3e6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11.5)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID)
    ax.set_title("Quy mô (trục log)", fontsize=14)
    ax.legend(handles=[Patch(color=C_RANDOM, label="Paper (MIMIC-CXR, CheXpert đủ)"),
                       Patch(color=C_CONVIRT, label="Nhóm (IU X-ray, CheXpert một phần)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=10.5, handlelength=1)
    # (b) IU: số câu mỗi báo cáo
    ax = axs[0, 1]
    ns = np.array([len(r["sentences"]) for r in rs])
    ks = list(range(1, 13))
    cnt = [int((np.minimum(ns, 12) == k).sum()) for k in ks]
    ax.bar(ks, cnt, color=C_CONVIRT, width=0.8)
    ax.set_xticks(ks, [str(k) for k in ks[:-1]] + ["≥12"], fontsize=11)
    ax.set_xlabel("Số câu / báo cáo IU", fontsize=12)
    ax.axvline(ns.mean(), color=INK2, lw=1.5, ls="--")
    ax.text(ns.mean() + 0.3, max(cnt) * 0.92, f"TB {vn(ns.mean(), 2)}\n(MIMIC: 6,0)", fontsize=11, color=INK)
    ax.set_title("IU: số câu mỗi báo cáo", fontsize=14)
    # (d) tỉ lệ nhãn dương train / test
    ax = axs[1, 0]
    L = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    names = ["RSNA\nviêm phổi", "Xẹp\nphổi", "Tim\nto", "Đông\nđặc", "Phù\nphổi", "Tràn dịch\nmàng phổi"]
    tr = [rsna["train"]["label"].mean()] + [chex["train"][l].mean() for l in L]
    te = [rsna["test"]["label"].mean()] + [chex["test"][l].mean() for l in L]
    x = np.arange(len(names))
    ax.bar(x - 0.2, np.array(tr) * 100, width=0.38, color=C_CONVIRT, label="train")
    ax.bar(x + 0.2, np.array(te) * 100, width=0.38, color=C_CLIP, label="test")
    for i in range(len(x)):
        ax.text(x[i] - 0.2, tr[i] * 100 + 1, vn(tr[i] * 100, 0), ha="center", fontsize=9.5, color=INK)
        ax.text(x[i] + 0.2, te[i] * 100 + 1, vn(te[i] * 100, 0), ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x, names, fontsize=10)
    ax.axvline(0.5, color=BOX_EDGE, lw=1)
    ax.text(3, 49, "CheXpert (5 nhãn)", ha="center", fontsize=11, color=INK2)
    ax.set_ylim(0, 55); ax.set_ylabel("% ảnh dương tính", fontsize=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=10.5, ncol=1)
    ax.set_title("Tỉ lệ nhãn dương: train ≠ test", fontsize=14)
    for a in axs.values():
        a.tick_params(axis="both", labelsize=11)
    save(fig, "fig27_du_lieu")


def fig28_mau_du_lieu():
    """Slide 18: một mẫu thật của từng tập (IU, RSNA, CheXpert, 8×200). Có ảnh IU / RSNA / CheXpert nên KHÔNG commit
    (xem .gitignore): chỉ vẽ trên máy Nguyệt để chèn slide. Mẫu chọn theo quy tắc cố định, không chọn tay."""
    import re as _re
    import pandas as pd
    D = os.path.join(ROOT, "data")
    rs = jl(os.path.join(CR, "data", "iu", "train.jsonl"))
    need = [os.path.join(D, "iu-256"), os.path.join(D, "rsna-256"), os.path.join(D, "CheXpert-v1.0-320"),
            os.path.join(ROOT, "convirt_official")]
    if not rs or not all(os.path.isdir(p) for p in need):
        print("  (bỏ fig28: thiếu ảnh IU / RSNA / CheXpert hoặc convirt_official)"); return
    img = lambda p: plt.imread(p)
    wrap = lambda s, n: "\n".join(_re.findall(r".{1,%d}(?:\s|$)" % n, s)).strip()
    fig = plt.figure(figsize=(W, H))
    cols = [0.01, 0.27, 0.51, 0.755]
    head = ["IU X-ray · tiền huấn luyện", "RSNA · phân loại nhị phân", "CheXpert · đa nhãn (test)", "CheXpert 8×200 · truy hồi"]
    for x, t in zip(cols, head):
        fig.text(x, 0.955, t, fontsize=14, weight="bold", color=INK)
    # 1) IU: ca đầu tiên (theo thứ tự file) có 2 ảnh, 4–5 câu, có một câu KHẲNG ĐỊNH bất thường (không có "no", "without")
    abn = lambda t: (not _re.search(r"\b(no|without|negative)\b", t.lower())
                     and any(k in t.lower() for k in ("cardiomegaly", "effusion", "opacity")))
    pick = next(r for r in rs if len(r["images"]) == 2 and 4 <= len(r["sentences"]) <= 5 and any(abn(t) for t in r["sentences"]))
    for k, name in enumerate(sorted(pick["images"])):
        a = fig.add_axes([cols[0] + k * 0.125, 0.52, 0.12, 0.38]); a.imshow(img(os.path.join(D, "iu-256", name)), cmap="gray")
        a.axis("off"); a.set_title(["ảnh thẳng", "ảnh nghiêng"][k], fontsize=11, color=INK2)
    txt = "\n".join("• " + wrap(s, 34).replace("\n", "\n   ") for s in pick["sentences"])
    fig.text(cols[0], 0.47, "Báo cáo x_u (không có nhãn):", fontsize=11.5, weight="bold", color=INK, va="top")
    fig.text(cols[0], 0.42, txt, fontsize=10, color=INK, va="top", linespacing=1.25)
    # 2) RSNA: ảnh dương đầu tiên của train (theo thứ tự file) có 2 khung đánh dấu vùng mờ
    lab = pd.read_csv(os.path.join(D, "rsna", "stage_2_train_labels.csv"))
    tr = pd.read_csv(os.path.join(CR, "data", "rsna_paper", "train.csv"))
    ids = [p[:-4] for p in tr.loc[tr["label"] == 1, "path"]]
    box = lab[lab["Target"] == 1].groupby("patientId")
    pid = next(i for i in ids if i in box.groups and len(box.get_group(i)) == 2)
    a = fig.add_axes([cols[1], 0.4, 0.22, 0.5]); a.imshow(img(os.path.join(D, "rsna-256", pid + ".jpg")), cmap="gray"); a.axis("off")
    for _, b in box.get_group(pid).iterrows():      # toạ độ gốc 1024 px → ảnh 256 px
        a.add_patch(plt.Rectangle((b.x / 4, b.y / 4), b.width / 4, b.height / 4, fill=False, ec=C_CLIP, lw=2))
    fig.text(cols[1], 0.37, "Nhãn: viêm phổi = 1\n(khung cam: vùng mờ do bác sĩ\nkhoanh; nhóm chỉ dùng nhãn 0/1)",
             fontsize=11, color=INK, va="top", linespacing=1.3)
    fig.text(cols[1], 0.2, "3 lớp do bác sĩ gán → ban tổ chức\nRSNA gộp sẵn thành cột Target:\n  Lung Opacity → 1\n  Normal → 0\n  Not Normal (bệnh khác) → 0",
             fontsize=10.5, color=INK2, va="top", linespacing=1.3)
    # 3) CheXpert test: ảnh frontal đầu tiên có ≥ 2 nhãn dương trong 5
    L = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    VN = ["Xẹp phổi", "Tim to", "Đông đặc", "Phù phổi", "Tràn dịch MP"]
    te = pd.read_csv(os.path.join(CR, "data", "chexpert", "test.csv"))
    row = next(r for _, r in te.iterrows() if "frontal" in r["path"] and r[L].sum() >= 2)
    a = fig.add_axes([cols[2], 0.4, 0.22, 0.5]); a.imshow(img(os.path.join(D, row["path"])), cmap="gray"); a.axis("off")
    fig.text(cols[2], 0.37, "Nhãn (bác sĩ gán, 5 nhãn cùng lúc):", fontsize=11, color=INK, va="top")
    for k, (l, v) in enumerate(zip(L, VN)):
        on = row[l] == 1
        fig.text(cols[2] + 0.005, 0.32 - k * 0.04, ("■ " if on else "□ ") + f"{v} = {int(on)}", fontsize=11,
                 color=C_CLIP if on else INK2, weight="bold" if on else "normal", va="top")
    # 4) 8×200: câu truy vấn đầu tiên của Pleural Effusion + ảnh truy vấn đầu tiên cùng nhóm
    rd = os.path.join(ROOT, "convirt_official")
    tq = pd.read_csv(os.path.join(rd, "text-retrieval", "query.csv"))
    iq = pd.read_csv(os.path.join(rd, "image-retrieval", "query.csv"))
    cls = "Pleural Effusion"
    s = tq.loc[tq["Variable"] == cls, "Text"].iloc[0]
    p = iq.loc[iq["Variable"] == cls, "Path"].iloc[0].replace("CheXpert-v1.0-small", "CheXpert-v1.0-320")
    a = fig.add_axes([cols[3], 0.4, 0.22, 0.5]); a.imshow(img(os.path.join(D, p)), cmap="gray"); a.axis("off")
    fig.text(cols[3], 0.37, f"Nhóm: {cls} (1 trong 8)", fontsize=11, color=INK, va="top")
    fig.text(cols[3], 0.32, "Câu truy vấn (bác sĩ viết):\n\"" + wrap(s, 30) + "\"", fontsize=11, color=C_CONVIRT, va="top",
             style="italic", linespacing=1.3)
    fig.text(cols[3], 0.17, "Đúng = ảnh trả về cùng nhóm bệnh\n→ Precision@k", fontsize=10.5, color=INK2, va="top", linespacing=1.3)
    save(fig, "fig28_mau_du_lieu")


def fig2():
    fig, ax = canvas((0.17, 0.83))
    xs = [0.165, 0.375, 0.585, 0.795]
    bw = 0.17
    heads = ["Tăng cường dữ liệu", "Encoder (khởi tạo)", "Gộp → chiếu", "Hàm mất mát"]
    for x, h in zip(xs, heads):
        ax.text(x + bw / 2, 0.745, h, ha="center", va="bottom", fontsize=14, color=INK2, weight="bold")
    rows = [
        ("ConVIRT", C_CONVIRT, 0.56, ["Ảnh: cắt, lật, xoay,\nchỉnh sáng, làm mờ\nVăn bản: lấy 1 câu",
                                       "Ảnh: ResNet50\nkhởi tạo ImageNet\nVăn bản: ClinicalBERT", "Gộp: max-pooling\nChiếu: phi tuyến",
                                       "λ = 0,75\nτ = 0,1 (cố định)"], [False] * 4),
        ("CLIP", C_CLIP, 0.25, ["Ảnh: chỉ cắt vuông\nVăn bản: cả báo cáo", "Ảnh: ResNet50\nVăn bản: BERT\ncả hai khởi tạo ngẫu nhiên",
                                "Gộp: token [CLS]\nChiếu: tuyến tính", "λ = 0,5 (đối xứng)\nτ học được (từ 0,07)"], [True] * 4),
    ]
    for name, col, y, cells, diff in rows:
        ax.text(0.03, y + 0.085, name, fontsize=19, weight="bold", color=col, va="center")
        for x, c, d in zip(xs, cells, diff):
            box(ax, x, y, bw, 0.17, c, fc="#fdeee7" if d else "#eaf2fc", ec=C_CLIP if d else C_CONVIRT, size=12,
                lw=2)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            arrow(ax, x0 + bw + 0.006, y + 0.085, x1 - 0.006, y + 0.085)
    flags = ["--aug clip\n--text-mode full", "--image-weights none\n--text-init scratch", "--text-pool cls\n--linear-proj",
             "--lam 0.5\n--learn-tau"]
    for x, f in zip(xs, flags):
        ax.text(x + bw / 2, 0.495, f, ha="center", va="center", fontsize=11, color=INK2, family="DejaVu Sans Mono")
    save(fig, "fig2_convirt_to_clip_cong_tac")


# ================================================================ biểu đồ
def fig4(clip=True):
    """clip=False: bản chỉ ConVIRT cho slide ConVIRT (tên file thêm _convirt)."""
    # RSNA chia như paper (test = stage_2_test, nhãn chính thức) — đủ 4 mô hình thì dùng; nếu chưa thì dùng tập tự chia
    rows = jl(os.path.join(CR, "results", "rsna_paper.jsonl"))
    if {r["init"] for r in rows} < {"random", "imagenet", "clip", "convirt"}:
        rows = jl(os.path.join(CR, "results", "rsna_v2.jsonl")) + jl(os.path.join(CR, "results", "rsna_clip.jsonl")) + \
            jl(os.path.join(CR, "results", "rsna_convirt_iu.jsonl"))
    fr = [0.01, 0.10, 1.00]
    series = [("Khởi tạo ngẫu nhiên", "random", C_RANDOM), ("ImageNet", "imagenet", C_IMAGENET),
              ("CLIP ViT-B/32", "clip", C_CLIP), ("ConVIRT (nhóm, IU X-ray)", "convirt", C_CONVIRT)]
    series = [x for x in series if clip or x[1] != "clip"]
    paper = {"random": [55.0, 67.3, 72.3], "imagenet": [82.8, 85.4, 86.9], "convirt": [90.7, 91.7, 92.1]}
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.08, right=0.89, top=0.84, bottom=0.08)
    xs = [0, 1, 2]
    ends, starts = [], []
    for label, key, col in series:
        ms = [mean_std([r for r in rows if r["init"] == key and abs(r["fraction"] - f) < 1e-6]) for f in fr]
        m = [a for a, _ in ms]
        ax.plot(xs, m, color=col, lw=2.5, marker="o", ms=10, mec=SURFACE, mew=2, zorder=3, label=label)
        ax.errorbar(xs, m, yerr=[s for _, s in ms], fmt="none", ecolor=col, elinewidth=1.5, capsize=5, zorder=2)
        starts.append([m[0], vn(m[0])])
        ends.append([m[-1], vn(m[-1])])
        if key in paper:
            ax.plot(xs, paper[key], color=col, lw=1.8, ls="--", marker="s", ms=7, alpha=0.9, zorder=2)
    ends.append([92.1, "92,1 (paper)"])
    ends.sort()
    for i in range(1, len(ends)):                   # giãn nhãn cuối đường cho khỏi chồng (≥ 1,6 đơn vị)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 1.6)
    for y, t in ends:
        ax.text(2.07, y, t, color=INK2, fontsize=12.5, va="center")
    starts.sort()
    for i in range(1, len(starts)):
        starts[i][0] = max(starts[i][0], starts[i - 1][0] + 1.6)
    for y, t in starts:
        ax.text(-0.07, y, t, color=INK2, fontsize=12.5, ha="right", va="center")
    ax.plot([], [], color=INK2, lw=2.5, marker="o", label="nét liền: nhóm (5 seed, ± độ lệch chuẩn)")
    ax.plot([], [], color=INK2, lw=1.8, ls="--", marker="s", label="nét đứt: paper ConVIRT v1 Table 1a")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, fontsize=12.5, borderaxespad=0)
    ax.set_xticks(xs, ["1% nhãn", "10% nhãn", "100% nhãn"])
    ax.set_xlim(-0.3, 2.05); ax.set_ylim(52, 95)
    ax.set_ylabel("AUC trên tập test (%)")
    save(fig, "fig3_rsna_hieu_qua_du_lieu" + ("" if clip else "_convirt"))


def bars(ax, groups, series, ymax, fmt="{:.1f}", ref=None, ranges=None):
    """ranges: tuỳ chọn, {chỉ số series: [(min, max), …]} → vạch min–max, số ghi trên đầu vạch."""
    n = len(series)
    width = 0.8 / n
    for j, (label, col, vals) in enumerate(series):
        for i, v in enumerate(vals):
            x = i + (j - (n - 1) / 2) * width
            if ranges and j in ranges and v is not None:
                lo, hi = ranges[j][i]
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, elinewidth=1.5, capsize=6, zorder=5)
                v_text = hi
            else:
                v_text = v
            if v is None:
                ax.text(x, 2, "đang\nchạy", ha="center", va="bottom", fontsize=10, color=MUTED)
                continue
            ax.bar(x, v, width * 0.92, color=col, label=label if i == 0 else None, zorder=3)
            ax.text(x, v_text + ymax * 0.012, fmt.format(v).replace(".", ","), ha="center", va="bottom", fontsize=12, color=INK,
                    zorder=6, bbox=dict(fc=SURFACE, ec="none", pad=1.5))
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, ymax)
    if ref is not None:
        ax.axhline(ref[0], color=INK2, lw=1.5, ls=":", zorder=2)
        ax.text(1.01, ref[0], ref[1], fontsize=12, color=INK2, ha="left", va="center", transform=ax.get_yaxis_transform())


CONVIRT_SEEDS = ("convirt_iu", "seed1", "seed2")   # 3 seed tiền huấn luyện ConVIRT mặc định trong results/iu_exp_*.jsonl


def convirt_seed_rows(name):
    """Các dòng của 3 seed ConVIRT mặc định (seed 0 = runs/convirt_iu, seed 1–2 = runs/iu_exp_eval/seedN)."""
    rows = jl(os.path.join(CR, "results", name))
    pick = lambda s: [r for r in rows if os.path.normpath(r.get("model") or r.get("checkpoint") or "").split(os.sep)[-2:-1] == [s]]
    return [pick(s) for s in CONVIRT_SEEDS]


def fig5(clip=True):
    zs = jl(os.path.join(CR, "results", "zeroshot.jsonl"))
    get = lambda init, ds: next((r for r in zs if r["init"] == init and r["dataset"] == ds), None)
    labels = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    names = ["Viêm phổi\n(RSNA)", "Xẹp phổi", "Tim to", "Đông đặc", "Phù phổi", "Tràn dịch\nmàng phổi"]

    def vals(init):
        r, c = get(init, "rsna_test"), get(init, "valid.csv")
        return [r["auc"]["Pneumonia"] if r else None] + [c["auc"][k] if c else None for k in labels[1:]]

    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.90, bottom=0.17)
    series = [("CLIP ViT-B/32 (400 triệu cặp ảnh web)", C_CLIP, vals("clip"))] if clip else []
    ranges = None
    if clip:
        convirt = ("ConVIRT nhóm (3,4 nghìn cặp X-quang)", C_CONVIRT, vals("convirt"))
    else:   # slide ConVIRT: trung bình 3 seed tiền huấn luyện, vạch = min–max, khớp bảng slide 20
        per_seed = []
        for rows in convirt_seed_rows("iu_exp_zeroshot.jsonl"):
            r = next(x for x in rows if x["dataset"] == "rsna_test"); c = next(x for x in rows if x["dataset"] == "valid.csv")
            per_seed.append([r["auc"]["Pneumonia"]] + [c["auc"][k] for k in labels[1:]])
        cols = list(zip(*per_seed))
        convirt = ("ConVIRT nhóm (3,4 nghìn cặp X-quang), trung bình 3 seed, vạch = thấp nhất–cao nhất", C_CONVIRT,
                   [sum(v) / len(v) for v in cols])
        ranges = {0: [(min(v), max(v)) for v in cols]}
    bars(ax, names, series + [convirt], 100, ref=(50, "50 =\nđoán\nngẫu\nnhiên"), ranges=ranges)
    ax.set_ylabel("AUC (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, fontsize=13)
    save(fig, "fig4_zeroshot_xquang" + ("" if clip else "_convirt"))


def fig6(clip=True):
    rt = jl(os.path.join(CR, "results", "retrieval.jsonl"))
    pick = {"Khởi tạo\nngẫu nhiên": next((r for r in rt if r["init"] == "random" and r.get("init_seed") == 0), None),
            "ImageNet": next((r for r in rt if r["init"] == "imagenet"), None),
            "CLIP\nViT-B/32": next((r for r in rt if r["init"] == "clip"), None),
            "ConVIRT\n(nhóm)": next((r for r in rt if r["init"] == "convirt"), None)}
    cols = [C_RANDOM, C_IMAGENET, C_CLIP, C_CONVIRT]
    seeds = None
    if not clip:   # slide ConVIRT: khớp bảng slide 20 — bỏ khởi tạo ngẫu nhiên, ConVIRT = trung bình 3 seed (vạch min–max)
        pick["CLIP\nViT-B/32"] = None
        seeds = [rows[0] for rows in convirt_seed_rows("iu_exp_retrieval.jsonl")]
        pick["ConVIRT\n(nhóm, 3 seed)"] = pick.pop("ConVIRT\n(nhóm)")
    fig, axes = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [5, 3.4]})
    fig.subplots_adjust(left=0.07, right=0.95, top=0.90, bottom=0.17, wspace=0.25)
    for ax, key, title, paper in [(axes[0], "image_image", "Ảnh → ảnh", (42.9, 14.4)),
                                  (axes[1], "text_image", "Văn bản (câu của bác sĩ) → ảnh", (57.5, None))]:
        names = [n for n, r in pick.items() if r and r.get(key)]
        v = [pick[n][key]["P@10"] for n in names]
        c = [cols[list(pick).index(n)] for n in names]
        tops = list(v)
        if seeds:
            s = [r[key]["P@10"] for r in seeds]
            i = len(v) - 1                          # cột ConVIRT nhóm luôn đứng cuối (trước cột paper)
            v[i] = tops[i] = sum(s) / len(s)
            ax.errorbar(i, v[i], yerr=[[v[i] - min(s)], [max(s) - v[i]]], fmt="none", ecolor=INK2, elinewidth=1.5,
                        capsize=6, zorder=5)
            tops[i] = max(s)
        names, v, c = names + ["ConVIRT\n(paper)"], v + [paper[0]], c + ["#cde2fb"]
        tops = tops + [paper[0]]
        ax.bar(range(len(v)), v, 0.7, color=c, zorder=3, edgecolor=[SURFACE] * (len(v) - 1) + [C_CONVIRT], lw=1.5)
        for i, x in enumerate(v):
            ax.text(i, tops[i] + 0.8, vn(x), ha="center", fontsize=13, color=INK)
        ax.set_xticks(range(len(v)), names, fontsize=13)
        ax.set_ylim(0, 62); ax.set_title(title, fontsize=16)
        ax.axhline(12.5, color=INK2, lw=1.5, ls=":", zorder=2)
        ax.text(1.01, 12.5, "12,5\nngẫu\nnhiên", fontsize=11, color=INK2, ha="left", va="center",
                transform=ax.get_yaxis_transform())
    axes[0].set_ylabel("Precision@10 (%)")
    save(fig, "fig5_truy_hoi" + ("" if clip else "_convirt"))


def fig7(zs):
    get = lambda m: next((r["value"] for r in zs if r["dataset"] == "imagenet" and r["mode"] == m), None)
    v = [get("classname"), get("single"), get("ensemble")]
    if None in v:
        print("  (bỏ hình prompt ImageNet: thiếu kết quả)"); return
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.14)
    names = ["Tên lớp trần\n\"goldfish\"", "1 mẫu câu\n\"a photo of a goldfish.\"", "Gộp 80 mẫu câu\n(cách paper báo)"]
    ax.bar(range(3), v, 0.55, color=[C_CLIP] * 3, zorder=3)
    for i, x in enumerate(v):
        ax.text(i, x + 0.35, f"{vn(x)}%", ha="center", va="bottom", fontsize=18, weight="bold", color=INK, zorder=5)
        if i:
            ax.text(i, x - 0.5, f"+{vn(v[i] - v[i - 1])} so với cột trước", ha="center", va="top", fontsize=13,
                    color=SURFACE, weight="bold", zorder=5)
    ax.axhline(63.2, color=INK, lw=1.8, ls="--", zorder=4)
    ax.text(-0.42, 63.35, "paper 63,2%", fontsize=14, color=INK, ha="left", va="bottom")
    ax.set_xticks(range(3), names, fontsize=14)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(50, 66); ax.set_ylabel("Top-1, ImageNet val 50.000 ảnh (%)")
    save(fig, "fig6_imagenet_prompt")


def fig8():
    logs = {"mặc định (seed 0)": os.path.join(CR, "runs", "convirt_iu", "log.jsonl"),
            "seed 1": os.path.join(CR, "runs", "iu_exp_eval", "seed1", "log.jsonl"),
            "seed 2": os.path.join(CR, "runs", "iu_exp_eval", "seed2", "log.jsonl")}
    cols = [C_CONVIRT, "#86b6ef", "#1c5cab"]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.09, right=0.80, top=0.95, bottom=0.12)
    ends = []
    for (label, p), c in zip(logs.items(), cols):
        L = jl(p)[:30]
        if not L:
            continue
        ax.plot([r["eval"] for r in L], [r["val_loss"] for r in L], color=c, lw=2.5)
        ends.append([L[-1]["val_loss"], f"{label}  {vn(L[-1]['val_loss'], 3)}", c])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):                   # giãn nhãn cuối đường (≥ 0,007)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.007)
    for y, t, c in ends:
        ax.text(30.4, y, t, fontsize=13, color=INK, va="center")
    ax.axhline(math.log(32), color=INK2, lw=1.5, ls=":")
    ax.text(0.5, math.log(32) + 0.002, "log 32 = 3,466 (đoán ngẫu nhiên trong batch 32)", fontsize=12.5, color=INK2,
            va="bottom")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: vn(y, 2)))
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss kiểm định (InfoNCE)")
    ax.set_xlim(0, 30)
    save(fig, "fig7_loss_iu")


def fig9(clip=True):
    rows = jl(os.path.join(CR, "results", "chexpert.jsonl"))
    keys = [("random", "Khởi tạo ngẫu nhiên", C_RANDOM), ("imagenet", "ImageNet", C_IMAGENET),
            ("clip", "CLIP ViT-B/32", C_CLIP), ("convirt", "ConVIRT nhóm", C_CONVIRT)]
    keys = [k for k in keys if clip or k[0] != "clip"]
    fr = [0.0895, 0.89505]
    paper = {"random": [58.2, 63.7], "imagenet": [75.7, 79.7], "convirt": [85.9, 86.8]}
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.12)
    n, width = len(keys), 0.8 / len(keys)
    for j, (k, label, col) in enumerate(keys):
        for i, f in enumerate(fr):
            x = i + (j - (n - 1) / 2) * width
            m = mean_std([r for r in rows if r["init"] == k and abs(r["fraction"] - f) < 1e-6
                          and "iu_exp_eval" not in str(r.get("checkpoint"))])[0]   # chỉ bản tái lập, bỏ thí nghiệm cải tiến
            if m is None:
                ax.text(x, 41, "đang\nchạy", ha="center", va="bottom", fontsize=11, color=MUTED)
            else:
                ax.bar(x, m, width * 0.92, color=col, zorder=3)
                ax.text(x, m - 1.0, vn(m), ha="center", va="top", fontsize=13, color=SURFACE, weight="bold", zorder=5)
            if k in paper:
                ax.plot([x - width * 0.46, x + width * 0.46], [paper[k][i]] * 2, color=INK, lw=2.4, zorder=6)
                ax.text(x, paper[k][i] + 0.6, vn(paper[k][i]), ha="center", va="bottom", fontsize=11.5, color=INK2)
    handles = [Patch(color=c, label=l) for _, l, c in keys] + [Line2D([], [], color=INK, lw=2.4, label="paper Table 1a")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.12), ncol=5, fontsize=12.5)
    ax.set_xticks([0, 1], ["1% nhãn (2.184 ảnh)", "10% nhãn (21.841 ảnh)"])
    ax.set_ylabel("AUC trung bình 5 bệnh (%)"); ax.set_ylim(40, 95)
    save(fig, "fig8_chexpert" + ("" if clip else "_convirt"))


def fig10():
    p = os.path.join(CR, "results", "negation_check.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p, encoding="utf-8"))["A_text_only"]
    vi = {"Pneumonia": "Viêm phổi", "Atelectasis": "Xẹp phổi", "Cardiomegaly": "Tim to", "Consolidation": "Đông đặc",
          "Edema": "Phù phổi", "Pleural Effusion": "Tràn dịch MP"}
    names = [vi.get(r["label"], r["label"]) for r in d]
    a = [r["cos(có bệnh, phủ định)"] for r in d]
    b = [r["cos(có bệnh, bình thường)"] for r in d]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14)
    bars(ax, names, [("cos(câu có bệnh, câu PHỦ ĐỊNH \"no …\")", C_CLIP, a),
                     ("cos(câu có bệnh, câu bình thường)", C_RANDOM, b)], 1.0, fmt="{:.2f}")
    ax.set_ylim(0.8, 1.0); ax.set_ylabel("Cosine giữa embedding văn bản CLIP")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: vn(y, 3)))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=2, fontsize=13)
    save(fig, "fig9_phu_dinh")


def fig11():
    """Mức 3: loss kiểm định khi bật từng công tắc kiểu CLIP. Hai ô vì loss khi văn bản là 1 câu và khi là cả báo
    cáo KHÔNG so trực tiếp được (ghép ảnh với cả báo cáo dễ hơn)."""
    ev = os.path.join(CR, "runs", "iu_exp_eval")
    panels = [
        ("Văn bản: lấy 1 câu (như ConVIRT)", [
            ("ConVIRT mặc định", os.path.join(CR, "runs", "convirt_iu", "log.jsonl"), C_CONVIRT),
            ("learn_tau", os.path.join(ev, "learn_tau", "log.jsonl"), "#eb6834"),
            ("lam0.5", os.path.join(ev, "lam0.5", "log.jsonl"), "#1baf7a"),
            ("linear_proj", os.path.join(ev, "linear_proj", "log.jsonl"), "#eda100")]),
        ("Văn bản: cả báo cáo (như CLIP)", [
            ("clip_aug", os.path.join(ev, "clip_aug", "log.jsonl"), "#e87ba4"),
            ("clip_style", os.path.join(ev, "clip_style", "log.jsonl"), "#008300"),
            ("clip_scratch", os.path.join(ev, "clip_scratch", "log.jsonl"), "#6250d6")]),
    ]
    if not all(os.path.exists(f) for _, runs in panels for _, f, _ in runs):
        print("  (bỏ hình loss mức 3: thiếu log — tải bằng eval_iu_experiments.py hoặc hf download)"); return
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.84, top=0.92, bottom=0.11, wspace=0.58)
    for ax, (title, runs) in zip(axes, panels):
        ends = []
        for label, f, col in runs:
            L = jl(f)[:30]
            x, y = [r["eval"] for r in L], [r["val_loss"] for r in L]
            ax.plot(x, y, color=col, lw=2.4, zorder=3)
            b = min(range(len(y)), key=lambda i: y[i])
            ax.plot(x[b], y[b], marker="*", ms=17, color=col, mec=SURFACE, mew=1.5, zorder=5)
            ends.append([y[-1], label, col])
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
        for yv, label, col in ends:
            ax.plot([30.8, 32.6], [yv, yv], color=col, lw=3, clip_on=False)
            ax.text(33.2, yv, label, fontsize=12.5, color=INK, va="center")
        ax.axhline(math.log(32), color=INK2, lw=1.5, ls=":", zorder=2)
        ax.set_title(title, fontsize=15)
        ax.set_xlim(0, 30); ax.set_xlabel("Epoch")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 1)))
    axes[0].text(0.5, math.log(32) + 0.015, "log 32: đoán ngẫu nhiên", fontsize=12, color=INK2, va="bottom")
    axes[0].set_ylabel("Loss kiểm định (InfoNCE)")
    axes[0].plot([], [], marker="*", ms=14, color=INK2, lw=0, label="epoch có loss kiểm định thấp nhất")
    axes[0].legend(loc="lower left", fontsize=12)
    save(fig, "fig10_loss_muc3")


def fig12(zs):
    """Mức 1: zero-shot và linear probe của nhóm so với paper, từng tập (chấm = nhóm, vòng = paper)."""
    lp = {r["dataset"]: r["value"] for r in jl(os.path.join(CL, "results", "level1_linear.jsonl"))}
    ens = {r["dataset"]: r["value"] for r in zs if r["mode"] == "ensemble" and r["model"] == "openai/clip-vit-base-patch32"}
    if not lp or len(ens) < 2:
        print("  (bỏ hình mức 1: chưa có kết quả)"); return
    order = [("imagenet", "ImageNet"), ("imagenetv2", "ImageNetV2*"), ("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"),
             ("stl10", "STL-10"), ("pets", "Oxford Pets"), ("food101", "Food-101"), ("mnist", "MNIST")]
    paper_zs = {"mnist": 51.9, "cifar10": 91.3, "cifar100": 65.1, "stl10": 97.2, "pets": 87.0, "food101": 84.4, "imagenet": 63.2,
                "imagenetv2": 55.93}
    paper_lp = {"mnist": 99.0, "cifar10": 95.1, "cifar100": 80.5, "stl10": 98.3, "pets": 90.0, "food101": 88.8,
                "imagenet": 76.1}
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.10, wspace=0.12)
    names = [n for _, n in order]
    for ax, title, ours, paper in [(axes[0], "Zero-shot", ens, paper_zs), (axes[1], "Linear probe", lp, paper_lp)]:
        for i, (k, _) in enumerate(order):
            y = len(order) - 1 - i
            if k in paper:
                ax.plot(paper[k], y, "o", ms=15, mfc="none", mec=INK, mew=2, zorder=4)
            if k in ours:
                ax.plot(ours[k], y, "o", ms=9, color=C_CLIP, zorder=5)
                d = ours[k] - paper[k] if k in paper else None
                txt = vn(ours[k]) + ("" if d is None else f"  ({'+' if d >= 0 else '−'}{vn(abs(d))})")
                ax.text(max(ours[k], paper.get(k, 0)) + 1.5, y, txt, va="center", fontsize=12.5, color=INK)
            elif k in paper:
                ax.text(paper[k] + 1.5, y, "không chạy" if k == "imagenet" else "đang chạy", va="center", fontsize=12,
                        color=MUTED)
        ax.set_title(title, fontsize=16)
        ax.set_xlim(40, 112)
        ax.set_xticks(range(40, 101, 10))
        ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Độ chính xác (%)")
    axes[0].set_yticks(range(len(order)), names[::-1], fontsize=14)
    handles = [Line2D([], [], marker="o", ms=9, color=C_CLIP, lw=0, label="nhóm (CLIP ViT-B/32, trọng số chính thức)"),
               Line2D([], [], marker="o", ms=15, mfc="none", mec=INK, mew=2, lw=0, label="paper [C] Table 10–11")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.13, 0.99), ncol=2, fontsize=13, frameon=False)
    save(fig, "fig11_muc1_so_paper")


def fig13(zs):
    """Zero-shot theo cỡ mô hình ([C] Fig. 9, Table 11): mỗi tập một ô; nét liền = nhóm, vòng = paper."""
    models = ["openai/clip-vit-base-patch32", "openai/clip-vit-base-patch16", "openai/clip-vit-large-patch14",
              "openai/clip-vit-large-patch14-336"]
    short = ["B/32", "B/16", "L/14", "L/14\n@336"]
    paper = {
        "cifar10": [91.3, 91.6, 96.2, 95.7], "cifar100": [65.1, 68.7, 77.9, 77.5], "stl10": [97.2, 98.2, 99.3, 99.4],
        "pets": [87.0, 88.9, 93.5, 93.5], "food101": [84.4, 89.2, 92.9, 93.8], "mnist": [51.9, 56.0, 87.2, 88.3],
        "imagenetv2": [55.93, None, None, None]}
    ens = {(r["model"], r["dataset"]): r["value"] for r in zs if r["mode"] == "ensemble"}
    sets = [("imagenetv2", "ImageNetV2"), ("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("stl10", "STL-10"),
            ("pets", "Oxford Pets"), ("food101", "Food-101"), ("mnist", "MNIST")]
    if sum(1 for m in models if (m, "cifar10") in ens) < 2:
        print("  (bỏ hình cỡ mô hình: chưa đủ mô hình)"); return
    fig, axes = plt.subplots(2, 4, figsize=(W, H))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.10, wspace=0.38, hspace=0.55)
    for ax, (k, name) in zip(axes.flat, sets):
        x = range(len(models))
        ours = [ens.get((m, k)) for m in models]
        ax.plot([i for i, v in zip(x, ours) if v is not None], [v for v in ours if v is not None], "-o", color=C_CLIP,
                lw=2.4, ms=7, zorder=4)
        pv = paper.get(k, [None] * 4)
        ax.plot([i for i, v in zip(x, pv) if v is not None], [v for v in pv if v is not None], "o", ms=12, mfc="none",
                mec=INK, mew=1.8, zorder=5)
        vals = [v for v in ours + pv if v is not None]
        lo, hi = min(vals), max(vals)
        pad = max(1.5, (hi - lo) * 0.25)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(list(x), short, fontsize=11)
        ax.set_title(name, fontsize=14)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
        ax.tick_params(axis="y", labelsize=11)
    axes.flat[-1].axis("off")
    handles = [Line2D([], [], marker="o", ms=7, color=C_CLIP, lw=2.4, label="nhóm (zero-shot, prompt chính thức)"),
               Line2D([], [], marker="o", ms=12, mfc="none", mec=INK, mew=1.8, lw=0, label="paper [C] Table 11")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.99), ncol=2, fontsize=13, frameon=False)
    save(fig, "fig12_co_mo_hinh")


def fig14():
    """Few-shot linear probe so với zero-shot ([C] Fig. 6–7), ViT-B/32: mỗi tập một ô."""
    rows = [r for r in jl(os.path.join(CL, "results", "fewshot.jsonl")) if r["model"] == "openai/clip-vit-base-patch32"]
    zs = {r["dataset"]: r["value"] for r in jl(os.path.join(CL, "results", "level1_zeroshot.jsonl"))
          if r["model"] == "openai/clip-vit-base-patch32" and r["mode"] == "ensemble"}
    sets = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("stl10", "STL-10"), ("pets", "Oxford Pets"),
            ("food101", "Food-101"), ("mnist", "MNIST")]
    if not rows:
        print("  (bỏ hình few-shot: chưa có kết quả)"); return
    ks = [1, 2, 4, 8, 16]
    fig, axes = plt.subplots(2, 3, figsize=(W, H))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.10, wspace=0.28, hspace=0.5)
    for ax, (k, name) in zip(axes.flat, sets):
        m = [float(np.mean([r["value"] for r in rows if r["dataset"] == k and r["k"] == kk])) for kk in ks]
        sd = [float(np.std([r["value"] for r in rows if r["dataset"] == k and r["k"] == kk])) for kk in ks]
        ax.errorbar(ks, m, yerr=sd, fmt="-o", color=C_CONVIRT, lw=2.2, ms=6, capsize=3, zorder=4)
        if k in zs:
            ax.axhline(zs[k], color=C_CLIP, lw=2, ls="--", zorder=3)
            ax.text(1.05, zs[k], vn(zs[k]), color=INK, fontsize=11, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(kk) for kk in ks], fontsize=11)
        ax.minorticks_off()
        ax.set_title(name, fontsize=14)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
        ax.tick_params(axis="y", labelsize=11)
    for ax in axes[1]:
        ax.set_xlabel("Số ảnh có nhãn mỗi lớp", fontsize=12)
    handles = [Line2D([], [], marker="o", ms=6, color=C_CONVIRT, lw=2.2, label="linear probe k ảnh/lớp (3 lần lấy mẫu)"),
               Line2D([], [], color=C_CLIP, lw=2, ls="--", label="zero-shot (không ảnh nào)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.99), ncol=2, fontsize=13, frameon=False)
    save(fig, "fig13_fewshot")


def fig15():
    """Mức 3: kết quả đánh giá khi bật các công tắc kiểu CLIP (Bảng C4). Mỗi ô một thước đo; dải xám = khoảng dao động
    của ConVIRT mặc định qua 3 seed tiền huấn luyện (chênh nhỏ hơn dải này không kết luận được); chấm rỗng = từng seed probe."""
    res = os.path.join(CR, "results")
    name = lambda path: os.path.basename(os.path.dirname(path.replace(chr(92), "/")))
    rsna, ret, zs = {}, {}, {}
    for r in jl(os.path.join(res, "iu_exp_rsna1.jsonl")):
        rsna.setdefault(name(r["checkpoint"]), []).append(r["test"])
    for r in jl(os.path.join(res, "iu_exp_retrieval.jsonl")):
        if "text_image" in r:
            ret[name(r["checkpoint"])] = r["text_image"]["P@10"]
    for r in jl(os.path.join(res, "iu_exp_zeroshot.jsonl")):
        zs[(name(r["model"]), r["dataset"])] = r["mean_auc"]
    rows = [("convirt_iu", "ConVIRT mặc định"), ("learn_tau", "τ học được"), ("lam0.5", "λ = 0,5"),
            ("linear_proj", "chiếu tuyến tính"), ("clip_aug", "cắt vuông, bỏ t_u, cả báo cáo"),
            ("clip_style", "gộp tất cả, giữ khởi tạo"), ("clip_scratch", "gộp tất cả, từ đầu")]
    seeds = ["convirt_iu", "seed1", "seed2"]
    if not all(k in ret for k, _ in rows):
        print("  (bỏ hình kết quả mức 3: chưa đánh giá xong)"); return
    panels = [
        ("Linear RSNA 1%\n(AUC)", lambda k: float(np.mean(rsna[k])), 50, (38, 92)),
        ("Truy hồi văn bản→ảnh\n(P@10)", lambda k: ret[k], 12.5, (10, 27)),
        ("Zero-shot RSNA\n(AUC)", lambda k: zs[(k, "rsna_test")], 50, (38, 92)),
        ("Zero-shot CheXpert\n(AUC)", lambda k: zs[(k, "valid.csv")], 50, (38, 92)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.82, bottom=0.07, wspace=0.12)
    y = list(range(len(rows)))[::-1]
    for i, (ax, (title, get, chance, xlim)) in enumerate(zip(axes, panels)):
        band = [get(k) for k in seeds]
        ax.axvspan(min(band), max(band), color=GRID, zorder=1, lw=0)
        ax.axvline(chance, color=INK2, lw=1.5, ls=":", zorder=2)
        for yy, (k, _) in zip(y, rows):
            col = C_CONVIRT if k == "convirt_iu" else C_CLIP
            v = get(k)
            if i == 0:
                ax.plot(rsna[k], [yy] * len(rsna[k]), "o", ms=7, mfc="none", mec=col, mew=1.3, zorder=3)
            ax.plot(v, yy, "o", ms=12, color=col, mec=SURFACE, mew=2, zorder=4)
            ax.text(v, yy + 0.3, vn(v), fontsize=11.5, color=INK, ha="center", va="bottom")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_title(title, fontsize=14.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.tick_params(axis="x", labelsize=11)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    axes[0].set_yticks(y, [lab for _, lab in rows], fontsize=13)
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ms=11, color=C_CONVIRT, lw=0, label="ConVIRT"),
               Line2D([], [], marker="o", ms=11, color=C_CLIP, lw=0, label="bật công tắc kiểu CLIP"),
               Patch(color=GRID, label="dao động ConVIRT qua 3 seed"),
               Line2D([], [], color=INK2, lw=1.5, ls=":", label="đoán ngẫu nhiên"),
               Line2D([], [], marker="o", ms=7, mfc="none", mec=INK2, lw=0, label="từng seed probe")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=5, fontsize=12, frameon=False,
               columnspacing=1.4, handletextpad=0.5)
    save(fig, "fig14_muc3_ketqua")


def fig16():
    """[V] Fig. 3: t-SNE ảnh ứng viên CheXpert 8×200, 5 nhóm như paper; mỗi mô hình một ô. Tiêu đề ô kèm k-NN (không gian
    gốc, trước t-SNE) để không phải đọc hình bằng mắt."""
    import pandas as pd
    path, chk = os.path.join(CR, "results", "tsne_coords.csv"), os.path.join(CR, "results", "tsne_check.json")
    if not (os.path.exists(path) and os.path.exists(chk)):
        print("  (bỏ hình t-SNE: chưa chạy analysis_tsne.py)"); return
    df = pd.read_csv(path)
    with open(chk, encoding="utf-8") as f:
        check = json.load(f)
    panels = [(m, lab) for m, lab in [("imagenet", "ImageNet"), ("clip", "CLIP ViT-B/32"), ("simclr", "SimCLR (IU X-ray)"),
                                      ("convirt", "ConVIRT (IU X-ray)")] if m in set(df["model"])]
    cats = [("Pneumonia", "Viêm phổi"), ("Pleural Effusion", "Tràn dịch màng phổi"), ("Pneumothorax", "Tràn khí màng phổi"),
            ("Cardiomegaly", "Tim to"), ("Atelectasis", "Xẹp phổi")]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    fig, axes = plt.subplots(1, len(panels), figsize=(W, H))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.03, wspace=0.06)
    for ax, (m, lab) in zip(np.atleast_1d(axes), panels):
        d = df[df["model"] == m]
        for (c, _), col in zip(cats, cols):
            e = d[d["cat"] == c]
            ax.scatter(e["x"], e["y"], s=16, color=col, edgecolors=SURFACE, linewidths=0.4, alpha=0.9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        k = check["models"][m]["knn10_5"]
        ax.set_title(f"{lab}\nk-NN {vn(k, 0)}%", fontsize=14, loc="left")
    handles = [Line2D([], [], marker="o", ms=9, color=col, lw=0, label=vi) for (_, vi), col in zip(cats, cols)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=5, fontsize=13, frameon=False,
               columnspacing=1.4, handletextpad=0.3)
    save(fig, "fig15_tsne")


def fig17():
    """Cải tiến CLIP: CLIP gốc → 4 bản tinh chỉnh trên IU X-ray (2×2) → so với ConVIRT cùng dữ liệu. Mỗi ô một thước đo;
    dải xám = dao động ConVIRT qua 3 seed tiền huấn luyện."""
    res = os.path.join(CR, "results")
    name = lambda path: os.path.basename(os.path.dirname(path.replace(chr(92), "/")))
    rsna, ret, zs = {}, {}, {}
    for r in jl(os.path.join(res, "iu_exp_rsna1.jsonl")):
        rsna.setdefault(name(r["checkpoint"]), []).append(r["test"])
    for r in jl(os.path.join(res, "iu_exp_retrieval.jsonl")):
        if "text_image" in r:
            ret[name(r["checkpoint"])] = r["text_image"]["P@10"]
    for r in jl(os.path.join(res, "iu_exp_zeroshot.jsonl")):
        zs[(name(r["model"]), r["dataset"])] = r["mean_auc"]
    # CLIP gốc: các lượt đánh giá trước, cùng giao thức
    rsna["clip"] = [r["test"] for r in jl(os.path.join(res, "rsna_clip.jsonl")) if r["init"] == "clip" and r["fraction"] == 0.01]
    ret["clip"] = next((r["text_image"]["P@10"] for r in jl(os.path.join(res, "retrieval.jsonl")) if r["init"] == "clip"), None)
    for r in jl(os.path.join(res, "zeroshot.jsonl")):
        if r["init"] == "clip":
            zs[("clip", r["dataset"])] = r["mean_auc"]
    rows = [("clip", "CLIP gốc (web)", C_RANDOM),
            ("clipft_clip", "tinh chỉnh: công thức CLIP", C_CLIP),
            ("clipft_aug", "+ tăng cường ConVIRT", C_CLIP),
            ("clipft_sent", "+ lấy 1 câu", C_CLIP),
            ("clipft_convirt", "+ cả hai (kiểu ConVIRT)", C_CLIP),
            ("convirt_iu", "ConVIRT (cùng dữ liệu)", C_CONVIRT)]
    seeds = ["convirt_iu", "seed1", "seed2"]
    if not all(k in ret and ret[k] is not None for k, _, _ in rows):
        print("  (bỏ hình cải tiến CLIP: chưa đánh giá xong)"); return
    panels = [
        ("Zero-shot RSNA\n(AUC)", lambda k: zs[(k, "rsna_test")], 50, (28, 92)),
        ("Zero-shot CheXpert\n(AUC)", lambda k: zs[(k, "valid.csv")], 50, (28, 92)),
        ("Linear RSNA 1%\n(AUC)", lambda k: float(np.mean(rsna[k])), 50, (28, 92)),
        ("Truy hồi văn bản→ảnh\n(P@10)", lambda k: ret[k], 12.5, (10, 25)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.82, bottom=0.07, wspace=0.12)
    y = list(range(len(rows)))[::-1]
    for ax, (title, get, chance, xlim) in zip(axes, panels):
        band = [get(k) for k in seeds]
        ax.axvspan(min(band), max(band), color=GRID, zorder=1, lw=0)
        ax.axvline(chance, color=INK2, lw=1.5, ls=":", zorder=2)
        for yy, (k, _, col) in zip(y, rows):
            v = get(k)
            ax.plot(v, yy, "o", ms=13, color=col, mec=SURFACE, mew=2, zorder=4)
            ax.text(v, yy + 0.3, vn(v), fontsize=12, color=INK, ha="center", va="bottom")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_title(title, fontsize=14.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.tick_params(axis="x", labelsize=11)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    axes[0].set_yticks(y, [lab for _, lab, _ in rows], fontsize=13)
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ms=11, color=C_RANDOM, lw=0, label="CLIP gốc"),
               Line2D([], [], marker="o", ms=11, color=C_CLIP, lw=0, label="CLIP tinh chỉnh trên IU X-ray"),
               Line2D([], [], marker="o", ms=11, color=C_CONVIRT, lw=0, label="ConVIRT"),
               Patch(color=GRID, label="dao động ConVIRT qua 3 seed"),
               Line2D([], [], color=INK2, lw=1.5, ls=":", label="đoán ngẫu nhiên")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=5, fontsize=12, frameon=False,
               columnspacing=1.4, handletextpad=0.5)
    save(fig, "fig16_cai_tien_clip")


def fig18():
    """WiSE-FT: đường đánh đổi khi nội suy trọng số CLIP gốc (α = 0) ↔ bản tinh chỉnh trên X-quang (α = 1).
    Trục ngang: zero-shot ảnh thường (TB ImageNetV2, Pets, CIFAR-10, STL-10); trục dọc: zero-shot X-quang (TB RSNA, CheXpert)."""
    path = os.path.join(CR, "results", "wiseft_rows.json")
    NAT = ("imagenetv2", "pets", "cifar10", "stl10")
    if not os.path.exists(path):
        print("  (bỏ hình WiSE-FT: chưa chạy wise_ft.py)"); return
    with open(path, encoding="utf-8") as f:
        rows = [r for r in json.load(f)["rows"] if all(r.get(k) is not None for k in ("zs_rsna", "zs_chex", *NAT))]
    if len(rows) < 3:
        print("  (bỏ hình WiSE-FT: chưa đủ điểm)"); return
    xs = [sum(r[k] for k in NAT) / len(NAT) for r in rows]
    ys = [(r["zs_rsna"] + r["zs_chex"]) / 2 for r in rows]
    name = lambda path: os.path.basename(os.path.dirname(path.replace(chr(92), "/")))
    zs = {(name(r["model"]), r["dataset"]): r["mean_auc"] for r in jl(os.path.join(CR, "results", "iu_exp_zeroshot.jsonl"))}
    conv = [v for v in [(zs.get(("convirt_iu", "rsna_test")), zs.get(("convirt_iu", "valid.csv")))] if None not in v]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.12)
    ax.plot(xs, ys, "-", color=C_CLIP, lw=2.4, zorder=3)
    for x, y, r in zip(xs, ys, rows):
        a = r["alpha"]
        col = C_RANDOM if a == 0 else C_CLIP
        ax.plot(x, y, "o", ms=13, color=col, mec=SURFACE, mew=2, zorder=4)
        lab = "α = 0 (CLIP gốc)" if a == 0 else ("α = 1 (tinh chỉnh)" if a == 1 else f"α = {vn(a, 2)}")
        off, ha = {0: ((-14, -4), "right"), 1: ((4, -26), "left"), 0.75: ((4, -26), "left")}.get(a, ((10, -4), "left"))
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=13, color=INK, ha=ha)
    if conv:
        cy = sum(conv[0]) / 2
        ax.axhline(cy, color=C_CONVIRT, lw=2, ls="--", zorder=2)
        ax.text(max(xs), cy + 0.8, f"ConVIRT (X-quang {vn(cy)}; không làm được zero-shot ảnh thường)", color=INK, fontsize=12, ha="right")
    ax.axhline(50, color=INK2, lw=1.5, ls=":", zorder=2)
    ax.text(max(xs), 50.8, "đoán ngẫu nhiên (AUC 50)", color=INK2, fontsize=12, ha="right")
    ax.set_xlabel("Zero-shot ảnh thường — TB ImageNetV2, Pets, CIFAR-10, STL-10 (%)")
    ax.set_ylabel("Zero-shot X-quang — TB AUC RSNA và CheXpert")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    ax.grid(axis="x", color=GRID)
    save(fig, "fig17_wiseft")


def fig19():
    """[V] Fig. 4: (a) loss kiểm định theo epoch; (b)–(d) kết quả cuối theo −loss, mỗi điểm một snapshot. Tiêu đề ô kèm hệ
    số Pearson (bỏ epoch 0 như paper). Epoch 0 (chưa huấn luyện) vẽ màu xám."""
    path = os.path.join(CR, "results", "curve_rows.json")
    if not os.path.exists(path):
        print("  (bỏ hình loss ↔ kết quả: chưa chạy analysis_loss_curve.py)"); return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows, corr = data["rows"], data["corr"]["bỏ epoch 0 (như paper)"]
    log = [r for r in jl(os.path.join(CR, "runs", "iu_exp_eval", "curve", "log.jsonl")) if r.get("eval")]
    fig, axes = plt.subplots(1, 4, figsize=(W, H))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.14, wspace=0.38)
    ax = axes[0]
    if log:
        ax.plot([r["eval"] for r in log], [r["val_loss"] for r in log], "-", color=C_CONVIRT, lw=2)
    for r in rows:
        ax.plot(r["epoch"], r["val_loss"], "o", ms=8, color=C_RANDOM if r["epoch"] == 0 else C_CONVIRT, mec=SURFACE, mew=1.5)
    ax.set_title("(a) Loss kiểm định", fontsize=14)
    ax.set_xlabel("epoch")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 2)))
    for ax, (k, lab) in zip(axes[1:], [("rsna", "(b) RSNA linear 1%"), ("ii", "(c) Ảnh→ảnh P@10"), ("ti", "(d) Văn bản→ảnh P@10")]):
        for r in rows:
            ax.plot(-r["val_loss"], r[k], "o", ms=9, color=C_RANDOM if r["epoch"] == 0 else C_CONVIRT, mec=SURFACE, mew=1.5)
        ax.set_title(f"{lab}\nr = {vn(corr[k][0], 2)}", fontsize=14)
        ax.set_xlabel("−loss kiểm định")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 2)))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    handles = [Line2D([], [], marker="o", ms=9, color=C_CONVIRT, lw=0, label="snapshot (2 epoch/lần)"),
               Line2D([], [], marker="o", ms=9, color=C_RANDOM, lw=0, label="epoch 0 (chưa huấn luyện)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=2, fontsize=13)
    save(fig, "fig18_loss_curve")


def fig19_kiem_chung():
    """Slide 18: mốc so sánh (không phụ thuộc dữ liệu tiền huấn luyện) chạy trên đúng tập của paper — mỗi hàng là
    Δ = nhóm − paper. Số nhóm đọc từ results/, số paper ghi tay từ [V] Table 1a, 1b, 2."""
    res = os.path.join(CR, "results")

    def avg(path, init, mode, frac):
        v = [r["test"] for r in jl(os.path.join(res, path))
             if r["init"] == init and r["mode"] == mode and abs(r["fraction"] - frac) < 1e-6 and not r.get("checkpoint")]
        return sum(v) / len(v) if v else None

    rt = next((r for r in jl(os.path.join(res, "retrieval.jsonl")) if r["init"] == "imagenet"), None)
    ii = rt["image_image"] if rt else {}
    groups = [  # (nhóm hàng, khởi tạo, [(nhãn, nhóm, paper)])
        ("ImageNet · truy hồi ảnh→ảnh 8×200", "imagenet",
         [(f"P@{k}", ii.get(f"P@{k}"), p) for k, p in [(5, 14.8), (10, 14.4), (50, 15.0)]]),
        ("ImageNet · RSNA linear", "imagenet", [(f"{n}%", avg("rsna_paper.jsonl", "imagenet", "linear", f), p)
                                     for n, f, p in [(1, 0.01, 82.8), (10, 0.1, 85.4), (100, 1.0, 86.9)]]),
        ("ImageNet · CheXpert linear", "imagenet", [(f"{n}%", avg("chexpert.jsonl", "imagenet", "linear", f), p)
                                         for n, f, p in [(1, 0.0895, 75.7), (10, 0.89505, 79.7)]]),
        ("ImageNet · RSNA fine-tune", "imagenet", [(f"{n}%", avg("finetune_rsna.jsonl", "imagenet", "finetune", f), p)
                                        for n, f, p in [(1, 0.01, 83.1), (10, 0.1, 87.3), (100, 1.0, 90.8)]]),
        ("Ngẫu nhiên · RSNA fine-tune", "random", [(f"{n}%", avg("finetune_rsna.jsonl", "random", "finetune", f), p)
                                      for n, f, p in [(1, 0.01, 71.9), (10, 0.1, 82.2), (100, 1.0, 88.5)]]),
        ("Ngẫu nhiên · linear trên encoder đóng băng (mức sàn)", "random",
         [(f"RSNA {n}%", avg("rsna_paper.jsonl", "random", "linear", f), p)
          for n, f, p in [(1, 0.01, 55.0), (10, 0.1, 67.3), (100, 1.0, 72.3)]]
         + [(f"CheXpert {n}%", avg("chexpert.jsonl", "random", "linear", f), p)
            for n, f, p in [(1, 0.0895, 58.2), (10, 0.89505, 63.7)]]),
    ]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.30, right=0.80, top=0.90, bottom=0.10)
    y, ticks, labels = 0, [], []
    for gi, (title, init, rows) in enumerate(groups):
        floor = gi == len(groups) - 1                      # hàng "mức sàn": lệch lớn, đọc riêng
        col = C_IMAGENET if init == "imagenet" else C_RANDOM
        ax.text(-0.43, y - 0.15, title,
                transform=ax.get_yaxis_transform(), fontsize=13, weight="bold", color=INK, ha="left", va="bottom")
        y -= 0.75
        for lab, ours, paper in rows:
            ticks.append(y); labels.append(lab)
            if ours is None:
                ax.text(0, y, "đang chạy", va="center", ha="center", fontsize=12, color=MUTED)
            else:
                d = ours - paper
                ax.plot([0, d], [y, y], color=col, lw=2, alpha=0.6, zorder=3)
                ax.plot(d, y, "o", ms=10, color=col, mfc=SURFACE if floor else col, mec=col if floor else SURFACE,
                        mew=2 if floor else 1.5, zorder=4)
                ax.text(1.02, y, f"{'+' if d >= 0 else '−'}{vn(abs(d))}   ({vn(ours)} so với {vn(paper)})",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=12.5, color=INK)
            y -= 0.62
        y -= 0.35
    ax.axvspan(-2, 2, color=GRID, alpha=0.7, zorder=1, lw=0)
    ax.axvline(0, color=INK2, lw=1.4, zorder=2)
    ax.text(0, y + 0.3, "vùng khớp paper (±2)", ha="center", va="center", fontsize=12, color=INK2)
    ax.set_yticks(ticks, labels, fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y, 0.4)
    ax.set_xlim(-6, 12)
    ax.set_xlabel("Nhóm − paper (điểm AUC; truy hồi: điểm P@k)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ("+" if v > 0 else "−" if v < 0 else "") + vn(abs(v), 0)))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    handles = [Line2D([], [], marker="o", ms=10, color=C_IMAGENET, lw=0, label="ImageNet"),
               Line2D([], [], marker="o", ms=10, color=C_RANDOM, lw=0, label="khởi tạo ngẫu nhiên, fine-tune"),
               Line2D([], [], marker="o", ms=10, mfc=SURFACE, mec=C_RANDOM, mew=2, lw=0,
                      label="ngẫu nhiên, linear (mức sàn, phụ thuộc trọng số khởi tạo)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=3, fontsize=12.5)
    save(fig, "fig19_kiem_chung")


# ================================================================ bản chỉ CLIP
def fig1_clip():
    """Slide 18 (CLIP): quy trình nhóm làm với CLIP — mức 1, mức 3, cải tiến. Không có làn ConVIRT."""
    fig, ax = canvas((0.04, 0.86))
    for x, t in [(0.17, "Dữ liệu"), (0.47, "Huấn luyện"), (0.76, "Đánh giá")]:
        ax.text(x, 0.82, t, fontsize=17, weight="bold", color=INK2)
    lanes = [
        (0.585, "Mức 1", "đánh giá\nbằng trọng\nsố chính thức",
         [("WIT · 400 triệu cặp\n(không công bố)", dict(color=MUTED, ls="--")),
          ("Trọng số chính thức\nB/32 · B/16 · L/14 · L/14@336px", dict(fc="#fdeee7", ec=C_CLIP, lw=2.2, weight="bold"))],
         ("Không huấn luyện lại\n(592 V100 × 18 ngày)\n→ dùng thẳng trọng số", dict(color=MUTED, ls="--")),
         "[CPU + GPU] zero-shot 21/27 tập\n(3 kiểu prompt) · linear probe 6 tập\nfew-shot · cỡ mô hình · bền vững\ntruy hồi Flickr30k, MSCOCO"),
        (0.335, "Mức 3", "thuật toán\nCLIP trên\nX-quang",
         [("IU X-ray · 3,4k cặp\nảnh–báo cáo (mở)", dict(fc="#fdeee7", ec=C_CLIP, lw=2.2, weight="bold"))],
         ("[GPU] bật từng đơn giản hoá\ncủa CLIP: τ học được, λ = 0,5,\nchiếu tuyến tính, cắt vuông,\ncả báo cáo, học từ đầu", {}),
         "[CPU] RSNA linear 1%\ntruy hồi CheXpert 8×200\nzero-shot RSNA, CheXpert"),
        (0.085, "Cải tiến", "tinh chỉnh\nCLIP cho\nX-quang",
         [("IU X-ray + ROCOv2 5,5k ảnh\n+ cặp ảnh–câu web", dict(fc="#fdeee7", ec=C_CLIP, lw=2.2, weight="bold"))],
         ("[GPU] CLIP B/16, đúng công thức\nCLIP: tương phản + chưng cất\n+ trộn cặp ảnh–câu web", {}),
         "[CPU] các bài X-quang ở trên\n+ zero-shot 4 tập ảnh thường\n(đo mức quên)"),
    ]
    for y0, name, sub, data, train, ev in lanes:
        h = 0.2
        ax.text(0.015, y0 + h - 0.02, name, fontsize=16, weight="bold", color=C_CLIP, va="top")
        ax.text(0.015, y0 + h - 0.075, sub, fontsize=11.5, color=INK2, va="top", linespacing=1.25)
        if len(data) == 2:
            box(ax, 0.13, y0 + 0.105, 0.29, 0.095, data[0][0], size=12.5, **data[0][1])
            box(ax, 0.13, y0, 0.29, 0.095, data[1][0], size=12.5, **data[1][1])
        else:
            box(ax, 0.13, y0 + 0.05, 0.29, 0.11, data[0][0], size=13, **data[0][1])
        box(ax, 0.45, y0, 0.25, h, train[0], size=12.5, **train[1])
        box(ax, 0.73, y0, 0.26, h, ev, size=12.5)
        arrow(ax, 0.42, y0 + h / 2 - (0.05 if len(data) == 2 else 0), 0.45, y0 + h / 2)
        arrow(ax, 0.70, y0 + h / 2, 0.73, y0 + h / 2)
    save(fig, "fig1_quy_trinh_tai_lap_clip")


def fig23_tuong_phan_clip():
    """Slide 7 (CLIP): ma trận N×N ảnh–văn bản ([C] Fig. 1(1)) và loss đối xứng với tham số của CLIP."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.02, 0.06, 0.45, 0.88]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n, x0, y0, c = 4, 0.30, 0.10, 0.16
    for j in range(n):
        box(ax, x0 + j * c + 0.01, y0 + n * c + 0.02, c - 0.02, 0.1, f"T{j + 1}", fc="#fdeee7", ec=C_CLIP, size=14,
            weight="bold")
    for i in range(n):
        yy = y0 + (n - 1 - i) * c
        box(ax, 0.06, yy + 0.01, 0.2, c - 0.02, f"I{i + 1}", fc="#eef6f2", ec=C_IMAGENET, size=14, weight="bold")
        for j in range(n):
            diag = i == j
            ax.add_patch(FancyBboxPatch((x0 + j * c + 0.008, yy + 0.008), c - 0.016, c - 0.016,
                                        boxstyle="round,pad=0,rounding_size=0.01", fc=C_CLIP if diag else BOX,
                                        ec=SURFACE, lw=1))
            ax.text(x0 + j * c + c / 2, yy + c / 2, f"I{i + 1}·T{j + 1}", ha="center", va="center",
                    fontsize=10.5, color=SURFACE if diag else INK2, weight="bold" if diag else "normal")
    ax.text(x0 + n * c / 2, y0 + n * c + 0.15, "N câu (encoder văn bản: Transformer)", ha="center", fontsize=12.5, color=INK)
    ax.text(0.0, y0 + n * c / 2, "N ảnh (encoder ảnh: ResNet / ViT)", ha="center", va="center", rotation=90,
            fontsize=12.5, color=INK)
    ax.text(x0 + n * c / 2, 0.03, "ô cam = N cặp đúng (đường chéo) · ô xám = N² − N cặp sai", ha="center", fontsize=12,
            color=INK2)
    ax2 = fig.add_axes([0.5, 0.06, 0.49, 0.88]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.text(0.0, 0.95, "Loss đối xứng ([C] Fig. 3)", fontsize=15, weight="bold", color=INK)
    ax2.text(0.5, 0.80, r"$S_{ik} = \langle I_i,\,T_k\rangle \cdot e^{t}$  (cosine × nhiệt độ học được)",
             ha="center", fontsize=17, color=INK)
    ax2.text(0.5, 0.64, r"$\mathcal{L} = \frac{1}{2}\,\mathrm{CE}_{\mathrm{hàng}}(S) + \frac{1}{2}\,\mathrm{CE}_{\mathrm{cột}}(S)$",
             ha="center", fontsize=21, color=INK)
    notes = [("hàng i", "ảnh i chọn đúng câu của nó trong N câu", C_IMAGENET),
             ("cột k", "câu k chọn đúng ảnh của nó trong N ảnh", C_CLIP),
             ("½ / ½", "hai chiều ngang nhau (ConVIRT: λ = 0,75)", INK2),
             ("τ học được", "khởi tạo 0,07, chặn ở 1/100 (ConVIRT: 0,1 cố định)", INK2),
             ("N = 32.768", "mỗi ảnh so với 32.767 câu sai (ConVIRT: N = 32)", INK2)]
    for k, (term, desc, col) in enumerate(notes):
        y = 0.47 - k * 0.095
        ax2.add_patch(FancyBboxPatch((0.0, y - 0.03), 0.2, 0.06, boxstyle="round,pad=0.005,rounding_size=0.01",
                                     fc=SURFACE, ec=col, lw=2))
        ax2.text(0.1, y, term, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
        ax2.text(0.23, y, desc, va="center", fontsize=12, color=INK)
    save(fig, "fig23_tuong_phan_clip")


def clip_rows():
    """Số 3 seed cho các bản CLIP B/16 của vòng 3–4, đọc thẳng từ results/. Trả về dict tên → {thước đo: [giá trị theo seed]}."""
    res = os.path.join(CR, "results")
    base = lambda p: os.path.basename(os.path.dirname(p.replace(chr(92), "/"))) if p.endswith(("best", "best.pt", "best/")) \
        else os.path.basename(p.replace(chr(92), "/"))
    out = {}

    def put(name, key, v):
        out.setdefault(name, {}).setdefault(key, []).append(v)

    for r in jl(os.path.join(res, "iu_exp_zeroshot.jsonl")):
        put(base(r["model"]), "zs_rsna" if r["dataset"] == "rsna_test" else "zs_chex", r["mean_auc"])
    for r in jl(os.path.join(res, "iu_exp_retrieval.jsonl")):
        if "text_image" in r:
            put(base(r["checkpoint"]), "ii", r["image_image"]["P@10"]); put(base(r["checkpoint"]), "ti", r["text_image"]["P@10"])
    seeds_r1 = {}
    for r in jl(os.path.join(res, "iu_exp_rsna1.jsonl")):
        seeds_r1.setdefault(base(r["checkpoint"]), []).append(r["test"])
    for k, v in seeds_r1.items():
        put(k, "rsna1", float(np.mean(v)))
    for r in jl(os.path.join(res, "zeroshot_prompts.jsonl")):
        put(r["model"] + "+" + r["prompts"], "zs_rsna", r["rsna_test"]); put(r["model"] + "+" + r["prompts"], "zs_chex", r["chexpert"])
    nat = {}
    for r in jl(os.path.join(CL, "results", "forgetting_zeroshot.jsonl")):
        nat.setdefault(r["model"], {})[r["dataset"]] = r["value"]
    for r in jl(os.path.join(res, "wiseft_natural.jsonl")):
        nat.setdefault(os.path.basename(r["model"]), {})[r["dataset"]] = r["value"]
    for r in jl(os.path.join(CL, "results", "level1_zeroshot.jsonl")):
        if r.get("model") == "openai/clip-vit-base-patch16" and r.get("mode") == "ensemble":
            nat.setdefault("clip_b16", {})[r["dataset"]] = round(r["value"], 1)   # như forgetting_summary.md
    for m, d in nat.items():
        for ds in ("imagenetv2", "cifar10", "stl10", "pets"):
            if ds in d:
                put(m, "nat_" + ds, d[ds])
        if all(ds in d for ds in ("imagenetv2", "cifar10", "stl10", "pets")):
            put(m, "nat", float(np.mean([d[ds] for ds in ("imagenetv2", "cifar10", "stl10", "pets")])))
    for r in jl(os.path.join(res, "wiseft_zeroshot.jsonl")):
        m = "clip_b16" if "patch16" in r["model"] else os.path.basename(r["model"])
        put(m, "zs_rsna" if r["dataset"] == "rsna_test" else "zs_chex", r["mean_auc"])
    for r in jl(os.path.join(res, "wiseft_retrieval.jsonl")):
        m = "clip_b16" if "patch16" in str(r.get("clip_model")) and not r.get("checkpoint") else os.path.basename(str(r.get("checkpoint")))
        put(m, "ii", r["image_image"]["P@10"]); put(m, "ti", r["text_image"]["P@10"])
    out.setdefault("clip_b32", {})["rsna1"] = [float(np.mean([r["test"] for r in jl(os.path.join(res, "rsna_clip.jsonl"))
                                                               if r["init"] == "clip" and r["fraction"] == 0.01]))]
    b16 = [r["test"] for r in jl(os.path.join(res, "rsna_clip_b16.jsonl")) if r["fraction"] == 0.01]
    if b16:                                   # do rieng 28/11; truoc do bang phai muon so cua B/32
        out.setdefault("clip_b16", {})["rsna1"] = [float(np.mean(b16))]
    return out


def agg(rows, names, key):
    """Gộp 3 seed (tên, tên_s1, tên_s2): trả (trung bình, độ lệch chuẩn mẫu) hoặc (None, None)."""
    v = [x for n in names for x in rows.get(n, {}).get(key, [])]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def seeds3(name, suffix=""):
    return [name + suffix, name + "_s1" + suffix, name + "_s2" + suffix]


def fig31_danh_doi_clip():
    """Slide 24 (CLIP): hệ được chọn so với CLIP B/16 gốc trên ba thước đo, cột ngang + vạch đứt."""
    R = clip_rows()
    p = "clipft_b16_"
    goc = ["clip_b16"]
    ens = seeds3(p + "kd100_pure_roco_mix", "+ensemble")
    mix = seeds3(p + "kd100_pure_roco_mix")   # bộ câu ensemble chỉ dùng cho X-quang
    conv = ["convirt_iu", "seed1", "seed2"]
    rows = [("Zero-shot RSNA\n(AUC)", "zs_rsna", ens, True),
            ("Zero-shot CheXpert\n(AUC)", "zs_chex", ens, True),
            ("TB 4 tập ảnh thường\n(%)", "nat", mix, False)]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.80, bottom=0.16)
    hb = 0.38
    for i, (lab, key, names, xq) in enumerate(rows):
        y = len(rows) - 1 - i
        b, _ = agg(R, goc, key)
        m, sd = agg(R, names, key)
        if m is None:
            continue
        ax.barh(y, m, hb, color=C_CLIP, xerr=sd, ecolor=INK, capsize=5, error_kw=dict(lw=1.4))
        ax.text(m + (sd or 0) + 1.2, y, vn(m), ha="left", va="center", fontsize=15, color=INK, weight="bold")
        if b is not None:
            ax.vlines(b, y - hb / 2 - 0.05, y + hb / 2 + 0.05, color=C_RANDOM, lw=3.0, ls=(0, (3.2, 2)),
                      zorder=6)
            ax.text(b, y + hb / 2 + 0.10, vn(b), ha="center", va="bottom", fontsize=12.5, color=C_RANDOM,
                    weight="bold")
        c, _ = agg(R, conv, key) if xq else (None, None)
        if c is not None:
            ax.vlines(c, y - hb / 2 - 0.05, y + hb / 2 + 0.05, color=C_CONVIRT, lw=3.0, ls=(0, (3.2, 2)),
                      zorder=6)
            ax.text(c, y - hb / 2 - 0.10, vn(c), ha="center", va="top", fontsize=12.5, color=C_CONVIRT,
                    weight="bold")
    ax.axvline(50, color=INK2, lw=1.3, ls=":", zorder=7)
    ax.text(50, len(rows) - 0.46, "đoán ngẫu nhiên", ha="center", va="bottom", fontsize=11.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=14)
    ax.set_ylim(-0.60, len(rows) - 0.32)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Điểm (%)", fontsize=13)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    handles = [Patch(color=C_CLIP, label="hệ được chọn (TB 3 seed ± độ lệch chuẩn)"),
               Line2D([], [], color=C_RANDOM, lw=3.0, ls=(0, (3.2, 2)), label="CLIP B/16 gốc"),
               Line2D([], [], color=C_CONVIRT, lw=3.0, ls=(0, (3.2, 2)), label="ConVIRT, cùng tập đánh giá")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.97), ncol=3, fontsize=12.5,
               columnspacing=2.0)
    fig.text(0.05, 0.062, "Hai hàng X-quang: cột cam vượt xa vạch xám (CLIP gốc) và vượt cả vạch xanh (ConVIRT).",
             fontsize=12, color=INK2)
    fig.text(0.05, 0.028, "Hàng dưới: cột cam gần sát vạch xám — ảnh thường hầu như không mất.",
             fontsize=12, color=INK2)
    save(fig, "fig31_danh_doi_clip")


def fig32_he_chon_so_clip_goc():
    """Slide 25 (CLIP): hệ được chọn (pure_roco_mix + ensemble) so với CLIP B/16 gốc, X-quang và ảnh thường."""
    R = clip_rows()
    mix = seeds3("clipft_b16_kd100_pure_roco_mix")
    ens = seeds3("clipft_b16_kd100_pure_roco_mix", "+ensemble")
    conv = ["convirt_iu", "seed1", "seed2"]
    xr = [("Zero-shot\nRSNA", "zs_rsna", ens, "clip_b16"), ("Zero-shot\nCheXpert", "zs_chex", ens, "clip_b16"),
          ("RSNA\nlinear 1%", "rsna1", mix, "clip_b16"), ("Truy hồi\nảnh→ảnh", "ii", mix, "clip_b16"),
          ("Truy hồi\nvăn bản→ảnh", "ti", mix, "clip_b16")]
    nat = [("ImageNetV2", "nat_imagenetv2"), ("CIFAR-10", "nat_cifar10"), ("STL-10", "nat_stl10"), ("Pets", "nat_pets"),
           ("TB 4 tập", "nat")]
    fig, axes = plt.subplots(1, 3, figsize=(W, H), gridspec_kw={"width_ratios": [3, 2, 5]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.15, wspace=0.28)
    wb = 0.56

    def draw(ax, items, ylim):
        for i, it in enumerate(items):
            lab, key, names, bkey = it
            b, _ = agg(R, [bkey], key)
            m, s = agg(R, names, key)
            d = (ylim[1] - ylim[0]) * 0.016
            cao = b is not None and m is not None and b > m   # mốc nằm trên đỉnh cột
            if m is not None:
                ax.bar(i, m, wb, color=C_CLIP, yerr=s, ecolor=INK, capsize=4, error_kw=dict(lw=1.3))
                # mốc cao hơn cột thì số của cột ghi trong lòng cột, nhường chỗ phía trên cho mốc
                ax.text(i, m - 1.6 * d if cao else m + (s or 0) + d, vn(m), ha="center",
                        va="top" if cao else "bottom", fontsize=12,
                        color=SURFACE if cao else INK, weight="bold")
            if b is not None:   # mốc CLIP gốc: vạch đứt, cùng quy ước với fig35
                ax.hlines(b, i - wb / 2 - 0.06, i + wb / 2 + 0.06, color=C_RANDOM, lw=2.8, ls=(0, (3.5, 2)),
                          zorder=6)
                ax.text(i, b + d if cao else b - d, vn(b), ha="center", va="bottom" if cao else "top",
                        fontsize=11, color=C_RANDOM if cao else SURFACE, weight="bold")
            c, _ = agg(R, conv, key)
            if c is not None:
                ax.hlines(c, i - wb / 2 - 0.06, i + wb / 2 + 0.06, color=C_CONVIRT, lw=2.6, ls=(0, (3.2, 2)),
                          zorder=6)
        ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=11.5)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))

    draw(axes[0], [x for x in xr if x[1] in ("zs_rsna", "zs_chex", "rsna1")], (0, 100))
    axes[0].axhline(50, color=INK2, lw=1.3, ls=":")
    axes[0].set_title("X-quang (AUC)", fontsize=15)
    draw(axes[1], [x for x in xr if x[1] in ("ii", "ti")], (0, 40))
    axes[1].axhline(12.5, color=INK2, lw=1.3, ls=":")
    axes[1].set_title("X-quang (P@10)", fontsize=15)
    draw(axes[2], [(lab, key, mix, "clip_b16") for lab, key in nat], (40, 105))
    axes[2].set_title("Ảnh thường, zero-shot (%)", fontsize=15)
    handles = [Patch(color=C_CLIP, label="hệ được chọn (TB ± độ lệch chuẩn 3 seed)"),
               Line2D([], [], color=C_RANDOM, lw=2.8, ls=(0, (3.5, 2)), label="CLIP B/16 gốc"),
               Line2D([], [], color=C_CONVIRT, lw=2.6, ls=(0, (3.2, 2)), label="ConVIRT (3 seed)"),
               Line2D([], [], color=INK2, lw=1.3, ls=":", label="đoán ngẫu nhiên")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=4, fontsize=12,
               columnspacing=1.6)
    save(fig, "fig32_he_chon_so_clip_goc")


def fig33_pipeline_he_chon():
    """Slide CLIP (hệ được chọn): pipeline một lượt huấn luyện của `pure_roco_mix` + bộ câu `ensemble`.

    Vẽ đúng thứ tái lập được bằng clip_repro/reproduce_best.py — không bước nào nối tiếp vòng 1–3."""
    fig, ax = canvas((0.02, 0.92))
    for x, t in [(0.02, "Đầu vào"), (0.40, "Một lượt huấn luyện"), (0.715, "Dùng và chấm")]:
        ax.text(x, 0.87, t, fontsize=17, weight="bold", color=INK2)

    box(ax, 0.02, 0.60, 0.30, 0.19, "IU X-ray 3,4 nghìn cặp ảnh–báo cáo\n+ ROCOv2 5,5 nghìn ảnh X-quang ngực",
        fc="#fdeee7", ec=C_CLIP, lw=2.2, size=13, weight="bold")
    box(ax, 0.02, 0.37, 0.30, 0.17, "Cặp ảnh–câu web\nFlickr30k 1k + MSCOCO 5k", size=13)
    box(ax, 0.02, 0.13, 0.30, 0.17, "CLIP B/16 gốc, ĐÓNG BĂNG\n(làm mẫu cho chưng cất)",
        size=13, color=INK2, ls="--")

    box(ax, 0.40, 0.30, 0.28, 0.49, "", fc="#fdeee7", ec=C_CLIP, lw=2.6)
    ax.text(0.54, 0.705, "CLIP ViT-B/16", ha="center", fontsize=14.5, color=INK, weight="bold")
    ax.text(0.54, 0.628, "khởi tạo từ trọng số OpenAI\nopenai/clip-vit-base-patch16\n"
                         "12 epoch · 3 seed · ~3,5 giờ GPU",
            ha="center", va="top", fontsize=12, color=INK, linespacing=1.5)
    # Ba loss chay cung luc: ten de trong hop, vi khe giua hai hop qua hep cho nhan dai
    ax.text(0.54, 0.462, "Ba loss cùng lúc", ha="center", fontsize=12.5, color=INK, weight="bold")
    for i, (num, lab) in enumerate([("①", "tương phản X-quang–báo cáo"),
                                    ("②", "chưng cất ×100, bám CLIP gốc"),
                                    ("③", "tương phản ảnh web–câu web")]):
        ax.text(0.418, 0.405 - i * 0.045, num + "  " + lab, fontsize=11.5, color=INK2)

    for y, ytarget, num, col in [(0.695, 0.70, "①", C_CLIP),
                                 (0.455, 0.52, "③", C_CLIP),
                                 (0.215, 0.36, "②", MUTED)]:
        arrow(ax, 0.325, y, 0.395, ytarget, color=col)
        ax.text(0.358, (y + ytarget) / 2 + 0.030, num, fontsize=15, color=col, ha="center",
                weight="bold")

    arrow(ax, 0.685, 0.545, 0.713, 0.705)
    box(ax, 0.715, 0.62, 0.27, 0.17, "MỘT bộ trọng số\ndùng chung cho\nX-quang và ảnh thường",
        fc="#fdeee7", ec=C_CLIP, lw=2.2, size=12.5, weight="bold")
    box(ax, 0.715, 0.36, 0.27, 0.20,
        "Chấm zero-shot bằng bộ câu ensemble\n8 câu có bệnh + 12 câu không bệnh\nchọn theo RSNA val — không huấn luyện lại",
        size=12)
    box(ax, 0.715, 0.12, 0.27, 0.18,
        "Zero-shot 84,3 / 79,8 · RSNA 1% 86,2\nvăn bản→ảnh 33,1\nẢnh thường 84,4 (CLIP gốc 84,9)",
        size=12.5, weight="bold", fc="#fdeee7", ec=C_CLIP, lw=2.2)
    arrow(ax, 0.85, 0.615, 0.85, 0.565)
    arrow(ax, 0.85, 0.355, 0.85, 0.305)

    ax.text(0.02, 0.045,
            "Không mượn thành phần nào của ConVIRT: cắt vuông ngẫu nhiên + đọc cả báo cáo = đúng công thức CLIP.",
            fontsize=13, color=INK, weight="bold")
    save(fig, "fig33_pipeline_he_chon")


def fig34_vi_sao_tung_thanh_phan():
    """Slide CLIP 14: bỏ ra từng thành phần khỏi hệ được chọn — còn lại bao nhiêu.

    Kiểu tạ đơn: chấm cam = hệ được chọn, chấm xám = sau khi bỏ, thanh nối = phần mất đi.
    Ba thước đo nằm chung một trục nên chỉ so trong dòng, không so chéo dòng."""
    rows = [   # (thành phần, thước đo, hệ được chọn, sau khi bỏ, ghi chú)
        ("Toàn bộ phần tinh chỉnh", "zero-shot RSNA (AUC)", 84.3, 40.3, "tức CLIP B/16 gốc"),
        ("Chưng cất ×100 theo CLIP gốc", "TB 4 tập ảnh thường (%)", 82.5, 55.0, "đo trên B/32, chỉ IU"),
        ("5,5 nghìn ảnh ROCOv2", "văn bản→ảnh (P@10)", 33.1, 24.2, "còn mỗi IU X-ray"),
        ("Bộ câu ensemble", "zero-shot RSNA (AUC)", 84.3, 76.5, "chỉ đổi lúc chấm"),
        ("Trộn cặp ảnh–câu web vào loss", "TB 4 tập ảnh thường (%)", 84.4, 82.6, ""),
    ]
    rows.sort(key=lambda r: r[2] - r[3])          # mất nhiều nhất lên trên (i=0 nằm dưới cùng)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.305, 0.175, 0.645, 0.615])
    for i, (lab, metric, keep, drop, note) in enumerate(rows):
        ax.plot([drop, keep], [i, i], color=GRID, lw=7, solid_capstyle="round", zorder=2)
        ax.plot(drop, i, "o", ms=15, color=C_RANDOM, zorder=4)
        ax.plot(keep, i, "o", ms=15, color=C_CLIP, zorder=5)
        ax.text(drop - 1.5, i, vn(drop), ha="right", va="center", fontsize=13, color=INK2, weight="bold")
        ax.text(keep + 1.5, i, vn(keep), ha="left", va="center", fontsize=13, color=C_CLIP, weight="bold")
        ax.text(-0.02, i + 0.20, lab, ha="right", va="center", fontsize=13, color=INK,
                transform=ax.get_yaxis_transform())
        phu = metric + ("  ·  " + note if note else "")
        ax.text(-0.02, i - 0.22, phu, ha="right", va="center", fontsize=10.5, color=MUTED,
                transform=ax.get_yaxis_transform())

    ax.axvline(50, color=INK2, lw=1.3, ls=":", zorder=1)
    ax.text(50, len(rows) - 0.42, "đoán ngẫu nhiên của AUC", ha="center", va="bottom", fontsize=11,
            color=INK2)
    ax.set_xlim(15, 100)
    ax.set_ylim(-0.62, len(rows) - 0.28)
    ax.set_yticks([])
    ax.tick_params(labelsize=12.5, colors=INK2)
    ax.set_xlabel("Điểm của thước đo ở dòng đó — thanh xám càng dài, bỏ đi càng mất nhiều",
                  fontsize=13, color=INK, labelpad=10)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=0.9, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)

    fig.legend(handles=[Line2D([], [], marker="o", ms=13, lw=0, color=C_CLIP, label="hệ được chọn"),
                        Line2D([], [], marker="o", ms=13, lw=0, color=C_RANDOM,
                               label="sau khi bỏ thành phần đó")],
               loc="upper left", bbox_to_anchor=(0.305, 0.845), ncol=2, fontsize=12.5, frameon=False)

    fig.text(0.055, 0.935, "Mỗi thành phần đáng bao nhiêu điểm: bỏ ra từng cái, giữ nguyên mọi thứ khác",
             fontsize=16, color=INK, weight="bold")
    fig.text(0.055, 0.888, "Hệ được chọn: CLIP ViT-B/16 từ trọng số OpenAI, 12 epoch, 3 seed. "
             "Ba thước đo khác thang — chỉ so trong dòng.", fontsize=12, color=INK2)
    fig.text(0.055, 0.045, "Không có thành phần nào của ConVIRT trong hệ này: khi đã có ROCOv2, bỏ chúng "
             "đi còn tốt hơn (văn bản→ảnh 29,1 → 33,1).", fontsize=11.5, color=MUTED)
    save(fig, "fig34_vi_sao_tung_thanh_phan")


def fig35_tai_lap_so_paper():
    """Ba luận điểm CLIP tự nhận là làm được, và nhóm tái lập lại được bằng trọng số chính thức.

    Ô 1: zero-shot không dùng ảnh huấn luyện của tập đó ([C] Sec. 3.1.3, Table 11).
    Ô 2: cách viết câu hỏi đáng gần 5% ([C] Sec. 3.1.4).
    Ô 3: zero-shot bền trước dịch chuyển phân phối, khác hẳn mô hình có giám sát ([C] Sec. 3.3, Fig. 13)."""
    zs = {"ImageNet": (63.32, 63.2), "STL-10": (97.12, 97.2),
          "Oxford Pets": (87.14, 87.0), "Food-101": (84.01, 84.4)}
    prompt = [("Tên lớp\ntrần", 58.97), ("1 mẫu\ncâu", 62.04),
              ("Gộp 80\nmẫu câu", 63.32)]
    rb = [("ImageNet\nV2", 70.9, 70.1, 64.3), ("ImageNet\n-R", 89.0, 88.9, 37.7),
          ("ImageNet\n-Sketch", 61.0, 60.2, 25.2), ("ImageNet\n-A", 77.5, 77.2, 2.7)]

    fig, axes = plt.subplots(1, 3, figsize=(W, H), gridspec_kw={"width_ratios": [3.2, 2.5, 4.3]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.66, bottom=0.20, wspace=0.42)

    def dep(ax):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(labelsize=11.5, colors=INK2)

    # --- Ô 1: zero-shot khớp paper -------------------------------------------------
    ax = axes[0]
    names = list(zs)
    for i, n in enumerate(names):
        ours, paper = zs[n]
        ax.bar(i, ours, 0.56, color=C_CLIP, zorder=3)
        ax.hlines(paper, i - 0.33, i + 0.33, color=INK, lw=2.6, ls=(0, (3.5, 2)), zorder=5)
        ax.text(i, ours + 3.0, vn(ours), ha="center", va="bottom", fontsize=13, color=C_CLIP,
                weight="bold")
    ax.set_xticks(range(len(names)), [n.replace(" ", "\n") for n in names], fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Top-1 zero-shot (%)", fontsize=12, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.9); ax.set_axisbelow(True)
    dep(ax)
    ax.set_title("1 · Không thấy ảnh huấn luyện nào\ncủa tập đó, vẫn phân loại đúng",
                 fontsize=13, color=INK, weight="bold", loc="left", pad=14)

    # --- Ô 2: cách viết câu hỏi ----------------------------------------------------
    ax = axes[1]
    for i, (lab, v) in enumerate(prompt):
        ax.bar(i, v, 0.56, color=C_CLIP if i == len(prompt) - 1 else C_RANDOM, zorder=3)
        cuoi = i == len(prompt) - 1
        ax.text(i, v + 0.42, vn(v), ha="center", va="bottom", fontsize=13,
                color=C_CLIP if cuoi else INK2, weight="bold" if cuoi else "normal")
    ax.hlines(63.2, len(prompt) - 1 - 0.33, len(prompt) - 1 + 0.33, color=INK, lw=2.6,
              ls=(0, (3.5, 2)), zorder=5)
    ax.set_xticks(range(len(prompt)), [l for l, _ in prompt], fontsize=11)
    ax.set_xlabel("Cả chặng: +4,4 điểm  ·  paper: \"gần 5%\"", fontsize=12, color=INK2, labelpad=8)
    ax.set_ylim(56.2, 65.8)
    ax.set_ylabel("Top-1, ImageNet val 50.000 ảnh (%)", fontsize=12, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.9); ax.set_axisbelow(True)
    dep(ax)
    ax.set_title("2 · Chỉ đổi cách viết câu hỏi,\nkhông huấn luyện gì thêm",
                 fontsize=13, color=INK, weight="bold", loc="left", pad=14)

    # --- Ô 3: do ben truoc dich chuyen phan phoi -----------------------------------
    ax = axes[2]
    w = 0.34
    for i, (lab, ours, paper_clip, sup) in enumerate(rb):
        ax.bar(i - w / 2, ours, w, color=C_CLIP, zorder=3)
        ax.bar(i + w / 2, sup, w, color=C_RANDOM, zorder=3)
        ax.hlines(paper_clip, i - w / 2 - 0.19, i - w / 2 + 0.19, color=INK, lw=2.6,
                  ls=(0, (3.5, 2)), zorder=5)
        ax.text(i - w / 2, ours + 1.4, vn(ours), ha="center", va="bottom", fontsize=12,
                color=C_CLIP, weight="bold")
        ax.text(i + w / 2, sup + 1.4, vn(sup), ha="center", va="bottom", fontsize=11.5, color=INK2)
    ax.set_xticks(range(len(rb)), [l for l, _, _, _ in rb], fontsize=11)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Top-1 (%)", fontsize=12, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.9); ax.set_axisbelow(True)
    dep(ax)
    ax.set_title("3 · Đổi phân phối ảnh: zero-shot giữ được,\ncó giám sát thì sụp",
                 fontsize=13, color=INK, weight="bold", loc="left", pad=14)

    handles = [Patch(facecolor=C_CLIP, label="nhóm đo lại (trọng số chính thức)"),
               Line2D([], [], color=INK, lw=2.6, ls=(0, (3.5, 2)),
                      label="con số paper báo, cùng mô hình"),
               Patch(facecolor=C_RANDOM, label="mốc để so (ô 2: chưa gộp câu · ô 3: ResNet-101 có giám sát)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.085, 0.845), ncol=3,
               fontsize=11.5, frameon=False, columnspacing=1.4, handletextpad=0.6)

    fig.text(0.085, 0.945, "Ba điều paper CLIP nói là làm được — nhóm đo lại và ra đúng",
             fontsize=17, color=INK, weight="bold")
    fig.text(0.085, 0.895, "Ô 1–2: ViT-B/32 ([C] Table 11, Sec. 3.1.4).  Ô 3: ViT-L/14@336px "
             "([C] Sec. 3.3, Table 16) — cột xám là mô hình có giám sát để so.",
             fontsize=12, color=INK2)
    fig.text(0.085, 0.045, "Cột cam là số nhóm tự đo; vạch đứt đen là số paper báo. Vạch nằm đúng đầu cột nghĩa là tái lập đúng.",
             fontsize=11.5, color=MUTED)
    save(fig, "fig35_tai_lap_so_paper")


def fig36_mnist_bien_the():
    """Slide 7: mười cách đo MNIST trên ViT-L/14@336px, không cái nào chạm con số 88,3 của paper."""
    rows = [r for r in jl(os.path.join(CL, "results", "mnist_diag.jsonl"))
            if "large-patch14-336" in r["model"]]
    if not rows:
        print("  (bo hinh MNIST: chua co ket qua)"); return
    ten = {
        "hiện tại": "Cách của nhóm",
        "openai": "Tiền xử lý OpenAI (clip.load)",
        "hf_processor": "CLIPImageProcessor của Hugging Face",
        "tensor_no_aa": "Không khử răng cưa",
        "fp16": "Độ chính xác fp16",
        "bilinear": "Phóng ảnh bilinear",
        "invert": "Đảo màu",
        "nearest": "Phóng ảnh nearest",
        "words": "Tên lớp viết bằng chữ",
        "prompts80": "Thay bằng 80 mẫu câu ImageNet",
    }
    d = [(ten.get(r["variant"], r["variant"]), r["top1"]) for r in rows if r["variant"] in ten]
    d.sort(key=lambda t: t[1])
    labels = [x[0] for x in d] + ["OpenCLIP — bảng độc lập, cùng trọng số"]
    vals = [x[1] for x in d] + [79.2]
    PAPER = 88.3

    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.37, right=0.965, top=0.80, bottom=0.185)
    y = np.arange(len(vals))
    C_BAR, C_OPENCLIP = "#86b6ef", "#1c5cab"      # cùng tông xanh dương, nhạt/đậm
    colors = [C_BAR] * len(d) + [C_OPENCLIP]
    ax.barh(y, vals, color=colors, height=0.68, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, vn(v, 2), va="center", ha="left", fontsize=12.5,
                color=INK, weight="bold" if i == len(vals) - 1 else "normal")
    ax.axvline(PAPER, color=BAD, lw=2.6, ls=(0, (4, 2.5)), zorder=5)
    ax.text(PAPER - 1.6, len(vals) - 0.3, "paper: 88,3", color=BAD, fontsize=13.5,
            weight="bold", ha="right", va="center")
    ax.set_yticks(y, labels, fontsize=12.5)
    ax.set_xlim(0, 96)
    ax.set_xlabel("Top-1 MNIST (%) — ViT-L/14@336px, 10.000 ảnh", fontsize=12.5, color=INK2, labelpad=9)
    ax.grid(axis="x", color=GRID, lw=0.9); ax.grid(axis="y", visible=False); ax.set_axisbelow(True)

    fig.text(0.037, 0.945, "Không cách đo nào tới con số của paper",
             fontsize=19, color=INK, weight="bold")
    fig.text(0.037, 0.895, "Nhóm đo 79,13–79,34 ở mọi cách tiền xử lý và mọi độ chính xác số học; "
             "đổi cách phóng ảnh hay bộ mẫu câu chỉ làm tụt thêm.",
             fontsize=12.5, color=INK2)
    fig.text(0.037, 0.035, "Cột xanh đậm trên cùng là bảng đo độc lập của OpenCLIP trên cùng trọng số — cũng 79,2. "
             "Khoảng cách tới vạch đỏ là chỗ không tái lập được.",
             fontsize=11.5, color=MUTED)
    save(fig, "fig36_mnist_bien_the")


def fig37_matran_2x2():
    """Slide 10: thiết kế 2×2 kiến trúc × công thức, RSNA linear probe 1% nhãn."""
    rows = jl(os.path.join(CR, "results", "iu_exp_rsna1.jsonl"))
    if not rows:
        print("  (bo hinh 2x2: chua co ket qua)"); return
    acc = {}
    for r in rows:
        base = os.path.basename(os.path.dirname(r["checkpoint"].replace("\\", "/")))
        acc.setdefault(base, []).append(r["test"])

    def ms(k):
        v = acc.get(k, [])
        if not v:
            return None, None
        m = sum(v) / len(v)
        return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

    cells = [[("convirt_scratch", 0, 0), ("clip_scratch", 0, 1)],
             [("clip_arch_convirt", 1, 0), ("clip_arch", 1, 1)]]
    RANDOM = 50.0

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.215, 0.13, 0.42, 0.61])
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.axis("off")
    cmap = plt.get_cmap("RdYlGn")
    for row in cells:
        for key, i, j in row:
            m, sd = ms(key)
            if m is None:
                continue
            t = (m - 45.0) / 20.0                      # 45 → 65 điểm
            fc = cmap(max(0.0, min(1.0, t)))
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=fc, ec=SURFACE, lw=6, zorder=2))
            ax.text(j + 0.5, 1 - i + 0.60, vn(m, 1), ha="center", va="center",
                    fontsize=34, weight="bold", color=INK, zorder=3)
            ax.text(j + 0.5, 1 - i + 0.34, "± " + vn(sd, 1), ha="center", va="center",
                    fontsize=15, color=INK2, zorder=3)
    ax.text(0.5, 2.09, "công thức ConVIRT", ha="center", fontsize=15, color=INK, weight="bold")
    ax.text(1.5, 2.09, "công thức CLIP", ha="center", fontsize=15, color=INK, weight="bold")
    ax.text(-0.06, 1.5, "backbone\nConVIRT", ha="right", va="center", fontsize=15, color=INK, weight="bold")
    ax.text(-0.06, 0.5, "backbone\nCLIP", ha="right", va="center", fontsize=15, color=INK, weight="bold")
    ax.annotate("", xy=(1.95, -0.12), xytext=(0.05, -0.12), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))
    ax.text(1.0, -0.30, "đổi công thức huấn luyện", ha="center", va="top",
            fontsize=12.5, color=INK2, clip_on=False)
    ax.annotate("", xy=(-0.42, 0.05), xytext=(-0.42, 1.95), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))
    ax.text(-0.50, 1.0, "đổi kiến trúc", ha="center", va="center", rotation=90,
            fontsize=12.5, color=INK2, clip_on=False)

    # cột bên phải: ô đối chứng nạp trọng số OpenAI + mức ngẫu nhiên
    m0, sd0 = ms("clip_arch_init")
    ax2 = fig.add_axes([0.695, 0.11, 0.27, 0.63])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 2); ax2.axis("off")
    if m0 is not None:
        ax2.add_patch(plt.Rectangle((0, 0.62), 1, 0.78, fc=cmap(max(0.0, (m0 - 45.0) / 20.0)),
                                    ec=SURFACE, lw=6, zorder=2))
        ax2.text(0.5, 1.16, vn(m0, 1), ha="center", va="center", fontsize=34, weight="bold", color=INK, zorder=3)
        ax2.text(0.5, 0.90, "± " + vn(sd0, 1), ha="center", va="center", fontsize=15, color=INK2, zorder=3)
        ax2.text(0.5, 1.52, "+ trọng số OpenAI", ha="center", fontsize=15, color=INK, weight="bold")
        ax2.text(0.5, 0.45, "thấp nhất bảng\nzero-shot 34,7 — dưới ngẫu nhiên",
                 ha="center", va="top", fontsize=12.5, color=BAD, linespacing=1.4)

    fig.text(0.085, 0.945, "Lỗi nằm ở công thức huấn luyện, không ở kiến trúc",
             fontsize=19, color=INK, weight="bold")
    fig.text(0.085, 0.895, "RSNA linear probe 1% nhãn (AUC), huấn luyện từ đầu trên 3.426 cặp IU X-ray, "
             "5 seed probe — mức đoán ngẫu nhiên là " + vn(RANDOM, 0) + ".",
             fontsize=12.5, color=INK2)
    fig.text(0.085, 0.845, "Đổi kiến trúc (cột trái): −1,5 điểm, nhỏ hơn độ lệch chuẩn.   "
             "Đổi công thức (hàng dưới): −10,3 điểm, về sát mức ngẫu nhiên.",
             fontsize=12.5, color=INK2)
    save(fig, "fig37_matran_2x2")


def fig38_vi_sao_cai_tien():
    """Slide 11: hai hạn chế lộ ra khi tái lập — CLIP gốc đọc X-quang ngược, mà tinh chỉnh thẳng thì quên ảnh thường.

    Số chép tay từ `convirt_repro/results/wiseft_seeds_clipft_b16.md`
    (alpha = 0 là CLIP B/16 gốc, alpha = 1 là bản tinh chỉnh thường `clipft_b16`, 3 seed).
    """
    GOC_RSNA, GOC_CHEX = 40.3, 42.8
    FT_RSNA = 80.3
    GOC_THUONG, FT_THUONG = 84.9, 24.0        # trung bình 4 tập ảnh thường
    RANDOM = 50.0

    fig = plt.figure(figsize=(W, H))

    # --- trái: CLIP gốc trên X-quang, dưới mức ngẫu nhiên ---
    ax1 = fig.add_axes([0.065, 0.185, 0.33, 0.545])
    bars = [("Zero-shot\nRSNA", GOC_RSNA), ("Zero-shot\nCheXpert", GOC_CHEX)]
    x = np.arange(len(bars))
    ax1.bar(x, [b[1] for b in bars], width=0.52, color=C_CLIP, zorder=3)
    for i, (_, v) in enumerate(bars):
        ax1.text(i, v - 2.5, vn(v, 1), ha="center", va="top", fontsize=20,
                 weight="bold", color="white")
    ax1.axhline(RANDOM, color=BAD, lw=2.4, ls=(0, (4, 2.5)), zorder=5)
    ax1.text(-0.32, RANDOM + 4.0, "đoán ngẫu nhiên 50", color=BAD, fontsize=12.5,
             weight="bold", va="bottom", ha="left")
    ax1.set_xticks(x, [b[0] for b in bars], fontsize=13)
    ax1.set_ylim(0, 100); ax1.set_ylabel("AUC (%)", fontsize=12, color=INK2)
    ax1.grid(axis="y", color=GRID, lw=0.9); ax1.set_axisbelow(True)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title("1 · CLIP gốc xếp hạng ngược trên X-quang",
                  fontsize=14.5, color=INK, weight="bold", pad=14, loc="left")

    # --- phải: tinh chỉnh thẳng thì được X-quang, mất ảnh thường ---
    ax2 = fig.add_axes([0.50, 0.185, 0.455, 0.545])
    groups = [("Zero-shot X-quang\n(RSNA)", GOC_RSNA, FT_RSNA, True),
              ("Trung bình 4 tập\nảnh thường", GOC_THUONG, FT_THUONG, False)]
    xg = np.arange(len(groups)); wbar = 0.3
    for i, (_, before, after, lentot) in enumerate(groups):
        xb, xa = i - wbar / 2 - 0.02, i + wbar / 2 + 0.02
        mau = C_CONVIRT if lentot else BAD
        ax2.bar(xb, before, width=wbar, color=C_RANDOM, zorder=3)
        ax2.bar(xa, after, width=wbar, color=mau, zorder=3)
        # vach moc ngang o muc truoc tinh chinh, de doc duoc khoang chenh ma khong can mui ten
        ax2.plot([xb, xa + wbar / 2], [before, before], color=MUTED, lw=1.2, ls=(0, (3, 3)), zorder=4)
        for xx, v, nh in ((xb, before, "CLIP\ngốc"), (xa, after, "sau khi\ntinh chỉnh")):
            ax2.text(xx, v + 1.8, vn(v, 1), ha="center", va="bottom",
                     fontsize=17, weight="bold", color=INK)
            ax2.text(xx, 2.5, nh, ha="center", va="bottom", fontsize=10.5,
                     color="white", weight="bold", zorder=6, linespacing=1.3)
    ax2.set_xticks(xg, [g[0] for g in groups], fontsize=13)
    ax2.set_ylim(0, 108); ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="y", color=GRID, lw=0.9); ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("2 · Tinh chỉnh thẳng: được X-quang, mất ảnh thường",
                  fontsize=14.5, color=INK, weight="bold", pad=14, loc="left")

    fig.text(0.065, 0.945, "Hai hạn chế lộ ra khi tái lập — và chúng kéo ngược nhau",
             fontsize=19, color=INK, weight="bold")
    fig.text(0.065, 0.885, "Đây là chỗ nhóm tự đặt câu hỏi 3: có hệ nào được cả hai trong "
             "MỘT mô hình không?", fontsize=13, color=INK2)
    fig.text(0.065, 0.055, "Khoảng cách tới vạch đỏ = thua mức đoán ngẫu nhiên. CLIP ViT-B/16 trọng số OpenAI; tinh chỉnh thường: 12 epoch, 3 seed.",
             fontsize=11.5, color=MUTED)
    fig.text(0.065, 0.022, "Ảnh thường = trung bình zero-shot ImageNetV2, CIFAR-10, STL-10, Oxford Pets.",
             fontsize=11.5, color=MUTED)
    save(fig, "fig38_vi_sao_cai_tien")


def fig39_pipeline_clip():
    """Slide 8: thuật toán CLIP chạy thế nào, và bốn công tắc của mức 3 nằm ở đâu.

    Sơ đồ, không có số đo. Bốn công tắc lấy từ mục 2 của báo cáo (phép chiếu, τ, λ, khởi tạo + tăng cường)."""
    fig, ax = canvas((0.04, 0.94))
    CHIP = "#fdeee7"

    def congtac(x, y, num):
        ax.add_patch(plt.Circle((x, y), 0.016, fc=C_CLIP, ec="white", lw=1.6, zorder=6))
        ax.text(x, y - 0.0015, num, ha="center", va="center", fontsize=11.5, color="white",
                weight="bold", zorder=7)

    # ---------- A. huan luyen ----------
    ax.text(0.02, 0.895, "A · Huấn luyện: ghép đúng ảnh với câu của nó trong cùng batch",
            fontsize=15.5, weight="bold", color=INK2)
    box(ax, 0.02, 0.730, 0.145, 0.095, "N ảnh\ntrong một batch", size=12.5)
    box(ax, 0.195, 0.715, 0.165, 0.125, "Encoder ảnh\nResNet50 / ViT", size=13,
        fc=CHIP, ec=C_CLIP, lw=2.0, weight="bold")
    box(ax, 0.390, 0.730, 0.135, 0.095, "Chiếu tuyến tính\n+ chuẩn hoá L2", size=12.5)
    box(ax, 0.02, 0.555, 0.145, 0.095, "N câu\n(báo cáo / chú thích)", size=12.5)
    box(ax, 0.195, 0.540, 0.165, 0.125, "Encoder văn bản\nTransformer", size=13,
        fc=CHIP, ec=C_CLIP, lw=2.0, weight="bold")
    box(ax, 0.390, 0.555, 0.135, 0.095, "Chiếu tuyến tính\n+ chuẩn hoá L2", size=12.5)
    box(ax, 0.560, 0.565, 0.165, 0.260, "Ma trận N×N\n\ns = cos(ảnh, câu) · 1/τ\n\n"
        "đường chéo = cặp đúng", size=12.5, fc=CHIP, ec=C_CLIP, lw=2.0)
    box(ax, 0.760, 0.630, 0.220, 0.165,
        "Loss hai chiều\nλ · CE theo hàng\n+ (1 − λ) · CE theo cột", size=13, weight="bold")

    arrow(ax, 0.167, 0.777, 0.193, 0.777)
    arrow(ax, 0.362, 0.777, 0.388, 0.777)
    arrow(ax, 0.167, 0.602, 0.193, 0.602)
    arrow(ax, 0.362, 0.602, 0.388, 0.602)
    arrow(ax, 0.527, 0.777, 0.558, 0.740, color=C_CLIP)
    arrow(ax, 0.527, 0.602, 0.558, 0.650, color=C_CLIP)
    arrow(ax, 0.727, 0.695, 0.758, 0.712)

    congtac(0.390, 0.825, "①"); congtac(0.390, 0.650, "①")
    congtac(0.560, 0.825, "②")
    congtac(0.760, 0.795, "③")
    congtac(0.195, 0.840, "④")

    ax.plot([0.02, 0.98], [0.505, 0.505], color=GRID, lw=1.4, ls=(0, (6, 4)))

    # ---------- B. cham zero-shot ----------
    ax.text(0.02, 0.455, "B · Chấm zero-shot: không huấn luyện lại, chỉ đổi bộ câu",
            fontsize=15.5, weight="bold", color=INK2)
    box(ax, 0.02, 0.315, 0.185, 0.110, "K tên lớp → mẫu câu\n“ảnh X-quang có viêm phổi”", size=12)
    box(ax, 0.235, 0.320, 0.150, 0.100, "Encoder văn bản\n(đã học xong)", size=12.5)
    box(ax, 0.415, 0.320, 0.115, 0.100, "K vector câu", size=12.5)
    box(ax, 0.02, 0.170, 0.185, 0.100, "1 ảnh cần đoán", size=12.5)
    box(ax, 0.235, 0.170, 0.150, 0.100, "Encoder ảnh\n(đã học xong)", size=12.5)
    box(ax, 0.415, 0.170, 0.115, 0.100, "1 vector ảnh", size=12.5)
    box(ax, 0.560, 0.200, 0.165, 0.200, "So cosine\n1 ảnh × K câu\n\n→ K điểm", size=12.5,
        fc=CHIP, ec=C_CLIP, lw=2.0)
    box(ax, 0.760, 0.235, 0.220, 0.130, "Lớp có điểm cao nhất\n= nhãn dự đoán", size=13, weight="bold")

    arrow(ax, 0.207, 0.370, 0.233, 0.370)
    arrow(ax, 0.387, 0.370, 0.413, 0.370)
    arrow(ax, 0.207, 0.220, 0.233, 0.220)
    arrow(ax, 0.387, 0.220, 0.413, 0.220)
    arrow(ax, 0.532, 0.370, 0.558, 0.355, color=C_CLIP)
    arrow(ax, 0.532, 0.220, 0.558, 0.250, color=C_CLIP)
    arrow(ax, 0.727, 0.300, 0.758, 0.300)

    # ---------- bon cong tac cua muc 3 ----------
    ct = [("①", "Phép chiếu", "phi tuyến → tuyến tính"),
          ("②", "Nhiệt độ τ", "0,1 cố định → học được"),
          ("③", "Trọng số λ", "0,75 → 0,5\n(hai chiều ngang nhau)"),
          ("④", "Khởi tạo + tăng cường", "có sẵn, nhiều phép\n→ từ đầu, chỉ cắt vuông")]
    for i, (num, ten, mota) in enumerate(ct):
        x = 0.02 + i * 0.245
        congtac(x + 0.012, 0.112, num)
        ax.text(x + 0.032, 0.118, ten, fontsize=12, color=INK, weight="bold", va="center")
        ax.text(x + 0.032, 0.092, mota, fontsize=11, color=INK2, va="top")
    save(fig, "fig39_pipeline_clip")


def fig40_bon_lop_kiem_chung():
    """Slide 4: bốn lớp kiểm chứng của khâu đánh giá, và lỗi mà từng lớp bắt được.

    Sơ đồ, không có số đo mới — nội dung lấy từ mục 2.4 của báo cáo. Viền đỏ = lớp bắt được
    lỗi thuộc loại hỏng âm thầm (không ném lỗi, chỉ làm con số sai đi)."""
    fig, ax = canvas((0.03, 0.93))
    ĐO = "#fdecea"

    ax.text(0.02, 0.875, "Lớp kiểm chứng", fontsize=16, weight="bold", color=INK2)
    ax.text(0.375, 0.875, "Bắt được gì", fontsize=16, weight="bold", color=INK2)

    lop = [
        ("①", "So embedding\nvới thư viện",
         "Ảnh tự tính theo công thức (1) trùng `get_image_features`, lệch < 10⁻⁵\n"
         "→ đặc trưng dùng cho linear probe đúng là f_v(x)", False),
        ("②", "Kiểm đúng trường\nthư viện trả về",
         "`transformers` 5.x: `get_text_features` trả về một đối tượng, không phải tensor.\n"
         "Trường đúng là `pooler_output` — lấy nhầm trường thì zero-shot sai mà không báo lỗi", True),
        ("③", "Ghép nhãn theo tên,\nkhông theo vị trí",
         "Ba chỗ lệch: Oxford Pets xếp theo chữ cái (ghép theo vị trí chỉ đúng 4/37 lớp)\n"
         "· Food-101 lệch 2 vị trí · bản CIFAR-100 ghi `crab` thành `cra`", True),
        ("④", "Chạy thử tập con\ntrước khi chạy hết",
         "512 ảnh CIFAR-10 → 92,6 (bài báo 91,3) · 2.048 ảnh ImageNet, 1 mẫu câu → 61,7.\n"
         "Nếu nhãn lệch, con số sẽ chỉ quanh 0,1 — thấy ngay trước khi chạy 50.000 ảnh", False),
    ]
    for i, (num, ten, bat, am_tham) in enumerate(lop):
        y = 0.705 - i * 0.165
        h = 0.125
        box(ax, 0.02, y, 0.295, h, "", fc="#fdeee7", ec=C_CLIP, lw=2.0)
        ax.add_patch(plt.Circle((0.049, y + h / 2), 0.0165, fc=C_CLIP, ec="white", lw=1.6, zorder=6))
        ax.text(0.049, y + h / 2 - 0.002, num, ha="center", va="center", fontsize=12.5,
                color="white", weight="bold", zorder=7)
        ax.text(0.078, y + h / 2, ten, ha="left", va="center", fontsize=13.5, color=INK,
                weight="bold", linespacing=1.35)
        arrow(ax, 0.318, y + h / 2, 0.352, y + h / 2)
        box(ax, 0.355, y, 0.625, h, bat, size=12.5,
            fc=ĐO if am_tham else BOX, ec=BAD if am_tham else BOX_EDGE, lw=2.0 if am_tham else 1.5)
        if am_tham:
            ax.text(0.967, y + h - 0.020, "hỏng âm thầm", ha="right", va="center", fontsize=11,
                    color=BAD, weight="bold")

    box(ax, 0.02, 0.045, 0.96, 0.115,
        "Một lỗi của chính nhóm, cũng loại hỏng âm thầm: lượt chạy đầu nạp tên `RN50` trần nên nhánh văn bản dùng\n"
        "GELU chuẩn, trong khi trọng số OpenAI huấn luyện với QuickGELU. Chạy lại đúng cấu hình: đổi 8,4 điểm,\n"
        "số ô khớp bài báo từ 16/30 lên 22/30.",
        size=12.5, fc=ĐO, ec=BAD, lw=2.0)
    save(fig, "fig40_bon_lop_kiem_chung")


def main():
    zs = jl(os.path.join(CL, "results", "level1_zeroshot.jsonl"))
    print("Vẽ hình vào", HERE)
    fig1(); fig2()
    fig4(); fig5(); fig6(); fig7(zs); fig8(); fig9();
    fig4(clip=False); fig5(clip=False); fig6(clip=False); fig9(clip=False)   # bản chỉ ConVIRT
    fig10(); fig11(); fig12(zs); fig13(zs); fig14(); fig15(); fig16(); fig17(); fig18(); fig19(); fig19_kiem_chung(); fig20_pipeline()
    fig21_forest(); fig29_so_voi_ab(); fig30_ab_so_mac_dinh(); fig22_cai_tien_ab(); fig23_tuong_phan(); fig24_chuyen_giao(); fig25_du_lieu_iu(); fig26_cau_lap_iu(); fig27_du_lieu(); fig28_mau_du_lieu()
    fig40_bon_lop_kiem_chung()
    fig1_clip(); fig23_tuong_phan_clip(); fig31_danh_doi_clip(); fig32_he_chon_so_clip_goc()   # bản chỉ CLIP
    fig33_pipeline_he_chon(); fig34_vi_sao_tung_thanh_phan(); fig35_tai_lap_so_paper()
    fig36_mnist_bien_the(); fig37_matran_2x2(); fig38_vi_sao_cai_tien()
    fig39_pipeline_clip()   # hinh cho bo slide trinh bay


if __name__ == "__main__":
    main()
