"""Method figures for the BRSET referable-DR study.

    python -m brset_fusion.diagrams --out figures/diagrams

Writes fig_architecture, fig_encoder_block, fig_methodology and preproc_examples as pdf, svg and png (600 dpi), drawn
at print size (17.5 cm double column; the encoder block 8.5 cm single column) with no text under 6 pt (checked on
every run). Every fundus image is a drawn schematic: no BRSET image is read."""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(".")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42})

C = {"grey": "#d9d9d9", "green": "#cdebc0", "yellow": "#fde9a9", "pink": "#f8d0c8", "blue": "#cfe2f3",
     "lilac": "#dcd3f0", "frozen": "#d6e4f0", "train": "#fcd5b5", "ink": "#222222", "muted": "#666666",
     "accent": "#c0392b", "teal": "#1f7a8c"}


def fundus(size=600, seed=3, flip=False) -> np.ndarray:
    """A drawn, schematic fundus photograph (not a patient image)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    r = np.hypot(xx - c, yy - c) / (0.47 * size)
    img = np.zeros((size, size, 3))
    base = np.array([0.86, 0.36, 0.12])
    shade = np.clip(1.05 - 0.45 * r ** 2, 0, 1)[..., None]
    img[:] = base * shade
    od = np.array([0.66, 0.5]) * size  # optic disc (x, y)
    d_od = np.hypot(xx - od[0], yy - od[1]) / (0.085 * size)
    img += np.clip(1 - d_od, 0, 1)[..., None] ** 1.5 * np.array([0.15, 0.55, 0.55])
    mac = np.array([0.4, 0.52]) * size
    d_mac = np.hypot(xx - mac[0], yy - mac[1]) / (0.11 * size)
    img *= 1 - 0.35 * np.clip(1 - d_mac, 0, 1)[..., None]
    img = np.clip(img, 0, 1)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    dr = ImageDraw.Draw(pil)
    for k in range(9):  # vessels: arcs leaving the optic disc
        ang = np.deg2rad(rng.uniform(100, 260) if k % 2 else rng.uniform(-80, 80)) + (np.pi if k > 6 else 0)
        pts, p, a = [], od.copy(), ang
        for _ in range(60):
            pts.append(tuple(p))
            a += rng.normal(0, 0.06)
            p = p + 6 * np.array([np.cos(a), np.sin(a)])
        dr.line(pts, fill=(120, 20, 15), width=int(rng.integers(3, 7)))
    for _ in range(14):  # haemorrhages and exudates, as in referable DR
        x, y = rng.uniform(0.25, 0.75, 2) * size
        rr = rng.uniform(3, 8)
        col = (110, 10, 10) if rng.random() < 0.6 else (250, 225, 120)
        dr.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col)
    pil = pil.filter(ImageFilter.GaussianBlur(1.6))
    a = np.asarray(pil) / 255
    a = a * (r <= 1)[..., None]  # black outside the retina
    return a[:, ::-1] if flip else a


def box(ax, x, y, w, h, text, fc, ec=C["ink"], fs=7, bold=False, ls="-", lw=0.8, r=0.08, color=C["ink"]):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", linespacing=1.2)


def arrow(ax, p, q, color=C["ink"], lw=0.8, head=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def canvas(width_in, xlim, ylim, height_in=None):
    """A figure drawn at its print width. Without height_in, 1 data unit has the same physical length on both axes
    (needed wherever an image or circle is drawn)."""
    h = height_in or width_in * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    fig = plt.figure(figsize=(width_in, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def check_layout(fig, name, min_pt=6.0):
    """Fails on text under min_pt at print size, text outside the figure, or two text boxes that overlap."""
    fig.canvas.draw()
    rend, page = fig.canvas.get_renderer(), fig.bbox
    texts = [t for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    small = sorted({t.get_text()[:30] for t in texts if t.get_fontsize() < min_pt})
    boxes = [(t, t.get_window_extent(rend)) for t in texts]
    out = [t.get_text()[:30] for t, b in boxes if b.x0 < page.x0 - 1 or b.x1 > page.x1 + 1 or b.y0 < page.y0 - 1
           or b.y1 > page.y1 + 1]
    clash = [(a.get_text()[:25], b.get_text()[:25]) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:]
             if ba.overlaps(bb) and min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 2 and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 2]
    if small or out or clash:
        raise SystemExit(f"{name}: layout check failed\n  under {min_pt} pt: {small}\n  outside: {out}\n  overlap: {clash}")


def save(fig, name):
    check_layout(fig, name)
    for ext in ("pdf", "svg", "png"):
        dst = OUT / f"{name}.{ext}"
        tmp = dst.with_name(f".{dst.name}.tmp")  # written whole, then swapped in
        fig.savefig(tmp, format=ext, dpi=600 if ext == "png" else None, facecolor="white")
        try:
            os.replace(tmp, dst)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"{dst} is open in another program (an image viewer, Acrobat, OneDrive sync). "
                             "Close it and run the command again.")
    plt.close(fig)


def architecture():
    """Double-column width (17.5 cm)."""
    fig, ax = canvas(6.89, (0, 17.2), (0, 10))
    img = fundus()
    n = img.shape[0]

    # input photo with a schematic patch grid (the real grid is 28 x 28)
    x0, x1, y0, y1 = 0.15, 2.95, 0.75, 3.55
    ax.imshow(img, zorder=3, extent=(x0, x1, y0, y1))
    for t in np.linspace(x0, x1, 5)[1:-1]:
        ax.plot([t, t], [y0, y1], color="white", lw=0.6, zorder=4)
    for t in np.linspace(y0, y1, 5)[1:-1]:
        ax.plot([x0, x1], [t, t], color="white", lw=0.6, zorder=4)
    ax.text(1.55, 0.6, "Fundus photo, 392 × 392 px\n(drawn schematic)", ha="center", va="top", fontsize=6,
            color=C["muted"])
    ax.text(1.55, 4.15, "Patch + position\nembedding", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.text(1.55, 4.9, "0 = [CLS] token, learned in\npre-training (frozen here)", ha="center", va="bottom",
            fontsize=6, color=C["muted"])

    # nine of the patches, flattened
    xs = np.linspace(4.5, 12.6, 9)
    step = n // 4
    for x, (i, j) in zip(xs, [(i, j) for i in range(4) for j in range(4)][3:12]):
        ax.imshow(img[i * step:(i + 1) * step, j * step:(j + 1) * step], zorder=3,
                  extent=(x - 0.36, x + 0.36, 0.55, 1.27))
        arrow(ax, (x, 1.3), (x, 1.75), head=5)
    ax.text(13.25, 0.91, "… 784 patches\n(28 × 28 of 14 px)", ha="left", va="center", fontsize=6.5, color=C["muted"])
    box(ax, 4.0, 1.75, 9.1, 0.55, "Linear projection of flattened patches", C["green"], ec="none")

    # tokens: [position | patch]; token 0 is [CLS]
    for x, lab in [(3.55, "0")] + [(x, str(k + 1)) for k, x in enumerate(xs)]:
        if lab != "0":
            arrow(ax, (x, 2.3), (x, 2.65), head=5)
        ax.add_patch(FancyBboxPatch((x - 0.27, 2.7), 0.24, 0.62, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=C["pink"], ec=C["ink"], lw=0.5))
        ax.add_patch(FancyBboxPatch((x + 0.03, 2.7), 0.24, 0.62, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="#f6c26b" if lab == "0" else C["yellow"], ec=C["ink"], lw=0.5))
        ax.text(x - 0.15, 3.01, lab, ha="center", va="center", fontsize=6)
        arrow(ax, (x, 3.35), (x, 3.85), head=5)

    box(ax, 3.1, 3.85, 10.0, 1.15, "Transformer encoder ×12 (DINOv2-B, ViT-B/14, 86 M parameters)\n"
        "FROZEN: weights not updated; run once per image", C["frozen"], ec="#4a6fa5", fs=7, lw=1.1)

    # CLS embedding -> logistic regression -> image probability
    arrow(ax, (3.55, 5.0), (3.55, 5.75))
    for k in range(12):
        ax.add_patch(Rectangle((2.3 + k * 0.21, 5.75), 0.21, 0.42, fc=plt.cm.RdBu(0.15 + 0.07 * ((k * 37) % 11)),
                               ec="white", lw=0.4))
    ax.text(3.55, 6.3, "[CLS] embedding (768-d)", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.text(3.55, 6.68, "cached once per image", ha="center", va="bottom", fontsize=6, color=C["muted"])
    arrow(ax, (4.9, 5.96), (5.6, 5.96))
    box(ax, 5.6, 5.35, 3.8, 1.25, "Logistic regression\nTRAINED: C and class weight\ntuned in inner CV", C["train"],
        ec="#b9770e", lw=1.1, fs=7)
    arrow(ax, (9.4, 5.96), (9.8, 5.96))
    box(ax, 9.8, 5.45, 3.5, 1.05, "p(referable DR | image)\nICDR ≥ 2", "white", fs=7)

    # patient-level fusion (F1)
    ax.add_patch(Rectangle((9.5, 6.95), 4.4, 2.95, fc="#fbfbfb", ec=C["muted"], lw=0.6, ls="--"))
    ax.text(11.7, 9.62, "Patient fusion: F1 = mean", ha="center", va="center", fontsize=7, fontweight="bold")
    ax.text(11.7, 9.2, "all of a patient's images (2 shown);\neyes schematic, scores illustrative", ha="center",
            va="center", fontsize=6, color=C["muted"])
    for x, side, p, flip in ((9.95, "Right eye", "0.82", False), (11.35, "Left eye", "0.64", True)):
        ax.imshow(fundus(seed=3 if not flip else 8, flip=flip)[::3, ::3], zorder=3, extent=(x, x + 1.05, 7.65, 8.7))
        ax.text(x + 0.52, 7.55, f"{side}\np = {p}", ha="center", va="top", fontsize=6)
    arrow(ax, (11.55, 6.5), (11.55, 6.95), head=5)
    box(ax, 12.7, 7.85, 0.95, 0.65, "mean", C["lilac"], fs=6.5)
    arrow(ax, (12.45, 8.18), (12.7, 8.18), head=5)
    arrow(ax, (13.65, 8.18), (14.25, 8.18))
    box(ax, 14.25, 7.55, 2.8, 1.3, "Patient score 0.73\nrefer if ≥ threshold\n(set on val_b)", "white", fs=6.5)

    # legend; colour is never the only cue (FROZEN / TRAINED are written in the boxes)
    for k, (fc, ec, lab) in enumerate(((C["frozen"], "#4a6fa5", "frozen: not updated"),
                                       (C["train"], "#b9770e", "trained on the\ndevelopment data"))):
        ax.add_patch(Rectangle((13.45, 3.05 - 0.75 * k), 0.35, 0.28, fc=fc, ec=ec, lw=0.6))
        ax.text(13.95, 3.19 - 0.75 * k, lab, va="center", fontsize=6.5)
    save(fig, "fig_architecture")


def encoder_block():
    """Single-column width (8.5 cm): the pre-norm transformer block, simplified (no LayerScale shown)."""
    fig, ax = canvas(3.35, (16.9, 21.3), (0, 10), height_in=4.6)  # unequal axes: no circle patch below
    cx = 19.1
    ax.text(cx, 9.65, "Transformer encoder block", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(cx, 9.2, "×12 in DINOv2-B (pre-norm; simplified)", ha="center", va="center", fontsize=6.5,
            color=C["muted"])
    ax.add_patch(FancyBboxPatch((17.5, 1.75), 3.2, 7.0, boxstyle="round,pad=0,rounding_size=0.3", fc="white",
                                ec=C["ink"], lw=0.8))
    box(ax, 17.65, 0.35, 2.9, 0.75, "Embedded patches", C["pink"], fs=7)
    arrow(ax, (cx, 1.1), (cx, 2.2))
    for y, lab, fc, h in ((2.2, "Norm", C["yellow"], 0.7), (3.25, "Multi-head\nself-attention", C["blue"], 0.85),
                          (5.2, "Norm", C["yellow"], 0.7), (6.25, "MLP", C["green"], 0.7)):
        box(ax, cx - 0.95, y, 1.9, h, lab, fc, fs=7)
    for y in (4.55, 7.85):
        ax.text(cx, y, "+", ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=C["ink"], lw=0.8))
    for p, q in (((cx, 2.9), (cx, 3.25)), ((cx, 4.1), (cx, 4.33)), ((cx, 4.77), (cx, 5.2)), ((cx, 5.9), (cx, 6.25)),
                 ((cx, 6.95), (cx, 7.63)), ((cx, 8.07), (cx, 8.7))):
        arrow(ax, p, q)
    for y0, y1 in ((1.5, 4.55), (4.85, 7.85)):  # residual connections
        ax.plot([cx, 20.35, 20.35], [y0, y0, y1], color=C["ink"], lw=0.8)
        arrow(ax, (20.35, y1), (cx + 0.11, y1))  # the + circle is about 0.1 unit wide here
    save(fig, "fig_encoder_block")


def card(ax, x, y, w, h, num, title, col, ls="-"):
    """One numbered step of the study: white card, coloured border, number badge and title."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=col,
                                lw=1.1, ls=ls))
    ax.text(x + 0.33, y + h - 0.33, num, ha="center", va="center", fontsize=7, fontweight="bold", color="white",
            bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="none"))
    ax.text(x + 0.72, y + h - 0.33, title, ha="left", va="center", fontsize=7.5, fontweight="bold", color=col)


def methodology():
    """Double-column width (17.5 cm): the study as seven numbered steps, data (top row) then modelling."""
    fig, ax = canvas(6.89, (0, 21), (0.55, 14.75))
    blue, green, purple, red, grey = "#2e6da4", "#2e7d4f", "#6c3483", "#b03a2e", "#555555"

    # row 1: data
    top, h1, w1 = 14.6, 5.6, 4.85
    xs = [0.2 + k * (w1 + 0.4) for k in range(4)]
    for k, (num, title) in enumerate((("1", "Data source"), ("2", "Cohorts and target"),
                                      ("3", "Patient-level split"), ("4", "Frozen features"))):
        card(ax, xs[k], top - h1, w1, h1, num, title, blue)
        if k:
            arrow(ax, (xs[k] - 0.4, 11.8), (xs[k], 11.8), lw=1.0)

    x = xs[0]  # 1
    ax.imshow(fundus(300), zorder=3, extent=(x + 0.3, x + 2.0, 11.55, 13.25))
    ax.text(x + 2.25, 12.4, "BRSET v1.0.2\n(PhysioNet)\n16,266 images\n8,524 patients", va="center", fontsize=6.5)
    ax.text(x + 1.15, 11.3, "schematic", ha="center", va="top", fontsize=6, color=C["muted"])
    ax.text(x + w1 / 2, 10.0, "Canon CR and Nikon NF5050\nICDR grade 0–4 per image\n4 image-quality labels",
            ha="center", va="center", fontsize=6)

    x = xs[1]  # 2
    box(ax, x + 0.25, 12.55, w1 - 0.5, 1.05, "Diabetes cohort (primary)\n2,579 images · 1,346 patients", "#eaf2f8",
        ec=blue, fs=6.3)
    box(ax, x + 0.25, 11.3, w1 - 0.5, 1.05, "All patients (comparison with\nother studies) · 16,266 images",
        "#f4f6f7", ec=grey, fs=6.3)
    cw = (w1 - 0.5) / 5
    ax.text(x + 0.25, 10.8, "ICDR grade", va="center", fontsize=6, color=C["muted"])
    for g in range(5):
        ax.add_patch(Rectangle((x + 0.25 + g * cw, 10.0), cw, 0.55, fc="#f0b27a" if g >= 2 else "#e5e8e8",
                               ec="white", lw=1))
        ax.text(x + 0.25 + (g + 0.5) * cw, 10.27, str(g), ha="center", va="center", fontsize=6.5)
    ax.text(x + w1 / 2, 9.5, "referable DR: ICDR ≥ 2", ha="center", va="center", fontsize=6.3,
            fontweight="bold")

    x = xs[2]  # 3
    x0 = x + 0.25
    for lab, frac, fc in (("train 70%", 0.70, "#d4e6f1"), ("val\n15%", 0.15, "#a9cce3"), ("test\n15%", 0.15, "#f5b7b1")):
        w = (w1 - 0.5) * frac  # proportional to the split
        ax.add_patch(Rectangle((x0, 12.35), w, 0.95, fc=fc, ec="white", lw=1.2))
        ax.text(x0 + w / 2, 12.82, lab, ha="center", va="center", fontsize=6.3 if "train" in lab else 6)
        x0 += w
    ax.text(x + w1 / 2, 11.65, "by patient, seed 42: all images\nof a patient in one split", ha="center",
            va="center", fontsize=6)
    ax.text(x + w1 / 2, 10.75, "val = val_a + val_b\n(val_b sets the threshold)", ha="center", va="center",
            fontsize=6, color=C["muted"])
    box(ax, x + 0.25, 9.25, w1 - 0.5, 0.85, "test split locked until the\nfinal models are fixed", "#fdedec", ec=red,
        fs=6, color=red)

    x = xs[3]  # 4
    ax.text(x + w1 / 2, 13.4, "resize to 392 px (DINOv2: centre\ncrop; RETFound-Green: squash)", ha="center",
            va="center", fontsize=6)
    bw = (w1 - 0.5 - 0.2) / 3
    for k, lab in enumerate(("DINOv2-S\n22 M", "RETFound\n-Green\n22 M", "DINOv2-B\n86 M")):
        box(ax, x + 0.25 + k * (bw + 0.1), 11.4, bw, 1.35, lab, C["frozen"], ec="#4a6fa5", fs=6)
    ax.text(x + w1 / 2, 11.1, "pre-trained, all frozen", ha="center", va="center", fontsize=6, color=C["muted"])
    arrow(ax, (x + w1 / 2, 10.85), (x + w1 / 2, 10.45))
    box(ax, x + 0.25, 9.25, w1 - 0.5, 1.2, "one embedding per image\n(384-d or 768-d), fp16,\nextracted once, cached",
        "white", fs=6)

    # row 2: model development on development data only, then the final evaluation
    ax.add_patch(FancyBboxPatch((0.05, 0.7), 14.95, 7.3, boxstyle="round,pad=0,rounding_size=0.15", fc="#f4faf6",
                                ec=green, lw=0.8, ls=(0, (4, 3))))
    ax.text(14.85, 7.65, "Model development on train + val only (5-fold CV grouped by patient)", ha="right",
            va="center", fontsize=6.3, color=green, fontweight="bold")
    xc = xs[3] + w1 / 2  # step 4 -> step 5
    ax.plot([xc, xc, 2.9], [9.0, 8.45, 8.45], color=C["ink"], lw=1.0)
    arrow(ax, (2.9, 8.45), (2.9, 7.3), lw=1.0)

    x, y, w, h = 0.2, 0.9, 5.6, 6.4  # 5
    card(ax, x, y, w, h, "5", "Backbone comparison", green)
    box(ax, x + 0.25, 5.3, w - 0.5, 1.05, "Logistic-regression probe\n(trained; C tuned in inner CV)", C["train"],
        ec="#b9770e", fs=6.3)
    arrow(ax, (x + w / 2, 5.3), (x + w / 2, 4.95))
    ax.text(x + w / 2, 4.7, "CV AUROC, mean of 5 folds", ha="center", va="center", fontsize=6.5, fontweight="bold")
    for i, row in enumerate((("", "Diabetes", "All"), ("DINOv2-S", "0.949", "0.964"),
                             ("RETFound-Green", "0.958", "0.968"), ("DINOv2-B", "0.959", "0.971"))):
        for xx, cell in zip((x + 1.35, x + 3.45, x + 4.75), row):
            ax.text(xx, 4.25 - 0.42 * i, cell, ha="center", va="center", fontsize=6.3,
                    fontweight="bold" if i == 0 else "normal")
    box(ax, x + 0.25, 1.05, w - 0.5, 1.6, "Paired patient bootstrap: RETFound-\nGreen ties DINOv2-B (CI includes 0);\n"
        "the rule picks the lighter. DINOv2-B\nused by study-team decision.", "#fef9e7", ec="#b7950b", fs=6)
    arrow(ax, (5.8, 4.1), (6.2, 4.1), lw=1.0)

    x, w = 6.2, 8.6  # 6
    card(ax, x, y, w, h, "6", "Quality labels and fusion (DINOv2-B)", purple)
    cols = ((x + 0.2, "K1 · quality, per image", ("Q0  embedding only (baseline)", "Q1  + 5 quality flags",
                                                  "Q2  low weight, poor images", "Q3  train on good images")),
            (x + 4.4, "K2 · fusion, per patient", ("F0  max score (baseline)", "F1  mean score",
                                                   "F2  LR, per-eye embeddings", "F3  attention (not in rule)")))
    for cx, head, items in cols:
        box(ax, cx, 5.95, 4.0, 0.6, head, "#f4ecf7", ec=purple, fs=6.3, bold=True)
        for i, t in enumerate(items):
            ax.text(cx + 0.1, 5.6 - 0.38 * i, t, va="center", fontsize=6)
    dx, dy, hw, hh = x + w / 2, 3.4, 2.3, 0.75  # decision
    ax.add_patch(Polygon([(dx, dy + hh), (dx + hw, dy), (dx, dy - hh), (dx - hw, dy)], closed=True, fc="white",
                         ec=purple, lw=1.0))
    ax.text(dx, dy, "paired 95% CI of\nΔAUROC > 0?", ha="center", va="center", fontsize=6)
    arrow(ax, (x + 2.2, 4.3), (dx - 0.7, dy + 0.53))
    arrow(ax, (x + 6.4, 4.3), (dx + 0.7, dy + 0.53))
    for sx, ex in ((dx - hw, x + 1.65), (dx + hw, x + w - 1.65)):
        ax.plot([sx, ex], [dy, dy], color=C["ink"], lw=0.8)
        arrow(ax, (ex, dy), (ex, 2.6))
    ax.text(x + 0.3, dy + 0.22, "K1: no", fontsize=6, va="center", color=red, fontweight="bold")
    ax.text(x + w - 0.3, dy + 0.22, "K2: yes", fontsize=6, va="center", ha="right", color=green, fontweight="bold")
    box(ax, x + 0.25, 1.55, 2.8, 1.05, "keep baseline Q0\nQ1 Δ +0.0001\n[−0.0004, +0.0005]", "#fdedec", ec=red,
        fs=6)
    box(ax, x + w - 3.05, 1.55, 2.8, 1.05, "select F1\nΔ +0.004\n[+0.001, +0.008]", "#e9f7ef", ec=green, fs=6)
    ax.text(dx, 1.2, "Δ: vs baseline, diabetes cohort; rule set in advance", ha="center", va="center", fontsize=6,
            color=C["muted"])
    arrow(ax, (14.8, 4.1), (15.2, 4.1), lw=1.0)

    x, w = 15.2, 5.6  # 7
    card(ax, x, y, w, h, "7", "Final test (locked models)", red)
    box(ax, x + 0.25, 5.15, w - 0.5, 1.2, "Final models\nQ0 per image · F1 per patient", "#fef9e7", ec="#b7950b",
        fs=6.5, bold=True)
    arrow(ax, (x + w / 2, 5.15), (x + w / 2, 4.75))
    # the same split had been evaluated in phase 1 (image + metadata study): "once" holds for this study only
    ax.text(x + w / 2, 3.45, "test split, read once in this study\n(evaluated before in phase 1):\n"
            "AUROC with 95% CI, AUPRC\nsensitivity and specificity\n(threshold from val_b), calibration",
            ha="center", va="center", fontsize=6.3)
    box(ax, x + 0.25, 1.05, w - 0.5, 1.05, "compared with AUROC reported\nby earlier BRSET studies", "white", ec=grey,
        fs=6)
    save(fig, "fig_methodology")


def preproc_inputs() -> dict:
    """One drawn photo (800 x 600, the retina cut at the top and bottom, on black) and what each variant of the
    preprocessing ablation makes of it: the model input before normalisation, from the code the extraction uses
    (embed.square_input) with the parameters of configs/default.yaml."""
    from . import embed  # torch is needed for this figure only
    from .config import load_config
    from .preproc_ablation import VARIANTS

    cfg = load_config()
    photo = Image.fromarray((fundus(808, seed=5)[104:704, 4:804] * 255).astype(np.uint8))
    out = {"photo": np.asarray(photo)}
    for v, b in VARIANTS.items():
        out[v] = np.asarray(embed.square_input(photo, embed.BACKBONES[b], embed.input_size(cfg, b),
                                               cfg["preproc_ablation"]))
    return out


def preproc_examples():
    """Double-column width (17.5 cm): the drawn photo and the five inputs side by side."""
    what = {"photo": "drawn photo\n800 × 600", "crop392": "crop392\ncentre crop (holdout)",
            "retina392": "retina392\nretina crop + pad", "clahe392": "clahe392\nretina392 + CLAHE",
            "graham392": "graham392\nretina392 + Ben Graham", "crop518": "crop518\ncentre crop, 518 px"}
    fig, ax = canvas(6.89, (0, 17.2), (0, 3.6))
    for k, (name, a) in enumerate(preproc_inputs().items()):
        x, w = 0.15 + k * 2.85, 2.65
        h = w * a.shape[0] / a.shape[1]
        ax.imshow(a, extent=(x, x + w, 0.15 + (w - h) / 2, 0.15 + (w + h) / 2), interpolation="lanczos")
        ax.text(x + w / 2, 3.2, what[name], ha="center", va="center", fontsize=6.5, color=C["ink"], linespacing=1.2)
    ax.set_xlim(0, 17.2)  # imshow resets the limits
    ax.set_ylim(0, 3.6)
    save(fig, "preproc_examples")


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(prog="python -m brset_fusion.diagrams")
    ap.add_argument("--out", default="figures/diagrams")
    OUT = Path(ap.parse_args(argv).out)
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    encoder_block()
    methodology()
    preproc_examples()
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
