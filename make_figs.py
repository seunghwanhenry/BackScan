"""Manuscript figures 1-3 for the BackScan paper (Neurocomputing). Run with the Paper folder as argument:
    python make_figs.py C:\\Users\\Seunghwan\\Paper  [out_dir]
Fig. 1: concept schematic. Fig. 2: accuracy vs window bound and model size. Fig. 3: ablation heatmap."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PAPER / "figures_ms"
import os as _os
EXT = _os.environ.get("FIG_EXT", "png")  # "pdf" writes vector files for submission
OUT.mkdir(parents=True, exist_ok=True)
TAB = PAPER / "results_v5" / "tables"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "axes.titleweight": "regular", "axes.titlelocation": "left", "legend.frameon": False})

FOCAL = "#C2410C"          # BackScan
GREY = "#6B6B6B"
BASE = {"PatchTST": "#1F5F8B", "TimeMixer": "#2E8B57", "CycleNet": "#7B4EA3", "N-HiTS": "#8C6D1F",
        "MWM-Att": "#4D4D4D", "NS-Transformer": "#2A7F9E", "DLinear": "#9A9A9A", "PatchTST-L": "#5D7EA8",
        "C-LSTM+RevIN": "#7A7A7A"}
MAIN = ["sp500", "kospi", "exchange", "etth1", "etth2", "electricity"]
DSL = {"sp500": "S&P 500", "kospi": "KOSPI", "exchange": "Exchange", "etth1": "ETTh1", "etth2": "ETTh2",
       "electricity": "Electricity"}


def gm(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean()))


# ============================================================ Fig. 1: concept
def box(ax, x, y, w, h, text="", fc="white", ec="#333333", lw=0.8, fs=7.5, color="black", r=0.02, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, **kw)


def arrow(ax, p, q, lw=0.7, color="#333333", ms=6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1, 1.18], wspace=0.08))
    rng = np.random.default_rng(3)
    vals = np.cumsum(rng.normal(0, 1, 8))
    vals = (vals - vals.min()) / (vals.max() - vals.min())
    shades = plt.cm.Greys(0.25 + 0.5 * vals)
    n = 6                                                   # cells drawn (K shown as 6)
    for ax in axs:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- (a) one model per window
    ax = axs[0]
    ax.set_ylim(-0.13, 1)
    ax.set_title("a   One model per window", fontsize=8, loc="left", pad=2, fontweight="bold")
    cw, x0, y0 = 0.075, 0.03, 0.86
    for i in range(n):                                      # window, oldest left, newest right
        ax.add_patch(Rectangle((x0 + i * cw, y0), cw, 0.07, fc=shades[i], ec="white", lw=0.6))
    ax.text(x0 + n * cw + 0.015, y0 + 0.035, "window", va="center", fontsize=7, color=GREY)
    ax.annotate("", xy=(x0 + n * cw, y0 - 0.025), xytext=(x0, y0 - 0.025),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=6))
    ax.text(x0 + n * cw / 2, y0 - 0.06, "time", ha="center", va="center", fontsize=6.5, color=GREY)
    rows = [1, 2, 3, n]
    ys = [0.66, 0.50, 0.34, 0.12]
    for k, (w, y) in enumerate(zip(rows, ys)):
        for i in range(n):
            on = i >= n - w
            ax.add_patch(Rectangle((x0 + i * cw, y), cw, 0.07, fc=shades[i] if on else "white",
                                   ec="#BBBBBB" if not on else "white", lw=0.5))
        lab = f"Model {w}" if w < n else "Model K"
        box(ax, 0.55, y - 0.005, 0.2, 0.08, lab, fc="#EEF2F6", ec="#5D7EA8")
        arrow(ax, (x0 + n * cw + 0.01, y + 0.035), (0.545, y + 0.035))
        arrow(ax, (0.755, y + 0.035), (0.855, 0.42))
    ax.text(x0 + n * cw / 2, 0.255, "⋮", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(0.65, 0.255, "⋮", ha="center", va="center", fontsize=10, color=GREY)
    box(ax, 0.86, 0.37, 0.12, 0.1, "avg.", fc="white", ec="#333333")
    arrow(ax, (0.92, 0.37), (0.92, 0.24))
    ax.text(0.92, 0.2, r"$\hat{x}_t$", ha="center", va="center", fontsize=9)

    # ---- (b) one backward pass
    ax = axs[1]
    ax.set_title("b   One backward pass (BackScan)", fontsize=8, loc="left", pad=2, fontweight="bold")
    cw, x0, y0 = 0.115, 0.06, 0.08
    for i in range(n):                                      # reversed: newest first
        ax.add_patch(Rectangle((x0 + i * cw + 0.01, y0), cw - 0.02, 0.07, fc=shades[n - 1 - i], ec="white"))
        lab = f"$r_{{{i + 1}}}$" if i < n - 1 else "$r_K$"
        ax.text(x0 + i * cw + cw / 2, y0 - 0.045, lab, ha="center", va="center", fontsize=7.5)
    ax.set_ylim(-0.13, 1)
    ax.annotate("", xy=(x0 + n * cw, y0 - 0.09), xytext=(x0, y0 - 0.09),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=6))
    ax.text(x0 + n * cw / 2, y0 - 0.165, "reading order: newest first", ha="center", va="center", fontsize=6.8,
            color=GREY)
    ey, eh = 0.24, 0.13
    box(ax, x0, ey, n * cw, eh, "", fc="#FCEBDD", ec=FOCAL, lw=1.0)
    ax.text(x0 + n * cw + 0.012, ey + eh / 2, "causal\nattention\nencoder", ha="left", va="center", fontsize=7,
            color=FOCAL)
    ax.add_patch(Rectangle((x0 + 0.01, y0), cw - 0.02, 0.07, fill=False, ec=FOCAL, lw=1.2, zorder=4))
    cy = ey + eh * 0.36
    for i in range(n):                                      # position i attends to positions 1..i (newer values)
        cxi = x0 + i * cw + cw / 2
        for j in range(i):
            cxj = x0 + j * cw + cw / 2
            hgt = 0.012 + 0.0115 * (i - j)
            t_ = np.linspace(0, 1, 30)
            xs = (1 - t_) * cxj + t_ * cxi
            ys = cy + 0.022 + 4 * hgt * t_ * (1 - t_)
            ax.plot(xs, ys, color=FOCAL, lw=0.45, alpha=0.75)
    for i in range(n):
        cx = x0 + i * cw + cw / 2
        arrow(ax, (cx, y0 + 0.075), (cx, ey - 0.005), lw=0.6)
        ax.add_patch(plt.Circle((cx, cy), 0.022, fc="white", ec=FOCAL, lw=0.8, zorder=3))
    # window encodings -> predictive densities
    dy = 0.48
    gx = np.linspace(-3, 3, 60)
    widths = [0.5, 0.7, 0.9, 1.0, 1.2, 1.4]
    shifts = [0.4, 0.2, 0.0, -0.2, 0.1, -0.3]
    for i in range(n):
        cx = x0 + i * cw + cw / 2
        arrow(ax, (cx, ey + eh + 0.005), (cx, dy - 0.01), lw=0.6)
        ax.text(cx - 0.006, ey + eh + 0.045, f"$z_{{{i + 1}}}$" if i < n - 1 else "$z_K$", ha="right",
                va="center", fontsize=7)
        g = np.exp(-0.5 * ((gx - shifts[i]) / widths[i]) ** 2)
        ax.plot(cx + gx * cw / 7.5, dy + 0.13 * g / g.max(), color="#1F5F8B", lw=0.9)
        ax.plot([cx - 3 * cw / 7.5, cx + 3 * cw / 7.5], [dy, dy], color="#BBBBBB", lw=0.5)
    ax.text(x0 + n * cw + 0.012, dy + 0.06, "window\nforecasts", ha="left", va="center", fontsize=7,
            color="#1F5F8B")
    # gate weights
    gy = 0.70
    a = np.array([0.30, 0.25, 0.17, 0.12, 0.09, 0.07])
    for i in range(n):
        cx = x0 + i * cw + cw / 2
        ax.add_patch(Rectangle((cx - 0.025, gy), 0.05, 0.16 * a[i] / a.max(), fc="#4D4D4D", ec="none"))
    ax.plot([x0, x0 + n * cw], [gy, gy], color="#BBBBBB", lw=0.5)
    ax.text(x0 + n * cw + 0.012, gy + 0.06, "hazard-gate\nweights $a_w$", ha="left", va="center", fontsize=7)
    # mixture
    arrow(ax, (x0 + n * cw / 2, gy + 0.175), (x0 + n * cw / 2, 0.93))
    ax.text(x0 + n * cw / 2 + 0.02, 0.955, r"mixture $\rightarrow\ \hat{x}_t$", ha="left", va="center",
            fontsize=8)
    fig.savefig(OUT / f"fig1_concept.{EXT}")
    plt.close(fig)


# ============================================================ Fig. 2: accuracy vs K and size
def fig2():
    m = pd.read_csv(TAB / "table_main_one_step_mean.csv")
    a = pd.read_csv(TAB / "table_ablation_mean.csv")
    m = m.merge(a[["K", "dataset", "C-LSTM+RevIN (val. w)"]], on=["K", "dataset"])
    ef = pd.read_csv(TAB / "table_efficiency.csv")
    ef = ef[ef.K == 100].set_index("method").n_params
    G = m.groupby("K").apply(lambda d: pd.Series({c: gm(d[c]) for c in m.columns if c not in ("K", "dataset")}))
    print(G.round(4).T.to_string())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.78))
    Ks = [20, 50, 100]
    show = [("PatchTST", "PatchTST"), ("TimeMixer", "TimeMixer"), ("CycleNet", "CycleNet"),
            ("N-HiTS", "N-HiTS"), ("MWM v4", "MWM-Att"), ("C-LSTM+RevIN (val. w)", "C-LSTM+RevIN (val. w)")]
    BASE.setdefault("C-LSTM+RevIN (val. w)", "#8c564b")
    BASE.setdefault("C-LSTM (val. w)", "#8c564b")
    ends = []
    for col, lab in show:
        y = G.loc[Ks, col].values
        a1.plot(Ks, y, "-", marker="o", ms=3.5, lw=1.0, color=BASE[lab], label=lab)
        ends.append((y[-1], lab, BASE[lab]))
    v7p = TAB / "v7_main.csv"
    anc = None
    if v7p.exists():
        v7 = pd.read_csv(v7p)
        anc = v7[v7.method == "patchtst_anc"].set_index("K").gm
        print("PatchTST + anchor (v7_main):", anc.round(4).to_dict())
        a1.plot(Ks, anc.loc[Ks].values, "--", marker="^", ms=3.5, lw=1.1, color=BASE["PatchTST"])
        ends.append((anc.loc[100], "Anchored PatchTST", BASE["PatchTST"]))
    y = G.loc[Ks, "Proposed"].values
    a1.plot(Ks, y, "-", marker="o", ms=4.5, lw=2.0, color=FOCAL, zorder=5)
    ends.append((y[-1], "BackScan", FOCAL))
    for col, lab, ls in [("TimesFM 2.5 (zero-shot)", "TimesFM 2.5", "--"),
                         ("Chronos-Bolt (zero-shot)", "Chronos-Bolt", ":")]:
        v = G.loc[20, col]
        a1.axhline(v, color=GREY, lw=0.9, ls=ls)
        ends.append((v, lab, GREY))
    # direct labels at the right end, de-overlapped
    ends.sort()
    ypos, last = [], -1
    for v, lab, c in ends:
        yy = max(v, last + 0.0092)
        ypos.append((yy, v, lab, c))
        last = yy
    for yy, v, lab, c in ypos:
        if lab.startswith("C-LSTM+RevIN"):
            lab = "C-LSTM+RevIN\n(val. w)"
        a1.annotate(lab, xy=(100, v), xytext=(106, yy), fontsize=6.8, color=c, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=c, shrinkA=0, shrinkB=1)
                    if abs(yy - v) > 0.002 else None)
    a1.set_xticks(Ks)
    a1.set_xlim(14, 104)
    a1.set_xlabel("Window bound $K$")
    a1.set_ylabel("Geometric-mean RelRMSE")
    a1.set_title("a   Error against the window bound", fontweight="bold")

    # (b) accuracy vs parameters at K = 100
    pts = [("DLinear", "DLinear"), ("PatchTST", "PatchTST"), ("PatchTST-L", "PatchTST-L"),
           ("NS-Transformer", "NS-Transformer"), ("N-HiTS", "N-HiTS"), ("CycleNet", "CycleNet"),
           ("TimeMixer", "TimeMixer"), ("MWM v4", "MWM-Att")]
    for col, lab in pts:
        a2.scatter(ef[col], G.loc[100, col], s=18, color=BASE.get(lab, GREY), zorder=3)
    a2.scatter(ef["Proposed"], G.loc[100, "Proposed"], s=40, color=FOCAL, zorder=5)
    fm = {"Chronos-Bolt (zero-shot)": 205e6, "TimesFM 2.5 (zero-shot)": 200e6}
    for col, p in fm.items():
        a2.scatter(p, G.loc[100, col], s=22, marker="s", color=GREY, zorder=3)
    off = {"DLinear": (6, 0), "PatchTST": (-6, -4), "PatchTST-L": (6, -5), "NS-Transformer": (6, 3),
           "N-HiTS": (6, 0), "CycleNet": (0, -9), "TimeMixer": (-5, 6), "MWM-Att": (0, -9)}
    ha = {"PatchTST": "right", "TimeMixer": "right", "CycleNet": "center", "MWM-Att": "center"}
    for col, lab in pts:
        a2.annotate(lab, (ef[col], G.loc[100, col]), xytext=off[lab], textcoords="offset points",
                    fontsize=6.8, color=BASE.get(lab, GREY), ha=ha.get(lab, "left"), va="center")
    cl = "C-LSTM+RevIN (val. w)"
    a2.scatter(ef["C-LSTM+RevIN"], G.loc[100, cl], s=18, color=BASE[cl], zorder=3)
    a2.annotate(cl, (ef["C-LSTM+RevIN"], G.loc[100, cl]), xytext=(6, -3), textcoords="offset points",
                fontsize=6.8, color=BASE[cl], ha="left", va="center")
    a2.annotate("BackScan", (ef["Proposed"], G.loc[100, "Proposed"]), xytext=(8, 0), textcoords="offset points",
                fontsize=7.5, color=FOCAL, fontweight="bold", va="center")
    a2.annotate("Chronos-Bolt", (205e6, G.loc[100, "Chronos-Bolt (zero-shot)"]), xytext=(0, 8),
                textcoords="offset points", fontsize=6.8, color=GREY, ha="center", va="center")
    a2.annotate("TimesFM 2.5", (200e6, G.loc[100, "TimesFM 2.5 (zero-shot)"]), xytext=(0, 8),
                textcoords="offset points", fontsize=6.8, color=GREY, ha="center", va="center")
    if anc is not None:
        n_anc = 16881  # parameter count of PatchTST + anchor at K = 100, printed by the v7 model check
        a2.scatter(n_anc, anc.loc[100], s=18, marker="^", color=BASE["PatchTST"], zorder=3)
        a2.annotate("Anchored PatchTST", (n_anc, anc.loc[100]), xytext=(0, 9), textcoords="offset points",
                    fontsize=6.8, color=BASE["PatchTST"], ha="center", va="center")
    a2.set_xscale("log")
    a2.set_xlim(40, 2e9)
    a2.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9])
    a2.set_xticklabels(["100", "1k", "10k", "100k", "1M", "10M", "100M", "1B"])
    a2.set_xlabel("Parameters (log scale)")
    a2.set_ylabel("Geometric-mean RelRMSE, $K$ = 100")
    a2.set_title("b   Accuracy against model size", fontweight="bold")
    a2.margins(y=0.08)
    fig.savefig(OUT / f"fig2_accuracy.{EXT}")
    plt.close(fig)


# ============================================================ Fig. 3: ablation heatmap
def fig3():
    am = pd.read_csv(TAB / "table_ablation_mean.csv").set_index(["dataset", "K"])
    st = pd.read_csv(TAB / "stat_tests.csv")
    st = st[(st.A == "proposed") & (st.horizon == 1) & st.dataset.isin(MAIN)]
    rows = [("abl_noW", "w/o W (RevIN)", "w/o W (RevIN)"), ("proposed_clstm", "w/o A (C-LSTM)", "w/o A (C-LSTM)"),
            ("abl_fwd", "Forward reading", "Forward reading"), ("abl_noM", "w/o M (MSE)", "w/o M (MSE loss)"),
            ("abl_noH", "w/o H (softmax)", "w/o H (softmax gate)"), ("abl_uniform", "Uniform weights",
                                                                      "Uniform weights"),
            ("abl_last", "Longest window only", "Longest window only"), ("mwm_v4", "MWM v4", "MWM-Att (all removed)")]
    cols = [(d, K) for d in MAIN for K in (20, 50, 100)]
    V = np.full((len(rows), len(cols)), np.nan)
    S = np.zeros_like(V, dtype=bool)
    for i, (key, col, _) in enumerate(rows):
        for j, (d, K) in enumerate(cols):
            V[i, j] = 100 * (am.loc[(d, K), col] / am.loc[(d, K), "Proposed"] - 1)
            r = st[(st.dataset == d) & (st.K == K) & (st.B == key)]
            S[i, j] = bool(len(r)) and r.p_holm.iloc[0] < 0.05
    print("range of % change:", np.nanmin(V).round(2), np.nanmax(V).round(2))
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    lim = 10.0
    im = ax.imshow(np.clip(V, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V[i, j]
            txt = f"{v:+.0f}" if abs(v) >= 9.5 else f"{v:+.1f}"
            c = "white" if abs(v) > 6.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=c,
                    fontweight="bold" if S[i, j] else "normal")
            if S[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=0.9))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows], fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([str(K) for _, K in cols], fontsize=7)
    ax.tick_params(length=0)
    for k, d in enumerate(MAIN):
        ax.text(3 * k + 1, -0.85, DSL[d], ha="center", va="bottom", fontsize=7.5)
        if k:
            ax.axvline(3 * k - 0.5, color="white", lw=2.5)
    ax.axhline(6.5, color="white", lw=2.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Window bound $K$")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[-10, -5, 0, 5, 10])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("RMSE change vs BackScan (%)", fontsize=7)
    cb.outline.set_linewidth(0.4)
    fig.savefig(OUT / f"fig3_ablation.{EXT}")
    plt.close(fig)


# ============================================================ Fig. 4: regime tracking and effective windows
def syn_regime(L=12000, seed=7):
    """Regime path of syn_switch, identical to make_synthetic in the notebook (same seed and draw order)."""
    rng = np.random.default_rng(seed)
    rng.normal(0.0, 1.0, L)
    regime = np.zeros(L, dtype=int)
    t, r = 0, 0
    while t < L:
        n = int(rng.integers(200, 801))
        regime[t:t + n] = r
        r, t = 1 - r, t + n
    return regime


def fig4(K_show=50):
    S = np.load(TAB / "attention_samples.npz", allow_pickle=True)
    A = pd.read_csv(TAB / "attention_analysis.csv")
    reg = syn_regime()
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], width_ratios=[1, 1.35], hspace=0.62, wspace=0.42)
    a1 = fig.add_subplot(gs[0, :])
    cols = {"proposed": FOCAL, "proposed_clstm": "#1F5F8B"}
    labs = {"proposed": "BackScan", "proposed_clstm": "w/o A (C-LSTM encoder)"}
    t = S[f"proposed~syn_switch~{K_show}~t"]
    rt = reg[t]
    x = np.arange(len(t))
    # shade the seasonal regime
    edges = np.flatnonzero(np.diff(np.r_[0, rt, 0]))
    for s0, s1 in zip(edges[::2], edges[1::2]):
        a1.axvspan(s0, s1, color="#E8E8E8", lw=0, zorder=0)
    for m in ("proposed_clstm", "proposed"):
        ew = S[f"{m}~syn_switch~{K_show}~ew"]
        sm = pd.Series(ew).rolling(25, center=True, min_periods=1).mean().values
        a1.plot(x, sm, color=cols[m], lw=1.6 if m == "proposed" else 1.1, label=labs[m], zorder=3)
    a1.set_xlim(0, len(x))
    a1.set_ylim(0, K_show * 1.02)
    a1.set_xlabel("Test step (Switch series)")
    a1.set_ylabel(r"Effective window $\bar{w}$")
    a1.set_title(f"a   Example path: Switch, $K$ = {K_show}, seed 0 (grey: seasonal regime)", fontweight="bold")
    a1.legend(loc="lower right", ncol=2, handlelength=1.6)
    # (b) directional AUC vs K over the independent synthetic paths (seed-averaged per path), else the single path
    a2 = fig.add_subplot(gs[1, 0])
    mp = TAB / "v6_e3_auc.csv"
    if mp.exists():
        M = pd.read_csv(mp)
        M["kind"] = M.dataset.str.replace(r"_p\d+$", "", regex=True)
        M = M.groupby(["kind", "K", "method", "dataset"]).auc.mean().reset_index()
    for m in ("proposed_clstm", "proposed"):
        for ds, ls, mk in (("syn_switch", "-", "o"), ("syn_switch_drift", "--", "s")):
            if mp.exists():
                g = M[(M.kind == ds) & (M.method == m)].groupby("K").auc
            else:
                g = A[(A.dataset == ds) & (A.method == m)].groupby("K").auc_eff_window_regime
            mu = g.mean()
            dx = (0 if ds == "syn_switch" else 3) + (0 if m == "proposed" else -1.5)
            if mp.exists():
                pts = M[(M.kind == ds) & (M.method == m)]
                jit = np.random.default_rng(0).uniform(-0.6, 0.6, len(pts))
                a2.scatter(pts.K.values + dx + jit, pts.auc.values, s=5, color=cols[m], alpha=0.35, lw=0,
                           marker=mk, zorder=2)
            a2.plot(mu.index + dx, mu.values, color=cols[m], ls=ls, marker=mk, ms=3.8,
                    mfc=cols[m] if ds == "syn_switch" else "white", lw=1.3 if m == "proposed" else 1.0, zorder=3)
    a2.axhline(0.5, color=GREY, lw=0.8, ls=":")
    a2.set_xticks([20, 50, 100])
    a2.set_xlim(12, 110)
    a2.set_ylim(-0.03, 1.03)
    a2.set_xlabel("Window bound $K$")
    a2.set_ylabel(r"AUC of $\bar{w}$ (seasonal vs short-memory)")
    a2.set_title("b   AUC on ten paths", fontweight="bold")
    # (c) effective window on the real series, K = 100
    a3 = fig.add_subplot(gs[1, 1])
    r = A[(A.method == "proposed") & (A.K == 100) & A.dataset.isin(MAIN)].groupby("dataset").eff_window_mean
    mu, sd = r.mean().reindex(MAIN), r.std().reindex(MAIN)
    order = mu.sort_values().index
    y = np.arange(len(order))
    a3.barh(y, mu[order].values, xerr=sd[order].values, color=FOCAL, alpha=0.85, height=0.6,
            error_kw=dict(lw=0.7, capsize=2))
    a3.set_yticks(y)
    a3.set_yticklabels([DSL[d] for d in order])
    a3.set_xlim(0, 100)
    a3.set_xlabel(r"Mean effective window $\bar{w}$ ($K$ = 100)")
    a3.set_title("c   Main series, $K$ = 100", fontweight="bold")
    for yy, v, e in zip(y, mu[order].values, sd[order].fillna(0).values):
        a3.text(v + e + 2.5, yy, f"{v:.0f}", va="center", fontsize=7)
    fig.savefig(OUT / f"fig4_regime.{EXT}")
    plt.close(fig)


# ============================================================ Fig. 2 (draft 12): the last-value anchor in five architectures
def fig_anchor(out=None, ext=None):
    """Small multiples: geometric-mean one-step RelRMSE on the six main series against K, window-mean centre
    (original) vs last-value anchor, five shared seeds; BackScan (ten seeds) as reference."""
    out, ext = Path(out) if out else OUT, ext or EXT
    g = pd.read_csv(TAB / "v8_table3_gm_5seeds.csv")
    g = g[g.group == "main"]
    Ks = [20, 50, 100]
    arch = [("patchtst", "PatchTST"), ("timemixer", "TimeMixer"), ("nhits", "N-HiTS"),
            ("clstm_revin", "C-LSTM ($w = K$)"), ("cyclenet", "CycleNet")]
    col = {"patchtst": BASE["PatchTST"], "timemixer": BASE["TimeMixer"], "nhits": BASE["N-HiTS"],
           "clstm_revin": "#8c564b", "cyclenet": BASE["CycleNet"]}
    bs = g[g.method == "proposed"].set_index("K").gm_allseeds.loc[Ks].values
    fig, axs = plt.subplots(1, 5, figsize=(8.05, 2.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (pair, name) in zip(axs, arch):
        d = g[g.pair == pair]
        o = d[d.which == "orig"].set_index("K").gm_seeds0to4.loc[Ks].values
        a = d[d.which == "anc"].set_index("K").gm_seeds0to4.loc[Ks].values
        ax.plot(Ks, bs, ":", color=FOCAL, lw=1.0, marker="D", ms=2.6, zorder=2)
        ax.plot(Ks, o, "--", color=GREY, lw=1.0, marker="o", ms=4, mfc="white", mew=0.9, zorder=3)
        ax.plot(Ks, a, "-", color=col[pair], lw=1.6, marker="o", ms=4, zorder=4)
        ax.text(0.96, 0.04, f"$K$ = 100: \u2212{100 * (1 - a[-1] / o[-1]):.1f}%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color=col[pair])
        ax.set_title(name, fontsize=8)
        ax.set_xticks(Ks)
        ax.set_xlim(10, 110)
    axs[0].set_ylabel("Geometric-mean RelRMSE")
    fig.supxlabel("Window bound $K$", fontsize=8, y=-0.04)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="--", color=GREY, marker="o", mfc="white", ms=4, lw=1.0),
         Line2D([], [], ls="-", color="#333333", marker="o", ms=4, lw=1.6),
         Line2D([], [], ls=":", color=FOCAL, marker="D", ms=2.6, lw=1.0)]
    fig.legend(h, ["Window-mean centre (original)", "Last-value anchor, Eq. (2)", "BackScan"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.10), fontsize=7, handlelength=2.6)
    axs[0].set_ylim(0.80, 0.975)
    fig.savefig(out / f"fig2_anchor.{ext}")
    return fig


# ============================================================ Fig. 3 (draft 12): where the anchor's gain comes from
def fig_contrast(out=None, ext=None):
    """(a) Per-cell relative MSE change of the affine and centre contrasts; (b) per-series Spearman rho of the
    per-target test at K = 100."""
    out, ext = Path(out) if out else OUT, ext or EXT
    av = pd.read_csv(TAB / "v9_affine_vs_centre.csv")
    rho = pd.read_csv(TAB / "v9_mechanism_rho.csv")
    rng = np.random.default_rng(0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 2.75), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.32))
    archs = [("patchtst", "PatchTST", BASE["PatchTST"]), ("nhits", "N-HiTS", BASE["N-HiTS"]), ("clstm", "C-LSTM", "#8c564b")]
    for i, (key, name, c) in enumerate(archs):
        for j, (con, colr, dx) in enumerate((("affine", GREY, -0.19), ("centre", c, 0.19))):
            d = av[(av.contrast == con) & av.A.str.startswith(key)]
            y = 100 * d.rel_mse_diff.values
            sig = (d.verdict != "n.s.").values
            x = i + dx + rng.uniform(-0.09, 0.09, len(y))
            a1.scatter(x[~sig], y[~sig], s=9, facecolor="white", edgecolor=colr, linewidth=0.6, zorder=3)
            a1.scatter(x[sig], y[sig], s=10, color=colr, linewidth=0, zorder=4)
            a1.plot([i + dx - 0.13, i + dx + 0.13], [np.median(y)] * 2, color="black", lw=1.3, zorder=5)
    a1.axhline(0, color="#999999", lw=0.6, zorder=1)
    a1.set_xticks(range(3))
    a1.set_xticklabels([n for _, n, _ in archs])
    a1.set_xlim(-0.55, 2.55)
    a1.set_ylabel("Change in MSE (%)")
    a1.set_title("a  Drop affine (grey) vs move centre (colour)", loc="left", fontsize=8, fontweight="bold", pad=13)
    a1.text(0.02, 0.03, "below 0 = more accurate", transform=a1.transAxes, fontsize=7, color=GREY)
    r = rho[rho.K == 100]
    order = [("PatchTST", BASE["PatchTST"]), ("TimeMixer", BASE["TimeMixer"]), ("N-HiTS", BASE["N-HiTS"]),
             ("C-LSTM", "#8c564b"), ("CycleNet", BASE["CycleNet"])]
    for i, (name, c) in enumerate(order):
        y = r[r.arch == name].rho.values
        x = i + rng.uniform(-0.16, 0.16, len(y))
        a2.scatter(x, y, s=10, color=c, alpha=0.85, linewidth=0, zorder=3)
        a2.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color="black", lw=1.3, zorder=4)
        a2.text(i, 1.02, f"{(y > 0).sum()}/{len(y)}", transform=a2.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color=c)
    a2.axhline(0, color="#999999", lw=0.6, zorder=1)
    a2.set_xticks(range(5))
    a2.set_xticklabels([n for n, _ in order])
    a2.set_xlim(-0.6, 4.6)
    a2.set_ylabel("Spearman $\\rho$, offset vs gain")
    a2.set_title("b  Per-target test, $K$ = 100", loc="left", fontsize=8, fontweight="bold", pad=13)
    fig.savefig(out / f"fig3_contrast.{ext}")
    return fig


# ============================================================ Fig. 6 (draft 12): synthetic switches vs detected changes
def fig_changes(out=None, ext=None, K=100):
    """(a, b) RelRMSE by steps since a regime switch on the ten synthetic paths; (c) per-series ratio of BackScan
    to anchored PatchTST 17-50 steps after a detected change in the real series."""
    out, ext = Path(out) if out else OUT, ext or EXT
    ps = pd.read_csv(TAB / "v6_e3_postswitch.csv")
    cb = pd.read_csv(TAB / "v8_cp_bins.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.45, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 0.95], wspace=0.45))
    lines = [("oracle", "Oracle", "black", "--", None), ("msar", "MS regression", GREY, "-", "s"),
             ("proposed", "BackScan", FOCAL, "-", "o"), ("abl_last", "BackScan, longest window", FOCAL, ":", "o"),
             ("patchtst_anc", "Anchored PatchTST", BASE["PatchTST"], "-", "^"),
             ("timemixer_anc", "Anchored TimeMixer", BASE["TimeMixer"], "-", "v")]
    bins = ["1-16", "17-50", "51-end"]
    for ax, kind, title in ((axs[0], "syn_switch", "a  Switch"), (axs[1], "syn_switch_drift", "b  Switch-drift")):
        d = ps[(ps.kind == kind) & (ps.K == K)].set_index("bin").loc[bins]
        for col, lab, c, ls, mk in lines:
            ax.plot(range(3), d[col].values, ls=ls, color=c, marker=mk, ms=3.5,
                    mfc="white" if col == "abl_last" else c, lw=1.1, label=lab)
        ax.axhline(1, color="#BBBBBB", lw=0.6, ls=":")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1–16", "17–50", "51+"])
        ax.set_xlabel("Steps since regime switch")
        ax.set_title(title + f", $K$ = {K}", loc="left", fontsize=8, fontweight="bold")
    axs[0].set_ylabel("RelRMSE (naive = 1)")
    axs[1].set_ylim(axs[0].get_ylim())
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, 1.17), handlelength=2.2, columnspacing=1.2)
    ax = axs[2]
    rng = np.random.default_rng(1)
    for i, k in enumerate((20, 100)):
        b = cb[(cb.bin == "17-50") & (cb.K == k) & (cb.n >= 10)]
        w = b.pivot_table(index="dataset", columns="method", values="rel")[["proposed", "patchtst_anc"]].dropna()
        ratio = w.proposed / w.patchtst_anc
        x = i + rng.uniform(-0.15, 0.15, len(ratio))
        ax.scatter(x, ratio, s=11, color=FOCAL, alpha=0.85, linewidth=0, zorder=3)
        gmr = float(np.exp(np.log(ratio).mean()))
        ax.plot([i - 0.25, i + 0.25], [gmr] * 2, color="black", lw=1.3, zorder=4)
        ax.text(i, 1.02, f"{(ratio < 1).sum()}/{len(ratio)}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7)
    ax.axhline(1, color="#999999", lw=0.6, zorder=1)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    tk = [0.75, 1.0, 1.25, 1.5, 2.0]
    ax.yaxis.set_major_locator(FixedLocator(tk))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in tk]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["$K$ = 20", "$K$ = 100"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("BackScan / anchored PatchTST")
    ax.set_title("c  Real series, 17–50 steps\n    after a detected change", loc="left", fontsize=8, fontweight="bold", pad=13)
    fig.savefig(out / f"fig6_changes.{ext}")
    return fig


def fig_work(out=None, ext=None, K=100):
    """Case study on the two server-workload series (v10_plan.md): (a) the anchor in five architectures,
    (b, c) RelRMSE by steps since a detected change, (d) BackScan's effective window by the same bins."""
    out, ext = Path(out) if out else OUT, ext or EXT
    W = pd.read_csv(TAB / "v10_work_relrmse.csv")
    W = W[W.horizon == 1].set_index(["dataset", "K", "method"]).RelRMSE
    A = pd.read_csv(TAB / "v10_work_anchor.csv")
    A = A[A.contrast == "anchor"]
    cb = pd.read_csv(TAB / "v10_work_cp_bins.csv")
    cb = cb[cb.penalty == 3.0]
    G = pd.read_csv(TAB / "v10_work_gate.csv")
    SER = {"work_cpu": ("CPU", "#1F5F8B"), "work_mem": ("Memory", "#8C6D1F")}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw=dict(wspace=0.32, hspace=0.95))
    # (a) anchored / original per architecture
    ax = axs[0, 0]
    arch = [("patchtst", "PatchTST"), ("timemixer", "TimeMixer"), ("nhits", "N-HiTS"), ("clstm_revin", "C-LSTM"),
            ("cyclenet", "CycleNet")]
    off = {("work_cpu", 20): -0.24, ("work_cpu", 100): -0.08, ("work_mem", 20): 0.08, ("work_mem", 100): 0.24}
    for (ds, k), dx in off.items():
        lab_, col = SER[ds]
        for i, (o, nm) in enumerate(arch):
            a = o.replace("_revin", "") + "_anc"
            r = W[(ds, k, a)] / W[(ds, k, o)]
            x = A[(A.dataset == ds) & (A.K == k) & (A.A == a)].iloc[0]
            sig = x.p_holm < 0.05
            ax.scatter(i + dx, r, s=20, marker="o" if k == 20 else "s", color=col if sig else "white",
                       edgecolor=col, linewidth=0.9, zorder=3,
                       label=f"{lab_}, $K$ = {k}" if i == 0 else None)
    ax.axhline(1, color="#999999", lw=0.6, zorder=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels([nm for _, nm in arch], rotation=20, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylabel("RelRMSE, anchored / original")
    ax.set_title("a  The anchor in five architectures", loc="left", fontsize=8, fontweight="bold")
    ax.legend(loc="upper center", fontsize=7, ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0,
              bbox_to_anchor=(0.5, -0.27), title="filled: significant (Holm over five)", title_fontsize=7)
    ax.margins(y=0.08)
    # (b, c) RelRMSE by bin since a detected change
    lines = [("proposed", "BackScan", FOCAL, "-", "o"), ("abl_last", "BackScan, longest window", FOCAL, ":", "o"),
             ("patchtst_anc", "Anchored PatchTST", BASE["PatchTST"], "-", "^"),
             ("timemixer_anc", "Anchored TimeMixer", BASE["TimeMixer"], "-", "v")]
    bins = ["1-16", "17-50", "51+"]
    for ax, ds, title in ((axs[0, 1], "work_cpu", "b  CPU workload"), (axs[1, 0], "work_mem", "c  Memory workload")):
        d = cb[(cb.dataset == ds) & (cb.K == K)]
        for m, lab_, c, ls, mk in lines:
            y = d[d.method == m].set_index("bin").loc[bins, "rel"].values
            ax.plot(range(3), y, ls=ls, color=c, marker=mk, ms=3.5, mfc="white" if m == "abl_last" else c, lw=1.1,
                    label=lab_)
        ax.axhline(1, color="#BBBBBB", lw=0.6, ls=":")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1–16", "17–50", "51+"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_xlabel("Steps since detected change")
        ax.set_ylabel("RelRMSE (naive = 1)")
        ax.set_title(title + f", $K$ = {K}", loc="left", fontsize=8, fontweight="bold")
        ax.margins(y=0.1)
    axs[0, 1].legend(loc="upper center", fontsize=7, ncol=2, handlelength=2.0, columnspacing=0.8,
                     bbox_to_anchor=(0.5, -0.3), borderaxespad=0.0)
    # (d) effective window by bin
    ax = axs[1, 1]
    for j, ds in enumerate(("work_cpu", "work_mem")):
        lab_, col = SER[ds]
        g = G[(G.dataset == ds) & (G.K == K)].set_index("bin")
        for i, b in enumerate(bins):
            r = g.loc[b]
            x = i + (j - 0.5) * 0.32
            ax.add_patch(Rectangle((x - 0.12, r.eff_q25), 0.24, r.eff_q75 - r.eff_q25, facecolor=col, alpha=0.25,
                                   edgecolor=col, lw=0.8))
            ax.plot([x - 0.12, x + 0.12], [r.eff_q50] * 2, color=col, lw=1.4)
            ax.plot([x, x], [r.eff_q5, r.eff_q25], color=col, lw=0.7)
            ax.plot([x, x], [r.eff_q75, r.eff_q95], color=col, lw=0.7)
        ax.text(2.45, g.loc["51+", "eff_q50"], lab_, color=col, fontsize=7, va="center", ha="left")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1–16", "17–50", "51+"])
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylim(0, K)
    ax.set_xlabel("Steps since detected change")
    ax.set_ylabel(r"Effective window $\sum_w w\,a_w$ (steps)")
    ax.set_title(f"d  BackScan's effective window, $K$ = {K}", loc="left", fontsize=8, fontweight="bold")
    fig.savefig(out / f"fig7_work.{ext}")
    return fig


if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "123"
    if "1" in which:
        fig1()
    if "2" in which:
        fig2()
    if "3" in which:
        fig3()
    if "4" in which:
        fig4()
    if "A" in which:
        plt.close(fig_anchor())
    if "C" in which:
        plt.close(fig_contrast())
    if "D" in which:
        plt.close(fig_changes())
    if "W" in which and (TAB / "v10_work_relrmse.csv").exists():
        plt.close(fig_work())
    print("saved to", OUT)
