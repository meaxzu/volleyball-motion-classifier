import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p2_create_dataset import load_raw_keypoints
from make_figures import BLUE, ORANGE, INK, INK2, GRID, AXIS, CLASSES, FIG_DIR

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints" / "self"
PRED_PATH = ROOT / "results" / "test" / "test_predictions.csv"
FPS = 30
HALF = 60

plt.rcParams.update({"font.size": 13})


def fig_test_view(model="E7e"):
    rows = [r for r in csv.DictReader(open(PRED_PATH, encoding="utf-8")) if r["model"] == model]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(CLASSES))
    w = 0.36
    for k, (view, color) in enumerate([("front", BLUE), ("side", ORANGE)]):
        for i, c in enumerate(CLASSES):
            sel = [r for r in rows if r["cls"] == c and r["view"] == view]
            ok = sum(r["cls"] == r["pred"] for r in sel)
            xi = x[i] + (k - 0.5) * w
            ax.bar(xi, ok / len(sel), w - 0.04, color=color, label=view if i == 0 else None)
            ax.text(xi, ok / len(sel) + 0.02, f"{ok}/{len(sel)}", ha="center", fontsize=11, color=INK)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"Test clip accuracy ({model}, 3 seeds)")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_test_view.png", dpi=200)
    plt.close(fig)


def hand_height(motion):
    shoulder = (motion[:, 11, 1] + motion[:, 12, 1]) / 2
    wrist = (motion[:, 15, 1] + motion[:, 16, 1]) / 2
    return wrist - shoulder


def peak_aligned(curves):
    out = np.full((len(curves), 2 * HALF + 1), np.nan)
    for n, y in enumerate(curves):
        k = int(np.argmax(y))
        for i, t in enumerate(range(-HALF, HALF + 1)):
            if 0 <= k + t < len(y):
                out[n, i] = y[k + t]
    count = (~np.isnan(out)).sum(0)
    mean = np.nansum(out, 0) / np.maximum(count, 1)
    mean[count < 3] = np.nan
    return mean


def fig_domain_gap(target="BackToss"):
    dur = {}
    curves = {}
    for split, base in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        for c in CLASSES:
            motions = [load_raw_keypoints(p) for p in sorted((base / c).glob("*.npz"))]
            dur[split, c] = [round(len(m) / FPS, 2) for m in motions]
            if c == target:
                curves[split] = peak_aligned([hand_height(m) for m in motions])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for k, (split, color) in enumerate([("train", BLUE), ("test", ORANGE)]):
        for i, c in enumerate(CLASSES):
            v = dur[split, c]
            jit = (np.random.default_rng(i + k).random(len(v)) - 0.5) * 0.25
            xc = i + (k - 0.5) * 0.38
            a1.scatter(xc + jit, v, s=22, color=color, alpha=0.85, label=split if i == 0 else None,
                       edgecolor="white", linewidth=0.5)
            a1.plot([xc - 0.15, xc + 0.15], [np.mean(v)] * 2, color=INK, lw=2)
    a1.set_xticks(range(len(CLASSES)), CLASSES, fontsize=11)
    a1.set_ylabel("Clip length (s)")
    a1.legend(loc="upper left", ncol=2)
    a1.set_title("Clip length: YouTube train vs own test", fontsize=13, color=INK)
    t = np.arange(-HALF, HALF + 1) / FPS
    for split, color in [("train", BLUE), ("test", ORANGE)]:
        a2.plot(t, curves[split], color=color, lw=2.5, label=split)
    a2.axvspan(-0.5, 0.5, color=GRID, alpha=0.6, zorder=0)
    a2.text(0, -0.45, "1-s window", ha="center", color=INK2, fontsize=11)
    a2.axhline(0, color=AXIS, lw=1)
    a2.set_xlabel("Time from highest hands (s)")
    a2.set_ylabel("Wrists above shoulders (m)")
    a2.set_title(f"{target}: hand height around the peak", fontsize=13, color=INK)
    a2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_domain_gap.png", dpi=200)
    plt.close(fig)
    for c in CLASSES:
        print(f"{c:9s} clip length train {np.mean(dur['train', c]):.2f} s | test {np.mean(dur['test', c]):.2f} s")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_test_view()
    fig_domain_gap()
    print(f"saved: {FIG_DIR / 'fig_test_view.png'}, {FIG_DIR / 'fig_domain_gap.png'}")


if __name__ == "__main__":
    main()
