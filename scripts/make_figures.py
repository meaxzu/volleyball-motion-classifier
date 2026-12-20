import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p2_create_dataset import load_raw_keypoints, align_body

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"
KEY_DIR = ROOT / "data" / "raw_keypoints"
SOURCES = ROOT / "data" / "sources.csv"

EXPS_66 = [("E0", "MLP"), ("E1", "+ align"), ("E2", "+ dropout"), ("E3", "LSTM"),
           ("E4", "+ mirror"), ("E5", "+ root"), ("E6", "+ mirror sym")]
EXPS_70 = [("E7b", "MLP"), ("E7c", "+ align"), ("E7d", "+ dropout"),
           ("E7", "LSTM"), ("E7e", "LSTM no align"), ("E8", "+ MA 5"), ("E8b", "+ SG 9")]
STEPS = [("Body align", ("E0", "E1"), ("E7b", "E7c")),
         ("Dropout 0.5", ("E1", "E2"), ("E7c", "E7d")),
         ("MLP -> LSTM", ("E2", "E3"), ("E7d", "E7")),
         ("Remove align", None, ("E7", "E7e"))]
SEEDS = [42, 43, 44]
CLASSES = ["BackToss", "Block", "Receive", "Serve", "Spike", "Toss"]
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clip_acc(tag):
    rows = read_csv(RESULT_DIR / f"{tag}_val_predictions.csv")
    return [np.mean([r["class"] == r["clip_pred"] for r in rows if r["seed"] == str(s)]) for s in SEEDS]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


def fig_experiments():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [len(EXPS_66), len(EXPS_70)]})
    for ax, exps, title in [(axes[0], EXPS_66, "66 clips"), (axes[1], EXPS_70, "70 clips (Block +4)")]:
        exps = [e for e in exps if (RESULT_DIR / f"{e[0]}_val_predictions.csv").exists()]
        accs = [clip_acc(t) for t, _ in exps]
        means = [np.mean(a) for a in accs]
        stds = [np.std(a, ddof=1) for a in accs]
        x = np.arange(len(exps))
        ax.bar(x, means, width=0.6, color=BLUE, yerr=stds, capsize=4,
               error_kw={"ecolor": INK2, "elinewidth": 1.2})
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.02, f"{m:.2f}", ha="center", color=INK, fontsize=9)
        ax.set_xticks(x, [f"{t}\n{n}" for t, n in exps], fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Validation clip accuracy (mean ± SD, 3 seeds)")
    save(fig, "fig_experiments.png")


def fig_replication():
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(STEPS))
    w = 0.36
    d66 = [np.mean(clip_acc(b)) - np.mean(clip_acc(a)) if p else np.nan for _, p, _ in STEPS for a, b in [p or ("", "")]]
    d70 = [np.mean(clip_acc(b)) - np.mean(clip_acc(a)) for _, _, (a, b) in STEPS]
    ax.bar(x - w / 2, d66, width=w, color=BLUE, label="66 clips")
    ax.bar(x + w / 2, d70, width=w, color=ORANGE, label="70 clips")
    for i, (a, b) in enumerate(zip(d66, d70)):
        if not np.isnan(a):
            ax.text(i - w / 2, a + (0.006 if a >= 0 else -0.02), f"{a:+.2f}", ha="center", color=INK, fontsize=9)
        ax.text(i + w / 2, b + (0.006 if b >= 0 else -0.02), f"{b:+.2f}", ha="center", color=INK, fontsize=9)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylim(-0.11, 0.18)
    ax.set_xticks(x, [s[0] for s in STEPS])
    ax.set_ylabel("Change in clip accuracy")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_replication.png")


def fig_curves():
    tags = [("E7b", "Baseline MLP"), ("E7d", "MLP + align + dropout"), ("E7e", "LSTM, no align (final)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (tag, name) in zip(axes, tags):
        logs = [read_csv(RESULT_DIR / f"train_log_{tag}_s{s}.csv") for s in SEEDS]
        ep = np.array([float(r["epoch"]) for r in logs[0]])
        tr = np.mean([[float(r["train_loss"]) for r in lg] for lg in logs], axis=0)
        va = np.mean([[float(r["val_loss"]) for r in lg] for lg in logs], axis=0)
        ax.plot(ep, tr, color=BLUE, linewidth=2)
        ax.plot(ep, va, color=ORANGE, linewidth=2)
        ax.text(ep[-1] + 0.5, tr[-1], "train", color=INK2, va="center", fontsize=9)
        ax.text(ep[-1] + 0.5, va[-1], "val", color=INK2, va="center", fontsize=9)
        ax.set_title(f"{name} ({tag})", color=INK, fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 34)
    axes[0].set_ylabel("Loss (mean of 3 seeds, 70 clips)")
    save(fig, "fig_learning_curves.png")


def fig_class_heatmap():
    rows_def = [("E0", "66: baseline MLP"), ("E3", "66: LSTM + align"),
                ("E7b", "70: baseline MLP"), ("E7", "70: LSTM + align"), ("E7e", "70: LSTM (final)")]
    mat = []
    for tag, _ in rows_def:
        rows = read_csv(RESULT_DIR / f"{tag}_val_predictions.csv")
        mat.append([np.mean([r["clip_pred"] == c for r in rows if r["class"] == c]) for c in CLASSES])
    mat = np.array(mat)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.6 else INK, fontsize=10)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(rows_def)), [f"{t}  {n}" for t, n in rows_def])
    ax.axhline(1.5, color="white", linewidth=4)
    ax.grid(False)
    ax.set_title("Validation clip accuracy per class (3 seeds pooled)", color=INK, fontsize=11)
    save(fig, "fig_class_accuracy.png")


def fig_confidence(tag="E7e", threshold=0.5):
    rows = read_csv(RESULT_DIR / f"{tag}_val_predictions.csv")
    ok = [float(r["clip_conf"]) for r in rows if r["class"] == r["clip_pred"]]
    bad = [float(r["clip_conf"]) for r in rows if r["class"] != r["clip_pred"]]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.scatter(ok, 1 + rng.uniform(-0.15, 0.15, len(ok)), s=60, color=BLUE, edgecolor="white", linewidth=2)
    ax.scatter(bad, 0 + rng.uniform(-0.15, 0.15, len(bad)), s=60, color=ORANGE, edgecolor="white", linewidth=2)
    ax.axvline(threshold, color=INK2, linestyle="--", linewidth=1)
    ax.text(threshold + 0.01, 1.45, f"threshold {threshold}", color=INK2, fontsize=9)
    ax.set_yticks([0, 1], [f"wrong ({len(bad)})", f"correct ({len(ok)})"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel(f"Clip confidence ({tag}, validation)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_confidence.png")


def fig_root_motion(clips=(("Block", "Block_yt_P41_V46_c01"), ("Spike", "Spike_yt_P56_V60_c01"),
                           ("Receive", "Receive_yt_P11_V12_c01"))):
    fig, axes = plt.subplots(1, len(clips), figsize=(11, 3.4), sharey=True)
    for ax, (cls, stem) in zip(axes, clips):
        path = KEY_DIR / cls / f"{stem}.npz"
        raw = load_raw_keypoints(path)
        root = load_raw_keypoints(path, root=True)
        t = np.arange(len(raw)) / 30
        pel = lambda m: (m[:, 23, 1] + m[:, 24, 1]) / 2
        ax.plot(t, pel(raw), color=BLUE, linewidth=2, label="world coordinates (raw)")
        ax.plot(t, pel(root) - pel(root)[0], color=ORANGE, linewidth=2, label="restored from 2D (E5)")
        ax.set_title(stem.replace("_c01", ""), color=INK, fontsize=10)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Pelvis height change (m)")
    axes[0].legend(loc="upper left", fontsize=9)
    save(fig, "fig_root_motion.png")


def fig_hand_forward():
    angle = {Path(r["file"]).stem: r["angle"] for r in read_csv(SOURCES)}
    groups = {"Block\n(front/side/45)": [], "Block\n(back)": [], "BackToss": [], "Toss": []}
    for cls in ["Block", "BackToss", "Toss"]:
        for path in sorted((KEY_DIR / cls).glob("*.npz")):
            m = align_body(load_raw_keypoints(path))
            sh = (m[:, 11] + m[:, 12]) / 2
            wr = (m[:, 15] + m[:, 16]) / 2
            top = np.argsort(wr[:, 1] - sh[:, 1])[-5:]
            value = float(np.mean(wr[top, 2] - sh[top, 2]))
            if cls == "Block":
                key = "Block\n(back)" if angle.get(path.stem) == "back" else "Block\n(front/side/45)"
            else:
                key = cls
            groups[key].append(value)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (name, vals) in enumerate(groups.items()):
        color = ORANGE if name == "Block\n(back)" else BLUE
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=60, color=color, edgecolor="white", linewidth=2)
        ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color=INK, linewidth=2)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_ylabel("Hands in front of shoulders (m)\nat highest reach, aligned coords")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_hand_forward.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_experiments()
    fig_replication()
    fig_curves()
    fig_class_heatmap()
    fig_confidence()
    fig_root_motion()
    fig_hand_forward()
    print(f"saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
