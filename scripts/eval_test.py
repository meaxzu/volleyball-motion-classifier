import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from p2_create_dataset import load_raw_keypoints, create_sequences, align_body
from p3_train_mlp import build_model

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "results" / "test"

MODELS = [
    ("E7b", "mlp", False, 0.0, None),
    ("E7e", "lstm", False, 0.5, None),
    ("E10", "lstm", False, 0.5, None),
]
SEEDS = [42, 43, 44]


def load_model(tag, name, dropout, seed, n_classes):
    model = build_model(name, n_classes, dropout)
    model.load_state_dict(torch.load(MODEL_DIR / f"best_{name}_{tag}_s{seed}.pth", map_location="cpu"))
    model.eval()
    return model


def clip_info(stem):
    parts = stem.split("_")
    view, outfit, num = parts[2], parts[3], int(parts[4])
    variant = ("standing" if num <= 3 else "step") if parts[0] == "Block" else "-"
    return view, outfit, variant


def save_confusion(y_true, y_pred, names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def mean_sd(values):
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def ratio(rows):
    hit = sum(r["cls"] == r["pred"] for r in rows)
    return f"{hit}/{len(rows)} = {hit / len(rows):.3f}" if rows else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(ROOT / "data" / "test_keypoints" / "self"))
    parser.add_argument("--models", nargs="+", default=["E7b", "E7e"])
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    test_dir = Path(args.dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    clips = [(cls, p) for cls in names for p in sorted((test_dir / cls).glob("*.npz"))]
    shown = test_dir.resolve().relative_to(ROOT) if test_dir.resolve().is_relative_to(ROOT) else test_dir
    lines = [f"{len(clips)} test clips in {shown}"]

    rows = []
    for tag, name, align, dropout, smooth in [m for m in MODELS if m[0] in args.models]:
        clip_accs, class_means, win_true, win_pred = [], [], [], []
        for seed in SEEDS:
            model = load_model(tag, name, dropout, seed, len(labels))
            seed_rows = []
            for cls, path in clips:
                motion = load_raw_keypoints(path, smooth=smooth)
                if align:
                    motion = align_body(motion)
                sequences = create_sequences(motion)
                if not sequences:
                    lines.append(f"  skipped (too short): {path.name}")
                    continue
                with torch.no_grad():
                    prob = torch.softmax(model(torch.tensor(np.asarray(sequences, dtype=np.float32))), dim=1).numpy()
                clip_prob = prob.mean(axis=0)
                view, outfit, variant = clip_info(path.stem)
                win_true += [labels[cls]] * len(prob)
                win_pred += prob.argmax(axis=1).tolist()
                seed_rows.append({
                    "model": tag, "seed": seed, "cls": cls, "file": path.name, "view": view,
                    "outfit": outfit, "variant": variant, "windows": len(prob),
                    "window_acc": round(float((prob.argmax(axis=1) == labels[cls]).mean()), 3),
                    "pred": names[int(clip_prob.argmax())], "conf": round(float(clip_prob.max()), 3),
                })
            clip_accs.append(np.mean([r["cls"] == r["pred"] for r in seed_rows]))
            class_means.append(np.mean([np.mean([r["cls"] == r["pred"] for r in seed_rows if r["cls"] == c])
                                        for c in names]))
            lines.append(f"{tag} seed {seed}: clip acc {clip_accs[-1]:.3f} | class-mean acc {class_means[-1]:.3f}")
            rows += seed_rows

        sub = [r for r in rows if r["model"] == tag]
        lines.append(f"{tag} clip acc {mean_sd(clip_accs)} | class-mean acc {mean_sd(class_means)}")
        lines.append(f"{tag} by class (3 seeds pooled):")
        lines += [f"  {c:9s} {ratio([r for r in sub if r['cls'] == c])}" for c in names]
        lines.append(f"{tag} by view:")
        lines += [f"  {v:6s} {ratio([r for r in sub if r['view'] == v])}" for v in ("front", "side")]
        lines.append(f"{tag} by outfit:")
        lines += [f"  {o:6s} {ratio([r for r in sub if r['outfit'] == o])}" for o in ("plain", "jacket")]
        lines.append(f"{tag} Block by variant:")
        lines += [f"  {v:8s} {ratio([r for r in sub if r['variant'] == v])}" for v in ("standing", "step")]
        lines.append(f"{tag} most confused (true -> pred, clips over 3 seeds):")
        pairs = Counter((r["cls"], r["pred"]) for r in sub if r["cls"] != r["pred"])
        lines += [f"  {a} -> {b}: {n}" for (a, b), n in pairs.most_common(8)]
        lines.append("")

        save_confusion([labels[r["cls"]] for r in sub], [labels[r["pred"]] for r in sub], names,
                       f"{tag} test clips (seeds {SEEDS})", out_dir / f"{tag}_test_confusion_clip.png")
        save_confusion(win_true, win_pred, names, f"{tag} test windows (seeds {SEEDS})",
                       out_dir / f"{tag}_test_confusion_window.png")

    with open(out_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    text = "\n".join(lines)
    print(text)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
