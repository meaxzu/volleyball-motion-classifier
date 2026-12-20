import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from p2_create_dataset import load_raw_keypoints, make_windows, align_body, INPUT_DIR
from p3_train_mlp import build_model

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
SOURCES = ROOT / "data" / "sources.csv"


def load_angles():
    with open(SOURCES, encoding="utf-8-sig") as f:
        return {Path(r["file"]).stem: r["angle"] for r in csv.DictReader(f)}


def evaluate(seed, tag, align, root, dropout, model_name, labels, names, angles, smooth=None, vel=False):
    with open(RESULT_DIR / f"split_s{seed}.json", encoding="utf-8") as f:
        split = json.load(f)

    model = build_model(model_name, len(labels), dropout, 198 if vel else 99)
    model.load_state_dict(torch.load(MODEL_DIR / f"best_{model_name}_{tag}_s{seed}.pth", map_location="cpu"))
    model.eval()

    y_true, y_pred, rows = [], [], []
    for cls, parts in split.items():
        for fname in parts["val"]:
            motion = load_raw_keypoints(INPUT_DIR / cls / fname, root, smooth)
            if align:
                motion = align_body(motion)
            sequences = make_windows(motion, vel)
            if not sequences:
                continue
            x = torch.tensor(np.asarray(sequences, dtype=np.float32))
            with torch.no_grad():
                prob = torch.softmax(model(x), dim=1).numpy()
            pred = prob.argmax(axis=1)

            y_true += [labels[cls]] * len(pred)
            y_pred += pred.tolist()

            clip_prob = prob.mean(axis=0)
            rows.append([
                seed, cls, fname, angles.get(Path(fname).stem, ""), len(pred),
                round(float((pred == labels[cls]).mean()), 3),
                names[int(clip_prob.argmax())], round(float(clip_prob.max()), 3),
            ])
    return y_true, y_pred, rows


def save_confusion(y_true, y_pred, names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--tag", default="E0")
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--root", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--model", choices=["mlp", "lstm"], default="mlp")
    parser.add_argument("--smooth", choices=["ma", "sg"], default=None)
    parser.add_argument("--vel", action="store_true")
    args = parser.parse_args()

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    angles = load_angles()

    all_true, all_pred, all_rows = [], [], []
    for seed in args.seeds:
        y_true, y_pred, rows = evaluate(seed, args.tag, args.align, args.root, args.dropout, args.model, labels, names, angles, args.smooth, args.vel)
        save_confusion(y_true, y_pred, names, f"{args.tag} val (seed {seed})",
                       RESULT_DIR / f"{args.tag}_val_confusion_s{seed}.png")
        window_acc = np.mean(np.array(y_true) == np.array(y_pred))
        clip_acc = np.mean([r[1] == r[6] for r in rows])
        print(f"seed {seed}: window acc {window_acc:.3f} | clip acc {clip_acc:.3f} ({len(rows)} clips)")
        all_true += y_true
        all_pred += y_pred
        all_rows += rows

    cm = save_confusion(all_true, all_pred, names, f"{args.tag} val (seeds {args.seeds})",
                        RESULT_DIR / f"{args.tag}_val_confusion_all.png")

    print("\nPer-class window accuracy (all seeds):")
    for i, n in enumerate(names):
        total = cm[i].sum()
        print(f"  {n:9s} {cm[i, i]}/{total} = {cm[i, i] / total:.3f}" if total else f"  {n:9s} -")

    with open(RESULT_DIR / f"{args.tag}_val_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "class", "file", "angle", "windows",
                         "window_acc", "clip_pred", "clip_conf"])
        writer.writerows(all_rows)

    print("\nMisclassified clips:")
    for r in all_rows:
        if r[1] != r[6]:
            print(f"  s{r[0]} {r[2]} ({r[3]}) -> {r[6]} ({r[7]:.2f})")


if __name__ == "__main__":
    main()
