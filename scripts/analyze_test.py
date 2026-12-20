import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from p2_create_dataset import load_raw_keypoints, create_sequences, SEQ_LENGTH, STRIDE, TARGET_FPS
from p3_train_mlp import build_model

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
TEST_DIR = ROOT / "data" / "test_keypoints" / "self"
OUT_DIR = ROOT / "results" / "test"
TAG, NAME, DROPOUT = "E7e", "lstm", 0.5
SEEDS = [42, 43, 44]


def peak_frame(motion):
    hip = (motion[:, 23] + motion[:, 24]) / 2
    sh = (motion[:, 11] + motion[:, 12]) / 2
    up = sh - hip
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    wrist = (motion[:, 15] + motion[:, 16]) / 2 - sh
    return int(((wrist * up).sum(axis=1)).argmax())


def core_window(n_windows, peak):
    starts = np.arange(n_windows) * STRIDE
    inside = [i for i, s in enumerate(starts) if s <= peak < s + SEQ_LENGTH]
    if not inside:
        return int(np.argmin(np.abs(starts + SEQ_LENGTH // 2 - peak)))
    return min(inside, key=lambda i: abs(starts[i] + SEQ_LENGTH // 2 - peak))


def acc(rows, key):
    return np.mean([r["cls"] == r[key] for r in rows])


def main():
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    clips = [(c, p) for c in names for p in sorted((TEST_DIR / c).glob("*.npz"))]

    timeline, clip_rows = [], []
    for seed in SEEDS:
        model = build_model(NAME, len(labels), DROPOUT)
        model.load_state_dict(torch.load(MODEL_DIR / f"best_{NAME}_{TAG}_s{seed}.pth", map_location="cpu"))
        model.eval()
        for cls, path in clips:
            motion = load_raw_keypoints(path)
            seqs = create_sequences(motion)
            with torch.no_grad():
                prob = torch.softmax(model(torch.tensor(np.asarray(seqs, dtype=np.float32))), dim=1).numpy()
            core = core_window(len(prob), peak_frame(motion))
            view, outfit = path.stem.split("_")[2:4]
            for i, p in enumerate(prob):
                timeline.append({
                    "seed": seed, "cls": cls, "file": path.name, "view": view, "outfit": outfit,
                    "window": i, "start_s": round(i * STRIDE / TARGET_FPS, 2),
                    "end_s": round((i * STRIDE + SEQ_LENGTH) / TARGET_FPS, 2),
                    "pred": names[int(p.argmax())], "conf": round(float(p.max()), 3), "core": int(i == core),
                })
            clip_rows.append({
                "seed": seed, "cls": cls, "file": path.name, "view": view, "windows": len(prob),
                "mean_pred": names[int(prob.mean(axis=0).argmax())],
                "core_pred": names[int(prob[core].argmax())],
                "maxconf_pred": names[int(prob[prob.max(axis=1).argmax()].argmax())],
            })

    with open(OUT_DIR / "window_timeline.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(timeline[0].keys()))
        writer.writeheader()
        writer.writerows(timeline)

    lines = [f"{TAG} test analysis ({len(clips)} clips x {len(SEEDS)} seeds)",
             "clip decision            mean of seeds ± sd"]
    for key, label in [("mean_pred", "all windows averaged (official)"),
                       ("core_pred", "core window only (hands highest)"),
                       ("maxconf_pred", "most confident window")]:
        per_seed = [acc([r for r in clip_rows if r["seed"] == s], key) for s in SEEDS]
        lines.append(f"  {label:34s} {np.mean(per_seed):.3f} ± {np.std(per_seed, ddof=1):.3f}")

    lines.append("\nby class (3 seeds pooled): official / core window")
    for c in names:
        sub = [r for r in clip_rows if r["cls"] == c]
        lines.append(f"  {c:9s} {sum(r['cls'] == r['mean_pred'] for r in sub)}/{len(sub)}"
                     f"  /  {sum(r['cls'] == r['core_pred'] for r in sub)}/{len(sub)}")

    lines.append("\nnon-core windows: what the model predicts outside the action peak")
    for c in names:
        sub = [t for t in timeline if t["cls"] == c and not t["core"]]
        hit = sum(t["pred"] == c for t in sub)
        top = ", ".join(f"{k} {v}" for k, v in Counter(t["pred"] for t in sub).most_common(3))
        lines.append(f"  {c:9s} correct {hit}/{len(sub)} | top: {top}")

    core_w = [t for t in timeline if t["core"]]
    rest_w = [t for t in timeline if not t["core"]]
    lines.append(f"\nwindow accuracy: core {np.mean([t['cls'] == t['pred'] for t in core_w]):.3f} "
                 f"({len(core_w)}) | other {np.mean([t['cls'] == t['pred'] for t in rest_w]):.3f} ({len(rest_w)})")
    lines.append(f"mean windows per clip: {np.mean([r['windows'] for r in clip_rows]):.1f}")

    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "analysis_summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
