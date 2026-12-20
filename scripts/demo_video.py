import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from p1_create_raw_keypoints import extract_3d_keypoints
from p2_create_dataset import resample, SEQ_LENGTH, TARGET_FPS
from p3_train_mlp import build_model

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

STEP = 3
THRESHOLD = 0.5
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
         (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


def window_predictions(arrays, model):
    data = arrays["data"].reshape(-1, 33, 6)
    frames = data[:, 0, 0].astype(float)
    fps = float(arrays["fps"][0])
    motion = resample(data[:, :, 2:5], frames, fps)
    t0 = frames[0] / fps

    starts = list(range(0, len(motion) - SEQ_LENGTH + 1, STEP))
    x = np.stack([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for s in starts]).astype(np.float32)
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(x)), dim=1).numpy()
    centers = np.array([t0 + (s + SEQ_LENGTH / 2) / TARGET_FPS for s in starts])
    return centers, prob


def skeleton_lookup(arrays, video_fps):
    img = arrays["image"].reshape(-1, 33, 6)
    w, h = arrays["image_size"]
    step = max(1, round(video_fps / float(arrays["fps"][0])))
    return {int(f[0, 0]) * step: f[:, 2:4] * [w, h] for f in img}, step


def load_truth(path):
    if not path:
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(f)]


def truth_at(segments, t):
    for start, end, label in segments:
        if start <= t <= end:
            return label
    return None


def draw(frame, names, prob, pts, truth, t):
    h, w = frame.shape[:2]
    s = w / 1080
    thick = max(2, int(4 * s))
    if pts is not None:
        for a, b in EDGES:
            cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (255, 255, 255), thick)
    cv2.rectangle(frame, (0, 0), (w, int(400 * s)), (0, 0, 0), -1)
    if t < 3.0:
        cv2.rectangle(frame, (0, h - int(90 * s)), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "Classes: " + " / ".join(names), (int(20 * s), h - int(35 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (255, 255, 255), max(1, int(2 * s)))
    if truth:
        cv2.putText(frame, f"True: {truth}", (int(30 * s), int(370 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (255, 255, 255), max(2, int(3 * s)))
    if prob is None:
        cv2.putText(frame, "waiting for 1 s of motion" if t < 1.0 else "end of video", (int(30 * s), int(90 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, (200, 200, 200), thick)
        return frame
    k = int(prob.argmax())
    sure = prob[k] >= THRESHOLD
    color = (80, 220, 80) if sure else (0, 165, 255)
    text = f"{names[k]}  {prob[k]:.2f}" + ("" if sure else "  (uncertain)")
    cv2.putText(frame, text, (int(30 * s), int(90 * s)), cv2.FONT_HERSHEY_SIMPLEX, 2.0 * s, color, thick)
    for i, (n, p) in enumerate(zip(names, prob)):
        y = int((130 + i * 32) * s)
        cv2.putText(frame, n, (int(30 * s), y + int(22 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), max(1, int(2 * s)))
        cv2.rectangle(frame, (int(220 * s), y), (int((220 + 600 * p) * s), y + int(24 * s)),
                      (80, 220, 80) if i == k else (150, 150, 150), -1)
    if truth and truth != names[k]:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), max(6, int(16 * s)))
        cv2.putText(frame, "WRONG", (w - int(260 * s), int(370 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, (0, 0, 255), thick)
    elif truth:
        cv2.putText(frame, "correct", (w - int(260 * s), int(370 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (80, 220, 80), thick)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = build_model("lstm", len(labels), 0.5)
    model.load_state_dict(torch.load(MODEL_DIR / f"best_lstm_E7e_s{args.seed}.pth", map_location="cpu"))
    model.eval()

    arrays, stats = extract_3d_keypoints(args.video)
    print(stats)
    centers, prob = window_predictions(arrays, model)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    skeleton, step = skeleton_lookup(arrays, fps)
    segments = load_truth(args.labels)

    out_path = args.out or str(RESULT_DIR / f"demo_{Path(args.video).stem}.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = i / fps
        j = int(np.abs(centers - t).argmin())
        p = prob[j] if abs(centers[j] - t) <= 0.5 else None
        pts = skeleton.get(i - i % step)
        writer.write(draw(frame, names, p, pts, truth_at(segments, t), t))
        i += 1
    cap.release()
    writer.release()
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
