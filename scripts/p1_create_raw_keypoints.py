import os
import csv
import argparse
import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TRAIN_OUT = os.path.join(ROOT, "data", "raw_keypoints")
TEST_OUT = os.path.join(ROOT, "data", "test_keypoints")
EXCLUDED_OUT = os.path.join(ROOT, "data", "excluded", "keypoints")
LOG_PATH = os.path.join(ROOT, "results", "p1_extraction_log.csv")

CLASSES = ["BackToss", "Block", "Receive", "Serve", "Spike", "Toss"]
VIDEO_EXTS = {".mp4", ".mov"}
TARGET_FPS = 30
MIN_FRAMES = 31
MIN_RATE = 0.8
LOG_FIELDS = ["split", "class", "file", "total_frames", "detected_frames",
              "detect_rate", "fps", "width", "height", "status"]

mp_pose = mp.solutions.pose


def extract_3d_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / TARGET_FPS))

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    world_rows, image_rows = [], []
    read_idx, frame_idx, detected = 0, 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if read_idx % step == 0:
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    world_rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    image_rows.append([frame_idx, i, lm.x, lm.y, lm.z, lm.visibility])
                detected += 1
            frame_idx += 1
        read_idx += 1

    cap.release()
    pose.close()

    rate = detected / frame_idx if frame_idx else 0.0
    if detected == 0:
        status = "no_person"
    elif detected >= MIN_FRAMES and rate >= MIN_RATE:
        status = "ok"
    else:
        status = "low_quality"

    arrays = None
    if detected > 0:
        arrays = {
            "data": np.array(world_rows, dtype=np.float32),
            "image": np.array(image_rows, dtype=np.float32),
            "image_size": np.array([width, height]),
            "fps": np.array([fps / step]),
        }
    stats = {
        "total_frames": frame_idx,
        "detected_frames": detected,
        "detect_rate": round(rate, 3),
        "fps": round(fps / step, 2),
        "width": width,
        "height": height,
        "status": status,
    }
    return arrays, stats


def write_log(row):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def extract_folder(video_root, out_root, split):
    for cls in CLASSES:
        src = os.path.join(video_root, cls)
        if not os.path.isdir(src):
            continue
        for fname in sorted(os.listdir(src)):
            name, ext = os.path.splitext(fname)
            if ext.lower() not in VIDEO_EXTS:
                continue
            ok_path = os.path.join(out_root, cls, name + ".npz")
            bad_path = os.path.join(EXCLUDED_OUT, split, cls, name + ".npz")
            if os.path.exists(ok_path) or os.path.exists(bad_path):
                print(f"skip (exists): {fname}")
                continue

            arrays, stats = extract_3d_keypoints(os.path.join(src, fname))
            if arrays is not None:
                out_path = ok_path if stats["status"] == "ok" else bad_path
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                np.savez(out_path, **arrays)

            write_log({"split": split, "class": cls, "file": fname, **stats})
            print(f"{split:5s} {cls:8s} {fname}: {stats['detected_frames']}/"
                  f"{stats['total_frames']} ({stats['detect_rate']:.2f}) {stats['status']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["train", "test", "all"], default="all")
    args = parser.parse_args()

    if args.only in ("train", "all"):
        extract_folder(os.path.join(VIDEO_DIR, "train"), TRAIN_OUT, "train")
    if args.only in ("test", "all"):
        extract_folder(os.path.join(VIDEO_DIR, "test", "self"),
                       os.path.join(TEST_OUT, "self"), "test")


if __name__ == "__main__":
    main()
