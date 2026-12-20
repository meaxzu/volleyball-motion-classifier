
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
TARGET_FPS = 30
SMOOTH_WINDOW = 5
SG_WINDOW = 9
SG_POLY = 3
PAD_FRAMES = 30

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path, root=False, smooth=None):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        npz = np.load(path, allow_pickle=True)
        data = npz["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []
        frames = []

        for frame, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)
            frames.append(frame)

        motion = np.array(pts_seq)
        if root:
            motion = add_root_motion(motion, npz)

        fps = float(npz["fps"][0]) if "fps" in npz.files else TARGET_FPS
        motion = resample(motion, np.array(frames, dtype=float), fps)
        if smooth == "ma":
            return smooth_motion(motion)
        if smooth == "sg":
            return savgol_filter(motion, SG_WINDOW, SG_POLY, axis=0)
        return motion


def add_root_motion(motion, npz):
    img = npz["image"].reshape(-1, 33, 6)
    w, h = npz["image_size"]
    pix = img[:, :, 2:4] * np.array([w, h])
    pelvis = (pix[:, 23] + pix[:, 24]) / 2
    torso_px = np.linalg.norm((pix[:, 11] + pix[:, 12]) / 2 - pelvis, axis=1)
    torso_m = np.linalg.norm((motion[:, 11] + motion[:, 12]) / 2
                             - (motion[:, 23] + motion[:, 24]) / 2, axis=1)
    scale = np.median(torso_m / np.maximum(torso_px, 1.0))
    move = (pelvis - pelvis[0]) * scale
    out = motion.copy()
    out[..., 0] += move[:, None, 0]
    out[..., 1] -= move[:, None, 1]
    return out


def resample(motion, frames, fps):
    t = frames / fps
    new_t = np.arange(t[0], t[-1] + 1e-9, 1 / TARGET_FPS)
    flat = motion.reshape(len(motion), -1)
    out = np.stack([np.interp(new_t, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape(len(new_t), 33, 3)

def smooth_motion(motion, k=SMOOTH_WINDOW):
    pad = k // 2
    padded = np.pad(motion, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    return np.stack([padded[i:i + len(motion)] for i in range(k)]).mean(axis=0)


def align_body(motion):
    side = (motion[:, 24] - motion[:, 23]) + (motion[:, 12] - motion[:, 11])
    vx, vz = side[:, [0, 2]].mean(axis=0)
    ang = np.arctan2(vz, vx)
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return motion @ rot.T


SYMMETRIC_CLASSES = {"BackToss", "Block", "Receive", "Toss"}
FLIP_IDX = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
            18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]


def mirror_body(motion):
    flipped = motion.copy()
    flipped[..., 0] *= -1
    return flipped[:, FLIP_IDX]


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def velocity(motion):
    return np.diff(motion, axis=0, prepend=motion[:1]) * TARGET_FPS


def pad_still(motion, n=PAD_FRAMES):
    return np.concatenate([np.repeat(motion[:1], n, axis=0), motion, np.repeat(motion[-1:], n, axis=0)])


def make_windows(motion, vel=False):
    sequences = create_sequences(motion)
    if vel:
        sequences = [np.concatenate([p, v], axis=1)
                     for p, v in zip(sequences, create_sequences(velocity(motion)))]
    return sequences


def make_groups(paths):
    groups = []
    for path in paths:
        person, video = path.stem.split("_")[2:4]
        new = {"keys": {person, video}, "paths": [path]}
        for g in [g for g in groups if g["keys"] & new["keys"]]:
            new["keys"] |= g["keys"]
            new["paths"] += g["paths"]
            groups.remove(g)
        groups.append(new)
    return sorted((sorted(g["paths"]) for g in groups), key=lambda ps: ps[0].name)


def split_video_paths(paths, rng):
    groups = make_groups(paths)
    rng.shuffle(groups)

    if len(groups) < 2:
        raise ValueError(
            "Each class needs at least two groups "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(groups) * VAL_RATIO))
    n_val = min(n_val, len(groups) - 1)

    train = [p for g in groups[n_val:] for p in g]
    val = [p for g in groups[:n_val] for p in g]
    return train, val


def build_dataset(seed, align=False, mirror=False, root=False, mirror_sym=False, smooth=None, vel=False, pad=False):
    rng = np.random.default_rng(seed)
    split_record = {}

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        train_paths, val_paths = split_video_paths(paths, rng)
        split_record[class_dir.name] = {
            "train": [p.name for p in train_paths],
            "val": [p.name for p in val_paths],
        }

        print(f"\nClass: {class_dir.name}")
        print(f"  Train clips: {len(train_paths)}")
        print(f"  Val clips:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path, root, smooth)
                if align:
                    motion = align_body(motion)
                if pad and split == "train":
                    motion = pad_still(motion)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = make_windows(motion, vel)
                flip = mirror or (mirror_sym and class_dir.name in SYMMETRIC_CLASSES)
                if flip and split == "train":
                    sequences += make_windows(mirror_body(motion), vel)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    with open(RESULT_DIR / f"split_s{seed}.json", "w", encoding="utf-8") as f:
        json.dump(split_record, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)
    print("Align:  ", align)
    print("Mirror: ", "all" if mirror else ("symmetric only" if mirror_sym else False))
    print("Root:   ", root)
    print("Smooth: ", {"ma": f"moving average {SMOOTH_WINDOW}",
                       "sg": f"Savitzky-Golay {SG_WINDOW}, poly {SG_POLY}"}.get(smooth, False))
    print("Velocity:", vel)
    print("Pad:    ", f"{PAD_FRAMES} still frames each side (train only)" if pad else False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--root", action="store_true")
    parser.add_argument("--mirror-sym", action="store_true")
    parser.add_argument("--smooth", choices=["ma", "sg"], default=None)
    parser.add_argument("--vel", action="store_true")
    parser.add_argument("--pad", action="store_true")
    args = parser.parse_args()
    build_dataset(args.seed, args.align, args.mirror, args.root, args.mirror_sym, args.smooth, args.vel, args.pad)
