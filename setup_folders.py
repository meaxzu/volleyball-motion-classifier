from pathlib import Path

CLASSES = ["BackToss", "Block", "Receive", "Serve", "Spike", "Toss"]
root = Path(__file__).resolve().parent

for d in ["data/raw_videos/train", "data/raw_videos/test/self",
          "data/raw_keypoints", "data/test_keypoints/self",
          "data/processed", "data/processed_test/self"]:
    for c in CLASSES:
        (root / d / c).mkdir(parents=True, exist_ok=True)

for d in ["data/dataset", "data/output", "checkpoints", "results"]:
    (root / d).mkdir(parents=True, exist_ok=True)

print("done")
