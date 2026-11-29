"""Accuracy на тестовому наборі (запускається локально або через docker run/exec)."""
import argparse
import json
from pathlib import Path

import torch

from src.data import load_split
from src.model import SmallCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="artifacts/model.pt")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()

    art = Path(a.model_path).parent
    labels = json.loads((art / "labels.json").read_text())
    model = SmallCNN(len(labels))
    model.load_state_dict(torch.load(a.model_path, map_location="cpu"))
    model.eval()

    X, y = load_split(a.data_dir, "testing", labels)
    with torch.inference_mode():
        pred = torch.cat([model(X[i:i + 512]).argmax(1) for i in range(0, len(X), 512)])

    per_class = {
        lab: round(100.0 * (pred[y == i] == i).float().mean().item(), 2)
        for i, lab in enumerate(labels)
    }
    print(json.dumps({
        "accuracy": round(100.0 * (pred == y).float().mean().item(), 2),
        "test_samples": len(y),
        "per_class_accuracy": per_class,
    }, indent=2))


if __name__ == "__main__":
    main()
