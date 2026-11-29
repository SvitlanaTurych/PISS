"""Навчання + оцінка -> artifacts/{model.pt, labels.json, metrics.json}."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_split
from src.model import SmallCNN, count_params


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def accuracy(model, X, y, bs=512) -> float:
    model.eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            correct += (model(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return 100.0 * correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["yes", "no", "up", "down"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--model-version", default="1.0.0")
    a = ap.parse_args()

    set_seed(a.seed)
    t0 = time.perf_counter()
    Xtr, ytr = load_split(a.data_dir, "training", a.classes)
    Xva, yva = load_split(a.data_dir, "validation", a.classes)
    Xte, yte = load_split(a.data_dir, "testing", a.classes)
    print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}", flush=True)

    model = SmallCNN(len(a.classes))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = torch.nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=a.batch_size,
                        shuffle=True, generator=gen)

    best_val, best_state = -1.0, None
    for epoch in range(1, a.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sched.step()
        val = accuracy(model, Xva, yva)
        if val > best_val:
            best_val, best_state = val, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:2d}  val_acc={val:.2f}%", flush=True)

    # вибір епохи - за валідацією; тест використовується лише один раз
    model.load_state_dict(best_state)
    test_acc = accuracy(model, Xte, yte)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "labels.json").write_text(json.dumps(a.classes))
    metrics = {
        "model_version": a.model_version,
        "accuracy": round(test_acc, 2),
        "val_accuracy": round(best_val, 2),
        "model_size_kb": round((out / "model.pt").stat().st_size / 1024, 1),
        "num_parameters": count_params(model),
        "epochs": a.epochs,
        "seed": a.seed,
        "classes": a.classes,
        "train_samples": len(Xtr),
        "test_samples": len(Xte),
        "train_time_s": round(time.perf_counter() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
