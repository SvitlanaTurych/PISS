"""Збирає summary.json і report.md з метрик навчання, latency і перевірки."""
import argparse
import json
import os
from pathlib import Path


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics")
    ap.add_argument("--model-metrics", default="artifacts/metrics.json")
    ap.add_argument("--out", default="metrics/report.md")
    a = ap.parse_args()

    mdir = Path(a.metrics)
    train = load(a.model_metrics)
    lat = load(mdir / "latency.json")
    ver = load(mdir / "verify.json")

    summary = {
        "commit": os.getenv("GITHUB_SHA", "local")[:7],
        "event": os.getenv("GITHUB_EVENT_NAME", "local"),
        "epochs": train.get("epochs"),
        "accuracy": train.get("accuracy"),
        "model_size_kb": train.get("model_size_kb"),
        "latency_ms": lat.get("server_ms"),
        "golden_samples": {"passed": ver.get("passed"), "total": ver.get("total")},
    }
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lm = summary["latency_ms"] or {}
    lines = [
        "## ML pipeline report",
        "",
        f"- Commit: `{summary['commit']}`, подія: `{summary['event']}`",
        "",
        "| Метрика | Значення |",
        "|---|---|",
        f"| Епох | {summary['epochs']} |",
        f"| Accuracy, % | {summary['accuracy']} |",
        f"| Розмір моделі, КБ | {summary['model_size_kb']} |",
        "| Latency (сервер) mean / p50 / p95, мс | "
        + f"{lm.get('mean')} / {lm.get('p50')} / {lm.get('p95')} |",
        "| Еталонні зразки | "
        + f"{summary['golden_samples']['passed']} / {summary['golden_samples']['total']} |",
        "",
    ]
    if ver.get("details"):
        lines += ["### Еталонні зразки", "", "| Файл | Очікувано | Передбачено | Впевненість |",
                  "|---|---|---|---|"]
        for d in ver["details"]:
            mark = "✅" if d["ok"] else "❌"
            lines.append(f"| {d['file']} | {d['expected']} | {mark} {d['predicted']} "
                         f"| {d['confidence']} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
