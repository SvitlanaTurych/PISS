"""Перевірка моделі на еталонних зразках через /predict.
Код виходу 1, якщо правильно розпізнано менше, ніж потрібно (за замовчуванням - усі).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--expected", default="samples/expected.json")
    ap.add_argument("--out", default="metrics/verify.json")
    ap.add_argument("--min-pass", type=int, default=None,
                    help="мінімум правильних зразків (за замовчуванням - усі)")
    a = ap.parse_args()

    base = a.url.rstrip("/")
    exp_path = Path(a.expected)
    expected = json.loads(exp_path.read_text(encoding="utf-8"))

    details = []
    for fname, label in expected.items():
        raw = (exp_path.parent / fname).read_bytes()
        r = requests.post(base + "/predict", files={"file": (fname, raw, "audio/wav")},
                          timeout=30)
        r.raise_for_status()
        body = r.json()
        details.append({
            "file": fname,
            "expected": label,
            "predicted": body["label"],
            "confidence": body["confidence"],
            "ok": body["label"] == label,
        })

    passed = sum(d["ok"] for d in details)
    total = len(details)
    required = total if a.min_pass is None else a.min_pass
    result = {"passed": passed, "total": total, "required": required, "details": details}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    for d in details:
        mark = "OK  " if d["ok"] else "FAIL"
        print(f"{mark} {d['file']}: expected={d['expected']} "
              f"predicted={d['predicted']} ({d['confidence']})")
    print(f"passed {passed}/{total}, required {required}")
    sys.exit(0 if passed >= required else 1)


if __name__ == "__main__":
    main()
