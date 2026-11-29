"""Latency: серверна (latency_ms з відповіді) і клієнтська (end-to-end).
Запуск: python scripts/benchmark.py --url http://localhost:8000 --out metrics/latency.json
"""
import argparse
import json
import os
import statistics
import time

import requests


def stats(v):
    v = sorted(v)
    return {
        "mean": round(statistics.mean(v), 2),
        "p50": round(v[len(v) // 2], 2),
        "p95": round(v[min(len(v) - 1, int(len(v) * 0.95))], 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--file", default="samples/yes.wav")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    url = a.url.rstrip("/")
    if not url.endswith("/predict"):
        url += "/predict"

    with open(a.file, "rb") as f:
        raw = f.read()
    session = requests.Session()

    def call():
        t = time.perf_counter()
        r = session.post(url, files={"file": ("a.wav", raw, "audio/wav")}, timeout=30)
        r.raise_for_status()
        return (time.perf_counter() - t) * 1000, r.json()["latency_ms"]

    for _ in range(a.warmup):
        call()
    client, server = [], []
    for _ in range(a.n):
        c, s = call()
        client.append(c)
        server.append(s)

    result = {"requests": a.n, "server_ms": stats(server), "client_ms": stats(client)}
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
