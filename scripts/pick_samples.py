"""Вибір еталонних зразків із ТЕСТОВОЇ вибірки Speech Commands (testing_list.txt).
Архіви читаються потоком, датасет на диск не зберігається (потрібен лише Python 3).

    python scripts/pick_samples.py              # samples/yes.wav, no.wav, up.wav, down.wav
    python scripts/pick_samples.py --offset 1   # взяти інші зразки (якщо перші модель не впізнала)
"""
import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

# http, а не https: сертифікат хоста download.tensorflow.org не збігається з його іменем;
# саме цю адресу використовує й torchaudio.
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def norm(name: str) -> str:
    return name.removeprefix("./")


def collect(url: str, classes: list[str], buffer: int):
    """Читає архів потоком: повертає (зразки по класах, множина файлів тестової вибірки)."""
    buf = {c: [] for c in classes}
    test_list = None
    print("Читаю архів потоком (~2,3 ГБ), це може тривати кілька хвилин...")
    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = norm(m.name)
            if name == "testing_list.txt":
                test_list = set(tf.extractfile(m).read().decode().split())
            else:
                cls = name.split("/")[0]
                if cls in buf and name.endswith(".wav") and len(buf[cls]) < buffer:
                    buf[cls].append((name, tf.extractfile(m).read()))
            if test_list is not None and all(len(v) >= buffer for v in buf.values()):
                break
    if test_list is None:
        raise SystemExit("testing_list.txt не знайдено в архіві")
    return buf, test_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["yes", "no", "up", "down"])
    ap.add_argument("--out", default="samples")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--buffer", type=int, default=300)
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()

    buf, test_list = collect(a.url, a.classes, a.buffer)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for c in a.classes:
        cands = [x for x in buf[c] if x[0] in test_list]
        if len(cands) <= a.offset:
            raise SystemExit(f"Недостатньо тестових зразків для класу {c}; збільште --buffer")
        name, data = cands[a.offset]
        (out / f"{c}.wav").write_bytes(data)
        expected[f"{c}.wav"] = c
        print(f"{c}: {name}")
    (out / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print("Готово:", out)


if __name__ == "__main__":
    main()