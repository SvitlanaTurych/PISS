"""Добирає еталонні зразки під конкретну навчену модель.
З ТЕСТОВОЇ вибірки Speech Commands для кожного класу обирається зразок, який модель
розпізнає правильно з НАЙБІЛЬШОЮ впевненістю (стійкий до дрібних змін між запусками навчання).
Запуск з кореня проєкту: PYTHONPATH=. python scripts/curate_samples.py --model-dir artifacts
"""
import argparse
import io
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from pick_samples import URL, collect

from src.data import SR, waveform_to_features
from src.model import SmallCNN


def predict(model, data: bytes):
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    w = torch.from_numpy(audio.T).mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    with torch.inference_mode():
        probs = torch.softmax(model(waveform_to_features(w).unsqueeze(0)), 1)[0]
    i = int(probs.argmax())
    return i, float(probs[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--min-confidence", type=float, default=0.9)
    ap.add_argument("--buffer", type=int, default=300)
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()

    mdir = Path(a.model_dir)
    labels = json.loads((mdir / "labels.json").read_text())
    model = SmallCNN(len(labels))
    model.load_state_dict(torch.load(mdir / "model.pt", map_location="cpu"))
    model.eval()

    buf, test_list = collect(a.url, labels, a.buffer)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for c in labels:
        best = None
        for name, data in buf[c]:
            if name not in test_list:
                continue
            i, conf = predict(model, data)
            if labels[i] == c and conf >= a.min_confidence and (best is None or conf > best[0]):
                best = (conf, name, data)
        if best is None:
            raise SystemExit(
                f"Для класу {c} немає зразка з впевненістю >= {a.min_confidence}. "
                "Спробуйте нижчий поріг (--min-confidence 0.8)."
            )
        (out / f"{c}.wav").write_bytes(best[2])
        expected[f"{c}.wav"] = c
        print(f"{c}: {best[1]} (впевненість {best[0]:.3f})")
    (out / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print("Готово:", out)


if __name__ == "__main__":
    main()