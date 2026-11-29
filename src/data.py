"""Завантаження Speech Commands і перетворення аудіо на Mel-спектрограми."""
import os
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

SR = 16000

_mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=512, hop_length=160, n_mels=64)
_to_db = torchaudio.transforms.AmplitudeToDB()


def waveform_to_features(w: torch.Tensor) -> torch.Tensor:
    """(1, T) waveform 16 кГц -> (1, 64, 101) log-Mel спектрограма."""
    if w.shape[1] < SR:
        w = F.pad(w, (0, SR - w.shape[1]))
    w = w[:, :SR]
    return _to_db(_mel(w))


def read_wav(path) -> torch.Tensor:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(audio.T).mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    return w


def load_split(data_dir: str, subset: str, classes: list[str]):
    """Повертає (X, y) для підмножини training / validation / testing."""
    os.makedirs(data_dir, exist_ok=True)
    ds = torchaudio.datasets.SPEECHCOMMANDS(data_dir, download=True, subset=subset)
    X, y = [], []
    for p in ds._walker:
        label = Path(p).parent.name
        if label not in classes:
            continue
        X.append(waveform_to_features(read_wav(p)))
        y.append(classes.index(label))
    return torch.stack(X), torch.tensor(y)
