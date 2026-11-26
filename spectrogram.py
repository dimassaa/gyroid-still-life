"""Spectrogram cover art for out/gyroid.wav, drawn with numpy only.

    .venv/bin/python spectrogram.py
"""
from __future__ import annotations

import wave

import numpy as np

from ray import write_png

W, H = 1200, 400
N_FFT = 4096
HOP = 512
FMAX = 10500.0


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        frames = w.readframes(w.getnframes())
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        return data.reshape(-1, w.getnchannels())


def main() -> None:
    mono = read_wav("out/gyroid.wav").mean(axis=1)
    win = np.hanning(N_FFT).astype(np.float32)
    cols = 1 + (len(mono) - N_FFT) // HOP
    spec = np.empty((cols, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(cols):
        chunk = mono[i * HOP:i * HOP + N_FFT] * win
        spec[i] = np.abs(np.fft.rfft(chunk))

    freqs = np.fft.rfftfreq(N_FFT, 1.0 / 48000)
    keep = freqs <= FMAX
    spec = spec[:, keep]
    # Log-frequency resampling so the bass does not hog the frame.
    bins = np.geomspace(40.0, FMAX, H)
    idx = np.searchsorted(freqs[keep], bins)
    img = spec[:, np.clip(idx, 0, spec.shape[1] - 1)].T[::-1]

    # Log compression keeps the bass from saturating the frame while still
    # showing the quiet tail of the reverb.
    ref = np.percentile(img, 99.7) + 1e-9
    s = np.log1p(img / ref * 9.0)
    s = (s / (np.log1p(9.0) * 1.05)).clip(0.0, 1.0) ** 0.9
    db = s[:, np.linspace(0, cols - 1, W).astype(int)]

    # Palette: near-black -> deep indigo -> cyan -> warm white.
    stops = np.array([0.0, 0.30, 0.62, 0.85, 1.0])
    colors = np.array([
        [0.02, 0.02, 0.05],
        [0.10, 0.10, 0.30],
        [0.18, 0.55, 0.72],
        [0.95, 0.72, 0.38],
        [1.00, 0.98, 0.92],
    ])
    out = np.stack([np.interp(db, stops, colors[:, c]) for c in range(3)], -1)
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    write_png("out/gyroid_spectrogram.png", out)
    print("wrote out/gyroid_spectrogram.png")


if __name__ == "__main__":
    main()
