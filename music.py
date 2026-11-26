"""A 40-second ambient loop synthesised from scratch with numpy.

The scene in ray.py is a still life, so the soundtrack is a slow 60 BPM
lattice of glassy plucks over a warm pad, with a soft pulse underneath.
Everything is additive/subtractive DSP written out as a 16-bit WAV.

    .venv/bin/python music.py            # -> out/gyroid.wav
"""
from __future__ import annotations

import os
import struct

import numpy as np

SR = 48000
BPM = 60.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT

# A minor -> F major -> C major -> G major, two bars each.
CHORDS = [
    ("Am", [57, 60, 64, 69]),
    ("F",  [53, 57, 60, 65]),
    ("C",  [48, 55, 64, 67]),
    ("G",  [55, 59, 62, 67]),
]
CHORD_LEN = 2 * BAR
TOTAL = len(CHORDS) * CHORD_LEN
TAIL = 5.0
N = int((TOTAL + TAIL) * SR)


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def t_axis(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR), dtype=np.float32) / SR


def adsr(n: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """Linear attack, exponential decay to a sustain level, linear release."""
    a_n, d_n = max(1, int(a * SR)), max(1, int(d * SR))
    s_n = max(0, n - a_n - d_n)
    env = np.concatenate([
        np.linspace(0.0, 1.0, a_n, dtype=np.float32),
        s + (1.0 - s) * np.exp(-np.linspace(0.0, 4.0, d_n, dtype=np.float32)),
        np.full(s_n, s, dtype=np.float32),
    ])[:n]
    r_n = min(int(r * SR), n)
    if r_n:
        env[-r_n:] *= np.linspace(1.0, 0.0, r_n, dtype=np.float32) ** 1.5
    return env


def add(buf: np.ndarray, start: float, sig: np.ndarray, pan: float = 0.0,
        gain: float = 1.0) -> None:
    i = int(start * SR)
    if i >= len(buf):
        return
    sig = sig[: len(buf) - i]
    l = np.sqrt(0.5 * (1.0 - pan))
    r = np.sqrt(0.5 * (1.0 + pan))
    buf[i:i + len(sig), 0] += sig * gain * l
    buf[i:i + len(sig), 1] += sig * gain * r


def pad_note(freq: float, dur: float) -> np.ndarray:
    """Three slightly detuned harmonic stacks; a poor man's analog pad."""
    t = t_axis(dur)
    out = np.zeros_like(t)
    for cents, amp in ((-7.0, 0.5), (0.0, 0.7), (6.0, 0.5)):
        f = freq * 2.0 ** (cents / 1200.0)
        for h, ha in ((1, 1.0), (2, 0.32), (3, 0.16), (4, 0.07)):
            out += amp * ha * np.sin(2 * np.pi * f * h * t + h * 1.7)
    vib = 1.0 + 0.0015 * np.sin(2 * np.pi * 0.23 * t)
    return out * vib / 3.2


def pluck(freq: float, dur: float = 1.4) -> np.ndarray:
    """FM bell with a fast decay: the arpeggio voice."""
    t = t_axis(dur)
    env = np.exp(-t * 5.5) * (1.0 - np.exp(-t * 220.0))
    mod = np.sin(2 * np.pi * freq * 2.01 * t) * 1.6 * np.exp(-t * 9.0)
    return np.sin(2 * np.pi * freq * t + mod) * env


def bass_note(freq: float, dur: float) -> np.ndarray:
    t = t_axis(dur)
    env = adsr(len(t), 0.01, 0.12, 0.55, 0.25)
    sig = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)
    return sig * env


def kick(dur: float = 0.55) -> np.ndarray:
    t = t_axis(dur)
    freq = 42.0 + 70.0 * np.exp(-t * 22.0)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 7.0)
    click = (np.random.default_rng(7).random(len(t)) - 0.5) * np.exp(-t * 120.0) * 0.25
    return body + click


def hat(dur: float = 0.09, seed: int = 1) -> np.ndarray:
    t = t_axis(dur)
    noise = np.random.default_rng(seed).random(len(t)) - 0.5
    # Crude high-pass: difference the noise to tilt it bright.
    hp = np.diff(noise, prepend=0.0)
    return hp * np.exp(-t * 70.0) * 0.9


def snare(dur: float = 0.35, seed: int = 3) -> np.ndarray:
    t = t_axis(dur)
    noise = np.random.default_rng(seed).random(len(t)) - 0.5
    body = np.sin(2 * np.pi * 185.0 * t) * np.exp(-t * 18.0)
    return noise * np.exp(-t * 26.0) * 0.8 + body * 0.5


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    """One-pole low pass applied in the frequency domain.

    H(z) = (1-a)/(1-a z^-1) is evaluated directly on the rFFT bins, which
    avoids a 1.7M-iteration Python loop and matches the IIR steady state.
    """
    a = np.exp(-2 * np.pi * cutoff / SR)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    h = (1.0 - a) / (1.0 - a * np.exp(-2j * np.pi * f / SR))
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(x[:, ch]) * h, len(x))
    return out.astype(np.float32)


def delay_stereo(x: np.ndarray, dtime: float, fb: float, mix: float) -> np.ndarray:
    """Ping-pong delay: repeats alternate between the two channels."""
    n = int(dtime * SR)
    y = x.copy()
    for i in range(n, len(x)):
        y[i, 0] += y[i - n, 1] * fb
        y[i, 1] += y[i - n, 0] * fb
    return x * (1.0 - mix) + y * mix


def reverb(x: np.ndarray, decay: float = 2.6, wet: float = 0.42,
           seed: int = 11) -> np.ndarray:
    """Stereo convolution reverb with an exponentially decaying noise tail."""
    rng = np.random.default_rng(seed)
    n = int(decay * SR)
    t = np.arange(n, dtype=np.float32) / SR
    out = np.empty_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 3.6)
        # Roll off the top end of the tail; bright reverb sounds synthetic.
        ir = np.convolve(ir, np.ones(24, dtype=np.float32) / 24, mode="same")
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        size = 1 << (len(x) + n).bit_length()
        wet_ch = np.fft.irfft(np.fft.rfft(x[:, ch], size) * np.fft.rfft(ir, size), size)
        out[:, ch] = wet_ch[: len(x)]
    return x * (1.0 - wet) + out * wet * 0.9


def build() -> np.ndarray:
    buf = np.zeros((N, 2), dtype=np.float32)
    rng = np.random.default_rng(2024)

    # ---- pads: one chord per eight seconds, overlapping releases
    for ci, (_, notes) in enumerate(CHORDS):
        start = ci * CHORD_LEN
        for j, m in enumerate(notes):
            sig = pad_note(hz(m), CHORD_LEN + 2.4)
            sig *= adsr(len(sig), 2.2, 1.5, 0.72, 2.4)
            add(buf, start, sig, pan=(-0.55 + 0.37 * j), gain=0.20)

    # ---- arpeggio: sixteenths through the chord tones, two octaves up
    step = BEAT / 4
    for ci, (_, notes) in enumerate(CHORDS):
        start = ci * CHORD_LEN
        pattern = [0, 2, 1, 3, 2, 1, 3, 2]
        for k in range(int(CHORD_LEN / step)):
            m = notes[pattern[k % len(pattern)]] + 12
            if k % 8 == 7:
                m += 12
            add(buf, start + k * step, pluck(hz(m)), pan=0.45 * np.sin(k * 0.9),
                gain=0.115 * (0.75 + 0.25 * rng.random()))

    # ---- bass: root on the first and third beat of every bar
    for ci, (_, notes) in enumerate(CHORDS):
        start = ci * CHORD_LEN
        root = notes[0] - 24
        for bar in range(2):
            add(buf, start + bar * BAR, bass_note(hz(root), BEAT * 1.6), gain=0.30)
            add(buf, start + bar * BAR + 2 * BEAT, bass_note(hz(root), BEAT * 1.2), gain=0.22)

    # ---- pulse: kick on the downbeat, hats on the offbeat eighths
    for bar in range(int(TOTAL / BAR)):
        start = bar * BAR
        add(buf, start, kick(), gain=0.42)
        if bar % 4 == 3:
            add(buf, start + 2 * BEAT, snare(), gain=0.16, pan=0.1)
        for e in range(4):
            add(buf, start + (2 * e + 1) * BEAT / 2, hat(seed=e + bar), gain=0.055,
                pan=-0.3 if e % 2 else 0.3)

    # ---- sidechain: duck the sustained layer under every kick
    duck = np.ones(N, dtype=np.float32)
    for bar in range(int(TOTAL / BAR)):
        i = int(bar * BAR * SR)
        seg = np.arange(min(N - i, int(0.45 * SR)), dtype=np.float32) / SR
        duck[i:i + len(seg)] *= 1.0 - 0.35 * np.exp(-seg * 9.0)
    buf *= duck[:, None]

    buf = delay_stereo(buf, BEAT * 0.75, 0.32, 0.22)
    buf = reverb(buf)
    buf = lowpass(buf, 11000.0)

    # Fade in/out and gentle saturation.
    fade = np.ones(N, dtype=np.float32)
    fi, fo = int(2.5 * SR), int(5.0 * SR)
    fade[:fi] = np.linspace(0.0, 1.0, fi, dtype=np.float32)
    fade[-fo:] = np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 2
    buf *= fade[:, None]

    peak = np.max(np.abs(buf)) + 1e-9
    buf = np.tanh(buf / peak * 1.25) * 0.89
    return buf.astype(np.float32)


def write_wav(path: str, stereo: np.ndarray) -> None:
    data = np.clip(stereo, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    n = pcm.shape[0]
    header = (b"RIFF" + struct.pack("<I", 36 + n * 4) + b"WAVE"
              + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, SR, SR * 4, 4, 16)
              + b"data" + struct.pack("<I", n * 4))
    with open(path, "wb") as f:
        f.write(header)
        f.write(pcm.tobytes())


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    audio = build()
    write_wav("out/gyroid.wav", audio)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    print(f"wrote out/gyroid.wav  {len(audio) / SR:.1f}s  peak {peak:.3f}  rms {rms:.3f}")
