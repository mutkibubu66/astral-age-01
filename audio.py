#!/usr/bin/env python3
"""Synthesize original 80s New Age synth-pad audio for 'Astral Age'.
60 s stereo 44.1 kHz WAV. Layered detuned pads + gentle pentatonic
arpeggio + soft shimmer. No samples, no borrowed music.
"""
import math
import struct
import wave

import numpy as np

SR = 44100
DUR = 60.0
N = int(SR * DUR)
t = np.arange(N) / SR

# Chord progression: 4 chords x 15 s — Am9, Fmaj7, Cmaj7, Gadd9
CHORDS = [
    [110.00, 130.81, 164.81, 196.00, 246.94],   # A2 C3 E3 G3 B3
    [87.31, 130.81, 174.61, 220.00, 261.63],    # F2 C3 F3 A3 C4
    [130.81, 164.81, 196.00, 246.94, 293.66],   # C3 E3 G3 B3 D4
    [98.00, 146.83, 196.00, 220.00, 293.66],    # G2 D3 G3 A3 D4
]

out = np.zeros(N, dtype=np.float64)

# --- Pads: each chord tone as detuned sine pair + soft triangle harmonic ---
for ci, chord in enumerate(CHORDS):
    start = int(ci * 15 * SR)
    end = min(N, int((ci + 1) * 15 * SR) + int(2.0 * SR))
    seg = np.arange(end - start) / SR
    # slow attack / release envelope over the 15 s block (+2 s tail)
    env = np.minimum(1.0, seg / 3.0) * np.minimum(
        1.0, np.maximum(0.0, (end - start) / SR - seg) / 2.0)
    env = env ** 1.5
    lfo = 0.85 + 0.15 * np.sin(2 * math.pi * 0.07 * seg + ci)
    for f in chord:
        for det in (-1.0015, 1.0015):
            out[start:end] += 0.055 * env * lfo * np.sin(
                2 * math.pi * f * det * seg)
        # soft 2nd harmonic, quieter
        out[start:end] += 0.018 * env * np.sin(2 * math.pi * f * 2 * seg)

# --- Gentle pentatonic arpeggio plucks ---
PENTA = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33]
rng = np.random.default_rng(11)
step = 0.5
for k in range(int(DUR / step)):
    f = PENTA[rng.integers(0, len(PENTA))]
    # walk mostly upward, sometimes down
    s0 = int(k * step * SR)
    s1 = min(N, s0 + int(1.8 * SR))
    seg = np.arange(s1 - s0) / SR
    env = np.exp(-seg * 2.2) * np.minimum(1.0, seg / 0.01)
    tone = (np.sin(2 * math.pi * f * seg)
            + 0.35 * np.sin(2 * math.pi * f * 2 * seg)
            + 0.12 * np.sin(2 * math.pi * f * 3 * seg))
    out[s0:s1] += 0.10 * env * tone

# --- Soft shimmer: slow filtered noise ---
noise = rng.normal(0, 1, N)
# crude lowpass: moving average over ~400 samples
kernel = np.ones(400) / 400
shimmer = np.convolve(noise, kernel, mode='same')
shimmer /= np.max(np.abs(shimmer)) + 1e-9
out += 0.02 * shimmer * (0.7 + 0.3 * np.sin(2 * math.pi * 0.05 * t))

# --- Final swell in the last 4 s, gentle fade-out ---
tail = np.ones(N)
tail[-int(4 * SR):] = np.linspace(1.0, 0.0, int(4 * SR)) ** 1.5
out *= tail

# Normalize to -3 dB peak, stereo with a slow width wobble
peak = np.max(np.abs(out))
out /= peak
out *= 0.707
wob = 0.02 * np.sin(2 * math.pi * 0.11 * t)
left = out * (1 - wob)
right = out * (1 + wob)
stereo = np.stack([left, right], axis=1)
pcm = (np.clip(stereo, -1, 1) * 32767).astype('<i2')

with wave.open('pad.wav', 'wb') as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(pcm.tobytes())
print('pad.wav written:', N / SR, 's')
