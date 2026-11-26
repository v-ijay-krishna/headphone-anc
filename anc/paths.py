"""Acoustic models of an over-ear ANC headphone.

A feedforward ANC headphone has two acoustic paths that matter:

* Primary path P(z): outside noise travelling from the reference (outside)
  microphone, through/around the ear cup, to the error microphone at the ear.
  The cup itself is a passive barrier: it blocks high frequencies well but
  leaks low frequencies (rumble, engine hum). That is why ANC is needed.

* Secondary path S(z): the anti-noise travelling from the DSP output through
  the DAC, the small driver (speaker) inside the cup, the air in the cup, and
  back through the error microphone and ADC. It adds delay and colouring, and
  the controller must know it: this is the "filtered-x" in FxLMS.

Both are modelled as FIR impulse responses built from simple, physically
motivated filters. They are illustrative models, not measurements of a real
product.
"""
import numpy as np
from scipy import signal

FS = 16_000  # sample rate (Hz). ANC only needs to work below ~1-2 kHz.


def _impulse(b, a, n):
    imp = np.zeros(n)
    imp[0] = 1.0
    return signal.lfilter(b, a, imp)


def primary_path(fs=FS, n_taps=96, delay=12):
    """Outside mic -> ear. Passive ear-cup isolation, roughly like a real
    over-ear cup: bass leaks through (about -6 dB below 300 Hz) while the
    cushions block highs (about -30 to -40 dB above 2 kHz). Modelled as a
    2nd-order low-pass leak at 400 Hz plus a small broadband path, a mild cup
    resonance near 180 Hz, and `delay` samples (0.75 ms) of acoustic delay."""
    b, a = signal.butter(2, 400, fs=fs)
    leak = _impulse(b, a, n_taps)
    w0 = 2 * np.pi * 180 / fs
    r = 0.9
    res = _impulse([1, -r * np.cos(w0)], [1, -2 * r * np.cos(w0), r * r], n_taps)
    impulse = np.zeros(n_taps); impulse[0] = 1.0
    h = 0.5 * np.convolve(leak, impulse + 0.08 * res)[:n_taps] + 0.012 * impulse
    return np.concatenate([np.zeros(delay), h])[:n_taps]


def secondary_path(fs=FS, n_taps=64, delay=3):
    """DSP output -> driver -> cup air -> error mic. A small driver cannot make
    very low bass (high-pass at 60 Hz), rolls off above ~4 kHz, and the
    converters + driver add `delay` samples of latency (~0.19 ms)."""
    bh, ah = signal.butter(2, 60, btype="high", fs=fs)
    bl, al = signal.butter(2, 4000, fs=fs)
    h = _impulse(np.convolve(bh, bl), np.convolve(ah, al), n_taps)
    h = 0.9 * h / np.max(np.abs(h))
    return np.concatenate([np.zeros(delay), h])[:n_taps]


def freq_response_db(h, fs=FS, n=4096):
    w, H = signal.freqz(h, worN=n, fs=fs)
    return w, 20 * np.log10(np.abs(H) + 1e-12)
