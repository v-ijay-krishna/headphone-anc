"""Synthetic noise scenarios (all generated here, no recordings).

Each returns the noise as heard at the OUTSIDE (reference) microphone.
"""
import numpy as np
from scipy import signal

from .paths import FS


def _shaped(rng, n, lo, hi, fs=FS, order=4):
    b, a = signal.butter(order, [lo, hi], btype="band", fs=fs)
    x = signal.lfilter(b, a, rng.standard_normal(n))
    return x / np.std(x)


def airplane_cabin(seconds=12.0, fs=FS, seed=0):
    """Broadband low-frequency rumble (20-500 Hz) plus engine tones at a
    fundamental near 95 Hz and its harmonics, with slow pitch drift."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    rumble = _shaped(rng, n, 20, 500)
    f0 = 95 + 1.5 * np.sin(2 * np.pi * 0.07 * t)          # slow drift
    phase = 2 * np.pi * np.cumsum(f0) / fs
    tones = sum(a * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
                for k, a in [(1, 1.0), (2, 0.6), (3, 0.35)])
    hiss = 0.15 * _shaped(rng, n, 1000, 6000)              # air-vent hiss
    x = 0.8 * rumble + 0.7 * tones + hiss
    return x / np.std(x)


def engine_hum(seconds=12.0, fs=FS, seed=1):
    """Tonal noise: an engine idling near 120 Hz with harmonics. Real engines
    are never perfectly steady, so the speed wobbles by about +/-2 Hz."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    f0 = 120 + 2.0 * np.sin(2 * np.pi * 0.15 * t) + 0.8 * np.sin(2 * np.pi * 0.43 * t + 1.0)
    phase = 2 * np.pi * np.cumsum(f0) / fs
    x = sum(a * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
            for k, a in [(1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)])
    x = x + 0.05 * rng.standard_normal(n)
    return x / np.std(x)


def office_broadband(seconds=12.0, fs=FS, seed=2):
    """Broadband noise up to 6 kHz (HVAC + chatter-like spectrum). Shows the
    known limit of ANC: high frequencies are left to the passive ear cup."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = 0.7 * _shaped(rng, n, 50, 400) + 0.7 * _shaped(rng, n, 400, 6000)
    return x / np.std(x)


SCENARIOS = {
    "airplane_cabin": airplane_cabin,
    "engine_hum": engine_hum,
    "office_broadband": office_broadband,
}
