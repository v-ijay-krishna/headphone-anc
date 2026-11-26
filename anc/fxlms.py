"""Adaptive algorithms: LMS system identification and Filtered-x NLMS ANC.

Sign convention (matches the Simulink diagram):
    d(n)  = noise reaching the ear through the primary path, P * x
    y(n)  = controller output, W * x_ref        (sent to the driver)
    e(n)  = d(n) - (S * y)(n)                   (acoustic residual: what the ear hears)
    e_mic = e(n) + error-mic self-noise         (what the algorithm measures)
    x_ref = x(n) + reference-mic self-noise     (what the algorithm sees)
The "-1" in the diagram is the minus sign here: the driver plays anti-noise.
"""
import numpy as np
from scipy import signal


def identify_secondary_path(s_true, n_taps=64, seconds=2.0, fs=16_000, mu=0.5, seed=7, mic_noise=1e-3):
    """Offline calibration, as a headphone does at power-up: play white noise
    through the driver, record the error mic, and let NLMS learn S(z).
    Returns the estimate s_hat and the learning curve (squared error)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    u = rng.standard_normal(n)
    r = np.convolve(u, s_true)[:n] + mic_noise * rng.standard_normal(n)
    s_hat = np.zeros(n_taps)
    buf = np.zeros(n_taps)
    err = np.empty(n)
    for k in range(n):
        buf[1:] = buf[:-1]
        buf[0] = u[k]
        e = r[k] - s_hat @ buf
        s_hat += mu * e * buf / (buf @ buf + 1e-6)
        err[k] = e * e
    return s_hat, err


def fxlms(x, p, s, s_hat, n_taps=128, mu=0.05, leak=0.0, mic_noise=1e-3, ref_noise=None, seed=3, enable_at=0, band_limit_hz=None, fs=16_000):
    """Feedforward Filtered-x NLMS active noise control.

    x      : reference-mic signal (noise outside the cup)
    p, s   : true primary / secondary path impulse responses (the "plant")
    s_hat  : the controller's estimate of s (from identify_secondary_path)
    enable_at : sample index where ANC switches on (before it, W stays 0 and
                the ear hears the passive-only noise), handy for before/after demos.
    mic_noise / ref_noise : self-noise of the error / reference microphones,
                as a fraction of the outside noise level (ref_noise defaults to mic_noise).
    band_limit_hz : if set, the reference is low-pass filtered (2nd-order
                Butterworth) before the controller, so the anti-noise only covers
                the band where ANC helps and does not inject high-frequency hiss.
    Returns dict with d (ear, ANC off), e (ear, ANC on, acoustic), e_mic
    (measured), y (anti-noise) and w.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    d = np.convolve(x, p)[:n]                      # noise at the ear, ANC off
    if ref_noise is None:
        ref_noise = mic_noise
    x_ref = x + ref_noise * rng.standard_normal(n)  # what the outside mic delivers
    if band_limit_hz:
        b, a = signal.butter(2, band_limit_hz, fs=fs)
        x_ref = signal.lfilter(b, a, x_ref)
    L, Ls, Lh = n_taps, len(s), len(s_hat)
    w = np.zeros(L)
    xbuf = np.zeros(L)                             # recent x for W
    ybuf = np.zeros(Ls)                            # recent y for the true S
    xsbuf = np.zeros(Lh)                           # recent x for S_hat
    fxbuf = np.zeros(L)                            # recent filtered-x
    e = np.empty(n)
    e_mic = np.empty(n)
    y_out = np.empty(n)
    diverged = False
    for k in range(n):
        xbuf[1:] = xbuf[:-1]; xbuf[0] = x_ref[k]
        y = w @ xbuf                               # anti-noise sample
        ybuf[1:] = ybuf[:-1]; ybuf[0] = y
        e[k] = d[k] - s @ ybuf                     # acoustic residual at the ear
        e_mic[k] = e[k] + mic_noise * rng.standard_normal()
        xsbuf[1:] = xsbuf[:-1]; xsbuf[0] = x_ref[k]
        fx = s_hat @ xsbuf                         # x filtered by S_hat
        fxbuf[1:] = fxbuf[:-1]; fxbuf[0] = fx
        if k >= enable_at:
            w = (1 - leak) * w + mu * e_mic[k] * fxbuf / (fxbuf @ fxbuf + 1e-6)
        y_out[k] = y
        if not np.isfinite(e[k]) or abs(e[k]) > 1e3:
            diverged = True
            e[k:] = np.nan
            e_mic[k:] = np.nan
            y_out[k:] = np.nan
            break
    return {"d": d, "e": e, "e_mic": e_mic, "y": y_out, "w": w, "diverged": diverged}
