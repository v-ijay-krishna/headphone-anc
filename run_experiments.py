"""Runs every experiment and writes figures/, audio/ and results/metrics.json.

    python run_experiments.py        (about 1-2 minutes)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy import signal
from scipy.io import wavfile

from anc.paths import FS, primary_path, secondary_path, freq_response_db
from anc.noise import SCENARIOS, engine_hum, airplane_cabin
from anc.fxlms import identify_secondary_path, fxlms

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG, AUD, RES = (os.path.join(ROOT, d) for d in ("figures", "audio", "results"))
for d in (FIG, AUD, RES):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
C_OFF, C_ON, C_OUT = "#9aa0a6", "#0b7a75", "#c2410c"

SECONDS, ON_AT = 12.0, 2.0          # ANC switches on at t = 2 s
MU, TAPS, BAND = 0.01, 256, 1000   # step size, controller length, band limit (Hz)
EVAL = slice(int(-4 * FS), None)    # measure on the last 4 s (converged)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


def band_power(f, pxx, lo, hi):
    m = (f >= lo) & (f < hi)
    return np.trapezoid(pxx[m], f[m])


def psd(x):
    return signal.welch(x, fs=FS, nperseg=4096)


def smoothed_power_db(x, win_s=0.05):
    w = int(win_s * FS)
    k = np.ones(w) / w
    return db(np.convolve(np.nan_to_num(x) ** 2, k, mode="same"))


def convergence_time(e, d, on_at, target_db=10.0, win_s=0.25, hold_s=0.5):
    """Seconds after switch-on until the ear hears at least `target_db` less
    noise (power ratio smoothed over 250 ms) and stays there for 0.5 s."""
    red = smoothed_power_db(d, win_s) - smoothed_power_db(e, win_s)
    i0, hold = int(on_at * FS), int(hold_s * FS)
    ok = red[i0:] >= target_db
    run = np.convolve(ok.astype(float), np.ones(hold), mode="valid")
    hit = np.where(run >= hold)[0]
    return float(hit[0] / FS) if len(hit) else float("nan")


MIC_NOISE = 0.01   # microphone self-noise, about -40 dB re the outside noise


p, s = primary_path(), secondary_path()
s_hat, id_err = identify_secondary_path(s)
metrics = {"mic_noise_rel": MIC_NOISE, "band_limit_hz": BAND, "fs_hz": FS, "controller_taps": TAPS, "mu": MU,
           "secondary_path_id_error_db": float(db(np.sum((s_hat - s) ** 2) / np.sum(s ** 2)))}

# ---------- 1. system diagram ----------
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off"); ax.grid(False)
def box(x, y, w, h, t, fc="#f3f4f6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=fc, ec="#374151", lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10)
def arrow(x1, y1, x2, y2, c="#374151", t=None, tx=0, ty=0.12):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
    if t: ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, t, ha="center", fontsize=9.5, color=c)
box(0.2, 3.0, 1.6, 0.8, "Outside noise")
box(2.4, 3.0, 1.7, 0.8, "Reference mic\n(outside cup)")
box(5.0, 3.0, 2.2, 0.8, "Primary path P(z)\near-cup leakage", fc="#fde7d9")
box(8.0, 1.9, 1.8, 1.1, "Error mic\nat the ear\nΣ", fc="#e7f3f2")
box(3.05, 1.4, 1.35, 0.8, "Controller\nW(z)", fc="#e7f3f2")
box(5.0, 1.4, 2.2, 0.8, "Secondary path S(z)\nDAC · driver · ADC", fc="#fde7d9")
box(2.4, 0.1, 1.7, 0.8, "Ŝ(z) model")
box(5.0, 0.1, 2.2, 0.8, "NLMS update", fc="#e7f3f2")
arrow(1.8, 3.4, 2.4, 3.4)
arrow(4.1, 3.4, 5.0, 3.4, t="x(n)")
arrow(7.2, 3.4, 8.5, 3.0, c=C_OUT, t="d(n)", tx=0.25)
arrow(3.72, 3.0, 3.72, 2.2)
arrow(2.65, 3.0, 2.65, 0.9)
arrow(4.4, 1.8, 5.0, 1.8, c=C_ON)
ax.text(4.7, 2.28, "y(n) anti-noise", ha="center", fontsize=9.5, color=C_ON)
arrow(7.2, 1.8, 8.0, 2.2, c=C_ON)
ax.text(7.72, 1.72, "−", fontsize=14, color=C_ON, ha="center")
arrow(4.1, 0.5, 5.0, 0.5)
ax.text(4.55, 0.62, "x′(n)", ha="center", fontsize=9.5)
arrow(8.9, 1.9, 8.9, 0.5, c="#6d28d9"); arrow(8.9, 0.5, 7.2, 0.5, c="#6d28d9")
ax.text(8.05, 0.62, "e(n)", ha="center", fontsize=9.5, color="#6d28d9")
arrow(6.1, 0.9, 4.2, 1.4, c="#6d28d9")
ax.text(5.55, 1.07, "update W", fontsize=9.5, color="#6d28d9")
ax.set_title("Feedforward ANC headphone with Filtered-x NLMS", fontsize=12, loc="left")
fig.savefig(os.path.join(FIG, "01_system_diagram.png"), bbox_inches="tight"); plt.close(fig)

# ---------- 2. acoustic paths ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for h, lab, c in [(p, "Primary path P (cup leakage)", C_OUT), (s, "Secondary path S (driver)", C_ON), (s_hat, "Estimated Ŝ", "k")]:
    f, H = freq_response_db(h)
    axs[0].semilogx(f[1:], H[1:], label=lab, color=c, ls="--" if lab.startswith("Est") else "-", lw=1.6)
axs[0].set(xlim=(20, 8000), ylim=(-60, 10), xlabel="Frequency (Hz)", ylabel="Magnitude (dB)", title="Frequency response")
axs[0].legend(fontsize=8.5)
n_show = 60
axs[1].stem(np.arange(n_show), p[:n_show], linefmt=C_OUT, markerfmt=" ", basefmt=" ", label="P")
axs[1].plot(np.arange(n_show), s[:n_show], color=C_ON, lw=2, label="S")
axs[1].plot(np.arange(n_show), s_hat[:n_show], "k--", lw=1, label="Ŝ")
axs[1].set(xlabel="Sample (1 sample = 62.5 µs)", title="Impulse responses (note S arrives before P)")
axs[1].legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "02_acoustic_paths.png")); plt.close(fig)

# ---------- 3. secondary path identification ----------
fig, ax = plt.subplots(figsize=(7, 3.2))
t = np.arange(len(id_err)) / FS
ax.plot(t, smoothed_power_db(np.sqrt(id_err), 0.02), color=C_ON)
ax.set(xlabel="Time (s)", ylabel="Error power (dB)", title="Calibration: learning Ŝ(z) with white noise (NLMS)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_secondary_path_id.png")); plt.close(fig)

# ---------- 4-6. scenarios ----------
runs = {}
for name, gen in SCENARIOS.items():
    x = gen(seconds=SECONDS)
    r = fxlms(x, p, s, s_hat, n_taps=TAPS, mu=MU, mic_noise=MIC_NOISE, band_limit_hz=BAND, enable_at=int(ON_AT * FS))
    runs[name] = (x, r)
    fx, Px = psd(x[EVAL]); _, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    m = {
        "diverged": bool(r["diverged"]),
        "anc_reduction_50_1000hz_db": float(db(band_power(fx, Pd, 50, 1000) / band_power(fx, Pe, 50, 1000))),
        "anc_reduction_1000_4000hz_db": float(db(band_power(fx, Pd, 1000, 4000) / band_power(fx, Pe, 1000, 4000))),
        "anc_reduction_total_db": float(db(np.mean(r["d"][EVAL] ** 2) / np.mean(r["e"][EVAL] ** 2))),
        "passive_cup_isolation_total_db": float(db(np.mean(x[EVAL] ** 2) / np.mean(r["d"][EVAL] ** 2))),
        "passive_plus_anc_total_db": float(db(np.mean(x[EVAL] ** 2) / np.mean(r["e"][EVAL] ** 2))),
        "time_to_10db_quieter_s": float(convergence_time(r["e"], r["d"], ON_AT)),
    }
    if name == "engine_hum":
        m["per_tone_reduction_db"] = {}
        for ftone in (120, 240, 360, 480):
            bw = 4 * (ftone // 120) + 4          # wobble grows with harmonic number
            m["per_tone_reduction_db"][str(ftone)] = float(db(band_power(fx, Pd, ftone - bw, ftone + bw) / band_power(fx, Pe, ftone - bw, ftone + bw)))
    metrics[name] = m

titles = {"airplane_cabin": "Airplane cabin", "engine_hum": "Engine hum (120 Hz + harmonics)", "office_broadband": "Office broadband"}
fig, axs = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True)
for ax, (name, (x, r)) in zip(axs, runs.items()):
    t = np.arange(len(x)) / FS
    ax.plot(t, smoothed_power_db(r["d"]), color=C_OFF, lw=1.2, label="At ear, ANC off (passive cup only)")
    ax.plot(t, smoothed_power_db(r["e"]), color=C_ON, lw=1.2, label="At ear, ANC on")
    ax.axvline(ON_AT, color="k", ls=":", lw=1)
    ax.text(ON_AT + 0.05, ax.get_ylim()[1] - 3, "ANC switched on", fontsize=8.5, va="top")
    ax.set(ylabel="Power (dB)", title=f"{titles[name]}: {metrics[name]['anc_reduction_50_1000hz_db']:.1f} dB less noise below 1 kHz")
axs[0].legend(fontsize=8.5, loc="lower left"); axs[-1].set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_convergence.png")); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (name, (x, r)) in zip(axs, runs.items()):
    f, Px = psd(x[EVAL]); _, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    ax.semilogx(f[1:], db(Px[1:]), color=C_OUT, lw=1, label="Outside the cup")
    ax.semilogx(f[1:], db(Pd[1:]), color=C_OFF, lw=1.2, label="At ear, passive only")
    ax.semilogx(f[1:], db(Pe[1:]), color=C_ON, lw=1.2, label="At ear, ANC on")
    ax.axvspan(50, 1000, color=C_ON, alpha=.06)
    ax.set(xlim=(20, 8000), ylim=(-140, -10), xlabel="Frequency (Hz)", title=titles[name])
axs[0].set_ylabel("PSD (dB/Hz)"); axs[0].legend(fontsize=8)
fig.suptitle("Where the noise goes: passive cup handles highs, ANC handles lows (shaded: 50 Hz-1 kHz)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "05_spectra.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
for (name, (x, r)), c in zip(runs.items(), ["#0b7a75", "#c2410c", "#6d28d9"]):
    f, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    att = signal.savgol_filter(db(Pd / Pe), 9, 2)
    ax.semilogx(f[1:], att[1:], color=c, lw=1.4, label=titles[name])
ax.axhline(0, color="k", lw=.8)
ax.set(xlim=(20, 8000), xlabel="Frequency (Hz)", ylabel="Extra attenuation from ANC (dB)", title="ANC attenuation vs frequency")
ax.legend(fontsize=8.5); fig.tight_layout(); fig.savefig(os.path.join(FIG, "06_attenuation.png")); plt.close(fig)

# ---------- 7. step-size sweep ----------
x = airplane_cabin(seconds=8.0, seed=10)
sweep = []
for mu in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3]:
    r = fxlms(x, p, s, s_hat, n_taps=TAPS, mu=mu, mic_noise=MIC_NOISE, band_limit_hz=BAND, enable_at=int(ON_AT * FS))
    if r["diverged"]:
        sweep.append({"mu": mu, "diverged": True}); continue
    f, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    sweep.append({"mu": mu, "diverged": False,
                  "reduction_50_1000hz_db": float(db(band_power(f, Pd, 50, 1000) / band_power(f, Pe, 50, 1000))),
                  "time_to_10db_quieter_s": float(convergence_time(r["e"], r["d"], ON_AT))})
metrics["step_size_sweep"] = sweep
ok = [r for r in sweep if not r["diverged"]]
fig, ax1 = plt.subplots(figsize=(7.5, 3.6))
ax1.semilogx([r["mu"] for r in ok], [r["reduction_50_1000hz_db"] for r in ok], "o-", color=C_ON, label="Noise reduction")
ax1.set(xlabel="Step size μ (NLMS)", ylabel="Reduction 50 Hz-1 kHz (dB)", title="Step size: speed vs precision")
ax2 = ax1.twinx(); ax2.grid(False)
ax2.semilogx([r["mu"] for r in ok], [r["time_to_10db_quieter_s"] for r in ok], "s--", color=C_OUT, label="Time to 10 dB quieter")
ax2.set_ylabel("Time to 10 dB quieter (s)", color=C_OUT)
for r in sweep:
    if r["diverged"]: ax1.axvline(r["mu"], color="r", ls=":"); ax1.text(r["mu"], ax1.get_ylim()[0], " diverged", color="r", fontsize=8, rotation=90, va="bottom")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "07_step_size.png")); plt.close(fig)

# ---------- 8. robustness to secondary-path model error ----------
x = engine_hum(seconds=8.0, seed=11)
rob = []
for lag in [0, 2, 4, 6, 8, 10, 12, 16]:
    sh = np.concatenate([np.zeros(lag), s_hat])[:len(s_hat) + lag]
    r = fxlms(x, p, s, sh, n_taps=TAPS, mu=MU, mic_noise=MIC_NOISE, band_limit_hz=BAND, enable_at=int(ON_AT * FS))
    if r["diverged"]:
        rob.append({"model_delay_error_samples": lag, "diverged": True, "per_tone_db": None}); continue
    f, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    tones = {str(ft): float(db(band_power(f, Pd, ft - 4 * (ft // 120) - 4, ft + 4 * (ft // 120) + 4) / band_power(f, Pe, ft - 4 * (ft // 120) - 4, ft + 4 * (ft // 120) + 4))) for ft in (120, 240, 360, 480)}
    rob.append({"model_delay_error_samples": lag, "diverged": False, "per_tone_db": tones})
metrics["secondary_path_error_robustness"] = rob
fig, ax = plt.subplots(figsize=(8, 3.8))
for ft, c in zip((120, 240, 360, 480), ["#0b7a75", "#2563eb", "#c2410c", "#6d28d9"]):
    lags = [r["model_delay_error_samples"] for r in rob]
    vals = [r["per_tone_db"][str(ft)] if r["per_tone_db"] else np.nan for r in rob]
    ax.plot(lags, vals, "o-", color=c, label=f"{ft} Hz tone")
    lag90 = FS / (4 * ft)
    if lag90 <= 16: ax.axvline(lag90, color=c, ls=":", lw=1)
for r in rob:
    if r["diverged"]: ax.axvspan(r["model_delay_error_samples"] - .5, r["model_delay_error_samples"] + .5, color="r", alpha=.12)
ax.axhline(0, color="k", lw=.8)
ax.set(xlabel="Delay error in the Ŝ model (samples)", ylabel="Tone reduction (dB)",
       title="If Ŝ is wrong by more than 90° of phase, that tone stops cancelling (dotted lines)")
ax.legend(fontsize=8.5); fig.tight_layout(); fig.savefig(os.path.join(FIG, "08_model_error.png")); plt.close(fig)

# ---------- 9. learned controller ----------
_, r = runs["airplane_cabin"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
axs[0].stem(np.arange(TAPS), r["w"], basefmt=" ", markerfmt=" ", linefmt=C_ON)
axs[0].set(xlabel="Tap", title="Learned controller W (airplane cabin)")
f, H = freq_response_db(r["w"])
axs[1].semilogx(f[1:], H[1:], color=C_ON)
axs[1].set(xlim=(20, 8000), xlabel="Frequency (Hz)", ylabel="dB", title="W frequency response ≈ P/S where the noise lives")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "09_controller.png")); plt.close(fig)

# ---------- 10. design choices: controller length and band limit ----------
x = airplane_cabin(seconds=8.0, seed=12)
designs = [("128 taps, full band", 128, None), ("256 taps, full band", 256, None), ("256 taps, band-limited to 1 kHz (final)", 256, 1000)]
abl = []
for label, taps, bl in designs:
    r = fxlms(x, p, s, s_hat, n_taps=taps, mu=MU, mic_noise=MIC_NOISE, band_limit_hz=bl, enable_at=int(ON_AT * FS))
    f, Pd = psd(r["d"][EVAL]); _, Pe = psd(r["e"][EVAL])
    abl.append({"design": label, "low_band_reduction_db": float(db(band_power(f, Pd, 50, 1000) / band_power(f, Pe, 50, 1000))),
                "high_band_change_db": float(db(band_power(f, Pd, 1000, 4000) / band_power(f, Pe, 1000, 4000))), "Pe": Pe, "f": f, "Pd": Pd})
metrics["design_ablation_airplane_cabin"] = [{k: v for k, v in a.items() if k not in ("Pe", "f", "Pd")} for a in abl]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
axs[0].semilogx(abl[0]["f"][1:], db(abl[0]["Pd"][1:]), color=C_OFF, lw=1.4, label="Passive only")
for a, c in zip(abl, ["#c2410c", "#6d28d9", C_ON]):
    axs[0].semilogx(a["f"][1:], db(a["Pe"][1:]), color=c, lw=1.1, label=a["design"])
axs[0].set(xlim=(20, 8000), ylim=(-120, -20), xlabel="Frequency (Hz)", ylabel="PSD at ear (dB/Hz)", title="Airplane cabin: residual at the ear")
axs[0].legend(fontsize=8)
lab = ["128 taps\nfull band", "256 taps\nfull band", "256 taps\n≤1 kHz"]
xs = np.arange(3)
axs[1].bar(xs - 0.2, [a["low_band_reduction_db"] for a in abl], 0.4, color=C_ON, label="50 Hz-1 kHz reduction")
axs[1].bar(xs + 0.2, [a["high_band_change_db"] for a in abl], 0.4, color=C_OUT, label="1-4 kHz change")
axs[1].axhline(0, color="k", lw=.8); axs[1].set_xticks(xs, lab); axs[1].set_ylabel("dB (positive = quieter)")
axs[1].set_title("Band-limiting removes most of the high-frequency penalty"); axs[1].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "10_design_choices.png")); plt.close(fig)

# ---------- audio ----------
for name in ("airplane_cabin", "engine_hum"):
    x, r = runs[name]
    ref = np.max(np.abs(r["d"])) * 1.05
    wavfile.write(os.path.join(AUD, f"{name}_at_ear_passive_only.wav"), FS, (0.8 * r["d"] / ref).astype(np.float32))
    wavfile.write(os.path.join(AUD, f"{name}_at_ear_anc_switches_on_at_2s.wav"), FS, (0.8 * np.nan_to_num(r["e"]) / ref).astype(np.float32))
    wavfile.write(os.path.join(AUD, f"{name}_outside_the_cup.wav"), FS, (0.8 * x / np.max(np.abs(x))).astype(np.float32))

with open(os.path.join(RES, "metrics.json"), "w") as fh:
    json.dump(metrics, fh, indent=2)
print(json.dumps({k: v for k, v in metrics.items() if k not in ("step_size_sweep", "secondary_path_error_robustness")}, indent=1))
print("sweep:", [(r["mu"], r.get("reduction_50_1000hz_db"), r.get("time_to_10db_quieter_s"), r["diverged"]) for r in sweep])
print("robust:", [(r["model_delay_error_samples"], r["diverged"], r["per_tone_db"]) for r in rob])
