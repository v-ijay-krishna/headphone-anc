# Active Noise Cancellation for Headphones (FxLMS simulation)

A Python simulation of a **feedforward active noise cancelling (ANC) headphone**. An adaptive filter learns, sample by sample, to play "anti-noise" through the ear-cup driver so that low-frequency noise (airplane rumble, engine hum) cancels at the ear. It uses the **Filtered-x Normalised LMS (FxLMS)** algorithm, the standard algorithm in commercial ANC.

![System diagram](figures/01_system_diagram.png)

## Results

Measured at the ear over the last 4 s of each 12 s run (after ANC switches on at 2 s). Sample rate 16 kHz, 256-tap controller band-limited to 1 kHz, μ = 0.01, microphone self-noise included.

| Noise | Extra reduction from ANC, 50 Hz–1 kHz | Time to 10 dB quieter |
|---|---:|---:|
| Airplane cabin (rumble + 95 Hz engine tones) | **18.8 dB** | 0.6 s |
| Engine hum (120 Hz + harmonics, wobbling pitch) | **36.7 dB** | 0.1 s |
| Office broadband (50 Hz–6 kHz) | **21.5 dB** | 0.5 s |

![Before and after](figures/04_convergence.png)
![Spectra](figures/05_spectra.png)

Key findings:

* **ANC and the ear cup split the work.** The cup blocks high frequencies passively (about 30–40 dB above 2 kHz) but leaks bass; ANC removes the bass.
* **The secondary-path model must be within 90° of phase.** Delaying the model Ŝ(z) breaks each harmonic of the hum at the predicted point (480 Hz fails near 8 samples, 360 Hz near 11), and the whole loop diverges at 16 samples. See `figures/08_model_error.png`.
* **Step size is a speed/precision trade-off.** Larger μ converges faster (2.8 s → 0.16 s) until μ = 0.3, where it diverges (`figures/07_step_size.png`).
* **Band-limiting the controller matters.** A full-band controller slightly raised 1–4 kHz noise (LMS minimises total power, which is dominated by bass). Limiting the controller to 1 kHz cut that penalty from 11.7 dB to 4.3 dB with no loss in the bass (`figures/10_design_choices.png`).

Listen in `audio/`: each `..._anc_switches_on_at_2s.wav` starts with the passive-only sound, then ANC turns on.

## How it works

| Stage | What it does |
|---|---|
| Primary path P(z) | Noise from the outside mic to the ear through the cup: bass leaks, treble is blocked, 0.75 ms delay |
| Secondary path S(z) | DSP → DAC → driver → air → error mic → ADC: 60 Hz–4 kHz, 0.19 ms delay |
| Calibration | White noise through the driver; NLMS learns Ŝ(z) ≈ S(z) (error −64 dB) |
| Controller W(z) | 256-tap FIR fed by the outside mic, low-passed at 1 kHz; outputs anti-noise y(n) |
| FxLMS update | w ← w + μ · e(n) · x′(n) / ‖x′‖², where x′ = Ŝ * x |

The paths are physically motivated models, not measurements of a specific product, and the simulation is linear. Real headphones typically reach 20–35 dB of ANC, limited by fit, driver non-linearity and changing acoustics.

## Run it

```bash
pip install numpy scipy matplotlib
python run_experiments.py            # ~40 s; writes figures/, audio/, results/metrics.json
python -m unittest discover -s tests -v
```

```
anc/paths.py       acoustic models of the headphone
anc/noise.py       synthetic noise scenarios
anc/fxlms.py       LMS system identification + Filtered-x NLMS
run_experiments.py all experiments, figures and audio
tests/             sanity tests (identification, tone cancellation, divergence)
docs/              plain-language walkthrough
```

## Author

Vijay Krishna, B.Tech ECE, IIIT Sri City
