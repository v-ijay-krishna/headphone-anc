# Headphone ANC project: interview walkthrough

## The 30-second pitch

"I simulated an active noise cancelling headphone in Python. A microphone outside the ear cup hears the noise early, an adaptive FIR filter turns it into anti-noise, and the driver plays it inside the cup so it cancels at the ear. The filter learns online with Filtered-x NLMS, the same algorithm used in commercial ANC. It cuts low-frequency noise by about 19 dB for airplane-cabin noise and 37 dB for engine hum, converging in under a second. I also showed when it breaks: if the model of the speaker path is off by more than 90° of phase, that frequency stops cancelling, exactly as theory predicts."

## The idea in plain words

Sound is a pressure wave. If you add the same wave flipped upside down (180° out of phase), the two cancel. The hard part is that the anti-noise has to arrive at the ear at exactly the right time, with exactly the right shape, while the noise keeps changing. That's why the filter has to **adapt** continuously.

## The pieces (see `figures/01_system_diagram.png`)

| Piece | Plain words | In the code |
|---|---|---|
| **Reference mic** x(n) | Outside the cup. Hears the noise before it reaches your ear. | `x_ref` in `fxlms()` |
| **Primary path** P(z) | How the outside noise reaches your ear through the cup. The cup blocks treble but leaks bass. Takes 0.75 ms. | `primary_path()` |
| **Controller** W(z) | A 256-tap FIR filter. Turns x(n) into anti-noise y(n). This is what learns. | `w` |
| **Secondary path** S(z) | Everything between the DSP and the ear: DAC, driver (speaker), air in the cup, error mic, ADC. Adds delay and colouring. | `secondary_path()` |
| **Error mic** e(n) | Inside the cup at the ear. Hears what's left over: e = d − S·y. | `e`, `e_mic` |
| **Ŝ(z)** | The controller's *model* of S(z), learned once at start-up by playing white noise. | `identify_secondary_path()` |

## Why "Filtered-x"?

Plain LMS would update the filter with `w += μ · e · x`. But the anti-noise passes through S(z) before it reaches the error mic, so the error is delayed and coloured relative to x. If you ignore that, the update pushes in the wrong direction at some frequencies and the filter diverges. The fix is to filter x through the model Ŝ(z) first, then use that filtered signal x′ in the update:

```
x′(n) = Ŝ(z) * x(n)
w ← w + μ · e(n) · x′(n) / (‖x′‖² + ε)        (the "N" in NLMS: normalise by input power)
```

Normalising makes the step size independent of how loud the noise is.

## The equations to know

* Output: `y(n) = Σ w_k · x(n−k)`, which is an FIR convolution.
* Residual at the ear: `e(n) = d(n) − (s * y)(n)`, where `d = p * x`.
* Ideal controller: `W(z) ≈ P(z) / S(z)` over the band where the noise lives (see `figures/09_controller.png`).
* Causality: the anti-noise path must be faster than the noise path. Here S takes 3 samples and P takes 12, so it's causal. A test checks this.
* Stability of FxLMS: the phase error between Ŝ and S must stay under ±90° at every frequency being cancelled. A delay error of m samples gives a phase error of 360° · f · m / fs.

## What the experiments show

| Figure | Finding | One-liner for the interview |
|---|---|---|
| 03 | Ŝ learned to −64 dB error in under a second | "Headphones calibrate their own speaker path with a noise burst, which is system identification with LMS." |
| 04 | ANC on at 2 s, noise drops within 0.1–0.6 s | "Tonal noise converges fastest because its energy sits in a few frequencies." |
| 05 | Cup handles highs, ANC handles lows | "ANC and passive isolation are complementary; ANC below ~1 kHz, cushions above." |
| 07 | Bigger μ is faster but noisier, and diverges at μ = 0.3 | "Classic LMS trade-off: convergence speed vs misadjustment vs stability." |
| 08 | Delay error in Ŝ breaks 480 Hz at about 8 samples, 360 Hz at about 11 | "Theory says 90° of phase: fs/(4f) = 8.3 and 11.1 samples. The simulation matches." |
| 10 | Full-band controller raised 1–4 kHz noise; band-limiting fixed it | "LMS minimises total power, which is mostly bass, so it ignores small treble errors. I band-limited the controller to 1 kHz." |

## How this connects to the Azista role

| JD asks for | Where it appears here |
|---|---|
| DSP fundamentals, filtering theory | FIR controller, IIR path models, low-pass band-limiting, z-domain thinking |
| Spectral analysis | Welch PSDs, band power, per-tone attenuation |
| **Channel equalisation** | Same maths. An adaptive equaliser uses LMS to undo a channel H(z); here W(z) learns P/S. Ŝ identification is channel estimation with a known training signal (white noise ≈ a pilot sequence). |
| Noise, SNR | Microphone self-noise sets a floor; the error mic measures e + noise, while the ear hears only e |
| Synchronisation / latency | The causality constraint: anti-noise must arrive before the noise |
| Stability and robustness | The 90° phase condition; step-size bound |
| Python NumPy/SciPy simulation | The whole project |

If they ask how it relates to satellite links, say: "The adaptive filter is the same core as an LMS equaliser for ISI, and the secondary-path step is channel estimation. I'd expect the same trade-offs: step size vs tracking speed vs noise."

## Likely questions and answers

**Why doesn't ANC work well at high frequencies?** Shorter wavelengths mean small timing or position errors become large phase errors, the cancellation zone at the ear gets tiny, and latency matters more. The cup blocks highs passively anyway.

**Feedforward vs feedback ANC?** Feedforward (this project) uses an outside mic, so it sees the noise early. It's good for broadband noise but can't correct what the outside mic doesn't hear. Feedback uses only the inside mic, which is more robust but limited by the stability margin and the "waterbed effect." Most premium headphones are hybrid (both).

**What if the secondary-path model is wrong?** Up to 90° of phase error it still converges, just more slowly. Past that it diverges at that frequency (Figure 08). A sign flip (180°) always diverges, and a test checks that.

**How did you choose μ?** I swept it (Figure 07). μ = 0.01 gave close to the best reduction (18.5 dB) with about 1.2 s to reach 10 dB; above 0.05 the residual starts getting worse (16.2 dB at 0.1), and 0.3 diverges.

**Why 256 taps?** P/S needs a long response at low frequencies (the small driver's bass roll-off has to be inverted). 128 taps lost about 2 dB of bass reduction (Figure 10).

**What's simulated vs real?** The acoustic paths are physically motivated models, not measured on a real headphone; the system is linear; the noises are synthetic. Real products typically get 20–35 dB. The tonal results here (up to 54 dB at 120 Hz) are optimistic because the simulation has no non-linearity, fit changes or head movement.

**What would you do next?** Measure real P and S with a headphone and two mics; add a feedback loop (hybrid ANC); port to fixed-point for a DSP chip; track S online for when the fit changes.

## Before the interview, do these yourself

1. Run `python run_experiments.py` and `python -m unittest discover -s tests -v`.
2. Listen to `audio/airplane_cabin_at_ear_anc_switches_on_at_2s.wav`. The switch at 2 s is the demo.
3. Change one thing and predict the result first: set `MU = 0.3` in `run_experiments.py` (expect divergence or a much worse result), or `BAND = None` (the treble penalty should come back).
4. Be able to draw the block diagram from memory.
