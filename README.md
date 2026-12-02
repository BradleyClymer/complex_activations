# Complex-Valued Activation Functions for RF Signal Classification

A systematic comparison of 15 complex-valued activation functions on I/Q modulation classification. We find that **Jacobian degrees of freedom** — not phase preservation, branch-cut avoidance, or mathematical elegance — determine activation function performance, and introduce **Wirtinger PReLU**, a novel activation that generalizes Split ReLU with learnable projection directions.

![Benchmark Charts](figures/benchmark_charts.png)

**Left:** Accuracy vs phase robustness. All 4-DOF activations (circles) cluster in the top-right; all 2-DOF activations (diamonds) fall below. **Right:** Training time vs accuracy. Wirtinger PReLU achieves the best accuracy with only 8% overhead over Split ReLU.

## Results

Benchmarked on synthetic RadioML I/Q classification (6 modulation types, hard channel with Rayleigh fading, multipath, wide frequency offset, and sample rate offset):

| Activation | DOF | Best Accuracy | Phase Robustness | Time/Seed | Notes |
|---|---|---|---|---|---|
| **Wirtinger PReLU** | **4** | **58.1 ± 0.4%** | **74.0 ± 0.6%** | 34.0s | **Novel** — learnable projections |
| Rotated ReLU | 4 | 57.2% | 72.3% | 33.7s | Learnable rotation before Split ReLU |
| ReLU (split) | 4 | 57.2% | 72.3% | 31.5s | Baseline — `relu(Re) + i·relu(Im)` |
| Cardioid | 2 | 55.9% | 71.2% | 31s | Phase-aware gate |
| Cardioid Learnable | 2 | 55.8% | 71.3% | 34s | Learnable preferred direction |
| Sinc Exact | 2 | 53.0% | 70.3% | 35s | Oscillatory magnitude gate |
| Sinc (mag) | 2 | 51.2% | 68.1% | 33s | Fixed sinc on magnitude |
| S¹ Linear | 2 | 51.0% | 67.2% | 34s | Cylinder S¹×R⁺ decomposition |
| Euler | 2 | 50.7% | 66.3% | 34s | Magnitude threshold + phase shift |
| ModReLU Proper | 2 | 50.6% | 66.3% | 32s | U(1)-equivariant (Arjovsky 2016) |
| Cylindrical Gate | 2 | 48.3% | 64.3% | 37s | Branch-cut-free directional gate |
| Harmonic Gate | 2 | 47.4% | 61.6% | 42s | cos(2θ)/cos(4θ) constellation detector |
| Unified Gate | 2 | 46.8% | 61.3% | 36s | Magnitude-phase sigmoid hybrid |

**Wirtinger Full** (4 projections, 8 real params/channel) scores 57.7 ± 0.2% — essentially tied with Wirtinger PReLU's 57.6% but 8% slower. Doubling the projections hits the same expressiveness ceiling, confirming that 2 projections (4 DOF) is the right amount of structure for this architecture.

The same top-3 ordering holds in the frequency domain (differentiable FFT front-end), where everything drops ~25 points uniformly. See `report.html` for the full FFT results.

## Wirtinger PReLU

```
f(z) = ReLU(Re(w̄₁z)) + i · ReLU(Re(w̄₂z))
```

Two independently learnable projection directions **w₁, w₂ ∈ R²** (stored as 4 real parameters per channel). At **w₁ = (1,0), w₂ = (0,1)** this reduces to standard Split ReLU. The projections can point in any direction, giving a fully learnable piecewise-linear partition of the complex plane.

**This construction appears to be novel.** A literature search found no prior work with two independent learnable projection directions. The closest prior art:
- **CReLU / Split ReLU** (Trabelsi et al., ICLR 2018) — fixed axes, no learnable projections
- **zReLU** (Guberman, 2016) — fixed first-quadrant gate
- **modReLU** (Arjovsky et al., ICLR 2016) — phase-preserving, no projection
- **Siemens patent US 11,580,381** — single shared rotation angle, not independent projections

## Why It Works: The 4-DOF Argument

Split ReLU's Jacobian has **4 real degrees of freedom** — it can independently zero the real channel, the imaginary channel, both, or neither. This lets it implement the demodulation operation directly: `sign(Re)` for BPSK, `(sign(Re), sign(Im))` for QPSK.

Phase-preserving activations (`f(z) = g(z)·z`) are constrained to **2 DOF** — the output phase is locked to the input phase. They cannot independently route real and imaginary information, which is exactly what classification requires. Phase preservation is the **wrong inductive bias** for tasks that extract features *from* phase rather than preserving it.

Wirtinger PReLU keeps the 4-DOF advantage while adding learnable projection directions that can align to arbitrary constellation geometries (e.g., 22.5° boundaries for 8PSK).

## Network Architecture

Small complex-valued 1D CNN (~15K complex parameters), deliberately minimal to isolate activation function behavior:

```
Input (batch, 1, 128) complex I/Q
  → ComplexConv1d(1→32, kernel=7)  → ComplexBatchNorm1d  → Activation  → AvgPool(2)
  → ComplexConv1d(32→64, kernel=7) → ComplexBatchNorm1d  → Activation  → AvgPool(2)
  → GlobalAvgPool → ComplexLinear(64→6) → |logits| → cross-entropy
```

Each complex convolution implements `(a+bi)(c+di) = (ac−bd) + (ad+bc)i` via four real convolutions. Classification uses the magnitude of complex logits as class scores. The real-valued baseline uses a 2-channel (I, Q) architecture with doubled channel widths for parameter parity.

Optional **differentiable FFT front-end**: learnable Hann window → FFT → fftshift, converting time-domain I/Q to frequency-domain complex spectra before the CNN.

## Reproducing

```bash
pip install torch torchvision numpy matplotlib scikit-learn

# Full benchmark (hard channel, all activations, 3 seeds)
set PYTHONIOENCODING=utf-8
python benchmark_radioml.py --activation all --seeds 3 --epochs 30 --samples_per_snr 150 --hard_channel

# With FFT front-end
python benchmark_radioml.py --activation all --seeds 3 --epochs 30 --samples_per_snr 150 --hard_channel --fft
```

## Files

| File | Description |
|---|---|
| `complex_cnn.py` | All 15+ activation implementations, complex-valued Conv/BN/Pool layers |
| `benchmark_radioml.py` | Synthetic RadioML benchmark: I/Q generation, channel models, training loop |
| `training_monitor.py` | JSON training logger and matplotlib comparison plots |
| `report.html` | **Interactive report** — open in any browser for Plotly charts + LaTeX math |
| `ACTIVATIONS.md` | Complete activation reference with formulas |

## Interactive Report

Open **[report.html](report.html)** in any browser for the full report with interactive Plotly charts (hover, zoom, pan), KaTeX-rendered formulas, and complete results tables including the FFT comparison. No server required — works offline after first CDN load.
