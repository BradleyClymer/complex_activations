# Complex-Valued Activation Functions for RF Signal Classification

A systematic comparison of 15 complex-valued activation functions on modulation classification, with analysis of why piecewise-linear activations dominate phase-preserving ones.

## Key Result

**Wirtinger PReLU** achieves the best accuracy (58.1%) and phase robustness (74.0%) among all tested activations, with only 8% training overhead over Split ReLU. The top 3 activations are all 4-DOF piecewise-linear; every 2-DOF phase-preserving activation ranks below them.

| Activation | Type | Best Acc | Phase Rob | Time |
|---|---|---|---|---|
| **Wirtinger PReLU** | 4-DOF learnable | **58.1%** | **74.0%** | 34s |
| Rotated ReLU | 4-DOF rotated | 57.2% | 72.3% | 34s |
| ReLU (split) | 4-DOF baseline | 57.2% | 72.3% | 32s |
| Cardioid | 2-DOF gate | 55.9% | 71.2% | 31s |
| _...10 more..._ | | | | |

## Interactive Report

Open **[report.html](report.html)** in any browser for the full report with interactive Plotly charts, LaTeX-rendered formulas, and complete results tables. No server required.

## Activations Implemented

15 complex-valued activations in `complex_cnn.py`:

**4-DOF (piecewise-linear):**
- **Split ReLU** — `relu(Re) + i·relu(Im)`
- **Rotated ReLU** — `exp(iα)·relu_split(exp(-iα)·z)` with learnable α
- **Wirtinger PReLU** — `ReLU(Re(w₁*z)) + i·ReLU(Re(w₂*z))` with learnable projections

**2-DOF (phase-preserving):**
- Cardioid, Cardioid Learnable, ModReLU Proper (U(1)-equivariant), Euler, Sinc, Sinc Exact, Unified Gate, Harmonic Gate, Cylindrical Gate, S¹ Linear

See [ACTIVATIONS.md](ACTIVATIONS.md) for the complete reference with formulas and parameter details.

## Benchmark

Synthetic RadioML I/Q classification: 6 modulation types (BPSK, QPSK, 8PSK, QAM16, AM-DSB, FM), tested under hard channel conditions (Rayleigh fading, multipath, wide frequency offset, sample rate offset).

```bash
# Install
pip install torch torchvision numpy matplotlib scikit-learn

# Run full benchmark (hard channel, all activations, 3 seeds)
set PYTHONIOENCODING=utf-8
python benchmark_radioml.py --activation all --seeds 3 --epochs 30 --samples_per_snr 150 --hard_channel

# With differentiable FFT front-end
python benchmark_radioml.py --activation all --seeds 3 --epochs 30 --samples_per_snr 150 --hard_channel --fft
```

## Files

| File | Description |
|---|---|
| `complex_cnn.py` | All activation implementations and complex-valued layers (Conv2d, BN, pooling) |
| `benchmark_radioml.py` | RadioML benchmark: synthetic I/Q generation, channel models, training, evaluation |
| `training_monitor.py` | JSON training logger and matplotlib comparison plots |
| `report.html` | Self-contained interactive report (Plotly + KaTeX, open in browser) |
| `ACTIVATIONS.md` | Plain-text activation reference with formulas |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy, matplotlib, scikit-learn
- CUDA GPU recommended (CPU works but ~10x slower)
