# Complex-Valued Activation Functions — Reference

## Activation Reference

| Name | Key | Formula | Type | Learnable Params | DOF | Branch-Cut Free |
|------|-----|---------|------|-----------------|-----|-----------------|
| Split ReLU | `relu` | `relu(Re) + i·relu(Im)` | Piecewise-linear baseline | None | 4 | Yes |
| Cardioid | `cardioid` | `0.5(1 + cos θ)·z` | Phase-aware gate | None | 2 | No (uses `angle`) |
| ModReLU (old) | `modrelu` | `z · 1[|z| > τ]` | Hard magnitude threshold | τ (global) | 1 | Yes |
| Sinusoidal | `sinusoidal` | `sin(z)` | Holomorphic | None | 2 | Yes |
| Euler | `euler` | `ReLU(|z| − τ)·e^{i(θ + φ)}` | Magnitude threshold + phase shift | τ, φ per ch | 2 | No (uses `angle`) |
| Sinc (mag) | `sinc` | `sinc(|z|)·e^{iθ}` | Oscillatory gate | None | 2 | No (uses `angle`) |
| Sinc Exact | `sinc_exact` | `sinc(α|z|)·e^{iθ}` | Learnable oscillatory | α per ch | 2 | No (uses `angle`) |
| ModReLU Proper | `modrelu_proper` | `ReLU(|z| + b)·z/|z|` | U(1)-equivariant | b per ch | 2 | Yes |
| Cardioid Learnable | `cardioid_learnable` | `0.5(1 + cos(θ − φ))·z` | Directional gate | φ per ch | 2 | Yes* |
| Unified Gate | `unified_gate` | `z·σ(β(|z| − τ) + γ·cos(θ − φ))` | Magnitude-phase hybrid | β, τ, γ, φ per ch | 2 | Yes* |
| Rotated ReLU | `rotated_relu` | `e^{iα}·relu_split(e^{−iα}·z)` | Rotated piecewise-linear | α per ch | 4 | Yes |
| Wirtinger PReLU | `wirtinger_prelu` | `ReLU(Re(w₁*z)) + i·ReLU(Re(w₂*z))` | Learnable Cartesian projections | w₁, w₂ per ch (4 reals) | 4 | Yes |
| Harmonic Gate | `harmonic_gate` | `z·σ(β|z| + γ₁cos2θ + γ₂cos4θ + b)` | Constellation-harmonic | β, γ₁, γ₂, b per ch | 2 | Yes |
| Cylindrical Gate | `cylindrical_gate` | `z·σ(β(|z| − τ) + w·Re(u·ref*))` | Branch-cut-free directional | β, τ, w, ref per ch | 2 | Yes |
| S¹ Linear | `s1_linear` | `ReLU(|z| + b)·(z/|z|)·e^{iφ}` | Cylinder S¹×R⁺ | b, φ per ch | 2 | Yes |
| Wirtinger Full | `wirtinger_full` | `Σ ReLU(⟨pₖ, z⟩)` with 4 projections | 4-projection piecewise-linear | p₁–p₄ per ch (8 reals) | 4 | Yes |

\* Cardioid Learnable and Unified Gate compute cos(θ − φ) as `Re(z·e^{−iφ})/|z|`, avoiding `atan2`.

### DOF (Degrees of Freedom) in the Jacobian

**4-DOF (piecewise-linear):** Split ReLU, Rotated ReLU, Wirtinger PReLU, and Wirtinger Full can independently control the real and imaginary output channels. The Jacobian ∂f/∂z has 4 real degrees of freedom (∂Re(f)/∂Re(z), ∂Re(f)/∂Im(z), ∂Im(f)/∂Re(z), ∂Im(f)/∂Im(z)) — it is NOT constrained by the Cauchy-Riemann equations. Wirtinger Full doubles the projections (8 reals/ch) but benchmarks show no improvement over Wirtinger PReLU's 4 — the architecture is already at the 4-DOF expressiveness ceiling.

**2-DOF (phase-preserving):** All other activations satisfy f(z) = g(z)·z where g is a real scalar. This constrains the Jacobian to 2 real DOF — the output phase is locked to the input phase (up to a global rotation). This means the network cannot independently route real and imaginary information through different paths, which limits its ability to implement demodulation.

---

## Benchmark Results — RadioML I/Q Classification

Task: Classify 6 modulation types (BPSK, QPSK, 8PSK, QAM16, AM-DSB, FM) from synthetic I/Q samples.
Network: 2-layer complex-valued 1D CNN (32→64 channels), 30 epochs, 3 seeds, LR search over {1e-3, 3e-4, 1e-4}.

### Hard Channel (Rayleigh fading, multipath, wide freq offset ±0.05, SRO ±20ppm)

| Rank | Activation | Best Acc | Phase Robustness | Train Time/Seed | Overhead vs ReLU |
|------|-----------|----------|-----------------|-----------------|------------------|
| — | Wirtinger Full | 57.7 ± 0.2% | — | 35.4s | +20% |
| 1 | **Wirtinger PReLU** | **58.1 ± 0.4%** | **74.0 ± 0.6%** | 34.0s | +8% |
| 2 | Rotated ReLU | 57.2% | 72.3% | 33.7s | +7% |
| 3 | ReLU (split) | 57.2% | 72.3% | 31.5s | baseline |
| 4 | Cardioid | 55.9% | 71.2% | 31s | +3% |
| 5 | Cardioid Learnable | 55.8% | 71.3% | 34s | +13% |
| 6 | Sinc Exact | 53.0% | 70.3% | 35s | +17% |
| 7 | Sinc (mag) | 51.2% | 68.1% | 33s | +10% |
| 8 | S¹ Linear | 51.0% | 67.2% | 34s | +13% |
| 9 | Euler | 50.7% | 66.3% | 34s | +13% |
| 10 | ModReLU Proper | 50.6% | 66.3% | 32s | +7% |
| 11 | Cylindrical Gate | 48.3% | 64.3% | 37s | +23% |
| 12 | Harmonic Gate | 47.4% | 61.6% | 42.0s | +33% |
| 13 | Unified Gate | 46.8% | 61.3% | 36s | +20% |
| 14 | ModReLU (old) | 18.9% | 18.3% | — | — |
| 15 | Sinusoidal | 16.7% | 16.7% | — | — |

### FFT Front-End + Hard Channel

Same data, but preprocessed with a differentiable FFT (learnable Hann window + fftshift) before the CNN. The network processes frequency-domain complex spectra rather than time-domain I/Q.

| Rank | Activation | Best Acc | Phase Robustness | Time-Domain Acc | Delta |
|------|-----------|----------|-----------------|-----------------|-------|
| 1 | **Wirtinger PReLU** | **33.3 ± 0.5%** | **37.6 ± 0.6%** | 58.1% | −24.8 |
| 2 | Rotated ReLU | 32.5 ± 0.5% | 36.9 ± 0.1% | 57.2% | −24.7 |
| 3 | ReLU (split) | 32.4 ± 0.5% | 36.7 ± 0.2% | 57.2% | −24.8 |
| 4 | Real Baseline | 31.4 ± 0.2% | 35.2 ± 0.1% | — | — |
| 5 | ModReLU Proper | 26.9 ± 0.2% | 28.4 ± 0.8% | 50.6% | −23.7 |
| 6 | S¹ Linear | 26.9 ± 0.2% | 28.4 ± 0.3% | 51.0% | −24.1 |
| 7 | Cardioid Learnable | 26.6 ± 3.3% | 28.1 ± 3.1% | 55.8% | −29.2 |
| 8 | Euler | 26.5 ± 0.1% | 27.3 ± 0.8% | 50.7% | −24.2 |
| 9 | Cardioid | 26.3 ± 3.1% | 28.4 ± 3.4% | 55.9% | −29.6 |
| 10 | Harmonic Gate | 22.3 ± 0.8% | 23.9 ± 0.7% | 47.4% | −25.1 |
| 11 | Unified Gate | 22.2 ± 2.0% | 24.1 ± 2.0% | 46.8% | −24.6 |
| 12 | Cylindrical Gate | 22.1 ± 2.0% | 24.1 ± 2.0% | 48.3% | −26.2 |
| 13 | Sinc (mag) | 17.7 ± 0.7% | 17.7 ± 0.2% | 51.2% | −33.5 |
| 14 | Sinc Exact | 17.7 ± 0.5% | 17.4 ± 0.6% | 53.0% | −35.3 |
| 15 | ModReLU (old) | 17.3 ± 0.3% | 16.8 ± 0.3% | 18.9% | −1.6 |
| 16 | Sinusoidal | 16.7 ± 0.0% | 16.7 ± 0.0% | 16.7% | 0.0 |

### FFT Domain Observations

1. **Same top-3, same ordering.** Wirtinger PReLU > Rotated ReLU > ReLU holds in both time and frequency domain. The 4-DOF advantage is domain-independent.

2. **Universal ~25 point drop.** All working activations lost 24-25 points, suggesting the architecture (small 2-layer CNN) is poorly suited to frequency-domain features, not that the activations themselves fail differently.

3. **Cardioid/Cardioid Learnable collapsed most (−29-30 pts).** The cardioid gate `0.5(1+cos θ)` relies on phase alignment with a fixed/learned direction. FFT output phase is fundamentally different from time-domain I/Q phase — the spectral phase encodes timing information rather than constellation position, making the cardioid's inductive bias actively harmful.

4. **Sinc activations nearly died (−33-35 pts).** Sinc's oscillatory magnitude gating may destructively interfere with the FFT's already-oscillatory spectral magnitudes. The sinc function creates nulls at integer magnitudes, which may null out the very frequency bins carrying modulation information.

5. **Phase-preserving activations closed the gap.** ModReLU Proper and S¹ Linear (26.9%) are only 5.5 points behind ReLU (32.4%) in FFT mode vs 6.6 points in time mode. The 4-DOF advantage shrinks when features are spectral rather than constellation-geometric.

6. **Real baseline competitive.** The real 2-channel network (31.4%) nearly matches complex ReLU (32.4%), suggesting that complex-valued processing offers less advantage in the frequency domain.

---

## Detailed Formulas

### Split ReLU (`relu`)
```
f(z) = max(Re(z), 0) + i·max(Im(z), 0)
```
Applies ReLU independently to real and imaginary parts. Creates a 4-quadrant piecewise-linear partition: each of (+,+), (+,−), (−,+), (−,−) maps to a distinct linear function (identity, project-to-real, project-to-imag, zero). This quadrant structure accidentally matches constellation geometry for BPSK (sign of Re), QPSK (sign of Re × sign of Im), and QAM16 (4×4 grid on Re×Im axes).

### Cardioid (`cardioid`)
```
f(z) = 0.5·(1 + cos(arg(z)))·z
```
The gate 0.5(1+cos θ) is a cardioid-shaped curve that passes signals near θ=0 and suppresses signals near θ=π. Phase-preserving (output phase = input phase). Fixed preferred direction at θ=0.

### ModReLU — Original (`modrelu`)
```
f(z) = z · 1[|z| > τ]
```
Hard threshold on magnitude. Broken: the hard indicator function `1[·]` has zero gradient almost everywhere, making τ unlearnable via backpropagation.

### Sinusoidal (`sinusoidal`)
```
f(z) = sin(z) = sin(a+bi) = sin(a)cosh(b) + i·cos(a)sinh(b)
```
The only holomorphic (complex-differentiable) activation in the set. Broken: `sinh(b)` grows exponentially along the imaginary axis, causing numerical overflow for |Im(z)| > ~20. The network typically collapses to chance performance.

### Euler (`euler`)
```
f(z) = ReLU(|z| − τ)·exp(i·(arg(z) + φ))
```
Magnitude thresholding with learnable per-channel threshold τ and phase shift φ. At τ=0.5 with batch-normalized inputs (Rayleigh-distributed magnitudes), roughly 22% of activations are zeroed. Phase-preserving up to the learned shift.

### Sinc — Magnitude (`sinc`)
```
f(z) = sinc(|z|)·exp(i·arg(z))
```
where sinc(r) = sin(πr)/(πr). Oscillatory bounded gate on magnitude. The sinc function creates nulls at integer magnitudes, potentially useful for band-pass-like filtering. Phase-preserving.

### Sinc Exact (`sinc_exact`)
```
f(z) = sinc(α·|z|)·exp(i·arg(z))
```
Learnable scale α controls sinc lobe width. Small α ≈ identity near zero; large α activates oscillatory nulling.

### ModReLU Proper (`modrelu_proper`)
```
f(z) = ReLU(|z| + b)·z/(|z| + ε)
```
From Arjovsky, Shah & Bengio (2016). U(1)-equivariant: f(e^{iθ}z) = e^{iθ}f(z), meaning the activation commutes with rotation. Soft magnitude threshold (b initialized at −0.5). The z/|z| term preserves phase exactly.

### Cardioid Learnable (`cardioid_learnable`)
```
f(z) = 0.5·(1 + Re(z·e^{−iφ})/(|z| + ε))·z
```
Recovers standard cardioid at φ=0. The learnable angle φ rotates the preferred direction. Computes cos(θ−φ) as `Re(z·e^{−iφ})/|z|` to avoid `atan2` and branch cuts.

### Unified Gate (`unified_gate`)
```
f(z) = z·σ(β·(|z| − τ) + γ·Re(z·e^{−iφ})/(|z| + ε))
```
Smooth sigmoid gate combining magnitude and directional terms. At γ=0 it reduces to a smooth modReLU. As γ grows it becomes a directional gate. The σ(·) sigmoid bounds the gain: |f(z)| ≤ |z| always. Four learnable parameters per channel.

### Rotated ReLU (`rotated_relu`)
```
f(z) = e^{iα}·relu_split(e^{−iα}·z)
```
Rotate input, apply split ReLU, rotate back. At α=0 this is standard split ReLU. The learned rotation lets each channel align its quadrant boundaries to the data's constellation geometry, absorbing carrier phase offsets. Same 4-DOF Jacobian as split ReLU.

### Wirtinger PReLU (`wirtinger_prelu`)
```
f(z) = max(Re(w₁)·Re(z) + Im(w₁)·Im(z), 0) + i·max(Re(w₂)·Re(z) + Im(w₂)·Im(z), 0)
```
Two independently learnable projection directions w₁, w₂ ∈ ℝ². At w₁=(1,0), w₂=(0,1) this is standard split ReLU. The projections can point in any direction, giving a fully learnable piecewise-linear partition of the complex plane. For 8PSK this can learn 22.5° decision boundaries instead of being locked to 0°/90°. Parameters stored as 4 real tensors to avoid PyTorch's conjugate-tensor bug in `clip_grad_norm_`.

### Harmonic Gate (`harmonic_gate`)
```
f(z) = z·σ(β·|z| + γ₁·cos(2θ) + γ₂·cos(4θ) + b)
```
where cos(2θ) = (Re²−Im²)/|z|² and cos(4θ) = (Re²−Im²)²−(2·Re·Im)²)/|z|⁴.

Exploits the discrete rotation symmetry of constellations: cos(2θ) detects 2-fold symmetry (BPSK's ±1), cos(4θ) detects 4-fold symmetry (QPSK's ±1±i). All computed as polynomials in Re(z), Im(z) — no atan2, no branch cut. Phase-preserving.

### Cylindrical Gate (`cylindrical_gate`)
```
f(z) = z·σ(β·(|z| − τ) + w·Re(u·ref*))
```
where u = z/|z| (unit vector, NOT a scalar angle) and ref = e^{iφ} (learnable reference direction).

Branch-cut-free: phase is represented as the unit vector u = (cos θ, sin θ) in complex form, so there is no discontinuity at ±π. The directional sensitivity comes from the dot product Re(u·ref*) = cos(θ − φ), computed without angle extraction. The sigmoid gate combines magnitude thresholding with directional selectivity.

### S¹ Linear (`s1_linear`)
```
f(z) = ReLU(|z| + b)·(z/|z|)·e^{iφ}
```
Operates on the cylinder S¹×ℝ⁺. Magnitude gets a soft threshold (like ModReLU Proper). The unit vector z/|z| is rotated by a learnable per-channel angle φ. All operations use only |z|, Re(z), Im(z) — no atan2.

---

## Key Findings

1. **4-DOF activations dominate.** The top 3 activations (Wirtinger PReLU, Rotated ReLU, Split ReLU) all have 4-DOF piecewise-linear Jacobians that can independently control real and imaginary outputs. All 2-DOF (phase-preserving) activations rank below them.

2. **Phase preservation is the wrong inductive bias for classification.** The network needs to *extract features from* phase, not preserve it. Split ReLU's quadrant structure accidentally implements the demodulation operation: sign(Re) for BPSK, (sign(Re), sign(Im)) for QPSK.

3. **Wirtinger PReLU generalizes Split ReLU's strength.** By learning arbitrary projection directions instead of being locked to the Re/Im axes, it can align decision boundaries to any constellation geometry. It achieves +0.9% accuracy and +1.7% phase robustness over ReLU with only 8% training overhead.

4. **Hard channel conditions compress the leaderboard.** Under easy channel conditions, ReLU leads by 1.3% over the nearest competitor. Under hard channel (Rayleigh fading, multipath), that gap closes and Wirtinger PReLU pulls ahead, suggesting that learnable projection directions help more when channel impairments rotate the constellation.

5. **Complexity ≠ performance.** Harmonic Gate (4 params/ch, polynomial invariants) and Cylindrical Gate (4 params/ch, unit-vector representation) underperform simpler activations. The overhead of computing higher-order features is not repaid in accuracy.
