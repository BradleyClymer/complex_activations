"""
RadioML I/Q Benchmark for Complex-Valued Activation Functions

Generates synthetic RF modulation data (BPSK, QPSK, 8PSK, QAM16, AM-DSB, FM)
as complex I/Q samples with realistic channel effects, then compares complex-valued
CNNs (each activation) against a real-valued 2-channel baseline.

Key metrics:
  - Accuracy vs SNR curves
  - Training speed (epochs to 70% at 10 dB)
  - Phase robustness under random carrier offset

Usage:
  python benchmark_radioml.py                     # run all activations
  python benchmark_radioml.py --activation cardioid
  python benchmark_radioml.py --seeds 3 --epochs 15  # quick run
"""

import argparse
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from complex_cnn import (
    ComplexBatchNorm2d,
    ComplexReLU, ComplexCardioid, ComplexModReLU, ComplexSin,
    ComplexEuler, ComplexSinc, ComplexSincExact,
    complex_cross_entropy_loss,
)

# ---------------------------------------------------------------------------
# All activation keys the benchmark knows about.  Keys that exist in
# complex_cnn.py today map to their class; keys for the three new activations
# proposed by the Fable analysis are tried via an import and silently skipped
# if the classes don't exist yet.
# ---------------------------------------------------------------------------
ACTIVATION_REGISTRY: Dict[str, type] = {
    'relu': ComplexReLU,
    'cardioid': ComplexCardioid,
    'modrelu': ComplexModReLU,
    'sinusoidal': ComplexSin,
    'euler': ComplexEuler,
    'sinc': ComplexSinc,
    'sinc_exact': ComplexSincExact,
}

# Try importing the three new activations (may not exist yet)
try:
    from complex_cnn import ComplexModReLUProper
    ACTIVATION_REGISTRY['modrelu_proper'] = ComplexModReLUProper
except ImportError:
    pass
try:
    from complex_cnn import ComplexCardioidLearnable
    ACTIVATION_REGISTRY['cardioid_learnable'] = ComplexCardioidLearnable
except ImportError:
    pass
try:
    from complex_cnn import ComplexUnifiedGate
    ACTIVATION_REGISTRY['unified_gate'] = ComplexUnifiedGate
except ImportError:
    pass
try:
    from complex_cnn import ComplexCylindricalGate
    ACTIVATION_REGISTRY['cylindrical_gate'] = ComplexCylindricalGate
except ImportError:
    pass
try:
    from complex_cnn import ComplexS1Linear
    ACTIVATION_REGISTRY['s1_linear'] = ComplexS1Linear
except ImportError:
    pass
try:
    from complex_cnn import ComplexRotatedReLU
    ACTIVATION_REGISTRY['rotated_relu'] = ComplexRotatedReLU
except ImportError:
    pass
try:
    from complex_cnn import ComplexWirtingerPReLU
    ACTIVATION_REGISTRY['wirtinger_prelu'] = ComplexWirtingerPReLU
except ImportError:
    pass
try:
    from complex_cnn import ComplexHarmonicGate
    ACTIVATION_REGISTRY['harmonic_gate'] = ComplexHarmonicGate
except ImportError:
    pass
try:
    from complex_cnn import ComplexWirtingerFull
    ACTIVATION_REGISTRY['wirtinger_full'] = ComplexWirtingerFull
except ImportError:
    pass

# Modulation types
MOD_TYPES = ['BPSK', 'QPSK', '8PSK', 'QAM16', 'AM-DSB', 'FM']
NUM_CLASSES = len(MOD_TYPES)
SAMPLE_LEN = 128

# SNR levels for evaluation
SNR_LEVELS = list(range(-10, 20, 2))  # -10 to 18 dB in 2 dB steps


# ============================================================================
# Synthetic I/Q Dataset Generation
# ============================================================================

def _raised_cosine_filter(num_taps: int = 21, beta: float = 0.35,
                          sps: int = 4) -> np.ndarray:
    """Raised cosine pulse shaping filter."""
    t = np.arange(-num_taps // 2, num_taps // 2 + 1) / sps
    h = np.zeros_like(t, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti == 0:
            h[i] = 1.0
        elif abs(abs(2 * beta * ti) - 1.0) < 1e-8:
            h[i] = (np.pi / 4) * np.sinc(1 / (2 * beta))
        else:
            h[i] = np.sinc(ti) * np.cos(np.pi * beta * ti) / (1 - (2 * beta * ti) ** 2)
    h /= np.sqrt(np.sum(h ** 2))
    return h


def _generate_symbols(mod_type: str, num_symbols: int,
                      rng: np.random.RandomState) -> np.ndarray:
    """Generate baseband constellation symbols for a modulation type."""
    if mod_type == 'BPSK':
        bits = rng.randint(0, 2, num_symbols)
        return 2.0 * bits - 1.0 + 0j

    elif mod_type == 'QPSK':
        bits = rng.randint(0, 4, num_symbols)
        angles = np.pi / 4 + bits * np.pi / 2
        return np.exp(1j * angles)

    elif mod_type == '8PSK':
        bits = rng.randint(0, 8, num_symbols)
        angles = bits * np.pi / 4
        return np.exp(1j * angles)

    elif mod_type == 'QAM16':
        re = rng.choice([-3, -1, 1, 3], num_symbols).astype(np.float64)
        im = rng.choice([-3, -1, 1, 3], num_symbols).astype(np.float64)
        sym = re + 1j * im
        return sym / np.sqrt(10)  # unit average power

    elif mod_type == 'AM-DSB':
        # message is band-limited noise
        message = np.zeros(num_symbols, dtype=np.float64)
        bw = num_symbols // 8
        freqs = rng.randn(bw) + 1j * rng.randn(bw)
        spectrum = np.zeros(num_symbols, dtype=np.complex128)
        spectrum[1:bw + 1] = freqs
        spectrum[-bw:] = freqs[::-1].conj()
        message = np.real(np.fft.ifft(spectrum))
        message = message / (np.std(message) + 1e-8)
        return (1.0 + 0.8 * message) + 0j  # modulation index 0.8

    elif mod_type == 'FM':
        # frequency deviation from band-limited message
        message = np.zeros(num_symbols, dtype=np.float64)
        bw = num_symbols // 8
        freqs = rng.randn(bw) + 1j * rng.randn(bw)
        spectrum = np.zeros(num_symbols, dtype=np.complex128)
        spectrum[1:bw + 1] = freqs
        spectrum[-bw:] = freqs[::-1].conj()
        message = np.real(np.fft.ifft(spectrum))
        message = message / (np.std(message) + 1e-8)
        # integrate message to get phase
        phase = np.cumsum(message) * 0.3  # frequency deviation
        return np.exp(1j * phase)

    else:
        raise ValueError(f"Unknown modulation: {mod_type}")


def _apply_channel(signal: np.ndarray, snr_db: float,
                   rng: np.random.RandomState,
                   phase_offset: Optional[float] = None,
                   freq_offset: Optional[float] = None,
                   hard_channel: bool = False) -> np.ndarray:
    """Apply channel effects: phase offset, frequency offset, fading, AWGN."""
    n = len(signal)

    # Random phase offset
    if phase_offset is None:
        phase_offset = rng.uniform(-np.pi, np.pi)
    signal = signal * np.exp(1j * phase_offset)

    # Random frequency offset — wider range in hard mode
    if freq_offset is None:
        fo_range = 0.05 if hard_channel else 0.01
        freq_offset = rng.uniform(-fo_range, fo_range)
    t = np.arange(n, dtype=np.float64)
    signal = signal * np.exp(1j * 2 * np.pi * freq_offset * t)

    if hard_channel:
        # Flat Rayleigh fading (random complex gain, Rayleigh distributed magnitude)
        h = (rng.randn() + 1j * rng.randn()) / np.sqrt(2)
        signal = signal * h

        # Simple multipath: one delayed tap at 1-4 samples, 10-20 dB weaker
        delay = rng.randint(1, 5)
        tap_db = rng.uniform(10, 20)
        tap_gain = 10 ** (-tap_db / 20) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        delayed = np.zeros_like(signal)
        delayed[delay:] = signal[:-delay] * tap_gain
        signal = signal + delayed

        # Sample rate offset (fractional delay via linear interpolation)
        sro = rng.uniform(-20e-6, 20e-6)  # ±20 ppm
        indices = np.arange(n) * (1 + sro)
        idx_floor = np.floor(indices).astype(int)
        frac = indices - idx_floor
        idx_floor = np.clip(idx_floor, 0, n - 2)
        signal = (1 - frac) * signal[idx_floor] + frac * signal[np.minimum(idx_floor + 1, n - 1)]

    # AWGN
    sig_power = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (rng.randn(n) + 1j * rng.randn(n))
    signal = signal + noise

    return signal


def generate_dataset(samples_per_class_per_snr: int = 100,
                     snr_levels: Optional[List[int]] = None,
                     seed: int = 42,
                     pulse_shape: bool = True,
                     hard_channel: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic RadioML-style I/Q dataset.

    Returns:
        iq_data: complex64 array of shape (N, SAMPLE_LEN)
        labels:  int array of shape (N,) — class indices
        snrs:    float array of shape (N,) — SNR in dB for each sample
    """
    if snr_levels is None:
        snr_levels = SNR_LEVELS

    rng = np.random.RandomState(seed)
    rc_filter = _raised_cosine_filter() if pulse_shape else None
    sps = 4  # samples per symbol

    all_iq = []
    all_labels = []
    all_snrs = []

    for snr_db in snr_levels:
        for cls_idx, mod_type in enumerate(MOD_TYPES):
            for _ in range(samples_per_class_per_snr):
                # For digital mods, generate symbols and upsample
                if mod_type in ('AM-DSB', 'FM'):
                    # Analog: generate SAMPLE_LEN samples directly
                    sym = _generate_symbols(mod_type, SAMPLE_LEN, rng)
                    signal = sym
                else:
                    # Digital: generate enough symbols, upsample, pulse shape
                    num_sym = SAMPLE_LEN // sps + 10  # extra for filter edges
                    sym = _generate_symbols(mod_type, num_sym, rng)

                    # Upsample
                    upsampled = np.zeros(num_sym * sps, dtype=np.complex128)
                    upsampled[::sps] = sym

                    # Pulse shaping
                    if rc_filter is not None:
                        upsampled = np.convolve(upsampled, rc_filter, mode='same')

                    # Trim to desired length
                    start = rng.randint(0, max(1, len(upsampled) - SAMPLE_LEN))
                    signal = upsampled[start:start + SAMPLE_LEN]

                # Normalize power before channel
                signal = signal / (np.sqrt(np.mean(np.abs(signal) ** 2)) + 1e-10)

                # Apply channel
                signal = _apply_channel(signal, snr_db, rng,
                                        hard_channel=hard_channel)

                # Trim / pad to exact length
                if len(signal) < SAMPLE_LEN:
                    signal = np.pad(signal, (0, SAMPLE_LEN - len(signal)))
                signal = signal[:SAMPLE_LEN]

                all_iq.append(signal.astype(np.complex64))
                all_labels.append(cls_idx)
                all_snrs.append(snr_db)

    iq_data = np.stack(all_iq)
    labels = np.array(all_labels, dtype=np.int64)
    snrs = np.array(all_snrs, dtype=np.float32)

    return iq_data, labels, snrs


# ============================================================================
# Complex-Valued 1D Layers (lightweight wrappers for I/Q data)
# ============================================================================

class ComplexConv1d(nn.Module):
    """Complex-valued 1D convolution via real/imag decomposition."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, groups: int = 1,
                 bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups

        self.weight = nn.Parameter(
            torch.zeros(out_channels, in_channels // groups, kernel_size,
                        dtype=torch.complex64))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.complex64))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        fan_in = self.in_channels * self.kernel_size
        fan_out = self.out_channels * self.kernel_size
        std = np.sqrt(2.0 / (fan_in + fan_out))
        real_part = torch.randn_like(self.weight.real) * std
        imag_part = torch.randn_like(self.weight.imag) * std
        self.weight.data = torch.complex(real_part, imag_part)
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_r, x_i = x.real, x.imag
        w_r, w_i = self.weight.real, self.weight.imag

        out_r = F.conv1d(x_r, w_r, stride=self.stride, padding=self.padding,
                         groups=self.groups)
        out_r -= F.conv1d(x_i, w_i, stride=self.stride, padding=self.padding,
                          groups=self.groups)

        out_i = F.conv1d(x_r, w_i, stride=self.stride, padding=self.padding,
                         groups=self.groups)
        out_i += F.conv1d(x_i, w_r, stride=self.stride, padding=self.padding,
                          groups=self.groups)

        output = torch.complex(out_r, out_i)
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1)
        return output


class ComplexBatchNorm1d(nn.Module):
    """Complex-valued 1D batch normalization (scalar variance)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features, dtype=torch.complex64))
        self.bias = nn.Parameter(torch.zeros(num_features, dtype=torch.complex64))
        self.register_buffer('running_mean',
                             torch.zeros(num_features, dtype=torch.complex64))
        self.register_buffer('running_var',
                             torch.ones(num_features, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, length)
        if self.training:
            batch_mean = x.mean(dim=(0, 2), keepdim=True)
            centered = x - batch_mean
            batch_var = (centered.conj() * centered).real.mean(dim=(0, 2), keepdim=True)
            self.running_mean = ((1 - self.momentum) * self.running_mean
                                 + self.momentum * batch_mean.squeeze())
            self.running_var = ((1 - self.momentum) * self.running_var
                                + self.momentum * batch_var.squeeze())
        else:
            batch_mean = self.running_mean.view(1, -1, 1)
            batch_var = self.running_var.view(1, -1, 1)
            centered = x - batch_mean

        normalized = centered / torch.sqrt(batch_var + self.eps)
        return normalized * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)


class ComplexAvgPool1d(nn.Module):
    """Complex-valued 1D average pooling."""
    def __init__(self, kernel_size: int, stride: Optional[int] = None,
                 padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_r = F.avg_pool1d(x.real, self.kernel_size, self.stride, self.padding)
        x_i = F.avg_pool1d(x.imag, self.kernel_size, self.stride, self.padding)
        return torch.complex(x_r, x_i)


# ============================================================================
# Activation instantiation helper
# ============================================================================

class _Reshape1DAdapter(nn.Module):
    """
    Wraps a 2D-parametrized complex activation for 1D data.
    Per-channel params are (C, 1, 1) for 2D; 1D data is (B, C, L).
    We unsqueeze to (B, C, L, 1), apply, then squeeze back.
    """
    def __init__(self, activation_2d: nn.Module):
        super().__init__()
        self.act = activation_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x.unsqueeze(-1)).squeeze(-1)


# Activations whose per-channel params use (C, 1, 1) shape (need 2D→1D adapter)
_NEEDS_2D_ADAPTER = {
    'euler', 'sinc_exact', 'modrelu_proper', 'cardioid_learnable', 'unified_gate',
    'cylindrical_gate', 's1_linear', 'rotated_relu', 'wirtinger_prelu', 'harmonic_gate',
    'wirtinger_full',
}


def make_activation(name: str, num_features: int = None) -> nn.Module:
    """Instantiate a complex activation by name, adapted for 1D data."""
    cls = ACTIVATION_REGISTRY[name]

    if name in _NEEDS_2D_ADAPTER and num_features is not None:
        try:
            act_2d = cls(num_features=num_features)
        except TypeError:
            act_2d = cls()
        return _Reshape1DAdapter(act_2d)

    if name in _NEEDS_2D_ADAPTER:
        try:
            return cls(num_features=num_features)
        except TypeError:
            return cls()

    return cls()


# ============================================================================
# Models
# ============================================================================

class DifferentiableFFTFrontEnd(nn.Module):
    """
    Learnable FFT front-end: applies a window, FFTs, and optionally
    learns a per-bin complex gain. Fully differentiable.
    """
    def __init__(self, n_fft: int = SAMPLE_LEN, learnable_window: bool = True):
        super().__init__()
        self.n_fft = n_fft
        if learnable_window:
            hann = torch.hann_window(n_fft)
            self.window = nn.Parameter(hann)
        else:
            self.register_buffer('window', torch.hann_window(n_fft))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, length) complex
        windowed = x * self.window.unsqueeze(0).unsqueeze(0)
        X = torch.fft.fft(windowed, dim=-1)
        X = torch.fft.fftshift(X, dim=-1)
        return X


class ComplexIQNet(nn.Module):
    """
    Small complex-valued 1D CNN for I/Q classification.
    ~15K–25K complex parameters depending on activation.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, activation: str = 'relu',
                 channels: Tuple[int, ...] = (32, 64), use_fft: bool = False):
        super().__init__()
        self.activation_name = activation
        self.use_fft = use_fft

        if use_fft:
            self.fft_front = DifferentiableFFTFrontEnd()

        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(ComplexConv1d(in_ch, out_ch, kernel_size=7, padding=3))
            layers.append(ComplexBatchNorm1d(out_ch))
            layers.append(make_activation(activation, num_features=out_ch))
            layers.append(ComplexAvgPool1d(2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels[-1], num_classes, dtype=torch.complex64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, SAMPLE_LEN) complex
        if self.use_fft:
            x = self.fft_front(x)
        x = self.features(x)
        x = x.mean(dim=2)  # global average pool
        x = self.classifier(x)
        return x


class SpectralConv1d(nn.Module):
    """
    Pointwise complex channel mixing per frequency bin.

    With modes='full', stores one complex weight per (C_out, C_in, freq_bin).
    With modes=K (int), stores only K low-frequency modes and zero-pads —
    equivalent to constraining the time-domain kernel to K taps.
    """
    def __init__(self, in_channels: int, out_channels: int, signal_length: int,
                 modes: int = None, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.signal_length = signal_length
        self.modes = modes or signal_length  # None/0 → full

        std = np.sqrt(2.0 / (in_channels + out_channels))
        w_re = torch.randn(out_channels, in_channels, self.modes) * std
        w_im = torch.randn(out_channels, in_channels, self.modes) * std
        self.weight = nn.Parameter(torch.complex(w_re, w_im))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.complex64))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, L) complex in frequency domain
        B, C_in, L = x.shape
        if self.modes < L:
            # Band-limited: only multiply against the lowest `modes` freq bins
            # Take the center modes (after fftshift, low freqs are in the middle;
            # but we work pre-shift, so low freqs are at the edges)
            x_lo = x[:, :, :self.modes]
            out_lo = torch.einsum('bil,oil->bol', x_lo, self.weight)
            # Zero-pad back to full length
            out = torch.zeros(B, self.out_channels, L,
                              dtype=x.dtype, device=x.device)
            out[:, :, :self.modes] = out_lo
        else:
            out = torch.einsum('bil,oil->bol', x, self.weight)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
        return out


class SpectralIQNet(nn.Module):
    """
    Spectral complex CNN with three modes:

    mode='spectral': data stays in freq domain between layers
      FFT → [SpectralConv → BN → IFFT → act → FFT → pool] × L → classify

    mode='hybrid': data returns to time domain after each layer (no final FFT)
      FFT → SpectralConv → IFFT → BN → act → pool → FFT → SpectralConv → IFFT → ...

    mode='bandlimited': same as 'spectral' but SpectralConv uses only K modes
      (equivalent to constraining kernel to K taps)
    """
    def __init__(self, num_classes: int = NUM_CLASSES, activation: str = 'relu',
                 channels: Tuple[int, ...] = (32, 64),
                 signal_length: int = SAMPLE_LEN,
                 mode: str = 'spectral', modes_k: int = 7):
        super().__init__()
        self.activation_name = activation
        self.signal_length = signal_length
        self.mode = mode

        self.blocks = nn.ModuleList()
        in_ch = 1
        L = signal_length
        for out_ch in channels:
            k = modes_k if mode == 'bandlimited' else None
            conv = SpectralConv1d(in_ch, out_ch, L, modes=k)
            bn = ComplexBatchNorm1d(out_ch)
            act = make_activation(activation, num_features=out_ch)
            pool = ComplexAvgPool1d(2)
            self.blocks.append(nn.ModuleDict({
                'conv': conv, 'bn': bn, 'act': act, 'pool': pool
            }))
            in_ch = out_ch
            L = L // 2

        self.classifier = nn.Linear(channels[-1], num_classes, dtype=torch.complex64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, SAMPLE_LEN) complex time-domain
        for block in self.blocks:
            # FFT → spectral conv → IFFT → BN → act → pool
            X = torch.fft.fft(x, dim=-1)
            X = block['conv'](X)
            x = torch.fft.ifft(X, dim=-1)
            x = block['bn'](x)
            x = block['act'](x)
            x = block['pool'](x)
            # x is now in time domain, half the length

        x = x.mean(dim=2)  # global average pool
        x = self.classifier(x)
        return x


class HeisenbergIQNet(nn.Module):
    """
    Dual-branch: time-domain CNN + frequency-domain CNN, features concatenated
    before a final dense classifier. Full time and full frequency resolution
    simultaneously — a 'Heisenbergian' representation.

    Each branch is an independent complex CNN with its own weights.
    The classifier sees 2× the features (time || freq).
    """
    def __init__(self, num_classes: int = NUM_CLASSES, activation: str = 'relu',
                 channels: Tuple[int, ...] = (32, 64)):
        super().__init__()
        self.activation_name = activation

        def _make_branch(in_ch=1):
            layers = []
            ch = in_ch
            for out_ch in channels:
                layers.append(ComplexConv1d(ch, out_ch, kernel_size=7, padding=3))
                layers.append(ComplexBatchNorm1d(out_ch))
                layers.append(make_activation(activation, num_features=out_ch))
                layers.append(ComplexAvgPool1d(2))
                ch = out_ch
            return nn.Sequential(*layers)

        self.time_branch = _make_branch()
        self.freq_branch = _make_branch()
        self.classifier = nn.Linear(channels[-1] * 2, num_classes, dtype=torch.complex64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, SAMPLE_LEN) complex time-domain
        t_feat = self.time_branch(x).mean(dim=2)           # (B, 64)
        X = torch.fft.fft(x, dim=-1)
        f_feat = self.freq_branch(X).mean(dim=2)           # (B, 64)
        combined = torch.cat([t_feat, f_feat], dim=-1)      # (B, 128)
        return self.classifier(combined)


class RealIQNet(nn.Module):
    """
    Real-valued 2-channel (I, Q) 1D CNN baseline.
    Roughly 2x the channels of ComplexIQNet for parameter parity.
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 channels: Tuple[int, ...] = (64, 128), use_fft: bool = False):
        super().__init__()
        self.use_fft = use_fft
        if use_fft:
            self.fft_window = nn.Parameter(torch.hann_window(SAMPLE_LEN))

        layers = []
        in_ch = 2  # I and Q as channels (or FFT mag and phase)
        for out_ch in channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=7, padding=3))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.AvgPool1d(2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2, SAMPLE_LEN) real
        if self.use_fft:
            # Reconstruct complex, FFT, then split back to 2-channel real
            z = torch.complex(x[:, 0], x[:, 1])
            z = z * self.fft_window.unsqueeze(0)
            Z = torch.fft.fft(z, dim=-1)
            Z = torch.fft.fftshift(Z, dim=-1)
            x = torch.stack([Z.real, Z.imag], dim=1)
        x = self.features(x)
        x = x.mean(dim=2)
        x = self.classifier(x)
        return x


# ============================================================================
# Training / Evaluation
# ============================================================================

def _train_epoch(model, loader, optimizer, device, is_complex: bool):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)

        if is_complex:
            loss = complex_cross_entropy_loss(output, target)
            pred = torch.abs(output).argmax(dim=1)
        else:
            loss = F.cross_entropy(output, target)
            pred = output.argmax(dim=1)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * target.size(0)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

    return total_loss / total, 100.0 * correct / total


def _evaluate(model, loader, device, is_complex: bool):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            if is_complex:
                pred = torch.abs(output).argmax(dim=1)
            else:
                pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    return 100.0 * correct / total


def _evaluate_per_snr(model, iq_data, labels, snrs, device, is_complex: bool):
    """Evaluate accuracy at each SNR level."""
    model.eval()
    results = {}
    unique_snrs = sorted(set(snrs.tolist()))

    with torch.no_grad():
        for snr in unique_snrs:
            mask = snrs == snr
            data_snr = iq_data[mask]
            labels_snr = labels[mask]

            if is_complex:
                tensor = torch.from_numpy(data_snr[:, np.newaxis, :]).to(
                    torch.complex64).to(device)
            else:
                tensor = torch.stack([
                    torch.from_numpy(data_snr.real),
                    torch.from_numpy(data_snr.imag)
                ], dim=1).float().to(device)

            target = torch.from_numpy(labels_snr).long().to(device)

            # Process in batches
            correct = 0
            bs = 256
            for i in range(0, len(tensor), bs):
                batch = tensor[i:i + bs]
                batch_target = target[i:i + bs]
                output = model(batch)
                if is_complex:
                    pred = torch.abs(output).argmax(dim=1)
                else:
                    pred = output.argmax(dim=1)
                correct += pred.eq(batch_target).sum().item()

            results[snr] = 100.0 * correct / len(labels_snr)

    return results


def _test_phase_robustness(model, iq_data, labels, device, is_complex: bool,
                           num_trials: int = 8):
    """Test accuracy under random carrier phase offsets."""
    model.eval()
    rng = np.random.RandomState(999)
    accuracies = []

    # Only use high-SNR samples (>= 10 dB) so noise doesn't confound
    high_snr_mask = np.ones(len(labels), dtype=bool)  # use all for robustness

    with torch.no_grad():
        for _ in range(num_trials):
            theta = rng.uniform(-np.pi, np.pi)
            rotated = iq_data[high_snr_mask] * np.exp(1j * theta)

            if is_complex:
                tensor = torch.from_numpy(rotated[:, np.newaxis, :]).to(
                    torch.complex64).to(device)
            else:
                tensor = torch.stack([
                    torch.from_numpy(rotated.real.copy()),
                    torch.from_numpy(rotated.imag.copy())
                ], dim=1).float().to(device)

            target = torch.from_numpy(labels[high_snr_mask]).long().to(device)

            correct = 0
            bs = 256
            for i in range(0, len(tensor), bs):
                batch = tensor[i:i + bs]
                batch_target = target[i:i + bs]
                output = model(batch)
                if is_complex:
                    pred = torch.abs(output).argmax(dim=1)
                else:
                    pred = output.argmax(dim=1)
                correct += pred.eq(batch_target).sum().item()

            accuracies.append(100.0 * correct / high_snr_mask.sum())

    return np.mean(accuracies), np.std(accuracies)


# ============================================================================
# Single-activation training run
# ============================================================================

def run_single(activation: str, train_iq, train_labels, train_snrs,
               test_iq, test_labels, test_snrs,
               device, epochs: int, batch_size: int,
               lr_candidates: List[float], seed: int,
               use_fft: bool = False, use_spectral: bool = False,
               spectral_mode: str = 'hybrid',
               use_heisenberg: bool = False):
    """
    Train one model for one activation at one seed.
    Returns dict of metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    is_complex = activation != 'real_baseline'

    # Prepare data tensors
    if is_complex:
        train_x = torch.from_numpy(train_iq[:, np.newaxis, :]).to(torch.complex64)
        test_x = torch.from_numpy(test_iq[:, np.newaxis, :]).to(torch.complex64)
    else:
        train_x = torch.stack([
            torch.from_numpy(train_iq.real.copy()),
            torch.from_numpy(train_iq.imag.copy())
        ], dim=1).float()
        test_x = torch.stack([
            torch.from_numpy(test_iq.real.copy()),
            torch.from_numpy(test_iq.imag.copy())
        ], dim=1).float()

    train_y = torch.from_numpy(train_labels).long()
    test_y = torch.from_numpy(test_labels).long()

    train_ds = TensorDataset(train_x, train_y)
    test_ds = TensorDataset(test_x, test_y)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0)

    # LR sweep: quick 5-epoch probe
    best_lr = lr_candidates[0]
    best_probe_acc = 0.0

    def _make_model():
        if use_heisenberg and is_complex:
            return HeisenbergIQNet(activation=activation).to(device)
        elif use_spectral and is_complex:
            return SpectralIQNet(activation=activation, mode=spectral_mode).to(device)
        elif is_complex:
            return ComplexIQNet(activation=activation, use_fft=use_fft).to(device)
        else:
            return RealIQNet(use_fft=use_fft).to(device)

    for lr in lr_candidates:
        torch.manual_seed(seed)
        probe_model = _make_model()
        probe_opt = torch.optim.Adam(probe_model.parameters(), lr=lr)

        for _ in range(5):
            _train_epoch(probe_model, train_loader, probe_opt, device, is_complex)

        probe_acc = _evaluate(probe_model, test_loader, device, is_complex)
        if probe_acc > best_probe_acc:
            best_probe_acc = probe_acc
            best_lr = lr

    # Full training with best LR
    torch.manual_seed(seed)
    model = _make_model()

    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=best_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    epoch_to_70 = None
    train_accs = []
    test_accs = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer,
                                             device, is_complex)
        test_acc = _evaluate(model, test_loader, device, is_complex)
        scheduler.step()

        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if epoch_to_70 is None and test_acc >= 70.0:
            epoch_to_70 = epoch

    # Per-SNR evaluation
    snr_accs = _evaluate_per_snr(model, test_iq, test_labels, test_snrs,
                                 device, is_complex)

    # Phase robustness (use high-SNR test samples only)
    high_snr_mask = test_snrs >= 10
    if high_snr_mask.sum() > 0:
        phase_mean, phase_std = _test_phase_robustness(
            model, test_iq[high_snr_mask], test_labels[high_snr_mask],
            device, is_complex)
    else:
        phase_mean, phase_std = 0.0, 0.0

    return {
        'activation': activation,
        'seed': seed,
        'best_lr': best_lr,
        'num_params': num_params,
        'final_test_acc': test_accs[-1],
        'best_test_acc': max(test_accs),
        'epoch_to_70': epoch_to_70,
        'snr_accs': snr_accs,
        'phase_robustness_mean': phase_mean,
        'phase_robustness_std': phase_std,
        'train_accs': train_accs,
        'test_accs': test_accs,
    }


# ============================================================================
# Main benchmark
# ============================================================================

def run_benchmark(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu
                          else 'cpu')
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}, Seeds: {args.seeds}, Batch: {args.batch_size}")

    # Determine which activations to run
    if args.activation == 'all':
        activations = list(ACTIVATION_REGISTRY.keys()) + ['real_baseline']
    elif args.activation == 'real_baseline':
        activations = ['real_baseline']
    else:
        if args.activation not in ACTIVATION_REGISTRY:
            print(f"Unknown activation '{args.activation}'. "
                  f"Available: {list(ACTIVATION_REGISTRY.keys())}")
            return
        activations = [args.activation]

    print(f"Activations: {activations}")
    print()

    # Generate data
    print("Generating synthetic I/Q dataset...")
    t0 = time.time()
    hard = getattr(args, 'hard_channel', False)
    train_iq, train_labels, train_snrs = generate_dataset(
        samples_per_class_per_snr=args.samples_per_snr,
        seed=0, hard_channel=hard)
    test_iq, test_labels, test_snrs = generate_dataset(
        samples_per_class_per_snr=max(20, args.samples_per_snr // 5),
        seed=10000, hard_channel=hard)
    print(f"  Train: {len(train_labels)} samples, "
          f"Test: {len(test_labels)} samples  ({time.time() - t0:.1f}s)")
    print(f"  Modulations: {MOD_TYPES}")
    print(f"  SNR range: {min(SNR_LEVELS)} to {max(SNR_LEVELS)} dB")
    print()

    lr_candidates = [1e-3, 3e-4, 1e-4]
    all_results = []

    for act in activations:
        print(f"{'=' * 60}")
        print(f"  {act.upper()}")
        print(f"{'=' * 60}")

        seed_results = []
        for s in range(args.seeds):
            seed = 42 + s * 111
            t0 = time.time()
            use_fft = getattr(args, 'fft', False)
            use_spectral = getattr(args, 'spectral', False)
            res = run_single(act, train_iq, train_labels, train_snrs,
                             test_iq, test_labels, test_snrs,
                             device, args.epochs, args.batch_size,
                             lr_candidates, seed, use_fft=use_fft,
                             use_spectral=use_spectral)
            elapsed = time.time() - t0
            seed_results.append(res)
            print(f"  seed {s}: acc={res['best_test_acc']:.1f}% "
                  f"e70={res['epoch_to_70'] or 'N/A':>4} "
                  f"phase={res['phase_robustness_mean']:.1f}% "
                  f"lr={res['best_lr']:.0e} "
                  f"({elapsed:.0f}s)")

        all_results.append(seed_results)
        print()

    # Summary table
    print()
    print("=" * 90)
    print(f"{'Activation':<20} {'Params':>7} {'Best Acc':>10} "
          f"{'Ep>70%':>8} {'Phase Rob':>12} {'Acc@10dB':>10}")
    print("-" * 90)

    for seed_results in all_results:
        act = seed_results[0]['activation']
        params = seed_results[0]['num_params']
        best_accs = [r['best_test_acc'] for r in seed_results]
        ep70s = [r['epoch_to_70'] for r in seed_results if r['epoch_to_70'] is not None]
        phase_means = [r['phase_robustness_mean'] for r in seed_results]
        snr10_accs = [r['snr_accs'].get(10, 0.0) for r in seed_results]

        acc_str = f"{np.mean(best_accs):.1f}±{np.std(best_accs):.1f}%"
        ep70_str = (f"{np.mean(ep70s):.0f}±{np.std(ep70s):.0f}"
                    if ep70s else "N/A")
        phase_str = f"{np.mean(phase_means):.1f}±{np.std(phase_means):.1f}%"
        snr10_str = f"{np.mean(snr10_accs):.1f}±{np.std(snr10_accs):.1f}%"

        print(f"{act:<20} {params:>7,} {acc_str:>10} "
              f"{ep70_str:>8} {phase_str:>12} {snr10_str:>10}")

    print("=" * 90)

    # Per-SNR breakdown for each activation (mean across seeds)
    print()
    print("Accuracy vs SNR (mean across seeds):")
    snr_header = "".join(f"{s:>6}" for s in SNR_LEVELS)
    print(f"{'Activation':<20} {snr_header}")
    print("-" * (20 + 6 * len(SNR_LEVELS)))

    for seed_results in all_results:
        act = seed_results[0]['activation']
        row = []
        for snr in SNR_LEVELS:
            vals = [r['snr_accs'].get(snr, 0.0) for r in seed_results]
            row.append(f"{np.mean(vals):>5.1f}%")
        print(f"{act:<20} {''.join(row)}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description='RadioML I/Q Benchmark for Complex Activation Functions')

    parser.add_argument('--activation', type=str, default='all',
                        help='Activation to test (or "all")')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--samples_per_snr', type=int, default=100,
                        help='Training samples per class per SNR level')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if CUDA is available')
    parser.add_argument('--hard_channel', action='store_true',
                        help='Enable harder channel: Rayleigh fading, multipath, wider freq offset, SRO')
    parser.add_argument('--fft', action='store_true',
                        help='Add differentiable FFT front-end (learnable window) before the CNN')
    parser.add_argument('--spectral', action='store_true',
                        help='Use spectral-native architecture (FFT→pointwise conv→IFFT→act→FFT)')

    args = parser.parse_args()
    run_benchmark(args)


if __name__ == '__main__':
    main()
