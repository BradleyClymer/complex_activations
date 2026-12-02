"""
Complex-Valued Convolutional Neural Network Implementation

This module implements complex-valued convolutional layers and networks for image classification.
Designed to be easily extensible to ResNet architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
from typing import List, Tuple, Optional, Union
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt


# ============================================================================
# Complex-Valued Layers
# ============================================================================

class ComplexConv2d(nn.Module):
    """
    Complex-valued 2D convolutional layer.
    Performs convolution on complex-valued inputs.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]] = 1, padding: Union[int, Tuple[int, int]] = 0,
                 dilation: Union[int, Tuple[int, int]] = 1, groups: int = 1, bias: bool = True):
        super(ComplexConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups

        # Initialize complex weights
        self.weight = nn.Parameter(torch.zeros(out_channels, in_channels // groups, *self.kernel_size, dtype=torch.complex64))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.complex64))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier/Glorot initialization for complex weights
        fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        fan_out = self.out_channels * self.kernel_size[0] * self.kernel_size[1]
        std = np.sqrt(2.0 / (fan_in + fan_out))

        # Initialize real and imaginary parts separately
        real_part = torch.randn_like(self.weight.real) * std
        imag_part = torch.randn_like(self.weight.imag) * std
        self.weight.data = torch.complex(real_part, imag_part)

        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Perform complex convolution by separating real and imaginary parts
        # Complex multiplication: (a + bi) * (c + di) = (ac - bd) + (ad + bc)i

        # Split input and weights into real and imaginary parts
        x_real, x_imag = x.real, x.imag
        w_real, w_imag = self.weight.real, self.weight.imag

        # Compute real part: ac - bd
        real_part = F.conv2d(x_real, w_real, stride=self.stride, padding=self.padding,
                            dilation=self.dilation, groups=self.groups)
        real_part -= F.conv2d(x_imag, w_imag, stride=self.stride, padding=self.padding,
                             dilation=self.dilation, groups=self.groups)

        # Compute imaginary part: ad + bc
        imag_part = F.conv2d(x_real, w_imag, stride=self.stride, padding=self.padding,
                            dilation=self.dilation, groups=self.groups)
        imag_part += F.conv2d(x_imag, w_real, stride=self.stride, padding=self.padding,
                             dilation=self.dilation, groups=self.groups)

        # Combine into complex tensor
        output = torch.complex(real_part, imag_part)

        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)

        return output


class ComplexMaxPool2d(nn.Module):
    """
    Complex-valued max pooling layer.
    Pools based on magnitude of complex values.
    """

    def __init__(self, kernel_size: Union[int, Tuple[int, int]], stride: Optional[Union[int, Tuple[int, int]]] = None,
                 padding: Union[int, Tuple[int, int]] = 0):
        super(ComplexMaxPool2d, self).__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if stride is not None else self.kernel_size
        self.stride = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute magnitude
        magnitude = torch.abs(x)

        # Unfold the input to get all values in each pooling window
        batch_size, channels, height, width = x.shape
        x_unfold = F.unfold(x, self.kernel_size, stride=self.stride, padding=self.padding)
        magnitude_unfold = F.unfold(magnitude, self.kernel_size, stride=self.stride, padding=self.padding)

        # Reshape for easier processing
        x_unfold = x_unfold.view(batch_size, channels, self.kernel_size[0] * self.kernel_size[1], -1)
        magnitude_unfold = magnitude_unfold.view(batch_size, channels, self.kernel_size[0] * self.kernel_size[1], -1)

        # Find indices of maximum magnitude in each window
        max_indices = torch.argmax(magnitude_unfold, dim=2, keepdim=True)

        # Gather complex values at maximum magnitude positions
        output = torch.gather(x_unfold, 2, max_indices).squeeze(2)

        # Calculate output spatial dimensions
        out_height = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_width = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1

        # Reshape to proper output dimensions
        output = output.view(batch_size, channels, out_height, out_width)

        return output


class ComplexAvgPool2d(nn.Module):
    """
    Complex-valued average pooling layer.
    Computes average of complex values in each window.
    """

    def __init__(self, kernel_size: Union[int, Tuple[int, int]], stride: Optional[Union[int, Tuple[int, int]]] = None,
                 padding: Union[int, Tuple[int, int]] = 0):
        super(ComplexAvgPool2d, self).__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if stride is not None else self.kernel_size
        self.stride = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split into real and imaginary parts
        x_real = F.avg_pool2d(x.real, self.kernel_size, stride=self.stride, padding=self.padding)
        x_imag = F.avg_pool2d(x.imag, self.kernel_size, stride=self.stride, padding=self.padding)

        return torch.complex(x_real, x_imag)


class ComplexBatchNorm2d(nn.Module):
    """
    Complex-valued 2D batch normalization.
    Normalizes complex-valued feature maps.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super(ComplexBatchNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Learnable parameters
        self.weight = nn.Parameter(torch.ones(num_features, dtype=torch.complex64))
        self.bias = nn.Parameter(torch.zeros(num_features, dtype=torch.complex64))

        # Running statistics
        self.register_buffer('running_mean', torch.zeros(num_features, dtype=torch.complex64))
        self.register_buffer('running_var', torch.ones(num_features, dtype=torch.float32))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # Compute batch statistics
            batch_mean = x.mean(dim=(0, 2, 3), keepdim=True)
            centered = x - batch_mean
            batch_var = (centered.conj() * centered).real.mean(dim=(0, 2, 3), keepdim=True)

            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean.squeeze()
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var.squeeze()
            self.num_batches_tracked += 1
        else:
            # Use running statistics
            batch_mean = self.running_mean.view(1, -1, 1, 1)
            batch_var = self.running_var.view(1, -1, 1, 1)
            centered = x - batch_mean

        # Normalize
        normalized = centered / torch.sqrt(batch_var + self.eps)

        # Apply learnable parameters
        weight = self.weight.view(1, -1, 1, 1)
        bias = self.bias.view(1, -1, 1, 1)
        return normalized * weight + bias


# ============================================================================
# Complex-Valued Activation Functions (reuse from existing code)
# ============================================================================

class ComplexReLU(nn.Module):
    """Apply ReLU to both real and imaginary parts."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.complex(F.relu(x.real), F.relu(x.imag))


class ComplexCardioid(nn.Module):
    """Cardioid activation function for complex numbers."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase = torch.angle(x)
        return 0.5 * (1 + torch.cos(phase)) * x


class ComplexModReLU(nn.Module):
    """Modular ReLU for complex numbers."""
    def __init__(self, threshold: float = 0.0):
        super(ComplexModReLU, self).__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(x)
        mask = magnitude > self.threshold
        return x * mask.to(x.dtype)


class ComplexSin(nn.Module):
    """Sinusoidal activation function for complex numbers."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class ComplexEuler(nn.Module):
    """
    Euler activation with learnable magnitude threshold and phase shift.
    f(z) = ReLU(|z| - tau) * exp(i * (angle(z) + phi))

    The original relu(|z|) was the identity (|z| >= 0 always), making the
    whole function linear. Subtracting a learnable threshold tau from the
    magnitude before ReLU introduces a real nonlinearity: values with
    |z| < tau are zeroed, creating sparsity. The learnable phase shift phi
    lets each channel select a preferred phase direction.

    tau is initialized near 0.5 so that after BatchNorm (Rayleigh-distributed
    magnitudes with E[|z|^2]=1) roughly 22% of activations are zeroed.
    """
    def __init__(self, num_features=None):
        super(ComplexEuler, self).__init__()
        if num_features is not None:
            self.phi = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.tau = nn.Parameter(torch.full((num_features, 1, 1), 0.5))
            self.per_channel = True
        else:
            self.phi = nn.Parameter(torch.zeros(1))
            self.tau = nn.Parameter(torch.tensor(0.5))
            self.per_channel = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(x)
        phase = torch.angle(x)

        # Threshold magnitude — this is where the nonlinearity lives
        gated_mag = F.relu(magnitude - self.tau)

        phase_shifted = phase + self.phi

        return gated_mag * torch.exp(1j * phase_shifted)


class ComplexSinc(nn.Module):
    """
    Sinc activation applied to magnitude, preserving phase.
    sinc_act(z) = sinc(|z|) * exp(i * angle(z))
    where sinc(r) = sin(pi*r)/(pi*r) for real r >= 0.

    Applying sinc to the full complex number causes exponential blowup
    (sinh grows along the imaginary axis), so we apply it to magnitude only.
    This acts as a bounded, oscillatory gate on magnitude while preserving
    phase information — analogous to how ModReLU operates on magnitude.
    """
    def __init__(self):
        super(ComplexSinc, self).__init__()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        phase = torch.angle(z)
        sinc_mag = torch.sinc(magnitude)
        return sinc_mag * torch.exp(1j * phase)


class ComplexSincExact(nn.Module):
    """
    Learnable sinc activation on magnitude with scale parameter.
    sinc_act(z) = sinc(alpha * |z|) * exp(i * angle(z))
    where alpha is a learnable scale controlling the sinc lobe width.

    The scale parameter lets the network learn how aggressively to gate
    magnitudes. Small alpha ≈ identity near zero; large alpha activates
    the oscillatory nulling behavior of sinc.
    """
    def __init__(self, num_features=None):
        super(ComplexSincExact, self).__init__()
        if num_features is not None:
            self.alpha = nn.Parameter(torch.ones(num_features, 1, 1))
        else:
            self.alpha = nn.Parameter(torch.ones(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        phase = torch.angle(z)
        scaled_mag = self.alpha.abs() * magnitude
        sinc_mag = torch.sinc(scaled_mag)
        return sinc_mag * torch.exp(1j * phase)


class ComplexModReLUProper(nn.Module):
    """
    Proper modReLU from Arjovsky, Shah, Bengio 2016.
    f(z) = ReLU(|z| + b) * z / (|z| + eps)
    U(1)-equivariant: f(e^{iθ}z) = e^{iθ}f(z).
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexModReLUProper, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.bias = nn.Parameter(torch.full((num_features, 1, 1), -0.5))
        else:
            self.bias = nn.Parameter(torch.tensor(-0.5))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        gated_mag = F.relu(magnitude + self.bias)
        return gated_mag * z / (magnitude + self.eps)


class ComplexCardioidLearnable(nn.Module):
    """
    Learnable-direction cardioid without trigonometry.
    f(z) = 0.5 * (1 + Re(z * exp(-i*phi)) / (|z| + eps)) * z
    Recovers standard cardioid at phi=0; avoids torch.angle and torch.cos.
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexCardioidLearnable, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.phi = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.phi = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        rotator = torch.exp(-1j * self.phi)
        cos_term = (z * rotator).real / (magnitude + self.eps)
        gate = 0.5 * (1.0 + cos_term)
        return gate * z


class ComplexUnifiedGate(nn.Module):
    """
    Unified magnitude-phase gate.
    f(z) = z * sigmoid(beta*(|z| - tau) + gamma*Re(z*exp(-i*phi))/(|z|+eps))
    At gamma=0 behaves as smooth modReLU (equivariant); as gamma grows
    it becomes a directional gate. Bounded gain: |f(z)| <= |z|.
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexUnifiedGate, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.beta = nn.Parameter(torch.full((num_features, 1, 1), 4.0))
            self.tau = nn.Parameter(torch.full((num_features, 1, 1), 0.5))
            self.gamma = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.phi = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.beta = nn.Parameter(torch.tensor(4.0))
            self.tau = nn.Parameter(torch.tensor(0.5))
            self.gamma = nn.Parameter(torch.tensor(0.0))
            self.phi = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        rotator = torch.exp(-1j * self.phi)
        cos_term = (z * rotator).real / (magnitude + self.eps)
        logit = self.beta * (magnitude - self.tau) + self.gamma * cos_term
        gate = torch.sigmoid(logit)
        return z * gate


class ComplexRotatedReLU(nn.Module):
    """
    Rotated Split ReLU: learn a per-channel rotation before applying split ReLU.
    f(z) = exp(iα) · relu_split(exp(-iα) · z)

    At α=0 this is standard split ReLU. The learned rotation lets each channel
    align its quadrant boundaries to the constellation geometry it detects,
    absorbing carrier phase offsets that standard ReLU forces earlier layers
    to undo. Same 4-DOF piecewise-linear Jacobian, same gradient simplicity.
    """
    def __init__(self, num_features=None):
        super(ComplexRotatedReLU, self).__init__()
        if num_features is not None:
            self.alpha = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        rotator = torch.exp(-1j * self.alpha)
        w = z * rotator
        out = torch.complex(F.relu(w.real), F.relu(w.imag))
        return out * rotator.conj()


class ComplexWirtingerPReLU(nn.Module):
    """
    Complex Wirtinger PReLU: project onto two independently learnable directions.
    f(z) = max(Re(w1*·z), 0) + i·max(Re(w2*·z), 0)

    At w1=(1,0), w2=(0,1) this is standard split ReLU. The two projection
    directions can point anywhere, giving a fully learnable piecewise-linear
    partition of the complex plane. For 8PSK this can learn 22.5° decision
    boundaries instead of being locked to 0°/90°. All Cartesian, no branch cut.

    Parameters stored as real pairs to avoid PyTorch conjugate-tensor issues.
    """
    def __init__(self, num_features=None):
        super(ComplexWirtingerPReLU, self).__init__()
        if num_features is not None:
            self.w1_re = nn.Parameter(torch.ones(num_features, 1, 1))
            self.w1_im = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.w2_re = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.w2_im = nn.Parameter(torch.ones(num_features, 1, 1))
        else:
            self.w1_re = nn.Parameter(torch.ones(1))
            self.w1_im = nn.Parameter(torch.zeros(1))
            self.w2_re = nn.Parameter(torch.zeros(1))
            self.w2_im = nn.Parameter(torch.ones(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        proj1 = z.real * self.w1_re + z.imag * self.w1_im
        proj2 = z.real * self.w2_re + z.imag * self.w2_im
        return torch.complex(F.relu(proj1), F.relu(proj2))


class ComplexWirtingerFull(nn.Module):
    """
    Full Wirtinger: 4 independent projections, 4 ReLUs, summed in pairs.

    out_re = ReLU(Re(w1*z)) + ReLU(Re(w2*z))
    out_im = ReLU(Re(w3*z)) + ReLU(Re(w4*z))

    Wirtinger PReLU uses 1 projection per output channel (2 total, 4 reals).
    This uses 2 per output channel (4 total, 8 reals). Each pair of ReLU'd
    projections creates a wedge-shaped active region (intersection of two
    halfplanes) rather than a single halfplane, giving up to 16 piecewise-
    linear regions vs Wirtinger PReLU's 4.

    Initialized so p2=p4=0, reducing to standard Wirtinger PReLU at init.
    """
    def __init__(self, num_features=None):
        super(ComplexWirtingerFull, self).__init__()
        if num_features is not None:
            sh = (num_features, 1, 1)
        else:
            sh = (1,)
        self.p1_re = nn.Parameter(torch.ones(sh))
        self.p1_im = nn.Parameter(torch.zeros(sh))
        self.p2_re = nn.Parameter(torch.zeros(sh))
        self.p2_im = nn.Parameter(torch.zeros(sh))
        self.p3_re = nn.Parameter(torch.zeros(sh))
        self.p3_im = nn.Parameter(torch.ones(sh))
        self.p4_re = nn.Parameter(torch.zeros(sh))
        self.p4_im = nn.Parameter(torch.zeros(sh))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x, y = z.real, z.imag
        out_re = F.relu(x * self.p1_re + y * self.p1_im) + F.relu(x * self.p2_re + y * self.p2_im)
        out_im = F.relu(x * self.p3_re + y * self.p3_im) + F.relu(x * self.p4_re + y * self.p4_im)
        return torch.complex(out_re, out_im)


class ComplexHarmonicGate(nn.Module):
    """
    Constellation-harmonic gate using polynomial invariants of discrete rotations.
    f(z) = z · σ(β|z| + γ1·Re(z²)/|z|² + γ2·Re(z⁴)/|z|⁴ + b)

    Re(z²)/|z|² = cos(2θ) detects 2-fold symmetry (BPSK).
    Re(z⁴)/|z|⁴ = cos(4θ) detects 4-fold symmetry (QPSK).
    Computed as polynomials of Re(z), Im(z) — no atan2, no branch cut.
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexHarmonicGate, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.beta = nn.Parameter(torch.full((num_features, 1, 1), 2.0))
            self.gamma1 = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.gamma2 = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.bias = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.beta = nn.Parameter(torch.tensor(2.0))
            self.gamma1 = nn.Parameter(torch.tensor(0.0))
            self.gamma2 = nn.Parameter(torch.tensor(0.0))
            self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r_sq = z.real ** 2 + z.imag ** 2
        r = torch.sqrt(r_sq + self.eps)
        z2_real = z.real ** 2 - z.imag ** 2
        z2_imag = 2 * z.real * z.imag
        z4_real = z2_real ** 2 - z2_imag ** 2
        cos2 = z2_real / (r_sq + self.eps)
        cos4 = z4_real / (r_sq ** 2 + self.eps)
        logit = self.beta * r + self.gamma1 * cos2 + self.gamma2 * cos4 + self.bias
        return z * torch.sigmoid(logit)


class ComplexCylindricalGate(nn.Module):
    """
    Branch-cut-free activation using the unit vector z/|z| directly.

    Never computes torch.angle(z). Phase is represented as the unit vector
    u = z/|z| = (cos θ, sin θ) in complex form, so there is no discontinuity
    at ±π. The activation applies:

      f(z) = g(r) * R_phi(u) * r

    where r = |z|, u = z/|z|,
      g(r)      = sigmoid(beta*(r - tau))   — smooth magnitude gate
      R_phi(u)  = u * exp(i*phi)            — learnable phase rotation

    The directional sensitivity comes from a dot product between the unit
    vector and a learnable reference direction (also a unit vector), computed
    entirely via Re(z * conj(ref)) — no angle extraction needed.
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexCylindricalGate, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.beta = nn.Parameter(torch.full((num_features, 1, 1), 4.0))
            self.tau = nn.Parameter(torch.full((num_features, 1, 1), 0.5))
            self.ref_angle = nn.Parameter(torch.zeros(num_features, 1, 1))
            self.dir_weight = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.beta = nn.Parameter(torch.tensor(4.0))
            self.tau = nn.Parameter(torch.tensor(0.5))
            self.ref_angle = nn.Parameter(torch.tensor(0.0))
            self.dir_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.abs(z)
        u = z / (r + self.eps)

        ref = torch.exp(1j * self.ref_angle)
        cos_similarity = (u * ref.conj()).real

        logit = self.beta * (r - self.tau) + self.dir_weight * cos_similarity
        gate = torch.sigmoid(logit)

        return z * gate


class ComplexS1Linear(nn.Module):
    """
    Activation operating on the S¹×R⁺ cylinder without angle extraction.

    Decomposes z into magnitude r and unit vector u = z/|z|, applies
    independent learned transforms to each, and recombines. The unit
    vector is rotated (not scaled) by a learnable per-channel angle,
    preserving the S¹ manifold structure. Magnitude gets a soft threshold.

    All operations use only |z|, Re(z), Im(z) — no atan2 anywhere.
    """
    def __init__(self, num_features=None, eps=1e-7):
        super(ComplexS1Linear, self).__init__()
        self.eps = eps
        if num_features is not None:
            self.bias = nn.Parameter(torch.full((num_features, 1, 1), -0.5))
            self.phi = nn.Parameter(torch.zeros(num_features, 1, 1))
        else:
            self.bias = nn.Parameter(torch.tensor(-0.5))
            self.phi = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.abs(z)
        gated_r = F.relu(r + self.bias)
        u = z / (r + self.eps)
        rotator = torch.exp(1j * self.phi)
        return gated_r * u * rotator


# ============================================================================
# Building Blocks for Extensibility
# ============================================================================

class ComplexConvBlock(nn.Module):
    """
    Basic convolutional block: Conv -> BatchNorm -> Activation -> Pool
    Building block for more complex architectures.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, activation: str = 'relu',
                 pool_size: Optional[int] = None, pool_type: str = 'max'):
        super(ComplexConvBlock, self).__init__()

        self.conv = ComplexConv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = ComplexBatchNorm2d(out_channels)

        # Activation
        if activation == 'relu':
            self.activation = ComplexReLU()
        elif activation == 'cardioid':
            self.activation = ComplexCardioid()
        elif activation == 'modrelu':
            self.activation = ComplexModReLU()
        elif activation in ['sin', 'sinusoidal']:
            self.activation = ComplexSin()
        elif activation == 'euler':
            self.activation = ComplexEuler(num_features=out_channels)
        elif activation == 'sinc':
            self.activation = ComplexSinc()
        elif activation == 'sinc_exact':
            self.activation = ComplexSincExact(num_features=out_channels)
        elif activation == 'modrelu_proper':
            self.activation = ComplexModReLUProper(num_features=out_channels)
        elif activation == 'cardioid_learnable':
            self.activation = ComplexCardioidLearnable(num_features=out_channels)
        elif activation == 'unified_gate':
            self.activation = ComplexUnifiedGate(num_features=out_channels)
        elif activation == 'cylindrical_gate':
            self.activation = ComplexCylindricalGate(num_features=out_channels)
        elif activation == 's1_linear':
            self.activation = ComplexS1Linear(num_features=out_channels)
        elif activation == 'rotated_relu':
            self.activation = ComplexRotatedReLU(num_features=out_channels)
        elif activation == 'wirtinger_prelu':
            self.activation = ComplexWirtingerPReLU(num_features=out_channels)
        elif activation == 'harmonic_gate':
            self.activation = ComplexHarmonicGate(num_features=out_channels)
        else:
            self.activation = ComplexReLU()

        # Pooling
        self.pool = None
        if pool_size is not None:
            if pool_type == 'max':
                self.pool = ComplexMaxPool2d(pool_size)
            elif pool_type == 'avg':
                self.pool = ComplexAvgPool2d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        if self.pool is not None:
            x = self.pool(x)
        return x


class ComplexResidualBlock(nn.Module):
    """
    Residual block for complex-valued networks.
    Foundation for ResNet architectures.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, activation: str = 'relu'):
        super(ComplexResidualBlock, self).__init__()

        # Main path
        self.conv1 = ComplexConv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = ComplexBatchNorm2d(out_channels)
        self.conv2 = ComplexConv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = ComplexBatchNorm2d(out_channels)

        # Shortcut path
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                ComplexConv2d(in_channels, out_channels, 1, stride, 0),
                ComplexBatchNorm2d(out_channels)
            )

        # Activation
        if activation == 'relu':
            self.activation = ComplexReLU()
        elif activation == 'cardioid':
            self.activation = ComplexCardioid()
        elif activation == 'modrelu':
            self.activation = ComplexModReLU()
        elif activation in ['sin', 'sinusoidal']:
            self.activation = ComplexSin()
        elif activation == 'euler':
            self.activation = ComplexEuler(num_features=out_channels)
        elif activation == 'sinc':
            self.activation = ComplexSinc()
        elif activation == 'sinc_exact':
            self.activation = ComplexSincExact(num_features=out_channels)
        elif activation == 'modrelu_proper':
            self.activation = ComplexModReLUProper(num_features=out_channels)
        elif activation == 'cardioid_learnable':
            self.activation = ComplexCardioidLearnable(num_features=out_channels)
        elif activation == 'unified_gate':
            self.activation = ComplexUnifiedGate(num_features=out_channels)
        elif activation == 'cylindrical_gate':
            self.activation = ComplexCylindricalGate(num_features=out_channels)
        elif activation == 's1_linear':
            self.activation = ComplexS1Linear(num_features=out_channels)
        elif activation == 'rotated_relu':
            self.activation = ComplexRotatedReLU(num_features=out_channels)
        elif activation == 'wirtinger_prelu':
            self.activation = ComplexWirtingerPReLU(num_features=out_channels)
        elif activation == 'harmonic_gate':
            self.activation = ComplexHarmonicGate(num_features=out_channels)
        else:
            self.activation = ComplexReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.activation(out)

        return out


# ============================================================================
# Complex CNN Architecture
# ============================================================================

class ComplexCNN(nn.Module):
    """
    Small complex-valued CNN for image classification.
    Easily extensible to larger architectures.
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3,
                 activation: str = 'relu', use_residual: bool = False):
        super(ComplexCNN, self).__init__()
        self.use_residual = use_residual

        if not use_residual:
            # Simple CNN architecture (small for CPU training)
            self.features = nn.Sequential(
                # Block 1: 3 -> 32 channels, 32x32 -> 16x16
                ComplexConvBlock(in_channels, 32, kernel_size=3, padding=1,
                               activation=activation, pool_size=2),

                # Block 2: 32 -> 64 channels, 16x16 -> 8x8
                ComplexConvBlock(32, 64, kernel_size=3, padding=1,
                               activation=activation, pool_size=2),

                # Block 3: 64 -> 128 channels, 8x8 -> 4x4
                ComplexConvBlock(64, 128, kernel_size=3, padding=1,
                               activation=activation, pool_size=2),
            )

            # Global average pooling to reduce spatial dimensions
            self.global_pool = ComplexAvgPool2d(4)  # Assuming input is 32x32 (CIFAR)

            # Classifier
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, num_classes, dtype=torch.complex64)
            )
        else:
            # ResNet-style architecture
            self.initial = ComplexConvBlock(in_channels, 32, kernel_size=3, padding=1,
                                          activation=activation, pool_size=None)

            # Residual blocks
            self.layer1 = self._make_layer(32, 32, 2, stride=1, activation=activation)
            self.layer2 = self._make_layer(32, 64, 2, stride=2, activation=activation)
            self.layer3 = self._make_layer(64, 128, 2, stride=2, activation=activation)

            # Global average pooling
            self.global_pool = nn.AdaptiveAvgPool2d(1)

            # Classifier
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, num_classes, dtype=torch.complex64)
            )

    def _make_layer(self, in_channels: int, out_channels: int, num_blocks: int,
                   stride: int, activation: str) -> nn.Sequential:
        """Helper function to create residual layers."""
        layers = []
        layers.append(ComplexResidualBlock(in_channels, out_channels, stride, activation))
        for _ in range(1, num_blocks):
            layers.append(ComplexResidualBlock(out_channels, out_channels, 1, activation))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_residual:
            x = self.features(x)
            x = self.global_pool(x)
            x = self.classifier(x)
        else:
            x = self.initial(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.global_pool(x)
            x = self.classifier(x)

        return x


# ============================================================================
# Dataset Handling
# ============================================================================

class ComplexImageDataset(Dataset):
    """
    Dataset wrapper that converts real-valued images to complex.
    """

    def __init__(self, dataset, transform_type: str = 'direct'):
        """
        Args:
            dataset: Original dataset (e.g., CIFAR-10)
            transform_type: 'direct' (add zero imaginary) or 'fft' (frequency domain)
        """
        self.dataset = dataset
        self.transform_type = transform_type

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]

        # Convert to complex
        if self.transform_type == 'fft':
            # Apply 2D FFT
            img_complex = torch.fft.fft2(img)
        else:
            # Direct conversion (add zero imaginary part)
            img_complex = img.to(torch.complex64)

        return img_complex, label


# ============================================================================
# Loss Function
# ============================================================================

def complex_cross_entropy_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss for complex-valued predictions."""
    # Take magnitude of complex predictions
    pred_magnitude = torch.abs(pred)
    return F.cross_entropy(pred_magnitude, target)


# ============================================================================
# Training and Evaluation
# ============================================================================

def train_epoch(model: nn.Module, train_loader: DataLoader, optimizer: optim.Optimizer,
                device: torch.device) -> Tuple[float, float]:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = complex_cross_entropy_loss(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = torch.abs(output).argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

    avg_loss = running_loss / len(train_loader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Tuple[float, float, dict]:
    """Evaluate the model."""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += complex_cross_entropy_loss(output, target).item()
            pred = torch.abs(output).argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total

    # Calculate additional metrics
    metrics = {
        'accuracy': accuracy / 100.0,
        'precision': precision_score(all_targets, all_preds, average='macro', zero_division=0),
        'recall': recall_score(all_targets, all_preds, average='macro', zero_division=0),
        'f1': f1_score(all_targets, all_preds, average='macro', zero_division=0)
    }

    return avg_loss, accuracy, metrics


# ============================================================================
# Main Training Script
# ============================================================================

def main():
    # Import torchvision here to avoid issues when just importing the module
    import torchvision
    import torchvision.transforms as transforms

    # Configuration
    config = {
        'batch_size': 64,  # Small for CPU
        'epochs': 10,  # Quick training for testing
        'learning_rate': 0.001,
        'dataset': 'CIFAR10',
        'activation': 'relu',  # Can be 'relu', 'cardioid', 'modrelu'
        'use_residual': False,  # Set True for ResNet-style
        'transform_type': 'direct',  # 'direct' or 'fft'
        'device': 'cpu'  # Force CPU for debugging
    }

    print("Complex CNN Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()

    # Device
    device = torch.device(config['device'])
    print(f"Using device: {device}")

    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    if config['dataset'] == 'CIFAR10':
        train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        num_classes = 10
    elif config['dataset'] == 'CIFAR100':
        train_dataset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {config['dataset']}")

    # Wrap datasets for complex conversion
    train_dataset = ComplexImageDataset(train_dataset, config['transform_type'])
    test_dataset = ComplexImageDataset(test_dataset, config['transform_type'])

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)

    # Model
    model = ComplexCNN(num_classes=num_classes, activation=config['activation'],
                      use_residual=config['use_residual']).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Training loop
    print("Starting training...")
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []

    for epoch in range(1, config['epochs'] + 1):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)

        # Evaluate
        test_loss, test_acc, metrics = evaluate(model, test_loader, device)

        # Step scheduler
        scheduler.step()

        # Record metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

        epoch_time = time.time() - start_time

        print(f"Epoch {epoch}/{config['epochs']}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%, "
              f"Time: {epoch_time:.2f}s")

    print("\nTraining completed!")
    print(f"Final Test Accuracy: {test_accuracies[-1]:.2f}%")
    print(f"Final Test Metrics:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f}")

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label='Train')
    ax1.plot(test_losses, label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accuracies, label='Train')
    ax2.plot(test_accuracies, label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('complex_cnn_training.png', dpi=150)
    plt.show()

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'final_metrics': metrics
    }, 'complex_cnn_model.pth')
    print("\nModel saved to 'complex_cnn_model.pth'")


if __name__ == '__main__':
    main()