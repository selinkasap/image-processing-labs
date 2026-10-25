"""ECE 60141 Lab 3: operators and MAP reconstruction functions.

Independent implementation of the specification at:
https://cabouman.github.io/grad_labs/labs-60141/lab3/index.html
No experiments, file loading, plotting, or global settings run at import time.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F


def load_pgm(path):
    """Read the supplied P5 file at path; return an (H,W) float64 tensor /255."""
    with open(path, "rb") as stream:
        if stream.readline().strip() != b"P5":
            raise ValueError("Expected the course's binary P5 PGM file.")
        width, height = map(int, stream.readline().split())
        if int(stream.readline()) != 255:
            raise ValueError("Expected an 8-bit PGM with maximum value 255.")
        pixels = np.frombuffer(stream.read(), dtype=np.uint8)
        if pixels.size != height * width:
            raise ValueError("PGM payload size does not match its dimensions.")
    return torch.tensor(pixels.reshape(height, width) / 255.0,
                        dtype=torch.float64)


def load_kernel(path):
    """Read text at path; return a (Ka,Kb) float64 kernel without rescaling it."""
    a = torch.tensor(np.loadtxt(path, ndmin=2), dtype=torch.float64)
    if not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("Kernel must contain finite nonnegative numbers.")
    if not math.isclose(a.sum().item(), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Use the supplied, already normalized kernel file.")
    return a


def _check_image(x):
    """Validate a nonempty (H,W) float64 tensor x; return None."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.numel() == 0:
        raise ValueError("Expected a nonempty two-dimensional torch tensor.")
    if x.dtype != torch.float64:
        raise TypeError("Lab 3 requires torch.float64; do not use float32.")


def _variance(sigma):
    """Validate positive finite scalar sigma; return its squared value."""
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Standard deviations must be positive and finite.")
    return sigma * sigma


def _circular_correlation(x, weight):
    """Correlate (H,W) x with odd 2-D weight; return same-sized float64 data."""
    _check_image(x)
    _check_image(weight)
    if x.device != weight.device:
        raise ValueError("Image and kernel must be on the same device.")
    kh, kw = weight.shape
    if kh % 2 != 1 or kw % 2 != 1:
        raise ValueError("Both kernel dimensions must be odd.")
    ph, pw = kh // 2, kw // 2
    if ph > x.shape[0] or pw > x.shape[1]:
        raise ValueError("Image too small for this circular padding size.")
    padded = F.pad(x[None, None], (pw, pw, ph, ph), mode="circular")
    return F.conv2d(padded, weight[None, None])[0, 0]


def forward(x, a):
    """Apply A to (H,W) float64 x using odd (Ka,Kb) a; return (H,W) Ax."""
    # conv2d is correlation: the flip implements true convolution.
    return _circular_correlation(x, torch.flip(a, dims=(0, 1)))


def adjoint_autograd(v, a):
    """Return (H,W) A^t v from differentiation; v and a are float64 tensors."""
    with torch.enable_grad():
        x = torch.zeros_like(v, requires_grad=True)
        inner_product = (forward(x, a) * v).sum()
        return torch.autograd.grad(inner_product, x)[0]


def adjoint(v, a):
    """Apply A^t to (H,W) float64 v with kernel a; return (H,W) A^t v."""
    # The transpose is correlation with the unflipped kernel.
    return _circular_correlation(v, a)


def prediction_weights(x):
    """Return the 3x3 prediction weights, on the dtype/device of tensor x."""
    return x.new_tensor([[1, 2, 1], [2, 0, 2], [1, 2, 1]]) / 12.0


def prior_grad(x, sigma_x):
    """Return (H,W) Bx for float64 x and scalar sigma_x; omit outside pairs."""
    _check_image(x)
    variance = _variance(sigma_x)
    g = prediction_weights(x)[None, None]
    image = x[None, None]
    neighbors = F.conv2d(image, g, padding=1)
    c = F.conv2d(torch.ones_like(image), g, padding=1)
    return ((c * image - neighbors) / variance)[0, 0]


def prior_cost(x, sigma_x):
    """Return scalar float64 (1/2)x^t Bx for (H,W) x and scalar sigma_x."""
    return 0.5 * (x * prior_grad(x, sigma_x)).sum()


def cost(x, y, a, sigma_w, sigma_x):
    """Return scalar MAP cost for float64 (H,W) x,y, kernel a and noise/prior SDs."""
    _check_image(y)
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have the same shape and device.")
    residual = forward(x, a) - y
    return residual.square().sum() / (2.0 * _variance(sigma_w)) + prior_cost(x, sigma_x)


def cost_grad(x, y, a, sigma_w, sigma_x):
    """Return (H,W) MAP gradient for float64 x,y, kernel a and scalar SDs."""
    _check_image(y)
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have the same shape and device.")
    residual = forward(x, a) - y
    return adjoint(residual, a) / _variance(sigma_w) + prior_grad(x, sigma_x)


def _gradient_descent_trace(y, a, sigma_w, sigma_x, num_iters, alpha=None):
    """For the same GD inputs, return x_hat, costs (n+1), and changes (n).

    This helper lets the driver record NRMSE without changing the required API.
    It performs exactly num_iters updates; threshold crossings are reported by
    the driver, rather than silently shortening a requested 50-iteration run.
    """
    _check_image(y)
    sw2, sx2 = _variance(sigma_w), _variance(sigma_x)
    if isinstance(num_iters, bool) or not isinstance(num_iters, int) or num_iters < 0:
        raise ValueError("num_iters must be a nonnegative integer.")
    alpha = 1.0 / (1.0 / sw2 + 2.0 / sx2) if alpha is None else float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite.")

    with torch.no_grad():
        x = y.detach().clone()
        # Reuse these arrays between successive cost and gradient evaluations.
        # These are the same expressions as cost() and cost_grad().
        residual = forward(x, a) - y
        bx = prior_grad(x, sigma_x)
        costs = [(residual.square().sum() / (2.0 * sw2)
                  + 0.5 * (x * bx).sum()).item()]
        changes = []
        for _ in range(num_iters):  # Iterations only; never a loop over pixels.
            gradient = adjoint(residual, a) / sw2 + bx
            new_x = x - alpha * gradient
            denominator = torch.linalg.vector_norm(x).item()
            numerator = torch.linalg.vector_norm(new_x - x).item()
            change = numerator / denominator if denominator else (0.0 if numerator == 0 else math.inf)
            changes.append(change)
            x = new_x
            residual = forward(x, a) - y
            bx = prior_grad(x, sigma_x)
            value = (residual.square().sum() / (2.0 * sw2)
                     + 0.5 * (x * bx).sum()).item()
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite cost; inspect the step size.")
            costs.append(value)
    return x, costs, changes


def gradient_descent(y, a, sigma_w, sigma_x, num_iters, alpha=None):
    """For float64 (H,W) y and kernel a, return (x_hat, cost_history).

    sigma_w/sigma_x are positive scalars; num_iters is the update count.
    Start at y. With alpha=None, use 1/(sigma_w^-2 + 2*sigma_x^-2).
    cost_history is a list of length num_iters+1 and begins with cost(y).
    """
    x_hat, history, _ = _gradient_descent_trace(
        y, a, sigma_w, sigma_x, num_iters, alpha)
    return x_hat, history
