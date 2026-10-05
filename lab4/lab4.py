"""ECE 60141 Lab 4: QGGMRF functions and surrogate steepest descent.

Equations and conventions follow the instructor's Lab 4 page. Importing this
module does not load images, run experiments, or change PyTorch settings.
The unchanged Lab 3 operators must be available as lab3.py beside this file.
"""

import math
import torch
import torch.nn.functional as F
from lab3 import forward, adjoint, load_pgm, load_kernel

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
             (0, -1),           (0, 1),
             (1, -1),  (1, 0),  (1, 1)]
B_WEIGHTS = [1/12, 1/6, 1/12, 1/6, 1/6, 1/12, 1/6, 1/12]
EPS = 1e-8


def _parameters(sigma_x, p, q, T):
    """Validate scalar potential parameters; return them as Python floats."""
    sigma_x, p, q, T = map(float, (sigma_x, p, q, T))
    if not all(math.isfinite(v) for v in (sigma_x, p, q, T)):
        raise ValueError("Potential parameters must be finite.")
    if sigma_x <= 0 or T <= 0 or not (1 <= q < p <= 2):
        raise ValueError("Require sigma_x>0, T>0 and 1<=q<p<=2.")
    return sigma_x, p, q, T


def _tensor(x, image=False):
    """Validate a float64 tensor (optionally a nonempty 2-D image)."""
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
        raise TypeError("Use a torch.float64 tensor, not float32 or a NumPy array.")
    if image and (x.ndim != 2 or x.numel() == 0):
        raise ValueError("Expected a nonempty (H,W) image.")


def _noise_variance(sigma_w):
    """Validate a positive noise standard deviation; return its square."""
    v = float(sigma_w)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("sigma_w must be positive and finite.")
    return v * v


def _potential_factors(delta, sigma_x, p, q, T):
    """Return stable potential and influence factors, each shaped like delta."""
    # Divide the numerator/denominator of (3)-(4) by their negative powers.
    # z has POSITIVE exponent p-q: (3) uses 1/(1+z), and (4) uses
    # (1+(q/p)*z)/(1+z)^2. Clamp before the fractional power so neither
    # an unused torch.where branch nor autograd evaluates a singular power.
    magnitude = delta.abs()
    z = (magnitude.clamp_min(EPS) / (T * sigma_x)).pow(p - q)
    potential_factor = 1.0 / (1.0 + z)
    influence_factor = (1.0 + (q / p) * z) / (1.0 + z).square()
    near_zero = magnitude <= EPS
    potential_factor = torch.where(near_zero, torch.ones_like(z), potential_factor)
    influence_factor = torch.where(near_zero, torch.ones_like(z), influence_factor)
    return potential_factor, influence_factor


def rho(delta, sigma_x, p, q, T):
    """Evaluate (3) elementwise on float64 delta; return its shape and dtype."""
    _tensor(delta)
    sigma_x, p, q, T = _parameters(sigma_x, p, q, T)
    factor, _ = _potential_factors(delta, sigma_x, p, q, T)
    # Below EPS use the limiting small-difference potential, as documented.
    power = delta.square() if p == 2.0 else delta.abs().pow(p)
    return power * factor / (p * sigma_x**p)


def rho_prime(delta, sigma_x, p, q, T):
    """Evaluate influence (4) on float64 delta; return the same shape/dtype."""
    _tensor(delta)
    sigma_x, p, q, T = _parameters(sigma_x, p, q, T)
    _, factor = _potential_factors(delta, sigma_x, p, q, T)
    return delta.sign() * delta.abs().pow(p - 1) * factor / sigma_x**p


def neighbor_diffs(x):
    """Return (diffs, valid), shaped (8,H,W), float64 and bool, for image x.

    Plane i compares x[s] with x[s+NEIGHBORS[i]]. Invalid pairs have zero
    differences and false masks. The prior never wraps around an edge.
    """
    _tensor(x, image=True)
    h, w = x.shape
    padded = F.pad(x, (1, 1, 1, 1))
    padded_valid = F.pad(torch.ones_like(x, dtype=torch.bool), (1, 1, 1, 1))
    # Eight offsets, not pixels: all pixel computations are whole-array ops.
    neighbors = torch.stack([padded[1+dr:1+dr+h, 1+dc:1+dc+w]
                             for dr, dc in NEIGHBORS])
    valid = torch.stack([padded_valid[1+dr:1+dr+h, 1+dc:1+dc+w]
                         for dr, dc in NEIGHBORS])
    return (x.unsqueeze(0) - neighbors) * valid, valid


def surrogate_weights(x, sigma_x, p, q, T):
    """Return (8,H,W) float64 weights (14)-(15); invalid pairs are zero."""
    sigma_x, p, q, T = _parameters(sigma_x, p, q, T)
    if p != 2.0:
        raise ValueError("This surrogate algorithm requires p=2.")
    diffs, valid = neighbor_diffs(x)
    _, factor = _potential_factors(diffs, sigma_x, p, q, T)
    weights = x.new_tensor(B_WEIGHTS).view(8, 1, 1)
    # With p=2, |delta|^(p-2)=1. factor=1 near zero implements (15).
    return weights * factor * valid / (2.0 * sigma_x**2)


def true_cost(x, y, a, sigma_w, sigma_x, p, q, T):
    """Return differentiable scalar true cost (1) for (H,W) float64 x,y.

    a is the Lab 3 circular blur kernel. Count valid directed pairs with
    the factor 1/2. rho already includes sigma_x; B_WEIGHTS do not.
    """
    _tensor(x, image=True)
    _tensor(y, image=True)
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have the same shape and device.")
    sw2 = _noise_variance(sigma_w)
    residual = forward(x, a) - y
    diffs, valid = neighbor_diffs(x)
    weights = x.new_tensor(B_WEIGHTS).view(8, 1, 1)
    prior = 0.5 * (weights * rho(diffs, sigma_x, p, q, T) * valid).sum()
    return residual.square().sum() / (2.0 * sw2) + prior


def true_gradient(x, y, a, sigma_w, sigma_x, p, q, T):
    """Return float64 (H,W) gradient of true_cost using torch.autograd.grad.

    Work on a fresh leaf so repeated calls do not retain an iteration graph
    or change the caller's requires_grad setting. No analytic replacement.
    """
    with torch.enable_grad():
        leaf = x.detach().clone().requires_grad_(True)
        value = true_cost(leaf, y, a, sigma_w, sigma_x, p, q, T)
        return torch.autograd.grad(value, leaf)[0].detach()


def optimal_step_size(x, g, a, sigma_w, sigma_x, p, q, T):
    """Return scalar float64 (g^t g)/(g^t H g) from (17)-(18), using no y.

    Surrogate weights are built at x and held fixed; use one projection Ag.
    Return zero when g is exactly zero, which leaves a fixed point unchanged.
    """
    _tensor(x, image=True)
    _tensor(g, image=True)
    if g.shape != x.shape or g.device != x.device:
        raise ValueError("x and g must have the same shape and device.")
    with torch.no_grad():
        numerator = g.square().sum()
        if not torch.isfinite(numerator):
            raise FloatingPointError("Nonfinite gradient norm.")
        if numerator.item() == 0:
            return x.new_zeros(())
        bt = surrogate_weights(x, sigma_x, p, q, T)
        dg, _ = neighbor_diffs(g)
        ag = forward(g, a)
        # There is NO factor 1/2 in equation (18).
        denominator = (ag.square().sum() / _noise_variance(sigma_w)
                       + (bt * dg.square()).sum())
        if not torch.isfinite(denominator) or denominator.item() <= 0:
            raise FloatingPointError("Surrogate directional curvature is not positive/finite.")
        return numerator / denominator


def reconstruct(y, a, sigma_w, sigma_x, p, q, T, num_iters, omega):
    """Run num_iters surrogate steps from y; return (x, true_cost_history).

    x is float64 (H,W); history has num_iters+1 floats, starting with f(y).
    Use 0<omega<2 (the lab prescribes 1). No clipping, backtracking, inner
    optimization, or early stopping; logged costs do not choose the step.
    """
    _tensor(y, image=True)
    _parameters(sigma_x, p, q, T)
    _noise_variance(sigma_w)
    if float(p) != 2.0:
        raise ValueError("reconstruct requires p=2.")
    if isinstance(num_iters, bool) or not isinstance(num_iters, int) or num_iters < 0:
        raise ValueError("num_iters must be a nonnegative integer.")
    omega = float(omega)
    if not math.isfinite(omega) or not 0 < omega < 2:
        raise ValueError("Require 0<omega<2; use omega=1 for the assigned runs.")
    x = y.detach().clone()
    with torch.no_grad():
        history = [true_cost(x, y, a, sigma_w, sigma_x, p, q, T).item()]
    for _ in range(num_iters):
        g = true_gradient(x, y, a, sigma_w, sigma_x, p, q, T)
        alpha = optimal_step_size(x, g, a, sigma_w, sigma_x, p, q, T)
        with torch.no_grad():
            x = x - omega * alpha * g
            value = true_cost(x, y, a, sigma_w, sigma_x, p, q, T).item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite true cost; stop and inspect the implementation.")
        history.append(value)
    return x, history
