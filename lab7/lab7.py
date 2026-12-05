"""Lab 7: float64, four-color GMRF and QGGMRF sampling functions.

The image boundary has missing neighbors, not neighbors fixed to zero.
Only four colors and the fixed eight neighbor offsets are looped over;
there is no loop over individual pixels. Experiments belong in run_lab7.py.
"""

import math

import torch
import torch.nn.functional as F


def _check_image(x, name="x"):
    """Check that x is a nonempty (H,W) float64 tensor; return nothing."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional torch tensor")
    if x.dtype != torch.float64 or min(x.shape) < 1:
        raise ValueError(f"{name} must be nonempty and have dtype torch.float64")


def _check_positive(value, name):
    """Check that scalar value is positive and finite; return nothing."""
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _check_qggmrf(sigma_x, p, q, T):
    """Validate positive QGGMRF scalars with q >= p; return nothing."""
    for value, name in ((sigma_x, "sigma_x"), (p, "p"), (q, "q"), (T, "T")):
        _check_positive(value, name)
    if q < p:
        raise ValueError("The QGGMRF implementation requires q >= p")


def _offsets():
    """Return the eight (row offset, column offset, weight) triples."""
    return ((-1, -1, 1 / 12), (-1, 0, 1 / 6), (-1, 1, 1 / 12),
            (0, -1, 1 / 6), (0, 1, 1 / 6),
            (1, -1, 1 / 12), (1, 0, 1 / 6), (1, 1, 1 / 12))


def _neighbor_sum(x):
    """Return weighted sums of existing neighbors of (H,W) tensor x."""
    z = F.pad(x, (1, 1, 1, 1), mode="constant", value=0)
    axial = z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:]
    diagonal = z[:-2, :-2] + z[:-2, 2:] + z[2:, :-2] + z[2:, 2:]
    return axial / 6 + diagonal / 12


def neighbor_stats(x):
    """Return neighbor sums and weight sums for the fixed Lab 3 kernel.

    x: (H,W) float64 tensor. Axial weights are 1/6 and diagonal weights
    are 1/12. Zero padding excludes neighbors outside the image.
    Returns (nbr_sum,c), both (H,W) float64 tensors on x's device, where
    nbr_sum[s] = sum_r g[s-r]*x[r] and c[s] = sum_r g[s-r].
    """
    _check_image(x)
    return _neighbor_sum(x), _neighbor_sum(torch.ones_like(x))


def _color_neighbor_sum(x, row, col):
    """Return neighbor sums for parity (row,col) of the (H,W) tensor x."""
    z = F.pad(x, (1, 1, 1, 1), mode="constant", value=0)
    out = torch.zeros_like(x[row::2, col::2])
    h, w = out.shape
    for dr, dc, weight in _offsets():
        r, c = 1 + row + dr, 1 + col + dc
        out.add_(z[r:r + 2 * h:2, c:c + 2 * w:2], alpha=weight)
    return out


def gibbs_sweep_gmrf(x, sigma_x):
    """Draw one four-color Gibbs sweep for the GMRF prior (equation 2).

    x: (H,W) float64 current image, not modified. sigma_x: positive
    prior scale. Returns a new (H,W) float64 tensor on x's device.
    The chain is neither centered nor clipped inside the sampler.
    """
    _check_image(x)
    _check_positive(sigma_x, "sigma_x")
    c = _neighbor_sum(torch.ones_like(x))
    if bool((c <= 0).any()):
        raise ValueError("A prior-only conditional needs at least one neighbor")
    out = x.clone()
    for row in range(2):
        for col in range(2):
            selected = out[row::2, col::2]
            if selected.numel() == 0:
                continue
            c_color = c[row::2, col::2]
            mean = _color_neighbor_sum(out, row, col) / c_color
            selected.copy_(mean + sigma_x / c_color.sqrt() * torch.randn_like(selected))
    return out


def _rho(delta, sigma_x, p, q, T):
    """Return equation (4) elementwise for tensor delta and QGGMRF scalars."""
    magnitude = delta.abs() / sigma_x
    transition = (magnitude / T).pow(q - p)
    return magnitude.pow(p) / p * (transition / (1 + transition))


def qggmrf_delta_energy(x, w, sigma_x, p, q, T):
    """Return the separate one-pixel energy changes of equation (7).

    x,w: matching (H,W) float64 current/proposed tensors. sigma_x,p,q,T:
    positive QGGMRF parameters, with q>=p. Every candidate w[s] is scored
    holding all other pixels at x, so this is not the change from replacing
    all pixels by w simultaneously. Returns an (H,W) float64 tensor.
    """
    _check_image(x)
    _check_image(w, "w")
    if w.shape != x.shape or w.device != x.device:
        raise ValueError("x and w must have the same shape and device")
    _check_qggmrf(sigma_x, p, q, T)
    h, width = x.shape
    padded = F.pad(x, (1, 1, 1, 1), mode="constant", value=0)
    valid = F.pad(torch.ones_like(x), (1, 1, 1, 1), mode="constant", value=0)
    change = torch.zeros_like(x)
    for dr, dc, weight in _offsets():
        neighbor = padded[1 + dr:1 + dr + h, 1 + dc:1 + dc + width]
        exists = valid[1 + dr:1 + dr + h, 1 + dc:1 + dc + width]
        difference = _rho(w - neighbor, sigma_x, p, q, T) - _rho(x - neighbor, sigma_x, p, q, T)
        change.add_(difference * exists, alpha=weight)
    return change


def _color_delta_energy(x, proposal, row, col, valid, sigma_x, p, q, T):
    """Return QGGMRF changes for one parity class without scoring other pixels.

    x: full current image; proposal: proposed color values; row,col: parity;
    valid: one-pixel-padded all-ones image; remaining scalars: prior parameters.
    Returns a float64 tensor with the same shape as proposal.
    """
    current = x[row::2, col::2]
    h, width = current.shape
    padded = F.pad(x, (1, 1, 1, 1), mode="constant", value=0)
    change = torch.zeros_like(current)
    for dr, dc, weight in _offsets():
        r, c = 1 + row + dr, 1 + col + dc
        neighbor = padded[r:r + 2 * h:2, c:c + 2 * width:2]
        exists = valid[r:r + 2 * h:2, c:c + 2 * width:2]
        difference = _rho(proposal - neighbor, sigma_x, p, q, T) - _rho(current - neighbor, sigma_x, p, q, T)
        change.add_(difference * exists, alpha=weight)
    return change


def metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop):
    """Run one four-color random-walk Metropolis sweep (equations 5--7).

    x: (H,W) float64 current image, not modified. sigma_x,p,q,T: QGGMRF
    parameters; sigma_prop: positive Gaussian proposal standard deviation.
    Returns (x_new,accept_rate), a new (H,W) float64 tensor and a Python
    float equal to accepted proposals divided by the number of pixels.
    """
    _check_image(x)
    _check_qggmrf(sigma_x, p, q, T)
    _check_positive(sigma_prop, "sigma_prop")
    out = x.clone()
    valid = F.pad(torch.ones_like(out), (1, 1, 1, 1), mode="constant", value=0)
    accepted = torch.zeros((), dtype=torch.float64, device=out.device)
    for row in range(2):
        for col in range(2):
            current = out[row::2, col::2]
            if current.numel() == 0:
                continue
            proposed = current + sigma_prop * torch.randn_like(current)
            change = _color_delta_energy(out, proposed, row, col, valid, sigma_x, p, q, T)
            # Equivalent to U < min(1,exp(-change)), without overflow.
            accept = torch.rand_like(current).log() < -change
            current.copy_(torch.where(accept, proposed, current))
            accepted.add_(accept.to(torch.float64).sum())
    return out, float(accepted.item() / out.numel())


def _pair_slices(shape, dr, dc):
    """Return image/neighbor slices for valid pairs separated by (dr,dc)."""
    h, w = shape
    return ((slice(max(0, -dr), min(h, h - dr)),
             slice(max(0, -dc), min(w, w - dc))),
            (slice(max(0, dr), min(h, h + dr)),
             slice(max(0, dc), min(w, w + dc))))


def gmrf_energy(x, sigma_x):
    """Return scalar float64 GMRF energy, counting each pair once.

    x: (H,W) float64 image; sigma_x: positive prior scale.
    The return value is the energy in equation (1).
    """
    _check_image(x)
    _check_positive(sigma_x, "sigma_x")
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for dr, dc, weight in ((0, 1, 1 / 6), (1, -1, 1 / 12), (1, 0, 1 / 6), (1, 1, 1 / 12)):
        a, b = _pair_slices(x.shape, dr, dc)
        total = total + weight * (x[a] - x[b]).square().sum()
    return total / (2 * sigma_x ** 2)


def qggmrf_energy(x, sigma_x, p, q, T):
    """Return scalar float64 QGGMRF energy, counting each pair once.

    x: (H,W) float64 image; sigma_x,p,q,T: positive prior parameters,
    with q>=p. Returns the scalar energy in equation (3).
    """
    _check_image(x)
    _check_qggmrf(sigma_x, p, q, T)
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for dr, dc, weight in ((0, 1, 1 / 6), (1, -1, 1 / 12), (1, 0, 1 / 6), (1, 1, 1 / 12)):
        a, b = _pair_slices(x.shape, dr, dc)
        total = total + weight * _rho(x[a] - x[b], sigma_x, p, q, T).sum()
    return total


def posterior_energy(x, y, sigma_w, sigma_x):
    """Return the scalar float64 denoising posterior energy, equation (8).

    x,y: matching (H,W) float64 image and noisy data; sigma_w,sigma_x:
    positive noise/prior scales. No tensor is clipped or modified.
    """
    _check_image(x)
    _check_image(y, "y")
    _check_positive(sigma_w, "sigma_w")
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have the same shape and device")
    return (y - x).square().sum() / (2 * sigma_w ** 2) + gmrf_energy(x, sigma_x)


def gibbs_sweep_posterior(x, y, sigma_w, sigma_x):
    """Draw one four-color Gibbs sweep from the posterior, equation (9).

    x,y: matching (H,W) float64 current sample and noisy data, unchanged.
    sigma_w,sigma_x: positive noise/prior scales. Returns a new (H,W)
    float64 tensor on x's device. Values are not clipped to [0,1].
    """
    _check_image(x)
    _check_image(y, "y")
    _check_positive(sigma_w, "sigma_w")
    _check_positive(sigma_x, "sigma_x")
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have the same shape and device")
    c = _neighbor_sum(torch.ones_like(x))
    precision = 1 / sigma_w ** 2 + c / sigma_x ** 2
    out = x.clone()
    for row in range(2):
        for col in range(2):
            selected = out[row::2, col::2]
            if selected.numel() == 0:
                continue
            prec_color = precision[row::2, col::2]
            neighbors = _color_neighbor_sum(out, row, col)
            mean = (y[row::2, col::2] / sigma_w ** 2 + neighbors / sigma_x ** 2) / prec_color
            selected.copy_(mean + prec_color.rsqrt() * torch.randn_like(selected))
    return out


def posterior_statistics(y, sigma_w, sigma_x, num_burn, num_keep):
    """Sample the posterior and accumulate retained moments with Welford.

    y: (H,W) float64 noisy image; sigma_w,sigma_x: positive noise/prior
    scales. num_burn: nonnegative number of discarded sweeps; num_keep:
    positive number of retained sweeps. Initialize the chain at y.
    Returns (mean,std,energy_history): two (H,W) float64 tensors and a
    list of num_burn+num_keep post-sweep scalar energies. std uses the
    population second central moment (division by num_keep).
    """
    _check_image(y, "y")
    _check_positive(sigma_w, "sigma_w")
    _check_positive(sigma_x, "sigma_x")
    if not isinstance(num_burn, int) or num_burn < 0:
        raise ValueError("num_burn must be a nonnegative integer")
    if not isinstance(num_keep, int) or num_keep < 1:
        raise ValueError("num_keep must be a positive integer")
    x = y.clone()
    mean = torch.zeros_like(y)
    m2 = torch.zeros_like(y)
    history = []
    for iteration in range(num_burn + num_keep):
        x = gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        history.append(float(posterior_energy(x, y, sigma_w, sigma_x).item()))
        if iteration >= num_burn:
            count = iteration - num_burn + 1
            delta = x - mean
            mean.add_(delta / count)
            m2.add_(delta * (x - mean))
    return mean, (m2 / num_keep).clamp_min(0).sqrt(), history


def posterior_map_cg(y, sigma_w, sigma_x, tol=1e-10, max_iters=500):
    """Solve the Gaussian denoising MAP equations by conjugate gradients.

    y: (H,W) float64 noisy data; sigma_w,sigma_x: positive noise/prior
    scales; tol: positive relative residual tolerance; max_iters: positive
    iteration limit. Returns the (H,W) float64 MAP image, also the exact
    Gaussian posterior mean up to solver error. This is a reference helper;
    the lab's requested Lab 3 reconstruction can be checked against it.
    """
    _check_image(y, "y")
    _check_positive(sigma_w, "sigma_w")
    _check_positive(sigma_x, "sigma_x")
    _check_positive(tol, "tol")
    if not isinstance(max_iters, int) or max_iters < 1:
        raise ValueError("max_iters must be a positive integer")
    c = _neighbor_sum(torch.ones_like(y))
    b = y / sigma_w ** 2
    x = y.clone()
    residual = b - (x / sigma_w ** 2 + (c * x - _neighbor_sum(x)) / sigma_x ** 2)
    direction = residual.clone()
    r2 = residual.square().sum()
    threshold = tol * max(float(torch.linalg.vector_norm(b).item()), 1.0)
    if float(r2.sqrt().item()) <= threshold:
        return x
    for _ in range(max_iters):
        applied = direction / sigma_w ** 2 + (c * direction - _neighbor_sum(direction)) / sigma_x ** 2
        alpha = r2 / (direction * applied).sum()
        x = x + alpha * direction
        residual = residual - alpha * applied
        r2_new = residual.square().sum()
        if float(r2_new.sqrt().item()) <= threshold:
            return x
        direction = residual + (r2_new / r2) * direction
        r2 = r2_new
    raise RuntimeError("MAP conjugate gradients did not reach the residual tolerance")
