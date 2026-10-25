"""ECE 60141 Lab 5: data proximal map, QGGMRF denoiser, and PnP loops.

Real arrays use float64 and Fourier arrays complex128. DRUNet alone uses
float32 internally, as specified by Step 11. Importing does not load a model,
read data, change PyTorch settings, or run an experiment.
"""

import math
from functools import lru_cache

import torch


def _image(x):
    """Validate a nonempty (H,W) float64 tensor; return None."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.numel() == 0:
        raise ValueError("Expected a nonempty (H,W) torch tensor.")
    if x.dtype != torch.float64:
        raise TypeError("Image arithmetic must use torch.float64.")


def _positive(x, name):
    """Validate a positive finite scalar x; return it as a float."""
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return x


def _iterations(n):
    """Check a nonnegative integer iteration count; return None."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("The iteration count must be a nonnegative integer.")


def _parameters(sigma_x, p, q, T):
    """Validate the p=2 QGGMRF parameters; return four floats."""
    sx, T = _positive(sigma_x, "sigma_x"), _positive(T, "T")
    p, q = float(p), float(q)
    if p != 2.0 or not 1 <= q < p:
        raise ValueError("This lab's surrogate solver requires p=2 and 1<=q<2.")
    return sx, p, q, T


def kernel_dft(a, shape):
    """Embed odd float64 kernel a at its center; return shape-sized complex128 DFT."""
    _image(a)
    h, w = map(int, shape)
    kh, kw = a.shape
    if kh % 2 != 1 or kw % 2 != 1 or kh > h or kw > w:
        raise ValueError("Use an odd kernel no larger than the image.")
    padded = a.new_zeros((h, w))
    padded[:kh, :kw] = a
    padded = torch.roll(padded, (-(kh // 2), -(kw // 2)), (0, 1))
    return torch.fft.fft2(padded)


def prox_data(v, y, a_hat, sigma_w, sigma_p):
    """Return float64 F(v) for (H,W) v,y and complex128 a_hat, using Eq. (6)."""
    _image(v)
    _image(y)
    sw, sp = _positive(sigma_w, "sigma_w"), _positive(sigma_p, "sigma_p")
    if v.shape != y.shape or a_hat.shape != y.shape:
        raise ValueError("v, y, and a_hat must have the same shape.")
    if v.device != y.device or a_hat.device != y.device:
        raise ValueError("All arrays must use the same device.")
    if a_hat.dtype != torch.complex128:
        raise TypeError("a_hat must be complex128.")
    # Update form, not a division by the (possibly tiny) blur transfer function.
    av = torch.fft.ifft2(a_hat * torch.fft.fft2(v)).real
    residual_hat = torch.fft.fft2(y - av)
    denominator = a_hat.abs().square() / sw**2 + 1.0 / sp**2
    correction = torch.fft.ifft2(a_hat.conj() * residual_hat / sw**2 / denominator).real
    return v + correction


def _pairs():
    """Return four undirected valid-neighbor slice pairs and their weights."""
    # Each edge appears once: right, down, down-right, and down-left.
    # The loop over four directions is not a loop over pixels.
    return (
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None)), 1/6),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), 1/6),
        ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None)), 1/12),
        ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)), 1/12),
    )


def _factors(delta, sigma_x, p, q, T):
    """Return stable rho and rho'/delta factors for tensor delta."""
    eps = 1e-8
    magnitude = delta.abs()
    z = (magnitude.clamp_min(eps) / (T * sigma_x)).pow(p - q)
    small = magnitude <= eps
    potential = torch.where(small, torch.ones_like(z), 1.0 / (1.0 + z))
    influence = torch.where(small, torch.ones_like(z),
                            (1.0 + (q / p) * z) / (1.0 + z).square())
    return potential, influence


def qggmrf_prior(x, sigma_x, p, q, T):
    """Return differentiable scalar h(x); count each valid neighbor pair once."""
    _image(x)
    sx, p, q, T = _parameters(sigma_x, p, q, T)
    value = x.new_zeros(())
    for s, r, weight in _pairs():
        delta = x[s] - x[r]
        potential, _ = _factors(delta, sx, p, q, T)
        value = value + weight * (delta.square() * potential).sum() / (2 * sx**2)
    return value


def _qggmrf_gradient_weights(x, sigma_x, p, q, T):
    """Return analytic grad h and four pair curvature arrays at float64 image x."""
    gradient = torch.zeros_like(x)
    coefficients = []
    for s, r, weight in _pairs():
        delta = x[s] - x[r]
        _, influence = _factors(delta, sigma_x, p, q, T)
        coefficient = weight * influence / sigma_x**2
        contribution = coefficient * delta
        gradient[s] += contribution
        gradient[r] -= contribution
        coefficients.append(coefficient)
    return gradient, coefficients


def _denoise_from(v, start, sigma_n, sigma_x, p, q, T, num_iters):
    """Solve the QGGMRF prox anchored at v, initialized at start; return an image."""
    _image(v)
    _image(start)
    if v.shape != start.shape or v.device != start.device:
        raise ValueError("The anchor and warm start must have matching shape/device.")
    sn = _positive(sigma_n, "sigma_n")
    sx, p, q, T = _parameters(sigma_x, p, q, T)
    _iterations(num_iters)
    with torch.no_grad():
        x = start.detach().clone()
        for _ in range(num_iters):
            prior_gradient, coefficients = _qggmrf_gradient_weights(x, sx, p, q, T)
            g = (x - v) / sn**2 + prior_gradient
            numerator = g.square().sum()
            if numerator.item() == 0:
                continue
            denominator = numerator / sn**2
            for (s, r, _), coefficient in zip(_pairs(), coefficients):
                denominator += (coefficient * (g[s] - g[r]).square()).sum()
            if not torch.isfinite(denominator) or denominator.item() <= 0:
                raise FloatingPointError("Invalid QGGMRF surrogate curvature.")
            x = x - (numerator / denominator) * g
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite QGGMRF denoiser output.")
    return x


def denoise_qggmrf(v, sigma_n, sigma_x, p, q, T, num_iters):
    """Return H(v) from Eq. (7); (H,W) float64 in/out, initialized at v."""
    return _denoise_from(v, v, sigma_n, sigma_x, p, q, T, num_iters)


def _ratio(numerator, denominator):
    """Return a finite relative vector norm; handle an all-zero denominator."""
    tiny = torch.finfo(denominator.dtype).tiny
    return (torch.linalg.vector_norm(numerator) /
            torch.linalg.vector_norm(denominator).clamp_min(tiny)).item()


def _admm_steps(y, a_hat, denoiser, sigma_w, sigma_p, num_iters,
                warm_parameters=None, state=None):
    """Yield ADMM states after updates; optional state supports exact restart."""
    _image(y)
    _iterations(num_iters)
    if state is None:
        x, v, u = y.clone(), y.clone(), torch.zeros_like(y)
        first = 0
    else:
        x, v, u = (state[name].to(y) for name in ("x", "v", "u"))
        first = int(state["iteration"])
    for k in range(first, num_iters):
        with torch.no_grad():
            x = prox_data(v - u, y, a_hat, sigma_w, sigma_p)
            anchor = x + u
        if warm_parameters is None:
            v_new = denoiser(anchor)
        else:
            sn, sx, p, q, T, inner_iters = warm_parameters
            # The current denoiser output v, NOT anchor, starts the inner solve.
            v_new = _denoise_from(anchor, v, sn, sx, p, q, T, inner_iters)
        _image(v_new)
        if v_new.shape != y.shape or v_new.device != y.device:
            raise ValueError("Denoiser returned the wrong shape/device.")
        with torch.no_grad():
            v = v_new.detach()
            u = u + x - v
            if not all(torch.isfinite(t).all() for t in (x, v, u)):
                raise FloatingPointError(f"Nonfinite ADMM state at iteration {k+1}.")
            yield {"iteration": k + 1, "x": x.detach(), "v": v,
                   "u": u.detach(), "residual": _ratio(x - v, x)}


def pnp_admm(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
    """Run generic PnP-ADMM; return final x and num_iters values ||x-v||/||x||."""
    x, history = y.detach().clone(), []
    for state in _admm_steps(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
        x = state["x"]
        history.append(state["residual"])
    return x, history


def pnp_qggmrf_map(y, a_hat, sigma_w, sigma_p, sigma_n, sigma_x, p, q, T,
                   num_iters, inner_iters):
    """Return (x, residual history) from ADMM with a warm-started QGGMRF prox.

    y is float64 (H,W), a_hat complex128. sigma_n belongs to H, sigma_p to F.
    Run num_iters outer steps and inner_iters surrogate steps per call to H.
    """
    parameters = (sigma_n, sigma_x, p, q, T, inner_iters)
    x, history = y.detach().clone(), []
    for state in _admm_steps(y, a_hat, None, sigma_w, sigma_p, num_iters,
                             warm_parameters=parameters):
        x = state["x"]
        history.append(state["residual"])
    return x, history


@lru_cache(maxsize=2)
def _drunet_model(device):
    """Load pretrained grayscale DRUNet once for device; return a float32 model."""
    try:
        import deepinv as dinv
    except ImportError as error:
        raise ImportError("Install DeepInverse in this environment: python -m pip install deepinv") from error
    model = dinv.models.DRUNet(in_channels=1, out_channels=1, pretrained="download")
    return model.to(torch.device(device)).float().eval()


def denoise_dnn(v, sigma_n):
    """Return DRUNet(v,sigma_n); float64 (H,W) in/out, float32 inference inside."""
    _image(v)
    sn = _positive(sigma_n, "sigma_n")
    model = _drunet_model(str(v.device))
    with torch.no_grad():
        image = v.to(torch.float32)[None, None]
        # A float32 sigma tensor also works if the caller changed default dtype.
        noise_level = torch.tensor([sn], dtype=torch.float32, device=v.device)
        result = model(image, noise_level)
    return result[0, 0].to(dtype=torch.float64)


def _pg_steps(y, a_hat, denoiser, sigma_w, sigma_p, num_iters, state=None):
    """Yield PnP-PG states with relative change and image norm; no clipping."""
    _image(y)
    sw, sp = _positive(sigma_w, "sigma_w"), _positive(sigma_p, "sigma_p")
    _iterations(num_iters)
    x = y.detach().clone() if state is None else state["x"].to(y)
    first = 0 if state is None else int(state["iteration"])
    for k in range(first, num_iters):
        with torch.no_grad():
            residual_hat = a_hat * torch.fft.fft2(x) - torch.fft.fft2(y)
            g = torch.fft.ifft2(a_hat.conj() * residual_hat).real / sw**2
            next_x = denoiser(x - sp**2 * g).detach()
            if not torch.isfinite(next_x).all():
                raise FloatingPointError(f"Nonfinite PnP-PG output at iteration {k+1}.")
            change = _ratio(next_x - x, next_x)
            x = next_x
            yield {"iteration": k+1, "x": x, "residual": change,
                   "image_norm": torch.linalg.vector_norm(x).item()}


def pnp_prox_grad(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
    """Run Eq. (11); return final float64 x and ||x-x_prev||/||x|| history."""
    x, history = y.detach().clone(), []
    for state in _pg_steps(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
        x = state["x"]
        history.append(state["residual"])
    return x, history
