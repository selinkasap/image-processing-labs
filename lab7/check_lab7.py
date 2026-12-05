"""Small independent checks for Lab 7; run with: python check_lab7.py.

Reference calculations build a tiny dense graph, separate from the image
stencil implementation. No experiment-sized matrices or pixel loops are used.
"""

import ast
import inspect
from unittest.mock import patch

import torch

import lab7


def dense_graph(shape):
    """Return dense neighbor weights and four parity masks for a tiny image."""
    rows, cols = torch.meshgrid(
        torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij"
    )
    r, c = rows.flatten(), cols.flatten()
    dr, dc = (r[:, None] - r[None, :]).abs(), (c[:, None] - c[None, :]).abs()
    axial = ((dr == 1) & (dc == 0)) | ((dr == 0) & (dc == 1))
    diagonal = (dr == 1) & (dc == 1)
    weights = axial.to(torch.float64) / 6 + diagonal.to(torch.float64) / 12
    colors = [(r % 2 == i) & (c % 2 == j) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    return weights, colors


def potential(delta, sigma_x, p, q, transition):
    """Independent literal QGGMRF potential, suitable for small test inputs."""
    scaled = delta.abs() / sigma_x
    z = (scaled / transition).pow(q - p)
    return scaled.pow(p) * z / (p * (1 + z))


def dense_qggmrf_energy(x, weights, sigma_x, p, q, transition):
    """Evaluate energy for one flat image or a batch using unordered pairs."""
    edges = torch.nonzero(torch.triu(weights, diagonal=1), as_tuple=False)
    a, b = edges[:, 0], edges[:, 1]
    return (
        potential(x[..., a] - x[..., b], sigma_x, p, q, transition)
        * weights[a, b]
    ).sum(dim=-1)


def dense_gibbs_reference(x, weights, colors, sigma_x, normal_value, y=None, sigma_w=None):
    """Four-color conditional update using a dense graph and fixed normal draws."""
    flat = x.flatten().clone()
    c = weights.sum(dim=1)
    for mask in colors:
        sums = weights @ flat
        if y is None:
            conditional_mean = sums / c
            conditional_std = sigma_x / c.sqrt()
        else:
            precision = 1 / sigma_w**2 + c / sigma_x**2
            conditional_mean = (y.flatten() / sigma_w**2 + sums / sigma_x**2) / precision
            conditional_std = precision.rsqrt()
        flat[mask] = conditional_mean[mask] + normal_value * conditional_std[mask]
    return flat.reshape_as(x)


def main():
    """Run finite checks of boundaries, energies, samplers, moments, and MAP."""
    torch.set_num_threads(1)
    torch.manual_seed(73)
    module_ast = ast.parse(inspect.getsource(lab7))
    allowed_globals = (ast.Import, ast.ImportFrom, ast.FunctionDef)
    assert all(
        isinstance(node, allowed_globals)
        or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str))
        for node in module_ast.body
    ), "lab7.py should define functions without running experiments on import."
    signatures = {
        "neighbor_stats": ("x",),
        "gibbs_sweep_gmrf": ("x", "sigma_x"),
        "qggmrf_delta_energy": ("x", "w", "sigma_x", "p", "q", "T"),
        "metropolis_sweep_qggmrf": ("x", "sigma_x", "p", "q", "T", "sigma_prop"),
        "gibbs_sweep_posterior": ("x", "y", "sigma_w", "sigma_x"),
        "posterior_statistics": ("y", "sigma_w", "sigma_x", "num_burn", "num_keep"),
    }
    for name, arguments in signatures.items():
        function = getattr(lab7, name)
        assert tuple(inspect.signature(function).parameters) == arguments
        assert inspect.getdoc(function)
    print("PASS function-only module, required signatures, and docstrings")
    shape = (4, 5)
    x = 0.07 * torch.randn(shape, dtype=torch.float64)
    y = 0.1 * torch.randn(shape, dtype=torch.float64)
    sigma_x, sigma_w = 0.05, 0.07
    p, q, transition = 1.2, 2.0, 0.1
    weights, colors = dense_graph(shape)
    laplacian = torch.diag(weights.sum(dim=1)) - weights
    original = x.clone()

    nbr, c = lab7.neighbor_stats(x)
    torch.testing.assert_close(nbr.flatten(), weights @ x.flatten(), atol=2e-15, rtol=2e-14)
    torch.testing.assert_close(c.flatten(), weights.sum(dim=1), atol=2e-15, rtol=2e-14)
    assert abs(c[0, 0].item() - 5 / 12) < 1e-14
    assert abs(c[0, 2].item() - 2 / 3) < 1e-14
    assert abs(c[1, 2].item() - 1) < 1e-14
    print("PASS neighbor weights: corner 5/12, edge 2/3, interior 1")

    expected_gmrf = x.flatten() @ laplacian @ x.flatten() / (2 * sigma_x**2)
    torch.testing.assert_close(lab7.gmrf_energy(x, sigma_x), expected_gmrf)
    torch.testing.assert_close(lab7.gmrf_energy(x + 4.0, sigma_x), expected_gmrf)
    expected_post = expected_gmrf + ((y - x) ** 2).sum() / (2 * sigma_w**2)
    torch.testing.assert_close(lab7.posterior_energy(x, y, sigma_w, sigma_x), expected_post)
    print("PASS GMRF/posterior energies and constant-shift invariance of the prior")

    w = x + 0.02 * torch.randn_like(x)
    energy = dense_qggmrf_energy(x.flatten(), weights, sigma_x, p, q, transition)
    torch.testing.assert_close(lab7.qggmrf_energy(x, sigma_x, p, q, transition), energy)
    candidates = x.flatten().expand(x.numel(), -1).clone()
    candidates.diagonal().copy_(w.flatten())
    expected_delta = dense_qggmrf_energy(candidates, weights, sigma_x, p, q, transition) - energy
    actual_delta = lab7.qggmrf_delta_energy(x, w, sigma_x, p, q, transition)
    delta_error = (actual_delta.flatten() - expected_delta).abs().max().item()
    torch.testing.assert_close(actual_delta.flatten(), expected_delta, atol=1e-11, rtol=1e-11)
    for mask in colors:
        mixed = x.flatten().clone()
        mixed[mask] = w.flatten()[mask]
        full_change = dense_qggmrf_energy(mixed, weights, sigma_x, p, q, transition) - energy
        torch.testing.assert_close(actual_delta.flatten()[mask].sum(), full_change, atol=1e-11, rtol=1e-11)
    print(f"PASS QGGMRF local change vs independent global energy: max error {delta_error:.3g}")

    for z in (0.0, 1.0):
        def fixed_normal(tensor, **kwargs):
            return torch.full_like(tensor, z)

        with patch("lab7.torch.randn_like", side_effect=fixed_normal):
            actual_prior = lab7.gibbs_sweep_gmrf(x, sigma_x)
            actual_post = lab7.gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        expected_prior = dense_gibbs_reference(x, weights, colors, sigma_x, z)
        expected_post = dense_gibbs_reference(x, weights, colors, sigma_x, z, y, sigma_w)
        torch.testing.assert_close(actual_prior, expected_prior, atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(actual_post, expected_post, atol=1e-14, rtol=1e-12)
    print("PASS four sequential color updates and both conditional mean/std formulas")

    sigma_prop, proposal_z, uniform_value = 0.08, 0.6, 0.7
    flat = x.flatten().clone()
    accepted = 0
    for mask in colors:
        proposed = flat + sigma_prop * proposal_z
        differences = flat[:, None] - flat[None, :]
        proposed_differences = proposed[:, None] - flat[None, :]
        delta = (weights * (
            potential(proposed_differences, sigma_x, p, q, transition)
            - potential(differences, sigma_x, p, q, transition)
        )).sum(dim=1)
        take = mask & (torch.log(torch.tensor(uniform_value, dtype=torch.float64)) < -delta)
        flat[take] = proposed[take]
        accepted += take.sum().item()
    with patch("lab7.torch.randn_like", side_effect=lambda t, **kw: torch.full_like(t, proposal_z)):
        with patch("lab7.torch.rand_like", side_effect=lambda t, **kw: torch.full_like(t, uniform_value)):
            sampled, accept_rate = lab7.metropolis_sweep_qggmrf(x, sigma_x, p, q, transition, sigma_prop)
    torch.testing.assert_close(sampled.flatten(), flat, atol=1e-14, rtol=1e-12)
    assert abs(float(accept_rate) - accepted / x.numel()) < 1e-14
    assert 0 < accepted < x.numel(), "Reference case should test both accept and reject."
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    print("PASS Metropolis accepted/rejected moves, acceptance rate, and input preservation")

    precision = torch.eye(x.numel(), dtype=torch.float64) / sigma_w**2 + laplacian / sigma_x**2
    exact_mean = torch.linalg.solve(precision, y.flatten() / sigma_w**2).reshape_as(x)
    cg_mean = lab7.posterior_map_cg(y, sigma_w, sigma_x)
    map_error = (cg_mean - exact_mean).abs().max().item()
    torch.testing.assert_close(cg_mean, exact_mean, atol=2e-10, rtol=2e-9)
    print(f"PASS MAP reference vs independent dense Gaussian solve: max error {map_error:.3g}")

    torch.manual_seed(19)
    mean, std, history = lab7.posterior_statistics(y, sigma_w, sigma_x, 3, 7)
    torch.manual_seed(19)
    current = y.clone()
    saved, reference_history = [], []
    for sweep in range(10):
        current = lab7.gibbs_sweep_posterior(current, y, sigma_w, sigma_x)
        reference_history.append(float(lab7.posterior_energy(current, y, sigma_w, sigma_x)))
        if sweep >= 3:
            saved.append(current.clone())
    stack = torch.stack(saved)
    torch.testing.assert_close(mean, stack.mean(dim=0), atol=1e-14, rtol=1e-12)
    torch.testing.assert_close(std, stack.std(dim=0, correction=0), atol=1e-14, rtol=1e-12)
    torch.testing.assert_close(
        torch.tensor(history, dtype=torch.float64),
        torch.tensor(reference_history, dtype=torch.float64),
    )
    assert len(history) == 10 and mean.dtype == std.dtype == torch.float64
    print("PASS kept-sweep mean/std, population normalization, and complete energy history")
    print("All checks passed. These are implementation checks, not experimental results.")


if __name__ == "__main__":
    main()
