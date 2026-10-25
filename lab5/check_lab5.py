"""Numerical checks for Lab 5; no downloads and no neural-network weights."""

import json
from pathlib import Path
import torch
import lab3
import lab4
import lab5


def run_checks(a):
    """Check operators, the QGGMRF step, and both PnP interfaces; return metrics."""
    gen = torch.Generator().manual_seed(2026)
    u = torch.randn((32, 40), dtype=torch.float64, generator=gen)
    y = torch.randn(u.shape, dtype=u.dtype, generator=gen)
    ah = lab5.kernel_dft(a, u.shape)
    fft_forward = torch.fft.ifft2(ah * torch.fft.fft2(u)).real
    fft_adjoint = torch.fft.ifft2(ah.conj() * torch.fft.fft2(u)).real
    checks = {
        "fft_forward_max_abs": (fft_forward - lab3.forward(u, a)).abs().max().item(),
        "fft_adjoint_max_abs": (fft_adjoint - lab3.adjoint(u, a)).abs().max().item(),
    }
    for sp in (0.01, 0.05, 1.0):
        x = lab5.prox_data(u, y, ah, 0.02, sp)
        residual = (lab3.adjoint(lab3.forward(x, a) - y, a) / 0.02**2
                    + (x - u) / sp**2)
        rhs = lab3.adjoint(y, a) / 0.02**2 + u / sp**2
        checks[f"prox_normal_equation_relative_{sp:g}"] = (
            torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(rhs)).item()
    identity = torch.ones((1, 1), dtype=u.dtype)
    identity_hat = lab5.kernel_dft(identity, u.shape)
    exact_identity = (y / 0.02**2 + u / 0.05**2) / (1/0.02**2 + 1/0.05**2)
    checks["prox_identity_max_abs"] = (
        lab5.prox_data(u, y, identity_hat, 0.02, 0.05) - exact_identity).abs().max().item()
    sx, p, q, T = 0.020, 2.0, 1.2, 1.0
    z = (0.1*u).requires_grad_(True)
    prior = lab5.qggmrf_prior(z, sx, p, q, T)
    auto = torch.autograd.grad(prior, z)[0]
    analytic, _ = lab5._qggmrf_gradient_weights(z.detach(), sx, p, q, T)
    checks["prior_gradient_max_abs"] = (auto - analytic).abs().max().item()
    previous_prior = lab4.true_cost(z, z, identity, 0.05, sx, p, q, T)
    checks["prior_cost_vs_lab4_relative"] = ((prior - previous_prior).abs() / prior.abs()).item()
    result, _ = lab4.reconstruct(0.1*y, identity, 0.05, sx, p, q, T, 5, 1.0)
    own = lab5.denoise_qggmrf(0.1*y, 0.05, sx, p, q, T, 5)
    checks["five_denoising_steps_vs_lab4_max_abs"] = (result - own).abs().max().item()
    constant = torch.full_like(u, 0.5)
    checks["constant_image_change"] = (
        lab5.denoise_qggmrf(constant, 0.05, sx, p, q, T, 5) - constant).abs().max().item()
    before = lab5.qggmrf_prior(0.1*y, sx, p, q, T)
    after = lab5.qggmrf_prior(own, sx, p, q, T) + (own - 0.1*y).square().sum() / (2*0.05**2)
    checks["denoising_objective_decreased"] = bool(after < before)
    # With an identity H and A=I, ADMM tends to the observed data exactly.
    x, history = lab5.pnp_admm(y, identity_hat, lambda t: t, 0.02, 0.05, 5)
    checks["identity_agents_final_max_abs"] = (x-y).abs().max().item()
    assert len(history) == 5
    # Same optimization written as one run or resumed from a checkpoint.
    parameters = (0.05, sx, p, q, T, 3)
    first = list(lab5._admm_steps(0.1*y, ah, None, 0.02, 0.05, 2,
                                warm_parameters=parameters))[-1]
    resumed = list(lab5._admm_steps(0.1*y, ah, None, 0.02, 0.05, 4,
                                  warm_parameters=parameters, state=first))[-1]
    whole, whole_history = lab5.pnp_qggmrf_map(0.1*y, ah, 0.02, 0.05,
                                              *parameters[:-1], 4, parameters[-1])
    checks["checkpoint_restart_max_abs"] = (resumed["x"] - whole).abs().max().item()
    assert len(whole_history) == 4
    pg, history = lab5.pnp_prox_grad(y, identity_hat, lambda t: t, 0.02, 0.025, 3)
    checks["identity_pg_max_abs"] = (pg-y).abs().max().item()
    assert len(history) == 3
    for name, value in checks.items():
        if isinstance(value, bool):
            assert value, name
        else:
            assert value < 1e-8, (name, value)
    checks["all_checks_passed"] = True
    return checks


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    a = lab3.load_kernel(root / "levin09_kernels/levin09_kernel1.txt")
    print(json.dumps(run_checks(a), indent=2))
    print("ALL CHECKS PASSED")
