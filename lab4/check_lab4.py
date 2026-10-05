"""Independent numerical tests for Lab 4 (not the lab4.py submission)."""

import torch
import lab4 as m
from lab3 import prior_cost as gaussian_prior_cost


def _direct_unique_pairs(x, sigma_x, p, q, T):
    """Independently sum each undirected edge once, using four array slices."""
    return (m.rho(x[1:, :] - x[:-1, :], sigma_x, p, q, T).sum() / 6
            + m.rho(x[:, 1:] - x[:, :-1], sigma_x, p, q, T).sum() / 6
            + m.rho(x[1:, 1:] - x[:-1, :-1], sigma_x, p, q, T).sum() / 12
            + m.rho(x[1:, :-1] - x[:-1, 1:], sigma_x, p, q, T).sum() / 12)


def run_checks(a):
    """Test potential, boundaries, derivatives, and surrogate steps; return metrics."""
    gen = torch.Generator().manual_seed(123)
    sx, p, q, T, sw = .02, 2.0, 1.2, 1.0, .02
    x = torch.randn(24, 26, dtype=torch.float64, generator=gen) * .1
    y = torch.randn(x.shape, dtype=x.dtype, generator=gen) * .1
    metrics = {}
    close = torch.testing.assert_close

    d = torch.tensor([-0.3, -0.02, -1e-10, 0, 1e-10, .02, .3],
                     dtype=torch.float64, requires_grad=True)
    f = m.rho(d, sx, p, q, T)
    gp = m.rho_prime(d, sx, p, q, T)
    ga = torch.autograd.grad(f.sum(), d)[0]
    assert torch.isfinite(f).all() and torch.isfinite(ga).all()
    close(ga, gp, rtol=1e-11, atol=1e-10)
    close(f, m.rho(-d, sx, p, q, T))
    close(gp, -m.rho_prime(-d, sx, p, q, T))
    assert f[3].item() == 0 and ga[3].item() == 0
    metrics['rho_prime_vs_autograd_max_abs'] = (gp-ga).abs().max().item()
    origin = torch.tensor(0., dtype=x.dtype, requires_grad=True)
    origin_grad = torch.autograd.grad(m.rho(origin,sx,p,q,T),origin,create_graph=True)[0]
    origin_hessian = torch.autograd.grad(origin_grad,origin)[0]
    close(origin_hessian,origin.new_tensor(1/sx**2),rtol=0,atol=1e-12)
    metrics['potential_second_derivative_at_zero'] = origin_hessian.item()

    # Compare the stable formula with a literal evaluation away from zero.
    nz = d.detach()[d.detach().abs() > m.EPS]
    v = (nz.abs()/(T*sx)).pow(q-p)
    literal = nz.abs().pow(p)/(p*sx**p) * v/(1+v)
    close(m.rho(nz, sx, p, q, T), literal, rtol=1e-13, atol=1e-13)

    tiny = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    dif, valid = m.neighbor_diffs(tiny)
    assert dif.shape == valid.shape == (8, 3, 4) and valid.dtype == torch.bool
    assert valid[:, 0, 0].sum().item() == 3
    assert valid[:, 0, 1].sum().item() == 5
    assert valid[:, 1, 1].sum().item() == 8
    assert not dif[~valid].any()
    # Offset (-1,-1) at (1,1) points to (0,0): 5-0=5.
    assert dif[0, 1, 1].item() == 5
    constant = torch.ones_like(x)
    bt0 = m.surrogate_weights(constant, sx, p, q, T)
    _, vm = m.neighbor_diffs(constant)
    target = constant.new_tensor(m.B_WEIGHTS).view(8,1,1)*vm/(2*sx**2)
    close(bt0, target, rtol=0, atol=0)
    metrics['zero_difference_weights_max_abs'] = (bt0-target).abs().max().item()

    gradient = m.true_gradient(x, y, a, sw, sx, p, q, T)
    dif, valid = m.neighbor_diffs(x)
    bw = x.new_tensor(m.B_WEIGHTS).view(8, 1, 1)
    # Equation (16) used ONLY as a test, never in reconstruct().
    reference_gradient = (m.adjoint(m.forward(x,a)-y, a)/sw**2
                          + (bw*m.rho_prime(dif,sx,p,q,T)*valid).sum(0))
    close(gradient, reference_gradient, rtol=1e-11, atol=1e-10)
    metrics['true_gradient_vs_equation16_max_abs'] = (gradient-reference_gradient).abs().max().item()
    prior = .5*(bw*m.rho(dif,sx,p,q,T)*valid).sum()
    unique_prior = _direct_unique_pairs(x,sx,p,q,T)
    close(prior, unique_prior, rtol=1e-13, atol=1e-10)
    metrics['directed_vs_unique_pair_cost_abs'] = (prior-unique_prior).abs().item()
    # Very large T approaches, rather than switches to, the exact Lab 3 Gaussian.
    largeTprior = _direct_unique_pairs(x,sx,p,q,1e20)
    close(largeTprior, gaussian_prior_cost(x,sx), rtol=1e-12, atol=1e-9)

    grid = torch.cat([torch.linspace(-.3,.3,2401,dtype=x.dtype),
                      x.new_tensor([-.15,-.02,.02,.15])])
    gaps = []
    for touch in (.02, .15):
        t = x.new_tensor(touch)
        coef = m.rho_prime(t,.2,p,q,T)/(2*t)
        surrogate = coef*(grid.square()-t.square())+m.rho(t,.2,p,q,T)
        gap = surrogate-m.rho(grid,.2,p,q,T)
        assert gap.min() >= -1e-12
        gaps.append(gap.min().item())
    metrics['sampled_surrogate_min_gaps'] = gaps

    # Check tangency and g^t H g by differentiating the fixed quadratic itself.
    bt = m.surrogate_weights(x,sx,p,q,T).detach()
    leaf = x.clone().requires_grad_(True)
    ld, _ = m.neighbor_diffs(leaf)
    Q = ((m.forward(leaf,a)-y).square().sum()/(2*sw**2)
         + .5*(bt*ld.square()).sum())
    qg = torch.autograd.grad(Q,leaf,create_graph=True)[0]
    close(qg,gradient,rtol=1e-11,atol=1e-10)
    Hg = torch.autograd.grad((qg*gradient).sum(),leaf)[0]
    quadratic_autograd = (gradient*Hg).sum()
    dg,_ = m.neighbor_diffs(gradient)
    quadratic_formula = m.forward(gradient,a).square().sum()/sw**2+(bt*dg.square()).sum()
    close(quadratic_autograd,quadratic_formula,rtol=1e-12,atol=1e-8)
    metrics['surrogate_tangent_gradient_max_abs'] = (qg-gradient).abs().max().item()
    metrics['directional_curvature_relative_error'] = ((quadratic_autograd-quadratic_formula).abs()/quadratic_formula.abs()).item()
    alpha = m.optimal_step_size(x,gradient,a,sw,sx,p,q,T)
    close(alpha,gradient.square().sum()/quadratic_formula,rtol=1e-13,atol=0)

    # The prescribed loop must decrease f, keep N+1 costs, and not mutate y.
    original_y = y.clone()
    for temp in (1.0, 100.0):
        out, hist = m.reconstruct(y,a,sw,sx,p,q,temp,6,1)
        assert len(hist) == 7 and torch.isfinite(out).all()
        increments = torch.diff(torch.tensor(hist,dtype=x.dtype))
        assert (increments < 0).all()
        metrics[f'small_run_T{temp:g}_largest_cost_increment'] = increments.max().item()
    close(y,original_y,rtol=0,atol=0)
    identity = torch.ones((1,1),dtype=x.dtype)
    zero = torch.zeros((3,4),dtype=x.dtype)
    out,hist = m.reconstruct(zero,identity,sw,sx,p,q,T,3,1)
    close(out,zero,rtol=0,atol=0)
    assert hist == [0.0]*4
    metrics['status'] = 'PASS'
    return metrics
