"""Gaussian-mixture EM and MDL merge search for ECE 60141 Lab 6.

All seven public function signatures match the lab instructions.
Arrays are NumPy float64; log likelihoods are natural logarithms.
"""

import numpy as np
from scipy.special import logsumexp

EPSILON = 1e-6


def _component_log_prob(Y, weights, means, covariances):
    """Return log(pi_m) + log N(y_n | mu_m,R_m), shape (N,M)."""
    Y = np.asarray(Y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    covariances = np.asarray(covariances, dtype=np.float64)
    if Y.ndim != 2 or means.ndim != 2:
        raise ValueError("Y and means must be two-dimensional arrays")
    N, p = Y.shape
    M = weights.size
    if weights.shape != (M,) or means.shape != (M, p) or covariances.shape != (M, p, p):
        raise ValueError("Invalid model parameter shapes")
    if not np.isfinite(Y).all() or not np.isfinite(weights).all() or not np.isfinite(means).all() or not np.isfinite(covariances).all():
        raise ValueError("Inputs must be finite")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-10):
        raise ValueError("Mixture weights must be nonnegative and sum to one")
    result = np.empty((N, M), dtype=np.float64)
    constant = p * np.log(2.0 * np.pi)
    for m in range(M):
        sign, logdet = np.linalg.slogdet(covariances[m])
        if sign <= 0 or np.linalg.eigvalsh(covariances[m]).min() <= 0:
            raise ValueError("Covariances must be positive definite")
        centered = Y - means[m]
        maha = np.sum(centered * np.linalg.solve(covariances[m], centered.T).T, axis=1)
        logw = np.log(weights[m]) if weights[m] > 0 else -np.inf
        result[:, m] = logw - 0.5 * (constant + logdet + maha)
    return result


def e_step(Y, weights, means, covariances):
    """Return posterior probabilities P (N,M), equation (6), via log-sum-exp."""
    logits = _component_log_prob(Y, weights, means, covariances)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def m_step(Y, P):
    """Return new (weights, means, covariances), equations (7)-(8); add 1e-6 I."""
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if Y.ndim != 2 or P.ndim != 2 or len(Y) != len(P):
        raise ValueError("Y must be (N,p), P must be (N,M)")
    if not np.isfinite(Y).all() or not np.isfinite(P).all() or (P < 0).any():
        raise ValueError("Data and responsibilities must be finite and P nonnegative")
    if not np.allclose(P.sum(axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError("Each responsibility row must sum to one")
    N, p = Y.shape
    counts = P.sum(axis=0)
    if (counts <= 1e-12).any():
        raise ValueError("A component has effectively zero responsibility mass")
    weights = counts / N
    means = (P.T @ Y) / counts[:, None]
    centered = Y[:, None, :] - means[None, :, :]
    covariances = np.einsum('nm,nmi,nmj->mij', P, centered, centered, optimize=True) / counts[:, None, None]
    covariances += EPSILON * np.eye(p)[None, :, :]
    return weights, means, covariances


def log_likelihood(Y, weights, means, covariances):
    """Return observed-data log likelihood, equation (3), using log-sum-exp."""
    logits = _component_log_prob(Y, weights, means, covariances)
    return float(logsumexp(logits, axis=1).sum())


def run_em(Y, weights, means, covariances, num_iterations):
    """Run EM; return params and likelihood history including its starting value."""
    if not isinstance(num_iterations, (int, np.integer)) or num_iterations < 0:
        raise ValueError("num_iterations must be a nonnegative integer")
    weights = np.array(weights, dtype=np.float64, copy=True)
    means = np.array(means, dtype=np.float64, copy=True)
    covariances = np.array(covariances, dtype=np.float64, copy=True)
    history = [log_likelihood(Y, weights, means, covariances)]
    for _ in range(num_iterations):
        P = e_step(Y, weights, means, covariances)
        weights, means, covariances = m_step(Y, P)
        history.append(log_likelihood(Y, weights, means, covariances))
    return weights, means, covariances, history


def mdl(Y, weights, means, covariances):
    """Return MDL = -logL + (L(M)/2)*log(N*p), equations (12)-(13)."""
    N, p = np.asarray(Y).shape
    M = len(weights)
    param_count = M * (1 + p + p * (p + 1) / 2) - 1
    return float(-log_likelihood(Y, weights, means, covariances) + 0.5 * param_count * np.log(N * p))


def _pair_merge(weights, means, covariances, i, j):
    """Moment-match components i,j and preserve other component order."""
    wi, wj = weights[i], weights[j]
    w = wi + wj
    if w <= 0:
        raise ValueError("Cannot merge two zero-weight components")
    mean = (wi * means[i] + wj * means[j]) / w
    di, dj = means[i] - mean, means[j] - mean
    cov = (wi * (covariances[i] + np.outer(di, di))
           + wj * (covariances[j] + np.outer(dj, dj))) / w
    keep = [k for k in range(len(weights)) if k != j]
    new_w = weights[keep].copy()
    new_mu = means[keep].copy()
    new_R = covariances[keep].copy()
    pos = keep.index(i)
    new_w[pos], new_mu[pos], new_R[pos] = w, mean, cov
    return new_w, new_mu, new_R


def merge_closest(Y, weights, means, covariances):
    """Merge minimum-distance pair, equations (14)-(16), returning an M-1 model."""
    weights = np.asarray(weights, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    covariances = np.asarray(covariances, dtype=np.float64)
    M = len(weights)
    if M < 2:
        raise ValueError("At least two components are required for a merge")
    N = len(Y)
    best_pair = None
    best_distance = np.inf
    for i in range(M - 1):
        for j in range(i + 1, M):
            _, _, R = _pair_merge(weights, means, covariances, i, j)
            merged_cov = R[i]  # i is retained at its original index
            s_merged, ld_merged = np.linalg.slogdet(merged_cov)
            s_i, ld_i = np.linalg.slogdet(covariances[i])
            s_j, ld_j = np.linalg.slogdet(covariances[j])
            if min(s_merged, s_i, s_j) <= 0:
                raise ValueError("Covariance is not positive definite")
            distance = (N / 2) * (weights[i] * (ld_merged - ld_i)
                                   + weights[j] * (ld_merged - ld_j))
            if distance < best_distance:
                best_distance, best_pair = distance, (i, j)
    return _pair_merge(weights, means, covariances, *best_pair)


def estimate_order(Y, max_order, initial_means, num_iterations):
    """Descending warm-start MDL search: (per_order, trace).

    per_order[M] = {'mdl', 'weights', 'means', 'covariances', 'log_likelihood_history'}.
    trace entries have {'iteration', 'order', 'event', 'mdl'} where event is
    'initial', 'em', or 'merge'. Merge uses the same iteration index as
    the preceding EM update (or initial point), for D11's vertical jump.
    """
    Y = np.asarray(Y, dtype=np.float64)
    N, p = Y.shape
    if not isinstance(max_order, (int, np.integer)) or max_order < 1:
        raise ValueError("max_order must be positive")
    means = np.array(initial_means, dtype=np.float64, copy=True)
    if means.shape != (max_order, p):
        raise ValueError("initial_means must be (max_order,p)")
    weights = np.full(max_order, 1.0 / max_order)
    covariances = np.repeat(np.eye(p)[None], max_order, axis=0)
    per_order = {}
    trace = []
    count = 0
    for M in range(max_order, 0, -1):
        # The first current-order value is either the global initialization
        # or the immediate post-merge event from the previous order.
        if M == max_order:
            trace.append({'iteration': count, 'order': M, 'event': 'initial',
                          'mdl': mdl(Y, weights, means, covariances)})
        weights, means, covariances, history = run_em(Y, weights, means, covariances, num_iterations)
        for ll in history[1:]:
            count += 1
            penalty = 0.5 * (M * (1 + p + p * (p + 1) / 2) - 1) * np.log(N * p)
            trace.append({'iteration': count, 'order': M, 'event': 'em', 'mdl': float(-ll + penalty)})
        per_order[M] = {'mdl': mdl(Y, weights, means, covariances),
                        'weights': weights.copy(), 'means': means.copy(),
                        'covariances': covariances.copy(),
                        'log_likelihood_history': list(history)}
        if M > 1:
            weights, means, covariances = merge_closest(Y, weights, means, covariances)
            trace.append({'iteration': count, 'order': M - 1, 'event': 'merge',
                          'mdl': mdl(Y, weights, means, covariances)})
    return per_order, trace
