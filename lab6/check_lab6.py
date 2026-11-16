"""Step 7 checks: run one after implementing each Lab 6 function."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import lab6

EPSILON = 1e-6


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def valid_model(weights, means, covariances, M, p):
    weights, means, covariances = map(np.asarray, (weights, means, covariances))
    assert weights.shape == (M,)
    assert means.shape == (M, p)
    assert covariances.shape == (M, p, p)
    assert np.isfinite(weights).all() and np.isfinite(means).all()
    assert np.isfinite(covariances).all()
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(covariances, covariances.transpose(0, 2, 1),
                               rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(covariances).min() > 0


def test_e_step(Y, labels, weights, means, covariances):
    distant = np.array([[1000.0, -1000.0]], dtype=np.float64)
    test_Y = np.vstack((Y, distant))
    P = np.asarray(lab6.e_step(test_Y, weights, means, covariances))
    assert P.shape == (len(test_Y), len(weights))
    assert np.isfinite(P).all(), "Nonfinite responsibilities, including distant test point."
    assert (P >= 0).all() and (P <= 1).all()
    error = float(np.max(np.abs(P.sum(axis=1) - 1)))
    np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    return {"max_row_sum_error": error, "far_point": distant[0],
            "far_point_probabilities": P[-1], "all_finite": True}


def test_m_step(Y, labels, weights, means, covariances):
    M, p = len(weights), Y.shape[1]
    P = np.eye(M, dtype=np.float64)[labels]
    w, mu, R = lab6.m_step(Y, P)
    valid_model(w, mu, R, M, p)
    direct_w, direct_mu, direct_R = [], [], []
    for m in range(M):
        points = Y[labels == m]
        mean = points.mean(axis=0)
        centered = points - mean
        direct_w.append(len(points) / len(Y))
        direct_mu.append(mean)
        # ML covariance divides by class size, not class size minus one.
        direct_R.append(centered.T @ centered / len(points))
    direct_w, direct_mu, direct_R = map(np.asarray, (direct_w, direct_mu, direct_R))
    regularized_reference = direct_R + EPSILON * np.eye(p)[None, :, :]
    np.testing.assert_allclose(w, direct_w, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mu, direct_mu, rtol=0, atol=1e-12)
    np.testing.assert_allclose(R, regularized_reference, rtol=0, atol=1e-11)
    return {
        "weight_max_abs_error": float(np.max(np.abs(w - direct_w))),
        "mean_max_abs_error": float(np.max(np.abs(mu - direct_mu))),
        "covariance_max_abs_error_vs_regularized_ML": float(np.max(np.abs(R - regularized_reference))),
        "covariance_max_abs_difference_vs_unregularized_ML": float(np.max(np.abs(R - direct_R))),
        "covariance_comparison_note": "Same 1e-6 I added to the direct ML reference; denominator is N_m.",
    }


def test_log_likelihood(Y, labels, weights, means, covariances):
    mu, R = means[0], covariances[0]
    value = lab6.log_likelihood(Y, np.ones(1), mu[None, :], R[None, :, :])
    assert np.isscalar(value) and np.isfinite(value)
    # Independent direct Gaussian calculation; no mixture routine is reused.
    centered = Y - mu
    inverse = np.linalg.inv(R)
    mahalanobis = np.sum((centered @ inverse) * centered, axis=1)
    reference = -0.5 * np.sum(Y.shape[1] * np.log(2 * np.pi)
                              + np.log(np.linalg.det(R)) + mahalanobis)
    np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-9)
    return {"single_gaussian_log_likelihood": float(value),
            "direct_reference": float(reference),
            "absolute_difference": float(abs(value - reference))}


def monotonicity(history):
    history = np.asarray(history, dtype=np.float64)
    assert history.shape == (21,), "Use 20 updates plus the initial likelihood."
    assert np.isfinite(history).all()
    changes = np.diff(history)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(history))))
    assert changes.min() >= -tolerance, "Log likelihood decreased beyond the declared numerical tolerance."
    return {"minimum_signed_increment": float(changes.min()),
            "largest_decrease_magnitude": float(max(0.0, -changes.min())),
            "accepted_absolute_tolerance": tolerance}


def test_run_em(Y, labels, weights, means, covariances):
    M, p = len(weights), Y.shape[1]
    initial = (np.full(M, 1 / M), Y[:M].copy(), np.repeat(np.eye(p)[None], M, axis=0))
    w, mu, R, history = lab6.run_em(Y, *initial, 20)
    valid_model(w, mu, R, M, p)
    normal_check = monotonicity(history)
    wt, mut, Rt, histt = lab6.run_em(Y, weights.copy(), means.copy(), covariances.copy(), 20)
    valid_model(wt, mut, Rt, M, p)
    true_check = monotonicity(histt)
    pairing = min(permutations(range(M)),
                  key=lambda perm: np.linalg.norm(mut[list(perm)] - means, axis=1).sum())
    idx = np.array(pairing)
    return {
        "standard_initialization": normal_check,
        "true_initialization": true_check,
        "true_initialization_weight_max_abs_change": float(np.max(np.abs(wt[idx] - weights))),
        "true_initialization_mean_L2_changes": np.linalg.norm(mut[idx] - means, axis=1),
        "true_initialization_covariance_Frobenius_changes": np.linalg.norm(Rt[idx] - covariances, axis=(1, 2)),
        "true_initialization_parameters_after_20": {"weights": wt[idx], "means": mut[idx], "covariances": Rt[idx]},
        "note": "The assignment gives no numerical definition of 'close'. Inspect the reported drift; finite-sample ML need not equal generating parameters.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("e_step", "m_step", "log_likelihood", "run_em")
    parser.add_argument("--function", choices=names + ("all",), required=True)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/mixture.npz")
    args = parser.parse_args()
    if not args.data.exists():
        parser.error("Run python generate_data.py first.")
    with np.load(args.data, allow_pickle=False) as data:
        values = [data[key] for key in ("Y", "labels", "true_weights", "true_means", "true_covariances")]
    outputs = Path(__file__).resolve().parent / "outputs"
    outputs.mkdir(exist_ok=True)
    tests = {"e_step": test_e_step, "m_step": test_m_step,
             "log_likelihood": test_log_likelihood, "run_em": test_run_em}
    selected = names if args.function == "all" else (args.function,)
    results = {}
    try:
        for name in selected:
            result = tests[name](*values)
            results[name] = result
            text = json.dumps(result, indent=2, default=as_json, allow_nan=False)
            (outputs / f"D4_{name}_check.json").write_text(text + "\n")
            print(f"\n{name}: numerical checks passed\n{text}")
    except NotImplementedError as error:
        parser.exit(2, f"\nNOT IMPLEMENTED YET: {error}\nThis is a starter scaffold, not an installation error.\n")
    if args.function == "all":
        text = json.dumps(results, indent=2, default=as_json, allow_nan=False)
        (outputs / "D4_checks.json").write_text(text + "\n")
        print("\nALL FOUR NUMERICAL CHECK GROUPS PASSED. Review the true-parameter drift too.")


if __name__ == "__main__":
    main()
