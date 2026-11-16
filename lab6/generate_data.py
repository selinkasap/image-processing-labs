"""Generate and save the Lab 6 data once, then make the D1 scatter plot."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TRUE_WEIGHTS = np.array([0.4, 0.4, 0.2], dtype=np.float64)
TRUE_MEANS = np.array([[2.0, 2.0], [-2.0, -2.0], [5.5, 2.0]], dtype=np.float64)
TRUE_COVARIANCES = np.array(
    [[[1.0, 0.1], [0.1, 1.0]],
     [[1.0, -0.1], [-0.1, 1.0]],
     [[1.0, 0.2], [0.2, 0.5]]],
    dtype=np.float64,
)


def draw_data():
    """Return Y (500, 2), labels (500,), and the RNG name, using seed 0."""
    rng = np.random.default_rng(0)
    Y = np.empty((500, 2), dtype=np.float64)
    labels = np.empty(500, dtype=np.int64)
    # Follow Step 4 literally: one label, then its sample, before the next label.
    for n in range(len(Y)):
        labels[n] = rng.choice(3, p=TRUE_WEIGHTS)
        m = labels[n]
        Y[n] = rng.multivariate_normal(TRUE_MEANS[m], TRUE_COVARIANCES[m])
    return Y, labels, type(rng.bit_generator).__name__


def validate_saved_data(Y, labels, weights, means, covariances):
    """Reject invalid or differently parameterized data rather than overwrite it."""
    if Y.shape != (500, 2) or labels.shape != (500,):
        raise ValueError("The saved data do not have the required shapes.")
    if not np.isfinite(Y).all() or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("The saved data contain invalid values or non-integer labels.")
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Saved labels must be 0, 1, or 2.")
    for actual, expected in ((weights, TRUE_WEIGHTS), (means, TRUE_MEANS),
                             (covariances, TRUE_COVARIANCES)):
        if not np.array_equal(actual, expected):
            raise ValueError("The saved parameters do not match Step 4. Keep your old "
                             "file separately and check it; do not silently mix data sets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder in which to create data/ and outputs/.")
    args = parser.parse_args()
    root = args.root.resolve()
    data_dir, outputs = root / "data", root / "outputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    path = data_dir / "mixture.npz"

    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            Y, labels = saved["Y"], saved["labels"]
            validate_saved_data(Y, labels, saved["true_weights"],
                                saved["true_means"], saved["true_covariances"])
        print(f"Reusing the existing data: {path}")
    else:
        Y, labels, bit_generator = draw_data()
        np.savez_compressed(path, Y=Y, labels=labels,
                            true_weights=TRUE_WEIGHTS, true_means=TRUE_MEANS,
                            true_covariances=TRUE_COVARIANCES)
        metadata = {
            "seed": 0,
            "generator": "numpy.random.default_rng",
            "bit_generator": bit_generator,
            "numpy_version": np.__version__,
            "sampling_order": "For n=0,...,499: draw label, then draw that sample.",
            "N": 500, "p": 2, "true_M": 3,
        }
        (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Generated and saved data: {path}")

    fig, ax = plt.subplots(figsize=(7.2, 5.0), layout="constrained")
    for m in range(3):
        points = Y[labels == m]
        ax.scatter(points[:, 0], points[:, 1], s=18, alpha=0.75,
                   label=f"True class {m} (n={len(points)})")
    ax.set(xlabel=r"$y_1$", ylabel=r"$y_2$", title="D1: generated Gaussian-mixture samples")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.2)
    figure_path = outputs / "D1_true_classes.png"
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)
    print(f"Y shape: {Y.shape}; labels shape: {labels.shape}")
    print(f"Class counts: {np.bincount(labels, minlength=3).tolist()}")
    print(f"D1 figure: {figure_path}")
    print("Keep the sample order unchanged. Later initializations use the first rows.")


if __name__ == "__main__":
    main()
