"""Run the Lab 3 experiments. Use --stage checks before other stages.

This is the experiment driver, NOT the standalone lab3.py submission.
Data are loaded from this script's folder; all outputs go to outputs/.
Noise uses CPU float64 and a fresh PyTorch generator with seed 0 per experiment.
The full 50 updates are retained and the first NRMSE<0.002 step is reported.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a GUI/display server.
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import lab3


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def image_panel(x, title):
    """Render a single panel; clipping here does not change the tensor."""
    fig = plt.figure(figsize=(6.4, 4.7), dpi=180)
    ax = fig.add_axes([0.025, 0.055, 0.95, 0.84])
    ax.imshow(x.detach().cpu().clamp(0, 1).numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()
    data = io.BytesIO()
    fig.savefig(data, format="png", dpi=180)
    plt.close(fig)
    data.seek(0)
    return Image.open(data).convert("RGB").copy()


def chart_panel(values, title, ylabel, start=0, log=False, threshold=None):
    """Make one standalone chart; compound figures are assembled afterward."""
    fig = plt.figure(figsize=(6.4, 4.7), dpi=180)
    ax = fig.add_axes([0.16, 0.15, 0.80, 0.74])
    values = np.asarray(values, dtype=float)
    if log:
        values = np.maximum(values, np.finfo(float).tiny)  # display only
        ax.set_yscale("log")
    ax.plot(np.arange(start, start + len(values)), values)
    if threshold is not None:
        ax.axhline(threshold, linestyle="--", label="0.2% threshold")
        ax.legend()
    ax.set_xlabel("Iteration n")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    data = io.BytesIO()
    fig.savefig(data, format="png", dpi=180)
    plt.close(fig)
    data.seek(0)
    return Image.open(data).convert("RGB").copy()


def save_panels(panels, path, columns=2):
    width, height = panels[0].size
    rows = math.ceil(len(panels) / columns)
    canvas = Image.new("RGB", (columns * width, rows * height), "white")
    for index, panel in enumerate(panels):  # panels, not pixels
        canvas.paste(panel, ((index % columns) * width, (index // columns) * height))
    canvas.save(path, dpi=(180, 180))


def fingerprint(root):
    paths = [root / "lab3.py", root / "kodim23.pgm",
             root / "levin09_kernels" / "levin09_kernel1.txt"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def checks(x, a, output, stamp):
    """Run the five specified tests, plus independent implementation checks."""
    print("Checking adjoints and gradients before generating images...", flush=True)
    generator = torch.Generator().manual_seed(0)
    u = torch.randn(x.shape, dtype=torch.float64, generator=generator)
    v = torch.randn(x.shape, dtype=torch.float64, generator=generator)
    atv = lab3.adjoint(v, a)
    auto_atv = lab3.adjoint_autograd(v, a)
    au = lab3.forward(u, a)
    atu = lab3.adjoint(u, a)
    lhs = (au * v).sum()
    rhs = (u * atv).sum()
    if lhs.item() == 0:
        raise RuntimeError("Zero inner product: relative check is undefined.")
    sigma_x, sigma_w = 0.05, 0.05
    b_left = (u * lab3.prior_grad(v, sigma_x)).sum()
    b_right = (v * lab3.prior_grad(u, sigma_x)).sum()
    y_small = torch.randn((32, 32), dtype=torch.float64, generator=generator)
    z = torch.randn((32, 32), dtype=torch.float64, generator=generator, requires_grad=True)
    autograd_gradient = torch.autograd.grad(
        lab3.cost(z, y_small, a, sigma_w, sigma_x), z)[0]
    analytic_gradient = lab3.cost_grad(z.detach(), y_small, a, sigma_w, sigma_x)
    metrics = {
        "seed": 0,
        "random_image_shape": list(x.shape),
        "sigma_x_for_checks_4_5": sigma_x,
        "sigma_w_for_check_5": sigma_w,
        "check1_adjoint_max_abs": (atv - auto_atv).abs().max().item(),
        "check2_transpose_relative": ((lhs - rhs).abs() / lhs.abs()).item(),
        "check3_A_minus_At_max_abs": (au - atu).abs().max().item(),
        "check3_A_max_abs_reference": au.abs().max().item(),
        "check4_B_symmetry_abs": (b_left - b_right).abs().item(),
        "check4_B_symmetry_relative_extra": ((b_left - b_right).abs()
            / torch.maximum(b_left.abs(), b_right.abs()).clamp_min(1)).item(),
        "check5_cost_gradient_max_abs": (autograd_gradient - analytic_gradient).abs().max().item(),
    }
    torch.testing.assert_close(atv, auto_atv, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(b_left, b_right, rtol=1e-10, atol=1e-8)
    torch.testing.assert_close(autograd_gradient, analytic_gradient, rtol=1e-10, atol=1e-9)
    if metrics["check3_A_minus_At_max_abs"] < 1e-3:
        raise AssertionError("A and A^t unexpectedly match; check the kernel orientation.")

    # Independent checks: these can catch a consistently implemented wrong model.
    identity = torch.ones((1, 1), dtype=torch.float64)
    torch.testing.assert_close(lab3.forward(z.detach(), identity), z.detach())
    torch.testing.assert_close(lab3.prior_grad(torch.ones((32, 32), dtype=torch.float64), sigma_x),
                               torch.zeros((32, 32), dtype=torch.float64), atol=1e-10, rtol=0)
    impulse = torch.zeros((41, 43), dtype=torch.float64)
    impulse[20, 21] = 1
    expected = torch.zeros_like(impulse)
    ph, pw = a.shape[0] // 2, a.shape[1] // 2
    expected[20-ph:21+ph, 21-pw:22+pw] = a
    torch.testing.assert_close(lab3.forward(impulse, a), expected, rtol=1e-12, atol=1e-12)
    t = z.detach()
    pair_sum = ((t[1:, :] - t[:-1, :]).square().sum()
                + (t[:, 1:] - t[:, :-1]).square().sum()) / 6.0
    pair_sum += ((t[1:, 1:] - t[:-1, :-1]).square().sum()
                 + (t[1:, :-1] - t[:-1, 1:]).square().sum()) / 12.0
    torch.testing.assert_close(lab3.prior_cost(t, sigma_x), pair_sum / (2 * sigma_x**2))

    # Check the shared GD engine against a literal implementation of the update.
    alpha = 1.0 / (1.0 / sigma_w**2 + 2.0 / sigma_x**2)
    ref = y_small.clone()
    reference_history = [lab3.cost(ref, y_small, a, sigma_w, sigma_x).item()]
    for _ in range(3):
        ref = ref - alpha * lab3.cost_grad(ref, y_small, a, sigma_w, sigma_x)
        reference_history.append(lab3.cost(ref, y_small, a, sigma_w, sigma_x).item())
    got, history = lab3.gradient_descent(y_small, a, sigma_w, sigma_x, 3)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.tensor(history, dtype=torch.float64),
                               torch.tensor(reference_history, dtype=torch.float64))
    assert len(history) == 4
    text = "\n".join(f"{key}: {value}" for key, value in metrics.items())
    text += "\nAdditional tests: identity, impulse orientation, constant prior,\n"
    text += "pairwise prior energy, and GD update/history: PASS\nALL CHECKS PASSED\n"
    print(text)
    (output / "D2_D6_checks.txt").write_text(text)
    save_json(output / "checks.json", {"status": "PASS", "fingerprint": stamp, **metrics})


def operators(x, a, output):
    ax = lab3.forward(x, a)
    atx = lab3.adjoint(x, a)
    save_panels([image_panel(x, "(a) Clean image x"),
                 image_panel(ax, "(b) Forward image Ax"),
                 image_panel(atx, "(c) Adjoint image A^t x"),
                 image_panel(ax-atx+0.5, "(d) Ax - A^t x + 0.5 (display only)")],
                output / "D1_operators.png")
    n = x.numel()
    nonzero = torch.count_nonzero(a).item()  # strictly nonzero; no thresholding
    dense = n*n*8
    sparse = n*nonzero*(8+4)
    kernel_bytes = a.numel()*a.element_size()
    text = f"Image H,W: {tuple(x.shape)}\nKernel shape: {tuple(a.shape)}\n"
    text += f"Kernel sum: {a.sum().item():.17g}\nNonzero kernel entries K: {nonzero}\n"
    text += f"N = {x.shape[0]} * {x.shape[1]} = {n:,}\n"
    text += f"Dense: N*N*8 = {dense:,} bytes = {dense/2**30:.6f} GiB\n"
    text += f"Sparse (specified value+column-index count): N*K*(8+4) = {sparse:,} bytes = {sparse/2**20:.6f} MiB\n"
    text += f"Kernel representation: {a.shape[0]}*{a.shape[1]}*8 = {kernel_bytes:,} bytes\n"
    text += "The requested sparse estimate excludes row pointers and other metadata.\n"
    text += "Kernel storage excludes image arrays and temporary convolution workspace.\n"
    print(text)
    (output / "D1_D3_measurements.txt").write_text(text)


def prior(x, output):
    g = lab3.prediction_weights(x)[None, None]
    prediction = F.conv2d(x[None, None], g, padding=1)[0, 0]
    error = x - prediction
    interior = error[1:-1, 1:-1]
    data = {"interior_shape": list(interior.shape),
            "std_population_correction_0": interior.std(correction=0).item(),
            "std_sample_correction_1": interior.std(correction=1).item()}
    # Report population SD; include both because the lab does not fix ddof.
    image_panel(error + 0.5, "Prediction error + 0.5 (display only)").save(
        output / "D4_prediction_error.png", dpi=(180, 180))
    save_json(output / "D4_prediction_stats.json", data)
    print(json.dumps(data, indent=2))


def noisy_data(x, a, sigma_w):
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(x.shape, dtype=torch.float64, generator=generator)
    return lab3.forward(x, a) + sigma_w * noise  # DO NOT CLIP


def experiment(x, a, sigma_w, label, output):
    y = noisy_data(x, a, sigma_w)
    reference = torch.sqrt((y - x).square().mean()).item()
    rows = [{"case": "input y", "sigma_x": "", "alpha": "", "rmse": reference,
             "seconds_50_updates": "", "first_below_0p002": "", "best_restored": ""}]
    restored = {}
    panels = [image_panel(y, "(a) Input y")]
    traces = {}
    # Warm up outside the timed runs.
    lab3.gradient_descent(y, a, sigma_w, 0.05, 1)
    for i, sigma_x in enumerate((0.01, 0.05, 0.25)):
        alpha = 1.0 / (1.0 / sigma_w**2 + 2.0 / sigma_x**2)
        print(f"{label}: sigma_x={sigma_x}, 50 updates; please wait...", flush=True)
        begin = time.perf_counter()
        estimate, costs, changes = lab3._gradient_descent_trace(y, a, sigma_w, sigma_x, 50)
        seconds = time.perf_counter() - begin
        changes = np.asarray(changes)
        costs = np.asarray(costs)
        tolerance = 1e-10 * max(abs(costs[0]), 1.0)
        if np.any(np.diff(costs) > tolerance):
            raise AssertionError("Cost increased beyond floating-point tolerance at the prescribed alpha.")
        crossings = np.flatnonzero(changes < 0.002)
        crossing = int(crossings[0] + 1) if len(crossings) else None
        rmse = torch.sqrt((estimate - x).square().mean()).item()
        rows.append({"case": "restored", "sigma_x": sigma_x, "alpha": alpha,
                     "rmse": rmse, "seconds_50_updates": seconds,
                     "first_below_0p002": crossing, "best_restored": ""})
        restored[str(sigma_x)] = estimate
        traces[str(sigma_x)] = {"costs": costs.tolist(), "nrmse": changes.tolist()}
        panels.append(image_panel(estimate, f"({chr(98+i)}) Restored: sigma_x = {sigma_x}"))
        print(f"  RMSE={rmse:.8f}; time={seconds:.3f}s; first NRMSE<0.002: {crossing}", flush=True)
    best = min(rows[1:], key=lambda row: row["rmse"])
    best["best_restored"] = "YES"
    with (output / f"{label}_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(output / f"{label}_results.json", {"seed": 0, "sigma_w": sigma_w,
              "iterations": 50, "best_sigma_x": best["sigma_x"], "rows": rows,
              "timing_scope": "50 GD updates plus cost and NRMSE logging; excludes file I/O and plotting"})
    save_json(output / f"{label}_traces.json", traces)
    save_panels(panels, output / f"{label}_images.png")
    good = traces["0.05"]
    save_panels([chart_panel(good["costs"], "(a) MAP cost; sigma_x = 0.05", "c(x)", start=0),
                 chart_panel(good["nrmse"], "(b) Relative image change; sigma_x = 0.05",
                             "NRMSE (ratio)", start=1, log=True, threshold=0.002)],
                output / f"{label}_convergence.png")
    # Keep raw tensors for reproducibility; never compute RMSE from PNGs.
    torch.save({"x": x, "y": y, "restored": restored}, output / f"{label}_tensors.pt")
    print(f"Best MEASURED sigma_x: {best['sigma_x']}; input RMSE={reference:.8f}")


def unstable(x, output):
    identity = torch.ones((1, 1), dtype=torch.float64)
    sigma_w = sigma_x = 0.05
    y = noisy_data(x, identity, sigma_w)
    alpha = 1.0 / (1.0 / sigma_w**2 + 2.0 / sigma_x**2)
    _, values, _ = lab3._gradient_descent_trace(y, identity, sigma_w, sigma_x, 50, alpha=4*alpha)
    chart_panel(values, "Denoising: alpha = 4 x prescribed alpha", "MAP cost (log scale)",
                log=True).save(output / "D10_large_step.png", dpi=(180, 180))
    data = {"sigma_w": sigma_w, "sigma_x": sigma_x, "alpha_regular": alpha,
            "alpha_test": 4*alpha, "initial_cost": values[0], "final_cost": values[-1],
            "final_over_initial": values[-1]/values[0], "cost_history": values}
    save_json(output / "D10_large_step.json", data)
    print(f"4x-alpha run: cost {values[0]:.6g} -> {values[-1]:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("checks", "operators", "prior", "denoise", "deconvolve", "unstable", "all"), required=True)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads; default 2 suits a small VM")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    root = Path(__file__).resolve().parent
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    image_path = root / "kodim23.pgm"
    kernel_path = root / "levin09_kernels" / "levin09_kernel1.txt"
    for path in (image_path, kernel_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}\nDownload the course files into {root} first.")
    x = lab3.load_pgm(image_path)
    a = lab3.load_kernel(kernel_path)
    if tuple(x.shape) != (512, 768) or tuple(a.shape) != (19, 19):
        raise SystemExit("Unexpected data dimensions: use the instructor's PGM and kernel 1 unchanged.")
    stamp = fingerprint(root)
    save_json(output / "environment.json", {"python": platform.python_version(),
              "pytorch": torch.__version__, "device": "cpu", "dtype": "float64",
              "threads": args.threads, "seed_per_experiment": 0, "fingerprint": stamp})
    if args.stage in ("checks", "all"):
        checks(x, a, output, stamp)
    else:
        saved = output / "checks.json"
        if not saved.is_file():
            raise SystemExit("First run: python run_lab3.py --stage checks")
        previous = json.loads(saved.read_text())
        if previous.get("status") != "PASS" or previous.get("fingerprint") != stamp:
            raise SystemExit("Code/data changed since verification. Rerun --stage checks.")
    if args.stage in ("operators", "all"):
        operators(x, a, output)
    if args.stage in ("prior", "all"):
        prior(x, output)
    if args.stage in ("denoise", "all"):
        experiment(x, torch.ones((1, 1), dtype=torch.float64), 0.05, "D8_denoising", output)
    if args.stage in ("deconvolve", "all"):
        experiment(x, a, 0.02, "D9_deconvolution", output)
    if args.stage in ("unstable", "all"):
        unstable(x, output)
    print(f"Done. Outputs: {output}")


if __name__ == "__main__":
    main()
