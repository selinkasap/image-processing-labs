"""Run Lab 7 experiments in stages; numerical work uses PyTorch float64.

Examples:
    python run_lab7.py --stage gmrf
    python run_lab7.py --stage drift
    python run_lab7.py --stage qggmrf
    python run_lab7.py --stage compare --proposal 0.2
    python run_lab7.py --stage posterior
    python run_lab7.py --stage burnin

Plots use a noninteractive backend and are written to outputs/.
The posterior stage imports YOUR earlier lab3.py for the MAP estimate.
"""

import argparse
import importlib.util
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

import lab7


def save_json(path, values):
    """Write JSON with finite values and readable indentation."""
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def tensor_list(values):
    """Convert a 1-D float64 tensor to a JSON-compatible list."""
    return values.detach().cpu().tolist()


def load_saved(path, needed_stage):
    """Load only a tensor/primitive experiment dictionary from this runner."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. First run: python run_lab7.py --stage {needed_stage}"
        )
    return torch.load(path, map_location="cpu", weights_only=True)


def centered(image):
    """Remove brightness from a display COPY; never change the Markov chain."""
    return image - image.mean()


def show_image(ax, image, title, vmin, vmax):
    """Draw an image without changing its stored intensities."""
    artist = ax.imshow(image.detach().cpu().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    return artist


def save_figure(fig, path):
    """Write a legible PNG, then free its Matplotlib resources."""
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.name}", flush=True)


def progress(label, sweep, total, started):
    """Report sweep count and elapsed time periodically."""
    if sweep % 50 == 0 or sweep == total:
        print(f"  {label}: {sweep}/{total} sweeps, {time.perf_counter()-started:.1f} s", flush=True)


def record_stage(args, stage, extra=None):
    """Record reproducibility settings; a stage starts from the same base seed."""
    path = args.output / "run_metadata.json"
    metadata = json.loads(path.read_text()) if path.exists() else {}
    metadata[stage] = {
        "base_seed": args.seed,
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "dtype": "float64", "device": "cpu", "cpu_threads": args.threads,
        "image_shape": [256, 256],
        "color_order": [[0, 0], [0, 1], [1, 0], [1, 1]],
    }
    if extra:
        metadata[stage].update(extra)
    save_json(path, metadata)


def run_gmrf(args):
    """Generate D1; continue one RNG stream across three independent starts."""
    torch.manual_seed(args.seed)
    sigmas = [0.05, 0.01, 0.2]
    samples, ranges, raw_means = {}, {}, {}
    for sigma in sigmas:
        x = torch.zeros((256, 256), dtype=torch.float64)
        started = time.perf_counter()
        for sweep in range(1, 201):
            x = lab7.gibbs_sweep_gmrf(x, sigma)
            progress(f"GMRF sigma_x={sigma}", sweep, 200, started)
        key = str(sigma)
        samples[key] = x
        display = centered(x)
        ranges[key] = [float(display.min()), float(display.max())]
        raw_means[key] = float(x.mean())
    torch.save({"samples": samples, "seed": args.seed}, args.output / "gmrf_samples.pt")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, sigma in zip(axes, [0.01, 0.05, 0.2]):
        key = str(sigma)
        low, high = ranges[key]
        show_image(ax, centered(samples[key]), f"GMRF: sigma_x = {sigma}", low, high)
        ax.text(0.5, -0.06, f"Display [{low:.4f}, {high:.4f}]", ha="center", transform=ax.transAxes)
    fig.suptitle("D1: Prior samples after 200 sweeps (mean removed for display)")
    save_figure(fig, args.output / "D1_gmrf_samples.png")
    save_json(args.output / "gmrf_summary.json", {
        "seed": args.seed, "run_order_sigma_x": sigmas, "sweeps": 200,
        "display_transform": "raw sample minus its own mean; independent min/max grayscale",
        "display_ranges": ranges, "raw_sample_means": raw_means,
    })
    record_stage(args, "gmrf", {"sigma_x_run_order": sigmas, "sweeps": 200})


def run_drift(args):
    """Generate D2 using the raw, uncentered prior chain."""
    torch.manual_seed(args.seed)
    x = torch.zeros((256, 256), dtype=torch.float64)
    means, stds = [], []
    started = time.perf_counter()
    for sweep in range(1, 501):
        x = lab7.gibbs_sweep_gmrf(x, 0.05)
        means.append(float(x.mean()))
        stds.append(float(centered(x).std(correction=0)))
        progress("Prior brightness trace", sweep, 500, started)
    iterations = list(range(1, 501))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(iterations, means, linewidth=1.0)
    axes[0].set(xlabel="Sweep", ylabel="Mean pixel value", title="Raw chain: overall brightness")
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[1].plot(iterations, stds, linewidth=1.0)
    axes[1].set(xlabel="Sweep", ylabel="Spatial standard deviation", title="Standard deviation of x - mean(x)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("D2: GMRF prior, sigma_x = 0.05")
    save_figure(fig, args.output / "D2_brightness_drift.png")
    save_json(args.output / "drift_trace.json", {"seed": args.seed, "sigma_x": 0.05,
        "sweeps": iterations, "image_mean": means, "centered_spatial_std": stds,
        "chain_recentered": False})
    record_stage(args, "drift", {"sigma_x": 0.05, "sweeps": 500})


def run_qggmrf(args):
    """Generate D3-D4, keeping proposal acceptances and squared jumps."""
    torch.manual_seed(args.seed)
    results, summary = {}, {}
    widths = [0.002, 0.02, 0.2]
    for width in widths:
        x = torch.zeros((256, 256), dtype=torch.float64)
        energies, acceptances, jumps = [], [], []
        started = time.perf_counter()
        for sweep in range(1, 301):
            previous = x
            x, acceptance = lab7.metropolis_sweep_qggmrf(x, 0.05, 1.2, 2.0, 0.1, width)
            energies.append(float(lab7.qggmrf_energy(x, 0.05, 1.2, 2.0, 0.1)))
            acceptances.append(acceptance)
            jumps.append(float((x - previous).square().mean()))
            progress(f"QGGMRF proposal={width}", sweep, 300, started)
        energy = torch.tensor(energies, dtype=torch.float64)
        acceptance = torch.tensor(acceptances, dtype=torch.float64)
        jump = torch.tensor(jumps, dtype=torch.float64)
        key = str(width)
        results[key] = {"sample": x, "energy": energy, "acceptance": acceptance,
                        "mean_squared_jump": jump}
        summary[key] = {
            "acceptance_all_300": float(acceptance.mean()),
            "acceptance_last_100": float(acceptance[-100:].mean()),
            "mean_squared_jump_last_100": float(jump[-100:].mean()),
            "energy_last_100_mean": float(energy[-100:].mean()),
            "energy_last_100_std": float(energy[-100:].std(correction=0)),
            "energy_final": float(energy[-1]),
        }
        print(f"  width={width}: acceptance={summary[key]['acceptance_all_300']:.2%}, "
              f"last-100 mean squared jump={summary[key]['mean_squared_jump_last_100']:.6g}", flush=True)
    displays = [centered(results[str(width)]["sample"]) for width in widths]
    low = min(float(z.min()) for z in displays)
    high = max(float(z.max()) for z in displays)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
    for ax, width, display in zip(axes, widths, displays):
        rate = summary[str(width)]["acceptance_all_300"]
        show_image(ax, display, f"Proposal SD = {width}", low, high)
        ax.text(0.5, -0.06, f"Acceptance = {rate:.2%}", ha="center", transform=ax.transAxes)
    fig.suptitle(f"D3: QGGMRF after 300 sweeps; centered display [{low:.4f}, {high:.4f}]\n"
                 "Acceptance averaged over all 300 sweeps; same grayscale in each panel")
    save_figure(fig, args.output / "D3_qggmrf_samples.png")
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for width in widths:
        ax.plot(range(1, 301), tensor_list(results[str(width)]["energy"]),
                label=f"Proposal SD = {width}", linewidth=1.1)
    ax.set(xlabel="Sweep", ylabel="QGGMRF energy u(x)", title="D4: Energy traces")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, args.output / "D4_energy.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for width in widths:
        r = results[str(width)]
        axes[0].plot(range(1, 301), tensor_list(r["acceptance"]), label=str(width), linewidth=0.9)
        axes[1].plot(range(1, 301), tensor_list(r["mean_squared_jump"]), label=str(width), linewidth=0.9)
    axes[0].set(xlabel="Sweep", ylabel="Acceptance fraction", title="Acceptance alone is not a mixing score", ylim=(0, 1))
    axes[1].set(xlabel="Sweep", ylabel="Mean squared change per pixel", yscale="log", title="Accepted movement")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(title="Proposal SD")
    save_figure(fig, args.output / "diagnostic_qggmrf_movement.png")
    suggested = max(widths, key=lambda width: summary[str(width)]["mean_squared_jump_last_100"])
    torch.save({"runs": results, "seed": args.seed}, args.output / "qggmrf_samples.pt")
    save_json(args.output / "qggmrf_summary.json", {
        "seed": args.seed, "sigma_x": 0.05, "p": 1.2, "q": 2.0, "T": 0.1,
        "sweeps": 300, "proposal_run_order": widths, "results": summary,
        "display_range": [low, high],
        "suggested_width_by_last_100_squared_jump": suggested,
        "suggestion_note": "A movement diagnostic only. Inspect the energy traces and images before choosing.",
    })
    print(f"Suggested width from accepted movement: {suggested}. Check D4 before using it for D5.", flush=True)
    record_stage(args, "qggmrf", {"sweeps": 300, "proposal_run_order": widths})


def run_compare(args):
    """Generate D5 from existing terminal samples using a stated width."""
    gmrf = load_saved(args.output / "gmrf_samples.pt", "gmrf")
    qggmrf = load_saved(args.output / "qggmrf_samples.pt", "qggmrf")
    if gmrf["seed"] != args.seed or qggmrf["seed"] != args.seed:
        raise ValueError("Saved prior runs used a different seed. Rerun them with the intended --seed.")
    summary = json.loads((args.output / "qggmrf_summary.json").read_text())
    width = args.proposal
    selection = "explicit --proposal choice"
    if width is None:
        width = summary["suggested_width_by_last_100_squared_jump"]
        selection = "provisional: largest last-100 mean squared jump; inspect D4"
        print(f"Using provisional proposal SD {width}; override with --proposal after inspecting D4.", flush=True)
    images = [centered(gmrf["samples"]["0.05"]), centered(qggmrf["runs"][str(width)]["sample"])]
    low = min(float(x.min()) for x in images)
    high = max(float(x.max()) for x in images)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), layout="constrained")
    titles = ["GMRF: 200 sweeps", f"QGGMRF: 300 sweeps, proposal SD = {width}"]
    for ax, x, title in zip(axes, images, titles):
        show_image(ax, x, title, low, high)
    fig.suptitle(f"D5: Prior comparison, sigma_x = 0.05\nCentered samples; common display [{low:.4f}, {high:.4f}]")
    save_figure(fig, args.output / "D5_prior_comparison.png")
    save_json(args.output / "comparison_summary.json", {
        "selected_proposal": width, "selection_basis": selection,
        "sigma_x": 0.05, "display_range": [low, high], "display_transform": "subtract sample mean",
    })
    record_stage(args, "compare", {"selected_proposal": width, "selection_basis": selection})


def load_clean_crop(path):
    """Read an 8-bit PGM with Pillow and return a centered 256x256 crop."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download kodim23.pgm into data/ (see README.md).")
    with Image.open(path) as image:
        image = image.convert("L")
        width, height = image.size
        if height < 256 or width < 256:
            raise ValueError("kodim23 must be at least 256 pixels in each dimension.")
        top, left = (height - 256) // 2, (width - 256) // 2
        crop = image.crop((left, top, left + 256, top + 256))
        x = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8).clone()
        x = x.to(dtype=torch.float64).reshape(256, 256) / 255.0
    return x, {"top": top, "left": left, "height": 256, "width": 256, "indexing": "zero-based"}


def run_lab3_map(y, path):
    """Import the user's existing Lab 3 gradient descent and cross-check it."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing your earlier Lab 3 implementation: {path}\n"
            "Use --lab3-file /path/to/your/lab3.py. Do not substitute an empty file."
        )
    spec = importlib.util.spec_from_file_location("previous_lab3_for_lab7", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "gradient_descent"):
        raise AttributeError("Your lab3.py needs gradient_descent(y,a,sigma_w,sigma_x,num_iters,alpha=None).")
    identity = torch.ones((1, 1), dtype=torch.float64)
    estimate, history = module.gradient_descent(y, identity, 0.05, 0.05, 100)
    if estimate.dtype != torch.float64 or estimate.shape != y.shape:
        raise ValueError("Lab 3 returned an unexpected MAP image shape or dtype.")
    reference = lab7.posterior_map_cg(y, 0.05, 0.05)
    difference = float((estimate - reference).abs().max())
    if difference > 1e-6:
        raise ValueError(f"Lab 3 MAP differs from the independent linear solve by {difference:.3g}. Check the code.")
    return estimate, {"method": "Lab 3 gradient_descent, identity kernel, 100 iterations",
                      "lab3_file": str(path), "max_difference_from_cg": difference,
                      "initial_cost": float(history[0]), "final_cost": float(history[-1])}


def rmse(image, clean):
    """Return RMSE on the unmodified numerical tensors, without clipping."""
    return float((image - clean).square().mean().sqrt())


def run_posterior(args):
    """Generate D6-D7 and save data reused verbatim for D8."""
    clean, crop = load_clean_crop(args.image)
    torch.manual_seed(args.seed)
    y = clean + 0.05 * torch.randn_like(clean)
    print("Computing MAP with your Lab 3 code...", flush=True)
    map_estimate, map_info = run_lab3_map(y, args.lab3_file)
    print("Accumulating posterior mean/std: 100 burn-in + 400 kept sweeps...", flush=True)
    started = time.perf_counter()
    mean, std, energies = lab7.posterior_statistics(y, 0.05, 0.05, 100, 400)
    print(f"  Posterior statistics complete in {time.perf_counter()-started:.1f} s", flush=True)
    # A separate valid posterior draw; never initialize a sample at the Monte Carlo mean.
    torch.manual_seed(args.seed + 1)
    sample = y.clone()
    started = time.perf_counter()
    for sweep in range(1, 102):
        sample = lab7.gibbs_sweep_posterior(sample, y, 0.05, 0.05)
        progress("Independent single sample (100 burn-in + 1 kept)", sweep, 101, started)
    errors = {"noisy": rmse(y, clean), "single_sample": rmse(sample, clean),
              "posterior_mean": rmse(mean, clean), "map": rmse(map_estimate, clean),
              "posterior_mean_vs_map": rmse(mean, map_estimate)}
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.5), layout="constrained")
    items = [(clean, "Clean crop"), (y, "Noisy image"),
             (sample, f"Posterior sample\nRMSE = {errors['single_sample']:.6f}"),
             (mean, f"Posterior mean\nRMSE = {errors['posterior_mean']:.6f}"),
             (map_estimate, f"MAP (Lab 3)\nRMSE = {errors['map']:.6f}")]
    for ax, (im, title) in zip(axes, items):
        show_image(ax, im, title, 0.0, 1.0)
    fig.suptitle("D6: Denoising; common display [0,1]; RMSE computed before display clipping")
    save_figure(fig, args.output / "D6_denoising.png")
    low, high = float(std.min()), float(std.max())
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    artist = show_image(ax, std, "D7: Pixelwise posterior standard deviation", low, high)
    fig.colorbar(artist, ax=ax, label="Posterior standard deviation", shrink=0.85)
    fig.suptitle(f"100 burn-in + 400 kept sweeps; display [{low:.6f}, {high:.6f}]")
    save_figure(fig, args.output / "D7_posterior_std.png")
    boundary_mask = torch.zeros_like(std, dtype=torch.bool)
    boundary_mask[0, :] = boundary_mask[-1, :] = True
    boundary_mask[:, 0] = boundary_mask[:, -1] = True
    interior = std[16:-16, 16:-16]
    summary = {
        "noise_and_statistics_seed": args.seed, "single_sample_seed": args.seed + 1,
        "sigma_w": 0.05, "sigma_x": 0.05, "crop": crop,
        "burn_in": 100, "kept_sweeps": 400, "rmse": errors, "map_check": map_info,
        "std_display_range": [low, high], "mean_std_outer_boundary": float(std[boundary_mask].mean()),
        "mean_std_interior_excluding_16_pixels": float(interior.mean()),
        "pixel_values_clipped_before_metrics": False,
        "std_definition": "population standard deviation of retained samples, Welford accumulation",
    }
    save_json(args.output / "posterior_summary.json", summary)
    save_json(args.output / "posterior_energy.json", {"post_sweep_energy": energies})
    torch.save({"clean": clean, "noisy": y, "single_sample": sample, "posterior_mean": mean,
                "posterior_std": std, "map": map_estimate, "seed": args.seed},
               args.output / "posterior_samples.pt")
    print("RMSE (unclipped):", flush=True)
    for name, value in errors.items():
        print(f"  {name}: {value:.8f}", flush=True)
    record_stage(args, "posterior", {"crop": crop, "burn_in": 100, "keep": 400,
                                      "single_sample_seed": args.seed + 1})


def run_burnin(args):
    """Generate D8 with independent RNG streams and the same noisy image."""
    saved = load_saved(args.output / "posterior_samples.pt", "posterior")
    if saved["seed"] != args.seed:
        raise ValueError("Saved posterior data used another seed. Match --seed or rerun posterior.")
    y, estimate = saved["noisy"], saved["map"]
    traces = {}
    for name, start, offset in [("start_y", y.clone(), 2), ("start_zero", torch.zeros_like(y), 3)]:
        torch.manual_seed(args.seed + offset)
        x = start
        energy = [float(lab7.posterior_energy(x, y, 0.05, 0.05))]
        means = [float(x.mean())]
        started = time.perf_counter()
        for sweep in range(1, 501):
            x = lab7.gibbs_sweep_posterior(x, y, 0.05, 0.05)
            energy.append(float(lab7.posterior_energy(x, y, 0.05, 0.05)))
            means.append(float(x.mean()))
            progress(f"Posterior {name}", sweep, 500, started)
        traces[name] = {"seed": args.seed + offset, "energy": energy, "image_mean": means}
    expected_energy = float(lab7.posterior_energy(estimate, y, 0.05, 0.05)) + y.numel() / 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for name, label in [("start_y", "Start at y"), ("start_zero", "Start at zero")]:
        energy = traces[name]["energy"]
        axes[0].plot(range(501), energy, label=label, linewidth=0.8)
        axes[1].plot(range(1, 51), energy[1:51], label=label, linewidth=1.0)
    axes[0].set(xlabel="Sweep (0 = initial image)", ylabel="Posterior energy u(x)",
                yscale="log", title="Complete traces (log energy scale)")
    axes[1].set(xlabel="Sweep", ylabel="Posterior energy u(x)", yscale="log", title="First 50 sweeps (log energy scale)")
    for ax in axes:
        ax.axhline(expected_energy, color="black", linestyle="--", linewidth=0.8, label="Gaussian expected energy")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("D8: Same observations, different starts and independent random streams")
    save_figure(fig, args.output / "D8_burnin.png")
    # Additional linear-scale view exposes stochastic overlap after the transient.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name, label in [("start_y", "Start at y"), ("start_zero", "Start at zero")]:
        axes[0].plot(range(21, 501), traces[name]["energy"][21:], label=label, linewidth=0.6, alpha=0.8)
        axes[1].plot(range(501), traces[name]["image_mean"], label=label, linewidth=0.8)
    axes[0].axhline(expected_energy, color="black", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="Sweep", ylabel="Posterior energy u(x)", title="After sweep 20: linear energy scale")
    axes[1].axhline(float(y.mean()), color="black", linestyle="--", linewidth=0.8, label="Mean of y")
    axes[1].set(xlabel="Sweep", ylabel="Mean pixel value", title="Data anchors overall brightness")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    save_figure(fig, args.output / "diagnostic_posterior_traces.png")
    save_json(args.output / "burnin_traces.json", {"traces": traces, "expected_stationary_energy": expected_energy})
    summaries = {}
    for name, trace in traces.items():
        kept_energy = torch.tensor(trace["energy"][101:], dtype=torch.float64)
        summaries[name] = {"seed": trace["seed"], "mean_energy_sweeps_101_500": float(kept_energy.mean()),
                           "std_energy_sweeps_101_500": float(kept_energy.std(correction=0))}
    save_json(args.output / "burnin_summary.json", {"burn_in_under_review": 100, "runs": summaries,
        "expected_stationary_energy": expected_energy,
        "interpretation": "Compare stochastic overlap, not exact equality. Energy alone is not proof of all-scale mixing."})
    record_stage(args, "burnin", {"seeds": [args.seed + 2, args.seed + 3], "sweeps_per_start": 500})


def main():
    """Select one stage; --stage all runs the complete prescribed workload."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["gmrf", "drift", "qggmrf", "compare", "posterior", "burnin", "all"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--proposal", type=float, choices=[0.002, 0.02, 0.2], default=None,
                        help="D5 choice; omitted uses a clearly labeled provisional squared-jump diagnostic")
    parser.add_argument("--image", type=Path, default=root / "data" / "kodim23.pgm")
    parser.add_argument("--lab3-file", type=Path, default=root.parent / "lab3" / "lab3.py")
    parser.add_argument("--output", type=Path, default=root / "outputs")
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("--threads must be positive and --seed nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    stages = {"gmrf": run_gmrf, "drift": run_drift, "qggmrf": run_qggmrf, "compare": run_compare,
              "posterior": run_posterior, "burnin": run_burnin}
    requested = list(stages) if args.stage == "all" else [args.stage]
    started = time.perf_counter()
    with torch.inference_mode():
        for stage in requested:
            print(f"\n=== {stage} | base seed {args.seed} | CPU float64 ===", flush=True)
            stages[stage](args)
    print(f"\nFinished in {time.perf_counter()-started:.1f} s. Outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
