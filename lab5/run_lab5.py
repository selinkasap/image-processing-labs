"""Run Lab 5 in stages. Computations are checkpointed; plots reuse saved arrays."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import lab3
import lab4
import lab5
from check_lab5 import run_checks

ROOT = Path(__file__).resolve().parent


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_tensor(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def read_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def rmse(x, truth):
    return torch.mean((x.cpu() - truth.cpu()).square()).sqrt().item()


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def base_config(args):
    return {"seed": args.seed, "sigma_w": 0.02,
            "image_sha256": checksum(ROOT / "kodim23.pgm"),
            "kernel_sha256": checksum(ROOT / "levin09_kernels/levin09_kernel1.txt"),
            "lab3_sha256": checksum(ROOT / "lab3.py"),
            "lab4_sha256": checksum(ROOT / "lab4.py"),
            "lab5_sha256": checksum(ROOT / "lab5.py"),
            "torch": str(torch.__version__)}


def load_data(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(exist_ok=True)
    config = base_config(args)
    path = out / "data.pt"
    if path.exists():
        data = read_tensor(path)
        if data["config"] != config:
            raise RuntimeError("Data/code changed. Use a separate --out directory; do not mix runs.")
    else:
        clean = lab3.load_pgm(ROOT / "kodim23.pgm")
        kernel = lab3.load_kernel(ROOT / "levin09_kernels/levin09_kernel1.txt")
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        noise = 0.02 * torch.randn(clean.shape, dtype=torch.float64, generator=generator)
        measured = lab3.forward(clean, kernel) + noise
        data = {"config": config, "clean": clean, "y": measured, "a": kernel}
        save_tensor(path, data)
    device = torch.device(args.device)
    clean, y, a = (data[name].to(device) for name in ("clean", "y", "a"))
    return out, config, clean, y, a, lab5.kernel_dft(a, y.shape)


def progress(label, iteration, total, started, value, value_name="residual"):
    if iteration == 1 or iteration % 10 == 0 or iteration == total:
        print(f"{label}: {iteration:3d}/{total}, {value_name}={value:.6e}, "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)


def run_map(args, out, config, y, a):
    name = f"map_{args.map_iters}"
    settings = dict(config, kind="direct_lab4", iterations=args.map_iters,
                    sigma_x=0.020, p=2.0, q=1.2, T=1.0, omega=1.0,
                    device=args.device, threads=args.threads)
    path = out / "runs" / f"{name}.pt"
    checkpoint = out / "runs" / f"{name}.checkpoint.pt"
    if path.exists():
        saved = read_tensor(path)
        if saved["settings"] != settings:
            raise RuntimeError(f"Different configuration in {path}. Use a new --out directory.")
        print(f"Reusing completed {name}.", flush=True)
        return saved
    if checkpoint.exists():
        saved = read_tensor(checkpoint)
        if saved["settings"] != settings:
            raise RuntimeError("MAP checkpoint settings differ; choose another --out directory.")
        x = saved["x"].to(y)
        costs, first, previous = saved["costs"], saved["iteration"], saved["seconds"]
        print(f"Resuming {name} after {first} updates.", flush=True)
    else:
        x = y.clone()
        costs = [lab4.true_cost(x, y, a, 0.02, 0.020, 2.0, 1.2, 1.0).item()]
        first, previous = 0, 0.0
    synchronize(y.device)
    started = time.perf_counter()
    for k in range(first, args.map_iters):
        gradient = lab4.true_gradient(x, y, a, 0.02, 0.020, 2.0, 1.2, 1.0)
        step = lab4.optimal_step_size(x, gradient, a, 0.02, 0.020, 2.0, 1.2, 1.0)
        with torch.no_grad():
            x = x - step * gradient
            cost = lab4.true_cost(x, y, a, 0.02, 0.020, 2.0, 1.2, 1.0).item()
        if not math.isfinite(cost):
            raise FloatingPointError("Nonfinite direct MAP cost.")
        if cost > costs[-1] + 1e-9 * max(1.0, abs(costs[-1])):
            raise RuntimeError("Direct MAP cost increased beyond round-off.")
        costs.append(cost)
        progress(name, k+1, args.map_iters, started, cost, "cost")
        if (k+1) % 10 == 0 or k+1 == args.map_iters:
            synchronize(y.device)
            saved = {"settings": settings, "iteration": k+1, "x": x.cpu(),
                     "costs": costs, "seconds": previous + time.perf_counter()-started}
            save_tensor(checkpoint, saved)
    synchronize(y.device)
    saved = {"settings": settings, "iteration": args.map_iters, "x": x.cpu(),
             "costs": costs, "seconds": previous + time.perf_counter()-started}
    save_tensor(path, saved)
    checkpoint.unlink(missing_ok=True)
    return saved


def pnp_name(kind, sigma_p):
    return f"{kind}_sp{sigma_p:g}"


def run_pnp(args, out, config, y, ah, kind, sp, sn):
    name = pnp_name(kind, sp)
    is_qggmrf = kind == "qggmrf"
    is_pg = kind == "pg"
    n = 100 if is_qggmrf else 50
    settings = dict(config, kind=kind, sigma_p=sp, sigma_n=sn, iterations=n,
                    device=args.device, threads=args.threads)
    if is_qggmrf:
        settings.update(sigma_x=0.020, p=2.0, q=1.2, T=1.0, inner_iters=20)
    else:
        settings["deepinv"] = version("deepinv")
    path = out / "runs" / f"{name}.pt"
    checkpoint = out / "runs" / f"{name}.checkpoint.pt"
    if path.exists():
        saved = read_tensor(path)
        if saved["settings"] != settings:
            raise RuntimeError(f"Different settings in {path}; use a new output directory.")
        print(f"Reusing completed {name}.", flush=True)
        return saved
    if checkpoint.exists():
        saved = read_tensor(checkpoint)
        if saved["settings"] != settings:
            raise RuntimeError(f"Different settings in {checkpoint}.")
        state = saved["state"]
        history, norms, previous = saved["history"], saved.get("image_norms", []), saved["seconds"]
        print(f"Resuming {name} after {state['iteration']} iterations.", flush=True)
    else:
        state, history, norms, previous = None, [], [], 0.0
    if not is_qggmrf:
        print("Preparing pretrained grayscale DRUNet (first use may download weights).", flush=True)
        lab5._drunet_model(str(y.device))
    denoiser = lambda z: lab5.denoise_dnn(z, sn)
    if is_qggmrf:
        iterator = lab5._admm_steps(y, ah, None, 0.02, sp, n,
                     warm_parameters=(sn, 0.020, 2.0, 1.2, 1.0, 20), state=state)
    elif is_pg:
        iterator = lab5._pg_steps(y, ah, denoiser, 0.02, sp, n, state=state)
    else:
        iterator = lab5._admm_steps(y, ah, denoiser, 0.02, sp, n, state=state)
    print(f"Starting {name}: {n} outer iterations" +
          (", 20 inner updates each." if is_qggmrf else "."), flush=True)
    synchronize(y.device)
    started = time.perf_counter()
    for state in iterator:
        history.append(state["residual"])
        norms.append(torch.linalg.vector_norm(state["x"]).item())
        progress(name, state["iteration"], n, started, state["residual"])
        if state["iteration"] % 10 == 0 or state["iteration"] == n:
            synchronize(y.device)
            cpu_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in state.items()}
            saved = {"settings": settings, "state": cpu_state,
                     "x": cpu_state["x"], "history": history, "image_norms": norms,
                     "seconds": previous + time.perf_counter()-started}
            save_tensor(checkpoint, saved)
    synchronize(y.device)
    saved["seconds"] = previous + time.perf_counter()-started
    save_tensor(path, saved)
    checkpoint.unlink(missing_ok=True)
    return saved


def image_panels(path, images, titles, crop=None):
    """Assemble separate gray-scale image panels with a shared [0,1] range."""
    if crop is not None:
        r, c = crop
        images = [x[r:r+128, c:c+128] for x in images]
        scale = 3
    else:
        scale = 1
    h, w = images[0].shape
    gap, top, bottom = 16, 75, 12
    canvas = Image.new("RGB", (len(images)*(w*scale+gap)+gap, h*scale+top+bottom), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22 if crop is None else 19)
    except OSError:
        font = ImageFont.load_default()
    for i, (x, title) in enumerate(zip(images, titles)):
        array = (x.detach().cpu().numpy().clip(0, 1)*255).round().astype(np.uint8)
        image = Image.fromarray(array).resize((w*scale, h*scale), Image.Resampling.NEAREST)
        left = gap + i*(w*scale+gap)
        canvas.paste(image, (left, top))
        draw.multiline_text((left+4, 10), title, fill="black", font=font, spacing=6)
    canvas.save(path)


def plot_histories(path, traces, ylabel, log=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for label, values in traces:
        vals = np.asarray(values, dtype=float)
        if log:
            vals = np.maximum(vals, np.finfo(float).tiny)
        ax.plot(np.arange(1, len(vals)+1), vals, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if len(traces) > 1:
        ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def csv_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate_figures(args, out, clean, y):
    """Generate available deliverables only; never start a reconstruction."""
    clean, y = clean.cpu(), y.cpu()
    crop = (args.crop_row, args.crop_col)
    if not (0 <= crop[0] <= clean.shape[0]-128 and 0 <= crop[1] <= clean.shape[1]-128):
        raise ValueError("The 128x128 crop is outside the image.")
    write_json(out / "crop_coordinates.json", {"indexing": "zero-based; upper bounds excluded",
        "rows": [crop[0], crop[0]+128], "columns": [crop[1], crop[1]+128]})
    def read(name):
        path = out / "runs" / f"{name}.pt"
        return read_tensor(path) if path.exists() else None
    baseline = read(f"map_{args.map_iters}")
    qg = read(pnp_name("qggmrf", 0.05))
    nn = read(pnp_name("drunet", 0.05))
    if baseline is not None and qg is not None:
        xs = [qg["x"], baseline["x"]]
        errors = [rmse(x, clean) for x in xs]
        titles = [f"QGGMRF-PnP\nRMSE {errors[0]:.7f}",
                  f"Direct Lab 4 ({args.map_iters} steps)\nRMSE {errors[1]:.7f}"]
        image_panels(out/"D3_full_images.png", xs, titles)
        image_panels(out/"D3_crops.png", xs, titles, crop)
        difference = rmse(xs[0], xs[1])
        write_json(out/"D3_comparison.json", {
            "seed": args.seed, "direct_map_iterations": args.map_iters,
            "qggmrf_outer_iterations": 100, "inner_iterations": 20,
            "qggmrf_pnp_rmse": errors[0], "direct_map_rmse": errors[1],
            "rms_difference": difference, "qggmrf_final_residual": qg["history"][-1],
            "note": "Finite iterative outputs need not coincide exactly; report the measured difference."})
        plot_histories(out/"D3_qggmrf_residual.png", [("QGGMRF-PnP", qg["history"])],
                       r"$\|x-v\|/\|x\|$")
        print(f"D3: RMS difference = {difference:.7g}; direct MAP uses {args.map_iters} updates.")
    for kind, deliverable, sn in [("qggmrf", "D4", 0.05), ("drunet", "D6", 0.03)]:
        runs = [read(pnp_name(kind, sp)) for sp in (0.025, 0.05, 0.10)]
        if all(r is not None for r in runs):
            rows = [{"sigma_p": sp, "sigma_n": sn, "ratio_sn2_sp2": (sn/sp)**2,
                     "rmse": rmse(r["x"], clean), "final_residual": r["history"][-1],
                     "seconds": r["seconds"]} for sp, r in zip((0.025,0.05,0.10), runs)]
            image_panels(out/f"{deliverable}_sweep_crops.png", [r["x"] for r in runs],
                         [f"sigma_p = {r['sigma_p']:g}\nRMSE {r['rmse']:.7f}" for r in rows], crop)
            csv_rows(out/f"{deliverable}_results.csv", rows)
            write_json(out/f"{deliverable}_results.json", rows)
    if baseline is not None and nn is not None:
        xs = [y, nn["x"], baseline["x"]]
        labels = ["Blurred noisy input", "DRUNet-PnP", f"Direct Lab 4 ({args.map_iters} steps)"]
        errors = [rmse(x, clean) for x in xs]
        titles = [f"{label}\nRMSE {error:.7f}" for label,error in zip(labels,errors)]
        image_panels(out/"D5_full_images.png", xs, titles)
        image_panels(out/"D5_crops.png", [clean]+xs, ["Ground truth"]+titles, crop)
        plot_histories(out/"D5_convergence.png", [("DRUNet-PnP",nn["history"])],
                       r"$\|x-v\|/\|x\|$")
        rows = [{"case": label, "rmse": error} for label,error in zip(labels,errors)]
        csv_rows(out/"D5_results.csv", rows)
    unstable = read(pnp_name("pg", 0.05))
    stable = read(pnp_name("pg", 0.025))
    if unstable is not None:
        plot_histories(out/"D7_pg_change.png", [("PnP-PG", unstable["history"])],
                       r"$\|x-x_{prev}\|/\|x\|$")
        plot_histories(out/"D7_image_norm.png", [("PnP-PG",unstable["image_norms"])], r"$\|x\|$")
    if stable is not None and nn is not None:
        xs = [stable["x"], nn["x"]]
        titles = [f"Rescaled PnP-PG\nRMSE {rmse(xs[0],clean):.7f}",
                  f"PnP-ADMM\nRMSE {rmse(xs[1],clean):.7f}"]
        image_panels(out/"D8_full_images.png", xs, titles)
        image_panels(out/"D8_crops.png", xs, titles, crop)
        plot_histories(out/"D8_convergence.png", [
            ("PnP-PG: relative iterate change", stable["history"]),
            ("PnP-ADMM: agent residual", nn["history"])], "Relative change / agent residual")
        write_json(out/"D8_results.json", {"pg_rmse": rmse(xs[0],clean),
                    "admm_rmse": rmse(xs[1],clean), "sigma_p_pg":0.025, "sigma_n_pg":0.015})
    print(f"Available figures saved in {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["checks", "d1", "map", "qggmrf",
        "qggmrf-sweep", "drunet-check", "drunet", "drunet-sweep", "figures", "optional", "all"])
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--map-iters", type=int, default=50,
                        help="Direct Lab 4 iterations. 50 reproduces the previous R2 protocol.")
    parser.add_argument("--crop-row", type=int, default=160)
    parser.add_argument("--crop-col", type=int, default=384)
    args = parser.parse_args()
    if args.threads < 1 or args.map_iters < 1:
        parser.error("Use positive --threads and --map-iters values.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable here. Use --device cpu.")
    torch.set_num_threads(args.threads)
    out, config, clean, y, a, ah = load_data(args)
    write_json(out/"environment.json", {"python": platform.python_version(),
        "torch": str(torch.__version__), "deepinv": version("deepinv"),
        "device": args.device, "threads": args.threads})
    if args.stage in ("checks","all"):
        checks = run_checks(a.cpu())
        generator = torch.Generator().manual_seed(1)
        random_image = torch.randn(clean.shape, dtype=torch.float64, generator=generator)
        ah_cpu = lab5.kernel_dft(a.cpu(), clean.shape)
        checks["D1_full_image_dft_max_abs"] = (lab3.forward(random_image,a.cpu()) -
            torch.fft.ifft2(torch.fft.fft2(random_image)*ah_cpu).real).abs().max().item()
        assert checks["D1_full_image_dft_max_abs"] < 1e-10
        write_json(out/"checks.json", dict(config=config, results=checks))
        (out/"checks.txt").write_text(json.dumps(checks,indent=2)+"\nALL CHECKS PASSED\n")
        print((out/"checks.txt").read_text(), flush=True)
        if args.stage == "checks":
            return
    if args.stage != "figures":
        check_path = out/"checks.json"
        if not check_path.exists() or json.loads(check_path.read_text())["config"] != config:
            raise RuntimeError("Run --stage checks with these settings before other stages.")
    if args.stage in ("d1","all"):
        xs = [y] + [lab5.prox_data(y,y,ah,0.02,sp) for sp in (0.01,1.0)]
        image_panels(out/"D1_data_prox.png", xs,
                     ["Blurred noisy input y", "F(y): sigma_p = 0.01", "F(y): sigma_p = 1.0"])
        rows = [{"case": label, "rmse": rmse(x,clean),
            "data_residual_norm": torch.linalg.vector_norm(
                torch.fft.ifft2(ah*torch.fft.fft2(x)).real-y).item()}
            for label,x in zip(("y","F_y_sp0.01","F_y_sp1"),xs)]
        csv_rows(out/"D1_measurements.csv",rows)
        write_json(out/"D1_measurements.json", rows)
        print("D1 image and measurements saved.", flush=True)
    if args.stage in ("map", "all"):
        run_map(args,out,config,y,a)
    if args.stage in ("qggmrf", "all"):
        run_pnp(args,out,config,y,ah,"qggmrf",0.05,0.05)
    if args.stage in ("qggmrf-sweep", "all"):
        for sp in (0.025,0.05,0.10):
            run_pnp(args,out,config,y,ah,"qggmrf",sp,0.05)
    if args.stage == "drunet-check":
        print("Loading DRUNet and checking one 64x64 input...",flush=True)
        # Load exactly once, then time a call; no training or generated example data.
        lab5._drunet_model(str(y.device))
        synchronize(y.device)
        started=time.perf_counter()
        test=lab5.denoise_dnn(y[:64,:64],0.03)
        synchronize(y.device)
        result={"shape": list(test.shape), "dtype": str(test.dtype),
                "finite": bool(torch.isfinite(test).all()),
                "seconds_one_64x64_call": time.perf_counter()-started,
                "deepinv":version("deepinv")}
        assert test.shape == (64,64) and test.dtype == torch.float64 and result["finite"]
        write_json(out/"drunet_check.json", result)
        print(json.dumps(result,indent=2),flush=True)
        return
    if args.stage in ("drunet", "all"):
        run_pnp(args,out,config,y,ah,"drunet",0.05,0.03)
    if args.stage in ("drunet-sweep", "all"):
        for sp in (0.025,0.05,0.10):
            run_pnp(args,out,config,y,ah,"drunet",sp,0.03)
    if args.stage == "optional":
        run_pnp(args,out,config,y,ah,"pg",0.05,0.03)
        run_pnp(args,out,config,y,ah,"pg",0.025,0.015)
    generate_figures(args,out,clean,y)


if __name__ == "__main__":
    main()
