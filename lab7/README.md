# Lab 7: Stochastic Sampling

This package implements the six required sampling functions and runs the lab in separate stages. It creates the images and numerical records you need for D1–D8. Write D9 after examining your own results.

Assignment: https://cabouman.github.io/grad_labs/labs-60141/lab7/index.html

## 1. Put the files in your Ubuntu project

Download `Lab7_Code.zip` using the browser **inside Ubuntu** so it is in Ubuntu's `Downloads` folder. Open a terminal and run:

```bash
conda activate labs
mkdir -p ~/image-processing-labs/lab7
cd ~/image-processing-labs/lab7
unzip ~/Downloads/Lab7_Code.zip
```

If the browser added a suffix to the ZIP filename, use that filename in the last command. Keep the extracted files directly in `lab7`, without another enclosing folder.

The important files are:

| File | Purpose |
|---|---|
| `lab7.py` | Required functions and supporting numerical helpers; this is the `.py` file to submit. |
| `run_lab7.py` | Experiment driver; run this to generate figures and numerical results. |
| `check_lab7.py` | Independent numerical checks for the implementation. |
| `requirements.txt` | Python packages used by the implementation, driver, and previous Lab 3 code. |

## 2. Check the environment and download the image

Your existing `labs` environment may already have every dependency. Check first:

```bash
python -c "import torch, numpy, matplotlib, PIL; print('PyTorch:', torch.__version__)"
```

If NumPy, Matplotlib, or Pillow is missing, install the small supporting packages:

```bash
python -m pip install numpy matplotlib pillow
```

Only if **PyTorch is missing**, install its CPU build:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Download the official image. The ZIP does not contain this data file:

```bash
mkdir -p data
wget -nc -P data https://cabouman.github.io/grad_labs/labs/resources/kodim23.pgm
```

The driver uses the centered 256×256 crop and records its coordinates in `outputs/posterior_summary.json`. It scales the 8-bit image by 255 and adds Gaussian noise without clipping.

Check that your earlier implementation is available:

```bash
ls ../lab3/lab3.py
```

The posterior experiment calls **your existing Lab 3 `gradient_descent` function** with the identity forward model. It checks that result against an independent linear solve. If your file is somewhere else, give its location to the posterior stage using `--lab3-file`, for example:

```bash
python run_lab7.py --stage posterior --lab3-file /full/path/to/lab3.py
```

Do not run that example until you reach the posterior stage below, and replace the example path with the real one.

## 3. Run the checks

```bash
python check_lab7.py
```

The script checks the function interfaces, boundary weights, independent energy calculations, four-color updates, posterior moments, and MAP equations. Every check should print `PASS`; address any exception before running the experiments.

All stages default to `--seed 0 --threads 1` and CPU float64. One CPU thread avoids unnecessary thread overhead for these small stencil operations. You do not need a GPU.

Use the same base seed across stages. Settings are recorded in `outputs/run_metadata.json`. The posterior driver also records its separate streams: base seed for noise and the mean/standard-deviation chain, base seed + 1 for the individual sample, and base seed + 2/+3 for the two burn-in comparisons. With the default base seed these are 0, 1, 2, and 3.

## 4. GMRF prior samples — D1

```bash
python run_lab7.py --stage gmrf
```

Open `outputs/D1_gmrf_samples.png`. The three panels use independently scaled grayscale ranges, printed below them. Exact ranges and raw sample means are in `outputs/gmrf_summary.json`.

The driver subtracts each sample's mean **only from its display copy**. It preserves the raw chain in `outputs/gmrf_samples.pt`. Separate scaling means the panels can look similarly contrasted even when their numerical ranges differ; use those ranges in your explanation.

## 5. Brightness drift — D2

```bash
python run_lab7.py --stage drift
```

Open `outputs/D2_brightness_drift.png`. The left plot uses the raw image mean; the right uses the spatial standard deviation after subtracting that mean. `outputs/drift_trace.json` contains the traces.

The difference-only prior does not constrain overall brightness. Do not subtract the mean from the chain at each sweep: doing so would remove the very behavior this experiment measures. Describe what your finite trace shows; a short flat segment alone does not prove all spatial scales have equilibrated.

## 6. QGGMRF proposal widths — D3 and D4

```bash
python run_lab7.py --stage qggmrf
```

Inspect these outputs together:

- `D3_qggmrf_samples.png`: samples and their acceptance fractions, averaged over all 300 sweeps.
- `D4_energy.png`: the three energy traces.
- `diagnostic_qggmrf_movement.png`: acceptance and accepted squared movement.
- `qggmrf_summary.json`: exact acceptance, movement, and energy summaries.

The driver prints a **provisional** suggested proposal width based on average squared movement during the last 100 sweeps. This helps you make a choice; it does not establish that the chain has mixed. Check the images and energy traces as well.

Sampling energy does **not** need to decrease. The zero image has the minimum prior energy, and a sampler must leave it to explore a distribution. Likewise, a very high acceptance fraction is not sufficient evidence of good exploration: accepted steps may be tiny. There is no universally required acceptance fraction for this experiment, and 0.234 is not a guaranteed target for these coordinate updates.

## 7. Compare the two priors — D5

After the `gmrf` and `qggmrf` stages, run:

```bash
python run_lab7.py --stage compare
```

This creates `outputs/D5_prior_comparison.png` using the provisional movement-based choice. Its choice and display range are recorded in `outputs/comparison_summary.json`.

Once you have chosen a width from your results, make the choice explicit. Run **one** of these commands:

```bash
python run_lab7.py --stage compare --proposal 0.002
python run_lab7.py --stage compare --proposal 0.02
python run_lab7.py --stage compare --proposal 0.2
```

The command regenerates D5 from the saved samples; it does not repeat all the sampling. Both images use `sigma_x = 0.05`, have their means removed for display, and share one grayscale range. Relate your observations to the QGGMRF's weaker penalty for large neighbor differences.

## 8. Posterior sampling and the Lab 3 MAP estimate — D6 and D7

```bash
python run_lab7.py --stage posterior
```

Inspect:

- `outputs/D6_denoising.png`: clean crop, noisy image, a single posterior draw, posterior mean, and the Lab 3 MAP reconstruction.
- `outputs/D7_posterior_std.png`: estimated pixelwise posterior standard deviation, with its display range.
- `outputs/posterior_summary.json`: the RMSE values, display range, crop coordinates, seeds, and MAP cross-check.

The five D6 panels share display range `[0,1]`. Their underlying tensors remain unclipped, and RMSE uses those tensors. The individual posterior sample comes from its own chain after burn-in; it is not the posterior mean with artificial noise added.

Two useful checks on your interpretation:

1. This posterior is Gaussian, so its **exact mean and MAP are the same image**. The mean estimated from 400 retained samples will differ slightly because of Monte Carlo error. Do not expect a fundamentally different reconstruction method to appear in the posterior mean panel.
2. Its covariance depends on the noise level, prior, and boundary geometry, rather than the observed image intensities. Missing neighbors make image boundaries less constrained. Do not automatically describe the uncertainty map as highlighting photograph edges or textures; compare the outer boundary with the interior, and allow for sampling noise in the estimated map.

## 9. Check burn-in — D8

```bash
python run_lab7.py --stage burnin
```

This reuses the exact noisy image saved by the posterior stage and runs two chains with different initial images and independent random streams.

Open `outputs/D8_burnin.png` and `outputs/diagnostic_posterior_traces.png`. The main figure shows complete traces and an early-sweep view on log energy axes. The diagnostic figure includes a later linear-scale view and mean-brightness traces. Exact values are in `burnin_traces.json`; later-window summaries are in `burnin_summary.json`.

Look for the energies entering the same fluctuation range. Independent chains should not become numerically identical. Record approximately when their behavior becomes comparable and use that evidence to assess 100 burn-in sweeps. Agreement of one scalar diagnostic is useful evidence, not proof that every aspect of a chain has converged.

## 10. Write the explanations — D9

Use your own D6–D8 figures and numbers. These are reasoning checks, not finished answers with invented observations:

- A MAP estimate maximizes density; a posterior draw represents variability around the center of the distribution. Compare their actual roughness and RMSE. If your measured RMSE ordering differs from the wording of a question, report your measured ordering honestly.
- The conditional mean minimizes posterior expected squared error. An average of retained draws estimates that mean. A single draw also contains posterior variation; the finite average still has Monte Carlo error.
- Gibbs proposes directly from the full conditional. In the **full Hastings–Metropolis ratio**, target and reverse/forward proposal factors cancel, giving acceptance 1. The plain energy-only Metropolis rule applies to the symmetric random-walk proposal; it cannot alone justify this cancellation for an arbitrary Gibbs proposal.
- A two-color checkerboard would update diagonal neighbors such as `(0,0)` and `(1,1)` together. Their conditionals depend on one another, so treating those updates as independent produces incorrect joint statistics, including spatial covariances.
- For an uncertainty application, name a concrete decision—for example, requesting another measurement where a scientifically important quantity is poorly determined. Explain what the uncertainty information adds to the reconstructed image.

## Output map and submission

| Deliverable | Main output |
|---|---|
| D1 | `D1_gmrf_samples.png`, ranges in `gmrf_summary.json` |
| D2 | `D2_brightness_drift.png` |
| D3 | `D3_qggmrf_samples.png`, rates in `qggmrf_summary.json` |
| D4 | `D4_energy.png` |
| D5 | `D5_prior_comparison.png` |
| D6 | `D6_denoising.png`, RMSE in `posterior_summary.json` |
| D7 | `D7_posterior_std.png` |
| D8 | `D8_burnin.png` |
| D9 | Your written answers based on those results |

Every output above is under `outputs/`. Include the requested short explanations with the figures; the driver does not write them for you.

Submit **the final report PDF and `lab7.py` as two separate files**, following the assignment. This ZIP is a convenient way to download and unpack the implementation, not the submission format. Do not paste source code into the report. Commit the runner and checks alongside the main implementation in your GitHub repository so the experiments are reproducible.

For example, from the repository root:

```bash
cd ~/image-processing-labs
git status
git add lab7/lab7.py lab7/run_lab7.py lab7/check_lab7.py lab7/README.md lab7/requirements.txt
git diff --cached --stat
git commit -m "Add Lab 7 stochastic sampling implementation and experiments"
git push
```

Add your completed report and supporting figures separately if you keep reports in the repository. Include your name, repository link, and recorded seeds in the report.

### Optional: run everything in order

After the checks pass, the image exists, and your Lab 3 file is available:

```bash
cd ~/image-processing-labs/lab7
python run_lab7.py --stage all
```

This runs every stage with the default base seed 0 and one CPU thread. Its D5 proposal choice is provisional unless you specify `--proposal`. Inspect D3–D4 and regenerate D5 with an explicit width when you have made your choice. Re-running a stage replaces that stage's generated outputs.

### AI assistance

ChatGPT prepared this implementation and guide. The independent checks help verify the code, and the actual experiments must be run and interpreted using the resulting images and numbers. Describe that assistance honestly wherever your course requires disclosure; do not claim another model was used or that AI-generated code was written without assistance.
