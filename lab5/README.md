# Lab 5 — Plug-and-Play reconstruction

Use your existing Ubuntu VM and `labs` conda environment. Work in
`~/image-processing-labs/lab5`, not in Windows PowerShell. The scripts do not
modify your previous lab folders.

## Setup

Download `Lab5_Code.zip` using a browser inside Ubuntu, then run:

```bash
conda activate labs
mkdir -p ~/image-processing-labs/lab5
unzip -n ~/Downloads/Lab5_Code.zip -d ~/image-processing-labs/lab5
cd ~/image-processing-labs/lab5
python -c "import torch, numpy, matplotlib; from PIL import Image; print('Packages OK')"
python -m py_compile lab5.py run_lab5.py check_lab5.py
```

The ZIP includes the same image and kernel used in your previous package, the
unchanged `lab3.py` and `lab4.py`, the new `lab5.py`, a driver, and checks. Keep
these files together. `lab5.py` has no import-time experiment or model download.
The driver uses Lab 4 only for the direct MAP comparison.

## Required computational stages

Run one command at a time:

```bash
python run_lab5.py --stage checks
python run_lab5.py --stage d1
python run_lab5.py --stage map
python run_lab5.py --stage qggmrf
python run_lab5.py --stage qggmrf-sweep
```

These do not require DeepInverse. Before the neural-network stages:

```bash
python -m pip install deepinv
python -c "import deepinv; print('DeepInverse imports successfully')"
python run_lab5.py --stage drunet-check
python run_lab5.py --stage drunet
python run_lab5.py --stage drunet-sweep
python run_lab5.py --stage figures
```

The first neural-network call downloads pretrained grayscale DRUNet weights.
It does not train a network. The 64x64 `drunet-check` verifies model loading,
input layout, output shape, dtype, and finite values; its timing is NOT a
full-image reconstruction estimate.

Do not reinstall PyTorch solely because DeepInverse is new. If installation or
import fails, keep the exact error and the output of
`python -c "import torch; print(torch.__version__)"` for diagnosis.

## Experiment settings

All reconstruction images use the original 512x768 grid, circular Levin kernel 1,
noise std 0.02, and one saved noisy observation with seed 0. Crop coordinates are
rows `[160:288]` and columns `[384:512]`, zero-based with upper endpoints excluded.
The crop affects display only, not reconstruction or RMSE.

- `map`: the unchanged Lab 4 surrogate steepest-descent algorithm, 50 updates,
  sigma_x=0.020, p=2, q=1.2, T=1, omega=1. This is the old R2 protocol, explicitly
  used here as a finite-iteration reference.
- `qggmrf`: 100 outer ADMM steps; 20 inner surrogate steps at each call to H;
  sigma_p=sigma_n=0.05; sigma_x=0.020, p=2, q=1.2, T=1.
- `qggmrf-sweep`: sigma_p=0.025,0.05,0.10 with sigma_n FIXED at 0.05. Reuses the
  already completed central case.
- `drunet`: 50 ADMM steps; sigma_p=0.05, sigma_n=0.03.
- `drunet-sweep`: sigma_p=0.025,0.05,0.10 with sigma_n FIXED at 0.03. Reuses the
  central case.

The QGGMRF code evaluates four undirected neighbor directions rather than eight
directed directions. Each valid pair is counted once, giving the same Lab 4
objective. Its analytic gradient and surrogate steps were checked against your
Lab 4 autograd implementation. There are no pixel loops. Inner solves reuse the
PREVIOUS denoiser output as their initialization; the new anchor stays x+u.

Real image arithmetic is float64; FFT arrays are complex128. Only the DRUNet
forward pass is float32, with its result converted back to float64. Noise is
not clipped, and neither are reconstructed iterates or values used for RMSE.
Images are clipped to [0,1] only for display.

## Progress and restart

The driver prints progress at outer iteration 1, every 10 iterations, and at the
end. `100 outer / 20 inner` means 2,000 inner denoising updates per QGGMRF run;
you execute the command once. Inner denoising uses A=I, not the large blur.
Reported elapsed time is cumulative for the invocation, not time per iteration.
No runtime estimate from another computer is a guarantee for your VM.

A checkpoint is saved every 10 outer iterations. After an interruption, rerun the
same command with the same settings. Finished runs are reused; interrupted runs
resume at the last checkpoint with x, v, u, warm start, and histories intact.
Time in the saved record is accumulated execution time, excluding the pause.

To use a different seed, edited computation code, or device, use a new output
folder, e.g. `--out outputs_new`, and begin with `--stage checks` there. The driver
rejects old results when their fingerprints do not match. Changing plot crop
coordinates does not rerun reconstruction.

The default is CPU with two PyTorch threads. `--device cuda` is supported only
when CUDA actually exists in the environment; it is not necessary for this lab.

## D3 and the direct MAP comparison

PnP and direct optimization target the same objective at sigma_p=sigma_n, but
50 direct steps and a finite number of inner PnP steps are not exact minimizers.
`D3_comparison.json` reports the measured RMS difference; do not claim exact
agreement just because the objective is the same.

For a convergence diagnostic, retain the original 50-step reference and compute
an additional direct run, explicitly labelled as 200 steps:

```bash
python run_lab5.py --stage map --map-iters 200
python run_lab5.py --stage figures --map-iters 200
```

This is an additional numerical comparison, not a new requirement on the lab
page. It leaves `runs/map_50.pt` intact. Figures use the baseline selected by
`--map-iters`; state the count in the report. To restore the 50-step figures:

```bash
python run_lab5.py --stage figures --map-iters 50
```

## Optional D7 and D8

Only after the required work, run:

```bash
python run_lab5.py --stage optional
```

This uses the specified PnP-PG settings: (sigma_p,sigma_n)=(0.05,0.03) and
(0.025,0.015), 50 iterations each. No clipping hides instability. The image norm
is saved as an additional diagnostic: normalized iterate change need not itself
increase without bound even when the iterates diverge. A nonfinite neural-network
output raises an error rather than producing a misleading finished result.

The source's nonexpansiveness argument is an assumption for the stability
analysis, not a verified global property of pretrained DRUNet. Compare your
observed histories. D8 overlays two DIFFERENT diagnostics: PG relative iterate
change and ADMM agent disagreement; label them accordingly.

## Source discrepancy

Task 10b and the D4 box keep sigma_n=0.05 fixed while varying sigma_p. Thus the
prior multiplier is 4, 1, or 0.25. The final checklist's statement that the RMSEs
should be the same conflicts with that task. This package follows Task 10b and
the D4 box; keep real measured values rather than forcing matching results.

## Output map

- D1: `D1_data_prox.png`, `D1_measurements.csv`, `checks.txt` (full-image FFT check).
- D2: your actual AI interaction; see `AI_NOTES.md` and `ai_specification.txt`.
- D3: `D3_full_images.png`, `D3_crops.png`, `D3_comparison.json`.
- D4: `D4_sweep_crops.png`, `D4_results.csv`.
- D5: `D5_full_images.png`, `D5_crops.png`, `D5_results.csv`, `D5_convergence.png`.
- D6: `D6_sweep_crops.png`, `D6_results.csv`.
- D7 optional: `D7_pg_change.png`; `D7_image_norm.png` is an extra diagnostic.
- D8 optional: `D8_full_images.png`, `D8_crops.png`, `D8_results.json`,
  `D8_convergence.png`.
- D9: five written answers; see `REPORT_CHECKLIST.md`.

Files are generated as their prerequisite runs become available. `--stage figures`
never starts an optimizer and does not regenerate D1. All saved run histories and
reconstructions are in `outputs/runs/`. No measured output from the code-generation
environment is bundled as your work.

## Submission

Submit the report as one PDF and `lab5.py` separately, following the lab page.
The setup ZIP is not a submission ZIP. Keep the prior helper modules in the
GitHub repository as dependencies and push the new `lab5` folder.

Sources:
https://cabouman.github.io/grad_labs/labs-60141/lab5/index.html
https://deepinv.org/api/stubs/deepinv.models.DRUNet.html
https://deepinv.org/
