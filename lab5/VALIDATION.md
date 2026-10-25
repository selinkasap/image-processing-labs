# Validation record

These checks were run by ChatGPT while preparing the package. They are not
measurements from the student's VM and are not pre-filled student results.

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, two CPU threads.

Completed:
- Small-array FFT forward/adjoint and normal-equation checks.
- QGGMRF prior/gradient comparison against the unchanged Lab 4 code.
- Five denoising updates compared with Lab 4 using an identity forward operator.
- Constant-image behavior, ADMM identity case, and checkpoint/resume equivalence.
- Full 512x768 D1 FFT comparison and data-prox figures.
- Full 100-outer/20-inner QGGMRF central run.
- Full 50-update direct Lab 4 baseline on exactly the same data.
- D3 images and numerical comparison generated and inspected.

Selected measured differences:
- Full-image FFT vs. Lab 3 maximum difference: 1.221245327088e-15.
- Five denoising updates vs. Lab 4 maximum difference: 2.775557561563e-17.
- Final QGGMRF ADMM residual: 2.655245901506e-09.
- RMS difference from the 50-step direct reference: 7.692977390338e-04.

Not executed here:
- The two additional full-image QGGMRF sweep points.
- Pretrained DRUNet loading/inference and its ADMM/PG experiments.

DeepInverse was not installed in the execution environment and a package-install
attempt failed because network name resolution was unavailable. The wrapper
follows the documented grayscale DRUNet API, but that is not an execution test.
Run `--stage drunet-check` on the VM before the neural-network experiments.

No measured output images, network weights, or reconstruction tensors are
included in the setup ZIP. Your commands generate fresh results on your machine.
