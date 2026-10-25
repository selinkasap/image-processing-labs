# Lab 5 report checklist

Include name, GitHub repository link, seed 0, and the crop coordinates. Keep the
report ordered D1 through D9, marking D7/D8 as optional when included.

## D1

Insert the three-image data-prox comparison and the full-image FFT difference
from checks.txt. Use D1_measurements.csv to distinguish fitting y more closely
from getting closer to the clean truth. Explain the effect of sigma_p briefly.

## D2

Quote your real request/specification and disclose AI assistance. Describe any
corrections that actually occurred. See AI_NOTES.md; do not fabricate a detailed
prompt history from the assistant-written review specification.

## D3

Insert both full reconstructions and their matching crops. State the crop bounds,
RMSE against truth for each, RMS difference between the outputs, and direct MAP
iteration count. The target cost is the same when sigma_n=sigma_p, but the
finite outputs may differ. Use the measured comparison rather than assuming it
must be zero. A separate refined direct run is a diagnostic, not an undisclosed
replacement for the 50-update reference.

## D4

Insert all three crops and RMSEs. Keep sigma_n=0.05 fixed. The prior multipliers
at sigma_p=0.025,0.05,0.10 are 4,1,0.25. Follow Task 10b rather than the
contradictory final-checklist sentence claiming that these should be the same.

## D5

Insert the full noisy input, DRUNet-PnP, and direct MAP images. The crop panel also
includes the clean truth. Report all three RMSEs and plot ||x-v||/||x|| on a log
axis. Describe your actual visual and numerical comparison. This is an agent
agreement residual, not RMSE against the truth and not a known DRUNet MAP cost.

## D6

Insert the three DRUNet-sweep crops and RMSEs; sigma_n stays 0.03. Describe which
setting appears smoother/noisier using your own images.

## Optional D7-D8

D7: include the unstable PG relative-change curve and the stated data-step bound
sigma_p <= sqrt(2)*sigma_w. Record actual behavior, even if normalized change
levels off while the image norm grows. The network's nonexpansiveness is an
assumption, not a verified property.

D8: compare rescaled PG with ADMM using the same crop. Include RMSEs and a plot
whose legend clearly distinguishes PG iterate change from ADMM agent residual.

## D9 — five short answers, grounded in the runs

1. Identify the shared penalty, matching prior, and warm start in D3; distinguish
   those settings from the replacement of the proximal denoiser in Module 4.
2. Discuss the likely effect of a less accurate inner solve. Mark it as an
   expectation unless you actually ran a 10-inner-step comparison. Do not invent
   experimental evidence for an unrun configuration.
3. Use D6 to explain the roles of sigma_p and sigma_n. DRUNet has no sigma_x
   parameter in this setup.
4. Trace a denoiser that replaces every pixel by the input mean. At equilibrium
   x=v must be constant. For this normalized circular blur, the constant solves
   least squares over constant images and is the mean of y. Convergence alone
   therefore need not mean that image details have been reconstructed.
5. Propose one additional agent and state what additional information it uses.
   Label this as your proposed extension, not an experiment already performed.
   An example is a known intensity-range constraint, whose proximal map is the
   projection onto that interval; this constraint was NOT used in the supplied
   unconstrained reconstructions.

Submit the final PDF and the plain lab5.py separately. Keep supporting scripts
and helper dependencies in the lab5 folder of your repository.
