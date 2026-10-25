# AI-use record for D2

The user's actual request was:

> Here is my new lab. Walk me through step by step:

followed by the instructor's Lab 5 URL. The existing conversation also supplied
Lab 3/Lab 4 code, the Ubuntu/conda setup, and the repository location.

ChatGPT read the linked assignment and wrote `lab5.py`, `run_lab5.py`, and
`check_lab5.py`. The expanded specification in `ai_specification.txt` was written
by ChatGPT during this response; it is not a prompt previously authored or sent
by the student. It may be used as a later review prompt, but record that use only
after it actually happens.

Implementation decisions:

- Four undirected neighbor directions implement the same prior as Lab 4's
  half-sum over eight directions. The numerical tests compare both forms.
- A helper accepts a separate anchor and initialization. This is necessary
  because the public `denoise_qggmrf` signature has no warm-start argument.
  `pnp_qggmrf_map` uses the helper with the previous denoiser output.
- The generic ADMM algorithm never evaluates a prior or claims a DRUNet MAP cost.
- DRUNet is loaded lazily, in float32, using the official DeepInverse interface.
  It receives a float32 noise-level tensor and returns float64 to the algorithm.
- The driver exposes the same update generators used by the prescribed public
  functions, so adding progress/checkpoints does not create a second algorithm.

The initial numerical checks passed; no failed algorithmic check was observed
in this build. Do not invent an earlier implementation bug. The environment could
not install DeepInverse because external package access failed, so pretrained
DRUNet integration was not executed here. The supplied `drunet-check` stage is
for the student's installed environment.

Source discrepancy identified: Task 10b/D4 vary sigma_p with sigma_n fixed, while
the final summary says the RMSEs should be the same. The code follows Task 10b.
This is a conflict in the assignment wording, not a correction to experimental
results.
