# CLAUDE.md

Python library (`core`) for learning and control: dynamics, controllers, trajectory optimisation, Gaussian processes. It holds the
code of "Learning to Control an Unstable System with One Minute of Data" (IROS 2021, arXiv 2103.04548).

## Versions (important)
- `bc162da` (HEAD): announced by its author as broken (refactoring to batched PyTorch).
- `fb6f792` (2022-03): robotic dynamics accept batches only, so `InvertedPendulum.step/simulate` fail with one state.
- `47a7cb2` (2021-12, from `c4dec05` on): `torch.solve(H, D)` became `lstsq(H, D)`; the arguments should be swapped, so the
  acceleration of the robotic systems is D/H instead of H/D.
- `6b53f1e` (2021-09): last version with a correct pendulum. The demo uses it.

## Architecture (6b53f1e)
- `core/learning/gaussian_process.py`: kernels (RBF, periodic, sum, product, affine) with `ddx1`, `ddx2`, `d2dx1x2`; `GaussianProcess.ddx`
  gives the derivative GP; `ScaledGaussianProcess` works in units scaled to [-1, 1].
- `core/systems/affine_gp_system.py`: discrete A, B, C from the GP (eq. 13) and continuous ones by matrix logarithm (eq. 6).
- `core/trajopt/`: sequential convex MPC problem (cvxpy); `GPTrajectoryOptimizer` uses A, B, C of the GP.
- `core/controllers/mpc_controller.py`: warm start by shifting (Algorithm 1). `core/systems/segway_3d_system.py`: 7-state segway.
- `core/learning/keras`, `learning-dynamics.ipynb`: neural networks, not used here.

## Docker
- `docker build -t osrr/learning-and-control__core:demo .` (needs the full git history: the versions come from `git archive`).
- `docker run --rm --init --network none -v "$PWD/out:/out" osrr/learning-and-control__core:demo`: complete demo
  (`docker/demo/gp_mpc_replication.py`; stages `jac ident swing segway`; `SEEDS`, `PROCS`, `OUT_DIR`). The out folder must be writable by uid 1001.
- `docker/demo/run_upstream_tests.sh`: upstream tests at the four versions. Gurobi (commercial) is replaced by OSQP
  (`docker/demo/gurobi_to_osqp.py`); without it these tests cannot run.
- The complete demo takes about 27 min and ends with `RESULT: FAIL` (exit code 1): of the eight checks only D fails, because the
  segway GP (180 noise-free points) is badly conditioned and its Jacobian misses the strict 1e-8 limit (difference 4e-3).
