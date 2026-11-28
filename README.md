# Feyer: Faster Physics — Improved

A second attempt at the Feyer **"Faster Physics"** case (START Hack Munich 2026):
make [Differometor](https://github.com/artificial-scientist-lab/Differometor) as fast as possible
for a **complete first-run evaluation** without changing the physics.

This repository starts from the unmodified official challenge repository
([feyerlabs/start-hack-munich-2026](https://github.com/feyerlabs/start-hack-munich-2026)).
The challenge brief is kept in [CHALLENGE.md](CHALLENGE.md); the upstream simulator README is in
[README.upstream.md](README.upstream.md).

## Lessons from the first attempt

Our first submission ([START_Hack_Munich_2026_Feyer_Faster_Physics](https://github.com/YuechenWang331/START_Hack_Munich_2026_Feyer_Faster_Physics))
measured 1.5 s on an Apple M4 with our own fused benchmark, but **3.5 s on the judges' machine**
(Xeon Platinum 8468, one logical CPU, official staged `benchmark.py`, different optical setup):

| Phase | Judged time |
|---|---:|
| Setup (imports, build) | ~0.5 s |
| Compilation (3 separate jit stages) | ~2.2 s |
| Calculation | ~0.8 s |

The top submissions had essentially **zero compilation**. Takeaways:

1. Only the **official, unmodified `benchmark.py --cpus 1`** counts. Our fused benchmark hid the cost
   of compiling forward, sensitivity and gradient separately.
2. Glue code left in JAX (`vmap`, scatters, `segment_sum`, `lax.switch`, the custom-VJP graph)
   still costs seconds of tracing and XLA compilation on a single Xeon core.
3. The backward pass re-factorised every sparse LU, doubling the expensive work.
4. Per-call `_Dual` objects for component derivatives were slow in Python.

## Status (work in progress)

Implemented so far:

- **`differometor/engine.py`**: the whole evaluation (carrier, signal, noise) and its exact reverse
  pass in NumPy. The adjoint is written by hand and reuses the forward pass's LU factors; the
  noise power uses the detector weights, so no covariance solve is needed. No SciPy import.
- **`differometor/static_lu.py`**: sparse LU with a fixed pattern for all frequencies. The signal
  matrices share one pattern (751 × 751, 2,597 non-zeros, unit diagonal), so the ordering
  (pure-Python minimum degree) and fill are computed once per build, the numeric
  factorisation runs vectorised over all 101 frequencies, and triangular solves are
  level-scheduled (about 55–60 levels instead of 751 rows).
- **`differometor/simulate.py`**: `simulate` is a `jax.custom_vjp` around one `pure_callback`
  (forward) and one for the backward pass. `run_build_step` returns only a `PlanHandle` (no
  array leaves) plus the optimized parameters, so `jit` has almost nothing to trace.
  The previous implementation is kept in `differometor/legacy_simulate.py`.

Engine checks without JIT (`tools/check_engine.py`, the same checks as the benchmarks):

| Setup | Max log-sensitivity error | Gradient spot check | Build + forward + backward (1 CPU, no JAX) |
|---|---:|---|---:|
| Public grid (193 variables) | 5.37e-6 (limit 1e-5) | `mb11.tuning` passes | ~0.17 s |
| aLIGO (29 variables) | 3.8e-11 (limit 1e-6) | `sq1.db` passes | ~0.02 s |

A full finite-difference sweep over all 193 grid variables agrees wherever the finite difference
itself converges. **Still to do: run the official `benchmark.py --cpus 1` and
`benchmark_aligo.py --cpus 1` with JAX 0.9.0** (not yet possible in our development sandbox).

## Plan

Each step must keep `PASS` on both `benchmark.py` and `benchmark_aligo.py` (the final setup differs
from the public one, so nothing may be specialised to the public fixture).

1. **Baseline**: measure the official code and the first attempt with the official harness.
2. **One operator for `simulate`**: the whole carrier / signal / noise computation runs in NumPy/SciPy
   inside a single `jax.pure_callback`, wrapped in `jax.custom_vjp`. JAX sees two custom calls
   (forward and backward), so lowering and compilation take milliseconds.
3. **Reuse LU factors**: the forward pass returns a small token; the backward pass uses it to
   reuse the same evaluation's sparse LU factors (A x = b, Aᴴ w = c, and the adjoint Aᵀ solves).
   Factors are freed after use and recomputed on every evaluation — nothing is cached across calls.
4. **Analytic adjoint gradients**: build a sparse parameter → matrix-entry Jacobian once at build
   time; the gradient becomes vectorised multiply-adds instead of dual numbers.
5. **NumPy-only build and lazy imports**: no `jax.numpy` during setup; SciPy submodules load on use.
6. *(Stretch)* **Shared symbolic factorisation** across all 101 frequencies (identical sparsity),
   with the numeric elimination vectorised over the frequency axis.

## Correctness requirements (unchanged)

- Full setup, all 101 frequencies, all 193 design variables, double precision.
- Positive sensitivities with `abs(log(sensitivity) - log(reference)) <= 1e-5` at every frequency.
- Carrier, signal, noise, sensitivity, powers, loss and gradient finite; gradient not identically zero.
- Gradient passes the finite-difference sanity check.

## Reproduce

Python 3.12 on Linux/WSL2:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip install -e .
python benchmark.py --cpus 1 --repeats 3 --output benchmark-check.json
python benchmark_aligo.py --cpus 1 --repeats 3 --output benchmark-aligo-check.json
```

## License

The simulator is MIT-licensed upstream; see [LICENSE](LICENSE).
