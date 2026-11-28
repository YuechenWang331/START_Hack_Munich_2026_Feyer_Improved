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

Official, unchanged `benchmark.py` (Apple M4, second run of a fresh process, no `--cpus` on macOS):

| Phase (public grid) | Previous submission | Now |
|---|---:|---:|
| Imports (mostly `import jax`) | — | ~0.35 s |
| Build (incl. the benchmark's own `jnp.asarray` calls) | — | 0.10 s |
| Trace/lower + compile, all three stages | — | 0.09 s |
| Forward | — | 0.021 s |
| Gradient | — | 0.029 s |
| **Complete first-run total** | 1.31 s (same machine, earlier JAX version) | **0.60 s** |

aLIGO: 0.51 s first run, 6 ms warm. Both setups print `PASS`. The NumPy-only harness
`benchmark_fast.py` (same workload and checks, no JAX) takes ~0.19 s on the same machine.

What makes it fast:

- **`differometor/engine.py`**: the whole evaluation and its hand-written adjoint in NumPy. LU
  factors are shared by the forward and reverse passes; noise power comes from the detector
  weights (no covariance solve); component derivatives are formed only for parameters whose
  gradient is needed, and frequency-independent components are evaluated once.
- **`differometor/static_lu.py`**: one symbolic analysis per build (pure-Python minimum degree, fill
  pattern, elimination program), numeric LU vectorised over all frequencies in slot-major storage,
  level-scheduled triangular solves (~55–60 levels instead of 751 rows). No SciPy import.
- **`differometor/_lu_kernel.c`** (optional, built by `pip install -e .`): the LU and the four
  triangular solves in C, one pivot sequence for all frequencies, frequency loop innermost.
- **`differometor/detectors.py`**: the readout detectors are single host callbacks with
  hand-written VJPs, so the sensitivity and gradient programs stay tiny.
- **`differometor/__init__.py`** lowers XLA's backend optimisation level for these tiny programs
  (opt out with `DIFFEROMETOR_KEEP_XLA_FLAGS=1`).
- **`differometor/plan.py`**: builds the plan with NumPy only; JAX is imported lazily everywhere,
  so `benchmark_fast.py` never loads it.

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
