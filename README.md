# Feyer: Faster Physics — Improved

Team **Silly Entropy**'s second attempt at the Feyer **"Faster Physics"** case (START Hack Munich 2026):
make [Differometor](https://github.com/artificial-scientist-lab/Differometor)'s complete first run
(imports, build, compile, forward, sensitivity, gradient) as fast as possible **without changing the physics**.

The scored number is the **complete first run including imports** (the winning entry, ALT CONTROL
ELITE, was measured at 0.098 s that way with its own JAX-free harness).

| Complete first run, imports included | Time |
|---|---:|
| Feyer baseline (Xeon 8468, 1 core) | 44.2 s |
| Our first submission (judged, Xeon) | 3.51 s |
| Winner, judged (Xeon 8468, 1 core) | 0.098 s |
| Now, official `benchmark.py` (Apple M4) | 0.57 s |
| Now, NumPy harness `benchmark_fast.py` (Apple M4) | 0.083 s |
| Winner's harness on the same Apple M4 (its C kernel is x86-64 Linux only, so it falls back to SciPy there) | ~0.098 s |

Head to head on one Linux x86-64 core (same architecture as the judges' machine), first runs of
fresh processes, alternating, medians of 10, both harnesses `PASS`:

| Phase | Winner (`benchmark_native.py`) | Ours (`benchmark_fast.py`) |
|---|---:|---:|
| Imports | 46 ms | 46 ms |
| Build | 9 ms | 17.5 ms |
| Forward | 28 ms | 32 ms |
| Gradient | 7 ms | 6 ms |
| **Complete first run** | **94 ms** | **102 ms** (111 ms earlier on 28 Nov, 146 ms before that) |

On the Apple M4 (runs of `tools/run_benchmarks.sh`): imports 42 ms, build 15 ms, forward 19 ms,
gradient 6 ms, complete first run 83 ms.

All runs print `PASS`: all 101 frequencies, all 193 variables, float64, max |Δ ln sensitivity| 5.4e-6
(limit 1e-5), gradient checked against finite differences. Machines differ, so compare with the
baseline as orders of magnitude.

**Presentation:** [presentation/Faster-Physics-EN.pdf](presentation/Faster-Physics-EN.pdf) (29 slides) ·
[HTML version](presentation/Faster-Physics-EN.html) (open in a browser) ·
[speaker notes](presentation/speaker-notes-EN.md)

---

## Test it yourself (for teammates)

### 1. Get the code

If the repository is private, ask Yuechen to add you under **Settings → Collaborators** first.

```bash
git clone https://github.com/YuechenWang331/START_Hack_Munich_2026_Feyer_Improved.git
cd START_Hack_Munich_2026_Feyer_Improved
```

### 2. Install (macOS / Linux / WSL2, Python 3.11 or newer)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .          # also compiles the C kernel (differometor/_lu_kernel.c)
python -c "import differometor.static_lu as S; print('C kernel:', S._kernel is not None)"
```

`C kernel: False` is fine (for example on Windows without a C compiler): the same algorithm then
runs in NumPy, with the same results, just slower.

### 3. Run everything with one command

```bash
bash tools/run_benchmarks.sh
```

It pulls the latest code, reinstalls, and writes everything to **`bench-results.txt`**:

| Section in `bench-results.txt` | What it runs |
|---|---|
| `grid run 1/2` | Feyer's official `benchmark.py` on the public grid (imports and compiles JAX) |
| `fast harness ... run 1/2/3` | `benchmark_fast.py`: same engine, inputs and checks, no JAX |
| `fast harness aLIGO` | the same on the aLIGO setup |
| `fast routes vs entry-wise route` | `tools/check_paths.py`: new vs old code route on 8 setups |
| `aligo` | Feyer's official `benchmark_aligo.py` |

### 4. What to look for

- Every section says **`PASS`**, with `max log error` below `1e-5`.
- `check_paths` ends with `worst relative difference: … PASS` (expect around 1e-13).
- Use the **second** run's times: the first run of a fresh checkout also writes Python caches.
- When you share numbers, say which machine they come from.

### Single runs

```bash
python benchmark_fast.py                    # NumPy harness, public grid
python benchmark_fast.py --setup aligo      # NumPy harness, aLIGO
python benchmark.py --repeats 3             # official harness (needs JAX; add --cpus 1 on Linux)
python benchmark_aligo.py --repeats 3       # official harness, aLIGO
python tools/check_paths.py                 # new vs old engine route, 8 setups
```

---

## What we changed

| # | Phase | Change | Baseline → now |
|---|---|---|---|
| 1 | Compile | The whole evaluation runs in NumPy + C behind one `pure_callback` with a hand-written `custom_vjp`; light XLA settings for the tiny remaining programs | 22.92 s → 0 s (NumPy harness), 87 ms (official harness) |
| 2 | Forward | Sparse LU with one symbolic analysis per build (minimum-degree order, fill, elimination program); the numeric LU for all 101 frequencies runs in one C loop | 13.29 s → 18 ms |
| 3 | Gradient | Hand-written adjoint that reuses the forward LU factors; λ = α·conj(w) when it holds; component derivatives recorded with dual numbers during the forward pass | 4.34 s → 10 ms |
| 4 | Build | No JAX or SciPy in the build, symbolic analysis in C (27 → 1.4 ms), no `np.unique` (it loads `numpy.ma`) | 1.05 s → 30 ms |
| 5 | Forward + gradient | Direct slot gather: a source table built once maps component outputs straight to matrix slots, instead of building and copying a 4.3 MB table per pass | sandbox: 82 → 70 ms per first run |
| 6 | Forward + gradient | Slot values are written straight into the LU storage; derivative partials are read in place by the C kernel; only the matrix slots the gradient reads get a cotangent, in one fused product | Linux: forward 32 → 28.5 ms, gradient 13 → 10.9 ms |
| 7 | Gradient | The second adjoint solve (noise) is done in the forward pass, whose result it only needs; the gradient just scales it | Linux: gradient 10.9 → 6.0 ms (forward +3 ms) |
| 8 | Forward | Component inputs that are the same at every frequency are passed once and broadcast, so their part of the formulas is evaluated once (bitwise identical) | component evaluation 6.1 → 5.5 ms (warm) |

The physics is untouched: same component laws, same linear system (I − S)·a = b, same noise model, float64.

### Where things live

| File | What it does |
|---|---|
| `differometor/engine.py` | forward pass and hand-written adjoint in NumPy; `_SignalGather` (change 5) |
| `differometor/static_lu.py` | static-pattern sparse LU: symbolic analysis, factor, triangular solves |
| `differometor/_lu_kernel.c` | C kernel: `analyze`, `factor`, `trisolve`, `pair_products` |
| `differometor/host_components.py` | component laws with dual numbers and the derivative tape |
| `differometor/plan.py` | JAX-free build of the plan |
| `differometor/simulate.py`, `detectors.py` | JAX wrappers (`pure_callback` + `custom_vjp`) for the official harness |
| `benchmark_fast.py` | NumPy-only harness with the same phases and checks as `benchmark.py` |
| `tools/` | `run_benchmarks.sh`, `check_paths.py`, `check_variants.py`, profiling helpers |
| `presentation/` | the English deck (PDF, HTML) and speaker notes |

## Ideas taken from the winning entry

After the event we compared our code with [ALT CONTROL ELITE's repository](https://github.com/mpb700/start-hack-munich-2026-feyer)
and adopted three of its ideas in our own code: keeping the starting signal and noise matrices as
non-zero positions instead of dense arrays, doing the sideband expansion of the build on Python
lists, and the start-up measures in `benchmark_fast.py` (no garbage collection during imports, no
NumPy docstring modules, `numpy.linalg` loaded on use; `--plain` turns them off). Later we also
moved the noise part of the adjoint into the forward pass, as their reverse pass does (change 7).

## Lessons from the first attempt

Our first submission ([repository](https://github.com/YuechenWang331/START_Hack_Munich_2026_Feyer_Faster_Physics))
took 3.51 s on the judges' Xeon: about 0.5 s setup, 2.2 s compilation and 0.8 s calculation. The leading
entries showed no compilation at all. Glue code left in JAX still had to be traced and compiled, the
backward pass refactorised every matrix, and component derivatives were rebuilt as Python objects.

## Open questions

- The remaining gap to the winner on Linux (~8 ms) is mostly the build: about 5 ms of planning
  (ordering, slot tables) that the winner does inside its C kernel, plus many small NumPy calls.
- Tried without gain: a Markowitz pivot order (more fill: 4,718 vs 4,621 entries), solving two
  right-hand sides in one pass, glibc malloc tunables.
- Timings on a single Xeon-like core, for a fair comparison with the leaderboard.

## Background

The challenge brief is in [CHALLENGE.md](CHALLENGE.md); the upstream simulator README is in
[README.upstream.md](README.upstream.md). This repository started from the unmodified official challenge
repository ([feyerlabs/start-hack-munich-2026](https://github.com/feyerlabs/start-hack-munich-2026)).

## License

The simulator is MIT-licensed upstream; see [LICENSE](LICENSE).
