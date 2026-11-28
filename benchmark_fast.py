#!/usr/bin/env python3
"""
Time a complete optical setup evaluation and gradient with the NumPy engine (no JAX), then
validate it exactly like the official `benchmark.py` and plot every phase.

Same workload and checks as the official benchmark: all frequencies, all design variables,
double precision, carrier / signal / noise / sensitivity / powers / loss and the full gradient of
mean(log10(sensitivity / reference)); sensitivity reference tolerance, finiteness, non-zero
gradient, and the two-step central-difference spot check. The timed total covers imports, input
I/O, building, forward simulation, sensitivity and gradient. There is no compilation step.

    python benchmark_fast.py --cpus 1 --output benchmark-fast.json             # public grid
    python benchmark_fast.py --cpus 1 --setup aligo --output fast-aligo.json   # aLIGO
"""
from time import perf_counter

IMPORT_START = perf_counter()
import os
import sys


def _option(name, default=None):
    """Read `--name value` before importing anything else (argparse comes after timing)."""
    if name in sys.argv:
        index = sys.argv.index(name)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


# Pin the CPU affinity and thread limits before numerical libraries start, as benchmark.py does.
_cpus = _option("--cpus")
if _cpus is not None:
    if not hasattr(os, "sched_getaffinity"):
        sys.exit("--cpus requires Linux CPU affinity (Linux or WSL).")
    _allowed = sorted(os.sched_getaffinity(0))
    if not 1 <= int(_cpus) <= len(_allowed):
        sys.exit(f"--cpus must be between 1 and {len(_allowed)}.")
    os.sched_setaffinity(0, _allowed[:int(_cpus)])
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = str(_cpus or os.environ.get(_name) or 1) if _cpus else os.environ.get(_name, "")
    if not os.environ[_name]:
        del os.environ[_name]

# Start-up measures (idea from team ALT CONTROL ELITE's benchmark_native.py); `--plain` turns
# them off. Each removes work this run never uses; none moves work out of the timed region.
#   1. No garbage collection while modules are imported (they create no garbage worth a pass).
#   2. NumPy's docstring modules are not run: they only attach help texts.
#   3. numpy.linalg is loaded on first use: `import numpy` binds four of its functions
#      (matrix_power, eigvals, inv, lstsq) and calls none of them.
PLAIN = "--plain" in sys.argv
if not PLAIN:
    import gc
    import types

    gc.disable()
    for _doc_module in ("numpy._core._add_newdocs", "numpy._core._add_newdocs_scalars"):
        sys.modules[_doc_module] = types.ModuleType(_doc_module)

    class _LinalgOnUse(types.ModuleType):
        """Stands in for numpy.linalg while NumPy is imported; loads it when it is used."""

        def _load(self):
            import importlib

            if sys.modules.get("numpy.linalg") is self:
                del sys.modules["numpy.linalg"]
            return importlib.import_module("numpy.linalg")

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            if name in ("matrix_power", "eigvals", "inv", "lstsq"):
                def on_use(*args, _name=name, **kwargs):
                    return getattr(self._load(), _name)(*args, **kwargs)
                on_use.__name__ = name
                return on_use
            return getattr(self._load(), name)

    sys.modules["numpy.linalg"] = _LinalgOnUse("numpy.linalg")

import json
import numpy as np

if not PLAIN:
    if isinstance(sys.modules.get("numpy.linalg"), _LinalgOnUse):
        del sys.modules["numpy.linalg"]  # NumPy's own lazy attribute loads it from here on
from differometor import engine
from differometor.components import EPSILON_0C
from differometor.plan import build_plan
from differometor.setups import Setup, constrain_inter_grid_cell_spaces

if not PLAIN:
    gc.enable()
IMPORT_SECONDS = perf_counter() - IMPORT_START
PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]
FIXTURE_SHA256 = "ff4ba353a2a03cdce7f3e61bad729c2e00888d842c28ba9cf699f95afb87e138"
REFERENCE_SHA256 = "726f2cfe6986cb991fa48d5a28127b9330c3dc7e69d5bd193c8748acef03adc3"
ALIGO_REFERENCE_SHA256 = "e3419da07888d0260800be08ba873dc22518de0b103582740cc447e0014c5cb4"
COMPILE_KEYS = ("forward_lower", "forward_compile", "sensitivity_lower", "sensitivity_compile",
                "gradient_lower", "gradient_compile")


def readout(plan, outputs, ports, reference):
    """Official readout in NumPy: sensitivity, powers and mean(log10(sensitivity / reference))."""
    carrier, signal, noise = outputs
    n = carrier.shape[0]
    fields = carrier[ports]  # (P, CV)
    signals = np.conj(fields) * signal[ports] + fields * signal[n + ports]  # signal_detector
    detected = signals[0] if ports.shape[0] == 1 else signals[0] - signals[1]
    sensitivity = np.squeeze(noise / np.abs(detected))
    loss = np.mean(np.log10(sensitivity / reference))
    powers = 0.5 * EPSILON_0C * np.abs(carrier) ** 2  # power_detector
    return loss, sensitivity, powers, detected


def readout_cotangents(plan, outputs, ports, detected):
    """d loss / d (carrier, signal, noise) in JAX's cotangent convention (pairing Re(ct * dz))."""
    carrier, signal, noise = outputs
    n = carrier.shape[0]
    noise_rows = noise.reshape(-1, signal.shape[1])  # (D, F)
    count = noise_rows.size
    scale = 1.0 / (count * np.log(10.0))
    noise_bar = (scale / noise_rows).reshape(plan.noise_shape)
    detected_bar = -scale * noise_rows.shape[0] / detected  # summed over detectors
    carrier_bar = np.zeros_like(carrier)
    signal_bar = np.zeros_like(signal)
    signs = (1.0,) if ports.shape[0] == 1 else (1.0, -1.0)
    for port, sign in zip(ports.tolist(), signs):
        g = sign * detected_bar
        field = carrier[port]  # (CV,)
        signal_bar[port] += g * np.conj(field)
        signal_bar[n + port] += g * field
        carrier_bar[port] += np.sum(g * signal[n + port] + np.conj(g * signal[port]), axis=-1)
    return carrier_bar, signal_bar, noise_bar


def main():
    phases = [{"key": "imports", "label": "Python / library imports (NumPy engine, no JAX)",
               "category": "setup", "seconds": IMPORT_SECONDS}]

    def timed(key, label, category, function):
        start = perf_counter()
        result = function()
        seconds = perf_counter() - start
        phases.append({"key": key, "label": label, "category": category, "seconds": seconds})
        return result

    setup_name = _option("--setup", "grid")
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "examples", "data")
    is_aligo = setup_name == "aligo"

    timed("initialize", "Initialize (thread limits set; no backend)", "setup", lambda: None)

    def load_inputs():
        fixture_bytes = None
        if not is_aligo:
            with open(os.path.join(data_dir, "uifo_800_3000.json"), "rb") as handle:
                fixture_bytes = handle.read()
        name = "aligo_test_data.json" if is_aligo else "uifo_800_3000_test_data.json"
        with open(os.path.join(data_dir, name), "rb") as handle:
            reference_bytes = handle.read()
        return (fixture_bytes, reference_bytes,
                json.loads(fixture_bytes) if fixture_bytes else None, json.loads(reference_bytes))

    fixture_bytes, reference_bytes, fixture, reference = timed(
        "load", "Read and parse public inputs", "setup", load_inputs)

    def build_inputs():
        if is_aligo:
            from differometor.setups import aligo
            setup, _ = aligo(mode="space_modulation")
            data = setup.to_data()
            pairs = [list(pair) for pair in setup.parameters if pair[1] in PROPERTIES]
        else:
            data = fixture
            setup = Setup.from_data(fixture)
            pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)
        initial = []
        for pair in pairs:
            members = pair if isinstance(pair[0], list) else [pair]
            values = [data["nodes" if name in data["nodes"] else "edges"][name]["properties"][prop]
                      for name, prop in members]
            if any(value != values[0] for value in values):
                raise ValueError("Grouped length parameters must agree in the public fixture")
            initial.append(values[0])
        parameters = np.asarray(initial, dtype=np.float64)
        frequencies = np.asarray(reference["frequencies"], dtype=np.float64)
        expected = np.asarray(reference["sensitivities"], dtype=np.float64)
        plan, (ports, *_) = build_plan(setup, [("f", "frequency")], frequencies, pairs)
        return plan, np.asarray(ports), parameters, frequencies, expected, pairs

    plan, ports, parameters, frequencies, expected, pairs = timed(
        "build", "Build optical setup and prepare inputs", "setup", build_inputs)
    for key in COMPILE_KEYS:  # Nothing is traced or compiled in this harness.
        phases.append({"key": key, "label": key.replace("_", " ") + " (none: NumPy engine)",
                       "category": "compile", "seconds": 0.0})

    def forward():
        carrier, signal, noise, token = engine.forward(plan, parameters, keep=True)
        return (carrier, signal, noise), token

    outputs, token = timed("forward", "Forward simulation + adjoint state", "execute", forward)

    def sensitivity_step():
        loss, sensitivity, powers, detected = readout(plan, outputs, ports, expected)
        return loss, sensitivity, powers, readout_cotangents(plan, outputs, ports, detected)

    loss, sensitivity, powers, cotangents = timed(
        "sensitivity", "Sensitivity, powers and scalar loss", "execute", sensitivity_step)
    gradient = timed("gradient", "Reverse-mode gradient (adjoint)", "execute",
                     lambda: engine.backward(plan, token, *cotangents, parameters))
    host = timed("host_transfer", "Collect results (already on the host)", "output",
                 lambda: (tuple(np.asarray(x) for x in outputs), np.asarray(sensitivity),
                          np.asarray(powers), float(loss), np.asarray(gradient)))
    total = sum(phase["seconds"] for phase in phases)
    print(f"Complete first-run total (excluding validation): {total:.6f} s", flush=True)

    # ---- Everything below is outside the timed total. ----
    import argparse
    import hashlib
    import platform
    import statistics
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int)
    parser.add_argument("--setup", choices=("grid", "aligo"), default="grid")
    parser.add_argument("--plain", action="store_true", help="turn the start-up measures off")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", default="benchmark-fast.json")
    parser.add_argument("--plot")
    parser.add_argument("--save-arrays")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Use at least three timed repetitions.")
    for phase in phases:
        print(f"{phase['label']}: {phase['seconds']:.6f} s")

    reference_sha256 = ALIGO_REFERENCE_SHA256 if is_aligo else REFERENCE_SHA256
    if hashlib.sha256(reference_bytes).hexdigest() != reference_sha256 or (
            fixture_bytes is not None and hashlib.sha256(fixture_bytes).hexdigest() != FIXTURE_SHA256):
        parser.error("Restore the unchanged public fixtures from the baseline commit.")

    repeat_samples = []
    for index in range(args.repeats):
        sample = {}
        start = perf_counter()
        outputs_r, token_r = forward()
        sample["forward"] = perf_counter() - start
        start = perf_counter()
        _, _, _, detected_r = readout(plan, outputs_r, ports, expected)
        cotangents_r = readout_cotangents(plan, outputs_r, ports, detected_r)
        sample["sensitivity"] = perf_counter() - start
        start = perf_counter()
        engine.backward(plan, token_r, *cotangents_r, parameters)
        sample["gradient"] = perf_counter() - start
        sample["host_transfer"] = 0.0
        repeat_samples.append(sample)
        print(f"Repeat {index + 1:02d}/{args.repeats}: {sum(sample.values()):.6f} s")

    print("Validating outputs, reference sensitivity and finite-difference gradient...", flush=True)
    tolerance = 1e-6 if is_aligo else 1e-5
    host_outputs, host_sensitivity, host_powers, host_loss, host_gradient = host
    for value in (*host_outputs, host_sensitivity, host_powers, np.asarray(host_loss), host_gradient):
        if not np.isfinite(value).all():
            raise ValueError("Non-finite physical output, sensitivity, loss or gradient")
    if host_sensitivity.shape != expected.shape or np.any(host_sensitivity <= 0):
        raise ValueError("Expected one positive sensitivity per frequency")
    log_error = np.abs(np.log(host_sensitivity) - np.log(expected))
    np.testing.assert_allclose(np.log(host_sensitivity), np.log(expected), atol=tolerance, rtol=0)
    if host_gradient.shape != parameters.shape or not np.any(host_gradient != 0):
        raise ValueError("Expected a finite, nonzero full parameter gradient")

    check_pair = ["sq1", "db"] if is_aligo else ["mb11", "tuning"]
    check_index = pairs.index(check_pair)

    def loss_only(values):
        carrier, signal, noise, _ = engine.forward(plan, values, keep=False)
        return readout(plan, (carrier, signal, noise), ports, expected)[0]

    autodiff = float(host_gradient[check_index])
    finite_differences = []
    for step in (1e-3, 5e-4):
        upper = parameters.copy()
        upper[check_index] += step
        lower = parameters.copy()
        lower[check_index] -= step
        estimate = (loss_only(upper) - loss_only(lower)) / (2 * step)
        np.testing.assert_allclose(autodiff, estimate, rtol=0.01, atol=1e-6)
        finite_differences.append({"step": step, "central_difference": estimate,
                                   "absolute_error": abs(autodiff - estimate)})
    np.testing.assert_allclose(finite_differences[0]["central_difference"],
                               finite_differences[1]["central_difference"], rtol=0.01, atol=1e-6)

    totals = [sum(sample.values()) for sample in repeat_samples]
    report = {
        "benchmark": "start-munich-2026-differometor-" + ("aligo" if is_aligo else "uifo") + "-numpy-engine",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "harness": "benchmark_fast.py: NumPy engine with hand-written adjoint; no JAX import, no compilation",
        "inputs": {"setup": "aligo(mode='space_modulation')" if is_aligo else "uifo_800_3000.json",
                   "label": "aLIGO optical setup" if is_aligo else "Complete optical setup",
                   "frequency_count": len(frequencies), "gradient_parameter_count": len(parameters),
                   "optimization_pairs": pairs},
        "workload": {"objective": "mean(log10(sensitivity / public_reference))", "optimizer_steps": 0,
                     "total_scope": "imports, input I/O, setup/build, forward, sensitivity/powers/loss, "
                                    "reverse-mode gradient and result collection",
                     "excluded": "validation, repeated profiling, plot/report generation"},
        "environment": {
            "cpu_model": platform.processor() or platform.machine(), "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "requested_logical_cpus": args.cpus,
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "jax_imported": "jax" in sys.modules,
        },
        "phases": phases,
        "repeat_samples": repeat_samples,
        "timing_seconds": {"end_to_end": total, "trace_lower_and_compile": 0.0, "runtime_samples": totals,
                           "runtime_median": statistics.median(totals), "runtime_min": min(totals),
                           "runtime_max": max(totals)},
        "validation": {
            "all_outputs_and_gradients_finite": True, "upstream_sensitivity_check_passed": True,
            "sensitivity_log_atol": tolerance, "max_absolute_log_sensitivity_error": float(log_error.max()),
            "gradient_check": {"parameter": ".".join(check_pair), "autodiff": autodiff,
                               "finite_differences": finite_differences, "rtol": 0.01, "atol": 1e-6,
                               "passed": True},
            "gradient_shape": list(host_gradient.shape), "gradient_norm": float(np.linalg.norm(host_gradient)),
            "loss": float(host_loss),
            "output_shapes": {name: list(value.shape) for name, value in zip(("carrier", "signal", "noise"), host_outputs)},
        },
    }
    if args.save_arrays:
        np.savez_compressed(args.save_arrays, carrier=host_outputs[0], signal=host_outputs[1], noise=host_outputs[2],
                            sensitivity=host_sensitivity, powers=host_powers, gradient=host_gradient,
                            parameters=parameters, frequencies=frequencies)
    with open(args.output, "w") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_path = args.plot or os.path.splitext(args.output)[0] + ".png"
    try:
        sys.path.insert(0, here)
        from plot_timings import render
        render(report, plot_path)
    except Exception as error:  # plotting is optional
        plot_path = f"(not written: {error})"
    print(f"PASS: reference sensitivity and gradient spot check; max log error {log_error.max():.2e}; "
          f"full runtime median {statistics.median(totals):.6f} s; jax imported: {'jax' in sys.modules}")
    print(f"JSON: {args.output}\nPlot: {plot_path}")


if __name__ == "__main__":
    main()
