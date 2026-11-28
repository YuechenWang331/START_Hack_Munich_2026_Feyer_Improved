#!/usr/bin/env python3
"""
Where do the remaining JAX trace/compile seconds go? Writes jax-diagnosis.txt.

Part 1 runs the official benchmark.py in fresh processes with different XLA_FLAGS and reports
every trace/lower and compile phase (second run of each variant, so file caches are warm).
Part 2 times tracing, lowering and compiling of the official readout in isolation, with the
package detectors (host callbacks) and with plain jnp formulas, to separate first-use JAX
overhead from the cost of our custom VJPs.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "jax-diagnosis.txt"
PHASES = ("Initialize CPU backend", "Build optical setup and prepare inputs",
          "Forward: trace / lower", "Forward: compile", "Sensitivity: trace / lower", "Sensitivity: compile",
          "Gradient: trace / lower", "Gradient: compile", "Complete first-run total")

VARIANTS = [
    ("package default", {}),
    ("no traceback locations", {"JAX_TRACEBACK_IN_LOCATIONS_LIMIT": "0", "JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS": "false"}),
    ("no tracebacks + no source info", {"JAX_TRACEBACK_IN_LOCATIONS_LIMIT": "0", "JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS": "false",
                                        "JAX_TRACEBACK_FILTERING": "off"}),
    ("tracebacks off + build timing", {"JAX_TRACEBACK_IN_LOCATIONS_LIMIT": "0", "DIFFEROMETOR_TIMING": "1"}),
]


def run_benchmark(env_extra):
    env = dict(os.environ, **env_extra)
    cmd = [sys.executable, str(ROOT / "benchmark.py"), "--repeats", "3", "--output", str(ROOT / "diag.json")]
    result = None
    for _ in range(2):  # report the second (warm-cache) run
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        return None, " | ".join(tail)
    values = {}
    build_lines = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("[build]")]
    if build_lines:
        values["_build"] = build_lines
    for line in result.stdout.splitlines():
        for phase in PHASES:
            if line.startswith(phase):
                match = re.search(r"([0-9.]+) s", line)
                if match:
                    values[phase] = float(match.group(1))
    return values, ("PASS" if "PASS" in result.stdout else "no PASS")


def part2():
    code = r'''
import os, time
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("JAX_ENABLE_X64", "true")
t0 = time.perf_counter()
import jax, jax.numpy as jnp, numpy as np
import differometor as df
from differometor import components as C
jax.config.update("jax_enable_x64", True); jax.devices("cpu")
rng = np.random.default_rng(0)
carrier = jnp.asarray(rng.standard_normal((286, 1)) + 1j * rng.standard_normal((286, 1)))
signal = jnp.asarray(rng.standard_normal((751, 101)) + 1j * rng.standard_normal((751, 101)))
noise = jnp.asarray(rng.random(101) + 1.0); ports = jnp.asarray([279]); ref = jnp.asarray(rng.random(101) + 1.0)
def make(sd, pd):
    def readout(outputs):
        c, s, n = outputs
        det = sd(c, s)[ports].squeeze()
        sens = (n / jnp.abs(det)).squeeze()
        return jnp.mean(jnp.log10(sens / ref)), (sens, pd(c))
    return lambda o: jax.vjp(readout, o, has_aux=True)
for name, sd, pd in (("plain jnp (first use)", C.signal_detector, C.power_detector),
                     ("package detectors", df.signal_detector, df.power_detector),
                     ("plain jnp (again)", C.signal_detector, C.power_detector)):
    f = make(sd, pd)
    t = time.perf_counter(); lowered = jax.jit(f).lower((carrier, signal, noise)); tl = time.perf_counter() - t
    t = time.perf_counter(); lowered.compile(); tc = time.perf_counter() - t
    print(f"  readout vjp, {name:24s}: trace/lower {tl*1000:6.1f} ms   compile {tc*1000:6.1f} ms")
t = time.perf_counter(); jax.jit(lambda x: x + 1).lower(1.0).compile(); print(f"  trivial jit (x+1)        : lower+compile {(time.perf_counter()-t)*1000:6.1f} ms")
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    return result.stdout + (result.stderr[-800:] if result.returncode else "")


def main():
    lines = ["Part 1: official benchmark.py, second run per variant (seconds)"]
    for name, env in VARIANTS:
        values, status = run_benchmark(env)
        if values is None:
            lines.append(f"- {name}: failed ({status})")
            continue
        build_lines = values.pop("_build", None)
        compile_total = sum(v for k, v in values.items() if "trace" in k or "compile" in k)
        detail = ", ".join(f"{k.split(':')[0][:4]}{'-T' if 'trace' in k else '-C' if 'compile' in k else ''} {v:.3f}"
                           for k, v in values.items() if k != "Complete first-run total")
        lines.append(f"- {name}: total {values.get('Complete first-run total', float('nan')):.3f}, "
                     f"trace+compile {compile_total:.3f} [{status}]\n    {detail}")
        if build_lines:
            lines.append("    our build steps: " + "; ".join(build_lines))
    lines.append("\nPart 2: official readout in isolation")
    lines.append(part2())
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Diagnosis written to {OUT.name}")


if __name__ == "__main__":
    main()
