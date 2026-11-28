#!/usr/bin/env python3
"""
Compare this simulator with the unmodified original on setups it has never seen.

The original `differometor` is extracted from the first commit of this repository (the official
challenge baseline) into a temporary folder. For every variant both implementations compute the
sensitivity and the full gradient of mean(log10(sensitivity)) with jax.value_and_grad, each in a
fresh process. Results go to variants-check.txt.

Variants: the 20-5000 Hz grid fixture, the public grid with perturbed parameters, random UIFO
topologies (3x3 and 2x2), Voyager and a perturbed aLIGO. Parameters are perturbed away from exact
dark fringes, where log-sensitivity is singular.

    python tools/check_variants.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_COMMIT = "830b883"
OUT = ROOT / "variants-check.txt"
VARIANTS = ["grid_20_5000", "grid_perturbed_1", "grid_perturbed_2", "uifo3_seed1", "uifo3_seed2",
            "uifo3_seed4", "uifo2_seed7", "voyager", "aligo_perturbed"]

WORKER = r'''
import json, os, sys, time
impl, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, impl)
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["JAX_ENABLE_X64"] = "true"
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import differometor as df
from differometor.setups import Setup, uifo, voyager, aligo, constrain_inter_grid_cell_spaces
PROPS = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]
data_dir = os.path.join(sys.argv[4], "examples", "data")

def perturb(data, seed):
    rng = np.random.default_rng(seed)
    for group in ("nodes", "edges"):
        for name, item in data[group].items():
            props = item.get("properties", {})
            for key, value in list(props.items()):
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if key == "reflectivity" and 0.02 < value < 0.98:
                    props[key] = float(np.clip(value + rng.normal(0, 0.02), 0.01, 0.99))
                elif key == "tuning":
                    props[key] = float(value + rng.normal(0, 2.0))
                elif key in ("power", "mass") and value > 0:
                    props[key] = float(value * (1 + rng.normal(0, 0.05)))
    return data

def make():
    if variant == "grid_20_5000":
        data = json.load(open(os.path.join(data_dir, "uifo_20_5000.json"))); freqs = np.geomspace(20, 5000, 21); grid = True
    elif variant.startswith("grid_perturbed"):
        data = perturb(json.load(open(os.path.join(data_dir, "uifo_800_3000.json"))), int(variant[-1])); freqs = np.linspace(800, 3000, 21); grid = True
    elif variant.startswith("uifo"):
        size, seed = int(variant[4]), int(variant.split("seed")[1])
        setup, _ = uifo(size, random=True, random_seed=seed)
        data = perturb(setup.to_data(), 100 + seed); freqs = np.linspace(800, 3000, 21); grid = True
    elif variant == "voyager":
        setup, _ = voyager(); data = setup.to_data(); freqs = np.geomspace(10, 5000, 21); grid = False
    else:
        setup, _ = aligo(mode="space_modulation"); data = perturb(setup.to_data(), 11); freqs = np.geomspace(20, 5000, 21); grid = False
    setup = Setup.from_data(data)
    pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPS) if grid else [list(p) for p in setup.parameters if p[1] in PROPS]
    values = []
    for pair in pairs:
        name, prop = (pair if isinstance(pair[0], list) else [pair])[0]
        values.append(data["nodes" if name in data["nodes"] else "edges"][name]["properties"][prop])
    return setup, pairs, np.asarray(values, float), freqs

setup, pairs, params, freqs = make()
t = time.perf_counter()
arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], jnp.asarray(freqs), pairs)
ports = jnp.asarray(ports)
def loss(p):
    carrier, signal, noise = df.simulate(**dict(arrays, optimized_parameters=p))
    sig = df.signal_detector(carrier, signal)[ports]
    det = sig.squeeze() if ports.shape[0] == 1 else sig[0] - sig[1]
    sens = (noise / jnp.abs(det)).squeeze()
    return jnp.mean(jnp.log10(sens)), sens
(value, sens), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(jnp.asarray(params))
np.savez(out, sens=np.asarray(sens), grad=np.asarray(grad), seconds=time.perf_counter() - t, n=len(params))
'''


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ref = tmp / "reference"
        ref.mkdir()
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", BASELINE_COMMIT, "differometor"],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(ref)], input=archive, check=True)
        worker = tmp / "worker.py"
        worker.write_text(WORKER)
        lines = [f"Original (commit {BASELINE_COMMIT}) vs this version, 21 frequencies each\n",
                 f"{'variant':18s} {'params':>6s} {'max |dlog sens|':>16s} {'grad rel (norm)':>16s} "
                 f"{'grad rel (max)':>15s}  status"]
        for variant in VARIANTS:
            results = {}
            for label, impl in (("ref", str(ref)), ("new", str(ROOT))):
                out = tmp / f"{variant}-{label}.npz"
                proc = subprocess.run([sys.executable, str(worker), impl, variant, str(out), str(ROOT)],
                                      capture_output=True, text=True, cwd=tmp)
                if proc.returncode != 0:
                    results[label] = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
                else:
                    results[label] = dict(np.load(out))
            if not all(isinstance(r, dict) for r in results.values()):
                lines.append(f"{variant:18s} FAILED: {results}")
                print(lines[-1], flush=True)
                continue
            a, b = results["ref"], results["new"]
            dlog = float(np.max(np.abs(np.log(b["sens"]) - np.log(a["sens"]))))
            gnorm = float(np.linalg.norm(b["grad"] - a["grad"]) / max(np.linalg.norm(a["grad"]), 1e-300))
            big = np.abs(a["grad"]) > 1e-6 * np.max(np.abs(a["grad"]))
            gmax = float(np.max(np.abs(b["grad"] - a["grad"])[big] / np.abs(a["grad"])[big])) if big.any() else 0.0
            finite = all(np.isfinite(x).all() for x in (b["sens"], b["grad"]))
            status = "OK" if finite and dlog <= 1e-5 and gnorm <= 1e-3 else "CHECK"
            lines.append(f"{variant:18s} {int(a['n']):6d} {dlog:16.2e} {gnorm:16.2e} {gmax:15.2e}  {status} "
                         f"(ref {float(a['seconds']):.1f} s, new {float(b['seconds']):.2f} s)")
            print(lines[-1], flush=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Written to {OUT.name}")


if __name__ == "__main__":
    import numpy as np  # noqa: E402  (only the driver needs it here)
    main()
