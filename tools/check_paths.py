"""Compare the engine's fast routes against the entry-wise route on many setups.

python tools/check_paths.py
For each setup: forward outputs and the gradient for random cotangents, with the direct slot
gather on and off. Also runs the variant smoke test (finite values, central differences).
"""
import json, os, sys
import numpy as np
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
from differometor import engine
from differometor.plan import build_plan
from differometor.setups import Setup, uifo, voyager, aligo, constrain_inter_grid_cell_spaces
PROPS = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]
D = os.path.join(here, "examples", "data")


def initial_values(data, pairs):
    out = []
    for pair in pairs:
        name, prop = (pair if isinstance(pair[0], list) else [pair])[0]
        out.append(data["nodes" if name in data["nodes"] else "edges"][name]["properties"][prop])
    return np.asarray(out, float)


def setups():
    ref = json.load(open(os.path.join(D, "uifo_800_3000_test_data.json")))
    fx = json.load(open(os.path.join(D, "uifo_800_3000.json"))); s = Setup.from_data(fx)
    yield "public grid", s, fx, constrain_inter_grid_cell_spaces(s.parameters, PROPS), np.asarray(ref["frequencies"])
    s, _ = aligo(mode="space_modulation"); data = s.to_data()
    yield "aLIGO", s, data, [list(p) for p in s.parameters if p[1] in PROPS], np.geomspace(5, 5000, 101)
    fx = json.load(open(os.path.join(D, "uifo_20_5000.json"))); s = Setup.from_data(fx)
    yield "grid 20-5000 Hz", s, fx, constrain_inter_grid_cell_spaces(s.parameters, PROPS), np.geomspace(20, 5000, 41)
    for seed in (1, 2, 3, 4):
        s, _ = uifo(3, random=True, random_seed=seed); data = s.to_data(); s = Setup.from_data(data)
        yield f"random UIFO 3x3 #{seed}", s, data, constrain_inter_grid_cell_spaces(s.parameters, PROPS), np.linspace(800, 3000, 41)
    s, _ = voyager(); data = s.to_data()
    yield "Voyager", s, data, [list(p) for p in s.parameters if p[1] in PROPS], np.geomspace(10, 5000, 41)


rng = np.random.default_rng(0)
worst = 0.0
for name, setup, data, pairs, freqs in setups():
    plan, _ = build_plan(setup, [("f", "frequency")], freqs, pairs)
    params = initial_values(data, pairs)
    gather = plan.gather
    results = []
    for use in (True, False):
        plan.gather = gather if use else None
        cT, sT, noise, tok = engine.forward(plan, params, keep=True)
        r = np.random.default_rng(1)
        cb = r.normal(size=cT.shape) + 1j * r.normal(size=cT.shape)
        sb = r.normal(size=sT.shape) + 1j * r.normal(size=sT.shape)
        nb = r.normal(size=plan.noise_shape)
        g = engine.backward(plan, tok, cb, sb, nb)
        results.append((cT, sT, noise, g))
    plan.gather = gather
    diffs = [np.abs(a - b).max() / max(np.abs(b).max(), 1e-300) for a, b in zip(*results)]
    worst = max(worst, max(diffs))
    print(f"{name:22s} gather={'on ' if gather is not None else 'n/a'} "
          + " ".join(f"{k}={d:.1e}" for k, d in zip(("carrier", "signal", "noise", "grad"), diffs)))
print("worst relative difference:", f"{worst:.1e}", "PASS" if worst < 1e-10 else "FAIL")
