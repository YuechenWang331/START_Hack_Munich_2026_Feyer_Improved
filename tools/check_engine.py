"""Validate the NumPy engine directly (no jit): python tools/check_engine.py . grid|aligo"""
import sys, time, json
import numpy as np
repo, which = sys.argv[1], sys.argv[2]
sys.path[:0] = [repo]
t0 = time.perf_counter()
import differometor as df
from differometor import engine
from differometor.setups import aligo, constrain_inter_grid_cell_spaces
t_imp = time.perf_counter() - t0
PROPS = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]
d = repo + '/examples/data/'
t = time.perf_counter()
if which == 'aligo':
    ref = json.load(open(d + 'aligo_test_data.json'))
    setup, _ = aligo(mode="space_modulation"); fixture = setup.to_data()
    pairs = [list(p) for p in setup.parameters if p[1] in PROPS]; tol = 1e-6; check = ["sq1", "db"]
else:
    ref = json.load(open(d + 'uifo_800_3000_test_data.json')); fixture = json.load(open(d + 'uifo_800_3000.json'))
    setup = df.Setup.from_data(fixture); pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPS)
    tol = 1e-5; check = ["mb11", "tuning"]
init = []
for pair in pairs:
    members = pair if isinstance(pair[0], list) else [pair]
    name, prop = members[0]
    init.append(fixture["nodes" if name in fixture["nodes"] else "edges"][name]["properties"][prop])
params = np.asarray(init, float); freqs = np.asarray(ref['frequencies']); expected = np.asarray(ref['sensitivities'])
arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], freqs, pairs)
plan = arrays["plan"].plan
t_build = time.perf_counter() - t
ports = np.asarray(ports); F = len(freqs); n = plan.carrier_size
def readout(cT, sT, noise):
    c = cT[ports, 0][:, None]; u = sT[ports]; l = sT[n + ports]
    sig = np.conj(c) * u + c * l
    det = sig[0] if len(ports) == 1 else sig[0] - sig[1]
    noise = noise.reshape(-1)
    return noise / np.abs(det), det
def bars(cT, sT, noise, det):
    k = 1 / (F * np.log(10)); noise = noise.reshape(-1)
    ct_det = -k / det
    signs = [1.0] if len(ports) == 1 else [1.0, -1.0]
    cb = np.zeros_like(cT); sb = np.zeros_like(sT)
    for p, sgn in zip(ports, signs):
        g = sgn * ct_det; c = cT[p, 0]
        sb[p] += g * np.conj(c); sb[n + p] += g * c
        cb[p, 0] += np.sum(g * sT[n + p] + np.conj(g * sT[p]))
    return cb, sb, (k / noise).reshape(plan.noise_shape)
t = time.perf_counter(); cT, sT, noise, tok = engine.forward(plan, params); t_f = time.perf_counter() - t
sens, det = readout(cT, sT, noise)
t = time.perf_counter(); grad = engine.backward(plan, tok, *bars(cT, sT, noise, det)); t_b = time.perf_counter() - t
err = np.abs(np.log(sens) - np.log(expected)).max()
ok = err <= tol and np.all(sens > 0) and all(np.isfinite(x).all() for x in (cT, sT, noise, grad)) and np.any(grad != 0)
print(f"[{which}] import {t_imp:.3f} build {t_build:.3f} forward {t_f:.3f} backward {t_b:.3f} | max log err {err:.2e} (tol {tol:g}) | params {len(params)} | ok={ok}")
def loss(p):
    a, b, c_, _ = engine.forward(plan, p, keep=False); return np.mean(np.log10(readout(a, b, c_)[0] / expected))
i = pairs.index(check); fds = []
for h in (1e-3, 5e-4):
    e = np.zeros_like(params); e[i] = h; fds.append((loss(params + e) - loss(params - e)) / (2 * h))
print(f"[{which}] official spot check {check}: autodiff {grad[i]:.6e}  fd {fds[0]:.6e} / {fds[1]:.6e}  pass={all(abs(grad[i]-f) <= 1e-6 + 0.01*abs(f) for f in fds)}")
worst = 0
for j in range(len(params)):
    e = np.zeros_like(params); h = 1e-7 * max(1.0, abs(params[j])); e[j] = h
    try:
        fd = (loss(params + e) - loss(params - e)) / (2 * h)
    except Exception:
        continue
    rel = abs(grad[j] - fd) / max(abs(fd), abs(grad[j]), 1e-8)
    if abs(fd) > 1e-6 or abs(grad[j]) > 1e-6:
        worst = max(worst, rel)
        if rel > 1e-3: print("   mismatch", pairs[j], grad[j], fd)
print(f"[{which}] all-parameter FD sweep: worst relative mismatch {worst:.1e}")
