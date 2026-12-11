"""Check the GPU engine against Surakkha's: the same self-tests, then the same storm on the Kolkata grid, cell by cell.
Usage: python check_engine.py SURAKKHA_DIR [minutes_of_rain]"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/surakkha"); sys.path.insert(0, __file__.rsplit("/", 1)[0])
from engine import Flood
from engine_gpu import FloodGPU

def selftests():
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 2, (60, 80)); phi = rng.uniform(0.3, 1.0, (60, 80))
    n = np.full_like(z, 0.035); zero = np.zeros_like(z); nochan = np.zeros(z.shape, bool)
    f = FloodGPU(z, phi, n, zero, nochan); f.h = torch.as_tensor(np.maximum(3.0 - z, 0.0), device=f.dev)
    v0 = f.volume(); f.step(0.0, 600.0)
    rest = float((f.h + f.z - 3.0).abs().max()); vel = float(max(f.qx.abs().max(), f.qy.abs().max()))
    g = FloodGPU(z, phi, n, np.full_like(z, 5e-7), nochan, drain_mm_h=2.0); g.step(50.0, 1800.0); g.step(0.0, 5400.0)
    bal = (g.volume() + float(g.lost.sum()) - g.rained) / g.rained
    rv = np.zeros(z.shape, bool); rv[:, -5:] = True; zz = z.copy(); zz[rv] = -3.0
    k = FloodGPU(zz, phi, n, zero, nochan, river=rv, stage=lambda t: 2.5 if t < 3600 else 0.5)
    k.step(30.0, 3600.0); k.step(0.0, 7200.0); gate = (k.volume() + float(k.lost.sum()) - k.rained) / k.rained
    zt = np.tile(np.linspace(2.0, 0.0, 80), (60, 1))
    e = FloodGPU(zt, np.ones_like(zt), n, np.zeros_like(zt), nochan, open_edges=True); e.step(40.0, 1800.0); e.step(0.0, 7200.0)
    edge = (e.volume() + float(e.lost.sum()) - e.rained) / e.rained
    r = dict(lake_at_rest_m=rest, largest_flow=vel, closed_basin_unaccounted=bal, river_gate_unaccounted=gate, open_edges_unaccounted=edge)
    assert rest < 1e-9 and vel < 1e-9 and abs(bal) < 1e-9 and abs(gate) < 1e-9 and abs(edge) < 1e-9, r
    return r

def kolkata(sdir, minutes):
    d = np.load(sdir + "/data/grid20.npz")
    z, phi, green, chan = d["z"], d["phi"], d["green"], d["chan"].astype(bool)
    n = np.where(green > 0.5, 0.05, 0.035); soak = green * 10.0 / 1000 / 3600
    args = (z, phi, n, soak, chan); kw = dict(drain_mm_h=6.0, open_edges=True)
    a = Flood(*args, **kw); t0 = time.time(); a.step(25.0, minutes * 60); a.step(0.0, 2 * minutes * 60); ta = time.time() - t0
    b = FloodGPU(*args, **kw); t0 = time.time(); b.step(25.0, minutes * 60); b.step(0.0, 2 * minutes * 60); tb = time.time() - t0
    hb, mb = b.h.cpu().numpy(), b.hmax.cpu().numpy()
    land = ~chan & ~d["water"].astype(bool)
    dh, dm = np.abs(hb - a.h)[land], np.abs(mb - a.hmax)[land]
    return dict(storm=f"25 mm/h for {minutes} min, then {minutes} min dry, drains 6 mm/h", cells=int(land.sum()),
                depth_now_max_diff_m=float(dh.max()), depth_now_cells_within_1mm=float((dh <= 1e-3).mean()),
                deepest_max_diff_m=float(dm.max()), deepest_cells_within_1mm=float((dm <= 1e-3).mean()),
                deepest_cells_within_1e9m=float((dm <= 1e-9).mean()),
                volume_rel_diff=abs(b.volume() - a.volume()) / a.volume(),
                gpu_engine_unaccounted=(b.volume() + float(b.lost.sum()) - b.rained) / b.rained,
                seconds_original_numba=round(ta, 1), seconds_new_engine=round(tb, 1), new_engine_device=b.dev)

print(json.dumps({"selftests": selftests()}, indent=1, default=float), flush=True)
print(json.dumps(kolkata(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20), indent=1, default=float))
