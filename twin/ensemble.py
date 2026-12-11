"""Run the Living Twin's storm ensemble: many storms over Kolkata, each kept as its deepest water and hours wet.

    python ensemble.py GRID_NPZ OUTDIR [--only 0,5,7] [--dry-hours 24] [--quick]

GRID_NPZ is Surakkha's 20 m grid (data/grid20.npz).

Physics as Surakkha's September 2025 test, version 2/3 (surakkha/storm2025.py): canals cut 2.5 m below their banks,
which fill and spill like any other cell; water leaves the city only into the Hooghly, through one-way gates, while it
stands higher than the tidal river; at the model's edge water leaves down the ground slope.

Scenarios (all combinations, 48):
  rain in the day   65, 116, 205, 300 mm  (IMD's heavy / very heavy / extremely heavy thresholds; 300 ~ Sept 2025)
  pattern           'steady3h'  the day's rain spread evenly over 3 hours
                    'sep2025'   the hour-by-hour shape IMD reported on 22-23 September 2025 (9 hours, peak at hour 4)
  drains            3, 6, 12 mm/h everywhere (Surakkha assumes 6 until KMC's figures are known)
  tide              'high' (the heaviest hour at high tide) or 'low' (at low tide); mean level 1.7 m, half-range 1.5 m
Each storm is followed by `dry-hours` with no rain. Every scenario is saved as OUTDIR/<name>.npz (deepest water, hours
above 10 cm, both float16 to save space) and OUTDIR/<name>.json (water balance and run time)."""
import argparse, itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_gpu import FloodGPU

RAIN_MM = [65, 116, 205, 300]
PATTERNS = {"steady3h": np.ones(3), "sep2025": np.array([20, 25, 35, 98, 50, 12, 6, 4, 2], float)}
DRAINS = [3, 6, 12]
TIDES = ["high", "low"]
SOAK_MM_H, N_URBAN, N_GREEN = 10.0, 0.035, 0.05          # as surakkha/run.py
TIDE_MEAN, TIDE_HALF, TIDE_PERIOD = 1.7, 1.5, 44712.0    # semi-diurnal, seconds


def scenarios():
    return [dict(name=f"r{r}_{p}_d{d}_{t}", rain_mm=r, pattern=p, drain_mm_h=d, tide=t)
            for r, p, d, t in itertools.product(RAIN_MM, PATTERNS, DRAINS, TIDES)]


def load_grid(path):
    d = np.load(path)
    z = d["z"].astype("float64").copy(); canal, river = d["canal"].astype(bool), d["river"].astype(bool)
    z[canal] -= 2.5; z[river] = -4.0
    return dict(z=z, phi=d["phi"], green=d["green"], river=river, land=~d["chan"].astype(bool) & ~d["water"].astype(bool),
                transform=d["transform"])


def run_one(g, sc, dry_hours, hour_s=3600.0):
    shape = PATTERNS[sc["pattern"]]; mm = sc["rain_mm"] * shape / shape.sum()          # mm in each hour
    peak_t = (int(np.argmax(shape)) + 0.5) * hour_s
    phase = peak_t if sc["tide"] == "high" else peak_t - TIDE_PERIOD / 2               # time of a high tide
    stage = lambda t: TIDE_MEAN + TIDE_HALF * np.cos(2 * np.pi * (t - phase) / TIDE_PERIOD)
    f = FloodGPU(g["z"], g["phi"], np.where(g["green"] > 0.5, N_GREEN, N_URBAN), g["green"] * SOAK_MM_H / 1000 / 3600,
                 np.zeros(g["z"].shape, bool), drain_mm_h=sc["drain_mm_h"], open_edges=True, river=g["river"], stage=stage)
    t0 = time.time()
    for k, m in enumerate(mm):
        f.step(float(m), (k + 1) * hour_s)                                             # m mm in this hour = m mm/h
    f.step(0.0, (len(mm) + dry_hours) * hour_s)
    hmax, wet_h = f.hmax.cpu().numpy(), (f.wet_s / 3600).cpu().numpy()
    info = dict(sc, dry_hours=dry_hours, seconds=round(time.time() - t0, 1), device=f.dev,
                unaccounted=(f.volume() + float(f.lost.sum()) - f.rained) / f.rained,
                land_km2_over_10cm=float(((hmax > 0.10) & g["land"]).sum() * 400 / 1e6),
                land_km2_over_30cm=float(((hmax > 0.30) & g["land"]).sum() * 400 / 1e6))
    return hmax, wet_h, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("grid"); ap.add_argument("out")
    ap.add_argument("--only", default=""); ap.add_argument("--dry-hours", type=float, default=24.0)
    ap.add_argument("--quick", action="store_true", help="testing only: 10-minute 'hours', to check the code path")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); g = load_grid(a.grid)
    todo = scenarios()
    if a.only: todo = [todo[int(i)] for i in a.only.split(",")]
    for sc in todo:
        if os.path.exists(os.path.join(a.out, sc["name"] + ".json")):
            print("done already:", sc["name"]); continue                                 # resume after a disconnect
        hmax, wet_h, info = run_one(g, sc, a.dry_hours if not a.quick else 1.0, hour_s=600.0 if a.quick else 3600.0)
        np.savez_compressed(os.path.join(a.out, sc["name"] + ".npz"), hmax=hmax.astype("float16"), wet_h=wet_h.astype("float16"))
        json.dump(info, open(os.path.join(a.out, sc["name"] + ".json"), "w"), indent=1)
        print(json.dumps({k: info[k] for k in ("name", "seconds", "land_km2_over_10cm", "land_km2_over_30cm", "unaccounted")}), flush=True)


if __name__ == "__main__":
    main()
