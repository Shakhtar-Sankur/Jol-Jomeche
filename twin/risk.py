"""Turn the storm ensemble into a waterlogging-risk map, cell by cell and street by street.

    python risk.py GRID_NPZ ENSEMBLE_DIR ROADS_JSON[.gz] OUTDIR

Waterlogged (জল জমেছে) means water above 10 cm for at least an hour, not a puddle that drains in minutes.
For every 20 m cell:
  often      share of the storms in which the cell is waterlogged (0 to 1)
  from_mm    the least day's rain (65 / 116 / 205 / 300 mm) that waterlogs it in most storms of that size with the
             middle drain rate (6 mm/h); 0 if none of them does
For every street segment (Mohanagar's roads cut into pieces of about 200 m, sampled every 10 m, water cells skipped):
  the 80th percentile of `often` along the segment, and the smallest `from_mm` reached by at least 20% of its length.
Also the baseline the test compares against: how low the ground is (the same sampling of ground height).
Writes OUTDIR/risk_cells.npz, OUTDIR/streets.geojson (longitude/latitude) and OUTDIR/risk_summary.json."""
import glob, gzip, json, os, sys
import numpy as np

WET_HOURS = 1.0
SEG_M, STEP_M = 200.0, 10.0


def load_ensemble(edir):
    runs = []
    for p in sorted(glob.glob(os.path.join(edir, "*.json"))):
        info = json.load(open(p)); arr = np.load(p[:-5] + ".npz")
        runs.append((info, arr["wet_h"].astype(np.float32) >= WET_HOURS))
    return runs


def cell_risk(runs):
    logged = np.stack([w for _, w in runs])                       # storms x H x W
    often = logged.mean(0)
    from_mm = np.zeros(often.shape, np.float32)
    for mm in sorted({i["rain_mm"] for i, _ in runs}, reverse=True):  # largest first, so the smallest wins
        sel = [w for i, w in runs if i["rain_mm"] == mm and i["drain_mm_h"] == 6]
        if sel:
            from_mm[np.stack(sel).mean(0) > 0.5] = mm
    return often.astype(np.float32), from_mm


def segments(roads, seg_m=SEG_M, step_m=STEP_M):
    """Cut each road polyline into pieces of about seg_m, each sampled every step_m (map coordinates, metres)."""
    for r in roads:
        xy = np.asarray(r["xy"], float)
        if len(xy) < 2: continue
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        L = d[-1]
        if L < 5: continue
        k = max(1, int(round(L / seg_m)))
        for s in range(k):
            a, b = L * s / k, L * (s + 1) / k
            t = np.arange(a, b + 1e-9, step_m); t = np.r_[t, b] if t[-1] < b else t
            pts = np.c_[np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])]
            yield r, s, pts


def main(grid, edir, roads_path, out):
    import pyproj
    os.makedirs(out, exist_ok=True)
    g = np.load(grid); T = g["transform"]           # (a, b, c, d, e, f) affine
    z = g["z"]; water = g["chan"].astype(bool) | g["water"].astype(bool) | g["river"].astype(bool) | g["canal"].astype(bool)
    runs = load_ensemble(edir)
    often, from_mm = cell_risk(runs)
    np.savez_compressed(os.path.join(out, "risk_cells.npz"), often=often, from_mm=from_mm, transform=T)
    to_ll = pyproj.Transformer.from_crs(32645, 4326, always_xy=True)
    H, W = z.shape; feats = []
    roads = json.load(gzip.open(roads_path, "rt") if roads_path.endswith(".gz") else open(roads_path))
    for r, s, pts in segments(roads):
        col = ((pts[:, 0] - T[2]) / T[0]).astype(int); row = ((pts[:, 1] - T[5]) / T[4]).astype(int)
        ok = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        row, col = row[ok], col[ok]
        if len(row) == 0: continue
        keep = ~water[row, col]
        if keep.sum() < max(2, 0.5 * len(row)): continue                             # mostly over water: a bridge
        row, col = row[keep], col[keep]
        o = float(np.percentile(often[row, col], 80))
        fmi = np.sort(np.where(from_mm[row, col] > 0, from_mm[row, col], np.inf))
        v = fmi[int(np.ceil(0.2 * len(fmi))) - 1]                                     # reached by at least 20% of it
        frm = 0.0 if np.isinf(v) else float(v)
        low = float(-np.percentile(z[row, col], 20))                                   # baseline: the lower, the riskier
        lon, lat = to_ll.transform(pts[:, 0], pts[:, 1])
        line = [[round(x, 6), round(y, 6)] for x, y in zip(lon[::5], lat[::5])]          # a point every 50 m
        if (lon[-1], lat[-1]) != (lon[::5][-1], lat[::5][-1]): line.append([round(lon[-1], 6), round(lat[-1], 6)])
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": line},
                      "properties": {"road": r["id"], "seg": s, "name": r.get("name") or "", "kind": r.get("hw", ""),
                                     "often": round(o, 3), "from_mm": int(frm), "low_ground": round(low, 2)}})
    json.dump({"type": "FeatureCollection", "features": feats}, open(os.path.join(out, "streets.geojson"), "w"), separators=(",", ":"))
    oft = np.array([f["properties"]["often"] for f in feats]); fr = np.array([f["properties"]["from_mm"] for f in feats])
    summ = {"storms": len(runs), "street_segments": len(feats), "named_segments": int(sum(1 for f in feats if f["properties"]["name"])),
            "segments_waterlogged_in_half_or_more_storms": int((oft >= 0.5).sum()),
            "segments_by_least_rain_mm": {str(int(k)): int((fr == k).sum()) for k in sorted(set(fr.tolist()))},
            "worst_balance_error": max(abs(i["unaccounted"]) for i, _ in runs)}
    json.dump(summ, open(os.path.join(out, "risk_summary.json"), "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
