"""Monsoon test, steps 5 and 6: score the frozen risk map against the matched reports, exactly as MONSOON-2027-TEST.md says.

    python score.py STREETS_GEOJSON MATCHED_CSV OUT_JSON [--kmc-roads keys.txt] [--seed 2027]

For each reported place (a row of MATCHED_CSV with segments): its value is the highest `often` among its segments (and,
for the baseline, the highest `low_ground`). Its percentile rank is taken among the segments of the same road kind that
were not reported (ties count half). Primary score: the mean rank (50 = chance). Success needs the mean rank's 95%
bootstrap interval above 50, and the paired interval of (Living Twin - baseline) above 0; fewer than 30 places is too
few to decide."""
import argparse, csv, json
from collections import defaultdict
import numpy as np


def prank(x, comp):
    comp = np.asarray(comp)
    return 100.0 * ((comp < x).sum() + 0.5 * (comp == x).sum()) / len(comp)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("streets"); ap.add_argument("matched"); ap.add_argument("out")
    ap.add_argument("--kmc-roads", help="file of segment keys inside KMC (default: all segments)")
    ap.add_argument("--seed", type=int, default=2027); ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    seg = {}
    for f in json.load(open(a.streets))["features"]:
        p = f["properties"]; seg[f"{p['road']}:{p['seg']}"] = p
    if a.kmc_roads:
        keep = set(open(a.kmc_roads).read().split()); seg = {k: v for k, v in seg.items() if k in keep}
    places = []
    for r in csv.DictReader(open(a.matched)):
        keys = [k for k in r["segments"].split(";") if k in seg]
        if keys: places.append(keys)
    seen, uniq = set(), []                                         # each place scored once
    for keys in places:
        t = tuple(sorted(keys))
        if t not in seen: seen.add(t); uniq.append(keys)
    reported = {k for keys in uniq for k in keys}
    comp = defaultdict(lambda: ([], []))
    for k, p in seg.items():
        if k not in reported: comp[p["kind"]][0].append(p["often"]); comp[p["kind"]][1].append(p["low_ground"])
    twin, base, kinds = [], [], []
    for keys in uniq:
        best = max(keys, key=lambda k: seg[k]["often"]); kind = seg[best]["kind"]
        if len(comp[kind][0]) < 20: continue                       # too few of this kind to rank against
        twin.append(prank(max(seg[k]["often"] for k in keys), comp[kind][0]))
        base.append(prank(max(seg[k]["low_ground"] for k in keys), comp[kind][1])); kinds.append(kind)
    twin, base = np.array(twin), np.array(base); n = len(twin)
    res = {"places_scored": n, "places_reported": len(uniq)}
    if n:
        rng = np.random.default_rng(a.seed); idx = rng.integers(0, n, (a.resamples, n))
        bt, bb = twin[idx].mean(1), base[idx].mean(1); bd = bt - bb
        ci = lambda x: [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]
        res.update(living_twin_mean_rank=round(float(twin.mean()), 2), living_twin_95=ci(bt),
                   baseline_mean_rank=round(float(base.mean()), 2), baseline_95=ci(bb),
                   difference=round(float((twin - base).mean()), 2), difference_95=ci(bd),
                   by_kind={k: int(kinds.count(k)) for k in sorted(set(kinds))})
        if n < 30: res["verdict"] = "too few places to decide (fewer than 30)"
        else:
            ok1, ok2 = ci(bt)[0] > 50, ci(bd)[0] > 0
            res["verdict"] = ("passed" if ok1 and ok2 else "failed") + f": above chance {'yes' if ok1 else 'no'}, above the low-ground baseline {'yes' if ok2 else 'no'}"
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
