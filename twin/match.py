"""Monsoon test, step 4: turn reported places into street segments, BLIND to the risk map.

    python match.py STREETS_GEOJSON REPORTS_CSV OUT_CSV [--aliases aliases.csv]

Only each segment's road name, kind and line are read; the risk values are dropped on loading, so matching
cannot be steered by them. REPORTS_CSV columns:
    id, date, source, words, road, road2, from, to
      road only           every segment of that road
      road + road2        a crossing: segments of both roads within 150 m of where they meet
      road + from + to    a stretch: segments of `road` between its crossings with `from` and `to`
aliases.csv (optional): `name,also` pairs naming the same road, e.g. "Chittaranjan Avenue,Central Avenue",
"Eastern Metropolitan Bypass,EM Bypass"; a report naming any of them matches the segments of all of them.
OUT_CSV: one row per report with the matched segment keys ("road:seg;road:seg") or the reason it was not matched."""
import argparse, csv, difflib, json, re
import numpy as np

ABBR = {"rd": "road", "st": "street", "ave": "avenue", "av": "avenue", "ln": "lane", "sarani": "sarani", "sarane": "sarani",
        "brg": "bridge", "xing": "crossing", "mg": "mahatma gandhi", "cr": "chittaranjan", "em": "eastern metropolitan",
        "s": "sarat", "sp": "syama prasad"}
CROSS_M, R_EARTH = 150.0, 6371000.0


def norm(name):
    w = re.sub(r"[^a-z0-9 ]", " ", (name or "").lower().replace(".", " ")).split()
    return " ".join(ABBR.get(x, x) for x in w)


def load_streets(path):
    segs = []
    for f in json.load(open(path))["features"]:
        p = f["properties"]
        segs.append({"key": f"{p['road']}:{p['seg']}", "name": norm(p["name"]), "kind": p["kind"],
                     "xy": np.radians(np.asarray(f["geometry"]["coordinates"], float))})   # risk values never kept
    return segs


def to_m(lonlat, ref):
    return np.c_[(lonlat[:, 0] - ref[0]) * np.cos(ref[1]) * R_EARTH, (lonlat[:, 1] - ref[1]) * R_EARTH]


def find_road(segs, names, query, aliases):
    """All segments of a road, under every spelling listed together in the aliases file."""
    q = norm(query)
    if q not in names:
        close = difflib.get_close_matches(q, names, n=1, cutoff=0.9)                 # spelling slips only
        q = close[0] if close else q
    group = aliases.get(q, {q})
    hit = [s for s in segs if s["name"] in group]
    return hit, " | ".join(sorted(group))


def meet(a, b):
    """Where two roads come closest: the point, and the distance between them (metres)."""
    pa = np.vstack([s["xy"] for s in a]); pb = np.vstack([s["xy"] for s in b]); ref = pa[0]
    ma, mb = to_m(pa, ref), to_m(pb, ref)
    d = np.hypot(ma[:, None, 0] - mb[None, :, 0], ma[:, None, 1] - mb[None, :, 1])
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return (pa[i] + pb[j]) / 2, float(d[i, j])


def near(segs, pt, r):
    return [s for s in segs if np.hypot(*to_m(s["xy"], pt).T).min() <= r]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("streets"); ap.add_argument("reports"); ap.add_argument("out")
    ap.add_argument("--aliases"); a = ap.parse_args()
    segs = load_streets(a.streets); names = sorted({s["name"] for s in segs if s["name"]})
    aliases = {}                                                                    # name -> every spelling of that road
    if a.aliases:
        for row in csv.DictReader(open(a.aliases)):
            g = aliases.get(norm(row["name"]), {norm(row["name"])}) | aliases.get(norm(row["also"]), {norm(row["also"])})
            for x in g: aliases[x] = g
    rows = []
    for r in csv.DictReader(open(a.reports)):
        road, matched = find_road(segs, names, r["road"], aliases)
        out, why = [], ""
        if not road: why = f"no road named '{r['road']}'"
        elif r.get("road2"):
            other, _ = find_road(segs, names, r["road2"], aliases)
            if not other: why = f"no road named '{r['road2']}'"
            else:
                pt, gap = meet(road, other)
                if gap > CROSS_M: why = f"the two roads never come within {CROSS_M:.0f} m"
                else: out = near(road + other, pt, CROSS_M)
        elif r.get("from") and r.get("to"):
            fa, _ = find_road(segs, names, r["from"], aliases); fb, _ = find_road(segs, names, r["to"], aliases)
            if not fa or not fb: why = "a road bounding the stretch was not found"
            else:
                (p1, g1), (p2, g2) = meet(road, fa), meet(road, fb)
                if max(g1, g2) > CROSS_M: why = "the stretch's end roads do not meet it"
                else:
                    ref = p1; e1, e2 = to_m(p1[None], ref)[0], to_m(p2[None], ref)[0]; L = np.hypot(*(e2 - e1))
                    for s in road:                                                       # segments whose middle lies between
                        c = to_m(s["xy"], ref).mean(0); t = np.dot(c - e1, e2 - e1) / max(L * L, 1e-9)
                        if -0.05 <= t <= 1.05 and abs((e2 - e1)[0] * (c - e1)[1] - (e2 - e1)[1] * (c - e1)[0]) / max(L, 1e-9) <= 200: out.append(s)
        else:
            out = road
        rows.append({**r, "matched_name": matched, "segments": ";".join(s["key"] for s in out), "unmatched_reason": why if not out else ""})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"{sum(1 for x in rows if x['segments'])} of {len(rows)} reports matched to street segments")


if __name__ == "__main__":
    main()
