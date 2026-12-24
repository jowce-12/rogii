# gen_synth_wells.py -- synthetic training wells built ONLY from measured lateral GR.
#
# Why not typewell_GR(TVT) + noise: that forward model already failed (wiggle_writeup 9.1,
# writeup_ssubbotin 4.8) because a lateral log is not the typewell read at TVT. Here GR is
# never simulated; the label identity TVT = surface - Z + const makes labels exact.
#
#   g3  re-structured well: real trajectory Z, surface = own surface + piecewise-linear delta
#       (so the low-frequency drift follows another real well), GR = unit selection from real
#       lateral windows (own + siblings on the same master typewell) that traverse the same
#       TVT path; the sub-foot mis-tie is corrected through the typewell gradient.
#   g1  regional-dip perturbation: the same SMOOTH delta is added to surface and Z -> TVT, GR
#       unchanged. (Smooth on purpose: a kink in Z would leak where the surface bends.)
#   m   vertical mirror of surface, trajectory and typewell.
#
# FOLD PURITY: every donor comes from the parent's fold (gru_folds.json), so a synthetic well
# inherits exactly one fold and must be trained/validated with it.
# Deterministic given --seed. Output: <out>/train/{sid}__horizontal_well.csv, __typewell.csv
# in the competition format, plus <out>/manifest.csv.
# STATUS: generator verified (label identity, GR statistics vs real wells), but the benefit for
# the GRU is NOT PROVEN -- do not add to the official training.
# Transfer gate (CPU proxy: 2x48 biGRU, 16-ft grid, 1600 steps for every arm, pinned folds,
# pooled RMSE on 773 real held-out tails). Pass = >=4/5 folds better AND well-bootstrap 95% CI
# of the delta excludes 0, fixed before the runs:
#   screening, seed 1      real 8.979 | +m -0.148 (3/5) fail | +g1 -0.124 (3/5) fail
#                                     | +g3 -0.255 [-0.48,-0.04] (4/5) pass
#   confirmation, seeds 2+3 (mean)    | +g3 -0.137 [-0.36,+0.09] (3/5) FAIL
#   same seeds as a 2-model ensemble  | +g3 -0.129 [-0.35,+0.10] (3/5)
# g3 is better in all 3 seeds overall, but fold 4 is worse in all 3 (+0.25/+0.35/+0.45).
# Post hoc: gain on wells with flat-baseline RMSE < 16 ft (584), loss on larger-drift wells (189).
# Blend with fleongg/sub1/selector was not tested.
# RUN: ROGII_DATA=. python gen_synth_wells.py --out synth [--g3 2 --g1 1 --m 1] [--seed 7]
import argparse, json, os, time, zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("ROGII_DATA", "."))
SURF = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
PTS = 16              # path samples compared per GR unit
TOL = 1.5             # ft, max RMS path mismatch for a usable GR unit
MAX_FALLBACK = 0.20   # reject a g3 well if more of its tail than this has no unit within TOL
G3_KNOT, G3_AMP = (2000, 5000), 1.0   # calibrated: PF/flat 0.71 vs 0.66 on real wells (v1: 1.07)
G1_SD = 0.003                             # larger slopes leave the +-0.06 STRIDE rate grid
WELLS, FAM, FOLD = {}, {}, {}


def _load(wid):
    return (wid, pd.read_csv(DATA / "train" / f"{wid}__horizontal_well.csv"),
            pd.read_csv(DATA / "train" / f"{wid}__typewell.csv"))


def families(wells):
    """Typewells are windows of shared master logs: group by exact (TVT, GR) overlap."""
    par = {w: w for w in wells}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    key, cnt = defaultdict(list), defaultdict(int)
    for w, (_h, t) in wells.items():
        t = t.dropna(subset=["GR"])
        for k in set(zip((t.TVT * 100).round().astype(int), (t.GR * 100).round().astype(int))):
            key[k].append(w)
    for v in key.values():
        for b in v[1:]:
            cnt[(v[0], b)] += 1
    for (a, b), c in cnt.items():
        if c >= 60:
            par[find(a)] = find(b)
    return {w: find(w) for w in wells}


def tw_curve(t):
    t = t.sort_values("TVT")
    return t.TVT.values.astype(float), t.GR.fillna(t.GR.mean()).values.astype(float)


def gr_affine(h, tt, tg):
    """gain/offset of the lateral tool vs the typewell (whole well, guarded)."""
    g = h.GR.values.astype(float); ok = np.isfinite(g)
    r = np.interp(h.TVT.values, tt, tg)
    if ok.sum() < 200 or np.std(r[ok]) < 1e-6:
        return 1.0, 0.0
    a, b = np.polyfit(r[ok], g[ok], 1)
    if not np.isfinite(a) or a < 0.4 or a > 2.5:
        a = 1.0; b = float(np.mean(g[ok]) - np.mean(r[ok]))
    return float(a), float(b)


def ps_index(h):
    return int(np.flatnonzero(h.TVT_input.notna().values)[-1])


def unit_bank(parent):
    """Real lateral stretches (GR in typewell units) of the parent and its same-fold siblings."""
    bank = []
    sibs = [w for w in WELLS if FAM[w] == FAM[parent] and FOLD.get(w) == FOLD[parent]]
    for w in sibs:
        h, t = WELLS[w]
        tt, tg = tw_curve(t)
        a, b = gr_affine(h, tt, tg)
        z = h.Z.values.astype(float); v = h.TVT.values.astype(float)
        lat = np.abs(np.gradient(z)) < 0.35                    # lateral section only
        s = int(np.argmax(lat)) if lat.any() else 0
        g = h.GR.values.astype(float)
        if len(v) - s < 400 or np.isfinite(g[s:]).sum() < 200:
            continue
        gi = pd.Series(g).interpolate(limit_direction="both").values
        bank.append((w, v[s:], ((gi - b) / a)[s:], np.isfinite(g[s:])))
    return bank


def synth_gr(path, bank, tt, tg, rng):
    """Concatenative synthesis of a lateral GR log along `path` (TVT per foot)."""
    n = len(path); out = np.zeros(n); wsum = np.zeros(n); obs = np.zeros(n, bool)
    bad = 0; used = set(); i = 0; XF = 12
    while i < n:
        L = int(rng.integers(120, 301)); j = min(n, i + L)
        lo, hi = max(0, i - XF), min(n, j + XF)
        m = hi - lo
        if m < 30:
            lo = max(0, hi - 30); m = hi - lo
        q = np.linspace(0, m - 1, PTS).astype(int)
        tgt = path[lo:hi][q]
        cand = []
        for bi, (w, v, _g, ok) in enumerate(bank):
            if len(v) <= m:
                continue
            st = np.arange(int(rng.integers(0, 8)), len(v) - m, 8)
            if not len(st):
                continue
            V = v[st[:, None] + q[None, :]]
            miss = 1.0 - ok[st[:, None] + q[None, :]].mean(1)
            for rev in (0, 1):
                c = np.sqrt(((V[:, ::-1] if rev else V) - tgt).__pow__(2).mean(1))
                k = np.argsort(c + 1.0 * miss)[:4]
                cand += [(float(c[x] + miss[x]), float(c[x]), bi, int(st[x]), rev) for x in k]
        cand.sort()
        good = [c for c in cand if c[1] <= TOL][:8]
        if good:
            _s, _c, bi, st, rev = good[int(rng.integers(len(good)))]
        else:
            _s, _c, bi, st, rev = cand[0]; bad += j - i
        w, v, g, ok = bank[bi]
        vv, gg, oo = v[st:st + m], g[st:st + m], ok[st:st + m]
        if rev:
            vv, gg, oo = vv[::-1], gg[::-1], oo[::-1]
        obs[i:j] = oo[i - lo:j - lo]                       # the unit's own telemetry gaps
        y = gg + np.interp(path[lo:hi], tt, tg) - np.interp(vv, tt, tg)
        ww = np.ones(m)
        if lo > 0:
            ww[:2 * XF] = np.minimum(ww[:2 * XF], np.linspace(0.02, 1, 2 * XF))
        if hi < n:
            ww[-2 * XF:] = np.minimum(ww[-2 * XF:], np.linspace(1, 0.02, 2 * XF))
        out[lo:hi] += ww * y; wsum[lo:hi] += ww
        used.add(w); i = j
    return out / wsum, obs, bad / n, used


def make_g3(wid, rng, bank):
    h, t = WELLS[wid]
    tt, tg = tw_curve(t); a, b = gr_affine(h, tt, tg)
    p = ps_index(h); md = h.MD.values.astype(float)
    v = h.TVT.values.astype(float); n = len(h) - p - 1
    pool = [w for w in WELLS if FOLD.get(w) == FOLD[wid] and w != wid]
    for _try in range(12):
        c = pool[int(rng.integers(len(pool)))]
        hc = WELLS[c][0]; pc = ps_index(hc)
        dc = hc.TVT.values.astype(float)[pc:]; dc = dc - dc[0]
        if len(dc) < 0.7 * n:
            continue
        dc = np.pad(dc, (0, max(0, n + 1 - len(dc))), mode="edge")[:n + 1]
        # Sparse knots: the parent surface already carries the short label segments, so a
        # delta at that same density doubles the slope roughness and makes PF/STRIDE look
        # worse than flat -- the net would then learn to distrust them (v1 did exactly that).
        knots = [0]
        while knots[-1] < n:
            knots.append(min(n, knots[-1] + int(rng.uniform(*G3_KNOT))))
        knots = np.unique(knots)
        delta = G3_AMP * np.interp(np.arange(n + 1), knots, (dc - (v[p:] - v[p]))[knots])
        new = v[p:] + delta
        if new.min() < tt[0] + 5 or new.max() > tt[-1] - 5:
            continue
        gr, obs, bad, used = synth_gr(new[1:], bank, tt, tg, rng)
        if bad > MAX_FALLBACK:
            continue
        o = h.copy(); full = np.zeros(len(h)); full[p:] = delta
        o["TVT"] = np.round(v + full, 2)
        for s in SURF:
            if s in o:
                o[s] = np.round(o[s] + full, 2)
        g = o.GR.values.astype(float).copy()
        g[p + 1:] = np.where(obs, a * gr + b, np.nan)        # never emit an interpolated reading
        o["GR"] = g
        return o, t.copy(), dict(drift_donor=c, gr_donors=len(used), fallback=round(bad, 3))
    return None


def make_g1(wid, rng, _bank):
    h, t = WELLS[wid]; p = ps_index(h); md = h.MD.values.astype(float)
    # smooth slope field, 3-6 nodes
    k = int(rng.integers(3, 7)); xs = np.linspace(md[0], md[-1], k)
    f = np.interp(md, xs, rng.normal(0, G1_SD, k))
    W = 401
    f = np.convolve(np.pad(f, W // 2, mode="edge"), np.hanning(W) / np.hanning(W).sum(), "valid")
    d = np.concatenate([[0], np.cumsum(f[1:] * np.diff(md))]); d -= d[p]
    o = h.copy(); o["Z"] = np.round(o.Z + d, 2)
    for s in SURF:
        if s in o:
            o[s] = np.round(o[s] + d, 2)
    return o, t.copy(), dict(drift_donor="", gr_donors=1, fallback=0.0)


def make_m(wid, _rng, _bank):
    h, t = WELLS[wid]; p = ps_index(h)
    c2 = round(2 * float(h.TVT.iloc[p]), 2); z2 = round(2 * float(h.Z.iloc[p]), 2)
    o = h.copy(); o["TVT"] = np.round(c2 - h.TVT, 2); o["Z"] = np.round(z2 - h.Z, 2)
    for s in SURF:
        if s in o:                                          # keep surface - Z = TVT + const
            o[s] = np.round(z2 - h[s], 2)
    tw = t.copy(); tw["TVT"] = np.round(c2 - t.TVT, 2)
    return o, tw.iloc[::-1].reset_index(drop=True), dict(drift_donor="", gr_donors=1, fallback=0.0)


MAKERS = {"g3": make_g3, "g1": make_g1, "m": make_m}


def check(o, t):
    """Every emitted well must satisfy the label identity and the competition masking."""
    e = (o.TVT + o.Z - o.ANCC).values
    e = e[np.isfinite(e)]
    assert len(e) == 0 or np.ptp(e) < 0.08, f"surface identity broken ({np.ptp(e):.3f})"
    k = o.TVT_input.notna().values
    assert np.array_equal(o.TVT_input.values[k], o.TVT.values[k])
    # tail only: 12 real wells already leave their typewell inside the KNOWN zone, 0 in the tail
    v = o.TVT.values[~k]
    assert v.min() > t.TVT.min() - 1 and v.max() < t.TVT.max() + 1
    assert np.abs(np.diff(o.Z.values)).max() < 1.2


def one(args):
    wid, plan, seed, out = args
    rows = []; bank = unit_bank(wid) if plan.get("g3") else None
    for kind, cnt in plan.items():
        for i in range(cnt):
            sid = f"{kind}{i}_{wid}"
            rng = np.random.default_rng([seed, zlib.crc32(sid.encode())])
            if kind == "g3" and not bank:
                continue
            r = MAKERS[kind](wid, rng, bank)
            if r is None:
                rows.append(dict(sid=sid, parent=wid, kind=kind, fold=FOLD[wid], ok=0)); continue
            o, t, info = r
            o["TVT_input"] = np.where(o.TVT_input.notna(), o.TVT, np.nan)
            check(o, t)
            o.to_csv(out / "train" / f"{sid}__horizontal_well.csv", index=False, float_format="%.4f")
            t.to_csv(out / "train" / f"{sid}__typewell.csv", index=False)
            rows.append(dict(sid=sid, parent=wid, kind=kind, fold=FOLD[wid], ok=1, rows=len(o), **info))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--g3", type=int, default=2); ap.add_argument("--g1", type=int, default=1)
    ap.add_argument("--m", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(); t0 = time.time()
    FOLD.update({k: int(v) for k, v in
                 json.load(open(Path(__file__).with_name("gru_folds.json"))).items()})
    ids = sorted(p.name.split("__")[0] for p in (DATA / "train").glob("*__typewell.csv"))
    ids = [w for w in ids if w in FOLD]
    with ProcessPoolExecutor(a.workers) as ex:
        for w, h, t in ex.map(_load, ids, chunksize=8):
            if h.TVT.notna().all() and h.TVT_input.isna().any() and h.TVT_input.notna().sum() > 100:
                WELLS[w] = (h, t)
    FAM.update(families(WELLS))
    out = Path(a.out); (out / "train").mkdir(parents=True, exist_ok=True)
    print(f"[{time.time()-t0:.0f}s] {len(WELLS)} wells, {len(set(FAM.values()))} families", flush=True)
    todo = sorted(WELLS)[:a.limit or None]
    plan = {k: v for k, v in (("g3", a.g3), ("g1", a.g1), ("m", a.m)) if v}
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:              # fork: workers inherit WELLS
        for r in ex.map(one, [(w, plan, a.seed, out) for w in todo], chunksize=4):
            rows += r
    mf = pd.DataFrame(rows); mf.to_csv(out / "manifest.csv", index=False)
    print(mf.groupby("kind").ok.agg(["sum", "size"]).to_string())
    print(f"DONE [{time.time()-t0:.0f}s] -> {out}/", flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork", force=True)
    main()
