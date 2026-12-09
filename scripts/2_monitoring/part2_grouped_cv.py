"""Events saved by priors 1-3 when they are cross-validated with whole sites, whole cities or whole states held out
(Supplementary Table 4, bottom block; Methods, 'Monitoring with priors'; Results, 'With whole states held out, it saved
14%, ...').

1. Fold tables in the format of data/nsqd/nsqd_folds.csv: whole cities held out (GroupKFold(5) per pollutant, a city
   being State|Jurisdiction_City of the NSQD event table) and whole states held out (one fold per state).
2. part1_geo_smc.py is run again with each fold table (environment variables NSQD_FOLDS and OUTPUT_ROOT), giving the
   out-of-fold predictions of the three priors with whole cities or states held out.
3. These priors are evaluated exactly as in part2_full_record.py: sites with >= MIN_EVENTS events, B draws of
   k = 1..KMAX events per site with the same seed and order, R and P0 leave-one-site-out over the evaluated sites
   (P0 recomputed from the city- or state-held-out predictions), events needed by precision.spread with log-k
   interpolation, 0 when the prior alone meets the target. The site-held-out rows reproduce part2_full_record.py.
Needs steps 1 and 2 (mccarthy/mccarthy_threshold_sites.csv, geo_smc/part1_geo_smc_oof.csv).
Outputs (<OUTPUT_ROOT>/grouped_cv): folds_city.csv, folds_state.csv, city/ and state/ (the reruns of step 2),
grouped_cv_events.csv (events needed and saved per pollutant, prior and hold-out) and grouped_cv_pooled.csv (saved
over the six pollutants: total events saved / total events needed with monitoring only).
Usage: python scripts/2_monitoring/part2_grouped_cv.py"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                                    # repository root (config.py)
import config                                                    # noqa: E402  paths; puts src/, scripts/ on sys.path

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from sklearn.model_selection import GroupKFold                   # noqa: E402

import compute_equivalent_events as C                            # noqa: E402
import check_copollutant_leakage as L                            # noqa: E402
import precision as PR                                           # noqa: E402
from part2_full_record import PRIORS, MIN_EVENTS, KMAX, B, SEED, first_k   # noqa: E402

OUT = config.OUTPUT_ROOT / "grouped_cv"
HOLD = ("site", "city", "state")
NAMES = dict(zip(PRIORS, ["Prior 1", "Prior 2", "Prior 3"]))


def site_places():
    ev = pd.read_csv(config.NSQD_EVENTS, low_memory=False, usecols=[C.SITE, "State", "Jurisdiction_City"],
                     dtype={C.SITE: str})
    return ev.drop_duplicates(C.SITE).set_index(C.SITE)


def make_folds(loc):
    folds = pd.read_csv(config.NSQD_FOLDS, dtype={"site": str})
    f = folds.join(loc, on="site")
    f["city"] = f.State.astype(str) + "|" + f.Jurisdiction_City.fillna("site:" + f.site)
    city, state = [], []
    for p, g in f.groupby("pollutant", sort=False):
        g = g.copy()
        g["fold"] = 0
        for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(g, groups=g.city), start=1):
            g.iloc[te, g.columns.get_loc("fold")] = k
        city.append(g[["pollutant", "site", "fold", "events"]])
        s = g.copy()
        s["fold"] = s.State.map({st: i + 1 for i, st in enumerate(sorted(s.State.unique()))})
        state.append(s[["pollutant", "site", "fold", "events"]])
    paths = {"city": OUT / "folds_city.csv", "state": OUT / "folds_state.csv"}
    pd.concat(city).to_csv(paths["city"], index=False)
    pd.concat(state).to_csv(paths["state"], index=False)
    return paths


def rerun_priors(kind, fold_path):
    """part1_geo_smc.py with the grouped folds, writing to OUT/<kind>/geo_smc."""
    root = OUT / kind
    (root / "mccarthy").mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.MCCARTHY_DIR / "mccarthy_threshold_sites.csv", root / "mccarthy" / "mccarthy_threshold_sites.csv")
    env = dict(os.environ, NSQD_FOLDS=str(fold_path), OUTPUT_ROOT=str(root))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "1_prior" / "part1_geo_smc.py")], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    (root / "log_part1_geo_smc.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"part1_geo_smc.py failed for {kind} folds (see {root / 'log_part1_geo_smc.txt'})")
    return pd.read_csv(root / "geo_smc" / "part1_geo_smc_oof.csv", dtype={"site": str})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loc = site_places()
    paths = make_folds(loc)
    oof = {"site": pd.read_csv(config.GEO_DIR / "part1_geo_smc_oof.csv", dtype={"site": str})}
    for kind in ("city", "state"):
        oof[kind] = rerun_priors(kind, paths[kind])
    key = ["pollutant", "site"]
    o = oof["site"].rename(columns={c: f"{a}|site" for a, c in PRIORS.items()})
    for kind in ("city", "state"):
        t = oof[kind].rename(columns={c: f"{a}|{kind}" for a, c in PRIORS.items()})
        o = o.merge(t[key + [f"{a}|{kind}" for a in PRIORS]], on=key, validate="one_to_one")
    assert len(o) == len(oof["site"])

    rng = np.random.default_rng(SEED)                            # same draws, same order as part2_full_record.py
    raw = pd.read_csv(L.RAW, low_memory=False, usecols=[C.SITE, *L.COLS.values()], dtype={C.SITE: str})
    ks = np.arange(1, KMAX + 1)
    rows = []
    for p in C.POLS:
        x = L.parse(raw[L.COLS[p]])
        lc = np.log(x[x > 0]).groupby(raw.loc[x > 0, C.SITE])
        s2 = lc.var(ddof=1)
        ev = o[o.pollutant.eq(p) & o.n_events.ge(MIN_EVENTS)].reset_index(drop=True)
        N = len(ev)
        s2e = s2.reindex(ev.site).to_numpy(float)
        Ri = (s2e.sum() - s2e) / (N - 1)
        inv_n = 1 / ev.n_events.to_numpy(float)
        noise_i = Ri * (inv_n.sum() - inv_n) / (N - 1)
        ref = ev.obs.to_numpy(float)
        ybar = np.empty((N, B, KMAX))
        for i, s in enumerate(ev.site):
            v = lc.get_group(s).to_numpy(float)
            ybar[i] = np.cumsum(v[rng.integers(0, len(v), size=(B, KMAX))], axis=1) / ks
        mon = first_k(PR.spread((ybar - ref[:, None, None]).reshape(-1, KMAX), axis=0))[1]
        rows.append(dict(pollutant=p, prior="Monitoring only", held_out="", sites=N, events_needed=mon, saved_pct=0.0))
        for a in PRIORS:
            for kind in HOLD:
                mu0 = ev[f"{a}|{kind}"].to_numpy(float)
                e2 = (mu0 - ref) ** 2
                P0 = np.maximum((e2.sum() - e2) / (N - 1) - noise_i, 1e-3)
                w = ks[None, :] * P0[:, None] / (Ri[:, None] + ks[None, :] * P0[:, None])
                est = mu0[:, None, None] + w[:, None, :] * (ybar - mu0[:, None, None])
                kfrac = first_k(PR.spread((est - ref[:, None, None]).reshape(-1, KMAX), axis=0))[1]
                if PR.spread(mu0 - ref) < PR.TARGET:
                    kfrac = 0.0
                rows.append(dict(pollutant=p, prior=NAMES[a], held_out=kind, sites=N, events_needed=kfrac,
                                 saved_pct=100 * (1 - kfrac / mon)))
        print(p, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "grouped_cv_events.csv", index=False)
    mon = r[r.prior.eq("Monitoring only")].set_index("pollutant").events_needed
    pooled = []
    for (a, kind), g in r[r.prior.ne("Monitoring only")].groupby(["prior", "held_out"], sort=False):
        k = g.set_index("pollutant").events_needed.reindex(mon.index)
        pooled.append(dict(prior=a, held_out=kind, events_needed_mean=k.mean(), monitoring_only_mean=mon.mean(),
                           saved_pct=100 * (1 - k.sum() / mon.sum())))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUT / "grouped_cv_pooled.csv", index=False)
    t = r[r.prior.ne("Monitoring only")].pivot_table(index=["prior", "held_out"], columns="pollutant", values="saved_pct",
                                                     sort=False)[list(C.POLS)]
    pd.set_option("display.width", 200)
    print("\nEvents saved (%) per pollutant (Supplementary Table 4, bottom block):")
    print(t.round(0).astype(int).to_string())
    print("\nOver the six pollutants (Supplementary Table 4 caption; Results):")
    print(pooled.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
