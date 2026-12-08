"""Shared pieces of the transfer analysis (new regions; Methods, 'Transferring the prior to new regions').

Import-only, used by scripts/3_transfer/part3_transfer_*.py. Each site of a region is held out in turn as the target;
the other local sites are all other sites of the region.
  REGIONS          pollutants of each region, in the order of the random streams
  REGIONAL_VARIABLES  the 16 site-information variables also available in the new regions; prior 2 of the new regions
                   uses only these, and so do its NSQD reference errors (part3_generalization.py)
  BSEED, NB        95% intervals: paired cluster bootstrap (Dutch cities, Melbourne sites) with the generator BSEED,
                   NB = 500 resamples; the events are drawn once (seed part3_events_by_method.SEED)
  W, HSEED         weight multiplier of the other local sites when prior 2 is retrained; seed of every model fit
  APPROACHES       monitoring only and the four priors, in the order they are stored
  regions_available  the regions whose data are present (the Melbourne data are available on request)
  nsqd_R           R of the NSQD: within-site variance of ln EMC averaged over the evaluated NSQD sites
  Region           one region and pollutant: sites (each a hold-out unit), bootstrap clusters (Dutch city, Melbourne
                   site), priors, and the observed ln SMC, number of events and within-site variance of ln EMC of
                   each site
  local_mean       mean ln SMC of the sites not held out
  strict_prior     priors with other local sites: prior mean at each target (target site held out); R = mean
                   within-site variance of the other local sites; P0 = lam P0_local + (1 - lam) P0_ref, where P0_local
                   is the mean squared error at the other local sites, each predicted with both the target and itself
                   held out, less their mean sampling variance R / n, P0_ref is the NSQD value and lam = m / (m + 16)
                   (m = number of other local sites)
  fixed_prior      priors without other local sites: R and P0 from the NSQD
  draw_events      mean ln EMC of k = 1..KMAX events drawn with replacement from a site's record (B draws per k)
  update           Kalman estimates (Q = 0) after k events, as errors against the observed ln SMC
  needed_from      events needed from the pooled draws of all sites, each site counted by its bootstrap multiplicity
"""
import numpy as np
import pandas as pd

import compute_equivalent_events as C
import config
import precision as PR
import part3_events_by_method as E

REGIONS = {"Netherlands": ("Cu", "Pb", "TN", "TP", "TSS", "Zn"), "Melbourne": ("TSS", "TN", "TP")}
REGIONAL_VARIABLES = ["Drainage_Area_Acres", "tract_population_density", "tract_poverty_rate",
                      "county_population_density", "county_poverty_rate", "ref_river_flow_value",
                      "ref_river_conductance_value", "ref_river_do_value", "ref_river_ph_value",
                      "ref_river_turbidity_value", "ref_river_tss_value", "ref_river_TN_value", "ref_river_TP_value",
                      "ref_river_Cu_value", "ref_river_Pb_value", "ref_river_Zn_value"]
BSEED, NB = 2026, 500
W, HSEED = 20.0, 30001
KS = np.arange(1, E.KMAX + 1)
APPROACHES = ["Monitoring only", "No local data", "Retraining only", "Local mean", "National mean"]
PRIORS_FILE = config.P3_DIR / "part3_transfer_priors.pkl"
MELB_FILES = ("melbourne_events.csv", "melbourne_site_table.csv")


def regions_available():
    """Netherlands always; Melbourne only if its files are in MELB_DIR. The Netherlands come first in every random
    stream, so their results do not depend on whether Melbourne is included."""
    if all((config.MELB_DIR / f).exists() for f in MELB_FILES):
        return list(REGIONS)
    print(f"Melbourne data not found in {config.MELB_DIR} (available on request): Netherlands only", flush=True)
    return ["Netherlands"]


def nsqd_R():
    """R of the NSQD by pollutant: within-site variance of ln EMC averaged over the evaluated NSQD sites (full-record
    benchmark, part2_full_record_summary.csv), the R of the NSQD prior variances (p0_reference_nsqd.py)."""
    return pd.read_csv(config.P2_DIR / "part2_full_record_summary.csv").groupby("pollutant").R.first()


def hfit(X, y, w):
    return C.hgb(HSEED).fit(X, y, sample_weight=w / w.mean())


class Region:
    def __init__(self, pri, ev):
        self.site, self.unit, self.us, self.nat = pri["site"], pri["unit"], pri["us"], pri["nat"]
        self.cluster = pri["cluster"]
        self.retrained = pri["retrained"]
        self.ev = ev
        self.y = np.array([ev[s].mean() for s in self.site])
        self.nev = np.array([len(ev[s]) for s in self.site], float)
        self.s2 = np.array([ev[s].var(ddof=1) for s in self.site])
        self.units = list(dict.fromkeys(self.unit))
        self.clusters = list(dict.fromkeys(self.cluster))
        assert np.allclose(self.y, pri["obs"], atol=1e-8)

    @classmethod
    def load(cls, pri, events, p):
        """Region from its priors (part3_transfer_priors.pkl) and the region's event table (E.event_tables)."""
        ev = {s: events[(events.pollutant == p) & (events.site == s)].ln.to_numpy() for s in pri["site"]}
        assert all(len(v) >= 3 for v in ev.values())
        return cls(pri, ev)

    def T(self, H):
        return ~np.isin(self.unit, list(H))


def local_mean(c, H):
    return np.full(len(c.y), c.y[c.T(H)].mean())


def retrained(c, H):
    return c.retrained[H]


def strict_prior(c, f, refrow, p0ref, p):
    """Prior means mu (target site held out), R and prior variances Ps of every target site; f(c, H) predicts all
    sites from the sites not in H."""
    n = len(c.y)
    mu = np.array([f(c, frozenset({c.unit[s]}))[s] for s in range(n)])
    Rs, Ps = [], []
    for s in range(n):
        other = np.flatnonzero(c.unit != c.unit[s])
        R = float(np.mean(c.s2[other]))
        et = np.array([f(c, frozenset({c.unit[s], c.unit[t]}))[t] - c.y[t] for t in other])
        P0 = max(np.mean(et ** 2) - np.mean(R / c.nev[other]), 1e-3)
        nun = len(set(c.unit[other]))
        lam = nun / (nun + E.NU)
        Rs.append(R)
        Ps.append(lam * P0 + (1 - lam) * p0ref[(p, refrow)])
    return mu, Rs, Ps


def fixed_prior(c, mu, P0, R):
    """A prior without other local sites: R and P0 from the NSQD, the same at every site."""
    return mu, [float(R)] * len(c.y), [float(P0)] * len(c.y)


def draw_events(c, rng):
    return [np.cumsum(c.ev[s][rng.integers(0, len(c.ev[s]), (E.B, E.KMAX))], axis=1) / KS for s in c.site]


def update(c, prior, draws):
    mu, Rs, Ps = prior
    return [mu[s] + KS * Ps[s] / (Rs[s] + KS * Ps[s]) * (draws[s] - mu[s]) - c.y[s] for s in range(len(c.y))]


def needed_from(arrs, e0, mult):
    V = np.vstack([a for a, m in zip(arrs, mult) for _ in range(m)])
    e = None if e0 is None else np.repeat(e0, mult)
    return E.needed(PR.spread(V, axis=0), e)
