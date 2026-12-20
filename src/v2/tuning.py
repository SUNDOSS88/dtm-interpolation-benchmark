"""Hyperparameter search spaces (protocol_v2, Appendix A), random search and
the boundary-extension rule (protocol_v2, Section 5)."""
from __future__ import annotations
import copy
import numpy as np

# Each numeric entry: (kind, low, high, hard_low, hard_high)
#   kind in {"uni", "log", "int", "logint"}; hard_* bound any extension.
# Categorical entries: ("cat", [values]).
SPACES = {
    "IDW": {"power": ("uni", 1.0, 4.0, 0.25, 8.0),
            "k": ("int", 4, 32, 2, 64)},
    "TPS": {"smoothing": ("log0", 1e-8, 1.0, 1e-11, 100.0)},
    "RST": {"tension": ("log", 1.0, 100.0, 0.05, 2000.0),
            "smoothing": ("uni", 0.0, 1.0, 0.0, 10.0)},
    "OK": {"family": ("cat", ["spherical", "exponential", "gaussian", "matern15"]),
           "angle": ("uni", 0.0, 180.0, 0.0, 180.0),
           "ratio": ("uni", 1.0, 4.0, 1.0, 8.0)},
    "GP": {"nu": ("cat", [0.5, 1.5, 2.5])},
    "RF-XY": {"n_estimators": ("int", 200, 1000, 100, 2000),
              "max_features": ("uni", 0.2, 1.0, 0.05, 1.0),
              "min_samples_leaf": ("int", 1, 10, 1, 40)},
    "RFSI": {"n_estimators": ("int", 200, 1000, 100, 2000),
             "max_features": ("uni", 0.2, 1.0, 0.05, 1.0),
             "min_samples_leaf": ("int", 1, 10, 1, 40),
             "k": ("int", 4, 32, 2, 64)},
    "LGBM": {"learning_rate": ("log", 0.005, 0.1, 0.001, 0.3),
             "num_leaves": ("int", 8, 64, 4, 256),
             "n_estimators": ("cat", [2000]),
             "min_child_samples": ("int", 5, 50, 2, 200),
             "k": ("int", 4, 32, 2, 64)},
}
SPACES["UK"] = copy.deepcopy(SPACES["OK"])
SPACES["RFSI-res"] = copy.deepcopy(SPACES["RFSI"])
SPACES["LGBM-res"] = copy.deepcopy(SPACES["LGBM"])
FAMILIES = tuple(SPACES)


def draw(space, rng):
    cfg = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "cat":
            cfg[name] = spec[1][rng.integers(len(spec[1]))]
        elif kind == "uni":
            cfg[name] = float(rng.uniform(spec[1], spec[2]))
        elif kind == "log":
            cfg[name] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "log0":
            # log-uniform with an exact zero (interpolating spline) as one of
            # eleven equally likely cells
            cfg[name] = 0.0 if rng.integers(11) == 0 else \
                float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "int":
            cfg[name] = int(rng.integers(spec[1], spec[2] + 1))
        else:
            raise ValueError(kind)
    return cfg


def configs(family, n, seed, space=None):
    space = space or SPACES[family]
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    cats = [s for s in space.values() if s[0] == "cat"]
    only_cat = len(cats) == len(space)
    if only_cat:  # a purely categorical space is enumerated, not sampled
        import itertools
        names = list(space)
        return [dict(zip(names, v)) for v in itertools.product(*[space[k][1] for k in names])]
    if all(s[0] in ("cat", "int") for s in space.values()):
        import itertools
        names = list(space)
        vals = [space[k][1] if space[k][0] == "cat" else list(range(space[k][1], space[k][2] + 1))
                for k in names]
        size = int(np.prod([len(v) for v in vals]))
        if size <= n:  # a small discrete space is enumerated in full
            return [dict(zip(names, v)) for v in itertools.product(*vals)]
    out, seen = [], set()
    while len(out) < n:
        c = draw(space, rng)
        key = tuple(sorted((k, str(v)) for k, v in c.items()))
        if key not in seen:
            seen.add(key); out.append(c)
    return out


def boundary_hits(best, space, frac=0.05):
    """Parameters whose selected value lies within frac of an edge of its
    range (on the transformed scale) and can still be extended there."""
    hits = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "cat":
            continue
        lo, hi, hlo, hhi = spec[1:]
        v = best[name]
        if kind in ("log", "log0"):
            if v <= 0:
                continue
            t = lambda x: np.log(x)
        else:
            t = lambda x: float(x)
        w = t(hi) - t(lo)
        if t(v) <= t(lo) + frac * w and lo > hlo:
            hits[name] = "low"
        elif t(v) >= t(hi) - frac * w and hi < hhi:
            hits[name] = "high"
    return hits


def extend(space, hits):
    """Extend each hit range once, by half its width (transformed scale),
    within the hard limits."""
    new = copy.deepcopy(space)
    for name, side in hits.items():
        kind, lo, hi, hlo, hhi = new[name]
        if kind in ("log", "log0"):
            a, b = np.log(lo), np.log(hi); w = b - a
            lo2, hi2 = (np.exp(a - w / 2), hi) if side == "low" else (lo, np.exp(b + w / 2))
        else:
            w = hi - lo
            lo2, hi2 = (lo - w / 2, hi) if side == "low" else (lo, hi + w / 2)
        lo2, hi2 = max(lo2, hlo), min(hi2, hhi)
        if kind in ("int",):
            lo2, hi2 = int(np.floor(lo2)), int(np.ceil(hi2))
        new[name] = (kind, lo2, hi2, hlo, hhi)
    return new
