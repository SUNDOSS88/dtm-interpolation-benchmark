"""One run = one surface, design, density, seed and error level: the same
sample and validation nodes are used for every method in the run."""
from __future__ import annotations
import time
import zlib
import numpy as np

from . import sampling as S
from . import methods as M

METRICS = ("rmse_int", "rmse_all", "mae_int", "p95_int", "me_int")


def run_seed(*parts) -> int:
    """Deterministic 32-bit seed from the run key."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def build_run(surf, design, n, seed, n_val, curv, sigma=0.0, blunder=None):
    rng = np.random.default_rng(run_seed(surf.name, design, n, seed))
    P, info = S.sample_points(surf, n, design, rng, curv)
    z_true = surf.sample(P)
    rng_e = np.random.default_rng(run_seed(surf.name, design, n, seed, "error", sigma,
                                           bool(blunder)))
    if blunder:
        z = S.add_error(z_true, rng_e, blunder["sigma_m"], blunder["fraction"], blunder["size_m"])
    else:
        z = S.add_error(z_true, rng_e, sigma)
    idx, Q, interior = S.validation_nodes(surf, P, n_val, rng)
    return dict(P=P, z=z, Q=Q, zt=surf.Z.ravel()[idx], interior=interior)


def score(method, run):
    t0 = time.perf_counter()
    try:
        method.fit(run["P"], run["z"]); t1 = time.perf_counter()
        p = np.asarray(method.predict(run["Q"]), float); t2 = time.perf_counter()
    except Exception as exc:  # recorded as a failed run, never dropped
        return dict(failed=1, error=f"{type(exc).__name__}: {exc}"[:200],
                    **{m: np.nan for m in METRICS}, fit_s=np.nan, predict_s=np.nan)
    if not np.all(np.isfinite(p)):
        return dict(failed=1, error="non-finite prediction",
                    **{m: np.nan for m in METRICS}, fit_s=t1 - t0, predict_s=t2 - t1)
    e = p - run["zt"]; ei = e[run["interior"]]
    return dict(failed=0, error="",
                rmse_int=float(np.sqrt(np.mean(ei ** 2))),
                rmse_all=float(np.sqrt(np.mean(e ** 2))),
                mae_int=float(np.mean(np.abs(ei))),
                p95_int=float(np.percentile(np.abs(ei), 95)),
                me_int=float(np.mean(ei)),
                fit_s=t1 - t0, predict_s=t2 - t1)


def make_one(family, cfg, seed):
    """A single method instance of a tuned family with a given configuration."""
    if family in ("OK", "UK"):
        return M.Kriging(drift=int(family == "UK"), name=family, seed=seed, **cfg)
    if family == "RF-XY":
        return M.RFModel(name="RF-XY", groups=("coords",), seed=seed, **cfg)
    if family == "RFSI":
        return M.RFModel(name="RFSI", seed=seed, **cfg)
    if family == "LGBM":
        return M.LGBMModel(seed=seed, **cfg)
    if family == "RFSI-res":
        return M.RFModel(name="RFSI-res", residual_target=True, seed=seed, **cfg)
    if family == "LGBM-res":
        return M.LGBMModel(residual_target=True, seed=seed, **cfg)
    cls = {"IDW": M.IDW, "TPS": M.TPS, "RST": M.RST}.get(family)
    if cls is not None:
        return cls(**cfg)
    if family == "GP":
        return M.GP(seed=seed, **cfg)
    raise ValueError(family)


CLASSICAL = ("NN", "TIN", "NatN", "IDW", "TPS", "TPS-GCV", "RST", "OK", "UK")
ML = ("GP", "RF-XY", "RFSI", "LGBM", "RFSI-RK", "RFSI-res", "LGBM-res")
