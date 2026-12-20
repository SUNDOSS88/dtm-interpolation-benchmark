"""Protocol amendment A3 (docs/protocol_v2.md).

1. Kriging with all covariance parameters estimated for each run: ordinary
   kriging by maximum likelihood (OK-ML) and universal kriging by restricted
   maximum likelihood (UK-REML), each with its own anisotropy angle and ratio.
2. Density-specific tuning: the configurations already drawn in the
   development search are scored separately at each sample density, the best
   one per density is kept, and every tuned method is rerun on the test runs
   with the hyperparameters chosen for that density.

All other results are unchanged: every run uses the same sample and
validation nodes whatever the method.

  python scripts/run_v2_a3.py --scale fine --stage all --workers 8

Writes results/v2/main_<scale>_a3.csv (OK-ML, UK-REML),
results/v2/main_<scale>_pd.csv (tuned methods, density-specific
hyperparameters), results/v2/tuning_<scale>_pd.csv and
results/v2/hyperparameters_<scale>_pd.json / _a3.json.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, json, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R  # noqa: E402
from src.v2 import methods as M, experiment as E  # noqa: E402

UNTUNED = ("NN", "TIN", "NatN", "TPS-GCV")
A2_FAMILIES = ("TPS", "RFSI-res", "LGBM-res")


# ------------------------------------------------------ ML / REML kriging
def _ml_task(args):
    scale, key, n_val = args
    name, design, n, seed = key
    s, run = R._run(scale, name, design, n, seed, n_val)
    rows = []
    for m in (M.KrigingML(drift=0, seed=seed), M.KrigingML(drift=1, seed=seed)):
        r = E.score(m, run)
        extra = dict(family_sel=getattr(m, "family_", ""),
                     theta=json.dumps([round(float(t), 4) for t in getattr(m, "theta_", [])]))
        rows.append(dict(scale=scale, window=name, region=s.region, design=design, n=n, seed=seed,
                         sigma=0.0, blunder=0, method=m.name,
                         n_interior=int(run["interior"].sum()), **r, **extra))
    return rows


def stage_ml(scale, pool, smoke=False):
    n_val = R.CFG["validation"]["n_nodes"]
    hpath = os.path.join(R.OUT, f"hyperparameters_{scale}_a3.json")
    if not os.path.exists(hpath):
        dev = list(pool.imap_unordered(_ml_task, [(scale, k, n_val) for k in R.dev_runs(scale, smoke)]))
        flat = [r for rows in dev for r in rows]
        dm = {m: float(np.nanmean([r["rmse_int"] for r in flat if r["method"] == m]))
              for m in M.A3_METHODS}
        json.dump(dict(scale=scale, dev_mean_rmse=dm, n_dev_runs=len(dev)), open(hpath, "w"), indent=1)
    sink = R.Sink(os.path.join(R.OUT, f"main_{scale}_a3.csv"), ("window", "design", "n", "seed"))
    todo = [(scale, k, n_val) for k in R.test_keys(scale, smoke) if not sink.has(k)]
    t0 = time.time()
    for i, rows in enumerate(pool.imap_unordered(_ml_task, todo), 1):
        sink.write(rows)
        if i % 20 == 0 or i == len(todo):
            print(f"[a3 ml {scale}] {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------ density-specific tuning
def _pd_tune_task(args):
    scale, family, cfg_s, runs, n_val = args
    cfg = json.loads(cfg_s)
    rows = []
    for (name, design, n, seed) in runs:
        s, run = R._run(scale, name, design, n, seed, n_val)
        r = E.score(E.make_one(family, cfg, seed), run)
        rows.append(dict(family=family, config=cfg_s, window=name, design=design, n=n, seed=seed,
                         rmse_int=r["rmse_int"] if not r["failed"] else float("nan")))
    return rows


def _searched_configs(scale):
    """Configurations evaluated in the development search (both rounds),
    taken from the tuning logs; the A2 log replaces the first for the
    methods it re-tuned."""
    out = {}
    for tag in ("", "_a2"):
        p = os.path.join(R.OUT, f"tuning_{scale}{tag}.csv")
        rows = list(csv.DictReader(open(p)))
        fams = {r["family"] for r in rows}
        for f in fams:
            if tag == "" and f in A2_FAMILIES:
                continue
            seen = []
            for r in rows:
                if r["family"] == f and r["config"] not in seen:
                    seen.append(r["config"])
            out[f] = seen
    return out


def stage_pd_tune(scale, pool, smoke=False):
    n_val = R.CFG["validation"]["n_nodes"]
    runs = R.dev_runs(scale, smoke)
    cfgs = _searched_configs(scale)
    if smoke:
        cfgs = {f: c[:2] for f, c in cfgs.items()}
    path = os.path.join(R.OUT, f"tuning_{scale}_pd.csv")
    done = set()
    if os.path.exists(path):
        done = {(r["family"], r["config"]) for r in csv.DictReader(open(path))}
    todo = [(scale, f, c, runs, n_val) for f, cs in cfgs.items() for c in cs if (f, c) not in done]
    t0 = time.time()
    for i, rows in enumerate(pool.imap_unordered(_pd_tune_task, todo), 1):
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        if i % 20 == 0 or i == len(todo):
            print(f"[pd tune {scale}] {i}/{len(todo)} configs, {time.time() - t0:.0f} s", flush=True)
    import pandas as pd
    d = pd.read_csv(path)
    g = d.groupby(["family", "config", "n"]).rmse_int.agg(["mean", "count"]).reset_index()
    sel, dev = {}, {}
    for n, gn in g.groupby("n"):
        sel[str(n)], dev[str(n)] = {}, {}
        for f, gf in gn.groupby("family"):
            b = gf.loc[gf["mean"].idxmin()]
            sel[str(n)][f] = json.loads(b["config"]); dev[str(n)][f] = float(b["mean"])
    json.dump(dict(scale=scale, selected_by_n=sel, dev_mean_rmse_by_n=dev,
                   n_dev_runs=len(runs), rule="lowest development mean RMSE at that density "
                   "among the configurations of the development search"),
              open(os.path.join(R.OUT, f"hyperparameters_{scale}_pd.json"), "w"), indent=1, default=str)


def _pd_eval_task(args):
    scale, key, hp, n_val = args
    name, design, n, seed = key
    s, run = R._run(scale, name, design, n, seed, n_val)
    rows = []
    for m in M.make_methods(hp, seed):
        if m.name in UNTUNED:
            continue
        r = E.score(m, run)
        rows.append(dict(scale=scale, window=name, region=s.region, design=design, n=n, seed=seed,
                         sigma=0.0, blunder=0, method=m.name,
                         n_interior=int(run["interior"].sum()), **r))
    return rows


def stage_pd_main(scale, pool, smoke=False):
    H = json.load(open(os.path.join(R.OUT, f"hyperparameters_{scale}_pd.json")))
    sink = R.Sink(os.path.join(R.OUT, f"main_{scale}_pd.csv"), ("window", "design", "n", "seed"))
    todo = []
    for k in R.test_keys(scale, smoke):
        if sink.has(k):
            continue
        hp = dict(H["selected_by_n"][str(k[2])]); hp["RFSI-RK"] = hp.get("RFSI", {})
        todo.append((scale, k, hp, R.CFG["validation"]["n_nodes"]))
    # longest runs first, so the pool ends evenly
    todo.sort(key=lambda t: -t[1][2])
    t0 = time.time()
    for i, rows in enumerate(pool.imap_unordered(_pd_eval_task, todo), 1):
        sink.write(rows)
        if i % 20 == 0 or i == len(todo):
            print(f"[pd main {scale}] {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["fine", "coarse"], default="coarse")
    ap.add_argument("--stage", choices=["ml", "pd_tune", "pd_main", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        R.OUT = os.path.join(R.ROOT, "results", "v2_smoke")
    os.makedirs(R.OUT, exist_ok=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        if a.stage in ("ml", "all"):
            stage_ml(a.scale, pool, a.smoke)
        if a.stage in ("pd_tune", "all"):
            stage_pd_tune(a.scale, pool, a.smoke)
        if a.stage in ("pd_main", "all"):
            stage_pd_main(a.scale, pool, a.smoke)


if __name__ == "__main__":
    main()
