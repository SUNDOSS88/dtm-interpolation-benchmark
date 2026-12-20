"""Protocol amendment A2 (docs/protocol_v2.md): corrected thin-plate-spline
smoothing, a GCV-tuned thin-plate spline, and two learners that predict the
residual from a local IDW surface. Only these four methods are (re)run; all
other methods keep the results of scripts/run_v2.py, because every run uses
the same sample and validation nodes whatever the method.

  python scripts/run_v2_a2.py --scale fine --stage all --workers 8

Writes results/v2/{tuning,main,noise}_<scale>_a2.csv and
hyperparameters_<scale>_a2.json / hyperparameters_<scale>_noise_a2.json.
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
from src.v2 import methods as M, tuning as T, experiment as E  # noqa: E402

A2_TUNED = ("TPS", "RFSI-res", "LGBM-res")
A2_RETUNED_NOISE = {"TPS": ["smoothing"], "RFSI-res": ["min_samples_leaf"],
                    "LGBM-res": ["min_child_samples"]}


def _a2_eval_task(args):
    scale, key, hp, n_val, sigma, blunder = args
    name, design, n, seed = key
    s, run = R._run(scale, name, design, n, seed, n_val, sigma, blunder)
    rows = []
    for m in M.make_methods(hp, seed):
        if m.name not in M.A2_METHODS:
            continue
        r = E.score(m, run)
        rows.append(dict(scale=scale, window=name, region=s.region, design=design, n=n, seed=seed,
                         sigma=sigma, blunder=int(bool(blunder)), method=m.name,
                         n_interior=int(run["interior"].sum()), **r))
    return rows


def _gcv_dev_task(args):
    scale, key, n_val = args
    s, run = R._run(scale, *key, n_val)
    return E.score(M.TPSGCV(), run)["rmse_int"]


def stage_tune(scale, pool, smoke=False):
    out = R.stage_tune(scale, pool, smoke, families=A2_TUNED, tag="_a2")
    H0 = json.load(open(os.path.join(R.OUT, f"hyperparameters_{scale}.json")))
    runs = R.dev_runs(scale, smoke)
    gcv = list(pool.imap(_gcv_dev_task, [(scale, k, R.CFG["validation"]["n_nodes"]) for k in runs]))
    cls = dict(H0["classical_dev_mean_rmse"])
    cls["TPS"] = out["classical_dev_mean_rmse"]["TPS"]
    cls["TPS-GCV"] = float(np.nanmean(gcv))
    sel = dict(H0["selected"]); sel.update(out["selected"])
    res = dict(scale=scale, selected=sel, classical_dev_mean_rmse=cls,
               reference=min(cls, key=cls.get), log=out["log"], n_dev_runs=len(runs),
               configs_per_family=out["configs_per_family"], replaced_from="hyperparameters_%s.json" % scale)
    json.dump(res, open(os.path.join(R.OUT, f"hyperparameters_{scale}_a2.json"), "w"), indent=1, default=str)
    return res


def stage_main(scale, pool, hp, smoke=False):
    sink = R.Sink(os.path.join(R.OUT, f"main_{scale}_a2.csv"), ("window", "design", "n", "seed"))
    todo = [(scale, k, hp, R.CFG["validation"]["n_nodes"], 0.0, None)
            for k in R.test_keys(scale, smoke) if not sink.has(k)]
    t0 = time.time()
    for i, rows in enumerate(pool.imap_unordered(_a2_eval_task, todo), 1):
        sink.write(rows)
        if i % 20 == 0 or i == len(todo):
            print(f"[a2 main {scale}] {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)


def retune(scale, pool, hp, sigma, bl, smoke=False):
    path = os.path.join(R.OUT, f"hyperparameters_{scale}_noise_a2.json")
    store = json.load(open(path)) if os.path.exists(path) else {}
    key = f"{sigma}|{int(bool(bl))}"
    if key in store:
        return store[key]["hp"]
    nc = R.CFG["noise"]; c = nc[scale]
    names = [k for k, (s, _) in R._surfaces(scale).items() if s.role == "dev"]
    runs = [(nm, d, c["n_points"], 0) for nm in names for d in nc["designs"]]
    if smoke:
        runs = runs[:1]
    nconf = 2 if smoke else R.CFG["tuning"]["configs_per_family"]
    hp_l = json.loads(json.dumps(hp)); detail = {}
    for fam, params in A2_RETUNED_NOISE.items():
        space = {k: v for k, v in T.SPACES[fam].items() if k in params}
        cfgs = [{**hp.get(fam, {}), **cc} for cc in T.configs(fam, nconf, 3030, space)]
        cfgs.append(dict(hp.get(fam, {})))
        res = list(pool.imap_unordered(R._noise_tune_task,
                                       [(scale, fam, cf, runs, R.CFG["validation"]["n_nodes"], sigma, bl)
                                        for cf in cfgs]))
        bf, bc, bv = min(res, key=lambda t: t[2])
        hp_l[fam] = bc; detail[fam] = dict(config=bc, dev_mean_rmse=bv)
    store[key] = dict(hp=hp_l, detail=detail)
    json.dump(store, open(path, "w"), indent=1)
    return hp_l


def stage_noise(scale, pool, hp, smoke=False):
    nc = R.CFG["noise"]; c = nc[scale]
    levels = [(s, None) for s in c["sigma_m"]]
    if "blunder" in c:
        levels.append((c["blunder"]["sigma_m"], c["blunder"]))
    sink = R.Sink(os.path.join(R.OUT, f"noise_{scale}_a2.csv"),
                  ("window", "design", "n", "seed", "sigma", "blunder"))
    names = [k for k, (s, _) in R._surfaces(scale).items() if s.role == "test"]
    seeds = nc["seeds"]
    if smoke:
        names, seeds, levels = names[:1], seeds[:1], levels[:2]
    for sigma, bl in levels:
        hp_l = retune(scale, pool, hp, sigma, bl, smoke)
        todo = [(scale, (nm, d, c["n_points"], sd), hp_l, R.CFG["validation"]["n_nodes"], sigma, bl)
                for nm in names for d in nc["designs"] for sd in seeds
                if not sink.has((nm, d, c["n_points"], sd, sigma, int(bool(bl))))]
        for rows in pool.imap_unordered(_a2_eval_task, todo):
            sink.write(rows)
        print(f"[a2 noise {scale}] sigma={sigma} blunder={bool(bl)} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["fine", "coarse"], default="coarse")
    ap.add_argument("--stage", choices=["tune", "main", "noise", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        R.OUT = os.path.join(R.ROOT, "results", "v2_smoke")
    os.makedirs(R.OUT, exist_ok=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        hpath = os.path.join(R.OUT, f"hyperparameters_{a.scale}_a2.json")
        if a.stage in ("tune", "all") and not os.path.exists(hpath):
            t0 = time.time(); stage_tune(a.scale, pool, a.smoke)
            print(f"[a2 tune {a.scale}] {time.time() - t0:.0f} s", flush=True)
        if a.stage == "tune":
            return
        H = json.load(open(hpath)); hp = dict(H["selected"]); hp["RFSI-RK"] = hp.get("RFSI", {})
        print(f"[a2 {a.scale}] reference method: {H['reference']}", flush=True)
        if a.stage in ("main", "all"):
            stage_main(a.scale, pool, hp, a.smoke)
        if a.stage in ("noise", "all"):
            stage_noise(a.scale, pool, hp, a.smoke)


if __name__ == "__main__":
    main()
