"""Protocol amendment A4 (docs/protocol_v2.md).

1. Per-sample tuning of the residual learners: RFSI-res-CV and LGBM-res-CV
   choose, for each sample, among the six best configurations of the
   development search by spatial cross-validation on the sample itself.
2. Learners that correct a thin-plate spline: RFSI-tps and LGBM-tps predict
   the residual from a cross-fitted TPS-GCV surface; RFSI-stack receives the
   TPS-GCV prediction as an extra feature. They use the hyperparameters
   selected for RFSI-res and LGBM-res.

All other results are unchanged: every run uses the same sample and
validation nodes whatever the method.

  python scripts/run_v2_a4.py --scale fine --workers 8

Writes results/v2/main_<scale>_a4.csv and results/v2/a4_candidates_<scale>.json.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, json, sys, time
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R  # noqa: E402
from src.v2 import methods as M, experiment as E  # noqa: E402

N_CAND = 6


def candidates(scale):
    """The N_CAND configurations with the lowest development mean RMSE in the
    (amendment A2) search of each residual learner."""
    rows = list(csv.DictReader(open(os.path.join(R.OUT, f"tuning_{scale}_a2.csv"))))
    out = {}
    for fam in ("RFSI-res", "LGBM-res"):
        r = [x for x in rows if x["family"] == fam and x["mean_rmse"] not in ("", "nan")]
        r.sort(key=lambda x: float(x["mean_rmse"]))
        seen, cands = set(), []
        for x in r:
            if x["config"] not in seen:
                seen.add(x["config"]); cands.append(json.loads(x["config"]))
            if len(cands) == N_CAND:
                break
        out[fam] = cands
    return out


def methods(hp, cands, seed):
    rf = dict(hp["RFSI-res"]); lg = dict(hp["LGBM-res"])
    return [
        M.CVTuned(lambda c: M.RFModel(name="RFSI-res", residual_target=True, seed=seed, **c),
                  cands["RFSI-res"], "RFSI-res-CV", seed=seed),
        M.CVTuned(lambda c: M.LGBMModel(residual_target=True, seed=seed, **c),
                  cands["LGBM-res"], "LGBM-res-CV", seed=seed),
        M.RFModel(name="RFSI-tps", residual_target=True, base="tps", seed=seed, **rf),
        M.LGBMModel(name="LGBM-tps", residual_target=True, base="tps", seed=seed, **lg),
        M.RFModel(name="RFSI-stack", stack=True, seed=seed, **rf),
    ]


def _task(args):
    scale, key, hp, cands, n_val = args
    name, design, n, seed = key
    s, run = R._run(scale, name, design, n, seed, n_val)
    rows = []
    for m in methods(hp, cands, seed):
        r = E.score(m, run)
        rows.append(dict(scale=scale, window=name, region=s.region, design=design, n=n, seed=seed,
                         sigma=0.0, blunder=0, method=m.name, n_interior=int(run["interior"].sum()),
                         choice=getattr(m, "choice_", ""), **r))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["fine", "coarse"], default="coarse")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    H = json.load(open(os.path.join(R.OUT, f"hyperparameters_{a.scale}_a2.json")))
    hp = H["selected"]; cands = candidates(a.scale)
    if a.smoke:
        R.OUT = os.path.join(R.ROOT, "results", "v2_smoke"); os.makedirs(R.OUT, exist_ok=True)
    json.dump(cands, open(os.path.join(R.OUT, f"a4_candidates_{a.scale}.json"), "w"), indent=1)
    sink = R.Sink(os.path.join(R.OUT, f"main_{a.scale}_a4.csv"), ("window", "design", "n", "seed"))
    todo = [(a.scale, k, hp, cands, R.CFG["validation"]["n_nodes"])
            for k in R.test_keys(a.scale, a.smoke) if not sink.has(k)]
    todo.sort(key=lambda t: -t[1][2])
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(_task, todo), 1):
            sink.write(rows)
            if i % 20 == 0 or i == len(todo):
                print(f"[a4 {a.scale}] {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
