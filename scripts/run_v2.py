"""Version-2 experiments (docs/protocol_v2.md).

Stages, run in this order for each scale (fine, coarse):
  tune      random search on development windows only; boundary rule; picks
            the reference method (best classical on development data)
  main      all methods on test windows: designs x densities x seeds
  noise     observation error at the middle density, smoothing re-tuned per level
  ablation  RFSI feature groups (fine scale)

Every stage writes rows as runs finish and skips runs already on disk, so an
interrupted job resumes where it stopped.

  python scripts/run_v2.py --scale fine --stage tune --workers 8
  python scripts/run_v2.py --scale fine --stage all --workers 8
  python scripts/run_v2.py --smoke
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, json, sys, time
import multiprocessing as mp
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
from src.v2 import surfaces as SF, sampling as S, methods as M, tuning as T, experiment as E

CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "experiment_v2.yaml")))
OUT = os.path.join(ROOT, "results", "v2")

_G = {}  # per-process cache: surfaces and curvature


def _surfaces(scale):
    if scale not in _G:
        surfs = SF.load_fine(os.path.join(ROOT, CFG["fine"]["data_dir"])) if scale == "fine" \
            else SF.load_coarse()
        sig = CFG[scale]["curvature_sigma_cells"]
        _G[scale] = {s.name: (s, S.profile_curvature(s.Z, s.dx, s.dy, sig)) for s in surfs}
    return _G[scale]


def _run(scale, name, design, n, seed, n_val, sigma=0.0, blunder=None):
    s, curv = _surfaces(scale)[name]
    return s, E.build_run(s, design, n, seed, n_val, curv, sigma, blunder)


class Sink:
    """Append-only CSV with resume support keyed on chosen columns."""
    def __init__(self, path, key):
        self.path, self.key = path, key
        self.done = set()
        if os.path.exists(path):
            with open(path) as f:
                for r in csv.DictReader(f):
                    self.done.add(tuple(r[k] for k in key))
        self._f = None

    def has(self, rowkey):
        return tuple(map(str, rowkey)) in self.done

    def write(self, rows):
        if not rows:
            return
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        for r in rows:
            self.done.add(tuple(str(r[k]) for k in self.key))


# ------------------------------------------------------------------- tune
def _tune_task(args):
    scale, family, ci, cfg, runs, n_val = args
    vals = []
    for (name, design, n, seed) in runs:
        s, run = _run(scale, name, design, n, seed, n_val)
        r = E.score(E.make_one(family, cfg, seed), run)
        vals.append(r["rmse_int"] if not r["failed"] else np.nan)
    vals = np.asarray(vals)
    return dict(family=family, config_id=ci, config=json.dumps(cfg),
                mean_rmse=float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan,
                geo_mean_rmse=float(np.exp(np.nanmean(np.log(vals)))) if np.isfinite(vals).any() else np.nan,
                n_failed=int(np.isnan(vals).sum()), n_runs=len(vals))


def dev_runs(scale, smoke=False):
    names = [k for k, (s, _) in _surfaces(scale).items() if s.role == "dev"]
    c = CFG[scale]
    ns = c["n_points"]; designs = c["designs"]
    if smoke:
        names, ns = names[:1], ns[:1]
    return [(nm, d, n, sd) for nm in names for d in designs for n in ns
            for sd in CFG["tuning"]["seeds"]]


def stage_tune(scale, pool, smoke=False, families=T.FAMILIES, n_val=None, tag="",
               fixed=None, only_params=None):
    """Random search per family. fixed: family -> base config (used when only
    some parameters are re-tuned); only_params: family -> list of names."""
    n_val = n_val or CFG["validation"]["n_nodes"]
    runs = dev_runs(scale, smoke)
    nconf = 2 if smoke else CFG["tuning"]["configs_per_family"]
    selected, log = {}, []
    path = os.path.join(OUT, f"tuning_{scale}{tag}.csv")
    sink = Sink(path, ("family", "round", "config_id"))
    for fam in families:
        space = T.SPACES[fam]
        if only_params and fam in only_params:
            space = {k: v for k, v in space.items() if k in only_params[fam]}
        for rnd in (0, 1):
            cfgs = T.configs(fam, nconf, seed=2026 + rnd, space=space)
            base = dict((fixed or {}).get(fam, {}))
            full = [{**base, **c} for c in cfgs]
            todo = [(scale, fam, i, c, runs, n_val) for i, c in enumerate(full)
                    if not sink.has((fam, rnd, i))]
            for row in pool.imap_unordered(_tune_task, todo):
                row["round"] = rnd; sink.write([row])
            rows = [r for r in csv.DictReader(open(path)) if r["family"] == fam and int(r["round"]) <= rnd]
            best = min(rows, key=lambda r: float(r["mean_rmse"]) if r["mean_rmse"] not in ("", "nan") else np.inf)
            bcfg = json.loads(best["config"])
            hits = T.boundary_hits({k: bcfg[k] for k in space}, space, CFG["tuning"]["boundary_fraction"])
            log.append(dict(family=fam, round=rnd, best=bcfg, mean_rmse=float(best["mean_rmse"]),
                            boundary=hits))
            if rnd == 0 and hits:
                space = T.extend(space, hits)
                log[-1]["extended_space"] = {k: list(map(str, v)) for k, v in space.items()}
                continue
            break
        selected[fam] = bcfg
    # Reference: classical method with the lowest development mean RMSE.
    cls = {}
    for fam in ("IDW", "TPS", "RST", "OK", "UK"):
        if fam in selected:
            cls[fam] = min(float(r["mean_rmse"]) for r in csv.DictReader(open(path))
                           if r["family"] == fam and r["mean_rmse"] not in ("", "nan"))
    if not tag:
        for fam, m in (("NN", M.NearestNeighbour()), ("TIN", M.TIN()), ("NatN", M.NaturalNeighbour())):
            vals = []
            for (name, design, n, seed) in runs:
                s, run = _run(scale, name, design, n, seed, n_val)
                r = E.score(m, run); vals.append(r["rmse_int"])
            cls[fam] = float(np.nanmean(vals))
    out = dict(scale=scale, selected=selected, classical_dev_mean_rmse=cls,
               reference=min(cls, key=cls.get) if cls else None, log=log,
               n_dev_runs=len(runs), configs_per_family=nconf)
    json.dump(out, open(os.path.join(OUT, f"hyperparameters_{scale}{tag}.json"), "w"),
              indent=1, default=str)
    return out


# ------------------------------------------------------------------- main
def _eval_task(args):
    scale, key, hp, n_val, sigma, blunder, variants = args
    name, design, n, seed = key[:4]
    s, run = _run(scale, name, design, n, seed, n_val, sigma, blunder)
    rows = []
    meths = _ablation_variants(hp)(seed) if variants == "ablation" else M.make_methods(hp, seed)
    for m in meths:
        r = E.score(m, run)
        rows.append(dict(scale=scale, window=name, region=s.region, design=design, n=n,
                         seed=seed, sigma=sigma, blunder=int(bool(blunder)),
                         method=m.name, n_interior=int(run["interior"].sum()), **r))
    return rows


def test_keys(scale, smoke=False):
    c = CFG[scale]
    names = [k for k, (s, _) in _surfaces(scale).items() if s.role == "test"]
    ns, seeds = c["n_points"], c["seeds"]
    if smoke:
        names, ns, seeds = names[:1], ns[:1], seeds[:1]
    return [(nm, d, n, sd) for nm in names for d in c["designs"] for n in ns for sd in seeds]


def stage_main(scale, pool, hp, smoke=False):
    sink = Sink(os.path.join(OUT, f"main_{scale}.csv"), ("window", "design", "n", "seed"))
    todo = [(scale, k, hp, CFG["validation"]["n_nodes"], 0.0, None, None)
            for k in test_keys(scale, smoke) if not sink.has(k)]
    t0 = time.time()
    for i, rows in enumerate(pool.imap_unordered(_eval_task, todo), 1):
        sink.write(rows)
        if i % 20 == 0 or i == len(todo):
            print(f"[main {scale}] {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)


def stage_noise(scale, pool, hp, smoke=False):
    nc = CFG["noise"]; c = nc[scale]
    levels = [(s, None) for s in c["sigma_m"]]
    if "blunder" in c:
        levels.append((c["blunder"]["sigma_m"], c["blunder"]))
    sink = Sink(os.path.join(OUT, f"noise_{scale}.csv"),
                ("window", "design", "n", "seed", "sigma", "blunder"))
    names = [k for k, (s, _) in _surfaces(scale).items() if s.role == "test"]
    seeds = nc["seeds"]
    if smoke:
        names, seeds, levels = names[:1], seeds[:1], levels[:2]
    for sigma, bl in levels:
        hp_l = retune_for_noise(scale, pool, hp, sigma, bl, smoke)
        todo = [(scale, (nm, d, c["n_points"], sd), hp_l, CFG["validation"]["n_nodes"], sigma, bl, None)
                for nm in names for d in nc["designs"] for sd in seeds
                if not sink.has((nm, d, c["n_points"], sd, sigma, int(bool(bl))))]
        for rows in pool.imap_unordered(_eval_task, todo):
            sink.write(rows)
        print(f"[noise {scale}] sigma={sigma} blunder={bool(bl)} done", flush=True)


def _noise_tune_task(args):
    scale, fam, cfg, runs, n_val, sigma, bl = args
    vals = []
    for (name, design, n, seed) in runs:
        s, run = _run(scale, name, design, n, seed, n_val, sigma, bl)
        r = E.score(E.make_one(fam, cfg, seed), run)
        vals.append(r["rmse_int"])
    return fam, cfg, float(np.nanmean(vals))


def retune_for_noise(scale, pool, hp, sigma, bl, smoke=False):
    """Re-tune the smoothing-type parameters at this error level on development
    windows (protocol_v2, Section 5); every other parameter stays as tuned."""
    path = os.path.join(OUT, f"hyperparameters_{scale}_noise.json")
    store = json.load(open(path)) if os.path.exists(path) else {}
    key = f"{sigma}|{int(bool(bl))}"
    if key in store:
        return store[key]["hp"]
    nc = CFG["noise"]; c = nc[scale]
    names = [k for k, (s, _) in _surfaces(scale).items() if s.role == "dev"]
    runs = [(nm, d, c["n_points"], 0) for nm in names for d in nc["designs"]]
    if smoke:
        runs = runs[:1]
    nconf = 2 if smoke else CFG["tuning"]["configs_per_family"]
    hp_l = json.loads(json.dumps(hp)); detail = {}
    for fam, params in nc["retuned"].items():
        space = {k: v for k, v in T.SPACES[fam].items() if k in params}
        cfgs = [{**hp.get(fam, {}), **cc} for cc in T.configs(fam, nconf, 3030, space)]
        cfgs.append(dict(hp.get(fam, {})))  # the noise-free choice competes too
        res = list(pool.imap_unordered(_noise_tune_task,
                                       [(scale, fam, cf, runs, CFG["validation"]["n_nodes"], sigma, bl)
                                        for cf in cfgs]))
        bf, bc, bv = min(res, key=lambda t: t[2])
        hp_l[fam] = bc; detail[fam] = dict(config=bc, dev_mean_rmse=bv)
    if "RFSI" in hp_l:
        hp_l["RFSI-RK"] = hp_l["RFSI"]
    store[key] = dict(hp=hp_l, detail=detail)
    json.dump(store, open(path, "w"), indent=1)
    return hp_l


# --------------------------------------------------------------- ablation
def _ablation_variants(hp):
    base = tuple(CFG["ablation"]["base"]); cand = CFG["ablation"]["candidates"]
    full = base + tuple(cand)
    rf = dict(hp.get("RFSI", {}))
    sets = {"original": base, "full": full}
    for g in cand:
        sets[f"original+{g}"] = base + (g,)
        sets[f"full-{g}"] = tuple(x for x in full if x != g)
    for g in base:
        sets[f"full-{g}"] = tuple(x for x in full if x != g)

    def build(seed):
        out = []
        for nm, groups in sets.items():
            m = M.RFModel(name=f"RFSI[{nm}]", groups=groups, seed=seed, **rf)
            out.append(m)
        return out
    return build


def stage_ablation(pool, hp, smoke=False):
    a = CFG["ablation"]; scale = a["scale"]
    names = [k for k, (s, _) in _surfaces(scale).items() if s.role == "test"]
    seeds = a["seeds"]
    if smoke:
        names, seeds = names[:1], seeds[:1]
    sink = Sink(os.path.join(OUT, f"ablation_{scale}.csv"), ("window", "design", "n", "seed"))
    todo = [(scale, (nm, d, a["n_points"], sd), hp, CFG["validation"]["n_nodes"], 0.0, None, "ablation")
            for nm in names for d in a["designs"] for sd in seeds
            if not sink.has((nm, d, a["n_points"], sd))]
    for rows in pool.imap_unordered(_eval_task, todo):
        sink.write(rows)


# ------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["fine", "coarse"], default="coarse")
    ap.add_argument("--stage", choices=["tune", "main", "noise", "ablation", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.smoke:
        OUT = os.path.join(ROOT, "results", "v2_smoke")
    os.makedirs(OUT, exist_ok=True)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        hpath = os.path.join(OUT, f"hyperparameters_{args.scale}.json")
        if args.stage in ("tune", "all") and not os.path.exists(hpath):
            t0 = time.time(); stage_tune(args.scale, pool, args.smoke)
            print(f"[tune {args.scale}] {time.time() - t0:.0f} s", flush=True)
        if args.stage == "tune":
            return
        H = json.load(open(hpath)); hp = dict(H["selected"]); hp["RFSI-RK"] = hp.get("RFSI", {})
        print(f"[{args.scale}] reference method: {H['reference']}", flush=True)
        if args.stage in ("main", "all"):
            stage_main(args.scale, pool, hp, args.smoke)
        if args.stage in ("noise", "all"):
            stage_noise(args.scale, pool, hp, args.smoke)
        if args.stage in ("ablation", "all") and args.scale == CFG["ablation"]["scale"]:
            stage_ablation(pool, hp, args.smoke)


if __name__ == "__main__":
    main()
