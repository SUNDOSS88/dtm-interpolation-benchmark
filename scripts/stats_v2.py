"""Version-2 statistics (docs/protocol_v2.md, Section 7).

Reads results/v2/{main,noise,ablation}_*.csv and writes
results/v2/stats/*.csv and stats_summary.json.

  python scripts/stats_v2.py
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "v2")
OUT = os.path.join(RES, "stats")
os.makedirs(OUT, exist_ok=True)

CLASSICAL = ["NN", "TIN", "NatN", "IDW", "TPS", "TPS-GCV", "RST", "OK", "UK"]
ML = ["GP", "RF-XY", "RFSI", "LGBM", "RFSI-RK", "RFSI-res", "LGBM-res"]
A2 = ["TPS", "TPS-GCV", "RFSI-res", "LGBM-res"]   # rerun under amendment A2
N_PERM = 10000
KEY = ["window", "region", "design", "n", "seed"]
N_BOOT = 2000


def merge_a2(d, path, keys):
    """Replace the amended methods by their amendment-A2 results."""
    if not os.path.exists(path):
        return d
    a = pd.read_csv(path).drop_duplicates(keys + ["method"])
    return pd.concat([d[~d.method.isin(A2)], a], ignore_index=True)


def load_main():
    parts = []
    for sc in ("fine", "coarse"):
        d = pd.read_csv(os.path.join(RES, f"main_{sc}.csv"))
        d = d.drop_duplicates(KEY + ["method"])
        d = merge_a2(d, os.path.join(RES, f"main_{sc}_a2.csv"), KEY)
        d["resolution"] = sc
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["log_rmse"] = np.log(d["rmse_int"])
    d["wid"] = d["resolution"] + ":" + d["window"].astype(str)
    return d


def reference(sc):
    p = os.path.join(RES, f"hyperparameters_{sc}_a2.json")
    if not os.path.exists(p):
        p = os.path.join(RES, f"hyperparameters_{sc}.json")
    return json.load(open(p))["reference"]


def window_log_ratios(d, ref):
    """Mean over runs of log(RMSE_method / RMSE_ref), one value per window."""
    w = d.pivot_table(index=KEY, columns="method", values="log_rmse")
    lr = w.sub(w[ref], axis=0)
    return lr.groupby(level="window").mean()


def cluster_bootstrap(winlr, seed=2026):
    rng = np.random.default_rng(seed)
    W = winlr.values; k = len(W)
    idx = rng.integers(0, k, size=(N_BOOT, k))
    boot = W[idx].mean(axis=1)                      # N_BOOT x methods
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"ratio": np.exp(W.mean(0)), "ci_low": np.exp(lo), "ci_high": np.exp(hi)},
                        index=winlr.columns)


def wilcoxon_holm(winlr, ref, methods):
    rows = []
    for m in [m for m in methods if m in winlr.columns]:
        x = winlr[m].values
        if np.allclose(x, 0):
            continue
        r = stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided")
        nz = x[x != 0]; rk = stats.rankdata(np.abs(nz))
        rbc = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()   # matched-pairs rank-biserial
        rows.append(dict(method=m, n_windows=len(x), median_ratio=float(np.exp(np.median(x))),
                         win_rate=float((x < 0).mean()), W=float(r.statistic), p=float(r.pvalue),
                         rank_biserial=float(rbc)))
    t = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(t); adj = np.minimum(1, (m - np.arange(m)) * t["p"].values)
    t["p_holm"] = np.maximum.accumulate(adj)
    return t


def mixed_models(d):
    import statsmodels.formula.api as smf
    d = d.copy()
    present = set(d["method"])
    d["method"] = pd.Categorical(d["method"], categories=["TPS"] + [m for m in CLASSICAL + ML
                                                                  if m != "TPS" and m in present])
    d["logn_c"] = np.log(d["n"]) - np.log(d["n"]).groupby(d["resolution"]).transform("mean")
    vc = {"window": "0 + C(wid)"}
    base = "log_rmse ~ C(method) + C(design) + logn_c + C(resolution)"
    full = base + " + C(method):C(resolution) + C(method):C(design) + C(method):logn_c"
    fit = lambda f: smf.mixedlm(f, d, groups=d["region"], re_formula="1", vc_formula=vc).fit(
        reml=False, method="lbfgs")
    m_full = fit(full)
    m_nores = fit(base + " + C(method):C(design) + C(method):logn_c")
    lr = 2 * (m_full.llf - m_nores.llf); df = len(m_full.fe_params) - len(m_nores.fe_params)
    rq2_res = dict(LR=float(lr), df=int(df), p=float(stats.chi2.sf(lr, df)))
    # fine data: method x terrain class (region)
    f = d[d.resolution == "fine"].copy()
    fitf = lambda fo: smf.mixedlm(fo, f, groups=f["region"], re_formula="1", vc_formula=vc).fit(
        reml=False, method="lbfgs")
    bf = "log_rmse ~ C(method) + C(design) + logn_c + C(region) + C(method):C(design) + C(method):logn_c"
    mt1 = fitf(bf + " + C(method):C(region)"); mt0 = fitf(bf)
    lr2 = 2 * (mt1.llf - mt0.llf); df2 = len(mt1.fe_params) - len(mt0.fe_params)
    rq2_terrain = dict(LR=float(lr2), df=int(df2), p=float(stats.chi2.sf(lr2, df2)))
    # method ratios to TPS at each resolution (design and density at reference/centre)
    fe = m_full.fe_params; cov = m_full.cov_params().loc[fe.index, fe.index]
    rows = []
    for res in ("coarse", "fine"):
        for m in d["method"].cat.categories[1:]:
            names = [f"C(method)[T.{m}]"]
            if res == "fine":
                names.append(f"C(method)[T.{m}]:C(resolution)[T.fine]")
            names = [n for n in names if n in fe.index]
            c = np.zeros(len(fe)); c[[fe.index.get_loc(n) for n in names]] = 1
            est = float(c @ fe.values); se = float(np.sqrt(c @ cov.values @ c))
            rows.append(dict(resolution=res, method=m, ratio=np.exp(est),
                             ci_low=np.exp(est - 1.96 * se), ci_high=np.exp(est + 1.96 * se)))
    ratios = pd.DataFrame(rows)
    return ratios, rq2_res, rq2_terrain, dict(llf=float(m_full.llf), n_obs=int(m_full.nobs),
                                               converged=bool(m_full.converged),
                                               region_var=float(np.asarray(m_full.cov_re).ravel()[0]),
                                               window_var=float(np.asarray(m_full.vcomp).ravel()[0]))


def window_permutation_tests(d, seed=2026):
    """Interaction tests with the window as unit: window-level log ratios to
    the reference, labels permuted across windows (N_PERM permutations)."""
    rng = np.random.default_rng(seed)
    out = {}
    # method x terrain (fine): between-landscape sum of squares, summed over methods
    sub = d[d.resolution == "fine"]
    lr = window_log_ratios(sub, reference("fine"))
    lr = lr.drop(columns=[reference("fine")])
    reg = sub.drop_duplicates("window").set_index("window").loc[lr.index, "region"].values
    def ss(labels):
        X = lr.values; tot = 0.0
        for g in np.unique(labels):
            m = X[labels == g].mean(0) - X.mean(0); tot += (labels == g).sum() * (m ** 2).sum()
        return tot
    obs = ss(reg); perm = np.array([ss(rng.permutation(reg)) for _ in range(N_PERM)])
    out["method_x_terrain_fine"] = dict(n_windows=int(len(lr)), stat=float(obs),
                                        p=float((1 + (perm >= obs).sum()) / (1 + N_PERM)))
    # method x resolution: difference in mean window-level log ratios, methods common to both
    lf = window_log_ratios(d[d.resolution == "fine"], reference("fine"))
    lc = window_log_ratios(d[d.resolution == "coarse"], reference("coarse"))
    cols = [c for c in lf.columns if c in lc.columns and c not in (reference("fine"), reference("coarse"))]
    X = np.vstack([lf[cols].values, lc[cols].values]); lab = np.r_[np.zeros(len(lf)), np.ones(len(lc))]
    st = lambda l: float(((X[l == 0].mean(0) - X[l == 1].mean(0)) ** 2).sum())
    obs = st(lab); perm = np.array([st(rng.permutation(lab)) for _ in range(N_PERM)])
    out["method_x_resolution"] = dict(n_windows=int(len(X)), stat=obs,
                                      p=float((1 + (perm >= obs).sum()) / (1 + N_PERM)),
                                      note="reference may differ between resolutions" if reference("fine") != reference("coarse") else "")
    return out


def secondary_outcomes(d):
    rows = []
    for sc in ("fine", "coarse"):
        sub = d[d.resolution == sc]; ref = reference(sc)
        for met in ("rmse_all", "mae_int", "p95_int"):
            w = sub.pivot_table(index=KEY, columns="method", values=met)
            lr = np.log(w).sub(np.log(w[ref]), axis=0).groupby(level="window").mean()
            cb = cluster_bootstrap(lr)
            for m in cb.index:
                rows.append(dict(resolution=sc, metric=met, method=m, ratio=cb.loc[m, "ratio"],
                                 ci_low=cb.loc[m, "ci_low"], ci_high=cb.loc[m, "ci_high"]))
        me = sub.groupby("method")["me_int"].agg(["mean", "median"])
        for m, r in me.iterrows():
            rows.append(dict(resolution=sc, metric="me_int_m", method=m, ratio=r["mean"],
                             ci_low=np.nan, ci_high=np.nan))
    return pd.DataFrame(rows)


def landscape_bootstrap(d, seed=2026):
    """Two-stage bootstrap on lidar: resample landscapes, then windows within them."""
    f = d[d.resolution == "fine"]
    lr = window_log_ratios(f, reference("fine"))
    reg = f.drop_duplicates("window").set_index("window").loc[lr.index, "region"].values
    groups = {r: lr.values[reg == r] for r in np.unique(reg)}
    keys = list(groups); rng = np.random.default_rng(seed); B = []
    for _ in range(N_BOOT):
        rs = rng.choice(keys, len(keys), replace=True)
        B.append(np.concatenate([groups[r][rng.integers(0, len(groups[r]), len(groups[r]))] for r in rs]).mean(0))
    lo, hi = np.percentile(np.array(B), [2.5, 97.5], axis=0)
    return pd.DataFrame({"ratio": np.exp(lr.mean().values), "ci_low": np.exp(lo), "ci_high": np.exp(hi)},
                        index=lr.columns)


def sensitivity_without(d, region="lowland_NL"):
    sub = d[(d.resolution == "fine") & (d.region != region)]
    cb = cluster_bootstrap(window_log_ratios(sub, reference("fine")))
    cb["excluded"] = region
    return cb.reset_index()


def noise_summary():
    rows = []
    for sc in ("fine", "coarse"):
        p = os.path.join(RES, f"noise_{sc}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p).drop_duplicates(KEY + ["sigma", "blunder", "method"])
        d = merge_a2(d, os.path.join(RES, f"noise_{sc}_a2.csv"), KEY + ["sigma", "blunder"])
        d["log_rmse"] = np.log(d["rmse_int"])
        ref = reference(sc)
        for (s, b), g in d.groupby(["sigma", "blunder"]):
            w = g.pivot_table(index=KEY, columns="method", values="log_rmse")
            lr = w.sub(w[ref], axis=0).groupby(level="window").mean()
            cb = cluster_bootstrap(lr)
            for m in cb.index:
                rows.append(dict(resolution=sc, sigma=s, blunder=b, method=m,
                                 rmse_mean=float(g.loc[g.method == m, "rmse_int"].mean()),
                                 ratio=cb.loc[m, "ratio"], ci_low=cb.loc[m, "ci_low"],
                                 ci_high=cb.loc[m, "ci_high"]))
    return pd.DataFrame(rows)


def ablation_summary():
    p = os.path.join(RES, "ablation_fine.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    d = pd.read_csv(p).drop_duplicates(KEY + ["method"])
    d["log_rmse"] = np.log(d["rmse_int"])
    w = d.pivot_table(index=KEY, columns="method", values="log_rmse")
    base = "RFSI[original]"
    lr = w.sub(w[base], axis=0).groupby(level="window").mean()
    cb = cluster_bootstrap(lr)
    cb["rmse_mean"] = d.groupby("method")["rmse_int"].mean()
    return cb.reset_index().rename(columns={"index": "variant", "method": "variant"})


A3 = ["OK-ML", "UK-REML"]   # added under amendment A3 (sensitivity analyses)


def a3_kriging(d):
    """Per-run ML/REML kriging against the reference, all runs and by density."""
    rows, tests = [], []
    for sc in ("fine", "coarse"):
        p = os.path.join(RES, f"main_{sc}_a3.csv")
        if not os.path.exists(p):
            continue
        a = pd.read_csv(p).drop_duplicates(KEY + ["method"])
        a["log_rmse"] = np.log(a["rmse_int"])
        ref = reference(sc); sub = d[d.resolution == sc]
        keep = [ref, "OK", "UK", "GP"]
        both = pd.concat([sub[sub.method.isin(keep)][a.columns.intersection(sub.columns)],
                          a[a.columns.intersection(sub.columns)]], ignore_index=True)
        for label, g in [("all", both)] + [(str(n), gn) for n, gn in both.groupby("n")]:
            cb = cluster_bootstrap(window_log_ratios(g, ref))
            cb = cb.loc[[m for m in A3 + ["OK", "UK", "GP"] if m in cb.index]]
            cb["resolution"] = sc; cb["reference"] = ref; cb["n"] = label
            rows.append(cb.reset_index())
        wx = wilcoxon_holm(window_log_ratios(both, ref), ref, A3); wx["resolution"] = sc
        tests.append(wx)
        fam = a.groupby("method").family_sel.value_counts(normalize=True).rename("share").reset_index()
        fam["resolution"] = sc; tests.append(fam)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.concat(tests, ignore_index=True) if tests else pd.DataFrame())


def per_density_tuning(d):
    """Ratios to the reference when every tuned method uses the hyperparameters
    chosen at the test run's own density."""
    rows = []
    for sc in ("fine", "coarse"):
        p = os.path.join(RES, f"main_{sc}_pd.csv")
        if not os.path.exists(p):
            continue
        a = pd.read_csv(p).drop_duplicates(KEY + ["method"]); a["log_rmse"] = np.log(a["rmse_int"])
        sub = d[d.resolution == sc]
        cols = a.columns.intersection(sub.columns)
        pdv = pd.concat([sub[~sub.method.isin(a.method.unique())][cols], a[cols]], ignore_index=True)
        ref = reference(sc)
        for variant, g0 in (("pooled tuning", sub[cols]), ("density-specific tuning", pdv)):
            for label, g in [("all", g0)] + [(str(n), gn) for n, gn in g0.groupby("n")]:
                cb = cluster_bootstrap(window_log_ratios(g, ref))
                cb["resolution"] = sc; cb["reference"] = ref; cb["variant"] = variant; cb["n"] = label
                rows.append(cb.reset_index())
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()



def _a3_merged(d, sc):
    p = os.path.join(RES, f"main_{sc}_a3.csv")
    sub = d[d.resolution == sc]
    if not os.path.exists(p):
        return sub
    a = pd.read_csv(p).drop_duplicates(KEY + ["method"]); a["log_rmse"] = np.log(a["rmse_int"])
    return pd.concat([sub, a[a.columns.intersection(sub.columns)]], ignore_index=True)


def equivalence_intervals(d, margin=0.05, seed=2026):
    """90% cluster-bootstrap intervals of the ratio to the reference for the
    methods close to it, against an equivalence margin of +/- margin (TOST
    logic: equivalent when the whole 90% interval lies inside the margin)."""
    rows = []
    for sc in ("fine", "coarse"):
        g = _a3_merged(d, sc); ref = reference(sc)
        lr = window_log_ratios(g, ref)
        rng = np.random.default_rng(seed); W = lr.values; k = len(W)
        boot = W[rng.integers(0, k, size=(N_BOOT, k))].mean(axis=1)
        lo, hi = np.percentile(boot, [5, 95], axis=0)
        for j, m in enumerate(lr.columns):
            if m == ref:
                continue
            r, l, h = np.exp(W[:, j].mean()), np.exp(lo[j]), np.exp(hi[j])
            if r < 1.10:
                rows.append(dict(resolution=sc, reference=ref, method=m, ratio=r, ci90_low=l, ci90_high=h,
                                 margin=margin, equivalent=bool(l > 1 - margin and h < 1 + margin)))
    return pd.DataFrame(rows)


def landscape_sign_tests(d):
    """Landscape-level check (lidar): per landscape, mean window log ratio to
    the reference; exact two-sided sign test over the six landscapes."""
    g = _a3_merged(d, "fine"); ref = reference("fine")
    lr = window_log_ratios(g, ref)
    reg = g.drop_duplicates("window").set_index("window")["region"]
    L = lr.groupby(reg.reindex(lr.index).values).mean()
    rows = []
    for m in L.columns:
        if m == ref:
            continue
        x = L[m].values; nz = x[x != 0]
        worse = int((nz > 0).sum()); n = len(nz)
        p = float(stats.binomtest(worse, n, 0.5).pvalue) if n else np.nan
        rows.append(dict(method=m, landscapes_worse=worse, landscapes=n, p_sign=p,
                         ratio_by_landscape=json.dumps({k: round(float(np.exp(v)), 3) for k, v in L[m].items()})))
    return pd.DataFrame(rows).sort_values("p_sign")


def without_lowland_all(d):
    rows = []
    g = _a3_merged(d, "fine"); g = g[g.region != "lowland_NL"]; ref = reference("fine")
    cb = cluster_bootstrap(window_log_ratios(g, ref)); cb["reference"] = ref
    return cb.reset_index()


def absolute_summaries(d):
    """Median interior RMSE (m) by landscape and method (lidar), median RMSE
    of the reference by density, and median fit+predict time at the largest
    density, so that absolute values quoted in the text are traceable."""
    out = {}
    g = _a3_merged(d, "fine")
    out["median_rmse_by_region_m"] = g.groupby(["region", "method"]).rmse_int.median().unstack().round(4)
    ref = reference("fine")
    out["median_ref_rmse_by_n_m"] = g[g.method == ref].groupby("n").rmse_int.median().round(4).to_frame(ref)
    gg = g[g.n == g.n.max()].copy(); gg["t"] = gg.fit_s + gg.predict_s
    out["median_time_s_at_max_n"] = gg.groupby("method").t.median().round(2).to_frame("seconds")
    return out


def pre_amendment_table(seed=2026):
    """The comparison as specified before amendment A2: original method set,
    original reference (hyperparameters_<scale>.json), original TPS."""
    rows = []
    for sc in ("fine", "coarse"):
        d = pd.read_csv(os.path.join(RES, f"main_{sc}.csv")).drop_duplicates(KEY + ["method"])
        d = d[~d.method.isin(["TPS-GCV", "RFSI-res", "LGBM-res"])]
        d["log_rmse"] = np.log(d["rmse_int"])
        ref = json.load(open(os.path.join(RES, f"hyperparameters_{sc}.json")))["reference"]
        cb = cluster_bootstrap(window_log_ratios(d, ref)); cb["resolution"] = sc; cb["reference"] = ref
        rows.append(cb.reset_index())
    return pd.concat(rows, ignore_index=True)



A4 = ["RFSI-res-CV", "LGBM-res-CV", "RFSI-tps", "LGBM-tps", "RFSI-stack"]


def a4_learners(d):
    """Amendment A4: per-sample-tuned and spline-based learners against the
    reference, with the original residual learners for comparison."""
    rows, tests = [], []
    for sc in ("fine", "coarse"):
        p = os.path.join(RES, f"main_{sc}_a4.csv")
        if not os.path.exists(p):
            continue
        a = pd.read_csv(p).drop_duplicates(KEY + ["method"]); a["log_rmse"] = np.log(a["rmse_int"])
        ref = reference(sc); sub = d[d.resolution == sc]
        cols = a.columns.intersection(sub.columns)
        both = pd.concat([sub[sub.method.isin([ref, "RFSI-res", "LGBM-res"])][cols], a[cols]], ignore_index=True)
        for label, g in [("all", both)] + [(str(n), gn) for n, gn in both.groupby("n")]:
            cb = cluster_bootstrap(window_log_ratios(g, ref))
            cb = cb.loc[[m for m in A4 + ["RFSI-res", "LGBM-res"] if m in cb.index]]
            cb["resolution"] = sc; cb["reference"] = ref; cb["n"] = label
            rows.append(cb.reset_index())
        lr = window_log_ratios(both, ref)
        wx = wilcoxon_holm(lr, ref, A4); wx["resolution"] = sc; tests.append(wx)
        if sc == "fine":
            reg = both.drop_duplicates("window").set_index("window")["region"]
            L = lr.groupby(reg.reindex(lr.index).values).mean()
            for m in [m for m in A4 if m in L.columns]:
                x = L[m].values
                tests.append(pd.DataFrame([dict(method=m, resolution=sc, landscapes_worse=int((x > 0).sum()),
                                                landscapes=len(x),
                                                ratio_by_landscape=json.dumps({k: round(float(np.exp(v)), 3) for k, v in L[m].items()}))]))
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.concat(tests, ignore_index=True) if tests else pd.DataFrame())


def main():
    d = load_main()
    summary = {}
    allboot = []
    for sc in ("fine", "coarse"):
        ref = reference(sc); sub = d[d.resolution == sc]
        lr = window_log_ratios(sub, ref)
        cb = cluster_bootstrap(lr); cb["resolution"] = sc; cb["reference"] = ref
        allboot.append(cb.reset_index())
        wx = wilcoxon_holm(lr, ref, ML); wx["resolution"] = sc
        wx.to_csv(os.path.join(OUT, f"wilcoxon_ml_vs_ref_{sc}.csv"), index=False)
        wc = wilcoxon_holm(lr, ref, [m for m in CLASSICAL if m != ref]); wc["resolution"] = sc
        wc.to_csv(os.path.join(OUT, f"wilcoxon_classical_vs_ref_{sc}.csv"), index=False)
        best_ml = cb.loc[[m for m in ML if m in cb.index], "ratio"].idxmin()
        summary[sc] = dict(reference=ref, n_runs=int(sub.groupby(KEY).ngroups), n_windows=int(lr.shape[0]),
                           failed=int(sub["failed"].sum()), best_ml=best_ml,
                           best_ml_ratio=float(cb.loc[best_ml, "ratio"]),
                           best_ml_ci=[float(cb.loc[best_ml, "ci_low"]), float(cb.loc[best_ml, "ci_high"])])
        # per design and per density, per region (descriptive, window bootstrap)
        for col in ("design", "n", "region"):
            rows = []
            for v, g in sub.groupby(col):
                cbv = cluster_bootstrap(window_log_ratios(g, ref)) if g["window"].nunique() > 1 else None
                if cbv is None:
                    continue
                cbv[col] = v; rows.append(cbv.reset_index())
            pd.concat(rows).to_csv(os.path.join(OUT, f"ratio_by_{col}_{sc}.csv"), index=False)
    pd.concat(allboot).to_csv(os.path.join(OUT, "ratio_vs_reference_bootstrap.csv"), index=False)
    ratios, rq2r, rq2t, info = mixed_models(d)
    ratios.to_csv(os.path.join(OUT, "mixed_model_ratios.csv"), index=False)
    summary["mixed_model"] = info
    summary["rq2_method_x_resolution"] = rq2r
    summary["rq2_method_x_terrain_fine"] = rq2t
    summary["window_permutation_tests"] = window_permutation_tests(d)
    secondary_outcomes(d).to_csv(os.path.join(OUT, "secondary_outcomes.csv"), index=False)
    sensitivity_without(d).to_csv(os.path.join(OUT, "sensitivity_without_lowland.csv"), index=False)
    landscape_bootstrap(d).to_csv(os.path.join(OUT, "ratio_landscape_bootstrap_fine.csv"))
    noise_summary().to_csv(os.path.join(OUT, "noise_ratios.csv"), index=False)
    ablation_summary().to_csv(os.path.join(OUT, "ablation_ratios.csv"), index=False)
    k, kt = a3_kriging(d)
    if len(k):
        k.to_csv(os.path.join(OUT, "a3_kriging_ml_ratios.csv"), index=False)
        kt.to_csv(os.path.join(OUT, "a3_kriging_ml_tests.csv"), index=False)
    k4, kt4 = a4_learners(d)
    if len(k4):
        k4.to_csv(os.path.join(OUT, "a4_learners_ratios.csv"), index=False)
        kt4.to_csv(os.path.join(OUT, "a4_learners_tests.csv"), index=False)
    pdt = per_density_tuning(d)
    if len(pdt):
        pdt.to_csv(os.path.join(OUT, "per_density_tuning_ratios.csv"), index=False)
    equivalence_intervals(d).to_csv(os.path.join(OUT, "equivalence_90ci.csv"), index=False)
    landscape_sign_tests(d).to_csv(os.path.join(OUT, "landscape_sign_tests_fine.csv"), index=False)
    without_lowland_all(d).to_csv(os.path.join(OUT, "without_lowland_all_methods.csv"), index=False)
    for k, v in absolute_summaries(d).items():
        v.to_csv(os.path.join(OUT, f"{k}.csv"))
    pre_amendment_table().to_csv(os.path.join(OUT, "pre_amendment_ratios.csv"), index=False)
    json.dump(summary, open(os.path.join(OUT, "stats_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
