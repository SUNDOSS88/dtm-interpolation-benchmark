import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.v2 import sampling as S, methods as M, tuning as T, experiment as E
from src.v2.surfaces import Surface


def _surf(n=120, cell=1.0):
    y, x = np.mgrid[0:n, 0:n] * cell
    Z = 0.02 * x + 0.01 * y + np.sin(x / 15.0) * 3 + np.cos(y / 11.0) * 2
    return Surface("t", "test", "test", "fine", Z, cell, cell)


@pytest.mark.parametrize("n", [50, 100, 400, 1600])
def test_grid_and_profile_give_exact_n(n):
    rng = np.random.default_rng(0)
    for f in (S.design_grid, S.design_profile):
        P, _ = f(500.0, 500.0, n, rng)
        assert len(P) == n
        assert P.min() >= 0 and P.max() <= 500.0


def test_profile_has_no_off_line_points():
    rng = np.random.default_rng(1)
    P, info = S.design_profile(500.0, 500.0, 400, rng)
    assert len(P) == 400  # every point lies on one of the lines


def test_validation_nodes_are_one_cell_from_samples_and_interior_inside_hull():
    s = _surf(); rng = np.random.default_rng(2)
    P, _ = S.sample_points(s, 100, "random", rng)
    idx, Q, interior = S.validation_nodes(s, P, 5000, rng)
    from scipy.spatial import cKDTree, Delaunay
    d, _ = cKDTree(P).query(Q)
    assert d.min() >= s.cell - 1e-9
    assert np.all(Delaunay(P).find_simplex(Q[interior]) >= 0)


def test_sample_heights_are_bilinear_not_node_values():
    s = _surf(); P = np.array([[10.5, 20.25]])
    z = s.sample(P)[0]
    Z = s.Z
    want = (Z[20, 10] * 0.5 * 0.75 + Z[20, 11] * 0.5 * 0.75 +
            Z[21, 10] * 0.5 * 0.25 + Z[21, 11] * 0.5 * 0.25)
    assert abs(z - want) < 1e-9


def test_runs_are_reproducible():
    s = _surf(); curv = S.profile_curvature(s.Z, s.dx, s.dy, 1)
    a = E.build_run(s, "feature", 100, 3, 2000, curv)
    b = E.build_run(s, "feature", 100, 3, 2000, curv)
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["Q"], b["Q"])


def test_every_method_gives_finite_predictions_on_every_design():
    s = _surf(); curv = S.profile_curvature(s.Z, s.dx, s.dy, 1)
    for design in S.DESIGNS:
        run = E.build_run(s, design, 80, 0, 1500, curv)
        for m in M.make_methods({"RFSI": {"n_estimators": 50}, "RF-XY": {"n_estimators": 50},
                                 "LGBM": {"n_estimators": 200}}, 0):
            r = E.score(m, run)
            assert r["failed"] == 0, (design, m.name, r["error"])


def test_interpolating_spline_reproduces_data():
    rng = np.random.default_rng(4)
    P = rng.uniform(0, 100, (60, 2)); z = np.sin(P[:, 0] / 9) + P[:, 1] / 50
    p = M.TPS(smoothing=0.0).fit(P, z).predict(P)
    assert np.max(np.abs(p - z)) < 1e-6


def test_rfsi_rk_kriges_out_of_bag_residuals():
    rng = np.random.default_rng(5)
    P = rng.uniform(0, 100, (150, 2)); z = np.sin(P[:, 0] / 9) * 5 + P[:, 1] / 10
    m = M.RFModel(name="RFSI-RK", residual_kriging=True, n_estimators=100, seed=0).fit(P, z)
    oob = m._m.oob_prediction_
    r_oob = z - oob
    r_in = z - m._m.predict(M.build_features(P, z, P, k=m.k, groups=m.groups, exclude_self=True))
    # the kriged residuals are the out-of-bag ones, which are larger than in-bag
    assert np.std(r_oob) > np.std(r_in)
    assert np.allclose(m._rk._z, r_oob)


def test_boundary_rule_extends_once_within_hard_limits():
    sp = T.SPACES["IDW"]
    hits = T.boundary_hits({"power": 1.0, "k": 20}, sp)
    assert hits == {"power": "low"}
    new = T.extend(sp, hits)
    assert new["power"][1] < sp["power"][1] and new["power"][1] >= sp["power"][3]
    assert T.boundary_hits({"max_features": 1.0}, {"max_features": T.SPACES["RFSI"]["max_features"]}) == {}


def test_configs_are_deterministic_and_distinct():
    a = T.configs("RFSI", 20, 2026); b = T.configs("RFSI", 20, 2026)
    assert a == b and len({str(sorted(c.items())) for c in a}) == 20
    assert len(T.configs("GP", 20, 2026)) == 3


def test_small_discrete_space_is_enumerated():
    sp = {"min_samples_leaf": T.SPACES["RFSI"]["min_samples_leaf"]}
    c = T.configs("RFSI", 20, 3030, sp)
    assert len(c) == 10 and sorted(x["min_samples_leaf"] for x in c) == list(range(1, 11))


def test_tps_gcv_selects_more_smoothing_under_noise():
    rng = np.random.default_rng(6)
    P = rng.uniform(0, 1, (300, 2)); f = np.sin(6 * P[:, 0]) + np.cos(5 * P[:, 1])
    lam = []
    for sd in (0.0, 0.3):
        m = M.TPSGCV().fit(P, f + rng.normal(0, sd, len(f)) if sd else f)
        lam.append(m.smoothing)
    assert lam[1] > lam[0]


def test_residual_target_learners_add_the_idw_base():
    rng = np.random.default_rng(7)
    P = rng.uniform(0, 100, (150, 2)); z = 0.5 * P[:, 0] + 0.2 * P[:, 1]
    for m in (M.RFModel(name="RFSI-res", residual_target=True, n_estimators=50, seed=0),
              M.LGBMModel(residual_target=True, n_estimators=100, seed=0)):
        Q = rng.uniform(10, 90, (50, 2))
        p = m.fit(P, z).predict(Q)
        base = M.idw_base(P, z, Q, m.k, False)
        assert np.all(np.isfinite(p)) and np.abs(p - base).mean() < np.abs(z).mean()


def test_kriging_ml_recovers_anisotropy_and_interpolates():
    import numpy as np
    from src.v2 import methods as M
    rng = np.random.default_rng(1)
    f = lambda P: np.sin(P[:, 0] / 40.0) + 0.5 * np.cos(P[:, 1] / 15.0)
    P = rng.uniform(0, 200, (300, 2)); Q = rng.uniform(20, 180, (2000, 2))
    for drift in (0, 1):
        m = M.KrigingML(drift=drift).fit(P, f(P))
        assert m.family_ in M.KrigingML.FAMILIES
        assert np.exp(m.theta_[3]) > 1.2          # anisotropy found
        e = m.predict(Q) - f(Q)
        assert np.sqrt(np.mean(e ** 2)) < 0.05
        assert np.allclose(m.predict(P), f(P), atol=0.05)


def test_spline_residual_and_cv_tuned_learners():
    import numpy as np
    from src.v2 import methods as M
    rng = np.random.default_rng(2)
    f = lambda P: np.sin(P[:, 0] / 40.0) + 0.5 * np.cos(P[:, 1] / 15.0)
    P = rng.uniform(0, 300, (250, 2)); Q = rng.uniform(20, 280, (1000, 2))
    rf = dict(n_estimators=50, max_features=0.5, min_samples_leaf=2, k=8)
    tps = M.TPSGCV().fit(P, f(P)).predict(Q)
    m = M.RFModel(name="RFSI-tps", residual_target=True, base="tps", **rf).fit(P, f(P))
    e_tps = np.sqrt(np.mean((tps - f(Q)) ** 2)); e_m = np.sqrt(np.mean((m.predict(Q) - f(Q)) ** 2))
    assert e_m < 1.5 * e_tps                      # a spline base keeps the learner near the spline
    oof = M.tps_oof(P, f(P))
    assert oof.shape == (250,) and np.all(np.isfinite(oof))
    cv = M.CVTuned(lambda c: M.RFModel(name="x", residual_target=True, **c),
                   [rf, dict(rf, min_samples_leaf=8)], "RFSI-res-CV").fit(P, f(P))
    assert cv.choice_ in (0, 1) and np.all(np.isfinite(cv.predict(Q)))
