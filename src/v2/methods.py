"""Interpolators for protocol_v2 (Section 4). Every method is fitted only on
the sample points P (n, 2) with heights z, and predicts at query points Q."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RBFInterpolator
from scipy.optimize import least_squares
from scipy.linalg import lu_factor, lu_solve
from scipy.special import exp1

EPS = 1e-12
EULER = 0.5772156649015329


# ------------------------------------------------------------------ basics
class NearestNeighbour:
    name = "NN"
    def fit(self, P, z):
        self._f = NearestNDInterpolator(P, z); return self
    def predict(self, Q):
        return self._f(Q)


class TIN:
    """Linear interpolation on the Delaunay triangulation; nearest-neighbour
    fill outside the convex hull."""
    name = "TIN"
    def fit(self, P, z):
        self._lin = LinearNDInterpolator(P, z); self._nn = NearestNDInterpolator(P, z)
        return self
    def predict(self, Q):
        out = self._lin(Q); bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = self._nn(Q[bad])
        return out


class NaturalNeighbour:
    """Sibson natural-neighbour interpolation (MetPy implementation);
    nearest-neighbour fill outside the convex hull."""
    name = "NatN"
    def fit(self, P, z):
        self._P, self._z = P, z; self._nn = NearestNDInterpolator(P, z); return self
    def predict(self, Q):
        from metpy.interpolate import natural_neighbor_to_points
        # Exactly collinear samples (profile lines) give degenerate Delaunay
        # triangles; a deterministic perturbation of 1e-7 to 1e-5 of the
        # window size, far below any height-relevant scale, restores a valid
        # triangulation (the same device as qhull's joggle option).
        ext = float(np.ptp(self._P, axis=0).max()) or 1.0
        rng = np.random.default_rng(12345)
        for scale in (0.0, 1e-7, 1e-6, 1e-5):
            Pj = self._P + (rng.uniform(-1, 1, self._P.shape) * scale * ext if scale else 0.0)
            try:
                out = np.asarray(natural_neighbor_to_points(Pj, self._z, Q), float)
                break
            except ZeroDivisionError:
                continue
        else:
            raise RuntimeError("natural-neighbour triangulation failed")
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = self._nn(Q[bad])
        return out


class IDW:
    name = "IDW"
    def __init__(self, power=2.0, k=12):
        self.power, self.k = float(power), int(k)
    def fit(self, P, z):
        self._t = cKDTree(P); self._z = z; self._k = int(min(self.k, len(z))); return self
    def predict(self, Q):
        d, i = self._t.query(Q, k=self._k)
        d = np.atleast_2d(d); i = np.atleast_2d(i)
        w = 1.0 / np.maximum(d, EPS) ** self.power
        out = (w * self._z[i]).sum(1) / w.sum(1)
        ex = d[:, 0] < 1e-9
        out[ex] = self._z[i[ex, 0]]
        return out


class _Scaled:
    """Coordinates centred and scaled by the larger window side."""
    def _scale_fit(self, P):
        self._c = P.mean(0); self._s = float(np.ptp(P, axis=0).max()) or 1.0
        return (P - self._c) / self._s
    def _scale(self, Q):
        return (Q - self._c) / self._s


class TPS(_Scaled):
    """Thin-plate spline with linear drift (r^2 log r kernel). The smoothing
    parameter lambda is added to the diagonal of the kernel matrix computed on
    coordinates scaled to unit window size, so it does not depend on the
    units or variance of the heights."""
    name = "TPS"
    def __init__(self, smoothing=0.0):
        self.smoothing = float(smoothing)
    def fit(self, P, z):
        X = self._scale_fit(P)
        self._f = RBFInterpolator(X, z, kernel="thin_plate_spline", degree=1,
                                  smoothing=self.smoothing)
        return self
    def predict(self, Q):
        return self._f(self._scale(Q))


def _tps_kernel(D):
    out = np.zeros_like(D)
    m = D > 0
    out[m] = D[m] ** 2 * np.log(D[m])
    return out


class TPSGCV(TPS):
    """Thin-plate spline whose smoothing is chosen for each sample by
    generalised cross-validation (GCV), as a surveyor without development
    data would do. GCV(l) = n ||(I-H)z||^2 / tr(I-H)^2, computed from one
    eigendecomposition of the kernel projected on the null space of the
    linear drift."""
    name = "TPS-GCV"
    GRID = np.logspace(-9, 0, 37)
    def __init__(self):
        self.smoothing = 0.0
    def fit(self, P, z):
        X = self._scale_fit(P); n = len(z)
        Pm = np.column_stack([np.ones(n), X])
        Qf, _ = np.linalg.qr(Pm, mode="complete")
        Q2 = Qf[:, 3:]
        K = _tps_kernel(np.linalg.norm(X[:, None] - X[None], axis=-1))
        mu, U = np.linalg.eigh(Q2.T @ K @ Q2)
        v = U.T @ (Q2.T @ (z - z.mean()))
        best, lam_best = np.inf, self.GRID[0]
        for lam in self.GRID:
            den = mu + lam
            if np.any(den <= 0):
                continue
            rss = lam ** 2 * np.sum(v ** 2 / den ** 2)
            tr = np.sum(lam / den)
            g = n * rss / tr ** 2
            if g < best:
                best, lam_best = g, lam
        self.smoothing = float(lam_best)
        return super().fit(P, z)


class RST(_Scaled):
    """Regularized spline with tension (Mitasova and Mitas, 1993).
    R(r) = -[E1(rho) + ln(rho) + C_E], rho = (phi r / 2)^2, with a constant
    trend and smoothing w added to the diagonal."""
    name = "RST"
    def __init__(self, tension=40.0, smoothing=0.1):
        self.tension, self.smoothing = float(tension), float(smoothing)
    def _R(self, r):
        rho = (self.tension * r / 2.0) ** 2
        out = np.zeros_like(rho)
        m = rho > 1e-14
        out[m] = -(exp1(rho[m]) + np.log(rho[m]) + EULER)
        return out
    def fit(self, P, z):
        X = self._scale_fit(P); n = len(z)
        D = np.linalg.norm(X[:, None] - X[None], axis=-1)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = self._R(D) + np.eye(n) * self.smoothing
        A[:n, n] = 1.0; A[n, :n] = 1.0
        rhs = np.append(z, 0.0)
        self._sol = np.linalg.solve(A, rhs); self._X = X; return self
    def predict(self, Q, block=5000):
        Qs = self._scale(Q); out = np.empty(len(Q))
        for s in range(0, len(Q), block):
            D = np.linalg.norm(Qs[s:s + block, None] - self._X[None], axis=-1)
            out[s:s + block] = self._R(D) @ self._sol[:-1] + self._sol[-1]
        return out


# ------------------------------------------------------------ kriging
def vgm(family, h, nugget, psill, rng_):
    h = np.asarray(h, float); a = max(rng_, EPS); x = h / a
    if family == "spherical":
        g = np.where(h < a, 1.5 * x - 0.5 * x ** 3, 1.0)
    elif family == "exponential":
        g = 1.0 - np.exp(-3.0 * x)
    elif family == "gaussian":
        g = 1.0 - np.exp(-3.0 * x ** 2)
    elif family == "matern15":
        t = np.sqrt(3.0) * 3.0 * x / 2.0
        g = 1.0 - (1.0 + t) * np.exp(-t)
    else:
        raise ValueError(family)
    return np.where(h <= EPS, 0.0, nugget + psill * g)


def aniso_transform(P, angle_deg, ratio):
    """Rotate so the major axis lies on x and stretch the minor axis by ratio."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    X = P @ np.array([[c, -s], [s, c]])
    X[:, 1] *= ratio
    return X


def fit_variogram(X, r, family, n_bins=15, max_pairs=200000, seed=0):
    n = len(r); rng = np.random.default_rng(seed)
    if n * (n - 1) // 2 > max_pairs:
        a = rng.integers(0, n, max_pairs); b = rng.integers(0, n, max_pairs)
        ok = a != b; a, b = a[ok], b[ok]
    else:
        a, b = np.triu_indices(n, 1)
    h = np.linalg.norm(X[a] - X[b], axis=1); g = 0.5 * (r[a] - r[b]) ** 2
    hmax = np.percentile(h, 60)
    edges = np.linspace(0, hmax, n_bins + 1); which = np.digitize(h, edges) - 1
    hc, gc, wc = [], [], []
    for k in range(n_bins):
        m = which == k
        if m.sum() >= 10:
            hc.append(h[m].mean()); gc.append(g[m].mean()); wc.append(m.sum())
    hc, gc, wc = map(np.asarray, (hc, gc, wc))
    v = float(np.var(r)) + EPS
    if hc.size < 3:
        return 0.0, v, float(max(hmax, EPS))
    p0 = np.array([gc.min() * 0.1, max(gc.max(), v * 0.1), hc.mean()])
    lo = [0.0, 1e-9 * v, hc.min() * 0.1 + EPS]; hi = [2 * v, 10 * v, hmax * 5]
    p0 = np.clip(p0, lo, hi)
    try:
        res = least_squares(lambda p: np.sqrt(wc) * (vgm(family, hc, *p) - gc),
                            p0, bounds=(lo, hi), max_nfev=500)
        return tuple(float(x) for x in res.x)
    except Exception:
        return tuple(float(x) for x in p0)


class Kriging:
    """Ordinary (drift=0) or universal kriging with linear drift inside the
    kriging system (drift=1); variogram family and geometric anisotropy are
    hyperparameters, nugget, partial sill and range are fitted by WLS."""
    def __init__(self, drift=0, family="spherical", angle=0.0, ratio=1.0, name=None, seed=0):
        self.drift, self.family = int(drift), family
        self.angle, self.ratio, self.seed = float(angle), float(ratio), seed
        self.name = name or ("OK" if self.drift == 0 else "UK")

    def _F(self, P):
        return np.ones((len(P), 1)) if self.drift == 0 else \
            np.column_stack([np.ones(len(P)), (P - self._c) / self._s])

    def fit(self, P, z):
        self._c = P.mean(0); self._s = float(np.ptp(P, axis=0).max()) or 1.0
        X = aniso_transform(P, self.angle, self.ratio)
        if self.drift:
            F = self._F(P); beta, *_ = np.linalg.lstsq(F, z, rcond=None); r = z - F @ beta
        else:
            r = z - z.mean()
        self._v = fit_variogram(X, r, self.family, seed=self.seed)
        n = len(z); F = self._F(P); m = F.shape[1]
        G = vgm(self.family, np.linalg.norm(X[:, None] - X[None], axis=-1), *self._v)
        K = np.zeros((n + m, n + m))
        K[:n, :n] = G + np.eye(n) * 1e-10 * (self._v[1] + self._v[0] + EPS)
        K[:n, n:] = F; K[n:, :n] = F.T
        self._lu = lu_factor(K); self._X, self._z, self._n = X, z, n
        return self

    def predict(self, Q, block=4000):
        Xq = aniso_transform(Q, self.angle, self.ratio); out = np.empty(len(Q))
        Fq = self._F(Q)
        for s in range(0, len(Q), block):
            g = vgm(self.family, np.linalg.norm(Xq[s:s + block, None] - self._X[None], axis=-1), *self._v)
            rhs = np.vstack([g.T, Fq[s:s + block].T])
            w = lu_solve(self._lu, rhs)
            out[s:s + block] = w[:self._n].T @ self._z
        return out


def _corr(family, h):
    """Unit-sill, unit-range correlation (practical range 1)."""
    if family == "exponential":
        return np.exp(-3.0 * h)
    if family == "matern15":
        t = np.sqrt(3.0) * 3.0 * h / 2.0
        return (1.0 + t) * np.exp(-t)
    if family == "spherical":
        return np.where(h < 1.0, 1.0 - 1.5 * h + 0.5 * h ** 3, 0.0)
    raise ValueError(family)


class KrigingML:
    """Ordinary (drift=0, maximum likelihood) or universal kriging (drift=1,
    restricted maximum likelihood) with every covariance parameter estimated
    for the run itself: range, nugget share, anisotropy angle and ratio. The
    variogram family is chosen per run by the likelihood among FAMILIES. The
    sill is profiled out. Parameters are estimated on at most n_est points
    (a random subset when n is larger); prediction uses all points, with the
    nugget treated as measurement error (smoothing kriging)."""
    FAMILIES = ("exponential", "matern15")

    def __init__(self, drift=0, n_est=800, seed=0, name=None):
        self.drift, self.n_est, self.seed = int(drift), int(n_est), seed
        self.name = name or ("OK-ML" if self.drift == 0 else "UK-REML")

    def _F(self, X):
        return np.ones((len(X), 1)) if self.drift == 0 else np.column_stack([np.ones(len(X)), X])

    @staticmethod
    def _xform(X, angle, ratio):
        c, s = np.cos(angle), np.sin(angle)
        Y = X @ np.array([[c, -s], [s, c]])
        Y[:, 1] *= ratio
        return Y

    def _R(self, X, fam, th):
        a, tau, ang, rat = np.exp(th[0]), 1 / (1 + np.exp(-th[1])), th[2], np.exp(th[3])
        Y = self._xform(X, ang, rat) / a
        H = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
        R = (1 - tau) * _corr(fam, H)
        R[np.diag_indices_from(R)] += tau + 1e-8
        return R

    def _nll(self, th, X, z, F, fam):
        from scipy.linalg import cho_factor, cho_solve
        if not (np.log(0.005) <= th[0] <= np.log(5.0) and -9 <= th[1] <= 4 and 0 <= th[3] <= np.log(8)):
            return 1e12
        try:
            R = self._R(X, fam, th); L = cho_factor(R, lower=True)
        except Exception:
            return 1e12
        RiF = cho_solve(L, F); A = F.T @ RiF
        beta = np.linalg.solve(A, RiF.T @ z); r = z - F @ beta
        n, p = len(z), F.shape[1]
        m = n - p if self.drift else n
        s2 = float(r @ cho_solve(L, r)) / m
        if s2 <= 0:
            return 1e12
        ld = 2 * np.log(np.diag(L[0])).sum()
        val = m * np.log(s2) + ld
        if self.drift:
            val += np.linalg.slogdet(A)[1]
        return 0.5 * val

    def fit(self, P, z):
        from scipy.optimize import minimize
        self._c = P.mean(0); self._s = float(np.ptp(P, axis=0).max()) or 1.0
        X = (P - self._c) / self._s
        zm, zs = z.mean(), z.std() or 1.0
        zn = (z - zm) / zs
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(z), self.n_est, replace=False) if len(z) > self.n_est else np.arange(len(z))
        Xe, ze = X[idx], zn[idx]; Fe = self._F(Xe)
        best = (np.inf, None, None)
        for fam in self.FAMILIES:
            for ang in (0.0, np.pi / 2):
                th0 = np.array([np.log(0.3), -3.0, ang, np.log(1.5)])
                res = minimize(self._nll, th0, args=(Xe, ze, Fe, fam), method="Nelder-Mead",
                               options=dict(maxfev=160, xatol=1e-3, fatol=1e-4))
                if res.fun < best[0]:
                    best = (res.fun, fam, res.x)
        _, self.family_, self.theta_ = best
        from scipy.linalg import cho_factor, cho_solve
        R = self._R(X, self.family_, self.theta_)
        F = self._F(X); L = cho_factor(R, lower=True)
        RiF = cho_solve(L, F); beta = np.linalg.solve(F.T @ RiF, RiF.T @ zn)
        self._w = cho_solve(L, zn - F @ beta); self._beta = beta
        self._X, self._zm, self._zs = X, zm, zs
        self._tau = 1 / (1 + np.exp(-self.theta_[1]))
        return self

    def predict(self, Q, block=4000):
        th = self.theta_; a = np.exp(th[0])
        Xq = (Q - self._c) / self._s
        Y = self._xform(self._X, th[2], np.exp(th[3])) / a
        Yq = self._xform(Xq, th[2], np.exp(th[3])) / a
        out = np.empty(len(Q))
        for s in range(0, len(Q), block):
            H = np.sqrt(((Yq[s:s + block, None] - Y[None]) ** 2).sum(-1))
            c = (1 - self._tau) * _corr(self.family_, H)
            out[s:s + block] = self._F(Xq[s:s + block]) @ self._beta + c @ self._w
        return out * self._zs + self._zm


# ------------------------------------------------------- Gaussian process
class GP(_Scaled):
    """Gaussian-process regression: constant x Matern (ARD) + white noise,
    hyperparameters by maximum marginal likelihood."""
    name = "GP"
    def __init__(self, nu=1.5, seed=0, restarts=1):
        self.nu, self.seed, self.restarts = float(nu), seed, int(restarts)
    def fit(self, P, z):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        X = self._scale_fit(P)
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern([0.2, 0.2], (1e-3, 1e2), nu=self.nu) \
            + WhiteKernel(1e-4, (1e-9, 1.0))
        self._m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=self.restarts,
                                           random_state=self.seed).fit(X, z)
        return self
    def predict(self, Q):
        return self._m.predict(self._scale(Q))


# ---------------------------------------------------- learned interpolators
GROUPS = ("coords", "nbr_z", "nbr_d", "offsets", "idw", "plane")
RFSI_ORIGINAL = ("coords", "nbr_z", "nbr_d")


def build_features(P, z, Q, k=8, groups=GROUPS, exclude_self=False):
    tree = cKDTree(P)
    kq = int(min(k + (1 if exclude_self else 0), len(z)))
    d, i = tree.query(Q, k=kq); d = np.atleast_2d(d); i = np.atleast_2d(i)
    if exclude_self:
        d, i = d[:, 1:], i[:, 1:]
    zn = z[i]; dx = P[i, 0] - Q[:, 0:1]; dy = P[i, 1] - Q[:, 1:2]
    F = []
    if "coords" in groups:
        F += [Q[:, 0:1], Q[:, 1:2]]
    if "nbr_z" in groups:
        F += [zn, zn.mean(1, keepdims=True), zn.std(1, keepdims=True)]
    if "nbr_d" in groups:
        F += [d, d.mean(1, keepdims=True)]
    if "offsets" in groups:
        F += [dx, dy]
    if "idw" in groups:
        w = 1.0 / np.maximum(d, EPS) ** 2
        F.append(((w * zn).sum(1) / w.sum(1))[:, None])
    if "plane" in groups:
        A = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
        AtA = np.einsum("nmi,nmj->nij", A, A) + np.eye(3) * 1e-6
        c = np.linalg.solve(AtA, np.einsum("nmi,nm->ni", A, zn)[..., None])[..., 0]
        res = zn - np.einsum("nmi,ni->nm", A, c)
        F += [c[:, 2:3], res.std(1, keepdims=True), np.hypot(c[:, 0], c[:, 1])[:, None]]
    return np.column_stack(F)


def idw_base(P, z, Q, k, exclude_self):
    """IDW (power 2) estimate from the k nearest sample points; used as the
    base surface when a learner predicts the residual from it."""
    return build_features(P, z, Q, k=k, groups=("idw",), exclude_self=exclude_self)[:, 0]


def tps_oof(P, z, n_folds=5, seed=0):
    """Out-of-fold TPS-GCV prediction at the sample points (cross-fitting),
    so that a learner trained on spline residuals sees honest residuals."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(z)) % n_folds
    out = np.empty(len(z))
    for f in range(n_folds):
        te = fold == f
        out[te] = TPSGCV().fit(P[~te], z[~te]).predict(P[te])
    return out


class _Learner:
    """base: 'idw' (residual from local IDW) or 'tps' (residual from a
    cross-fitted TPS-GCV surface); stack: add the TPS-GCV prediction as a
    feature instead of using it as a base."""
    def _prep_base(self, P, z):
        self._tps = None
        if getattr(self, "base", "idw") == "tps" or getattr(self, "stack", False):
            self._tps = TPSGCV().fit(P, z)
            self._tps_train = tps_oof(P, z, seed=self.seed)
    def _target(self, P, z):
        if getattr(self, "residual_target", False):
            if getattr(self, "base", "idw") == "tps":
                return z - self._tps_train
            return z - idw_base(P, z, P, self.k, True)
        return z
    def _add_base(self, Q, pred):
        if getattr(self, "residual_target", False):
            if getattr(self, "base", "idw") == "tps":
                return pred + self._tps.predict(Q)
            return pred + idw_base(self._P, self._z, Q, self.k, False)
        return pred
    def _feats(self, P, z, Q, train):
        if self.groups == ("coords",):
            X = Q.copy()
        else:
            X = build_features(P, z, Q, k=self.k, groups=self.groups, exclude_self=train)
        if getattr(self, "stack", False):
            s_ = self._tps_train if train else self._tps.predict(Q)
            X = np.column_stack([X, s_])
        return X


class RFModel(_Learner):
    """Random forest on coordinates (RF-XY) or on local features (RFSI);
    with residual_kriging, out-of-bag residuals are kriged (RFSI-RK)."""
    def __init__(self, name="RFSI", k=8, groups=GROUPS, n_estimators=300, max_features=0.5,
                 min_samples_leaf=1, residual_kriging=False, residual_target=False, seed=0,
                 base="idw", stack=False):
        self.name, self.k, self.groups = name, int(k), tuple(groups)
        self.residual_target = bool(residual_target); self.base, self.stack = base, bool(stack)
        self.kw = dict(n_estimators=int(n_estimators), max_features=float(max_features),
                       min_samples_leaf=int(min_samples_leaf))
        self.residual_kriging, self.seed = residual_kriging, seed
    def fit(self, P, z):
        from sklearn.ensemble import RandomForestRegressor
        self._P, self._z = P, z
        self._prep_base(P, z)
        X = self._feats(P, z, P, True); y = self._target(P, z)
        self._m = RandomForestRegressor(random_state=self.seed, n_jobs=1,
                                        oob_score=self.residual_kriging, **self.kw).fit(X, y)
        if self.residual_kriging:
            oob = self._m.oob_prediction_
            ok = np.isfinite(oob)
            r = np.where(ok, y - oob, 0.0)
            self._rk = Kriging(drift=0, family="exponential", seed=self.seed).fit(P, r)
        return self
    def predict(self, Q):
        out = self._add_base(Q, self._m.predict(self._feats(self._P, self._z, Q, False)))
        if self.residual_kriging:
            out = out + self._rk.predict(Q)
        return out


class LGBMModel(_Learner):
    """LightGBM on the local feature set, early stopping on an inner 10% split."""
    name = "LGBM"
    def __init__(self, k=8, groups=GROUPS, learning_rate=0.05, num_leaves=15,
                 n_estimators=1000, min_child_samples=10, residual_target=False, seed=0,
                 base="idw", stack=False, name=None):
        self.k, self.groups, self.seed = int(k), tuple(groups), seed
        self.residual_target = bool(residual_target); self.base, self.stack = base, bool(stack)
        self.name = name or ("LGBM-res" if residual_target else "LGBM")
        self.kw = dict(learning_rate=float(learning_rate), num_leaves=int(num_leaves),
                       n_estimators=int(n_estimators), min_child_samples=int(min_child_samples))
    def fit(self, P, z):
        import lightgbm as lgb
        self._P, self._z = P, z
        self._prep_base(P, z)
        X = self._feats(P, z, P, True); z = self._target(P, z)
        rng = np.random.default_rng(self.seed); idx = rng.permutation(len(z))
        nv = max(5, len(z) // 10); va, tr = idx[:nv], idx[nv:]
        m = lgb.LGBMRegressor(random_state=self.seed, n_jobs=1, verbose=-1, **self.kw)
        m.fit(X[tr], z[tr], eval_set=[(X[va], z[va])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        best = m.best_iteration_ or self.kw["n_estimators"]
        kw = dict(self.kw); kw["n_estimators"] = int(best)
        self._m = lgb.LGBMRegressor(random_state=self.seed, n_jobs=1, verbose=-1, **kw).fit(X, z)
        return self
    def predict(self, Q):
        return self._add_base(Q, self._m.predict(self._feats(self._P, self._z, Q, False)))


class CVTuned:
    """Hyperparameters chosen for each sample: every candidate configuration
    is scored by spatial cross-validation on the sample itself (k-means
    blocks of the sample coordinates), the best is refitted on all points."""
    def __init__(self, make, candidates, name, n_folds=4, seed=0):
        self.make, self.cands, self.name = make, list(candidates), name
        self.n_folds, self.seed = int(n_folds), seed
    def fit(self, P, z):
        from sklearn.cluster import KMeans
        lab = KMeans(self.n_folds, n_init=4, random_state=self.seed).fit_predict(
            (P - P.mean(0)) / (np.ptp(P, axis=0).max() or 1.0))
        scores = []
        for c in self.cands:
            se = 0.0
            for f in range(self.n_folds):
                te = lab == f
                if te.sum() == 0 or (~te).sum() < 20:
                    continue
                p = self.make(c).fit(P[~te], z[~te]).predict(P[te])
                se += float(((p - z[te]) ** 2).sum())
            scores.append(se)
        self.choice_ = int(np.argmin(scores))
        self._m = self.make(self.cands[self.choice_]).fit(P, z)
        return self
    def predict(self, Q):
        return self._m.predict(Q)


# ------------------------------------------------------------ factory
def make_methods(hp, seed=0):
    """All sixteen methods with the hyperparameters selected on development
    data (hp: family -> parameter dict)."""
    g = lambda k: dict(hp.get(k, {}))
    rf = g("RFSI"); rfxy = g("RF-XY")
    return [
        NearestNeighbour(), TIN(), NaturalNeighbour(),
        IDW(**g("IDW")), TPS(**g("TPS")), RST(**g("RST")),
        Kriging(drift=0, name="OK", seed=seed, **g("OK")),
        Kriging(drift=1, name="UK", seed=seed, **g("UK")),
        GP(seed=seed, **g("GP")),
        RFModel(name="RF-XY", groups=("coords",), seed=seed, **rfxy),
        RFModel(name="RFSI", seed=seed, **rf),
        LGBMModel(seed=seed, **g("LGBM")),
        RFModel(name="RFSI-RK", residual_kriging=True, seed=seed, **rf),
        TPSGCV(),
        RFModel(name="RFSI-res", residual_target=True, seed=seed, **g("RFSI-res")),
        LGBMModel(residual_target=True, seed=seed, **g("LGBM-res")),
    ]


# Methods added or changed in protocol amendment A2 (rerun on all test runs).
A2_METHODS = ("TPS", "TPS-GCV", "RFSI-res", "LGBM-res")
# Methods added in protocol amendment A3 (no tuned hyperparameters).
A3_METHODS = ("OK-ML", "UK-REML")
# Methods added in protocol amendment A4.
A4_METHODS = ("RFSI-res-CV", "LGBM-res-CV", "RFSI-tps", "LGBM-tps", "RFSI-stack")
