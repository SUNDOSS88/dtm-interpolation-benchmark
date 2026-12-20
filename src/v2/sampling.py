"""Survey sampling designs at continuous coordinates, validation nodes and
observation error (protocol_v2, Sections 3 and 6)."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree, ConvexHull, Delaunay

DESIGNS = ("random", "grid", "profile", "feature")


# ------------------------------------------------------------------ designs
def _inside(P, lx, ly):
    return (P[:, 0] >= 0) & (P[:, 0] <= lx) & (P[:, 1] >= 0) & (P[:, 1] <= ly)


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _lattice(lx, ly, s, theta, off):
    """Square lattice of spacing s, rotated by theta, clipped to the window."""
    R = _rot(theta)
    half = np.hypot(lx, ly)
    m = int(np.ceil(half / s)) + 1
    u = (np.arange(-m, m + 1) + off[0]) * s
    v = (np.arange(-m, m + 1) + off[1]) * s
    U, V = np.meshgrid(u, v)
    L = np.column_stack([U.ravel(), V.ravel()]) @ R.T + [lx / 2, ly / 2]
    return L[_inside(L, lx, ly)]


def design_grid(lx, ly, n, rng):
    theta = rng.uniform(0, np.pi / 2)
    off = rng.uniform(0, 1, size=2)
    lo, hi = 1e-6, np.hypot(lx, ly)
    # Smallest spacing whose clipped lattice has at most n points, then the
    # largest lattice with at least n points; extras removed at random.
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if len(_lattice(lx, ly, mid, theta, off)) >= n:
            lo = mid
        else:
            hi = mid
    L = _lattice(lx, ly, lo, theta, off)
    if len(L) > n:
        L = L[np.sort(rng.choice(len(L), size=n, replace=False))]
    return L, dict(angle_deg=float(np.degrees(theta)), spacing_m=float(lo))


def design_profile(lx, ly, n, rng, n_lines=6):
    """n points on n_lines parallel lines with random orientation; points are
    equally spaced along each line with a small along-line jitter only."""
    phi = rng.uniform(0, np.pi)
    d = np.array([np.cos(phi), np.sin(phi)])          # line direction
    nrm = np.array([-d[1], d[0]])                     # line normal
    corners = np.array([[0, 0], [lx, 0], [0, ly], [lx, ly]], float)
    pn = corners @ nrm
    offs = np.linspace(pn.min(), pn.max(), n_lines + 2)[1:-1]
    segs = []
    for o in offs:
        # Intersect the line {p : p.nrm = o} with the window rectangle.
        base = o * nrm
        tt = []
        for k in (0, 1):
            if abs(d[k]) > 1e-12:
                for b in (0.0, (lx, ly)[k]):
                    t = (b - base[k]) / d[k]
                    p = base + t * d
                    if -1e-9 <= p[0] <= lx + 1e-9 and -1e-9 <= p[1] <= ly + 1e-9:
                        tt.append(t)
        if len(tt) >= 2:
            segs.append((base, min(tt), max(tt)))
    lengths = np.array([b - a for _, a, b in segs])
    raw = n * lengths / lengths.sum()
    cnt = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
        cnt[j] += 1
    pts = []
    for (base, a, b), m in zip(segs, cnt):
        if m <= 0:
            continue
        step = (b - a) / m
        t = a + (np.arange(m) + 0.5) * step + rng.uniform(-0.25, 0.25, m) * step
        pts.append(base + t[:, None] * d)
    P = np.vstack(pts)
    P[:, 0] = np.clip(P[:, 0], 0, lx); P[:, 1] = np.clip(P[:, 1], 0, ly)
    return P, dict(angle_deg=float(np.degrees(phi)), n_lines=len(segs))


def profile_curvature(Z, dx, dy, sigma_cells):
    """Profile curvature (curvature in the direction of steepest slope) of the
    smoothed surface."""
    Zs = gaussian_filter(Z, sigma_cells) if sigma_cells > 0 else Z
    zy, zx = np.gradient(Zs, dy, dx)
    zyy, zyx = np.gradient(zy, dy, dx)
    zxy, zxx = np.gradient(zx, dy, dx)
    p2, q2 = zx ** 2, zy ** 2
    num = p2 * zxx + 2 * zx * zy * zxy + q2 * zyy
    den = (p2 + q2 + 1e-12) * (1 + p2 + q2) ** 1.5
    return -num / den


def design_feature(surf, n, rng, curv):
    """Detail-survey-like design: node probability proportional to
    1 + |profile curvature| / mean |profile curvature|, then a uniform jitter
    within the cell so that points are not on grid nodes."""
    a = np.abs(curv).ravel()
    w = 1.0 + a / (a.mean() + 1e-12)
    w = w / w.sum()
    idx = rng.choice(w.size, size=n, replace=False, p=w)
    H, W = surf.shape
    r, c = np.divmod(idx, W)
    x = (c + rng.uniform(-0.5, 0.5, n)) * surf.dx
    y = (r + rng.uniform(-0.5, 0.5, n)) * surf.dy
    P = np.column_stack([np.clip(x, 0, surf.lx), np.clip(y, 0, surf.ly)])
    return P, {}


def sample_points(surf, n, design, rng, curv=None):
    if design == "random":
        P = np.column_stack([rng.uniform(0, surf.lx, n), rng.uniform(0, surf.ly, n)])
        info = {}
    elif design == "grid":
        P, info = design_grid(surf.lx, surf.ly, n, rng)
    elif design == "profile":
        P, info = design_profile(surf.lx, surf.ly, n, rng)
    elif design == "feature":
        P, info = design_feature(surf, n, rng, curv)
    else:
        raise ValueError(design)
    return P, info


# -------------------------------------------------------- validation nodes
def _dist_to_hull_edges(Q, H):
    """Distance from points Q to the boundary of convex polygon H (ordered)."""
    A = H; B = np.roll(H, -1, axis=0)
    AB = B - A
    out = np.full(len(Q), np.inf)
    for a, ab in zip(A, AB):
        t = np.clip(((Q - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
        d = np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)
        out = np.minimum(out, d)
    return out


def validation_nodes(surf, P, n_val, rng):
    """Grid nodes at least one cell from every sample point; a fixed-size
    random subset. Returns (node index, xy, interior mask) where interior means
    inside the convex hull of P and at least one cell from its boundary."""
    XY = surf.node_xy()
    d, _ = cKDTree(P).query(XY)
    elig = np.flatnonzero(d >= surf.cell)
    idx = np.sort(rng.choice(elig, size=min(n_val, elig.size), replace=False))
    Q = XY[idx]
    hull = ConvexHull(P)
    Hv = P[hull.vertices]
    inside = Delaunay(Hv).find_simplex(Q) >= 0
    interior = inside & (_dist_to_hull_edges(Q, Hv) >= surf.cell)
    return idx, Q, interior


# ------------------------------------------------------- observation error
def add_error(z, rng, sigma=0.0, blunder_frac=0.0, blunder_m=0.0):
    z = z.copy()
    if sigma > 0:
        z += rng.normal(0.0, sigma, z.size)
    if blunder_frac > 0:
        k = max(1, int(round(blunder_frac * z.size)))
        j = rng.choice(z.size, size=k, replace=False)
        z[j] += blunder_m * rng.choice([-1.0, 1.0], size=k)
    return z
