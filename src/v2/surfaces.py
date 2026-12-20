"""Reference surfaces at two resolutions.

fine   : 500 m x 500 m lidar DTM windows on a 1 m grid (data/fine/*.npy,
         described in data/fine/tiles.json).
coarse : the twelve 100 x 100 cell tiles of the 3 arc-second Jacksboro surface
         used in version 1 (cell size about 74.4 m x 92.7 m).
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass
class Surface:
    name: str
    region: str
    role: str            # "dev" or "test"
    resolution: str      # "fine" or "coarse"
    Z: np.ndarray        # (H, W) heights in metres; row index increases with y
    dx: float            # cell size along x (columns), metres
    dy: float            # cell size along y (rows), metres

    @property
    def shape(self):
        return self.Z.shape

    @property
    def lx(self) -> float:
        return (self.Z.shape[1] - 1) * self.dx

    @property
    def ly(self) -> float:
        return (self.Z.shape[0] - 1) * self.dy

    @property
    def cell(self) -> float:
        return float(max(self.dx, self.dy))

    def node_xy(self) -> np.ndarray:
        """(H*W, 2) coordinates of all grid nodes, row-major."""
        ys = np.arange(self.Z.shape[0]) * self.dy
        xs = np.arange(self.Z.shape[1]) * self.dx
        X, Y = np.meshgrid(xs, ys)
        return np.column_stack([X.ravel(), Y.ravel()])

    def sample(self, P: np.ndarray) -> np.ndarray:
        """Bilinear height at continuous coordinates P (n, 2) = (x, y)."""
        if not hasattr(self, "_interp"):
            ys = np.arange(self.Z.shape[0]) * self.dy
            xs = np.arange(self.Z.shape[1]) * self.dx
            self._interp = RegularGridInterpolator((ys, xs), self.Z, method="linear")
        P = np.asarray(P, float)
        q = np.column_stack([np.clip(P[:, 1], 0, self.ly), np.clip(P[:, 0], 0, self.lx)])
        return self._interp(q)


def load_fine(data_dir: str) -> list[Surface]:
    meta = json.load(open(os.path.join(data_dir, "tiles.json")))
    out = []
    for m in meta:
        Z = np.load(os.path.join(data_dir, m["window"] + ".npy")).astype(np.float64)
        # Raster rows run north to south; flip so that row index increases with y.
        Z = Z[::-1].copy()
        out.append(Surface(m["window"], m["region"], m["role"], "fine", Z,
                           float(m["res_m"]), float(m["res_m"])))
    return out


def load_coarse() -> list[Surface]:
    from src.data import load_reference_dem, make_tiles
    dem = load_reference_dem()
    tiles = make_tiles(dem, size=100, n_rows=3, n_cols=4,
                       dev_sites=("S01", "S06", "S11"))
    out = []
    for t in tiles:
        Z = t.Z.reshape(t.shape)
        out.append(Surface(t.site_id, "Jacksboro", t.role, "coarse", Z,
                           float(dem.dx), float(dem.dy)))
    return out
