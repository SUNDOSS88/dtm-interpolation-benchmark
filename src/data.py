"""Reference DEM loading, metric projection and tiling.

The reference surface is the 3 arc-second digital elevation model distributed
with matplotlib as sample data (``jacksboro_fault_dem.npz``). It covers part of
the Cumberland Mountains, Campbell County, Tennessee, USA. No download is
required, which makes the study fully reproducible offline.
"""
from __future__ import annotations
import os, hashlib
from dataclasses import dataclass
import numpy as np
import matplotlib

R_EARTH_M = 6371008.8
DEG2RAD = np.pi / 180.0


def dem_path() -> str:
    return os.path.join(os.path.dirname(matplotlib.__file__),
                        "mpl-data", "sample_data", "jacksboro_fault_dem.npz")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ReferenceDEM:
    z: np.ndarray          # (nrow, ncol) elevation, metres
    x: np.ndarray          # (ncol,) easting, metres, local origin
    y: np.ndarray          # (nrow,) northing, metres, local origin
    dx: float
    dy: float
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    sha256: str


def load_reference_dem() -> ReferenceDEM:
    p = dem_path()
    npz = np.load(p)
    z = npz["elevation"].astype(np.float64)
    dlon = float(npz["dx"]); dlat = float(npz["dy"])
    lon0 = float(npz["xmin"]); lon1 = float(npz["xmax"])
    lat_a = float(npz["ymin"]); lat_b = float(npz["ymax"])
    lat_min, lat_max = min(lat_a, lat_b), max(lat_a, lat_b)
    nrow, ncol = z.shape
    lat_mid = 0.5 * (lat_min + lat_max)
    # Local equirectangular projection about the tile-block centroid.
    dx_m = dlon * DEG2RAD * R_EARTH_M * np.cos(lat_mid * DEG2RAD)
    dy_m = dlat * DEG2RAD * R_EARTH_M
    x = np.arange(ncol) * dx_m
    y = np.arange(nrow) * dy_m
    return ReferenceDEM(z=z, x=x, y=y, dx=dx_m, dy=dy_m,
                        lon_min=min(lon0, lon1), lon_max=max(lon0, lon1),
                        lat_min=lat_min, lat_max=lat_max, sha256=file_sha256(p))


@dataclass
class Tile:
    site_id: str
    role: str              # "dev" or "test"
    row0: int
    col0: int
    size: int
    X: np.ndarray          # (N,) easting, metres, tile-local origin
    Y: np.ndarray          # (N,) northing, metres, tile-local origin
    Z: np.ndarray          # (N,) elevation, metres
    shape: tuple

    @property
    def n_nodes(self) -> int:
        return self.Z.size


def make_tiles(dem: ReferenceDEM, size: int = 100, n_rows: int = 3,
               n_cols: int = 4, dev_sites=("S01", "S06", "S11")) -> list:
    tiles = []
    k = 0
    for i in range(n_rows):
        for j in range(n_cols):
            k += 1
            r0, c0 = i * size, j * size
            sub = dem.z[r0:r0 + size, c0:c0 + size]
            if sub.shape != (size, size):
                raise ValueError("DEM too small for requested tiling")
            xs = (np.arange(size)) * dem.dx
            ys = (np.arange(size)) * dem.dy
            XX, YY = np.meshgrid(xs, ys)
            sid = f"S{k:02d}"
            tiles.append(Tile(site_id=sid,
                              role="dev" if sid in dev_sites else "test",
                              row0=r0, col0=c0, size=size,
                              X=XX.ravel(), Y=YY.ravel(), Z=sub.ravel().copy(),
                              shape=sub.shape))
    return tiles


def terrain_descriptors(tile: Tile, dx: float, dy: float) -> dict:
    """Roughness descriptors used to stratify results (computed on the
    reference surface, never used as a model input)."""
    Z = tile.Z.reshape(tile.shape)
    gy, gx = np.gradient(Z, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # standard deviation of elevation residual from a fitted plane
    A = np.c_[tile.X, tile.Y, np.ones_like(tile.X)]
    coef, *_ = np.linalg.lstsq(A, tile.Z, rcond=None)
    resid = tile.Z - A @ coef
    return dict(z_min=float(Z.min()), z_max=float(Z.max()),
                z_range=float(Z.max() - Z.min()), z_std=float(Z.std(ddof=1)),
                slope_mean_deg=float(slope.mean()),
                slope_p95_deg=float(np.percentile(slope, 95)),
                planar_resid_std_m=float(resid.std(ddof=1)))
