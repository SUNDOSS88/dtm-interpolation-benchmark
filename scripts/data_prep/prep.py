"""Select and extract 500 m x 500 m reference windows (1 m grid) by the rule frozen in protocol_v2 (Section 2.1).
Rule: candidate windows on a 1000 m lattice inside each source mosaic (250 m margin), visited in raster order;
accept the first four that contain no void cell and whose mean slope falls in the class range below.
First accepted window = development, next three = test."""
import json, hashlib, os, sys, numpy as np, rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'fine'); os.makedirs(OUT, exist_ok=True)
S3 = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/'
CLASS = {  # mean slope range in degrees, recorded before extraction
 'flat_US_IL':     (0.0, 2.0),
 'rolling_US_IA':  (2.0, 8.0),
 'mountain_US_WV': (15.0, 90.0),
 'urban_US_CO':    (0.0, 90.0),
 'alpine_CH':      (20.0, 90.0),
 'lowland_NL':     (0.0, 1.0),
}
SRC = {
 'flat_US_IL':     [S3+'IL_8County_PlusChampaign_2019_B19/TIFF/USGS_1M_16_x38y444_IL_8County_PlusChampaign_2019_B19.tif'],
 'rolling_US_IA':  [S3+'IA_WesternIA_2020_D21/TIFF/USGS_1M_14_x75y465_IA_WesternIA_2020_D21.tif'],
 'mountain_US_WV': [S3+'WV_FEMAR3_Southcentral_2018_D19/TIFF/USGS_1M_17_x53y427_WV_FEMAR3_Southcentral_2018_D19.tif'],
 'urban_US_CO':    [S3+'CO_DRCOG_2020_B20/TIFF/USGS_1M_13_x49y440_CO_DRCOG_2020_B20.tif'],
}
CH = 'https://data.geo.admin.ch/ch.swisstopo.swissalti3d/swissalti3d_2025_{e}-{n}/swissalti3d_2025_{e}-{n}_0.5_2056_5728.tif'
NL = 'https://service.pdok.nl/rws/actueel-hoogtebestand-nederland/atom/downloads/dtm_05m/M_{t}.tif'

def slope_deg(z):
    gy, gx = np.gradient(z.astype('float64'), 1.0)
    return float(np.degrees(np.arctan(np.hypot(gx, gy))).mean())

def windows_from_array(A, nodata, key, meta_base, origin):
    out = []; H, W = A.shape
    for r in range(250, H - 750 + 1, 1000):
        for c in range(250, W - 750 + 1, 1000):
            z = A[r:r+500, c:c+500]
            if nodata is not None and (np.any(z == nodata) or np.any(~np.isfinite(z))):
                continue
            s = slope_deg(z); lo, hi = CLASS[key]
            if lo <= s < hi:
                out.append((r, c, z.astype('float32'), s))
            if len(out) == 4: return out
    return out

def save(key, wins, meta_base, origin, res):
    rows = []
    for i, (r, c, z, s) in enumerate(wins):
        name = f'{key}_w{i}'; role = 'dev' if i == 0 else 'test'
        np.save(f'{OUT}/{name}.npy', z)
        h = hashlib.sha256(z.tobytes()).hexdigest()
        x0 = origin[0] + c * res; y0 = origin[1] - r * res
        rows.append(dict(window=name, region=key, role=role, row0=r, col0=c, x_ul=x0, y_ul=y0,
                         mean_slope_deg=round(s, 3), relief_m=round(float(z.max() - z.min()), 3),
                         sha256=h, **meta_base))
    return rows

all_rows = []
for key, urls in SRC.items():
    with rasterio.open('/vsicurl/' + urls[0]) as f:
        A = f.read(1); nd = f.nodata
        meta = dict(source=urls[0], crs=str(f.crs), res_m=f.res[0])
        wins = windows_from_array(A, nd, key, meta, (f.transform.c, f.transform.f))
        all_rows += save(key, wins, meta, (f.transform.c, f.transform.f), f.res[0])
    print(key, len(wins), flush=True)

def mosaic_halfm(urls):
    """read 0.5 m tiles, block-mean to 1 m, mosaic on a common grid"""
    tiles = []
    for u in urls:
        with rasterio.open('/vsicurl/' + u) as f:
            a = f.read(1, out_shape=(f.height // 2, f.width // 2), resampling=Resampling.average).astype('float32')
            nd = f.nodata
            if nd is not None: a[f.read_masks(1, out_shape=(f.height//2, f.width//2)) == 0] = np.nan
            tiles.append((f.transform.c, f.transform.f, a, str(f.crs)))
    x0 = min(t[0] for t in tiles); y0 = max(t[1] for t in tiles)
    x1 = max(t[0] + t[2].shape[1] for t in tiles); y1 = min(t[1] - t[2].shape[0] for t in tiles)
    M = np.full((int(y0 - y1), int(x1 - x0)), np.nan, 'float32')
    for tx, ty, a, _ in tiles:
        r = int(y0 - ty); c = int(tx - x0); M[r:r+a.shape[0], c:c+a.shape[1]] = a
    return M, (x0, y0), tiles[0][3]

# Switzerland: 3 x 3 km block of 2025 tiles
ch_urls = [CH.format(e=e, n=n) for n in (1165, 1164, 1163) for e in (2645, 2646, 2647)]
M, org, crs = mosaic_halfm(ch_urls)
meta = dict(source=';'.join(ch_urls), crs=crs, res_m=1.0)
wins = windows_from_array(M, np.nan, 'alpine_CH', meta, org)
all_rows += save('alpine_CH', wins, meta, org, 1.0); print('alpine_CH', len(wins), flush=True)

# Netherlands: first candidate sheet (fixed order) giving 4 windows
for t in sys.argv[1:] or ['26AZ1', '26AZ2', '26BN1', '20GZ2']:
    try:
        M, org, crs = mosaic_halfm([NL.format(t=t)])
    except Exception as e:
        print('NL', t, 'failed', e); continue
    meta = dict(source=NL.format(t=t), crs=crs, res_m=1.0)
    wins = windows_from_array(M, np.nan, 'lowland_NL', meta, org)
    print('lowland_NL', t, len(wins), flush=True)
    if len(wins) == 4:
        all_rows += save('lowland_NL', wins, meta, org, 1.0); break

json.dump(all_rows, open(f'{OUT}/tiles.json', 'w'), indent=1)
print('done', len(all_rows))
