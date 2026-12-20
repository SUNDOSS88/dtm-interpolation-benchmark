"""Amendment A1: where one source block yields fewer than 4 windows, enlarge the block with adjacent tiles
(fixed order) and re-apply the unchanged window rule. Switzerland: 4 x 4 km (E 2644-2647, N 1162-1165).
Netherlands: sheets 20GZ1 + 20GZ2 mosaicked."""
import json, os, sys, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prep.py')).read()
exec(src.split('all_rows = []')[0])
exec('def mosaic_halfm' + src.split('def mosaic_halfm')[1].split('# Switzerland')[0])
rows = [r for r in json.load(open(f'{OUT}/tiles.json')) if r['region'] != 'lowland_NL']
import glob, os
for f in glob.glob(f'{OUT}/lowland_NL_w*.npy'): os.remove(f)
nl = [NL.format(t=t) for t in ('20GN1', '20GN2', '20GZ1', '20GZ2')]
M, org, crs = mosaic_halfm(nl)
meta = dict(source=';'.join(nl), crs=crs, res_m=1.0)
w = windows_from_array(M, np.nan, 'lowland_NL', meta, org); print('lowland_NL', len(w), flush=True)
rows += save('lowland_NL', w, meta, org, 1.0)
json.dump(rows, open(f'{OUT}/tiles.json', 'w'), indent=1)
print('done', len(rows))
