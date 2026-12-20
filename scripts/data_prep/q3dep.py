import json, urllib.request, urllib.parse
REG = {
 'flat_IL':   (-88.35, 40.05, -88.25, 40.12),
 'rolling_IA':(-95.95, 41.95, -95.85, 42.02),
 'mountain_WV':(-80.60, 38.55, -80.50, 38.62),
 'urban_CO':  (-105.00, 39.72, -104.93, 39.77),
}
for k, b in REG.items():
    q = urllib.parse.urlencode({'datasets':'Digital Elevation Model (DEM) 1 meter','bbox':','.join(map(str,b)),'max':5,'outputFormat':'JSON'})
    d = json.load(urllib.request.urlopen('https://tnmaccess.nationalmap.gov/api/v1/products?'+q, timeout=60))
    print('==', k, d.get('total'))
    for it in d.get('items', [])[:5]:
        print(' ', it['title'], '|', it.get('publicationDate'), '|', it.get('sizeInBytes'), '|', it.get('downloadURL'))
