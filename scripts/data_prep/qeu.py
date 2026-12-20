import json, urllib.request, re
# swissALTI3D: Bernese Oberland near Grindelwald (WGS84 bbox)
u='https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items?bbox=8.03,46.62,8.06,46.64&limit=50'
d=json.load(urllib.request.urlopen(u,timeout=60))
for f in d['features'][:20]:
    hs=[a['href'] for a in f['assets'].values() if '_0.5_' in a['href'] and a['href'].endswith('.tif')]
    print(f['id'], hs[:1])
# AHN DTM 0.5 m atom feed: list entries
x=urllib.request.urlopen('https://service.pdok.nl/rws/ahn/atom/dtm_05m.xml',timeout=60).read().decode()
links=re.findall(r'href="([^"]+\.tif)"',x)
print(len(links)); print([l for l in links if re.search(r'(26|20|21)[A-Z]{1,2}\d',l)][:15])
