"""Builds DEMO/BTP_Demo.html: one offline file with the data and images embedded."""
import json, base64, os, glob
H = os.path.dirname(os.path.abspath(__file__))
t = open(H + '/template.html', encoding='utf-8').read()
data = open(H + '/demo_data.json', encoding='utf-8').read()
imgs = {os.path.basename(p): 'data:image/jpeg;base64,' + base64.b64encode(open(p, 'rb').read()).decode() for p in sorted(glob.glob(H + '/img/*.jpg'))}
t = t.replace('/*__DATA__*/null', data).replace('/*__IMAGES__*/null', json.dumps(imgs))
out = os.path.join(H, '..', 'BTP_Demo.html')
open(out, 'w', encoding='utf-8').write(t)
print('wrote', os.path.abspath(out), os.path.getsize(out) // 1024, 'KB')
