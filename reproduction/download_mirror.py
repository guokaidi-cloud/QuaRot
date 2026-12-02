import urllib.request,json,concurrent.futures,hashlib,time
from pathlib import Path
r=Path('/home/synapx/work/kaidiguo/QuaRot/reproduction');root=r/'wheels'
files=json.loads((r/'wheel-sources.json').read_text())
def fetch(f):
 p=root/f['filename']
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==f['digests']['sha256']:return
 u=f['url'].replace('https://files.pythonhosted.org','https://mirrors.huaweicloud.com/repository/pypi')
 tmp=p.with_suffix('.mirror-download')
 for attempt in range(4):
  try:
   h=hashlib.sha256();n=0
   with urllib.request.urlopen(u,timeout=60) as response,open(tmp,'wb') as out:
    while True:
     b=response.read(1024*1024)
     if not b:break
     out.write(b);h.update(b);n+=len(b)
   if n!=f['size'] or h.hexdigest()!=f['digests']['sha256']:raise RuntimeError('hash or size mismatch')
   tmp.rename(p);print('Verified',p.name,n,flush=True);return
  except Exception as e:
   print('Retry',f['filename'],type(e).__name__,flush=True)
   if attempt==3:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:list(e.map(fetch,files))
print('ALL WHEELS VERIFIED',flush=True)
