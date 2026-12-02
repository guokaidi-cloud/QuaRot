import urllib.request,json,concurrent.futures,os,time,hashlib,threading
from pathlib import Path
specs={'torch':'2.2.1','numpy':'1.26.4','filelock':'4.1.0','typing-extensions':'4.16.0','sympy':'1.14.0','networkx':'3.4.2','jinja2':'3.1.6','fsspec':'2023.10.0','markupsafe':'3.0.4','mpmath':'1.3.0','triton':'2.2.0','nvidia-cuda-nvrtc-cu12':'12.1.105','nvidia-cuda-runtime-cu12':'12.1.105','nvidia-cuda-cupti-cu12':'12.1.105','nvidia-cudnn-cu12':'8.9.2.26','nvidia-cublas-cu12':'12.1.3.1','nvidia-cufft-cu12':'11.0.2.54','nvidia-curand-cu12':'10.3.2.106','nvidia-cusolver-cu12':'11.4.5.107','nvidia-cusparse-cu12':'12.1.0.106','nvidia-nccl-cu12':'2.19.3','nvidia-nvtx-cu12':'12.1.105','nvidia-nvjitlink-cu12':'12.1.105'}
root=Path('/home/synapx/work/kaidiguo/QuaRot/reproduction/wheels');root.mkdir(exist_ok=True)
def metadata(item):
 name,version=item
 with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30) as r:j=json.load(r)
 files=[x for x in j['urls'] if x['filename'].endswith('.whl') and (('cp310-cp310' in x['filename'] and ('manylinux' in x['filename'] or 'linux_x86_64' in x['filename'])) or 'py3-none-any' in x['filename'] or ('py3-none-manylinux' in x['filename'])) and ('x86_64' in x['filename'] or 'none-any' in x['filename'])]
 if not files:raise RuntimeError((name,version))
 return files[0]
files=json.loads((root.parent/'wheel-sources.json').read_text())
for f in files:f['url']=f['url'].replace('https://files.pythonhosted.org','https://mirrors.aliyun.com/pypi')
locks={};counts=[0];todo=[];handles={}
for f in files:
 p=root/f['filename'];size=f['size']
 if p.exists() and p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==f['digests']['sha256']:continue
 temp=p.with_suffix('.aliyun-partial');fd=os.open(temp,os.O_RDWR|os.O_CREAT,0o644);os.ftruncate(fd,size);handles[f['filename']]=(fd,temp,p,f)
 for start in range(0,size,8*1024*1024):todo.append((f,start,min(size,start+8*1024*1024)-1))
def chunk(arg):
 f,start,end=arg;fd=handles[f['filename']][0]
 for attempt in range(6):
  try:
   req=urllib.request.Request(f['url'],headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(req,timeout=40) as r:
    if r.status!=206:raise RuntimeError('Range not honored')
    offset=start
    while True:
     b=r.read(256*1024)
     if not b:break
     os.pwrite(fd,b,offset);offset+=len(b)
    if offset!=end+1:raise RuntimeError('short response')
   counts[0]+=end-start+1;return
  except Exception:
   if attempt==5:raise
   time.sleep(attempt+1)
print('Downloading',len(files),'wheels,',round(sum(x['size'] for x in files)/1e9,2),'GB',flush=True)
starttime=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as e:
 futures=[e.submit(chunk,a) for a in todo];last=0
 while futures:
  done,pending=concurrent.futures.wait(futures,timeout=15,return_when=concurrent.futures.FIRST_EXCEPTION)
  for fut in done:fut.result()
  futures=list(pending)
  print('Downloaded',round(counts[0]/1e6),'MB in',round(time.time()-starttime),'s;',len(futures),'chunks remaining',flush=True)
for fd,temp,p,f in handles.values():
 os.close(fd)
 if hashlib.sha256(temp.read_bytes()).hexdigest()!=f['digests']['sha256']:raise RuntimeError('hash mismatch '+p.name)
 temp.rename(p)
print('All wheels verified against PyPI SHA256',flush=True)
