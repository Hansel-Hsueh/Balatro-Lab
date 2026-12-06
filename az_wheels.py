"""Fetch checked PyPI wheels for the local Windows CPU experiment, using PyPI SHA256s."""
import sys,zipfile,hashlib,subprocess,urllib.request,json,concurrent.futures
from pathlib import Path
pkgs={'setuptools':'80.9.0','torch':'2.10.0','filelock':'3.20.3','sympy':'1.14.0','mpmath':'1.3.0','networkx':'3.4.2','jinja2':'3.1.6','markupsafe':'3.0.3','fsspec':'2025.12.0','maturin':'1.10.2'}
dest=Path('.runtime/azwheels');dest.mkdir(parents=True,exist_ok=True)
def one(item):
 name,ver=item
 with urllib.request.urlopen('https://pypi.org/pypi/'+name+'/'+ver+'/json',timeout=18) as f:j=json.load(f)
 def pref(x):
  n=x['filename'];return (20 if 'cp312-cp312-win_amd64' in n else 10 if 'py3-none-win_amd64' in n else 5 if n.endswith('none-any.whl') else -1)
 v=max(j['urls'],key=pref);assert pref(v)>=0,v['filename']
 path=dest/v['filename']
 if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=v['digests']['sha256']:
  p=subprocess.run(['curl.exe','-fsSL','--retry','2','--max-time','150',v['url'],'-o',str(path)],check=True)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==v['digests']['sha256']
 print(name,path.stat().st_size,flush=True)
with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(one,pkgs.items()))
