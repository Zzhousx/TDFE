"""Configuration checks and output helpers."""
import runtime as R
import ranking as A
import json, os, hashlib
from pathlib import Path
import numpy as np

ROOT=R.ROOT
PROTOCOL=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))

def initialize():
    A.initialize()

def selected():
    return sorted([f for f in A.FOLDS.values() if [f.corpus,f.axis] in PROTOCOL['learned_axes']],
                  key=lambda f:({'TR':0,'DS':1,'SD':2}[f.corpus],f.id))

def ahash(a):
    a=np.asarray(a)
    payload=json.dumps(a.tolist(),ensure_ascii=True,default=str).encode() if a.dtype.hasobject else a.tobytes()
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+payload).hexdigest()

def identity(stage,**kwargs):
    config=dict(stage=stage,protocol_sha256=R.digest(ROOT/'protocol.json'),
                implementation_sha256=R.digest(ROOT/'evaluation.py'),
                boundary_sha256=R.digest(ROOT/'boundary.py'),
                common_sha256=R.digest(__file__),**kwargs)
    return config,R.sha_config(config),R.provenance()

def save(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)



def wilson(v,n):
    z=1.959963984540054;p=v/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    if v == 0:
        return 0.0, min(1.0,float(mid+half))
    if v == n:
        return max(0.0,float(mid-half)), 1.0
    return max(0.0,float(mid-half)), min(1.0,float(mid+half))

def cached(path, config_hash):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if R.sha_config(data['config']) != data['config_hash'] or data['config_hash'] != config_hash:
        raise ValueError(f'Configuration mismatch for {path.name}')
    return data

def stop(reason, **details):
    raise RuntimeError(f'{reason}: {details}')
