"""Local result store. Persists structured measurements only, never the input frames."""
from contextlib import ExitStack, closing
import hashlib
import json
import sqlite3
from time import perf_counter
from pathlib import Path
import numpy as np
from PIL import __version__
import local_vision as vl
from storage import DATA

# Leave the inference implementation and its content signature unchanged.
# The verified weights and private caches live outside the published skill.
vl.ASSETS=DATA/"local-model"
vl.SERVER=vl.ASSETS/"b8500"/"llama-server.exe"

# The original Windows distribution used CRLF in its lock and an extra
# terminal LF in local_vision.py. Only this exact normalized build can
# reuse its predictions. All future changes keep their own signature.
def runtime_id():
    version=vl.signature()
    if version=="5ba6e2831b10cef23b081178c1687e6dc1093a7bd7f2a546030c95f4e4973226":
        return "6fc7079728de14dff9b9139776257be4cd9bc28f0dbffa4773f9cad2192100d3"
    return version


def digest(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def identity(a,b,expected):
    return [str(a.shape),digest(a),str(b.shape),digest(b),expected]


class Review(ExitStack):
    def __init__(self):
        super().__init__()
        DATA.mkdir(parents=True,exist_ok=True)
        self.db=self.enter_context(closing(sqlite3.connect(DATA/"vision.sqlite3",timeout=20)))
        self.db.execute("CREATE TABLE IF NOT EXISTS judgments(k TEXT PRIMARY KEY,result TEXT NOT NULL)")
        self.stats=dict(runtime=runtime_id(),inferences=0,reused=0,local_tokens=0,hardware={})
        self.engine=None

    def compare(self,a,b,expected='',ids=None):
        inputs=ids if ids is not None else identity(a,b,expected)
        key=hashlib.sha256(json.dumps([self.stats['runtime'],__version__,inputs],sort_keys=True).encode()).hexdigest()
        cached=self.db.execute("SELECT result FROM judgments WHERE k=?",(key,)).fetchone()
        if cached:
            self.stats["reused"]+=1
            return dict(json.loads(cached[0]),cached=True,key=key)
        if self.engine is None:
            self.engine=self.enter_context(vl.session(self.stats["hardware"]))
        out=self.engine.compare(a,b,expected)
        self.stats['inferences']+=1
        self.stats['local_tokens']+=out["local_usage"].get("total_tokens",0)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO judgments VALUES (?,?)",(key,json.dumps(out)))
        return dict(out,cached=False,key=key)


def measure(a,b):
    if a.shape!=b.shape:
        return dict(reason="size",shapes=[a.shape,b.shape])
    d=np.abs(a.astype(np.int16)-b)
    h,w=a.shape[:2]
    mask=d.max(axis=2)
    y,x=np.where(mask>0)
    k=len(y)
    box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if k else []
    peak=int(mask.max())
    alpha=int(np.count_nonzero(d[:,:,3]))
    if k==0: why="exact"
    elif alpha: why="alpha"
    elif peak<=1 and k<=w*h*0.005: why="rounding_candidate"
    elif k>=w*h*0.01: why="widespread"
    else: why="localized"
    # Strongest 32x32 patch. A hint for a reviewer, not the complete difference rectangle.
    iy,ix=(np.unravel_index(int(np.argmax(np.add.reduceat(
        np.add.reduceat(mask,np.arange(0,h,32),axis=0),np.arange(0,w,32),axis=1))),
        ((h+31)//32,(w+31)//32))) if k else (0,0)
    return dict(reason=why,changed=k,pixels=w*h,peak=peak,alpha_changed=alpha,
                bbox=box,focus=[int(ix*32),int(iy*32)] if k else [])


def route(metrics,verdict,critical=False):
    if critical or metrics["reason"] in ("alpha","size","widespread"):
        return "check"
    if metrics["reason"]=="exact":
        return "identical"
    if metrics["reason"]=="rounding_candidate":
        if verdict and verdict["issue"]!="same": return "check"
        return "spot"
    if verdict and verdict["issue"]=="same" and verdict["confidence"]=="high":
        return "local_inspect"
    return "check"
