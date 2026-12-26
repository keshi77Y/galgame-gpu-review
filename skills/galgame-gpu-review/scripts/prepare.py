"""Offline inspection, same-relative-path pairing, and explicit opt-in provisioning."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import zipfile
from storage import DATA

LOCK=json.loads(Path(__file__).with_name('vision-lock.json').read_text('utf-8'))
FILES=LOCK["files"]
ASSETS=DATA/'local-model'

def verified(path,digest):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()==digest

def missing(verify):
    need=[]
    for name,(size,digest) in FILES.items():
        path=ASSETS/name
        if not path.is_file() or path.stat().st_size!=size or (verify and not verified(path,digest)):
            need.append(name)
    return need

def install():
    if os.name!='nt':
        raise RuntimeError("The pinned Vulkan runtime requires 64-bit Windows.")
    need=missing(True)
    if not need:
        print("Verified installed files. No downloads.")
        return
    for name in need:
        if (ASSETS/name).exists():
            raise FileExistsError(f"Review damaged file before replacing it: {name}")
    ASSETS.mkdir(parents=True,exist_ok=True)
    cost=sum(FILES[n][0] for n in need)
    if shutil.disk_usage(ASSETS).free < cost+1024**3:
        raise RuntimeError(f"Allow {cost} bytes plus 1 GiB of workspace")
    def fetch(url,path,digest):
        if not url.startswith(('https://github.com/ggml-org/llama.cpp/releases/download/',
                               'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/')):
            raise ValueError('Unexpected source in manifest')
        with urlopen(url,timeout=180) as src,path.open('xb') as dst:
            shutil.copyfileobj(src,dst,1024**2)
        if not verified(path,digest):
            raise ValueError('Unexpected download hash')
    with tempfile.TemporaryDirectory(dir=ASSETS,prefix='setup_') as tmp:
        temp=Path(tmp)
        runtime=[n for n in need if n.startswith("b8500/")]
        if runtime:
            z=temp/'vulkan.zip'
            fetch(LOCK['release'],z,LOCK['archive_sha256'])
            with zipfile.ZipFile(z) as archive:
                for name in runtime:
                    flat=Path(name).name
                    path=temp/flat
                    with archive.open(flat) as src,path.open('xb') as dst:
                        shutil.copyfileobj(src,dst)
                    if not verified(path,FILES[name][1]):raise ValueError(name)
                    (ASSETS/'b8500').mkdir(exist_ok=True)
                    path.rename(ASSETS/name)
        for name in need:
            if name in runtime:continue
            if Path(name).name!=name or not name.endswith(".gguf"):raise ValueError(name)
            print("Downloading",name,flush=True)
            path=temp/name
            fetch(LOCK['model']+name,path,FILES[name][1])
            path.rename(ASSETS/name)
    print("Verified files installed",len(need))

def pairs(left,right,out):
    left,right=left.resolve(),right.resolve()
    def folder(root):
        if not root.is_dir(): raise NotADirectoryError(root)
        return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
                and p.suffix.lower() in {".png",".bmp",".webp",".jpg",".jpeg"}}
    a,b=folder(left),folder(right)
    paths=sorted(a|b)
    if not paths:raise ValueError("No supported images")
    # Union retains missing pairs in the review report.
    rows=[[str(left/name),str(right/name)] for name in paths]
    with out.open('x',encoding='utf-8') as stream:
        json.dump(dict(radius=12,pairs=rows),stream,ensure_ascii=False,indent=2)
    print(f"Pairs {len(a&b)}, missing reference {len(b-a)}, missing port {len(a-b)}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('doctor')
    d.add_argument('--verify',action='store_true',help='Check pinned hashes as well as sizes')
    q=sub.add_parser('pairs')
    for name in ('reference','port','out'):q.add_argument(name,type=Path)
    sub.add_parser('install-model',help="Download the pinned 6.3 GB Windows model and runtime")
    a=p.parse_args()
    if a.cmd=='pairs':return pairs(a.reference,a.port,a.out)
    if a.cmd=='install-model':return install()
    deps=[n for n in ('PIL','numpy') if importlib.util.find_spec(n) is None]
    print(json.dumps(dict(data_dir=str(DATA),python=sys.version.split()[0],missing_python_modules=deps,
                      missing_or_invalid_files=len(missing(a.verify)),checked_hashes=a.verify,
                      windows=os.name=='nt'),ensure_ascii=False))

if __name__=='__main__':main()
