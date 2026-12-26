"""Compare normal alpha compositing against a captured frame entirely on the GPU."""
from collections import defaultdict
from contextlib import ExitStack, closing
import ctypes as c
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter as clock
import numpy as np
from opencl_gpu import GPU, I, P, Z, check, MiB
from portgpu import HOME, inspect_image, load_frame, pillow_version

KERNEL = Path(__file__).with_name("layers.cl").read_bytes()
REV = "assembly1/"+pillow_version+"/"+hashlib.sha256(KERNEL).hexdigest()


def dispatch(gpu, atlas, scenes, layers, size, limit):
    w,h = size
    tiles = (w*h+127)//128
    out = np.empty((len(scenes),tiles,4),np.uint32)
    cost = sum(arr.nbytes for arr in (atlas,scenes,layers,out))
    if cost > gpu.budget(limit):
        raise MemoryError("Insufficient GPU headroom for assembly batch")
    gpu.peak_bytes = max(gpu.peak_bytes,cost)
    with ExitStack() as stack:
        def allocate(arr,flags):
            p = P(gpu.make(stack,"Buffer",gpu.ctx,flags,arr.nbytes,None))
            if flags==4:
                gpu.write(p,arr)
            return p
        args = [allocate(a,4) for a in (atlas,scenes,layers)]+[allocate(out,2),I(w),I(h)]
        for i,arg in enumerate(args):
            check(gpu.lib.SetKernelArg(gpu.kernel,i,c.sizeof(arg),c.byref(arg)))
        event, read = P(),P()
        check(gpu.lib.EnqueueNDRangeKernel(gpu.queue,gpu.kernel,2,None,
              (Z*2)(tiles*128,len(scenes)),(Z*2)(128,1),0,None,c.byref(event)))
        stack.callback(gpu.lib.ReleaseEvent,event)
        check(gpu.lib.EnqueueReadBuffer(gpu.queue,args[3],1,0,out.nbytes,out.ctypes.data,0,None,c.byref(read)))
        stack.callback(gpu.lib.ReleaseEvent,read)
        gpu.kernel_s += gpu.duration(event)
        gpu.read_s += gpu.duration(read)
        gpu.dispatches += 1
    return [dict(sad=int(row[:,0].sum(dtype=np.uint64)),
                 changed_pixels=int(row[:,1].sum(dtype=np.uint64)),
                 max_channel_error=int(row[:,2].max()),
                 alpha_differences=int(row[:,3].sum(dtype=np.uint64))) for row in out]


def plan(settings,index):
    for item in settings["scenes"]:
        base, ref = item["base"],item["reference"]
        size = index[base][1]
        if index[ref][1] != size:
            raise ValueError(f"Size mismatch: {base}, {ref}")
        if len(item["layers"])>64:
            raise ValueError("At most 64 layers per scene")
        layers = []
        for layer in item["layers"]:
            if set(layer) - {"file","x","y","opacity"}:
                raise ValueError("Only straight RGBA source-over layers with integer positions supported")
            x,y,opacity = [layer.get(k,v) for k,v in (("x",0),("y",0),("opacity",255))]
            if (any(type(v) is not int for v in (x,y,opacity)) or not 0<=opacity<=255
                    or max(abs(x),abs(y))>1000000):
                raise ValueError("Invalid x, y or opacity")
            layers.append((layer["file"],x,y,opacity))
        config = [REV,index[base][0],index[ref][0],[(index[p][0],*v) for p,*v in layers]]
        key = hashlib.sha256(json.dumps(config).encode()).hexdigest()
        yield key,size,base,ref,layers


def assemble(args):
    t=clock()
    src=args.manifest.resolve()
    cfg=json.loads(src.read_text("utf-8-sig"))
    root=(src.parent/cfg.get("root",".")).resolve()
    paths=set()
    for scene in cfg["scenes"]:
        paths.update([scene["base"],scene["reference"]])
        paths.update(layer["file"] for layer in scene["layers"])
    if not paths:
        raise ValueError("Empty assembly manifest")
    index={p:inspect_image(root/p) for p in sorted(paths)}
    report=dict(command="assemble",manifest=str(src),root=str(root),input_signatures=index,
                cached=0,computed=0,scenes=[],gpu=None)
    entries=defaultdict(dict)
    records=defaultdict(list)
    with closing(sqlite3.connect(":memory:" if args.fresh else HOME/"pairs.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS assembly(key TEXT PRIMARY KEY,value TEXT)")
        for i,(key,size,base,ref,layers) in enumerate(plan(cfg,index)):
            rec=dict(index=i,reference=ref,key=key)
            report["scenes"].append(rec)
            prev=db.execute("SELECT value FROM assembly WHERE key=?",(key,)).fetchone()
            if prev:
                rec.update(json.loads(prev[0]))
                report["cached"]+=1
            else:
                records[key].append(rec)
                entries[size][key]=(base,ref,layers)
        if entries:
            with GPU(args.gpu,source=KERNEL,kernel_name=b"assemble") as gpu:
                for (w,h),data in entries.items():
                    todo=list(data)
                    while todo:
                        budget=gpu.budget(args.vram_mib)
                        assets={}
                        selected=[]
                        count=0
                        for key in todo[:64]:
                            base,ref,layers=data[key]
                            needed={p for p in [base,ref]+[l[0] for l in layers] if p not in assets}
                            extra=sum(index[p][1][0]*index[p][1][1] for p in needed)
                            cost=(count+extra)*4+(len(selected)+1)*(((w*h+127)//128)*16+2048)
                            if cost>budget:
                                break
                            for p in sorted(needed):
                                assets[p]=count
                                count+=index[p][1][0]*index[p][1][1]
                            selected.append(key)
                            if w*h*sum(max(1,len(data[k][2])) for k in selected)>=64_000_000:
                                break
                        if not selected:
                            raise MemoryError("Single scene exceeds buffer allowance")
                        atlas=np.empty((count,4),np.uint8)
                        backgrounds={data[k][0] for k in selected}
                        for p,offset in assets.items():
                            pixels=load_frame(root/p,index[p][0]).reshape(-1,4)
                            if p in backgrounds and pixels[:,3].min()!=255:
                                raise ValueError(f"Background must be fully opaque: {p}")
                            atlas[offset:offset+len(pixels)]=pixels
                            del pixels
                        desc,stack=[],[]
                        for key in selected:
                            base,ref,layers=data[key]
                            desc.append((assets[base],assets[ref],len(stack),len(layers)))
                            for p,x,y,opacity in layers:
                                stack.append((assets[p],*index[p][1],x,y,opacity))
                        results=dispatch(gpu,atlas,np.int32(desc),np.int32(stack or [[0]*6]),
                                         (w,h),args.vram_mib)
                        del atlas
                        with db:
                            for key,result in zip(selected,results):
                                for rec in records[key]:
                                    rec.update(result)
                                db.execute("INSERT OR REPLACE INTO assembly VALUES (?,?)",
                                           (key,json.dumps(result)))
                        report["computed"]+=len(selected)
                        todo=todo[len(selected):]
                report["gpu"]=gpu.stats()
    report["mismatches"]=[rec["index"] for rec in report["scenes"] if rec["changed_pixels"]]
    report["elapsed_s"]=clock()-t
    return report
