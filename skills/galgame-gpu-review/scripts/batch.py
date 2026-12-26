"""Batch registration diagnostics. Scores are hints, never acceptance decisions."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter as clock
import numpy as np
from portgpu import HOME, VERSION, WORKERS, MiB, decode, shifts, inspect_image


def bounded_scores(frames, jobs, r, gpu, limit):
    """Exact minimum and tie count. Other scores may be replaced by UINT64_MAX."""
    n,h,w,_ = frames.shape
    if getattr(gpu,"exhaustive",False) or h-2*r <= 64 or jobs.shape[1] < 49:
        return gpu.compute(frames,jobs.reshape(-1,4),r,limit).reshape(len(jobs),-1),0
    # Choose a high-contrast horizontal band per pair. Include +/-r rows of context
    # from the second image, so every band error is a subset of the full error.
    band = 32
    compact = np.empty((2*len(jobs),band+2*r,w,4),dtype=np.uint8)
    probe = jobs.copy()
    upper = np.empty(len(jobs),dtype=np.uint64)
    for k, line in enumerate(jobs):
        i,j = line[0,:2]
        a=frames[i,r:h-r,r:w-r]
        b=frames[j,r:h-r,r:w-r]
        upper[k] = np.abs(a.astype(np.int16)-b).sum(dtype=np.uint64)
        scan = a[::4,::4,:3].astype(np.int16)
        energy = np.abs(np.diff(scan,axis=1)).sum(axis=(1,2))
        start = 4*int(np.convolve(energy,np.ones(band//4),mode="valid").argmax())
        start = min(start,h-2*r-band)
        compact[2*k:2*k+2] = frames[[i,j],start:start+band+2*r]
        probe[k,:,:2] = (2*k,2*k+1)
    lower = gpu.compute(compact,probe.reshape(-1,4),r,limit).reshape(len(jobs),-1)
    del compact
    # Strict rejection only. Even exact ties with (0,0) must survive.
    keep = lower <= upper[:,None]
    keep[:,0] = False  # (0,0) is already exact
    scores = np.full(lower.shape,np.iinfo(np.uint64).max,dtype=np.uint64)
    scores[:,0] = upper
    if keep.any():
        scores[keep] = gpu.compute(frames,jobs[keep],r,limit)
    return scores,int(keep.size-len(jobs)-keep.sum())


def difference(a,b):
    mask = (a.view(np.uint32) != b.view(np.uint32))[:,:,0]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    count = int(mask.sum())
    box = [int(cols[0]),int(rows[0]),int(cols[-1]+1),int(rows[-1]+1)] if count else None
    return count,box


def batch(args,get_gpu):
    t = clock()
    src = args.manifest.resolve()
    settings = json.loads(src.read_text("utf-8-sig"))
    base = (src.parent / settings.get("root",".")).resolve()
    r = settings["radius"]
    if type(r) is not int or not 0 <= r <= 64:
        raise ValueError("radius must be an integer from 0 to 64")
    pairs = settings["pairs"]
    if not pairs or not all(isinstance(row,list) and len(row)==2 and
                            all(isinstance(path,str) for path in row) for row in pairs):
        raise ValueError('Each pair must be ["original.png","port.png"]')
    paths = list(dict.fromkeys(s for row in pairs for s in row))
    with ThreadPoolExecutor(WORKERS) as pool:
        index = dict(zip(paths,pool.map(inspect_image,[base/s for s in paths])))
    report = dict(command="batch", pairs=len(pairs), root=str(base), radius=r,
                  input_signatures=index, identical_files=0, cached=0,
                  computed=0, positions=0, pruned=0, scenes=[], mismatched_sizes=0)
    groups = defaultdict(dict)
    with closing(sqlite3.connect(":memory:" if args.fresh else HOME/"pairs.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS offsets(key TEXT PRIMARY KEY, value TEXT)")
        for a,b in pairs:
            sha, size, _ = index[a]
            sha2, size2, _ = index[b]
            rec = {"original":a, "port":b}
            report["scenes"].append(rec)
            if size != size2:
                rec["status"]="size_mismatch"
                report["mismatched_sizes"]+=1
                continue
            if sha == sha2:
                rec.update(status="same_file", changed_pixels=0)
                report["identical_files"]+=1
                continue
            if min(size)<=2*r:
                raise ValueError(f"radius too large for {a}")
            key = f"batch1/{VERSION}/{sha}/{sha2}/{r}"
            prev = db.execute("SELECT value FROM offsets WHERE key=?", (key,)).fetchone()
            if prev:
                rec.update(json.loads(prev[0]))
                report["cached"]+=1
            else:
                groups[size].setdefault(key,[]).append(rec)
        for (w,h), entries in groups.items():
            gpu = get_gpu()
            grid = shifts(r)
            capacity = min(256,1_500_000//len(grid),
                           (gpu.budget(args.vram_mib)-4*MiB)//(2*w*h*4))
            if capacity <= 0:
                raise MemoryError("Insufficient GPU buffer allowance for two frames")
            keys = list(entries)
            for start in range(0,len(keys),capacity):
                chunk = keys[start:start+capacity]
                paths = list(dict.fromkeys(s for k in chunk for s in
                    (entries[k][0]["original"],entries[k][0]["port"])))
                frames = np.empty((len(paths),h,w,4),np.uint8)
                decode([base/s for s in paths],{base/s:index[s] for s in paths},frames)
                jobs = np.tile(grid,(len(chunk),1,1))
                for line,k in enumerate(chunk):
                    rec=entries[k][0]
                    jobs[line,:,:2] = [paths.index(rec["original"]),paths.index(rec["port"])]
                scores,pruned=bounded_scores(frames,jobs,r,gpu,args.vram_mib)
                report["pruned"]+=pruned
                report["computed"]+=len(chunk)
                report["positions"]+=scores.size
                with db:
                    for line,k in enumerate(chunk):
                        values=scores[line]
                        best=int(values.argmin())
                        i,j=jobs[line,0,:2]
                        count,box=difference(frames[i],frames[j])
                        details=dict(status="different" if count else "same_pixels", changed_pixels=count,
                                     bbox_xyxy_exclusive=box, zero_sad=int(values[0]),
                                     best_sad=int(values[best]), best_dx_dy=grid[best,2:].tolist(),
                                     tied_minima=int((values==values[best]).sum()))
                        for rec in entries[k]:
                            rec.update(details)
                        db.execute("INSERT OR REPLACE INTO offsets VALUES (?,?)",(k,json.dumps(details)))
                del frames
    report["different"] = sum(rec["status"]=="different" for rec in report["scenes"])
    report["offset_candidates"] = sum(rec.get("best_dx_dy",[0,0])!=[0,0] for rec in report["scenes"])
    report["elapsed_s"]=clock()-t
    return report
