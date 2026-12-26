"""Local Windows / RX 9070 porting utilities. Input trees are read-only."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter as clock
import numpy as np
from PIL import Image, __version__ as pillow_version
from opencl_gpu import GPU, MiB, SOURCE

from storage import DATA as HOME
FORMATS = {".png", ".bmp", ".webp", ".jpg", ".jpeg"}
VERSION = "rgba-sad-v1/" + pillow_version + "/" + hashlib.sha256(SOURCE).hexdigest()
WORKERS = 6


def inspect_image(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Split animated file into separate frames first: {path}")
        if im.width > 65535 or im.width * im.height > 64_000_000:
            raise ValueError(f"Image too large: {path}")
        return (hashlib.sha256(data).hexdigest(), im.size, len(data))


def inventory(root):
    if not root.is_dir():
        raise ValueError(f"Folder missing: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in FORMATS and p.is_file())
    if not paths:
        raise ValueError(f"No supported images in {root}")
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(paths, pool.map(inspect_image, paths)))


def load_frame(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Input changed during this run: {path}")
    with Image.open(BytesIO(data)) as im:
        return np.asarray(im.convert("RGBA"))


def decode(paths, index, dest):
    def one(i):
        p = paths[i]
        dest[i] = load_frame(p, index[p][0])
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, range(len(paths))))


def manifest(index, root):
    return [{"path": p.relative_to(root).as_posix(), "size": size, "bytes": length, "sha256": digest}
            for p, (digest, size, length) in index.items()]


def shifts(radius):
    xy = list(itertools.product(range(-radius, radius+1), repeat=2))
    xy.sort(key=lambda p: (p[0]**2+p[1]**2, p))
    return np.array([(0, 1, x, y) for x, y in xy], np.int32)


def run_align(args, get_gpu):
    t = clock()
    idx = {p:inspect_image(p) for p in (args.original, args.port)}
    w, h = idx[args.original][1]
    if idx[args.port][1] != (w,h):
        raise ValueError("Dimensions differ. Use equal-size captures, no automatic resize.")
    x, y, ww, hh = args.roi or (0,0,w,h)
    r = args.radius
    if not (0 <= x and 0 <= y and x+ww <= w and y+hh <= h and 0 <= r <= 64 and 2*r < min(ww,hh)):
        raise ValueError("Invalid ROI or radius. Radius must be 0..64, smaller than half each side.")
    frames = np.empty((2,hh,ww,4), np.uint8)
    for i, p in enumerate((args.original, args.port)):
        frames[i] = load_frame(p, idx[p][0])[y:y+hh,x:x+ww]
    jobs = shifts(r)
    result = get_gpu().compute(frames, jobs, r, args.vram_mib)
    best = int(result.argmin())
    # Score the full ROI unshifted as well. Alignment may never mask a changed border.
    diff = np.bitwise_xor(frames[0].view(np.uint32), frames[1].view(np.uint32))[:,:,0]
    row = np.flatnonzero(diff.any(axis=1))
    col = np.flatnonzero(diff.any(axis=0))
    changed = int(np.count_nonzero(diff))
    box = [int(x+col[0]),int(y+row[0]),int(x+col[-1]+1),int(y+row[-1]+1)] if changed else None
    return dict(command="align", original=str(args.original), port=str(args.port),
                input_sha256=[idx[p][0] for p in (args.original,args.port)], roi=[x,y,ww,hh],
                unshifted_changed_pixels=changed, unshifted_bbox_xyxy_exclusive=box,
                radius=r, shifts=len(jobs), compared_pixels_per_shift=(ww-2*r)*(hh-2*r),
                zero_sad=int(result[0]), best_sad=int(result[best]), best_dx_dy=jobs[best,2:].tolist(),
                tied_minima=int((result==result[best]).sum()), elapsed_s=clock()-t)


def partitions(pairs, capacity):
    """Keep dense tiles of the pair grid together. Never materialize all frame pixels at once."""
    paths = list(dict.fromkeys(itertools.chain.from_iterable(pairs)))
    if len(paths) <= capacity:
        yield paths, pairs
        return
    tile = {p: k//(capacity//2) for k,p in enumerate(paths)}
    chunks = defaultdict(list)
    for a,b in pairs:
        chunks[tuple(sorted((tile[a],tile[b])))].append((a,b))
    for group in chunks.values():
        yield list(dict.fromkeys(itertools.chain.from_iterable(group))), group


def run_match(args, get_gpu):
    t = clock()
    root = args.folder.resolve()
    index = inventory(root)
    group = defaultdict(lambda: defaultdict(list))
    for p, (sha, size, _) in index.items():
        group[size][sha].append(p)
    report = dict(command="match", root=str(root), files=len(index),
                  unique_files=sum(map(len,group.values())), pairs=0,
                  cached_pairs=0, computed_pairs=0, exact_neighbors=0,
                  without_peer=[], nearest=[], inputs=manifest(index,root), cache_version=VERSION)
    rel = lambda p: p.relative_to(root).as_posix()
    with closing(sqlite3.connect(":memory:" if args.fresh else HOME/"pairs.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS scores (version TEXT, a TEXT, b TEXT, score INTEGER, "
                   "PRIMARY KEY(version, a, b)) WITHOUT ROWID")
        for (w,h), entries in group.items():
            if len(entries) == 1 and len(next(iter(entries.values()))) == 1:
                report["without_peer"].append(rel(next(iter(entries.values()))[0]))
                continue
            # Limit memory for quadratic workloads. Very large sets should be split by route.
            if len(entries) > 2000:
                raise ValueError(f"{w}x{h}: more than 2000 unique files. Split by route or chapter.")
            ids = sorted(entries)
            best = {}
            def consider(a,b,value):
                best[a] = min(best.get(a,(sys.maxsize,"")), (value,b))
                best[b] = min(best.get(b,(sys.maxsize,"")), (value,a))
            todo = []
            for i, a in enumerate(ids):
                cached = {} if args.fresh else dict(db.execute(
                    "SELECT b,score FROM scores WHERE version=? AND a=?", (VERSION,a)))
                for b in ids[i+1:]:
                    report["pairs"] += 1
                    if b in cached:
                        consider(a,b,cached[b])
                        report["cached_pairs"] += 1
                    else:
                        todo.append((a,b))
            if todo:
                prefetched = None
                # Decode the first dense group on the host while Windows opens GPU
                # counters and builds the kernel. No device allocation before budget().
                pre_ids = list(dict.fromkeys(itertools.chain.from_iterable(todo)))
                pre_bytes = len(pre_ids)*w*h*4
                if (not report["computed_pairs"] and not getattr(args,"serial_init",False)
                        and pre_bytes <= min(512,args.vram_mib-4)*MiB):
                    prefetched = np.empty((len(pre_ids),h,w,4),np.uint8)
                    with ThreadPoolExecutor(1) as loader:
                        ready = loader.submit(decode,[entries[s][0] for s in pre_ids],index,prefetched)
                        gpu = get_gpu()
                        ready.result()
                else:
                    gpu = get_gpu()
                capacity = (gpu.budget(args.vram_mib)-4*MiB)//(w*h*4)
                if capacity < 2:
                    raise MemoryError("Insufficient allowance for two frames plus work buffers")
                for tile, pairs in partitions(todo, capacity):
                    slot = {sha:i for i,sha in enumerate(tile)}
                    jobs = np.zeros((len(pairs),4),dtype=np.int32)
                    jobs[:,:2] = [(slot[a],slot[b]) for a,b in pairs]
                    if prefetched is not None and pre_ids==tile:
                        frames,prefetched = prefetched,None
                    else:
                        prefetched = None
                        frames = np.empty((len(tile),h,w,4),np.uint8)
                        decode([entries[sha][0] for sha in tile], index, frames)
                    values = gpu.compute(frames,jobs,0,args.vram_mib)
                    del frames
                    for (a,b), value in zip(pairs,values):
                        consider(a,b,int(value))
                    if not args.fresh:
                        with db:
                            db.executemany("INSERT OR REPLACE INTO scores VALUES (?,?,?,?)",
                                ((VERSION,a,b,int(v)) for (a,b),v in zip(pairs,values)))
                    report["computed_pairs"] += len(pairs)
            for sha,paths in entries.items():
                for i,p in enumerate(paths):
                    if len(paths)>1:
                        score, neighbor = 0, paths[1 if i==0 else 0]
                    else:
                        score, b = best[sha]
                        neighbor = entries[b][0]
                    if score == 0:
                        report["exact_neighbors"] += 1
                    report["nearest"].append(dict(path=rel(p), neighbor=rel(neighbor), sad=score,
                                                  mae_rgba=score/(w*h*4)))
    report["nearest"].sort(key=lambda x:-x["mae_rgba"])
    report["elapsed_s"] = clock()-t
    return report


def present(report, out):
    if out:
        with out.open("x",encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    brief = {k:v for k,v in report.items() if k not in
             ("nearest","inputs","cache_version","scenes","events","input_sha256","input_signatures")}
    print(json.dumps(brief if out else report, ensure_ascii=False, indent=2))
    if out:
        print("Report",out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="9070", help="Substring of GPU board or device name")
    parser.add_argument("--vram-mib", type=int, default=1024, help="Ceiling on OpenCL buffers")
    parser.add_argument("--out", type=Path, help="Write a NEW detailed JSON file, print only summary")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    assembly_parser = sub.add_parser("assemble",help="Check a manifest of layered scenes against captures")
    assembly_parser.add_argument("manifest",type=Path)
    assembly_parser.add_argument("--fresh", action="store_true")
    batch_parser = sub.add_parser("batch",help="Diagnose multiple original/port pairs in one session")
    batch_parser.add_argument("manifest",type=Path)
    batch_parser.add_argument("--fresh", action="store_true")
    m = sub.add_parser("match",help="Find nearest same-size screenshot for every file")
    m.add_argument("folder",type=Path)
    m.add_argument("--fresh",action="store_true",help="Skip persistent score cache (benchmark only)")
    a = sub.add_parser("align",help="Diagnose shifts, positive = right/down in port")
    a.add_argument("original",type=Path)
    a.add_argument("port",type=Path)
    a.add_argument("--roi",nargs=4,type=int,metavar=("X","Y","W","H"))
    a.add_argument("--radius",type=int,default=12)
    args = parser.parse_args()
    if args.cmd in ("assemble","batch","match") and not args.fresh:
        HOME.mkdir(parents=True,exist_ok=True)
    if args.out and args.out.exists():
        parser.error(f"Output exists, choose a new report: {args.out}")
    if not 8 <= args.vram_mib <= 4096:
        parser.error("--vram-mib must be 8..4096")
    with ExitStack() as stack:
        gpu = None
        def get_gpu():
            nonlocal gpu
            if gpu is None:
                gpu = stack.enter_context(GPU(args.gpu))
            return gpu
        if args.cmd == "assemble":
            from assembly import assemble
            present(assemble(args),args.out)
            return
        if args.cmd == "info":
            report = {"buffer_budget_bytes":get_gpu().budget(args.vram_mib)}
        elif args.cmd == "align":
            report = run_align(args,get_gpu)
        elif args.cmd == "match":
            report = run_match(args,get_gpu)
        elif args.cmd == "batch":
            from batch import batch
            report = batch(args,get_gpu)
        report["gpu"] = gpu.stats() if gpu else None
        present(report,args.out)


if __name__ == "__main__":
    main()
