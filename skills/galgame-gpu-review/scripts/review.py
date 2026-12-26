"""Offline paired QA, with a compact handoff. No network or Codex calls from the report."""
from collections import Counter, defaultdict
from datetime import datetime
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import sys
from time import perf_counter
from portgpu import HOME, load_frame, inspect_image
from vision_cache import Review, measure, route

DEFAULT="The page, positions, labels, image content and button states should match."
LABELS={"exact":"像素相同","size":"尺寸不同","alpha":"透明度变化","localized":"局部差异",
        "widespread":"大范围差异","rounding_candidate":"微差候选","missing":"输入异常",
        "same":"未提示","suspect":"有疑点","uncertain":"不确定","skipped":"未推理",
        "check":"优先复核","local_inspect":"本机复核","spot":"微差抽检","identical":"像素相同",
        "asset":"资源编号不符","error":"模型不可用","critical":"指定重点",
        "top":"上部","center":"中部","bottom":"下部","left":"左侧","right":"右侧",
        "whole":"整幅","none":"无","unknown":"未知","low":"低","medium":"中","high":"高",
        "open":"未标记","accept":"人工已核对","escalate":"交给 Codex","defect":"已知缺陷"}

def pair(item):
    if isinstance(item,list) and len(item)==2:
        item=dict(original=item[0],port=item[1])
    if not isinstance(item,dict) or set(item)-{'original','port','expected','expected_id','observed_id','critical'}:
        raise ValueError("Unsupported pair. See references/usage.md")
    if not all(isinstance(item.get(k),str) and item[k].strip() for k in ('original','port')):
        raise ValueError('Each pair needs two paths')
    if not isinstance(item.get('critical',False),bool):raise ValueError("critical must be boolean")
    if not isinstance(item.get('expected',''),str) or len(item.get('expected',''))>240:
        raise ValueError("expected is limited to 240 characters")
    return item

def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def mark_store():
    HOME.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(HOME/"vision.sqlite3",timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS human(k TEXT PRIMARY KEY,state TEXT NOT NULL)")
    return db

def mark(db,key,state):
    if state not in ('open','accept','defect','escalate'):raise ValueError(state)
    with db: db.execute("INSERT OR REPLACE INTO human VALUES (?,?)",(key,state))

def marked(db,key):
    prev=db.execute("SELECT state FROM human WHERE k=?",(key,)).fetchone()
    return prev[0] if prev else 'open'

def hint(verdict):
    # The pilot collapsed different errors into one category. Keep the raw label
    # in JSON for evaluation but never tell a reviewer that this diagnoses text.
    kind=(verdict or {}).get("issue","skipped")
    return kind if kind in ("same","uncertain","skipped") else "suspect"

def compact(report):
    rows=report['rows']
    counts=Counter(r['route'] for r in rows)
    state=Counter(r['human'] for r in rows)
    marked_rows=[r for r in rows if r["human"] in ("defect","escalate")]
    lines=["本机视觉初筛，共 %d 对。%s。" % (len(rows),'，'.join(
              LABELS[k]+str(counts[k]) for k in ("check","local_inspect","spot","identical"))),
           f"人工已核对 {state['accept']}，已知缺陷 {state['defect']}，请求 Codex 复核 {state['escalate']}。"]
    if report.get("error"):lines.append("本地模型运行不完整。保留未处理项，请查报告。")
    if any(r.get('reason')=='missing' for r in rows):lines.append("存在缺失或无法读取的输入。")
    groups=defaultdict(list)
    for r in rows:
        if r['human']!='open' or r['route']=='identical':continue
        model=r.get("model") or {}
        groups[(r['route'],r['reason'],hint(model))].append(r)
    for (queue,why,issue),items in sorted(groups.items(),key=lambda g:(g[0][0],-len(g[1])))[:10]:
        top=max(items,key=lambda i:i['metrics'].get('changed',0))
        ids=','.join(str(it['id']) for it in items[:8])+('…' if len(items)>8 else '')
        lines.append(f"{LABELS[queue]} · {LABELS[why]} · 模型{LABELS[issue]} ×{len(items)} [编号 {ids}] 例 #{top['id']} 局部 {top['metrics'].get('focus',[])}")
    if len(groups)>10:lines.append('更多分组见 review.json。')
    if marked_rows:
        lines.append("以下编号对应同目录的 review.json。坐标为差异密集区域起点，非缺陷定论。")
        for r in marked_rows[:24]:
            v=r.get("model") or {}
            lines.append(f"#{r['id']} {LABELS[r['human']]} {LABELS[r['reason']]} 模型{LABELS[hint(v)]} {r['metrics'].get('focus',[])}")
        if len(marked_rows)>24:lines.append("其他 %d 项在本地报告中。"%(len(marked_rows)-24))
    else:
        lines.append("未指定升级项。模型意见仅用于排序，不能据此通过验收。")
    return '\n'.join(lines)+'\n'

def save(report,folder):
    report['brief_utf8_bytes']=len(compact(report).encode("utf-8"))
    for fn,txt in [("review.json",json.dumps(report,ensure_ascii=False,indent=2)),("brief.txt",compact(report))]:
        temp=folder/(fn+".partial")
        temp.write_text(txt,encoding="utf-8")
        temp.replace(folder/fn)

def analyze(src,folder,mechanical=False,progress=False):
    start=perf_counter()
    src=src.resolve()
    cfg=json.loads(src.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg.get('pairs'),list) or not cfg['pairs']:raise ValueError("Expected a non-empty pairs list")
    pairs=[pair(p) for p in cfg['pairs']]
    root=(src.parent/cfg.get("root",".")).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    report=dict(source=str(src),root=str(root),schema="vn-local-review-v1",rows=rows,mechanical=mechanical)
    noise=0
    with Review() as worker,closing(mark_store()) as db:
        for i,item in enumerate(pairs,1):
            a,b=(root/item[k] for k in ('original','port'))
            row=dict(id=i,pair=item,human="open",metrics={},model=None)
            rows.append(row)
            try:
                ai,bi=inspect_image(a),inspect_image(b)
                row["files"]=[ai,bi]
                x=load_frame(a,ai[0])
                y=x if ai[0]==bi[0] else load_frame(b,bi[0])
            except (OSError,ValueError,RuntimeError) as exc:
                row.update(reason="missing",route="check",input_error=str(exc)[:240])
                continue
            key=signature([str(a),str(b),ai,bi,item,"visual-policy-1"])
            row.update(key=key,human=marked(db,key))
            m=measure(x,y)
            why=m["reason"]
            mismatch=(("expected_id" in item or "observed_id" in item) and
                      ("expected_id" not in item or "observed_id" not in item
                       or item.get("expected_id")!=item.get("observed_id")))
            critical=mismatch or item.get('critical',False)
            row.update(metrics=m,reason='asset' if mismatch else ('critical' if critical else why))
            if why=="rounding_candidate":noise+=1
            spot=why=="rounding_candidate" and (noise-1)%10==0
            row["sample"]=spot
            needs_model=why not in ("exact","alpha","size") and (why!="rounding_candidate" or spot or critical)
            if row["human"]!='open' or mismatch:needs_model=False
            if needs_model and not mechanical and not report.get("error"):
                try:
                    row['model']=worker.compare(x,y,item.get('expected',DEFAULT))
                except (OSError,RuntimeError,ValueError,KeyError,IndexError,TypeError,TimeoutError) as exc:
                    report['error']=str(exc)[:400]
                    row["model_error"]=True
            row["route"]=route(m,row['model'],critical)
            if spot or (needs_model and row['model'] is None):
                row["route"]="check"
            if progress and (i==1 or i%10==0):
                print(f"本机处理 {i}/{len(pairs)} · 新推理 {worker.stats['inferences']} · 复用 {worker.stats['reused']}",flush=True)
            del x,y
    report.update(stats=worker.stats,elapsed_s=round(perf_counter()-start,3))
    report['queue']=dict(Counter(r['route'] for r in rows))
    save(report,folder)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path,help='Paired captures manifest or a prior review.json')
    p.add_argument('--output',type=Path,help='A NEW folder. Defaults to reports/review-<timestamp>.')
    p.add_argument('--mechanical',action='store_true',help='Do not load a model')
    p.add_argument('--view',action='store_true',help='Open local visual inspection window')
    args=p.parse_args()
    if args.manifest.name=='review.json' and json.loads(args.manifest.read_text('utf-8-sig')).get("schema")=="vn-local-review-v1":
        folder=args.manifest.resolve().parent
        report=json.loads(args.manifest.read_text('utf-8-sig'))
        if report.get("schema")!="vn-local-review-v1":raise ValueError("Unknown report")
    else:
        folder=args.output or HOME/'reports'/datetime.now().strftime("review-%Y%m%d-%H%M%S-%f")
        report=analyze(args.manifest,folder,args.mechanical,args.view)
    print(compact(report).strip())
    stats=report.get("stats",{})
    print("本机新推理",stats.get('inferences',0),"缓存复用",stats.get('reused',0))
    print("本地报告",folder)
    if args.view:
        from review_viewer import show
        show(report,folder)
    if report.get("error") or any(r['reason']=='missing' for r in report['rows']):sys.exit(2)

if __name__=='__main__':main()
