"""Local-only contact review. Keep the original images and detailed findings on disk."""
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk, ImageChops
from portgpu import load_frame
from review import mark_store,mark,marked,save,LABELS,signature,hint

BG='#101923'
PANEL='#1c2a39'
INK='#f5f7fa'
MUTED='#aec1d2'
ACCENT='#72dfb2'

def show(report,folder,testing=False):
    root=tk.Tk()
    root.title('VN-GPU   ·   本机画面对照')
    root.geometry('1380x820')
    root.minsize(960,600)
    root.configure(bg=BG)
    root.option_add('*Font',('Microsoft YaHei UI',10))
    db=mark_store()
    rows=sorted(report['rows'],key=lambda r:(['check','local_inspect','spot','identical'].index(r["route"]),r['id']))
    path=Path(report['root'])
    if not rows:
        db.close()
        root.destroy()
        return
    def label(parent,text='',color=INK,**opt):
        return tk.Label(parent,text=text,bg=parent['bg'],fg=color,anchor='w',**opt)
    def button(parent,text,fn,bg=PANEL):
        b=tk.Button(parent,text=text,bg=bg,fg=INK,activebackground='#33506c',
                    activeforeground=INK,relief='flat',bd=0,padx=10,pady=7,command=fn)
        b.pack(side='left',padx=(0,6))
        return b
    def frame(parent,bg=BG):
        return tk.Frame(parent,bg=bg)
    header=frame(root)
    header.pack(fill='x',padx=18,pady=12)
    label(header,'VN-GPU   /   画面对照',ACCENT,font=('Microsoft YaHei UI',16,'bold')).pack(side='left')
    count=label(header,color=MUTED)
    count.pack(side='right')
    body=frame(root)
    body.pack(fill='both',expand=True,padx=18,pady=(0,16))
    sidebar=frame(body,PANEL)
    sidebar.pack(side='left',fill='y',padx=(0,16))
    label(sidebar,'复核顺序    ·    原始编号',MUTED).pack(padx=12,pady=12,anchor='w')
    box=tk.Listbox(sidebar,width=26,background=PANEL,fg=INK,selectbackground='#355474',
                   selectforeground='white',activestyle='none',exportselection=False,bd=0,highlightthickness=0)
    box.pack(fill='both',expand=True)
    main=frame(body)
    main.pack(side='left',fill='both',expand=True)
    title=label(main,font=('Microsoft YaHei UI',12,'bold'))
    title.pack(fill='x',pady=(0,5))
    info=label(main,color=MUTED)
    info.pack(fill='x',pady=(0,10))
    actions=frame(main)
    actions.pack(side='bottom',fill='x')
    shortcut=label(main,'← → 切换  ·  空格交替看原版和移植版  ·  点击画面查看原尺寸局部  ·  标记仅写入本机',MUTED)
    shortcut.pack(side='bottom',fill='x',pady=10)
    modes=frame(main)
    modes.pack(side='bottom',fill='x',pady=(8,0))
    canvas=tk.Canvas(main,bg='#070e15',highlightthickness=0)
    canvas.pack(fill='both',expand=True)
    state=dict(i=0,mode='both',zoom=None,frames=None)
    def caption(r):
        return f"  {r['id']:03d}  {LABELS[r['route']]}  {LABELS[r['human']]}"
    for r in rows:
        if r.get("key"):r['human']=marked(db,r['key'])
        box.insert('end',caption(r))
    def status():
        done=sum(r['human']!='open' for r in rows)
        todo=sum(r['human']=='escalate' for r in rows)
        count.configure(text=f"{len(rows)} 对画面     已标记 {done}     交给 Codex {todo}     /     仅本地")
    def draw(*_):
        canvas.delete('all')
        canvas.refs=[]
        canvas.panes=[]
        width,height=canvas.winfo_width(),canvas.winfo_height()
        if width<30 or height<45:return
        if not state['frames']:
            canvas.create_text(width//2,height//2,text="图片缺失或原文件已变更，请重新运行清单。",fill=INK)
            return
        a,b=state['frames']
        mode=state['mode']
        items=[('原版',a),('移植版',b)]
        if mode=='ref':items=items[:1]
        if mode=='port':items=items[1:]
        if mode=='diff':
            if a.size!=b.size:
                canvas.create_text(width//2,height//2,text='尺寸不一致',fill=INK)
                return
            diff=ImageChops.difference(a,b)
            alpha=diff.getchannel('A')
            rgb=ImageChops.lighter(diff.convert("RGB"),Image.merge('RGB',(alpha,alpha,alpha)))
            items=[('RGBA 差异 × 6',rgb.point(lambda v:min(255,v*6)))]
        pw=width//len(items)
        for j,(text,im) in enumerate(items):
            w,h=im.size
            if state['zoom']:
                x,y=state['zoom']
                x0=max(0,min(w-pw+8,int(x-(pw-8)/2)))
                y0=max(0,min(h-height+40,int(y-(height-40)/2)))
                tile=im.crop((x0,y0,min(w,x0+pw-8),min(h,y0+height-40)))
                f=1
            else:
                x0=y0=0
                f=min((pw-8)/w,(height-40)/h,1)
                tile=im.resize((max(1,int(w*f)),max(1,int(h*f))),Image.Resampling.LANCZOS)
            offset=(pw*j+(pw-tile.width)//2,31+(height-34-tile.height)//2)
            photo=ImageTk.PhotoImage(tile)
            canvas.refs.append(photo)
            canvas.create_text(j*pw+12,15,text=f'{text}    {w} × {h}   {f:.0%}',anchor='w',fill=ACCENT)
            canvas.create_image(*offset,anchor='nw',image=photo)
            canvas.panes.append((offset,tile.size,f,x0,y0))
    def select(idx):
        idx=max(0,min(len(rows)-1,idx))
        state.update(i=idx,frames=None,zoom=None)
        box.selection_clear(0,'end')
        box.selection_set(idx)
        box.see(idx)
        r=rows[idx]
        v=r.get('model') or {}
        m=r['metrics']
        item=r['pair']
        title.configure(text=f"#{r['id']}   {Path(item['original']).name}    /    {Path(item['port']).name}")
        info.configure(text=f"{LABELS[r['reason']]}    差异像素 {m.get('changed','-')}    最大误差 {m.get('peak','-')}     模型{LABELS[hint(v)]}   /   {LABELS[r['human']]}")
        try:
            if r.get("key"):
                paths=[path/item[n] for n in ('original','port')]
                key=signature([str(paths[0]),str(paths[1]),*r['files'],item,'visual-policy-1'])
                if key!=r['key']:raise ValueError("Report signature mismatch")
                state['frames']=[Image.fromarray(load_frame(p,r['files'][j][0])) for j,p in enumerate(paths)]
        except (OSError,ValueError,RuntimeError):
            state['frames']=None
        status()
        draw()
    def go(delta):select(state['i']+delta)
    def mode(m):
        state['mode']=m
        draw()
    def zoom(xy):
        state['zoom']=xy
        draw()
    def click(e):
        if state['zoom']:zoom(None);return
        for (x,y),(w,h),f,x0,y0 in canvas.panes:
            if x<=e.x<x+w and y<=e.y<y+h:
                zoom((x0+(e.x-x)/f,y0+(e.y-y)/f))
                break
    def record(value):
        i=state['i']
        r=rows[i]
        if not state['frames']:return
        mark(db,r['key'],value)
        r['human']=value
        save(report,folder)
        box.delete(i)
        box.insert(i,caption(r))
        select(i if value=='open' else i+1)
    for text,m in [('并排','both'),('原版','ref'),('移植版','port'),('差异','diff')]:
        button(modes,text,lambda name=m:mode(name))
    button(modes,'定位差异',lambda:zoom(rows[state['i']]['metrics'].get('focus') or None))
    button(modes,'适应窗口',lambda:zoom(None))
    button(actions,'已核对',lambda:record('accept'),'#1c6552')
    button(actions,'已知缺陷',lambda:record('defect'),'#8e482e')
    button(actions,'标记待问',lambda:record('escalate'),'#305c8d')
    button(actions,'撤销标记',lambda:record('open'))
    button(actions,'上一对',lambda:go(-1))
    button(actions,'下一对',lambda:go(1))
    box.bind('<<ListboxSelect>>',lambda e:select(box.curselection()[0]) if box.curselection() else None)
    root.bind('<Left>',lambda e:go(-1))
    root.bind('<Right>',lambda e:go(1))
    root.bind('<space>',lambda e:mode('ref' if state['mode']=='port' else 'port'))
    canvas.bind('<Configure>',draw)
    canvas.bind('<Button-1>',click)
    try:
        if testing:root.withdraw()
        select(0)
        if testing:
            root.update_idletasks()
            assert state['frames']
            canvas.winfo_width=lambda:880
            canvas.winfo_height=lambda:540
            for m in ['ref','port','both','diff']:
                mode(m)
                assert canvas.refs
            zoom((128,128))
            select(1)
            assert state['frames']
            return
        root.mainloop()
    finally:
        db.close()
        if testing:root.destroy()
