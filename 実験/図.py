"""結果のファイル（結果フォルダ）から、記事の図を作る。出力は1つ上のフォルダ。"""
import json,os,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for w in ('Regular','Bold'):          # 日本語の字体。別の場所にある時は、ここを直す
    p=f'C:/Windows/Fonts/NotoSansJP-{w}.otf'
    if os.path.exists(p): fm.fontManager.addfont(p)
plt.rcParams.update({'font.family':'Noto Sans JP','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b9c0c4','xtick.color':'#4a5560','ytick.color':'#4a5560','axes.labelcolor':'#4a5560','text.color':'#1c242b','axes.grid':True,'grid.color':'#e8ebed','axes.axisbelow':True,'figure.facecolor':'white'})
H=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(H,'..'); R=os.path.join(H,'結果')
C=dict(er='#1f6f9f',kaoru='#c2412d',k0='#b07a12',gpm='#2b8a5a',ref='#858d94')
def load(n): return json.load(open(os.path.join(R,n+'.json'),encoding='utf-8'))
def by(rows,key):
    g=collections.defaultdict(list)
    for r in rows: g[r[key]].append(100*r['acc'])
    return {k:(np.mean(v),np.std(v,ddof=1)) for k,v in sorted(g.items())}
def curve(ax,d,per,color,label,ls='-',mk='o'):
    x=np.array([k*per/1000 for k in d]); m=np.array([v[0] for v in d.values()]); s=np.array([v[1] for v in d.values()])
    ax.errorbar(x,m,yerr=s,color=color,lw=2,ls=ls,marker=mk,ms=6,capsize=3,label=label)
def fig_memory(prefix,per,gpm_rows,er,ka,k0,joint,sgd,fname,xl,ylim,gpm_cols,xt=None,lx=.01,fix=None):
    f,ax=plt.subplots(figsize=(9.2,5.6)); ax.set_xscale('log')
    curve(ax,by(er,'M'),per,C['er'],'復習（ER）'); curve(ax,by(ka,'M'),per,C['kaoru'],'薫の方法（残した例だけを数える）',mk='s')
    d=by(ka,'M'); ax.plot([(m*per+4*np.mean([r['basis_num'] for r in ka if r['M']==m]))/1000 for m in d],[v[0] for v in d.values()],color=C['kaoru'],lw=1.4,ls='--',marker='s',ms=6,mfc='white',zorder=5,label='薫の方法（学習中に使う行列も数える）')
    if k0: curve(ax,by(k0,'M'),per,C['k0'],'薫の方法から射影を抜いた物',ls='--',mk='^')
    for q,mk,lab,sel in ((0,'D','GPM（行列は1個4バイト）',gpm_rows[0]),(1,'*','GPM（行列を1個1バイトに丸めた）',gpm_rows[1])):
        a=[100*r['acc'] for r in sel]; n=np.mean([r['basis_num'] for r in sel]); kb=(n*(4 if q==0 else 1)+(4*gpm_cols if q else 0))/1000
        ax.errorbar([kb],[np.mean(a)],yerr=[np.std(a,ddof=1)],color=C['gpm'],marker=mk,ms=11 if q==0 else 15,capsize=3,ls='none',label=lab)
    if fix: a=[100*r['acc'] for r in fix]; ax.errorbar([np.mean([r['basis_num']+4*sum(r['ranks'][-1]) for r in fix])/1000],[np.mean(a)],yerr=[np.std(a,ddof=1)],color=C['gpm'],marker='*',ms=15,mfc='white',mew=1.6,capsize=3,ls='none',label='GPM（丸めて、使う時に直角に直した）')
    if joint: ax.axhline(joint,color=C['ref'],ls=':',lw=1.5); ax.text(lx,joint+.08,'それまでの課題を全部使って学ぶ（参考）',transform=ax.get_yaxis_transform(),va='bottom',fontsize=11,color=C['ref'])
    if sgd is not None and ylim[0]<sgd: ax.axhline(sgd,color=C['ref'],ls=':',lw=1.5); ax.text(lx,sgd+.08,'順に学ぶだけ',transform=ax.get_yaxis_transform(),va='bottom',fontsize=11,color=C['ref'])
    ax.set_xlabel(xl); ax.set_ylabel('10課題の平均の正答率（%）'); ax.set_ylim(*ylim)
    if xt: ax.set_xticks(xt); ax.set_xticklabels([f'{v:,}' for v in xt]); ax.minorticks_off()
    ax.legend(frameon=False,fontsize=11.5,loc='lower right'); f.savefig(os.path.join(OUT,fname),dpi=170,bbox_inches='tight',pad_inches=.15); plt.close(f)
