"""写真（CIFAR-100）の段階。使い方：python 実行_写真.py 段階名 ...。1本ごとに結果を書き足すので、止まっても続きから回せる。"""
import sys,itertools,collections
from 写真 import *
EP=10; S2=(900,901); S5=(0,1,2,3,4)
def grid(seeds,**kw): ks=list(kw); return [dict(zip(ks,v),seed=s) for v in itertools.product(*[kw[k] for k in ks]) for s in seeds]
def go(name,method,cfgs,split):
    rows=load(name); done={json.dumps({k:r[k] for k in c},sort_keys=True) for r in rows for c in cfgs if all(r.get(k)==v for k,v in c.items())}
    for c in cfgs:
        if json.dumps(c,sort_keys=True) in done: continue
        rows.append(run(method,c,split,ep=EP,log=False)); save(name,rows); print(name,c,round(100*rows[-1]['acc'],1),rows[-1]['sec'],'秒',flush=True)
    return rows
def best(names,by=()):
    g=collections.defaultdict(list)
    for n in names:
        for r in load(n): g[tuple(r.get(k) for k in by)+tuple((k,r.get(k)) for k in ('lr','eps','sr') if k in r)].append(r['acc'])
    out={}
    for k,v in g.items():
        key=k[:len(by)]; m=sum(v)/len(v)
        if key not in out or m>out[key][0]: out[key]=(m,dict(k[len(by):]))
    return {k:v[1] for k,v in out.items()}
a=sys.argv[1:]; FM=[int(x) for x in os.environ.get('FM','100,300,1000,3000').split(',')]
for st in a:
    if st=='ct_gpm':
        go('ct_gpm','gpm',grid(S2,lr=(.01,.03,.1),eps=(.97,)),'va'); lr=best(['ct_gpm'])[()]['lr']; go('ct_gpm','gpm',grid(S2,lr=(lr,),eps=(.95,.99)),'va')
    if st=='ct_gpm2': go('ct_gpm','gpm',grid(S2,lr=(.03,),eps=(.9,.85)),'va')
    if st=='ct_base':
        for me in ('joint','sgd'): go('ct_'+me,me,grid(S2,lr=(.01,.03,.1)),'va')
    if st=='ct_er': go('ct_er','er',grid(S2,M=FM,lr=(.01,.03,.1)),'va')
    if st=='ct_er2': go('ct_er','er',grid(S2,M=FM,lr=(.2,.3)),'va')          # 12/22 追加：試した中で一番大きい 0.1 が全部で選ばれたので、上を足した
    if st=='ct_kaoru': go('ct_kaoru','kaoru',grid(S2,M=FM,lr=(.01,.03,.1),eps=(.95,.97)),'va')
    if st=='cf_gpm':
        b=best(['ct_gpm'])[()]; print('GPM 選んだ設定',b); go('cf_gpm','gpm',grid(S5,**{k:(v,) for k,v in b.items()},q8=(0,1)),'te')
    if st in('cf_er','cf_kaoru'):
        b=best(['ct_er' if st=='cf_er' else 'ct_kaoru'],by=('M',)); print(st,b)
        go(st,'er' if st=='cf_er' else 'kaoru',[dict(c,M=M,**h) for (M,),h in sorted(b.items()) for c in grid(S5)],'te')
    if st=='cf_base':
        for me in ('joint','sgd'): b=best(['ct_'+me])[()]; print(me,b); go('cf_'+me,me,grid(S5,**{k:(v,) for k,v in b.items()}),'te')
