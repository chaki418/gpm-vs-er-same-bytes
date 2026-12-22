"""段階を指定して回す。使い方：python 実行.py 段階名 [段階名 ...]。調整は検証用データと乱数 900,901。本番は試験用データと乱数 0〜4。"""
import sys
from mnist import *
S2=(900,901); S5=(0,1,2,3,4)
Ms=(500,1000,3200,6400,12800); FM=(580,1000,2260,3200,6400,12800)
def grid(seeds,**kw):
    import itertools; ks=list(kw); return [dict(zip(ks,v),seed=s) for v in itertools.product(*[kw[k] for k in ks]) for s in seeds]
def go(name,method,cfgs,split,opt='sgd'): save(name,run(method,cfgs,split,opt=opt,log=False))
for st in sys.argv[1:]:
    if st=='t_gpm': go(st,'gpm',grid(S2,lr=(.003,.01,.03,.1)),'va')
    if st=='t_er': go(st,'er',grid(S2,M=Ms,lr=(.01,.03,.1,.3)),'va')
    if st=='t_kaoru': go(st,'kaoru',grid(S2,M=Ms[:4],lr=(.03,.1),sr=(.3,1.)),'va')
    if st=='t_opt2':
        for op,l in (('mom_keep',(.0003,)),('mom_reset',(.0003,)),('adam_g',(.0001,.00003)),('adam_u',(.0001,.00003))): go('t_'+op+'2','gpm',grid(S2,lr=l),'va',op)
    if st=='t_k0': go(st,'kaoru0',grid(S2,M=(580,2260,6400),lr=(.003,.01,.03),sr=(1.,)),'va')
    if st=='t_k0b': go(st,'kaoru0',grid(S2,M=(580,2260,6400),lr=(.001,),sr=(1.,)),'va')
    if st=='t_opt3':
        go('t_adam_u3','gpm',grid(S2,lr=(.0003,.001,.003)),'va','adam_u'); go('t_adam_g3','gpm',grid(S2,lr=(.00001,.000003)),'va','adam_g')
    if st=='t_base2':
        go('t_joint2','joint',grid(S2,lr=(.003,)),'va'); go('t_sgd2','sgd',grid(S2,lr=(.003,)),'va')
    if st=='t_er2': go(st,'er',grid(S2,M=(580,2260),lr=(.01,.03,.1,.3)),'va')
    if st=='t_er3': go(st,'er',grid(S2,M=FM,lr=(.001,.003)),'va')
    if st=='t_kaoru2': go(st,'kaoru',grid(S2,M=(580,2260),lr=(.01,.03),sr=(.3,1.)),'va')
    if st=='t_kaoru4': go(st,'kaoru',grid(S2,M=FM,lr=(.003,),sr=(.3,1.)),'va')
    if st=='t_kaoru5': go(st,'kaoru',grid(S2,M=(12800,),lr=(.01,.03),sr=(.3,1.)),'va')
    if st=='t_kaoru3': go(st,'kaoru',grid(S2,M=Ms[:4],lr=(.01,),sr=(.3,1.)),'va')
    if st=='t_base':
        go('t_joint','joint',grid(S2,lr=(.01,.03,.1)),'va'); go('t_sgd','sgd',grid(S2,lr=(.01,.03,.1)),'va')
    if st=='t_opt':
        for op,l in (('mom_keep',(.001,.003)),('mom_reset',(.001,.003)),('adam_g',(.0003,.001,.003)),('adam_u',(.0003,.001,.003))): go('t_'+op,'gpm',grid(S2,lr=l),'va',op)

# ---- 本番（試験用データ、乱数 0〜4）。設定は調整の結果から、検証用データでの平均が一番高い物を自動で選ぶ ----
import collections
def best(names,by=('M',),fixed=None):
    g=collections.defaultdict(list)
    for n in names:
        for r in load(n): g[tuple(r.get(k) for k in by)+tuple((k,r.get(k)) for k in ('lr','sr','eps','cap') if k in r)].append(r['acc'])
    out={}
    for k,v in g.items():
        key=k[:len(by)]; m=sum(v)/len(v)
        if key not in out or m>out[key][0]: out[key]=(m,dict(k[len(by):]))
    return {k:v[1] for k,v in out.items()}
for st in sys.argv[1:]:
    if st=='f_gpm':
        b=best(['t_gpm'],by=()); lr=b[()]['lr']; print('GPM 選んだ学習率',lr)
        go(st,'gpm',grid(S5,lr=(.01,),q8=(0,))+grid(S5,lr=(lr,),q8=(0,1)),'te')
    if st in('f_er','f_kaoru'):
        names=['t_er','t_er2','t_er3'] if st=='f_er' else ['t_kaoru','t_kaoru2','t_kaoru3','t_kaoru4','t_kaoru5']; b=best(names,by=('M',)); print(st,'選んだ設定',b); cf=[]
        for (M,),h in sorted(b.items()):
            if M in FM: cf+=[dict(c,M=M,**h) for c in grid(S5)]
        if st=='f_er': cf+=grid(S5,M=(1000,),lr=(.1,))          # 論文と同じ学習率
        go(st,'er' if st=='f_er' else 'kaoru',cf,'te')
    if st=='f_k0':
        b=best(['t_k0','t_k0b'],by=('M',)); print(st,b); go(st,'kaoru0',[dict(c,M=M,**h) for (M,),h in sorted(b.items()) for c in grid(S5)],'te')
    if st=='f_base':
        for me in ('joint','sgd'): b=best(['t_'+me,'t_'+me+'2'],by=()); print(me,b); go('f_'+me,me,grid(S5,**{k:(v,) for k,v in b[()].items()}),'te')
    if st in('f_opt_m','f_opt_a'):
        for op in (('mom_keep','mom_reset') if st=='f_opt_m' else ('adam_g','adam_u')): b=best(['t_'+op,'t_'+op+'2','t_'+op+'3'],by=()); print(op,b); go('f_'+op,'gpm',grid(S5,**{k:(v,) for k,v in b[()].items()}),'te',op)
