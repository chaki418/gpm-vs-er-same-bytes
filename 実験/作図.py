"""記事の図を作る（図.py の関数を呼ぶだけ。学習はしない、GPU も使わない）。使い方：python 作図.py 数字　／　python 作図.py 写真 [出力の名前]"""
import sys,collections,numpy as np
import 図 as z
z.plt.rcParams['axes.formatter.min_exponent']=3
m=lambda n:100*np.mean([r['acc'] for r in z.load(n)]); XL='記憶に使う量（KB、目盛りは対数）'
def pick(final,tunes):
    """本番のファイルに設定の違う物が混じっていても、枚数ごとに、検証用データで一番良かった学習率の物だけを使う"""
    g=collections.defaultdict(list)
    for t in tunes:
        for r in z.load(t): g[r['M'],r['lr']].append(r['acc'])
    best={}
    for (M,lr),v in g.items():
        if M not in best or np.mean(v)>best[M][0]: best[M]=(np.mean(v),lr)
    rows=[r for r in z.load(final) if r['lr']==best[r['M']][1]]; cnt=collections.Counter((r['M'],r['lr']) for r in rows); print(final,dict(cnt))
    assert set(k[0] for k in cnt)=={r['M'] for r in z.load(final)} and set(cnt.values())=={5},'本番がまだそろっていない'
    return rows
if sys.argv[1]=='数字':
    g=[r for r in z.load('f_gpm') if r['lr']==.03]; a,b=([r for r in g if r['q8']==q] for q in (0,1))
    z.fig_memory('f',785,(a,b),pick('f_er',['t_er','t_er2','t_er3']),z.load('f_kaoru'),None,m('f_joint'),m('f_sgd'),'図_手書き数字.png',XL,(87,97),np.mean([sum(r['ranks'][-1]) for r in b]),xt=[500,1000,2000,5000,10000],fix=z.load('f_gpm_q8直角'))
if sys.argv[1]=='写真':
    g=z.load('cf_gpm'); a,b=([r for r in g if r['q8']==q] for q in (0,1)); import os
    er=pick('cf_er',['ct_er']+(['ct_er2'] if os.path.exists(os.path.join(z.R,'ct_er2.json')) else []))
    z.fig_memory('cf',3073,(a,b),er,z.load('cf_kaoru'),None,m('cf_joint'),m('cf_sgd'),sys.argv[2] if len(sys.argv)>2 else '図_写真.png',XL,(28,72),np.mean([sum(r['ranks'][-1]) for r in b]),xt=[300,1000,3000,10000],lx=.5)
