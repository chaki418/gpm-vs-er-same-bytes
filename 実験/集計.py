"""結果の平均と標準偏差を出す。python 集計.py 名前 ..."""
import sys,os,json,collections,numpy as np
load=lambda n: json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'結果',n+'.json'),encoding='utf-8'))          # データも GPU も使わない
for n in sys.argv[1:]:
    g=collections.defaultdict(list)
    for r in load(n): g[tuple((k,r[k]) for k in ('M','lr','sr','eps','q8') if k in r)].append(r)
    for k,v in g.items():
        a=[100*r['acc'] for r in v]; print(n,dict(k),'n',len(a),'平均',round(np.mean(a),2),'sd',round(np.std(a,ddof=1),2) if len(a)>1 else '-','bwt',round(100*np.mean([r['bwt'] for r in v]),2),'基底',v[0]['basis_num'])
