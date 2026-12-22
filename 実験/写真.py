"""CIFAR-100 を10課題（10クラスずつ）に分けて、勾配射影（GPM）・復習（ER）・薫の方法を比べる。条件は 予測_写真.md を見る。
課題の番号は、テストの時にも教える（GPM の論文の CIFAR-100 と同じ）。頭（最後の層）は課題ごとに別。"""
import torch, os, json, time, tarfile, pickle, hashlib, sys
import numpy as np, torch.nn.functional as F
from mnist import Basis, topk, q8, dev, HERE, save, load
DD=os.path.join(HERE,'..','データ','cifar100'); T=10; BS=32; NB=125; HID=128
def prep():
    npz=os.path.join(DD,'cifar100.npz')
    if os.path.exists(npz): return
    tmp=os.path.abspath(os.path.join(DD,'展開')); os.makedirs(tmp,exist_ok=True)
    with tarfile.open(os.path.join(DD,'cifar-100-python.tar.gz')) as t: t.extractall(tmp,filter='data')
    d={}
    for s in ('train','test'):
        o=pickle.load(open(os.path.join(tmp,'cifar-100-python',s),'rb'),encoding='bytes'); d[s+'_x']=o[b'data'].reshape(-1,3,32,32); d[s+'_y']=np.array(o[b'fine_labels'])
    np.savez(npz,**d)
prep(); _d=np.load(os.path.join(DD,'cifar100.npz'))
MEAN=torch.tensor([.5071,.4865,.4409],device=dev).view(1,3,1,1); STD=torch.tensor([.2673,.2564,.2762],device=dev).view(1,3,1,1)
def split_task(x,y,t): m=(y>=10*t)&(y<10*t+10); return x[m],y[m]-10*t
def make_data(seed):
    g=np.random.RandomState(seed); tr,va,te=[],[],[]
    for t in range(T):
        x,y=split_task(_d['train_x'],_d['train_y'],t); p=g.permutation(len(x)); nv=len(x)//10          # 訓練の1割（クラスごとではなく課題ごと）を検証用に
        tr.append((x[p[nv:]],y[p[nv:]])); va.append((x[p[:nv]],y[p[:nv]])); te.append(split_task(_d['test_x'],_d['test_y'],t))
    cv=lambda L:[(torch.tensor(x).to(dev),torch.tensor(y).long().to(dev)) for x,y in L]; return cv(tr),cv(va),cv(te)
norm=lambda x:(x.float()/255-MEAN)/STD
class CBasis:
    """守る方向の組。標本が何万行もあるので、次元×次元の行列で固有値を解く（mnist.py の Basis と同じ数え方）"""
    def __init__(s,d): s.d=d; s.U=torch.zeros(d,0,device=dev); s.P=torch.zeros(d,d,device=dev); s.k=0
    def add(s,A,eps,first,q):
        A=A.double().T; tot=(A**2).sum(); R=A-s.P.double()@A; v,V=torch.linalg.eigh(R@R.T); v=v.flip(0).clamp_min(0); V=V.flip(1); c=torch.cumsum(v,0)/tot
        if first: keep=c<eps
        else: keep=(1-(R**2).sum()/tot+torch.cat([torch.zeros_like(c[:1]),c[:-1]]))<eps
        keep&=v>1e-10*tot; keep&=(s.k+torch.arange(1,s.d+1,device=dev))<=s.d
        new=V[:,keep].float()
        if q and new.shape[1]: new=q8(new[None])[0]
        s.U=torch.cat([s.U,new],1); s.k+=int(keep.sum()); s.P=s.U@s.U.T
def init(g):
    W=[(torch.rand(s,generator=g)*2-1)/np.prod(s[1:])**.5 for s in ((32,3,3,3),(64,32,3,3),(64,64,3,3),(HID,1024))]
    W.append(torch.stack([(torch.rand(HID,10,generator=g)*2-1)/HID**.5 for _ in range(T)])); return [w.to(dev).requires_grad_() for w in W]
def fwd(W,x,t,rep=False):
    """t: 課題の番号（整数、または1枚ごとのテンソル）。rep=True なら、各層に入る値も返す"""
    ins=[x]; h=F.max_pool2d(F.relu(F.conv2d(x,W[0],padding=1)),2); ins.append(h); h=F.max_pool2d(F.relu(F.conv2d(h,W[1],padding=1)),2); ins.append(h)
    h=F.max_pool2d(F.relu(F.conv2d(h,W[2],padding=1)),2).flatten(1); ins.append(h); h=F.relu(h@W[3].T)
    o=h@W[4][t] if isinstance(t,int) else torch.einsum('nh,nho->no',h,W[4][t])
    return (o,ins) if rep else o
def repmat(ins):
    """各層の入力を、行列 [標本数, 次元] に直す（畳み込みは3×3の窓に切り出す）"""
    return [F.unfold(ins[l],3,padding=1).transpose(1,2).reshape(-1,ins[l].shape[1]*9) for l in range(3)]+[ins[3]]
@torch.no_grad()
def evaluate(W,xs):
    r=[]
    for u,(x,y) in enumerate(xs): r.append(sum(int((fwd(W,norm(x[i:i+500]),u).argmax(-1)==y[i:i+500]).sum()) for i in range(0,len(x),500))/len(x))
    return r
def run(method,cfg,split,ep=20,log=True):
    """method: sgd / joint / gpm / er / kaoru。cfg: seed, lr, M, eps, q8, sr, cap"""
    t0=time.time(); sd=cfg['seed']; tr,va,te=make_data(sd); xs=va if split=='va' else te; g=torch.Generator().manual_seed(7000+sd); gd=torch.Generator(device=dev).manual_seed(123+sd)
    W=init(g); lr=cfg.get('lr',.03); M=cfg.get('M',0); eps=cfg.get('eps',.97); sr=cfg.get('sr',1.); cap=cfg.get('cap',1.); Q=bool(cfg.get('q8',0)); n=len(tr[0][0]); TX=torch.stack([x for x,_ in tr]); TY=torch.stack([y for _,y in tr])
    MEM=torch.stack([torch.randperm(n,generator=g)[:max(M,1)] for _ in range(T)]).to(dev); dims=[27,288,576,1024]; bas=[CBasis(d) for d in dims]; P=[None]*4; R=np.zeros((T,T)); size=[]
    def memb(k,cnt):
        u=torch.randint(0,cnt,(k,),device=dev,generator=gd); per=max(M//cnt,1); j=torch.randint(0,per,(k,),device=dev,generator=gd); return MEM[u,j],u
    def batch(b,u): return norm(TX[u,b]),TY[u,b]
    def step(x,y,tt,proj,k=1.):
        o=fwd(W,x,tt); L=F.cross_entropy(o,y); G=torch.autograd.grad(L,W)
        with torch.no_grad():
            for l in range(5):
                d=G[l]
                if l<4:
                    sh=d.shape; d=d.reshape(sh[0],-1)
                    if proj: d=d-d@P[l]
                    d=d.reshape(sh)
                W[l]-=lr*k*d
    for t in range(T):
        proj=method in('gpm','kaoru') and t>0; tot=ep*(n//BS); fast=int(tot*.75) if method=='kaoru' and t>0 else tot; k=0
        X,Y=tr[t]
        for e in range(ep):
            od=torch.randperm(n,device=dev,generator=gd)
            for i in range(0,n-BS+1,BS):
                if k<fast:
                    b=od[i:i+BS]
                    if method=='joint' and t>0:
                        u=torch.randint(0,t+1,(BS,),device=dev,generator=gd); bb=torch.randint(0,n,(BS,),device=dev,generator=gd); x,y=batch(bb,u); step(x,y,u,False)
                    elif method=='er' and t>0:
                        b2,u2=memb(BS,t); x2,y2=batch(b2,u2); x=torch.cat([norm(X[b]),x2]); y=torch.cat([Y[b],y2]); u=torch.cat([torch.full((BS,),t,device=dev,dtype=torch.long),u2]); step(x,y,u,False)
                    else: step(norm(X[b]),Y[b],t,proj)
                else:
                    b,u=memb(2*BS,t+1); x,y=batch(b,u); step(x,y,u,False,sr)
                k+=1
        with torch.no_grad():
            if method=='gpm':
                b=torch.randperm(n,device=dev,generator=gd)[:NB]; _,ins=fwd(W,norm(X[b]),t,rep=True); A=repmat(ins)
                for l in range(4): bas[l].add(A[l].float(),eps,t==0,Q)
                P=[x.P for x in bas]; size.append([x.k for x in bas])
            if method=='kaoru':
                C=[0,0,0,0]
                for _ in range(2):
                    b,u=memb(NB,t+1); x,y=batch(b,u); _,ins=fwd(W,x,u,rep=True); A=repmat(ins)
                    for l in range(4): C[l]=C[l]+A[l].T@A[l]
                pk=[topk(C[l][None],torch.tensor([eps],device=dev),torch.tensor([cap],device=dev)) for l in range(4)]; P=[p[0] for p,_ in pk]; size.append([int(k[0]) for _,k in pk])
        R[t,:t+1]=evaluate(W,xs[:t+1])
        if log: print('  ',method,'課題',t+1,'まで',round(time.time()-t0),'秒','平均',round(100*R[t,:t+1].mean(),1),flush=True)
    num=sum(d*s for d,s in zip(dims,size[-1])) if size else 0
    return dict(cfg,method=method,split=split,acc=float(R[-1].mean()),bwt=float((R[-1]-np.diag(R))[:-1].mean()),last=R[-1].tolist(),diag=np.diag(R).tolist(),avg=[float(R[t,:t+1].mean()) for t in range(T)],basis_num=num,ranks=size,sec=round(time.time()-t0))
