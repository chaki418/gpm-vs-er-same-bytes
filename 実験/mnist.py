"""並べ替えMNIST（10課題）で、勾配射影（GPM）・復習（ER）・薫の方法を比べる。条件は 予測.md を見る。
複数の設定と乱数を [B, ...] の形でまとめて計算する。GPM の公式コードの手順を読んで書き直した物で、公式コードそのものではない。"""
import torch, gzip, json, math, os, time
import numpy as np
dev='cuda' if torch.cuda.is_available() else 'cpu'; HERE=os.path.dirname(os.path.abspath(__file__)); DD=os.path.join(HERE,'..','データ','mnist')
rd=lambda n,h:np.frombuffer(gzip.open(os.path.join(DD,n)).read(),np.uint8,offset=h).copy()
XA=torch.tensor(rd('train-images-idx3-ubyte.gz',16).reshape(-1,784)).to(dev); YA=torch.tensor(rd('train-labels-idx1-ubyte.gz',8)).long().to(dev)
XE=torch.tensor(rd('t10k-images-idx3-ubyte.gz',16).reshape(-1,784)).to(dev); YE=torch.tensor(rd('t10k-labels-idx1-ubyte.gz',8)).long().to(dev)
NV=6000; SP=dict(va=(XA[:NV],YA[:NV]),te=(XE,YE)); XT,YT=XA[NV:],YA[NV:]; N=len(XT)
SH=((784,100),(100,100),(100,10)); BS=10; NB=300
norm=lambda x:(x.float()/255-.1307)/.3081

def forward(W,x):
    a=[x]
    for w in W[:2]: a.append(torch.relu(a[-1]@w))
    return a,a[-1]@W[2]
def grads(W,x,y):
    a,o=forward(W,x); d=(torch.softmax(o,-1)-torch.nn.functional.one_hot(y,10).float())/x.shape[1]; G=[None]*3
    for l in (2,1,0):
        G[l]=a[l].transpose(1,2)@d
        if l: d=(d@W[l].transpose(1,2))*(a[l]>0)
    return G
def q8(U):
    s=U.abs().amax(-2,keepdim=True).clamp_min(1e-12); return torch.round(U/s*127)/127*s

class Basis:
    """GPM の守る方向。実物の基底 U を持ち、足りない方向だけを足す（公式の update_GPM と同じ数え方）"""
    def __init__(s,B,d): s.U=torch.zeros(B,d,0,device=dev); s.k=torch.zeros(B,dtype=torch.long,device=dev); s.P=torch.zeros(B,d,d,device=dev); s.d=d
    def add(s,A,eps,first,q):
        A=torch.nan_to_num(A.double().transpose(1,2)); tot=(A**2).sum((1,2)).clamp_min(1e-12); R=A-s.P.double()@A         # A:[B,d,n]
        v,V=torch.linalg.eigh(R.transpose(1,2)@R); v=v.flip(-1).clamp_min(0); V=V.flip(-1); c=torch.cumsum(v,-1)/tot[:,None]
        if first: keep=c<eps[:,None]
        else: have=1-(R**2).sum((1,2))/tot; keep=(have[:,None]+torch.cat([torch.zeros_like(c[:,:1]),c[:,:-1]],-1))<eps[:,None]
        keep&=v>1e-10*tot[:,None]; keep&=(s.k[:,None]+torch.arange(1,keep.shape[1]+1,device=dev))<=s.d
        new=(R@V)/v.sqrt().clamp_min(1e-9)[:,None,:]*keep[:,None,:]; new=new[:,:,:int(keep.sum(-1).max())].float()
        if q.any(): new=torch.where(q[:,None,None],q8(new),new)
        s.U=torch.cat([s.U,new],-1); s.k+=keep.sum(-1); s.P=s.U@s.U.transpose(1,2)

def topk(C,eps,cap):
    C=torch.nan_to_num(C.double()); tr=C.diagonal(dim1=1,dim2=2).sum(-1)[:,None].clamp_min(1e-12); v,U=torch.linalg.eigh(C/tr[:,:,None]); v=v.flip(-1).clamp_min(0); U=U.flip(-1)
    c=torch.cumsum(v,-1); keep=torch.cat([torch.zeros_like(c[:,:1]),c[:,:-1]],-1)<eps[:,None]; keep&=torch.arange(C.shape[-1],device=dev)[None]<cap[:,None]*C.shape[-1]
    U=(U*keep[:,None,:]).float(); return U@U.transpose(1,2),keep.sum(-1)

@torch.no_grad()
def run(method,cfgs,split,T=10,ep=5,opt='sgd',n=N,log=True):
    """method: sgd / joint / gpm / er / kaoru。cfgs は辞書のリスト（seed, lr, M, eps, q8, cap, sr）"""
    noproj=method=='kaoru0'; method='kaoru' if noproj else method          # kaoru0：薫の方法から射影だけを抜いた物（残す例と、更新の配分は同じ）
    t0=time.time(); B=len(cfgs); g=lambda k,v:torch.tensor([float(c.get(k,v)) for c in cfgs],device=dev)
    lr=g('lr',.01)[:,None,None]; M=g('M',0); sr=g('sr',1.)[:,None,None]; e1=g('eps',.95); eps=[e1,g('eps2',.99),g('eps2',.99)]; cap=g('cap',1.); Q=g('q8',0)>0
    sd=sorted({c['seed'] for c in cfgs}); si=torch.tensor([sd.index(c['seed']) for c in cfgs],device=dev); gen={s:torch.Generator().manual_seed(7000+s) for s in sd}
    perm=torch.stack([torch.stack([torch.randperm(784,generator=gen[s]) for _ in range(T)]) for s in sd]).to(dev)[si]         # [B,T,784]
    W=[torch.stack([(torch.rand(i,o,generator=gen[s])*2-1)/i**.5 for s in sd]).to(dev)[si] for i,o in SH]                 # PyTorch の標準と同じ幅
    MM=int(M.max()); mem=torch.stack([torch.stack([torch.randperm(n,generator=gen[s])[:max(MM,1)] for _ in range(T)]) for s in sd]).to(dev)[si]  # [B,T,MM]
    GG=torch.Generator(device=dev).manual_seed(123+sum(sd)); bb=torch.arange(B,device=dev)[:,None]; S=len(sd)
    bas=[Basis(B,i) for i,_ in SH]; P=[b.P for b in bas]; V=[torch.zeros_like(w) for w in W]; V2=[torch.zeros_like(w) for w in W]; R=torch.zeros(B,T,T); size=[]; nst=0
    xe,ye=SP[split]
    pick=lambda X,i,u:X[i].gather(2,perm[bb,u])                       # 画像番号 i [B,k] と課題番号 u [B,k] から、並べ替えた画像
    rnd=lambda k:torch.rand(S,k,generator=GG,device=dev)[si]          # 同じ乱数の組は、どの設定でも同じ並びになる
    def memb(k,cnt):                                                  # 課題 0..cnt-1 の残した例から k 枚。上限 M を均等割り
        u=(rnd(k)*cnt).long().clamp_max(cnt-1); per=torch.floor(M/cnt).clamp_min(1)[:,None]; j=(rnd(k)*per).long(); return mem[bb,u,j],u
    def step(G,proj,k=1.):
        nonlocal nst; nst+=1
        for l in range(3):
            d=G[l]
            if proj and opt!='adam_u': d=d-P[l]@d
            if opt in('mom_keep','mom_reset'): V[l]=.9*V[l]+d; d=V[l]
            if opt in('adam_g','adam_u'):
                V[l]=.9*V[l]+.1*d; V2[l]=.999*V2[l]+.001*d*d; d=(V[l]/(1-.9**nst))/((V2[l]/(1-.999**nst)).sqrt()+1e-8)
                if proj and opt=='adam_u': d=d-P[l]@d
            W[l]-=lr*k*d
    for t in range(T):
        if opt!='mom_keep': nst=0; V=[torch.zeros_like(v) for v in V]; V2=[torch.zeros_like(v) for v in V2]      # 公式と同じく、課題ごとに作り直す
        proj=method in('gpm','kaoru') and t>0 and not noproj; tot=ep*(n//BS); fast=int(tot*.75) if method=='kaoru' and t>0 else tot; k=0
        for e in range(ep):
            od=torch.rand(S,n,generator=GG,device=dev).argsort(-1)[si]
            for i in range(0,n-BS+1,BS):
                if k<fast:
                    b=od[:,i:i+BS]; u=torch.full_like(b,t)
                    if method=='joint' and t>0: u=(rnd(BS)*(t+1)).long().clamp_max(t)
                    if method=='er' and t>0: b2,u2=memb(BS,t); b=torch.cat([b,b2],1); u=torch.cat([u,u2],1)
                    step(grads(W,norm(pick(XT,b,u)),YT[b]),proj)
                else: b,u=memb(2*BS,t+1); step(grads(W,norm(pick(XT,b,u)),YT[b]),False,sr)
                k+=1
        if method=='gpm':
            b=(rnd(NB)*n).long(); a,_=forward(W,norm(pick(XT,b,torch.full_like(b,t))))
            for l in range(3): bas[l].add(a[l],eps[l],t==0,Q)
            P=[x.P for x in bas]; size.append([[int(v) for v in x.k] for x in bas])
        if method=='kaoru':
            C=[torch.zeros(B,i,i,device=dev) for i,_ in SH]
            for _ in range(8):
                b,u=memb(250,t+1); a,_=forward(W,norm(pick(XT,b,u)))
                for l in range(3): C[l]+=a[l].transpose(1,2)@a[l]
            pk=[topk(C[l],eps[l],cap) for l in range(3)]; P=[p for p,_ in pk]; size.append([v.tolist() for _,v in pk])
        for u in range(t+1):
            ok=torch.zeros(B,device=dev)
            for i in range(0,len(xe),500): x=xe[i:i+500][None].expand(B,-1,-1); ok+=(forward(W,norm(x.gather(2,perm[:,u][:,None].expand(-1,x.shape[1],-1))))[1].argmax(-1)==ye[i:i+500]).sum(-1)
            R[:,t,u]=(ok/len(xe)).cpu()
        if log: print('  ',method,opt,'課題',t+1,'まで',round(time.time()-t0),'秒','平均',[round(100*float(v),1) for v in R[:,t,:t+1].mean(1)][:12],flush=True)
    fin=R[:,-1].mean(-1); bwt=(R[:,-1]-R.diagonal(dim1=1,dim2=2))[:,:-1].mean(-1); out=[]
    for b,c in enumerate(cfgs):
        num=sum(i*size[-1][l][b] for l,(i,_) in enumerate(SH)) if size else 0
        out.append(dict(c,method='kaoru0' if noproj else method,opt=opt,split=split,acc=float(fin[b]),bwt=float(bwt[b]),last=R[b,-1].tolist(),diag=R[b].diagonal().tolist(),avg=[float(R[b,t,:t+1].mean()) for t in range(T)],basis_num=num,ranks=[[s[l][b] for l in range(3)] for s in size]))
    print(method,opt,split,B,'本',round(time.time()-t0),'秒',flush=True); return out

def save(name,rows):
    os.makedirs(os.path.join(HERE,'結果'),exist_ok=True); json.dump(rows,open(os.path.join(HERE,'結果',name+'.json'),'w',encoding='utf-8'),ensure_ascii=False)
def load(name):
    p=os.path.join(HERE,'結果',name+'.json'); return json.load(open(p,encoding='utf-8')) if os.path.exists(p) else []