"""本番の前の確かめ：手書きの勾配と自動微分、守る方向の性質。"""
from mnist import *
import mnist as M
W=[torch.randn(2,i,o,device=dev)*.05 for i,o in SH]; W=[w.requires_grad_() for w in W]; x=norm(XT[:20].reshape(2,10,784)); y=YT[:20].reshape(2,10)
L=torch.nn.functional.cross_entropy(forward(W,x)[1].reshape(-1,10),y.reshape(-1),reduction='sum')/10
with torch.no_grad(): G=grads(W,x,y)
print('勾配のずれの最大',max(float((a-b).abs().max()) for a,b in zip(torch.autograd.grad(L,W),G)))
with torch.no_grad():
    b=Basis(2,784); e=torch.tensor([.95,.95],device=dev); q=torch.tensor([False,True],device=dev); A=norm(XT[:600].reshape(2,300,784)); b.add(A,e,True,q); r1=b.k.tolist(); A2=norm(XT[600:1200].reshape(2,300,784))[:,:,torch.randperm(784,device=dev)]; b.add(A2,e,False,q)
    for s in (0,1): Us=b.U[s][:,b.U[s].abs().sum(0)>0]; print('基底',['そのまま','1バイト'][s],'方向の数',r1[s],'→',int(b.k[s]),'直交からのずれ',round(float((Us.T@Us-torch.eye(Us.shape[1],device=dev)).abs().max()),5),'守れている割合',round(float(1-((A2[s]-A2[s]@b.P[s])**2).sum()/(A2[s]**2).sum()),4))
    # 公式と同じ手順を numpy の SVD で1本だけ計算して、方向の数が合うか
    a=A[0].T.cpu().numpy(); U,S,_=np.linalg.svd(a,full_matrices=False); r=int(np.sum(np.cumsum(S**2/(S**2).sum())<.95)); U=U[:,:r]; a2=A2[0].T.cpu().numpy(); tot=(a2**2).sum(); h=a2-U@(U.T@a2); _,S,_=np.linalg.svd(h,full_matrices=False); acc=(tot-(S**2).sum())/tot; k=0
    for v in S**2/tot:
        if acc<.95: acc+=v;k+=1
        else: break
    print('公式の手順での方向の数',r,'→',r+k)
c=[dict(seed=900,lr=.01,M=m,q8=z) for m,z in ((1000,0),(200,1))]
for me in ('gpm','er','kaoru','joint','sgd'):
    o=run(me,c,'va',T=3,ep=1,n=5000,log=False); print('  ',me,[(round(100*v['acc'],1),round(100*v['bwt'],1),v['basis_num']) for v in o])
for op in ('mom_keep','mom_reset','adam_g','adam_u'): o=run('gpm',[dict(seed=900,lr=.001)],'va',T=3,ep=1,n=5000,opt=op,log=False); print('  ',op,round(100*o[0]['acc'],1))
