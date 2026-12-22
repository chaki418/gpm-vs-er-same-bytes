"""追加（12/22、結果を見た後に足した比べ）：1個1バイトに丸めた行列を、使う時に直角へ直したら、GPM の正答率は戻るか。
保存する量は丸めた物と同じ。設定は f_gpm の丸めた物と同じ（学習率 0.03、試験用データ、乱数 0〜4）。"""
import torch, mnist as M
_add=M.Basis.add
def add(s,A,eps,first,q):
    _add(s,A,eps,first,q); U=s.U.double(); G=U.transpose(1,2)@U; z=(G.diagonal(dim1=1,dim2=2)<1e-9)      # 組ごとに本数が違うので、空の列がある
    G=G+torch.diag_embed(z.double()); s.P=(U@torch.linalg.solve(G,U.transpose(1,2))).float()
M.Basis.add=add
if __name__=='__main__':
    M.save('f_gpm_q8直角',M.run('gpm',[dict(seed=k,lr=.03,q8=1) for k in range(5)],'te',log=False))
