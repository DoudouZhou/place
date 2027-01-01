"""Writes augmented.py and augmented.cpp, a version of run.py and balanced.cpp with additional moves.
In an additional move, observations and variables that are strongly connected change their signs together.
The relative signs are fixed only during this move, so the posterior distribution remains the same.
The true groups are not used."""
from pathlib import Path
import sys
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import numpy as np
def enlarged(A,g):
    n,p=A.shape
    u,v=np.nonzero(abs(A)>4.)
    a,b=list(u),list(n+v)
    for j in range(1,int(g.max())+1):
        ix=np.flatnonzero(g==j)
        for q in ix[1:]:
            a.append(ix[0]);b.append(q)
    _,ix=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(n+p,n+p)),directed=False)
    mask=np.bincount(ix)>1
    return np.where(mask[ix],np.cumsum(mask)[ix],0).astype(np.int32)
def cpp_extra():
    s=Path('balanced.cpp').read_text()
    s=s.replace('int n,int p,const double *a,const int *groups,const double *init','int n,int p,const double *a,const int *groups,const int *larger,const double *init')
    s=s.replace('Vec e(chains,0.);','''vector<Sampler> extra;
        for(int j=0;j<chains;j++)extra.emplace_back(n,p,a,larger,init+j*(n+p),seed+0xd1b54a32d192ed03ULL*(j+1));
        Vec e(chains,0.);''')
    s=s.replace('S[j].sweep(beta[j],moves);','''S[j].sweep(beta[j],2);
                extra[j].exchange(S[j]);
                extra[j].sweep(beta[j],moves);
                extra[j].exchange(S[j]);''')
    return s
if __name__=='__main__':
    Path('augmented.cpp').write_text(cpp_extra())
    s=Path('run.py').read_text()
    s=s.replace("ROOT/'balanced.so'","ROOT/'blocks_native.so'").replace('arr(np.int32),arr(float),ct.c_uint64','arr(np.int32),arr(np.int32),arr(float),ct.c_uint64')
    s=s.replace('ret=lib.sample(n,p,A,g,init,','from extra_blocks import enlarged\n    ret=lib.sample(n,p,A,g,enlarged(A,g),init,')
    Path('augmented.py').write_text(s)
