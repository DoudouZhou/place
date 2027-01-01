"""Compares the sampler with the additional moves of extra_blocks.py with the exact posterior, which is computed by enumeration for small n and p."""
from augmented import *
from exact_s4 import exact
def signs(n):
    for x in combinations(range(n),n//2):
        t=-np.ones(n);t[list(x)]=1
        yield t
def full(lp,lm):
    n,p=lp.shape
    labels=list(signs(n)); cols=np.array(list(signs(p)))
    yy=[];logw=[]
    for z in labels:
        w=logsumexp(np.where(z[None,:,None]*cols[:,None,:]>0,lp,lm).sum((1,2)))
        logw.append(w);yy.append(np.outer(z,z))
    return np.tensordot(np.exp(logw-logsumexp(logw)),np.array(yy),axes=(0,0))
def test():
    check_small()
    n,p=8,10
    for i,edges in enumerate([[],[(0,0,1)],[(0,0,1),(1,0,1),(2,1,1),(2,2,-1)],[(0,0,1),(1,0,-1),(2,1,1),(3,2,1),(4,3,-1)]]):
        r=np.random.default_rng(i+1000)
        lp=r.normal(size=(n,p))*.32;lm=-lp
        for a,b,sgn in edges:
            (lm if sgn==1 else lp)[a,b]=-np.inf
        lp[5,6],lm[5,6]=5.,-5.
        lp[6,6],lm[6,6]=-4.5,4.5
        truth=full(lp,lm)
        np.testing.assert_allclose(exact(lp,lm)[0],truth,atol=1e-12)
        A,g,b=graph(lp,lm)
        out,swaps,tr=draw(A,g,b,i+401,np.array([1.,.5,0.]),200,70000,4)
        out=out.astype(float)
        est=out.T@out/len(out)
        rmse=np.mean((est-truth)**2)**.5
        print("edges",len(edges),"MC root mean square error",rmse,"max absolute error",np.max(abs(est-truth)),"swap rates",swaps)
        assert rmse<.013
    print("All small-case tests passed.")
if __name__=='__main__':test()
