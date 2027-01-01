"""Balanced posterior calculation for Figure S4. See README.md for commands."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import ctypes as ct
from pathlib import Path
from s4_likelihood_check import *
import time,sys
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
ROOT=Path(__file__).resolve().parent
lib=ct.CDLL(str(ROOT/'balanced.so'))
def arr(t):return np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
I=ct.c_int
lib.sample.argtypes=[I,I,arr(float),arr(np.int32),arr(float),ct.c_uint64,I,I,I,I,arr(float),arr(np.int8),arr(float),arr(np.int32)]
lib.sample.restype=I

def graph(lp,lm):
    n,p=lp.shape
    assert np.isfinite(np.maximum(lp,lm)).all()
    bad=~np.isfinite(lp-lm)
    u,v=np.nonzero(bad)
    v=v+n
    signs=np.where(np.isneginf(lm[bad]),1.,-1.)
    A=np.ascontiguousarray(np.where(bad,0.,(lp-lm)*.5))
    _,ix=connected_components(coo_matrix((signs,(u,v)),shape=(n+p,n+p)),directed=False)
    multi=np.bincount(ix)>1
    g=np.where(multi[ix],np.cumsum(multi)[ix],0).astype(np.int32)
    adj=[[] for _ in g]
    for i,j,t in zip(u,v,signs):adj[i].append((j,t));adj[j].append((i,t))
    base=np.zeros(n+p)
    for i in np.flatnonzero(g):
        if base[i]:continue
        base[i]=1.
        q=[i]
        while q:
            r=q.pop()
            for j,t in adj[r]:
                if base[j]: assert base[j]==base[r]*t
                else:base[j]=base[r]*t;q.append(j)
    return A,g,base

def start(n,g,base,rng):
    for trial in range(10000):
        z=base*rng.choice([-1.,1.],int(g.max())+1)[g]
        for a in (z[:n],z[n:]):
            ix=np.flatnonzero(a==0)
            k=len(a)//2-int((a>0).sum())
            if k<0 or k>len(ix):break
            rng.shuffle(ix);a[ix[:k]]=1.;a[ix[k:]]=-1.
        else:return z
    raise RuntimeError("No feasible initial assignment")
def draw(A,g,base,seed,beta,warm,R,moves):
    n,p=A.shape
    rng=np.random.default_rng(seed)
    init=np.stack([start(n,g,base,rng) for _ in beta])
    out=np.empty((R,n),np.int8);swaps=np.zeros(len(beta)-1,np.int32);traces=np.full(R,np.nan)
    ret=lib.sample(n,p,A,g,init,seed,warm,R,moves,len(beta),np.ascontiguousarray(beta,float),out,traces,swaps)
    assert ret==0
    assert np.all(out.sum(1)==0) and np.all(np.abs(out)==1)
    for b in range(1,int(g.max())+1):
        ix=np.flatnonzero(g[:n]==b)
        if len(ix)>1:assert np.all(out[:,ix]*base[ix]==out[:,ix[:1]]*base[ix[:1]])
    return out,swaps/(.5*(warm+R)),traces
def taskname(key):
    kind,p,s,b=key
    return f"{kind}_{p}_{ST.index(s)}_{b}"
def run(key,folder,R=4000,warm=800,temps=1,moves=6,seed0=4910701,C=4,floor=0.):
    kind,p,s,b=key
    n=200
    dest=Path(folder)/(taskname(key)+'.npz')
    if dest.exists():return
    t=time.monotonic()
    X,z,c=simulate(kind,s,b,p)
    lp,lm=log_components(X,kind,s)
    truth=np.outer(z,z)
    if kind=='skewness' and p==100 and s>=4:
        from exact_s4 import exact
        M,ncontexts=exact(lp,lm)
        np.savez_compressed(dest,M=M,exact=ncontexts)
        print(taskname(key),'exact',ncontexts,np.mean((M-truth)**2),flush=True)
        return
    A,g,base=graph(lp,lm)
    beta=np.linspace(1.,0.,temps) if temps>1 else np.ones(1)
    if temps<0:beta=np.linspace(1.,0.,-temps)**2.0
    if floor:beta=floor+(1.-floor)*beta
    mats=[];scores=[];sw=[];ov=[];batch=[];seeds=[]
    for j in range(C):
        seed=int(np.random.SeedSequence([seed0,KINDS.index(kind),ST.index(s),p,b,j]).generate_state(1)[0])
        seeds.append(seed)
        out,swaps,tr=draw(A,g,base,seed,beta,warm,R,moves)
        y=out.astype(float)
        v=(y@z/n)**2
        ov.append(v.reshape(20,-1).mean(1))
        scores.append(tr[::10].reshape(20,-1).mean(1))
        sw.append(swaps)
        mats.append((y.T@y)/R)
    mats=np.array(mats);M=mats.mean(0)
    assert np.allclose(np.diag(M),1.) and np.allclose(M.sum(0),0.)
    risk=np.mean((M-truth)**2)
    md=max(np.mean((mats[i]-mats[j])**2) for i in range(C) for j in range(i))
    np.savez_compressed(dest,M=M,chains=mats.astype(np.float32),overlap=ov,score=scores,swaps=sw,beta=beta,seeds=seeds,warm=warm,R=R,moves=moves)
    print(taskname(key), 'secs %.2f risk %.7f maxpair %.6f spread %.5f'%(time.monotonic()-t,risk,md,np.ptp(np.mean(ov,1))),flush=True)
def jobs():
    return [(kind,p,s,b) for p in [100,500] for s in ST for kind in KINDS for b in range(10 if p==100 else 5)]
def group(key):
    k,p,s,b=key
    if k=='skewness' and p==100 and s>=4:return 'exact'
    if k=='skewness' and (p==100 and s==2 or p==500 and s==8):return 'hard'
    return 'regular'
def parallel(keys,folder,workers,**kw):
    Path(folder).mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda key:run(key,folder,**kw),keys))
    print("Wall time",time.monotonic()-t)
if __name__=="__main__":
    label,folder,workers,R,warm,temps,moves=sys.argv[1:8]
    keys=[k for k in jobs() if group(k)==label]
    if len(sys.argv)>8:
        targets=set(sys.argv[8:]);keys=[k for k in keys if taskname(k) in targets]
    parallel(keys,folder,int(workers),R=int(R),warm=int(warm),temps=int(temps),moves=int(moves))
