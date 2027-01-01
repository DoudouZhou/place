"""Figure S4 two-group model. Requires Python, NumPy and SciPy.
Run as a script for diagnostics, or import log_components and log_marginal.
This computes likelihoods exactly up to roundoff. It does not run the MCMC.
Seeds and distributions follow simulation/mechanisms.py and simulation/posterior_mean.py.
Indices are zero based. 'strength' is not the x-axis of the plotted skewness.
"""
from itertools import combinations
from math import comb, log
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gamma, norm

KINDS = ('mean','variance','skewness')
ST = (.25,.5,1.,2.,4.,8.)

def simulate(kind, strength, rep, p=100, n=200):
    """Reproduce the first three branches of the paper's feature generator."""
    rng=np.random.default_rng([35,KINDS.index(kind),ST.index(strength),p,rep])
    z=np.repeat([1,-1],n//2)
    c=rng.permutation(np.r_[np.ones(p//2),-np.ones(p//2)])
    h=z[:,None]*c
    k=np.sqrt(strength*100/p)
    if kind=='mean':
        x=h*.33/2*k+rng.normal(size=(n,p))
    elif kind=='variance':
        u=np.tanh(k*np.arctanh(.24))
        x=rng.normal(size=(n,p))*np.where(h>0,np.sqrt(1+u),np.sqrt(1-u))
    else:
        a=4/(.41*k)**2
        x=h*(rng.gamma(a,size=(n,p))-a)/np.sqrt(a)
    return x,z,c

def log_components(x,kind,strength):
    """Log densities conditional on z_i*c_j = +1, -1. Preserve true zeros."""
    k=np.sqrt(strength*100/x.shape[1])
    if kind=='mean':
        return norm.logpdf(x,loc=.33*k/2), norm.logpdf(x,loc=-.33*k/2)
    if kind=='variance':
        u=np.tanh(k*np.arctanh(.24))
        return norm.logpdf(x,scale=np.sqrt(1+u)), norm.logpdf(x,scale=np.sqrt(1-u))
    if kind!='skewness':
        raise ValueError(kind)
    a=4/(.41*k)**2
    q=np.sqrt(a)
    return gamma.logpdf(a+q*x,a)+log(q), gamma.logpdf(a-q*x,a)+log(q)

def column_logs(lp,lm,z):
    """Each column's log likelihood under c_j=+1 and c_j=-1, given z."""
    pos=np.asarray(z)[:,None]==1
    return np.where(pos,lp,lm).sum(0),np.where(pos,lm,lp).sum(0)

def log_marginal(lp,lm,z,balanced=True):
    """Log p(X|z) integrated over uniform balanced c, or iid c for comparison.
    With a uniform balanced-row prior, use differences between balanced z's.
    A return value of -inf designates an impossible state.
    """
    u,v=column_logs(lp,lm,z)
    p=len(u)
    if not balanced:
        return np.logaddexp(u,v).sum()-p*log(2.)
    assert p%2==0
    m=p//2
    f=np.full(m+1,-np.inf)
    f[0]=0.
    for a,b in zip(u,v):
        f[1:]=np.logaddexp(f[1:]+b,f[:-1]+a)
        f[0]+=b
    return f[m]-log(comb(p,m))

def old_score(x,z,strength):
    """Original clipped skewness score, up to constants independent of z."""
    k=np.sqrt(strength*100/x.shape[1])
    a=4/(.41*k)**2
    q=np.sqrt(a)
    A=np.clip(np.nan_to_num(gamma.logpdf(a+q*x,a),neginf=-60)
              -np.nan_to_num(gamma.logpdf(a-q*x,a),neginf=-60),-50,50)
    s=.5*(z[:,None]*A).sum(0)
    return np.logaddexp(s,-s).sum()-x.shape[1]*log(2.)

def check_small():
    """Exhaustively sum over all balanced c for all balanced z, including zeros."""
    n,p=6,8
    count=impossible=0
    for kind in KINDS:
        x,_,_=simulate(kind,1.,0,p,n)
        lp,lm=log_components(x,kind,1.)
        for rows in combinations(range(n),n//2):
            z=-np.ones(n,dtype=int)
            z[list(rows)]=1
            vals=[]
            for cols in combinations(range(p),p//2):
                c=-np.ones(p,dtype=int)
                c[list(cols)]=1
                vals.append(np.where(z[:,None]*c>0,lp,lm).sum())
            a=logsumexp(vals)-log(len(vals))
            b=log_marginal(lp,lm,z)
            np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0)
            np.testing.assert_allclose(log_marginal(lp,lm,-z),b,atol=1.e-10,rtol=0)
            count+=1
            impossible+=int(np.isneginf(b))
    print("Exact enumeration passed:",count,"balanced row assignments including",impossible,"impossible assignments.")

if __name__=='__main__':
    check_small()
    p,rep,strength=100,2,2.
    print("n=200, p=100, strength=2, rep=2. Uniform prior over balanced partitions.")
    for kind in KINDS:
        x,z,c=simulate(kind,strength,rep,p)
        lp,lm=log_components(x,kind,strength)
        zz=z.copy()
        zz[[39,100]]*=-1
        print(kind,"change in log marginal likelihood for swapping rows 39 and 100 (zero based)")
        for bal in (True,False):
            print(" balanced" if bal else " iid",log_marginal(lp,lm,zz,bal)-log_marginal(lp,lm,z,bal))
        if kind=='skewness':
            print(" original iid + clipping",old_score(x,zz,strength)-old_score(x,z,strength))
            print(" x[39,0], x[61,0], support threshold",x[39,0],x[61,0],2/(.41*np.sqrt(strength*100/p)))
    print("Skewness, p=100, strength=2. Numbers of entries forcing a sign and columns with two or more such entries.")
    for rep in range(10):
        x,z,c=simulate('skewness',strength,rep,p)
        lp,lm=log_components(x,'skewness',strength)
        forced=np.isneginf(lp)|np.isneginf(lm)
        assert np.isfinite(np.where(z[:,None]*c>0,lp,lm)).all()
        print(rep, forced.sum(),(forced.sum(0)>=2).sum())
    for kind in ('mean','variance'):
        x,z,c=simulate(kind,.25,2,100)
        lp,lm=log_components(x,kind,.25)
        zz=z.copy()
        zz[[39,100]]*=-1
        print(kind,"strength=0.25, rep=2, p=100. Swap rows 39 and 100 (zero based), starting from the generating partition.")
        for bal in (True,False):
            delta=log_marginal(lp,lm,zz,bal)-log_marginal(lp,lm,z,bal)
            print(" balanced" if bal else " iid","log ratio",delta,"acceptance probability",np.exp(min(delta,0.)))
