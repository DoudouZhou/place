"""Errors of the estimated posterior means and diagnostics of the chains.   python combine.py CACHE OUT
The errors of PLACE, PCA, and the factor models are taken from errors.csv. The true groups enter only the errors, not the sampler."""
from pathlib import Path
import numpy as np
import pandas as pd
import itertools
from s4_likelihood_check import ST
from plot_s4 import axis_values,TYPES
import sys
def assemble(cache, out):
    out.mkdir(exist_ok=True,parents=True)
    src=pd.read_csv('errors.csv',float_precision='round_trip')
    manifest=pd.read_csv("input_manifest.csv")
    a=src.copy()
    info=[]
    z=np.repeat([1.,-1.],100)
    truth=np.outer(z,z)
    def sq(a):return np.mean(a*a)
    for idx,r in manifest.iterrows():
        meta=r.drop('sum_of_squares').to_dict()
        f=cache/(r.id+'.npz')
        with np.load(f,allow_pickle=False) as data:
            M=data["M"]
            np.testing.assert_allclose(np.diag(M),1.,atol=1e-10)
            np.testing.assert_allclose(M,M.T,atol=1e-10)
            np.testing.assert_allclose(M.sum(0),0.,atol=1e-7)
            assert np.max(abs(M))<1+1e-9
            if "exact" in data:
                meta.update(estimator='exact',contexts=int(data['exact']),chains=0,replicas=0,warm=0,draws=0,moves=0,
                    max_pair=0.,risk_mcse=0.,bias_estimate=0.)
            else:
                ch=data['chains'].astype(float)
                np.testing.assert_allclose(ch.mean(0),M,atol=1e-7)
                pair=[sq(u-v) for u,v in itertools.combinations(ch,2)]
                risks=np.mean((ch-truth)**2,(1,2))
                m=len(ch)
                # Between-chain variance of the linearized risk around the pooled estimate.
                linear=2*np.mean((M-truth)*(ch-M),(1,2))
                se=linear.std(ddof=1)/np.sqrt(m)
                K=len(data['beta'])
                meta.update(estimator='augmented replica exchange' if r.type=='skewness' and ((r.p==500 and r.strength>=2) or (r.p==100 and r.strength==1)) else 'replica exchange' if K>1 else 'Gibbs',
                    chains=m,replicas=K,warm=int(data['warm']),draws=int(data['R']),moves=int(data['moves']),
                    min_beta=data['beta'][-1],max_pair=max(pair),risk_mcse=se,
                    min_mean_swap=float(data['swaps'].mean(0).min()) if K>1 else np.nan,
                    bias_estimate=np.mean(pair)/(2*m))
                for j in range(m):
                    meta['risk_chain_'+str(j+1)]=risks[j]
                    meta['seed_chain_'+str(j+1)]=int(data['seeds'][j])
            j=src.index[(src.type==r.type)&(src.p==r.p)&(src.strength==r.strength)&(src.rep==r.rep)&(src.method=='posterior')]
            assert len(j)==1
            j=j[0]
            old=src.loc[j,'risk']; new=sq(M-truth)
            a.loc[j,'risk']=new
            meta.update(x=float(axis_values(TYPES.index(r.type),r.p,[r.strength])[0]),stored=old,risk=new)
            info.append(meta)
    d=pd.DataFrame(info)
    assert len(d)==270 and len(a)==1350
    fixed=(src.method!='posterior')|src.type.str.startswith("factor")
    assert fixed.sum()==1080 and a.loc[fixed].equals(src.loc[fixed])
    d.to_csv(out/'diagnostics.csv',index=False)
    a.to_csv(out/'errors.csv',index=False)
    summary=d.groupby(['type','p','strength','x'],as_index=False).agg(
        datasets=('risk','size'),risk=('risk','mean'),se=('risk','sem'),stored=('stored','mean'),
        estimated_mcse=('risk_mcse',lambda q: np.linalg.norm(q)/len(q)),
        max_pair=('max_pair','max'),estimated_mc_bias=('bias_estimate','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    print('Average error of the estimated posterior mean, now and in the stored results')
    print(summary[['type','p','x','risk','stored']].round(4).to_string(index=False))
    print('Largest distance between two chains',d.max_pair.max())
    print('Largest standard error of an average that is due to the chains',summary.estimated_mcse.max())
if __name__=='__main__':
    assemble(Path(sys.argv[1]),Path(sys.argv[2]))
