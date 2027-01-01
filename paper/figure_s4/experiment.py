"""Posterior means for the data sets with two groups, with the settings of the paper.
Run after compiling balanced.cpp. The modes base and refined use the same C++ source with different compiler flags.
"""
from run import *
def settings(key):
    k,p,s,b=key
    if k=='skewness':
        if p==100:
            if s>=4:return ('exact',0,0,1,0)
            if s==2:return ('tempered',2000,800,-20,3)
            if s==1:return ('tuned',7400,1000,6,8,.54,235448)
            if s==.5:return ('pt',12000,1200,12,2)
            return ('longer',24000,1800,1,6)
        if s==4:return ('cluster',6000,1000,2,28,.68,624539)
        if s==8:return ('strong_check',2600,1000,2,38,.86,846732)
        if s==2:return ('tuned',8200,1400,4,8,.82,235448)
        if s==1:return ('focused',19000,1300,5,1,.735,418940)
    else:
        if p==100 and s==.5:return ('longer',24000,1800,1,6)
        if p==500 and s==1:return ('focused',16000,1200,1,1,0.,418940)
    return ('base',4000,800,1,6)
def compute(key,cache):
    label,R,warm,temps,moves,*opts=settings(key)
    floor,seed0=opts or (0.,4910701)
    if label in ('cluster','strong_check','tuned'):
        from augmented import run as sampler
    else:sampler=run
    sampler(key,cache,R=R,warm=warm,temps=temps,moves=moves,floor=floor,seed0=seed0)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['base','refined','all'])
    p.add_argument('cache',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    keys=[k for k in jobs() if args.mode=='all' or ('base' if settings(k)[0]=='base' else 'refined')==args.mode]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda key:compute(key,args.cache),keys))
