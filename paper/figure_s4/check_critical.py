"""Second estimate for the ten data sets with skewness, p=100, and strength 2. It is optional."""
from augmented import *
if __name__=='__main__':
    keys=[('skewness',100,2.,b) for b in range(10)]
    parallel(keys,'check_critical',int(os.getenv('WORKERS','4')),R=4400,warm=1000,temps=6,moves=12,floor=.36,seed0=462330)
    z=np.repeat([1.,-1.],100)
    risk=[np.mean((np.load(Path('check_critical')/(taskname(key)+'.npz'))['M']-np.outer(z,z))**2) for key in keys]
    print("Independent estimate for the most affected point",np.mean(risk))
