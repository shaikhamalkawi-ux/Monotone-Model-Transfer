import itertools,json
from pathlib import Path
import numpy as np
from exact_bounds import brute,Prepared,corner_lp,favorable_construction
rng=np.random.default_rng(563102);stats={'lp_checks':0,'sweep_checks':0,'constructive_cases':0,'adversarial_corner_checks':0,'max_lp_gap':0.,'max_sweep_gap':0.,'max_adversarial_gap':0.}
for z in range(240):
    n=int(rng.integers(1,15));m=1+z%5;p=rng.integers(-4,5,(n,m))/2 if z%2==0 else rng.normal(size=(n,m));lo=p-rng.integers(0,4,(n,m))/4;hi=p+rng.integers(0,4,(n,m))/4;y=rng.normal(size=n);a=y-rng.random(n);b=y+rng.random(n)
    L=[0.,.5,1.,4.,np.inf][(z//5)%5];r=brute(hi,lo,a,b,L);w=brute(lo,hi,b,a,L);v=brute(lo,hi,b,a,L,True)
    for ref,mode in [(r,'best'),(w,'fixed')]:
        gap=abs(ref-corner_lp(lo,hi,a,b,L,mode));assert gap<1e-8;stats['lp_checks']+=1;stats['max_lp_gap']=max(stats['max_lp_gap'],gap)
    assert r<=v+1e-9 and v<=w+1e-9,(r,v,w)
    if np.isfinite(L):favorable_construction(lo,hi,a,b,L,r);stats['constructive_cases']+=1
for z in range(600):
    n=int(rng.integers(1,61));p=rng.integers(-5,6,(n,2))/4 if z%2==0 else rng.normal(size=(n,2));lo=p-rng.integers(0,4,(n,2))/4;hi=p+rng.integers(0,4,(n,2))/4;y=rng.normal(size=n);a=y-rng.random(n);b=y+rng.random(n)
    for A,B,Y,Z in [(hi,lo,a,b),(lo,hi,b,a)]:
        prep=Prepared(A,B,Y,Z)
        for L in (0.,.5,2.,16.,np.inf):
            r,_,_,re,_,_,_=prep.solve(L)
            for calc,ex in [(r,False),(re,True)]:
                gap=abs(calc-brute(A,B,Y,Z,L,ex));assert gap<1e-8;stats['sweep_checks']+=1;stats['max_sweep_gap']=max(stats['max_sweep_gap'],gap)
for z in range(48):
    n=2+z%2;m=1+z%2;lo=rng.integers(-4,4,(n,m))/2;hi=lo+rng.integers(0,4,(n,m))/2;a=rng.normal(size=n);b=a+rng.random(n);L=[0.,.5,2.,np.inf][z%4];val=brute(lo,hi,b,a,L,True);mx=0.
    for bits in itertools.product([0,1],repeat=n*(m+1)):
        bits=np.array(bits).reshape(n,m+1);x=np.where(bits[:,:m],hi,lo);t=np.where(bits[:,m],b,a);mx=max(mx,brute(x,x,t,t,L))
    gap=abs(val-mx);assert gap<1e-8;stats['adversarial_corner_checks']+=1;stats['max_adversarial_gap']=max(stats['max_adversarial_gap'],gap)
# Single observation distinguishes refit and fixed-map policies.
lo=np.array([[0.,0.]]);hi=np.array([[1.,1.]]);a=np.array([-1.]);b=np.array([1.]);assert brute(hi,lo,a,b,1.)==0 and brute(lo,hi,b,a,1.,True)==0 and brute(lo,hi,b,a,1.)==1
stats['single_record_counterexample']='best=0, adversarial_refit=0, fixed_map=1';stats['status']='PASS';Path('results/S31_QA.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
