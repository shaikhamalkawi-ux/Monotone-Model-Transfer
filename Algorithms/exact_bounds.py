"""Exact pairwise envelopes and 2D orthant sweep. Numerical, not verified metrology."""
import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def brute(A,B,Y,Z,L,exclude=False):
    D=np.maximum(A[:,None,:]-B[None,:,:],0).max(axis=2)
    if np.isinf(L): M=np.where(D==0,Y[:,None]-Z[None,:],-np.inf)
    else:M=Y[:,None]-Z[None,:]-L*D
    if exclude: np.fill_diagonal(M,-np.inf)
    return max(0.,float(M.max()))/2

@njit(cache=True)
def insert(v,idx,v1,v2,i1,i2,k,n):
    while k<=n:
        if v>v1[k]:
            v2[k]=v1[k];i2[k]=i1[k];v1[k]=v;i1[k]=idx
        elif v>v2[k] and idx!=i1[k]:
            v2[k]=v;i2[k]=idx
        k+=k&-k

@njit(cache=True)
def sweep(add,query,ar,br,A0,B0,Y,Z,nr):
    v1=np.full(nr+1,-np.inf);v2=v1.copy();i1=np.full(nr+1,-1,np.int64);i2=i1.copy()
    n=len(Z); scores=np.full(n,-np.inf); ids=np.full(n,-1,np.int64); scores_ex=scores.copy();ids_ex=ids.copy();a=0
    for j in query:
        while a<len(add) and A0[add[a]]<=B0[j]:
            i=add[a];insert(Y[i],i,v1,v2,i1,i2,ar[i],nr);a+=1
        k=br[j];best=-np.inf;ex=-np.inf;w=-1;we=-1
        while k>0:
            if v1[k]>best:best=v1[k];w=i1[k]
            v=v1[k];wi=i1[k]
            if wi==j:v=v2[k];wi=i2[k]
            if v>ex:ex=v;we=wi
            k-=k&-k
        scores[j]=best-Z[j];ids[j]=w;scores_ex[j]=ex-Z[j];ids_ex[j]=we
    return scores,ids,scores_ex,ids_ex

class Prepared:
    """For m=2 split the directed sup norm into zero/coordinate 1/coordinate 2."""
    def __init__(self,A,B,Y,Z):
        self.A=A;self.B=B;self.Y=Y;self.Z=Z;self.parts=[]
        for k in (-1,0,1):
            if k==-1:a=A;b=B
            else:
                h=1-k;a=np.column_stack((-A[:,k],A[:,h]-A[:,k]));b=np.column_stack((-B[:,k],B[:,h]-B[:,k]))
            vals=np.unique(a[:,1]);ar=np.searchsorted(vals,a[:,1])+1;br=np.searchsorted(vals,b[:,1],side='right')
            self.parts.append((k,np.argsort(a[:,0],kind='stable'),np.argsort(b[:,0],kind='stable'),ar,br,np.ascontiguousarray(a[:,0]),np.ascontiguousarray(b[:,0]),len(vals)))
    def solve(self,L):
        Y,Z=self.Y,self.Z; A,B=self.A,self.B
        best=np.full(len(Z),-np.inf);w=np.full(len(Z),-1,np.int64);be=best.copy();we=w.copy()
        for k,add,query,ar,br,a0,b0,nr in self.parts:
            if k!=-1 and np.isinf(L):continue
            Yk=Y if k==-1 else Y-L*A[:,k];Zk=Z if k==-1 else Z-L*B[:,k]
            scores,ids,ex,ei=sweep(add,query,ar,br,a0,b0,Yk,Zk,nr)
            take=scores>best;best[take]=scores[take];w[take]=ids[take];take=ex>be;be[take]=ex[take];we[take]=ei[take]
        j=int(np.argmax(best));i=int(w[j]);je=int(np.argmax(be));ie=int(we[je]);r=max(0.,float(best[j]))/2;re=max(0.,float(be[je]))/2
        for rr,ii,jj in [(r,i,j),(re,ie,je)]:
            if rr>0:
                dd=float(np.maximum(A[ii]-B[jj],0).max());actual=Y[ii]-Z[jj]-(0 if np.isinf(L) else L*dd)
                assert not np.isinf(L) or dd==0
                assert abs(actual/2-rr)<1e-8,(rr,actual,ii,jj,dd,L)
        # best per upper endpoint is the constructive lower envelope minus upper label (before R shift)
        return r,i,j,re,ie,je,best

def corner_lp(lo,hi,a,b,L,mode):
    """LP on 2n corner values, distinct from max-pair calculation."""
    n=len(a);X=np.r_[lo,hi];N=2*n;D=np.maximum(X[:,None,:]-X[None,:,:],0).max(axis=2)
    if np.isinf(L):i,j=np.nonzero(D==0);rhs=np.zeros(len(i))
    else:i,j=np.indices((N,N));i=i.ravel();j=j.ravel();rhs=L*D[i,j]
    take=i!=j;i,j,rhs=i[take],j[take],rhs[take];m=len(i);k=np.arange(n)
    lower_idx=k+n if mode=='best' else k;upper_idx=k if mode=='best' else k+n
    low=a if mode=='best' else b;up=b if mode=='best' else a
    rows=np.r_[np.arange(m),np.arange(m),m+k,m+k,m+n+k,m+n+k];cols=np.r_[i,j,lower_idx,np.full(n,N),upper_idx,np.full(n,N)];val=np.r_[np.ones(m),-np.ones(m),-np.ones(n),-np.ones(n),np.ones(n),-np.ones(n)]
    mat=coo_matrix((val,(rows,cols)),shape=(m+2*n,N+1)).tocsr();sol=linprog(np.r_[np.zeros(N),1],A_ub=mat,b_ub=np.r_[rhs,-low,up],bounds=[(None,None)]*N+[(0,None)],method='highs');assert sol.success
    return float(sol.fun)

def favorable_construction(lo,hi,a,b,L,R):
    """For small cases, construct f and realize x along each box diagonal by bisection."""
    assert np.isfinite(L)
    def f(x):return np.max(a-R-L*np.maximum(hi-x,0).max(axis=1))
    maxerr=0.
    for i in range(len(a)):
        fl,fu=f(lo[i]),f(hi[i]);assert fl<=b[i]+R+1e-8 and fu>=a[i]-R-1e-8
        t=np.clip((a[i]+b[i])/2,fl,fu);l,h=0.,1.
        for _ in range(45):
            m=(l+h)/2
            if f(lo[i]+m*(hi[i]-lo[i]))<t:l=m
            else:h=m
        fx=f(lo[i]+(l+h)/2*(hi[i]-lo[i]));yy=np.clip(fx,a[i],b[i]);maxerr=max(maxerr,abs(fx-yy))
    assert maxerr<=R+1e-8
    return maxerr
