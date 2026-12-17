"""Read locked archives; output only aggregate values and index witnesses."""
import argparse,sys,io,zipfile,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from exact_bounds import Prepared,brute,corner_lp
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE/'s20'),str(BASE/'s25')]
from run_s19 import H,filtered,simulate,stats
from run_s23 import simulate_lugre

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--case',required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for f,h in H.items():
        with (a.sources/f).open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h
    s,t=a.case.split('_');cfgK={r['source']:(np.asarray(r['parameters']),r['source_initial_m']) for r in json.loads((BASE/'s20/S19_PARAMETERS.json').read_text())};cfgL={r['source']:(np.asarray(r['parameters']),r['source_initial_m']) for r in json.loads((BASE/'s25/S23_PARAMETERS.json').read_text())}
    with zipfile.ZipFile(a.sources/'Experimental Data.zip') as z:
        m=loadmat(io.BytesIO(z.read(f'Experimental Data/MA/{t}_vel_aleatoria.mat')),variable_names=[f'IP_{t}',f'PT_{t}',f'LVDT_{t}','dt'],squeeze_me=True);assert float(m['dt'])==.005
    u,p,y=m[f'IP_{t}']*10,m[f'PT_{t}']*25000,m[f'LVDT_{t}']*.0029;p2=filtered(u,p,s);pk=simulate(p2,*cfgK[s],500);pl=simulate_lugre(p2,*cfgL[s],500)
    for pred,file,col in [(pk,BASE/'s20/S19_RESULTS.csv','raw_RMSE_record_mm'),(pl,BASE/'s25/S23_LUGRE_RESULTS.csv','raw_RMSE_mm')]:
        old=pd.read_csv(file);assert abs(stats(pred,y)[0]-old[(old.source==s)&(old.target==t)].iloc[0][col])<1e-10
    x=np.column_stack((pk,pl))*1000;y=y*1000
    prev=pd.read_csv(BASE/'s28/S27_ROBUST_COMMON_WITNESS.csv');prev=prev[(prev.source==s)&(prev.target==t)];print('replay',s,t,len(y),flush=True)
    ix200=np.rint(np.linspace(0,len(y)-1,401)).astype(int)[1::2]
    rows=[];checks=0;maxerr=0.;parity=0
    for grid,ix in [('full',np.arange(len(y))),('E200',ix200)]+[(f'trim{k}',np.arange(k,len(y))) for k in (50,100,1000)]:
        xx=x[ix];yy=y[ix];ds=[0.,.5,2.] if grid in ('full','E200') else [0.,2.];Ls=[0.,.5,1.,2.,4.,16.,np.inf] if grid in ('full','E200') else [1.,4.,np.inf]
        for d in ds:
            lo=xx-d;hi=xx+d;pb=Prepared(hi,lo,yy,yy);pw=Prepared(lo,hi,yy,yy)
            last=[np.inf]*3
            for L in Ls:
                b,bi,bj,_,_,_,_=pb.solve(L);f,fi,fj,w,wi,wj,_=pw.solve(L)
                if grid=='E200':
                    for calc,ref in [(b,brute(hi,lo,yy,yy,L)),(w,brute(lo,hi,yy,yy,L,True)),(f,brute(lo,hi,yy,yy,L))]:
                        err=abs(calc-ref);assert err<1e-8;checks+=1;maxerr=max(err,maxerr)
                assert b<=w+1e-8 and w<=f+1e-8
                for e in (0.,.5):
                    B=max(0.,b-e);W=w+e if len(ix)>1 else 0.;F=f+e
                    # if all distinct-pair scores negative, clipping must be done AFTER adding uncertainty
                    # recover signed max, not clipped zero, when the base refit value is zero.
                    if w==0. and len(ix)>1:
                        # query separately with unrounded labels (only rare cases); exact score via shifted upper/lower labels
                        wp=Prepared(lo,hi,yy+e,yy-e);_,_,_,W,wi,wj,_=wp.solve(L)
                    assert B<=W+1e-8 and W<=F+1e-8
                    if np.isinf(L) and grid in ('full','E200'):
                        # old S27 column names inspected in the driver
                        q=prev[(prev.grid==grid)&np.isclose(prev.prediction_radius_scenario_mm,d)&np.isclose(prev.target_radius_scenario_mm,e)]
                        if len(q)==1: assert abs(B-float(q.iloc[0].robust_pair_lower_bound_mm))<1e-9;parity+=1
                    row=dict(source=s,target=t,grid=grid,n=len(ix),d_mm=d,e_mm=e,L='inf' if np.isinf(L) else str(L),best_mm=B,adversarial_refit_mm=W,fixed_map_mm=F)
                    for tag,ii,jj,val,AA,BB in [('best',bi,bj,B,hi,lo),('refit',wi,wj,W,lo,hi),('fixed',fi,fj,F,lo,hi)]:
                        if val>0:
                            assert ii>=0 and jj>=0
                            g=float(np.maximum(AA[ii]-BB[jj],0).max());score=yy[ii]-yy[jj]+(-2*e if tag=='best' else 2*e)-(0. if np.isinf(L) else L*g)
                            assert abs(score/2-val)<1e-8,(row,tag,score/2,val)
                            row.update({tag+'_i':int(ix[ii]),tag+'_j':int(ix[jj]),tag+'_gap_mm':g})
                        else:row.update({tag+'_i':-1,tag+'_j':-1,tag+'_gap_mm':None})
                    rows.append(row)
            print(grid,d,'complete',flush=True)
    pd.DataFrame(rows).to_csv(a.out/(a.case+'.csv'),index=False);(a.out/(a.case+'_QA.json')).write_text(json.dumps(dict(status='PASS',rmse_parity=2,E200_brute_checks=checks,max_brute_gap_mm=maxerr,S27_parity=parity,rows=len(rows)),indent=2)+'\n')
if __name__=='__main__':main()
