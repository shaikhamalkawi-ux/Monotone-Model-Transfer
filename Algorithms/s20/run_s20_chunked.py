from pathlib import Path
import argparse,hashlib,io,itertools,json,zipfile
import numpy as np,pandas as pd
from scipy.io import loadmat
from scipy.optimize import linprog
from run_s19 import H,D,filtered,simulate,stats

def monotone(p,y):
    idx=np.argsort(p,kind='stable');ps=p[idx];ys=y[idx];starts=np.r_[0,1+np.flatnonzero(np.diff(ps)!=0)];ends=np.r_[starts[1:],len(p)];gmax=np.maximum.reduceat(ys,starts);gmin=np.minimum.reduceat(ys,starts);pref=np.maximum.accumulate(gmax);gap=pref-gmin;j=int(np.argmax(gap));R=max(0,float(gap[j])/2);i=int(np.argmax(gmax[:j+1]));ii=int(idx[starts[i]+np.argmax(ys[starts[i]:ends[i]])]);jj=int(idx[starts[j]+np.argmin(ys[starts[j]:ends[j]])]);gfit=pref-R;fit=np.repeat(gfit,ends-starts);err=float(np.max(abs(fit-ys)));assert abs(err-R)<1e-8 and np.all(np.diff(gfit)>=-1e-12);assert p[ii]<=p[jj] and abs(max(0,float(y[ii]-y[jj])/2)-R)<1e-8
    return R,ii,jj,err

def affine(p,y):
    # variables offset, slope, R; |a+b*p-y|<=R
    X=np.column_stack([np.ones(len(p)),p]);A=np.vstack([np.c_[X,-np.ones(len(p))],np.c_[-X,-np.ones(len(p))]]);b=np.r_[y,-y];c=np.array([0.,0.,1.]);sol=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None),(0,None),(0,None)],method='highs');assert sol.success,sol.message
    err=float(np.max(abs(X@sol.x[:2]-y)));dual=float(b@sol.ineqlin.marginals);gap=abs(dual-sol.fun);assert err<=sol.fun+1e-7 and gap<1e-7
    return float(sol.fun),float(sol.x[0]),float(sol.x[1]),gap

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source_dir',type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--source',required=True,choices=D);ap.add_argument('--target',required=True,choices=D);ap.add_argument('--halfstep',action='store_true');a=ap.parse_args();o=a.out
    for f,h in H.items():assert hashlib.file_digest((a.source_dir/f).open('rb'),'sha256').hexdigest()==h
    cfg={r['source']:(np.asarray(r['parameters']),r['source_initial_m']) for r in json.loads((o/'S19_PARAMETERS.json').read_text())};orig=pd.read_csv(o/'S19_RESULTS.csv');records={};qa={'S19_parity':0,'pair_reference':0,'construction_checks':0,'affine_LP_checks':0,'max_affine_gap':0.,'step_sensitivity_cells':0}
    with zipfile.ZipFile(a.source_dir/'Experimental Data.zip') as z:
        for d in D:
            m=loadmat(io.BytesIO(z.read(f'Experimental Data/MA/{d}_vel_aleatoria.mat')),variable_names=[f'IP_{d}',f'PT_{d}',f'LVDT_{d}','dt'],squeeze_me=True);assert float(m['dt'])==.005;records[d]=(m[f'IP_{d}']*10,m[f'PT_{d}']*25000,m[f'LVDT_{d}']*.0029)
    rows=[];steps=[]
    for s,t in [(a.source,a.target)]:
        par,x0=cfg[s];u,p,y=records[t];idx=np.rint(np.linspace(0,len(y)-1,401)).astype(int)[1::2];assert len(np.unique(idx))==200
        for fs,ix in ([(s,s)] if s==t else itertools.product((s,t),(s,t))):
            p2=filtered(u,p,fs);pred=simulate(p2,par,cfg[ix][1],500);rm,ma,fit=stats(pred,y)
            if fs==s and ix==s:
                r=orig[(orig.source==s)&(orig.target==t)].iloc[0];assert abs(rm-r.raw_RMSE_record_mm)<1e-10;qa['S19_parity']+=1
                if a.halfstep: half=simulate(p2,par,cfg[ix][1],1000);hr,hm,hf=stats(half,y);steps.append(dict(source=s,target=t,original_RMSE=rm,halfstep_RMSE=hr,RMSE_delta=hr-rm,prediction_RMSE_between_steps=float(np.sqrt(np.mean((half-pred)**2))*1000),prediction_max_between_steps=float(np.max(abs(half-pred))*1000)));qa['step_sensitivity_cells']+=1
            pp=pred*1000;yy=y*1000;R,i,j,e=monotone(pp,yy);r,ii,jj,ee=monotone(pp[idx],yy[idx]);qa['construction_checks']+=2
            ref=max(0,float(np.max(np.where(pp[idx,None]<=pp[idx][None,:],yy[idx,None]-yy[idx][None,:],-np.inf))))/2;assert abs(ref-r)<1e-10;qa['pair_reference']+=1
            ra,inter,slope,gap=affine(pp[idx],yy[idx]);assert ra+1e-7>=r;qa['affine_LP_checks']+=1;qa['max_affine_gap']=max(qa['max_affine_gap'],gap)
            rows.append(dict(source=s,target=t,filter_settings=fs,init_from=ix,raw_RMSE_record_mm=rm,raw_max_record_mm=ma,raw_fit_pct=fit,oracle_affine_E200_floor_mm=ra,oracle_affine_slope=slope,oracle_affine_offset_mm=inter,oracle_monotone_E200_floor_mm=r,oracle_monotone_full_floor_mm=R,witness_i_full=i,witness_j_full=j,witness_i_E200=int(idx[ii]),witness_j_E200=int(idx[jj]),E200_LP_dual_gap=gap))
            print(s,t,fs,ix,round(rm,5),round(ra,5),round(r,5),round(R,5),flush=True)
    tag=a.source+'_'+a.target;pd.DataFrame(rows).to_csv(o/('S20_'+tag+'.csv'),index=False);pd.DataFrame(steps).to_csv(o/('S20_steps_'+tag+'.csv'),index=False);qa['status']='PASS';(o/('S20_QA_'+tag+'.json')).write_text(json.dumps(qa,indent=2)+'\n')
if __name__=='__main__':main()
