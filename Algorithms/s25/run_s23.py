"""Independent LuGre recurrence replay; source names, constants and gates in S23_PROTOCOL.md."""
import argparse, hashlib, io, itertools, json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import loadmat
from numba import njit

@njit(cache=False)
def simulate_lugre(p,par,x0,n):
    m,k,A,F0,xmin,xmax,Fc,Fs,Fv,vs,s0,s1=par;dt=.005/n
    out=np.empty(len(p));out[0]=x0;x=x0;v=0.;acc=0.;zz=-abs(A*p[0]-k*x0-F0)/s0;zdprev=0.;prevp=p[0]
    for j in range(len(p)-1):
        step=(p[j+1]-p[j])/n
        for s in range(n):
            gv=(1/s0)*(Fc+(Fs-Fc)*np.exp(-(v/vs)**2))
            zd=v-abs(v)/gv*zz
            zz=dt/2*(zd+zdprev)+zz
            fr=s0*zz+s1*zd+Fv*v
            a=(A*prevp-k*x-F0-fr)/m
            nv=dt/2*(a+acc)+v;nx=dt/2*(nv+v)+x
            if nx<xmin:nx=xmin;nv=0.;a=0.
            elif nx>xmax:nx=xmax;nv=0.;a=0.
            v=nv;x=nx;acc=a;zdprev=zd;prevp=p[j]+step*s
        out[j+1]=x
    return out

def reference(p,par,x0,n):
    m,k,A,F0,xmin,xmax,Fc,Fs,Fv,vs,s0,s1=par;dt=.005/n
    pe=np.r_[p[0],p[0],np.concatenate([p[j]+((p[j+1]-p[j])/n)*np.arange(n) for j in range(len(p)-1)])]
    x=np.zeros(len(pe));v=x.copy();acc=x.copy();z=x.copy();x[:2]=x0;z[:2]=-abs(A*p[0]-k*x0-F0)/s0;last=0.;out=[]
    for i in range(2,len(pe)):
        if (i-2)%n==0:out.append(x[i-1])
        gv=(1/s0)*(Fc+(Fs-Fc)*np.exp(-(v[i-1]/vs)**2));zd=v[i-1]-abs(v[i-1])/gv*z[i-1]
        z[i]=dt/2*(zd+last)+z[i-1];force=s0*z[i]+s1*zd+Fv*v[i-1]
        acc[i]=(A*pe[i-1]-k*x[i-1]-F0-force)/m;v[i]=dt/2*(acc[i]+acc[i-1])+v[i-1];x[i]=dt/2*(v[i]+v[i-1])+x[i-1]
        if x[i]<xmin:x[i]=xmin;v[i]=acc[i]=0.
        elif x[i]>xmax:x[i]=xmax;v[i]=acc[i]=0.
        last=zd
    return np.r_[out,x[-1]]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.parent));from run_s19 import H,D,filtered,stats
    from run_s20_chunked import monotone,affine
    for f,h in H.items():
        with (a.sources/f).open('rb') as q:assert hashlib.file_digest(q,'sha256').hexdigest()==h
    files={'grafite':'Graphite/real_parameter_estimation_lugre_8_6_2019_13_5.mat','teflon':'Teflon/real_parameter_estimation_lugre_28_7_2019_17_18.mat'};expected={'grafite':96.8267,'teflon':99.37};cfg={};records={};inv=[]
    with zipfile.ZipFile(a.sources/'Identificação com Dados Reais.zip') as z,zipfile.ZipFile(a.sources/'Experimental Data.zip') as ex:
      for d in D:
        member='Identificação com Dados Reais/'+files[d];raw=z.read(member);m=loadmat(io.BytesIO(raw),squeeze_me=True,struct_as_record=False,variable_names=['param_valvula','results','data_file','dataLen']);v=np.asarray(m['param_valvula']);f=np.asarray(m['results'].parametros)
        par=np.r_[v[0],f[0],v[1],f[1],v[2:4],f[2:]] if d=='grafite' else np.r_[v[:6],f];assert len(par)==12 and min(par[6:8])>0 and par[9]>0 and par[10]>0 and str(m['data_file']).endswith(d+'_vel_senoidal.mat')
        for role,prog in [('train','vel_senoidal'),('validation','vel_aleatoria')]:
          b=ex.read(f'Experimental Data/MA/{d}_{prog}.mat');m2=loadmat(io.BytesIO(b),variable_names=[f'IP_{d}',f'PT_{d}',f'LVDT_{d}','dt'],squeeze_me=True);assert float(m2['dt'])==.005
          u=m2[f'IP_{d}']*10;p=m2[f'PT_{d}']*25000;y=m2[f'LVDT_{d}']*.0029;records[d,role]=(u,p,y);inv.append(dict(device=d,role=role,program=prog,rows=len(y),member_sha256=hashlib.sha256(b).hexdigest()))
        y=records[d,'train'][2].copy();assert len(y)==int(m['dataLen']);
        if d=='teflon':y[:100]=par[4]
        cfg[d]=(par,float(y[:10].mean()),hashlib.sha256(raw).hexdigest())
    rng=np.random.default_rng(5623);mx=0
    for s in D:
        par,x0,_=cfg[s];u,p,y=records[s,'validation'];f=filtered(u,p,s)
        for i in range(20):
            k=int(rng.integers(0,len(f)-12));seg=f[k:k+12];q=simulate_lugre(seg,par,x0,500);r=reference(seg,par,x0,500);assert np.isfinite(q).all() and np.isfinite(r).all();err=float(np.max(abs(q-r)));assert err<1e-9;mx=max(mx,err)
    rows=[];params=[];native_pass=True
    for s in D:
        par,x0,h=cfg[s];params.append(dict(source=s,param_file_sha256=h,parameters=par.tolist(),source_initial_m=x0))
    # Native first; cross gate only if both reproduce archived fit.
    for s,t in [(d,d) for d in D]+[(D[0],D[1]),(D[1],D[0])]:
        if s!=t and not native_pass:break
        par,x0,_=cfg[s];u,p,y=records[t,'validation'];p2=filtered(u,p,s);pred=simulate_lugre(p2,par,x0,500);half=simulate_lugre(p2,par,x0,1000)
        if not(np.isfinite(pred).all() and np.isfinite(half).all()):
            rows.append(dict(source=s,target=t,status='HOLD_NONFINITE'));native_pass=False;continue
        rm,ma,fit=stats(pred,y);hr,hm,hf=stats(half,y);yp=y.copy()
        if t=='teflon':yp[:50]=cfg[t][0][4]
        rp,mp,fp=stats(pred,yp);diff=fp-expected[s] if s==t else None
        if diff is not None:native_pass=native_pass and abs(diff)<=.02
        ix=np.rint(np.linspace(0,len(y)-1,401)).astype(int)[1::2];pp=pred*1000;yy=y*1000;R,i,j,e=monotone(pp,yy);r,ii,jj,ee=monotone(pp[ix],yy[ix]);ra,_,_,gap=affine(pp[ix],yy[ix]);assert ra+1e-7>=r
        rows.append(dict(source=s,target=t,status='PASS_ARCHIVE_FIT' if s==t and abs(diff)<=.02 else ('HOLD_ARCHIVE_FIT' if s==t else 'CONDITIONAL_RECORD_REPLAY'),raw_RMSE_mm=rm,raw_max_mm=ma,raw_fit_pct=fit,patched_fit_pct=fp,archived_native_fit_pct=expected[s] if s==t else None,fit_delta_pp=diff,halfstep_RMSE_mm=hr,halfstep_RMSE_delta_mm=hr-rm,halfstep_prediction_max_delta_mm=float(np.max(abs(half-pred))*1000),affine_E200_mm=ra,monotone_E200_mm=r,monotone_full_mm=R,full_witness_i=i,full_witness_j=j,dual_gap=gap))
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(a.out/'S23_LUGRE_RESULTS.csv',index=False);pd.DataFrame(inv).to_csv(a.out/'S23_SOURCE_INVENTORY.csv',index=False);(a.out/'S23_PARAMETERS.json').write_text(json.dumps(params,indent=2)+'\n');(a.out/'S23_QA.json').write_text(json.dumps(dict(short_reference_cases=40,max_short_reference_difference_m=mx,both_native_replay_pass=bool(native_pass),cells=len(rows),all_cell_step_differences_reported=True,original_MATLAB_MEX_executed=False,scope='offline nominal record scale'),indent=2)+'\n')
if __name__=='__main__':main()
