"""Independent nominal-scale offline source law replay; see S19_PROTOCOL.md."""
from pathlib import Path
import argparse,hashlib,io,itertools,json,zipfile
import numpy as np,pandas as pd
from scipy.io import loadmat
from scipy.signal import filtfilt
from numba import njit
H={'Experimental Data.zip':'5c86f86d73cda63b2adee65d9ed4a7a38a217bd3e7b372ae0c6a805718be3c47','Funcs.zip':'1088fc5116e8df3aac546933b54c8a41243781a2b7da130ebb0c846b493c2032','Identificação com Dados Reais.zip':'b543dacb6b53a4870603049f5b36201643f120df7ad72b6a2bdc159e96afbde5'}
D=('grafite','teflon');FILES={'grafite':'Graphite/real_parameter_estimation_karnopp_6_6_2019_19_49.mat','teflon':'Teflon/real_parameter_estimation_karnopp_28_7_2019_14_0.mat'}
# Constants from the explicit analyze_data_*.m scripts (not the fitted model's differing tau).
FIL={'grafite':(42231.07229033772,42231.07229033772+100*1640.909524103048,.933,77227.64547684506),'teflon':(43417.68573042717,43417.68573042717+100*1671.912917332373,.979,38458.74036452569)}
@njit(cache=False)
def kfilter(u,y,A,B,Rv,Rw):
    M=1.;bar=y[0];x=np.empty(len(u));x[0]=y[0]
    for i in range(1,len(u)):
        P=M-M*M/(M+Rv);lc=P/Rv;x[i]=bar+lc*(y[i-1]-bar);bar=A*x[i]+B*u[i-1];M=A*P*A+Rw
    return x

def filtered(u,p,source):
    pmin,pmax,tau,Rv=FIL[source];Ts=.005;A=np.exp(-Ts/tau);B=(pmax-pmin)/100*Ts/tau;v=kfilter(u,p-pmin,A,B,Rv**2,Rv**2/50)+pmin
    wn=100/tau;xi=.9;pole=np.exp(complex(-xi*wn,wn*np.sqrt(1-xi**2))*Ts);den=np.array([1.,-2*pole.real,abs(pole)**2]);num=np.array([den.sum()]);return filtfilt(num,den,v,padlen=6)

@njit(cache=False)
def simulate(p,par,x0,n):
    mass,k,area,fi,xmin,xmax,Fc,Fs,Fv,vs=par;dt=.005/n
    out=np.empty(len(p));out[0]=x0;x=x0;v=0.;v2=0.;acc=0.;stick=True;prevp=p[0]
    for j in range(len(p)-1):
        step=(p[j+1]-p[j])/n
        for s in range(n):
            if v2==0 and not stick:stick=False
            elif v2*v<=0:stick=True
            else:stick=False
            f=area*prevp-k*x-fi
            if stick:
                fr=np.sign(f)*min(abs(f),Fs);v=0.
                if abs(fr)==Fs:stick=False
            else:fr=(Fc+(Fs-Fc)*np.exp(-(v/vs)**2))*np.sign(v)+Fv*v
            a=(f-fr)/mass;nv=dt/2*(a+acc)+v;nx=dt/2*(nv+v)+x
            if nx<xmin:nx=xmin;nv=0.;a=0.
            elif nx>xmax:nx=xmax;nv=0.;a=0.
            v2=v;v=nv;x=nx;acc=a;prevp=p[j]+step*s
        out[j+1]=x
    return out

def reference(p,par,x0,n):
    # Direct full arrays, matching the original MATLAB indexing with two pre-samples.
    m,k,A,F0,xmin,xmax,Fc,Fs,Fv,vs=par;dt=.005/n
    pe=np.r_[p[0],p[0],np.concatenate([p[j]+(p[j+1]-p[j])*np.arange(n)/n for j in range(len(p)-1)])]
    x=np.zeros(len(pe));v=x.copy();a=x.copy();x[:2]=x0;stick=True;out=[]
    for i in range(2,len(pe)):
        if (i-2)%n==0:out.append(x[i-1])
        if v[i-2]==0 and not stick:stick=False
        elif v[i-2]*v[i-1]<=0:stick=True
        else:stick=False
        f=A*pe[i-1]-k*x[i-1]-F0
        if stick:
            fr=np.sign(f)*min(abs(f),Fs);v[i-1]=0
            if abs(fr)==Fs:stick=False
        else:fr=(Fc+(Fs-Fc)*np.exp(-(v[i-1]/vs)**2))*np.sign(v[i-1])+Fv*v[i-1]
        a[i]=(f-fr)/m;v[i]=dt/2*(a[i]+a[i-1])+v[i-1];x[i]=dt/2*(v[i]+v[i-1])+x[i-1]
        if x[i]<xmin:x[i]=xmin;v[i]=a[i]=0
        elif x[i]>xmax:x[i]=xmax;v[i]=a[i]=0
    return np.r_[out,x[-1]]
def stats(pred,y):
    e=pred-y;return float(np.sqrt(np.mean(e**2))*1000),float(np.max(abs(e))*1000),float(100*(1-np.linalg.norm(e)/np.linalg.norm(y-y.mean())))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('source_dir',type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for f,h in H.items():assert hashlib.file_digest((a.source_dir/f).open('rb'),'sha256').hexdigest()==h
    cfg={};records={}; inv=[]
    with zipfile.ZipFile(a.source_dir/'Identificação com Dados Reais.zip') as z,zipfile.ZipFile(a.source_dir/'Experimental Data.zip') as ex:
        for d in D:
            name='Identificação com Dados Reais/'+FILES[d];raw=z.read(name);m=loadmat(io.BytesIO(raw),squeeze_me=True,struct_as_record=False,variable_names=['param_valvula','results','data_file','dataLen','x']);v=np.asarray(m['param_valvula']);f=np.asarray(m['results'].parametros)
            if d=='grafite':par=np.r_[v[0],f[0],v[1],f[1],v[2:4],f[2:]]
            else:par=np.r_[v[:6],f]
            assert len(par)==10 and str(m['data_file']).endswith(d+'_vel_senoidal.mat')
            for role,prog in [('train','vel_senoidal'),('validation','vel_aleatoria')]:
                b=ex.read(f'Experimental Data/MA/{d}_{prog}.mat');m2=loadmat(io.BytesIO(b),variable_names=[f'IP_{d}',f'PT_{d}',f'LVDT_{d}','dt'],squeeze_me=True)
                assert float(m2['dt'])==.005
                u=m2[f'IP_{d}']*10;p=m2[f'PT_{d}']*25000;y=m2[f'LVDT_{d}']*.0029;assert np.isfinite(u).all() and np.isfinite(p).all() and np.isfinite(y).all()
                records[d,role]=(u,p,y)
                inv.append(dict(device=d,role=role,program=prog,rows=len(y),member_sha256=hashlib.sha256(b).hexdigest()))
            y=records[d,'train'][2].copy();assert int(m['dataLen'])==len(y)
            if d=='teflon':y[:100]=par[4]
            cfg[d]=(par,float(y[:10].mean()),hashlib.sha256(raw).hexdigest())
    rng=np.random.default_rng(5619);mx=0.
    for d in D:
        par,x0,_=cfg[d]
        for i in range(20):
            p=rng.uniform(4e4,2.1e5,12);r=reference(p,par,x0,100);q=simulate(p,par,x0,100);e=float(np.max(abs(r-q)));mx=max(mx,e);assert e<1e-10,e
    rows=[];params=[]
    for s in D:
        par,x0,h=cfg[s];params.append(dict(source=s,param_file_sha256=h,parameters=par.tolist(),source_initial_m=x0))
        for t in D:
            u,p,y=records[t,'validation'];p2=filtered(u,p,s);pred=simulate(p2,par,x0,500);rm,ma,fit=stats(pred,y);yp=y.copy()
            if t=='teflon':yp[:50]=cfg[t][0][4]
            rm2,ma2,fit2=stats(pred,yp);expected=({'grafite':96.8341,'teflon':99.35}[s] if s==t else None)
            delta=None if expected is None else fit2-expected
            rows.append(dict(source=s,target=t,target_validation_rows=len(y),raw_RMSE_record_mm=rm,raw_max_record_mm=ma,raw_fit_pct=fit,author_patched_RMSE_record_mm=rm2,author_patched_fit_pct=fit2,archived_native_fit_pct=expected,fit_delta_pp=delta,native_replay_gate=('PASS' if abs(delta)<=.02 else 'HOLD') if delta is not None else 'NOT_APPLICABLE'))
            print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(a.out/'S19_RESULTS.csv',index=False);pd.DataFrame(inv).to_csv(a.out/'S19_SOURCE_INVENTORY.csv',index=False);(a.out/'S19_PARAMETERS.json').write_text(json.dumps(params,indent=2)+'\n');(a.out/'S19_QA.json').write_text(json.dumps(dict(short_reference_cases=40,max_short_reference_difference_m=mx,raw_validation_rows=sum(len(records[d,'validation'][2]) for d in D),both_native_replay_gates_pass=all(r['native_replay_gate']=='PASS' for r in rows if r['source']==r['target']),nominal_not_independent_calibration=True,full_record_offline_preprocessing=True),indent=2)+'\n')
if __name__=='__main__':main()
