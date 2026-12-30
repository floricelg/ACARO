"""Frozen-model exploratory analysis. No training, no network, no test tuning."""
import argparse, json, platform, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import psutil, joblib, sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import acaro_v2 as c
import acaro_v3 as v

def main():
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); args=p.parse_args()
    out=args.run/'extended_v6'; out.mkdir(exist_ok=True)
    info=json.loads((args.run/'protocol.json').read_text(encoding='utf-8'))
    c.RATIO=float(info['ratio']); c.SWITCH=float(info['switch']); v.LAGS=6
    proc=psutil.Process(); timing=[]
    def record(label,start):
        timing.append(dict(stage=label,seconds=time.perf_counter()-start,rss_MB=proc.memory_info().rss/1e6))
    def save(name,rows): pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    def fig(name):
        plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=300); plt.savefig(out/(name+'.svg')); plt.close()
    env=dict(platform=platform.platform(),processor=platform.processor(),physical_cores=psutil.cpu_count(logical=False),logical_cores=psutil.cpu_count(),ram_GiB=psutil.virtual_memory().total/2**30,python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,joblib=joblib.__version__,note='Exploratory reuse of test data; RSS snapshots, not peak memory; no retraining.')
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    stats=[]; hist=[]; acf=[]; hourly=[]; coverage=[]
    for name in ['pilot_01','train_02_14','validation_15_21','test_22_30']:
        print('Descriptive:',name,flush=True); tic=time.perf_counter()
        d=pd.read_csv(v.DATA/(name+'.csv'),usecols=['vm_id','seconds','cpu_max','cpu_avg'],dtype={'vm_id':'category','seconds':'int64','cpu_max':'float32','cpu_avg':'float32'}).sort_values(['vm_id','seconds'])
        t=d.seconds.to_numpy(); vm=d.vm_id.cat.codes.to_numpy(); y=d.cpu_max.to_numpy()
        for col in ['cpu_max','cpu_avg']:
            z=d[col].to_numpy(); stats.append(dict(split=name,variable=col,n=len(z),vms=d.vm_id.nunique(),mean=z.mean(),sd=z.std(),**{f'p{q}':np.percentile(z,q) for q in [0,1,25,50,75,90,95,99,100]}))
            counts,edges=np.histogram(z,bins=np.arange(0,105,5)); hist.extend(dict(split=name,variable=col,lower=l,upper=h,n=int(n)) for l,h,n in zip(edges[:-1],edges[1:],counts))
        for hour,g in d.groupby((d.seconds//3600)%24): hourly.append(dict(split=name,hour=int(hour),n=len(g),mean_peak=g.cpu_max.mean(),p95_peak=g.cpu_max.quantile(.95)))
        for lag in [1,2,3,6,12,24,48,144,288]:
            mask=(vm[lag:]==vm[:-lag])&(t[lag:]-t[:-lag]==lag*c.STEP)
            a,b=y[:-lag][mask],y[lag:][mask]; acf.append(dict(split=name,lag_minutes=lag*5,n=len(a),pooled_pearson=np.corrcoef(a,b)[0,1] if len(a)>1 and a.std()>0 and b.std()>0 else np.nan))
        gap=(vm[1:]==vm[:-1])&(np.diff(t)>c.STEP); coverage.append(dict(split=name,rows=len(d),vms=d.vm_id.nunique(),gaps=int(gap.sum()),missing_intervals=int((np.diff(t)[gap]//c.STEP-1).sum())))
        del d,t,vm,y,z,a,b,mask,g; record('descriptive_'+name,tic)
    for n,r in [('descriptive',stats),('histogram',hist),('lag_correlation',acf),('hourly',hourly),('coverage',coverage)]: save(n,r)
    for name,rows,xkey,ykey in [('lag_correlation',acf,'lag_minutes','pooled_pearson'),('hourly',hourly,'hour','mean_peak')]:
        plt.figure(figsize=(8,4)); df=pd.DataFrame(rows)
        for split,g in df.groupby('split'): plt.plot(g[xkey],g[ykey],marker='o',label=split)
        plt.xlabel(xkey); plt.ylabel(ykey); plt.legend(fontsize=8); fig(name)
    plt.figure(figsize=(8,4)); df=pd.DataFrame(hist); df=df[df.variable=='cpu_max']
    for split,g in df.groupby('split'): plt.step(g.lower,g.n/g.n.sum(),where='post',label=split)
    plt.xlabel('CPU peak (%)'); plt.ylabel('Fraction of readings'); plt.legend(fontsize=8); fig('peak_distribution')
    models=joblib.load(args.run/'models.joblib'); tic=time.perf_counter(); x,y,t,vm=v.load('test_22_30',21,30); record('load_test_windows',tic)
    names=[f'peak_t-{k}' for k in range(6,0,-1)]+[f'avg_t-{k}' for k in range(6,0,-1)]+['peak_max','peak_mean','avg_mean']
    corr=pd.DataFrame(np.corrcoef(x,rowvar=False),index=names,columns=names); corr.to_csv(out/'feature_correlation.csv')
    plt.figure(figsize=(9,8)); plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); plt.colorbar(); plt.xticks(range(15),names,rotation=90); plt.yticks(range(15),names); fig('feature_correlation')
    importance=pd.DataFrame({'feature':names,'impurity_importance':models['forest'].feature_importances_}).sort_values('impurity_importance'); importance.to_csv(out/'feature_importance.csv',index=False)
    plt.figure(figsize=(8,5)); plt.barh(importance.feature,importance.impurity_importance); plt.xlabel('Extra Trees impurity importance'); fig('feature_importance')
    tic=time.perf_counter(); costs,q=v.predict(models['forest'],models['qb'],x); record('predict_both_models',tic); del x
    tic=time.perf_counter(); adj=c.history_adjustment(costs,y,t,vm); record('history_adjustment',tic)
    episodes=[]; summary=[]; examples=[]; corrections=[]
    counts=np.bincount(vm); eligible=np.flatnonzero(counts>=288); selected=eligible[np.linspace(0,len(eligible)-1,min(4,len(eligible)),dtype=int)] if len(eligible) else np.array([],dtype=int)
    for label,kind,param in [('QB_threshold','QB',info['band']),('Trees','tree',0),('ACARO','tree',info['weight'])]:
        print('Policy:',label,flush=True); tic=time.perf_counter(); a,ch=c.decide(kind,param,costs,adj,q,t,vm); record('decide_'+label,tic)
        summary.append(dict(model=label,**c.metrics(a,ch,y)))
        under=y>a; contiguous=np.r_[False,(vm[1:]==vm[:-1])&(np.diff(t)==c.STEP)]; starts=np.flatnonzero(under & ~(contiguous & np.r_[False,under[:-1]])); ends=np.flatnonzero(under & ~np.r_[contiguous[1:] & under[1:],False]); lengths=ends-starts+1
        for s,e,n in zip(starts,ends,lengths): episodes.append(dict(model=label,vm=int(vm[s]),start_seconds=int(t[s]),duration_minutes=int(n*5),max_deficit_pp=float(np.max(y[s:e+1]-a[s:e+1]))))
        for k in selected:
            ix=np.flatnonzero(vm==k)[:576]; examples.extend(dict(model=label,vm=int(k),seconds=int(t[i]),demand=float(y[i]),capacity=float(a[i])) for i in ix)
        if label=='ACARO':
            idx=(a/5).astype(int)-1; chosen=adj[np.arange(len(a)),idx]; day=t//86400+1
            for d in np.unique(day):
                z=chosen[day==d]; corrections.append(dict(day=int(d),n=len(z),mean=z.mean(),mean_abs=np.abs(z).mean(),p05=np.percentile(z,5),p95=np.percentile(z,95)))
    for n,r in [('policy_reproduction',summary),('deficit_episodes',episodes),('vm_examples',examples),('adaptive_correction_daily',corrections),('runtime',timing)]: save(n,r)
    df=pd.DataFrame(episodes); plt.figure(figsize=(8,4))
    for label,g in df.groupby('model'):
        z=np.sort(g.duration_minutes); plt.step(z,np.arange(1,len(z)+1)/len(z),label=label)
    plt.xscale('log'); plt.xlabel('Deficit episode duration (minutes)'); plt.ylabel('Empirical CDF'); plt.legend(); fig('deficit_duration')
    df=pd.DataFrame(examples)
    for k,g in df.groupby('vm'):
        plt.figure(figsize=(11,4)); h=g[g.model=='ACARO']; plt.plot(h.seconds/3600,h.demand,label='Observed peak',alpha=.7)
        for label,j in g.groupby('model'): plt.step(j.seconds/3600,j.capacity,where='post',label=label,alpha=.8)
        plt.xlabel('Trace hour'); plt.ylabel('CPU (%)'); plt.legend(); fig('vm_'+str(k))
    df=pd.DataFrame(corrections); plt.figure(figsize=(8,4)); plt.plot(df.day,df['mean'],label='Mean'); plt.fill_between(df.day,df.p05,df.p95,alpha=.2,label='5th–95th percentiles'); plt.xlabel('Trace day'); plt.ylabel('Selected-action EWMA residual'); plt.legend(); fig('adaptive_correction')
    print('Completed:',out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
