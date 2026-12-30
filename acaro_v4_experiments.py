"""Exploratory robustness runs; never overwrites v3. Run beside acaro_v3.py."""
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import acaro_v2 as core
import acaro_v3 as v3

CASES = [(5,37,6),(5,73,6),(1,13,6),(2,13,6),(10,13,6),(20,13,6),(5,13,3),(5,13,12)]

def run_case(ratio,seed,lags):
    core.RATIO = float(ratio)
    v3.LAGS = lags
    tic=time.perf_counter()
    x,y,_,_=v3.load('train_02_14',1,14)
    qb=HistGradientBoostingRegressor(**dict(core.QB_PARAMS,quantile=ratio/(ratio+1),random_state=seed)).fit(x,y)
    target=core.penalty(core.GRID[None,:],y[:,None]).astype('float32')
    forest=ExtraTreesRegressor(**dict(core.TREE_PARAMS,random_state=seed,n_jobs=2)).fit(x,target)
    del x,y,target
    train_seconds=time.perf_counter()-tic
    val,y=v3.stage(forest,qb,'validation_15_21',14,21)
    tuning=[]
    for method,params in [('QB',core.BANDS),('tree',core.WEIGHTS)]:
        for p in params:
            a,c=core.decide(method,p,*val)
            tuning.append(dict(method=method,parameter=p,**core.metrics(a,c,y)))
    band=min((r for r in tuning if r['method']=='QB'),key=lambda r:r['loss_total'])['parameter']
    weight=min((r for r in tuning if r['method']=='tree'),key=lambda r:r['loss_total'])['parameter']
    del val,y,a,c
    tic=time.perf_counter()
    x,y,t,vm=v3.load('test_22_30',21,30)
    volatility=x[:,:lags].std(axis=1)
    costs,q=v3.predict(forest,qb,x); del x
    adj=core.history_adjustment(costs,y,t,vm)
    stage=(costs,adj,q,t,vm)
    prediction_seconds=time.perf_counter()-tic
    rows=[]; strata=[]
    for label,method,p in [('Static_100','static',0),('QB_direct','QB',0),('QB_prag','QB',band),('Arbori_fara_corectie','tree',0),('ACARO','tree',weight)]:
        tic=time.perf_counter(); a,c=core.decide(method,p,*stage); elapsed=time.perf_counter()-tic
        rows.append(dict(model=label,ratio=ratio,seed=seed,lags=lags,band=band,weight=weight,train_seconds=train_seconds,prediction_seconds=prediction_seconds,decision_seconds=elapsed,**core.metrics(a,c,y)))
        for lo,hi in [(0,2),(2,5),(5,10),(10,float('inf'))]:
            mask=(volatility>=lo)&(volatility<hi)
            if mask.any(): strata.append(dict(model=label,volatility_min=lo,volatility_max=hi,**core.metrics(a[mask],c[mask],y[mask])))
    return rows,tuning,strata

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--max-runs',type=int,default=1); args=parser.parse_args()
    out=v3.ROOT/'run_outputs'/'ACARO_v4_exploratory'; out.mkdir(parents=True,exist_ok=True)
    done=0
    for ratio,seed,lags in CASES:
        folder=out/f'r{ratio}_s{seed}_l{lags}'; folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists(): continue
        if done>=args.max_runs: break
        print('Experiment',ratio,seed,lags,flush=True)
        rows,tuning,strata=run_case(ratio,seed,lags)
        for name,data in [('test',rows),('validation',tuning),('volatility',strata)]: pd.DataFrame(data).to_csv(folder/f'{name}.csv',index=False)
        (folder/'complete.json').write_text(json.dumps({'ratio':ratio,'seed':seed,'lags':lags,'exploratory':True}))
        done+=1; gc.collect()
    files=[p/'test.csv' for p in out.iterdir() if p.is_dir() and (p/'complete.json').exists()]
    if files: pd.concat([pd.read_csv(p) for p in files],ignore_index=True).to_csv(out/'summary.csv',index=False)
    print('Completed:',out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
