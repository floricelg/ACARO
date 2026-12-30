"""Exploratory baselines and workload analysis; frozen v3 models, no retraining."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import acaro_v2 as c
import acaro_v3 as v


def candidates(x):
    p=x[:,:v.LAGS]
    return {'Persistence':p[:,-1].copy(), 'Rolling_quantile':np.quantile(p,5/6,axis=1).astype('float32'), 'Rolling_max':p.max(axis=1)}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('run',type=Path); args=parser.parse_args()
    run=args.run; out=run/'supplementary_v5'; out.mkdir(exist_ok=True)
    info=json.loads((run/'protocol.json').read_text(encoding='utf-8'))
    c.RATIO=float(info['ratio']); c.SWITCH=float(info['switch']); v.LAGS=6
    models=joblib.load(run/'models.joblib'); tic=time.perf_counter()
    x,y,t,vm=v.load('validation_15_21',14,21)
    forecasts=candidates(x); del x
    tuning=[]; bands={}
    for name,q in forecasts.items():
        rows=[]
        for band in c.BANDS:
            a,ch=c.decide('QB',band,None,None,q,t,vm)
            rows.append(dict(model=name,band=band,**c.metrics(a,ch,y)))
        tuning.extend(rows); bands[name]=min(rows,key=lambda r:r['loss_total'])['band']
    pd.DataFrame(tuning).to_csv(out/'validation_baselines.csv',index=False)
    del forecasts,y,t,vm,a,ch
    x,y,t,vm=v.load('test_22_30',21,30)
    forecasts=candidates(x); volatility=x[:,:v.LAGS].std(axis=1); utilization=x[:,:v.LAGS].mean(axis=1)
    costs,q=v.predict(models['forest'],models['qb'],x); del x
    adj=c.history_adjustment(costs,y,t,vm)
    cases=[('Static_100','static',0,q),('QB_direct','QB',0,q),('QB_prag','QB',info['band'],q),('Arbori_fara_corectie','tree',0,q),('ACARO_v3','tree',info['weight'],q)]
    cases.extend((name,'QB',bands[name],pred) for name,pred in forecasts.items())
    results=[]; strata=[]; economic=[]; clusters=[]
    for name,kind,param,pred in cases:
        a,ch=c.decide(kind,param,costs,adj,pred,t,vm)
        results.append(dict(model=name,parameter=param,**c.metrics(a,ch,y)))
        for dimension,values,edges in [('volatility',volatility,[0,2,5,10,np.inf]),('historical_peak_mean',utilization,[0,10,25,50,101])]:
            for lo,hi in zip(edges,edges[1:]):
                mask=(values>=lo)&(values<hi)
                if mask.any(): strata.append(dict(model=name,dimension=dimension,lower=lo,upper=hi,**c.metrics(a[mask],ch[mask],y[mask])))
        loss=c.penalty(a,y)+c.SWITCH*ch
        counts=np.bincount(vm); sums=np.bincount(vm,weights=loss)
        clusters.extend(dict(model=name,vm=i,n=int(counts[i]),loss_sum=sums[i]) for i in np.flatnonzero(counts))
        # Hypothetical divisible capacity billing; no actual Azure SKU or tariff claims.
        full_hours=len(y)*c.STEP/3600; equivalent_hours=float(a.sum()/100*c.STEP/3600)
        for rate in [.05,.10,.20]:
            for switch_fee in [0,.001,.01]:
                base=full_hours*rate; scenario=equivalent_hours*rate+int(ch.sum())*switch_fee
                economic.append(dict(model=name,assumed_full_capacity_USD_per_hour=rate,assumed_USD_per_change=switch_fee,observed_window_hours=full_hours,equivalent_full_capacity_hours=equivalent_hours,changes=int(ch.sum()),hypothetical_cost_USD=scenario,static_cost_USD=base,hypothetical_reduction_pct=100*(base-scenario)/base,deficit_pct=100*float(np.mean(a<y))))
        print(name,results[-1]['loss_total'],flush=True)
    for name,rows in [('test_comparison',results),('workload_strata',strata),('economic_scenarios',economic),('per_vm',clusters)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    (out/'protocol.json').write_text(json.dumps(dict(exploratory=True,seconds=time.perf_counter()-tic,bands=bands,economic_note='Illustrative proportional capacity billing only; excludes SLA, memory, SKU constraints, downtime and real Azure pricing. Observed windows only.'),indent=2))
    print('Completed:',out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
