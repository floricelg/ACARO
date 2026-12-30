"""ACARO v3: chronological 30-day experiment; simulated penalty, not money."""
from pathlib import Path
from datetime import datetime
import argparse, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import joblib
from acaro_v2 import (GRID, STEP, LAGS, RATIO, SWITCH, ALPHA, WEIGHTS, BANDS,
                      TREE_PARAMS, QB_PARAMS, penalty, history_adjustment,
                      decide, metrics, save_csv)
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'run_outputs' / 'AzureV1_30days_1000'

def load(name, start, end):
    print('Reading', name, flush=True)
    d = pd.read_csv(DATA / (name+'.csv'), usecols=['vm_id','seconds','cpu_max','cpu_avg'],
                    dtype={'vm_id':'category','seconds':'int64','cpu_max':'float32','cpu_avg':'float32'})
    if d.empty or d.isna().any().any():
        raise ValueError('Date lipsa sau fisier gol: '+name)
    if not ((d.seconds >= start*86400)&(d.seconds < end*86400)&(d.seconds % STEP == 0)&
            d.cpu_max.between(0,100)&d.cpu_avg.between(0,100)&(d.cpu_avg <= d.cpu_max+1e-5)).all():
        raise ValueError('Date invalide: '+name)
    d.sort_values(['vm_id','seconds'], inplace=True)
    if d.duplicated(['vm_id','seconds']).any():
        raise ValueError('Chei duplicate: '+name)
    t=d.seconds.to_numpy(); vm=d.vm_id.cat.codes.to_numpy().astype('int32')
    peak=d.cpu_max.to_numpy(); mean=d.cpu_avg.to_numpy()
    if len(t)<=LAGS: raise ValueError('Istoric insuficient')
    idx=np.arange(LAGS,len(t)); idx=idx[(vm[idx]==vm[idx-LAGS]) & (t[idx]-t[idx-LAGS]==STEP*LAGS)]
    if not len(idx): raise ValueError('Nicio fereastra valida')
    p=np.column_stack([peak[idx-k] for k in range(LAGS,0,-1)])
    m=np.column_stack([mean[idx-k] for k in range(LAGS,0,-1)])
    x=np.column_stack([p,m,p.max(1),p.mean(1),m.mean(1)]).astype('float32',copy=False)
    print('Valid windows:',len(idx),flush=True)
    return x,peak[idx],t[idx],vm[idx]

def predict(forest,qb,x):
    costs=np.empty((len(x),len(GRID)),dtype='float32'); q=np.empty(len(x),dtype='float32')
    for i in range(0,len(x),100000):
        j=min(i+100000,len(x)); costs[i:j]=forest.predict(x[i:j]); q[i:j]=np.clip(qb.predict(x[i:j]),0,100)
    return costs,q

def stage(forest,qb,name,start,end):
    x,y,t,vm=load(name,start,end)
    costs,q=predict(forest,qb,x); del x
    adj=history_adjustment(costs,y,t,vm)
    return (costs,adj,q,t,vm),y

def run(evaluate):
    tic=time.perf_counter()
    out=ROOT/'run_outputs'/datetime.now().strftime('ACARO_v3_%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    x,y,_,_=load('train_02_14',1,14)
    print('Training Quantile Boosting...',flush=True)
    qb=HistGradientBoostingRegressor(**QB_PARAMS).fit(x,y)
    print('Training Extra Trees...',flush=True)
    target=penalty(GRID[None,:],y[:,None]).astype('float32')
    forest=ExtraTreesRegressor(**TREE_PARAMS).fit(x,target)
    del x,y,target
    joblib.dump({'forest':forest,'qb':qb},out/'models.joblib')
    val,y=stage(forest,qb,'validation_15_21',14,21)
    tuning=[]
    def select(method,grid):
        scores=[]
        for p in grid:
            a,c=decide(method,p,*val); result=metrics(a,c,y)
            tuning.append(dict(method=method,parameter=p,**result)); scores.append(result['loss_total'])
            print('Validare',method,p,result['loss_total'],flush=True)
        return grid[int(np.argmin(scores))]
    band=select('QB',BANDS); weight=select('tree',WEIGHTS)
    save_csv(out/'validation.csv',tuning)
    info=dict(band=band,weight=weight,train='days 2-14',validation='days 15-21',test='days 22-30',
              trees=TREE_PARAMS,qb=QB_PARAMS,ratio=RATIO,switch=SWITCH,alpha=ALPHA,grid=GRID.tolist(),
              note='Simulated penalty; no monetary or SLA claims. History resets at split boundaries.')
    (out/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    del val,y
    print('Validation completed:',out,flush=True)
    print('Elapsed seconds:',round(time.perf_counter()-tic),flush=True)

def final_evaluation(out):
    info=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    models=joblib.load(out/'models.joblib')
    test,y=stage(models['forest'],models['qb'],'test_22_30',21,30)
    cases=[('Static_100','static',0.),('QB_direct','QB',0.),('QB_prag','QB',info['band']),
           ('Arbori_fara_corectie','tree',0.),('ACARO_v3','tree',info['weight'])]
    scores=[]
    for label,method,param in cases:
        a,c=decide(method,param,*test); result=metrics(a,c,y)
        scores.append(dict(model=label,**result)); print(label,result,flush=True)
    save_csv(out/'comparatie.csv',scores)
    print('Final evaluation:',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--final',type=Path,help='Folderul rezultat dupa validare')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.final: final_evaluation(args.final)
        else: run(False)
