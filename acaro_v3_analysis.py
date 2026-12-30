"""Post-test exploratory audit; place beside acaro_v3.py. No fitting or tuning."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from acaro_v3 import stage, decide, metrics
from acaro_v2 import RATIO, SWITCH

def main(out):
    info=json.loads((out/'protocol.json').read_text())
    assert info['ratio']==RATIO and info['switch']==SWITCH
    models=joblib.load(out/'models.joblib')
    data,y=stage(models['forest'],models['qb'],'test_22_30',21,30)
    t,vm=data[-2:]; cases=[('Static_100','static',0),('QB_direct','QB',0),('QB_prag','QB',info['band']),('Arbori_fara_corectie','tree',0),('ACARO_v3','tree',info['weight'])]
    dest=out/'analysis'; dest.mkdir(exist_ok=True)
    rows=[]; daily=[]; sensitivity=[]; agg={}; summary=[]
    for name,kind,p in cases:
        a,c=decide(kind,p,*data); summary.append(dict(model=name,**metrics(a,c,y)))
        under=np.maximum(y-a,0); over=np.maximum(a-y,0); loss=RATIO*under+over+SWITCH*c
        frame=pd.DataFrame(dict(vm=vm,day=t//86400+1,loss=loss,under=under,over=over,change=c,capacity=a,deficit=under>0))
        for key,target in [('vm',rows),('day',daily)]:
            g=frame.groupby(key).agg(n=('loss','size'),loss_sum=('loss','sum'),loss_mean=('loss','mean'),under_mean=('under','mean'),over_mean=('over','mean'),change_rate=('change','mean'),capacity_mean=('capacity','mean'),deficit_rate=('deficit','mean')).reset_index(); g.insert(0,'model',name); target.append(g)
            if key=='vm': agg[name]=g.set_index('vm')
        for r in [1,2,3,5,10,20]:
            for s in [0,1,5,10,20]: sensitivity.append(dict(model=name,ratio=r,switch=s,loss=float(np.mean(r*under+over+s*c))))
    pd.DataFrame(summary).to_csv(dest/'reproduced.csv',index=False)
    pd.concat(rows).to_csv(dest/'per_vm.csv',index=False); pd.concat(daily).to_csv(dest/'per_day.csv',index=False); pd.DataFrame(sensitivity).to_csv(dest/'fixed_policy_sensitivity.csv',index=False)
    rng=np.random.default_rng(13); base=agg['ACARO_v3']; n=base.n.to_numpy(); ix=rng.integers(0,len(n),size=(2000,len(n))); results=[]
    for name,g in agg.items():
        if name=='ACARO_v3': continue
        g=g.reindex(base.index); assert np.array_equal(n,g.n.to_numpy())
        d=base.loss_sum.to_numpy()-g.loss_sum.to_numpy(); boot=d[ix].sum(1)/n[ix].sum(1)
        results.append(dict(comparator=name,delta=d.sum()/n.sum(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),vm_win_pct=100*np.mean(d<0)))
    pd.DataFrame(results).to_csv(dest/'bootstrap.csv',index=False); print('Completed:',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('folder',type=Path); args=p.parse_args()
    with threadpool_limits(limits=2): main(args.folder)
