"""Exploratory replay with public Azure prices; no deployment or retraining."""
import argparse, json, urllib.request, urllib.parse, time, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import acaro_v2 as c
import acaro_v3 as v
from acaro_v5_supplementary import candidates

# Explicit illustrative SKU family, non-burstable Dsv5/Esv5/Fsv2.
# Prices are current public retail offers, not historical invoices.
def prices(out):
    url='https://prices.azure.com/api/retail/prices?'+urllib.parse.urlencode({'currencyCode':"'EUR'",'$filter':"armRegionName eq 'westeurope' and serviceName eq 'Virtual Machines' and priceType eq 'Consumption'"})
    rows=[]
    while url:
        print('Azure pricing page',len(rows),flush=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url,timeout=90) as r: page=json.load(r)
                break
            except Exception:
                if attempt==3: raise
                time.sleep(2**attempt)
        rows.extend(page['Items']); url=page.get('NextPageLink')
    (out/'azure_prices_raw.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    return rows

def catalog(rows):
    specs={**{f'Standard_D{i}s_v5':(i,4*i) for i in [2,4,8,16]},**{f'Standard_E{i}s_v5':(i,8*i) for i in [2,4,8,16]},**{f'Standard_F{i}s_v2':(i,2*i) for i in [2,4,8,16]}}
    result=[]
    for sku,(cpu,ram) in specs.items():
        matches=[r for r in rows if r.get('armSkuName')==sku and r.get('currencyCode')=='EUR' and r.get('unitOfMeasure')=='1 Hour' and r.get('type')=='Consumption' and r.get('isPrimaryMeterRegion') is True and not any(w in (' '.join(str(r.get(k,'')) for k in ['productName','skuName','meterName'])).lower() for w in ['windows','spot','low priority','reservation','cloud services']) and r.get('retailPrice',0)>0]
        if matches:
            r=min(matches,key=lambda r:r['retailPrice']); result.append(dict(sku=sku,vcpus=cpu,ram_gb=ram,eur_hour=r['retailPrice'],meter_id=r['meterId'],product=r['productName'],effective=r.get('effectiveStartDate')))
    if not result: raise RuntimeError('No matching EUR Linux retail prices; inspect raw catalog.')
    return pd.DataFrame(result)

def replay(a,y,t,vm,cpu,ram,cat,hold,fee):
    # Causal projection: only current recommendation and past deployed state.
    # Reset to baseline after missing observations. First change counts.
    n=len(a); rate=np.empty(n); cap=np.empty(n); changes=np.zeros(n,bool); base=np.empty(n)
    for k in np.unique(vm):
        ix=np.flatnonzero(vm==k); orig=cpu[ix[0]]; mem=ram[ix[0]]
        eligible=cat[cat.ram_gb>=mem].sort_values(['eur_hour','vcpus','sku'])
        full=eligible[eligible.vcpus>=orig]
        if full.empty: raise ValueError(f'No compatible baseline for {orig}/{mem}')
        b=full.iloc[0]; opts=eligible[eligible.vcpus<=b.vcpus].reset_index(drop=True)
        cp=opts.vcpus.to_numpy(); pr=opts.eur_hour.to_numpy(); bi=int(np.flatnonzero(opts.sku.to_numpy()==b.sku)[0]); old=bi; last=-10**9; changed_at=-10**9
        for j in ix:
            if t[j]!=last+c.STEP: old=bi; changed_at=-10**9
            need=orig*a[j]/100; new=int(np.flatnonzero(cp>=need-1e-8)[0])
            if new!=old and t[j]-changed_at>=hold*60: changes[j]=True; old=new; changed_at=t[j]
            rate[j]=pr[old]; cap[j]=cp[old]; base[j]=b.eur_hour; last=t[j]
    actual=cpu*y/100; hours=c.STEP/3600; baseline=base.sum()*hours; compute=rate.sum()*hours; total=compute+changes.sum()*fee
    return dict(n=n,observed_vm_hours=n*hours,baseline_eur=baseline,compute_eur=compute,transition_eur=changes.sum()*fee,total_eur=total,savings_eur=baseline-total,savings_pct=100*(baseline-total)/baseline,changes=int(changes.sum()),deficit_pct=100*np.mean(cap<actual),mean_deficit_vcpu=np.maximum(actual-cap,0).mean(),break_even_eur_per_change=(baseline-compute)/changes.sum() if changes.any() else np.nan)

def main():
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); args=p.parse_args(); run=args.run; out=run/'economic_v7'; out.mkdir(exist_ok=True)
    cat=catalog(prices(out)); cat.to_csv(out/'sku_catalog.csv',index=False)
    info=json.loads((run/'protocol.json').read_text()); bands=json.loads((run/'supplementary_v5'/'protocol.json').read_text())['bands']; models=joblib.load(run/'models.joblib')
    x,y,t,vm=v.load('test_22_30',21,30); forecasts=candidates(x); costs,q=v.predict(models['forest'],models['qb'],x); del x; adj=c.history_adjustment(costs,y,t,vm)
    hw=pd.read_csv(v.DATA/'test_22_30.csv',usecols=['vm_id','vcpus','ram_gb'],dtype={'vm_id':'category'}).drop_duplicates(); hw['code']=hw.vm_id.cat.codes
    if hw.code.duplicated().any(): raise ValueError('Changing hardware configuration')
    hw=hw.set_index('code'); cpu=hw.loc[vm,'vcpus'].to_numpy(); ram=hw.loc[vm,'ram_gb'].to_numpy()
    cases=[('Static_100','static',0,q),('QB_direct','QB',0,q),('QB_prag','QB',info['band'],q),('Trees','tree',0,q),('ACARO','tree',info['weight'],q)]+[(name,'QB',bands[name],pred) for name,pred in forecasts.items()]
    results=[]; raw=[]
    for name,kind,param,pred in cases:
        a,ch=c.decide(kind,param,costs,adj,pred,t,vm); raw.append(dict(model=name,**c.metrics(a,ch,y)))
        for hold in [5,60,360,1440]:
            print(name,'hold minutes',hold,flush=True); r=replay(a,y,t,vm,cpu,ram,cat,hold,0)
            for fee in [0,.01,.1,1]:
                s=dict(r); s['transition_eur']=s['changes']*fee; s['total_eur']=s['compute_eur']+s['transition_eur']; s['savings_eur']=s['baseline_eur']-s['total_eur']; s['savings_pct']=100*s['savings_eur']/s['baseline_eur']; results.append(dict(model=name,hold_minutes=hold,assumed_fee_eur=fee,**s))
        pd.DataFrame(results).to_csv(out/'economic_scenarios.csv',index=False)
    pd.DataFrame(raw).to_csv(out/'reproduced.csv',index=False)
    d=pd.DataFrame(results); z=d[(d.hold_minutes==60)&(d.assumed_fee_eur==.1)]
    for col in ['total_eur','savings_pct','deficit_pct']:
        fig,ax=plt.subplots(figsize=(10,5)); ax.bar(z.model,z[col]); ax.set_ylabel(col); ax.tick_params(axis='x',rotation=35); fig.tight_layout(); fig.savefig(out/(col+'.png'),dpi=300); fig.savefig(out/(col+'.svg')); plt.close(fig)
    (out/'protocol.json').write_text(json.dumps(dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),region='westeurope',currency='EUR',source='https://prices.azure.com/api/retail/prices',note='Exploratory projection of frozen CPU policies onto selected non-burstable SKU families. Memory allocation preserved, no memory usage known. Baseline cheapest compatible SKU in selected catalog; not original SKU. Fees hypothetical, no measured downtime, no disk/network/license costs, no availability or live migration validation. Observed valid windows only, not actual bills. Hold time restricts changes; no optimization of hold on test.'),indent=2))
    print('Completed:',out)
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
