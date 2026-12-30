"""Regenerate supplementary ACARO figures from archived experimental CSVs."""
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
out = str(root / 'figures')
Path(out).mkdir(exist_ok=True)
z = zipfile.ZipFile(root / 'results' / 'ACARO_v4_v5_results.zip')
def read(n):
    return pd.read_csv(z.open(next(k for k in z.namelist() if k.replace(chr(92), '/') == n)))
v=read('ACARO_v4_exploratory/summary.csv'); t=read('supplementary_v5/test_comparison.csv'); s=read('supplementary_v5/workload_strata.csv'); e=read('supplementary_v5/economic_scenarios.csv'); p=read('supplementary_v5/per_vm.csv'); base=t[t.model=='ACARO_v3'].iloc[0]
print(v.groupby(['ratio','seed','lags']).apply(lambda x:x.sort_values('loss_total').iloc[0][['model','loss_total']]).to_string());print(s.dimension.unique());print(e[e.model=='ACARO_v3'].to_string(index=False))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(name):
 plt.tight_layout();plt.savefig(out+'/'+name+'.png',dpi=300,bbox_inches='tight');plt.rcParams['svg.hashsalt']='ACARO';plt.savefig(out+'/'+name+'.svg',bbox_inches='tight',metadata={'Date': None});plt.close()
labels={'Static_100':'Static 100%','QB_direct':'QB direct','QB_prag':'QB band','Arbori_fara_corectie':'Trees','ACARO_v3':'ACARO','Persistence':'Persistence','Rolling_quantile':'Rolling quantile','Rolling_max':'Rolling max'}
q=t.sort_values('loss_total');plt.figure(figsize=(7,4));plt.barh([labels[x] for x in q.model],q.loss_total);plt.gca().invert_yaxis();plt.xlabel('Mean total penalty');save('11_all_policies')
plt.figure(figsize=(7,4));q=t[t.model!='Static_100'];plt.scatter(q.deficit_pct,q.loss_total,s=40+q.change_pct*5); 
for _,r in q.iterrows():plt.annotate(labels[r.model],(r.deficit_pct,r.loss_total),xytext=(4,4),textcoords='offset points',fontsize=8)
plt.xlabel('Deficit frequency (%)');plt.ylabel('Mean total penalty');save('12_tradeoffs')
# v4 relative regret to ACARO, comparable within run
v['relative']=v.loss_total/v.groupby(['ratio','seed','lags']).loss_total.transform('min')-1
v['run']=v.apply(lambda r:f"r={int(r.ratio)}, seed={int(r.seed)}, h={int(r.lags)*5}",axis=1); mat=v[v.model!='Static_100'].pivot(index='model',columns='run',values='relative')*100
plt.figure(figsize=(8,3));im=plt.imshow(mat,aspect='auto',cmap='viridis');plt.xticks(range(len(mat.columns)),mat.columns,rotation=40,ha='right',fontsize=8);plt.yticks(range(len(mat.index)),[labels.get(x,x) for x in mat.index]);plt.colorbar(im,label='Excess loss over run minimum (%)');save('13_robustness')
p['mean']=p.loss_sum/p.n; m=p.pivot(index='vm',columns='model',values='mean');plt.figure(figsize=(7,4));
for col in ['QB_direct','QB_prag','Arbori_fara_corectie','Rolling_quantile']:
 x=np.sort(m.ACARO_v3-m[col]);plt.plot(x,np.arange(1,len(x)+1)/len(x),label=labels[col])
plt.axvline(0,linestyle='--',color='gray');plt.xlabel('Per-VM mean loss difference (ACARO âˆ’ comparator)');plt.ylabel('Empirical cumulative probability');plt.legend(fontsize=8);save('14_vm_ecdf')
for dim in s.dimension.unique():
 q=s[(s.dimension==dim)&(s.model.isin(['ACARO_v3','QB_prag','Arbori_fara_corectie','Rolling_quantile']))];plt.figure(figsize=(7,4));
 for name,g in q.groupby('model'):
  g=g.sort_values('lower');plt.plot(range(len(g)),g.loss_total,marker='o',label=labels[name]);
 plt.xticks(range(len(g)),[f'{a:g}â€“{b:g}' for a,b in zip(g.lower,g.upper)]);plt.xlabel(dim);plt.ylabel('Mean total penalty');plt.legend(fontsize=8);save('15_'+dim)
q=e[e.model=='ACARO_v3'].pivot(index='assumed_USD_per_change',columns='assumed_full_capacity_USD_per_hour',values='hypothetical_reduction_pct');plt.figure(figsize=(6,3));im=plt.imshow(q,aspect='auto',cmap='viridis');plt.xticks(range(len(q.columns)),q.columns);plt.yticks(range(len(q.index)),q.index);plt.xlabel('Assumed USD per full-capacity hour');plt.ylabel('Assumed USD per change');plt.colorbar(im,label='Hypothetical reduction (%)');
for i in range(len(q.index)):
 for j in range(len(q.columns)):plt.text(j,i,f'{q.iloc[i,j]:.1f}%',ha='center',va='center',color='white' if q.iloc[i,j]<q.values.mean() else 'black')
save('17_economic')

z.close()
# Regenerate v6 and v7 plots from archived CSVs, without training or API calls.
def archive_reader(name, prefix):
    archive = zipfile.ZipFile(root / 'results' / name)
    def load(file, **kwargs):
        key = next(k for k in archive.namelist() if k.replace(chr(92), '/') == prefix + '/' + file + '.csv')
        return pd.read_csv(archive.open(key), **kwargs)
    return archive, load
z, load = archive_reader('ACARO_v6_results.zip', 'extended_v6')
for name,x,y in [('lag_correlation','lag_minutes','pooled_pearson'),('hourly','hour','mean_peak')]:
    plt.figure(figsize=(8,4))
    for split,g in load(name).groupby('split'): plt.plot(g[x],g[y],marker='o',label=split)
    plt.xlabel(x); plt.ylabel(y); plt.legend(fontsize=8); save(name)
plt.figure(figsize=(8,4)); df=load('histogram'); df=df[df.variable=='cpu_max']
for split,g in df.groupby('split'): plt.step(g.lower,g.n/g.n.sum(),where='post',label=split)
plt.xlabel('CPU peak (%)'); plt.ylabel('Fraction of readings'); plt.legend(fontsize=8); save('peak_distribution')
corr=load('feature_correlation',index_col=0); plt.figure(figsize=(9,8)); plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); plt.colorbar(); plt.xticks(range(len(corr)),corr.columns,rotation=90); plt.yticks(range(len(corr)),corr.index); save('feature_correlation')
df=load('feature_importance'); plt.figure(figsize=(8,5)); plt.barh(df.feature,df.impurity_importance); plt.xlabel('Extra Trees impurity importance'); save('feature_importance')
plt.figure(figsize=(8,4))
for label,g in load('deficit_episodes').groupby('model'):
    a=np.sort(g.duration_minutes); plt.step(a,np.arange(1,len(a)+1)/len(a),label=label)
plt.xscale('log'); plt.xlabel('Deficit episode duration (minutes)'); plt.ylabel('Empirical CDF'); plt.legend(); save('deficit_duration')
for k,g in load('vm_examples').groupby('vm'):
    plt.figure(figsize=(11,4)); h=g[g.model=='ACARO']; plt.plot(h.seconds/3600,h.demand,label='Observed peak',alpha=.7)
    for label,j in g.groupby('model'): plt.step(j.seconds/3600,j.capacity,where='post',label=label,alpha=.8)
    plt.xlabel('Trace hour'); plt.ylabel('CPU (%)'); plt.legend(); save('vm_'+str(k))
df=load('adaptive_correction_daily'); plt.figure(figsize=(8,4)); plt.plot(df.day,df['mean'],label='Mean'); plt.fill_between(df.day.to_numpy(),df.p05.to_numpy(),df.p95.to_numpy(),alpha=.2,label='5thâ€“95th percentiles'); plt.xlabel('Trace day'); plt.ylabel('Selected-action EWMA residual'); plt.legend(); save('adaptive_correction'); z.close()
z,load=archive_reader('ACARO_v7_results.zip','economic_v7'); d=load('economic_scenarios'); q=d[(d.hold_minutes==60)&(d.assumed_fee_eur==.1)]
for col in ['total_eur','savings_pct','deficit_pct']:
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(q.model,q[col]); ax.set_ylabel(col); ax.tick_params(axis='x',rotation=35); save(col)
z.close()
print('Figures saved to:',out)

