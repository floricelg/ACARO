"""Generate manuscript Figures 1–10 from archived ACARO results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'svg.hashsalt':'ACARO','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
labels = {'Static_100':'Static 100%','QB_direct':'QB direct','QB_prag':'QB threshold','Arbori_fara_corectie':'Extra Trees','ACARO_v3':'ACARO'}
def read(name): return pd.read_csv(ROOT / 'results' / (name+'.csv'))
def save(n):
    plt.tight_layout()
    plt.savefig(OUT / (n+'.png'), dpi=300, bbox_inches='tight')
    plt.savefig(OUT / (n+'.svg'), bbox_inches='tight', metadata={'Date':None})
    plt.close()
v=read('validation'); t=read('reproduced'); b=read('bootstrap'); s=read('fixed_policy_sensitivity'); d=read('per_day')
for method,g in v.groupby('method'): print(method,len(g))
for method,n in [('QB','01_validation_band'),('Tree','02_validation_weight')]:
    g=v[v.method.str.lower().str.startswith(method.lower())].sort_values('parameter')
    if g.empty: raise ValueError(f'Missing validation method {method}')
    plt.figure(figsize=(7,4)); plt.plot(g.parameter,g.loss_total,marker='o'); plt.xlabel('Threshold band' if method=='QB' else 'Correction weight'); plt.ylabel('Mean total penalty'); save(n)
for n,g in [('03_reference_loss',t),('04_adaptive_loss',t[t.model!='Static_100'])]:
    plt.figure(figsize=(7,4)); plt.barh(g.model.map(labels),g.loss_total); plt.gca().invert_yaxis(); plt.xlabel('Mean total penalty'); save(n)
g=t; x=np.arange(len(g)); plt.figure(figsize=(8,4)); plt.bar(x-.18,g.deficit_pct,.36,label='Deficit frequency'); plt.bar(x+.18,g.mean_capacity_pct,.36,label='Mean capacity'); plt.xticks(x,g.model.map(labels),rotation=20); plt.ylabel('Percent'); plt.legend(); save('05_deficit_capacity')
plt.figure(figsize=(7,4)); plt.barh(t.model.map(labels),t.change_pct); plt.xlabel('Switching frequency (%)'); save('06_switching')
x=np.linspace(-30,30,301); plt.figure(figsize=(7,4))
for r in [1,2,5,10,20]: plt.plot(x,r*np.maximum(x,0)+np.maximum(-x,0),label=f'Ratio {r}')
plt.xlabel('Demand minus capacity (percentage points)'); plt.ylabel('Mismatch penalty'); plt.legend(); save('07_asymmetric_loss')
plt.figure(figsize=(7,4))
for model,g in s[s.switch==5].groupby('model'):
    g=g.sort_values('ratio'); plt.plot(g.ratio,g.loss,marker='o',label=labels[model])
plt.xlabel('Underallocation penalty ratio'); plt.ylabel('Fixed-policy mean loss'); plt.legend(); save('08_fixed_policy_sensitivity')
g=b[b.comparator!='Static_100']; plt.figure(figsize=(7,4)); plt.errorbar(g.delta,np.arange(len(g)),xerr=[g.delta-g.ci_low,g.ci_high-g.delta],fmt='o',capsize=4); plt.yticks(np.arange(len(g)),g.comparator.map(labels)); plt.axvline(0,color='gray',linestyle='--'); plt.xlabel('ACARO minus comparator (nominal 95% interval)'); save('09_bootstrap')
plt.figure(figsize=(7,4))
for model,g in d[d.model!='Static_100'].groupby('model'):
    g=g.sort_values('day'); plt.plot(g.day,g.loss_mean,marker='o',label=labels[model])
plt.xlabel('Trace day'); plt.ylabel('Mean total penalty'); plt.legend(); save('10_daily_loss')
print('Generated ten primary figures in PNG and SVG.')
