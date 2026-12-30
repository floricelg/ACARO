"""ACARO v2. Prototip local de decizie pentru capacitatea CPU. Python 3.10+.

PyCharm: pune acaro_v2.py lângă train_models.py și apasă Run.
Alternativ: python acaro_v2.py --input Azure24h/Azure24h/esantion.csv
Folosește numpy, scikit-learn și threadpoolctl. Nu accesează rețeaua.

Fie a nivelul ales (% din capacitatea inițială) și y vârful CPU observat (%).
Pierdere simulată = 5 max(y-a,0) + max(a-y,0) + 5 I(a != a_anterior).
Sunt unități de penalizare ilustrative, nu tarife sau economii în bani.
Se presupune că vârful istoric rămâne observabil indiferent de decizie.
Decizia e pentru un pas, fără a rezolva planificarea pe termen lung.
Nu se schimbă resurse reale și nu se recomandă configurații Azure comerciale.

Un ansamblu de arbori învață simultan pierderea pentru fiecare nivel de
capacitate. ACARO adaugă o corecție pentru fiecare VM și fiecare nivel,
folosind media exponențială a erorilor de cost observate în trecut.
Comparații incluse: capacitate fixă, Quantile Boosting cu prag de schimbare
optimizat pe validare și politica bazată pe arbori fără corecție.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 13
GRID = np.arange(5, 101, 5, dtype=float)
RATIO = 5.0
SWITCH = 5.0
STEP = 300
LAGS = 6
ALPHA = 2/13
WEIGHTS = (0., .1, .25, .5, 1.)
BANDS = (0., 5., 10., 15., 20., 30., 50., 100.)
TREE_PARAMS = dict(n_estimators=32, max_depth=13, min_samples_leaf=40,
                   max_features=0.8, n_jobs=2, random_state=SEED)
QB_PARAMS = dict(loss="quantile", quantile=RATIO/(RATIO+1), max_iter=100,
                 early_stopping=False, random_state=SEED)


def load(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not {"vm_id","seconds","cpu_max","cpu_avg"}.issubset(reader.fieldnames or []):
            raise ValueError("Selectează esantion.csv din folderul Azure24h.")
        for row in reader:
            t = int(row["seconds"])
            peak, mean = float(row["cpu_max"]), float(row["cpu_avg"])
            if not (0 <= t < 86400 and t % STEP == 0 and 0 <= peak <= 100
                    and 0 <= mean <= 100 and mean <= peak + 1e-5):
                raise ValueError(f"Observație invalidă la rândul {reader.line_num}. Folosește pilotul de 24 h.")
            groups[row["vm_id"]].append((t, peak, mean))
    features, targets, times, ids = [], [], [], []
    for identity, rows in enumerate(groups.values()):
        rows.sort()
        if len(set(r[0] for r in rows)) != len(rows):
            raise ValueError("Citiri duplicate pentru același moment și aceeași VM.")
        for i in range(LAGS,len(rows)):
            t, peak, _ = rows[i]
            if t-rows[i-LAGS][0] != STEP*LAGS:
                continue
            past = rows[i-LAGS:i]
            peaks, means = [r[1] for r in past], [r[2] for r in past]
            features.append(peaks+means+[max(peaks),sum(peaks)/LAGS,sum(means)/LAGS])
            targets.append(peak)
            times.append(t)
            ids.append(identity)
    if len(set(times)) < 30:
        raise ValueError("Istoric insuficient. Folosește fișierul de 24 h.")
    return tuple(map(np.asarray,(features,targets,times,ids)))


def penalty(a,y):
    return RATIO*np.maximum(y-a, 0.) + np.maximum(a-y, 0.)


def batches(t):
    order = np.argsort(t,kind="stable")
    return np.split(order, np.flatnonzero(np.diff(t[order]))+1)


def history_adjustment(costs,y,t,vm):
    """Predicția la t nu poate folosi eroarea de la t sau observații viitoare."""
    mem = np.zeros((int(vm.max())+1,len(GRID)))
    last = np.full(len(mem),-2*STEP)
    adj = np.zeros_like(costs)
    for idx in batches(t):
        k, instant = vm[idx], t[idx[0]]
        mem[k[last[k] != instant-STEP]] = 0.
        adj[idx] = mem[k]
        residual = penalty(GRID[None,:], y[idx,None])-costs[idx]
        mem[k] = (1-ALPHA)*mem[k] + ALPHA*residual
        last[k] = instant
    return adj


def decide(kind,param,costs,adj,qb,t,vm):
    """Fără acces la ținte. Toate metodele încep la 100% după o pauză sau la începutul etapei."""
    previous = np.full(int(vm.max())+1,len(GRID)-1,dtype=int)
    last = np.full(len(previous),-2*STEP)
    chosen = np.empty(len(t))
    changed = np.empty(len(t),dtype=bool)
    for idx in batches(t):
        k, instant = vm[idx], t[idx[0]]
        old = np.where(last[k] == instant-STEP,previous[k],len(GRID)-1)
        if kind == "QB":
            nearest = np.argmin(np.abs(qb[idx,None]-GRID[None,:]),axis=1)
            new = np.where(np.abs(GRID[nearest]-GRID[old])>param,nearest,old)
        elif kind == "tree":
            expected = np.maximum(0., costs[idx]+param*adj[idx])
            # Scăderea penalizării din nivelul actual este echivalentă cu
            # adăugarea aceleiași penalizări la fiecare alternativă.
            expected[np.arange(len(idx)),old] -= SWITCH
            new = expected.argmin(axis=1)
        elif kind == "static":
            new = np.full(len(idx),len(GRID)-1,dtype=int)
        else:
            raise ValueError("Metodă necunoscută")
        changed[idx] = new!=old
        chosen[idx] = GRID[new]
        previous[k], last[k] = new, instant
    return chosen, changed


def metrics(a, changed, y):
    raw = penalty(a,y)
    return dict(n=len(a),loss_total=float(np.mean(raw+SWITCH*changed)),
                loss_cpu=float(raw.mean()), deficit_pct=float(100*np.mean(a<y)),
                mean_deficit_pp=float(np.mean(np.maximum(y-a,0.))),
                change_pct=float(100*changed.mean()),mean_capacity_pct=float(a.mean()))


def save_csv(file, rows):
    with file.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(path):
    tic=time.perf_counter()
    print("Reading",path,flush=True)
    x,y,t,vm=load(path)
    moments=np.unique(t)
    vstart, tstart=moments[len(moments)*3//5],moments[len(moments)*4//5]
    train=t<vstart
    future=~train
    print("Ferestre train / validare / test:",int(train.sum()),
          int(((t>=vstart)&(t<tstart)).sum()),int((t>=tstart).sum()),flush=True)
    print("Training Quantile Boosting pentru raportul 5:1...",flush=True)
    qb=HistGradientBoostingRegressor(**QB_PARAMS).fit(x[train],y[train])
    q=np.clip(qb.predict(x[future]),0.,100.)
    print("Training arborii pentru cele 20 de niveluri de capacitate...",flush=True)
    targets=penalty(GRID[None,:],y[train,None])
    forest=ExtraTreesRegressor(**TREE_PARAMS).fit(x[train],targets)
    predicted=forest.predict(x[future])
    t,y,vm=t[future],y[future],vm[future]
    val,test=t<tstart,t>=tstart

    def stage(mask):
        # Starea online pornește de la zero separat pe validare și pe test.
        return (predicted[mask],history_adjustment(predicted[mask],y[mask],t[mask],vm[mask]),
                q[mask],t[mask],vm[mask])

    validation=stage(val)
    tuning=[]
    def select(method,grid):
        scores=[]
        for p in grid:
            a,c=decide(method,p,*validation)
            m=metrics(a,c,y[val])
            tuning.append(dict(method=method,parameter=p,**m))
            scores.append(m["loss_total"])
        return grid[int(np.argmin(scores))]

    band=select("QB",BANDS)
    weight=select("tree",WEIGHTS)
    print(f"Validare: prag QB = {band:g} pp, coeficient adaptiv = {weight:g}.")
    if weight==0:
        print("Validarea a selectat modelul fără corecție adaptivă.")
    testing=stage(test)
    raw_q_loss=float(penalty(q[test],y[test]).mean())
    print(f"Control QB continuu, fără cost de schimbare: {raw_q_loss:.3f}")
    cases=[("Static_100","static",0.),("QB_direct","QB",0.),("QB_prag","QB",band),
           ("Arbori_fara_corectie","tree",0.),("ACARO_v2","tree",weight)]
    scores,detail=[],[]
    print("TEST                   Pierdere   Deficit (%)   Schimbări (%)   Capacitate medie (%)")
    for label,method,param in cases:
        a,c=decide(method,param,*testing)
        m=metrics(a,c,y[test])
        scores.append(dict(model=label,**m))
        print(f"{label:21} {m['loss_total']:9.3f} {m['deficit_pct']:12.2f}"
              f" {m['change_pct']:15.2f} {m['mean_capacity_pct']:22.2f}")
        for idx in batches(t[test]):
            detail.append(dict(model=label,seconds=int(t[test][idx[0]]),**metrics(a[idx],c[idx],y[test][idx])))
    out=ROOT/"run_outputs"/datetime.now().strftime("ACARO_v2_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    save_csv(out/"comparatie.csv",scores)
    save_csv(out/"validation.csv",tuning)
    save_csv(out/"intervale.csv",detail)
    elapsed=time.perf_counter()-tic
    info=dict(source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
              cpu_grid_pct=GRID.tolist(),underweight=RATIO,switch=SWITCH,alpha=ALPHA,
              qb=QB_PARAMS,trees=TREE_PARAMS,history_steps=LAGS,step_s=STEP,
              first_validation_s=int(vstart),first_test_s=int(tstart),test_times=int(len(np.unique(t[test]))),
              selected_band=band,selected_weight=weight,raw_qb_loss=raw_q_loss,runtime_seconds=elapsed,
              note="Exploratory simulation. Frozen model, one-step decisions, immediate full historical feedback. No financial or SLA claims.")
    (out/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(f"Durată: {elapsed:.1f} s. Pierdere simulată, fără valori monetare.")
    print("Rezultate:",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Pilot local ACARO v2")
    parser.add_argument("--input", type=Path)
    path=parser.parse_args().input
    if path is None:
        options=[ROOT/"Azure24h"/"Azure24h"/"esantion.csv",ROOT/"Azure24h"/"esantion.csv"]
        found=[f for f in options if f.is_file()]
        if len(found)!=1:
            parser.exit(1,"Indică fișierul: python acaro_v2.py --input Azure24h/Azure24h/esantion.csv\n")
        path=found[0]
    with threadpool_limits(limits=2):
        run(path)
